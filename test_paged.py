"""Correctness + speed check for paged KV / flash-decoding against plain PyTorch attention.
usage: python test_paged.py"""
import os, time, torch, torch.nn.functional as F
from encoder import load_weights
from decoder import NQ, NKV, HD
import batch_lm
from batch_lm import BatchLM

w = load_weights(); torch.manual_seed(0)
lm = BatchLM(w, slots=9, maxlen=1024)
SCR = 8
# 1) prefill random "audio" into 4 streams of different lengths, then decode a few steps; compare split vs no-split outputs
def fill(lm):
    lens = [37, 200, 333, 900]
    for s, L in enumerate(lens):
        x = torch.randn(L, 1024, device="cuda", dtype=torch.bfloat16) * 0.05
        pos = 0
        for c0 in range(0, L, 128):
            xs = x[c0:c0 + 128]; lm.run([xs], [s], [pos]); pos += xs.shape[0]
    return lens
lens = fill(lm)
torch.cuda.synchronize()
# attention check on the last layer KV: recompute decode attention for one query against the cache with PyTorch
def ref_attn(lm, layer, slot, L, q):         # q [NQ, HD]
    rows = torch.cat([lm.ptab[slot, i].long() * 32 + torch.arange(32, device="cuda") for i in range((L + 31) // 32)])[:L]
    k = lm.k[layer].view(-1, NKV, HD)[rows].float(); v = lm.v[layer].view(-1, NKV, HD)[rows].float()
    k = k.repeat_interleave(NQ // NKV, 1); v = v.repeat_interleave(NQ // NKV, 1)
    s = torch.einsum("hd,lhd->hl", q.float(), k) * HD ** -0.5
    return torch.einsum("hl,lhd->hd", s.softmax(-1), v)
from kernels_batch import split_attn_kernel, split_merge_kernel, slot_attn_kernel
B = 4
q = torch.randn(B, NQ, HD, device="cuda", dtype=torch.bfloat16)
lm.slot[:B] = torch.arange(B, device="cuda"); lm.start[:B] = torch.tensor([L - 1 for L in lens], device="cuda")
o1 = torch.empty_like(q); o2 = torch.empty_like(q)
slot_attn_kernel[(B, NKV, 1)](q, lm.k[3], lm.v[3], lm.start, lm.slot, o1, HD ** -0.5, 1, lm.ptab, MAXP=lm.MAXP, PAGE=32,
                              NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=16, BLOCK_N=32, num_warps=8, num_stages=2)
for SP in (2, 8, 16):
    split_attn_kernel[(B, NKV, SP)](q, lm.k[3], lm.v[3], lm.start, lm.slot, lm.pm, lm.pl, lm.pacc, HD ** -0.5, 1, lm.ptab,
                                    MAXP=lm.MAXP, PAGE=32, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=16, BLOCK_N=32, SPLITS=SP)
    split_merge_kernel[(B, NKV)](lm.pm, lm.pl, lm.pacc, o2, 1, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=16, SPLITS=SP)
    for b in range(B):
        r = ref_attn(lm, 3, b, lens[b], q[b])
        print(f"SPLITS {SP:2d} stream {b} (len {lens[b]:3d}): max|split-ref| {(o2[b].float()-r).abs().max().item():.4f}  "
              f"max|plain-ref| {(o1[b].float()-r).abs().max().item():.4f}")
# 2) end-to-end greedy (eager), flash-decoding on vs off must give identical tokens; 3) graph speed
def build(flash):
    batch_lm.FLASHDEC = flash; torch.manual_seed(0)
    m = BatchLM(w, slots=9, maxlen=1024); fill(m); return m
res = {}
for flash in (False, True):
    m = build(flash); toks = []; cur = [1, 2, 3, 4]; pos = list(lens)
    for _ in range(20):
        o = m.run([m.E[torch.tensor([c], device="cuda")] for c in cur], [0, 1, 2, 3], pos, mode="eager").tolist()
        toks.append(o); cur = o; pos = [p + 1 for p in pos]
    res[flash] = toks
    for Bt, ctx in ((1, [900]), (1, [200]), (4, lens)):
        xs = [m.E[torch.tensor([5], device="cuda")]] * Bt
        m.run(xs, list(range(3, 3 + Bt)) if Bt == 1 else list(range(Bt)), [c + 30 for c in ctx])
        g = m.graphs[(Bt, 1)]
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(300): g.replay()
        torch.cuda.synchronize(); print(f"flash-decoding={flash!s:5}  B={Bt}  ctx {ctx}: decode step {(time.perf_counter()-t)/300*1e3:.3f} ms")
    del m; torch.cuda.empty_cache()
print("greedy tokens identical (flash-decoding on vs off):", res[False] == res[True])
