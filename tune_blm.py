import torch, time, itertools
from decoder import NQ, NKV, HD, EPS
from kernels_batch import (rows_qk_rope_cache_kernel, rows_qk_rope_cache_v2_kernel, slot_attn_kernel, slot_attn_gqa_kernel)
torch.manual_seed(0)
B, T, M, S = 256, 104, 512, 256
R = B * T
dev = "cuda"
qkv = torch.randn(R, 4096, device=dev, dtype=torch.bfloat16)
qn = torch.rand(128, device=dev, dtype=torch.bfloat16) + 0.5; kn = torch.rand(128, device=dev, dtype=torch.bfloat16) + 0.5
f = torch.arange(M + 128, device=dev).float()[:, None] * (1.0 / (1e6 ** (torch.arange(0, 128, 2, device=dev).float() / 128)))[None]
cos, sin = torch.cat([f, f], -1).cos().contiguous(), torch.cat([f, f], -1).sin().contiguous()
start = torch.full((B,), 150, device=dev, dtype=torch.long); slot = torch.arange(B, device=dev); ntok = torch.full((B,), 100, device=dev, dtype=torch.long)
kc1 = torch.randn(S, M, NKV, HD, device=dev, dtype=torch.bfloat16); vc1 = torch.randn_like(kc1)
kc2, vc2 = kc1.clone(), vc1.clone()
q1 = torch.empty(R, NQ, HD, device=dev, dtype=torch.bfloat16); q2 = torch.empty_like(q1)

def bench(fn, n=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n

# ---- QK rope ----
old = lambda: rows_qk_rope_cache_kernel[(R, NQ + NKV)](qkv, qn, kn, cos, sin, start, slot, ntok, kc1, vc1, q1, EPS, T, M=M, NQ=NQ, NKV=NKV, HD=HD)
print(f"qk_rope v1 (program per row x head): {bench(old):6.3f} ms")
for nw in (2, 4, 8):
    new = lambda: rows_qk_rope_cache_v2_kernel[(R,)](qkv, qn, kn, cos, sin, start, slot, ntok, kc2, vc2, q2, EPS, T, M=M, NQ=NQ, NKV=NKV, HD=HD, num_warps=nw)
    print(f"qk_rope v2 (program per row, warps={nw}): {bench(new):6.3f} ms")
old(); new()
print("  v2 == v1:  q", torch.equal(q1, q2), " k", torch.equal(kc1, kc2), " v", torch.equal(vc1, vc2))

# ---- attention (per layer) ----
o1 = torch.empty_like(q1); o2 = torch.empty_like(q1)
base = lambda: slot_attn_kernel[(B, NQ, triton.cdiv(T, 64))](q1, kc1, vc1, start, slot, o1, HD ** -0.5, T, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=64, BLOCK_N=64)
import triton
print(f"\nattn v1 (per q head, BM=64 BN=64): {bench(base):6.3f} ms")
best = None
for BM, BN, nw, ns in itertools.product((16, 32, 64), (32, 64, 128), (4, 8), (2, 3)):
    try:
        fn = lambda: slot_attn_gqa_kernel[(B, NKV, triton.cdiv(T, BM))](q1, kc1, vc1, start, slot, o2, HD ** -0.5, T, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=BM, BLOCK_N=BN, num_warps=nw, num_stages=ns)
        t = bench(fn)
    except Exception as ex:
        continue
    if best is None or t < best[0]: best = (t, BM, BN, nw, ns)
print(f"attn v2 GQA best: {best[0]:6.3f} ms  (BLOCK_M={best[1]} BLOCK_N={best[2]} warps={best[3]} stages={best[4]})")
t, BM, BN, nw, ns = best
base(); slot_attn_gqa_kernel[(B, NKV, triton.cdiv(T, BM))](q1, kc1, vc1, start, slot, o2, HD ** -0.5, T, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=BM, BLOCK_N=BN, num_warps=nw, num_stages=ns)
print(f"  v2 vs v1 max|diff| {(o1.float() - o2.float()).abs().max().item():.4f}")

d = (q1.float() - q2.float()).abs(); dk = (kc1.float() - kc2.float()).abs()
print(f"q diff: max {d.max().item():.4f}, elements differing {(d>0).float().mean().item()*100:.3f}%   k diff: max {dk.max().item():.4f}, differing {(dk>0).float().mean().item()*100:.4f}%")
