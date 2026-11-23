import torch, itertools, triton
from decoder import NQ, NKV, HD
from kernels_batch import slot_attn_gqa_kernel, slot_decode_attn_kernel
torch.manual_seed(0)
B, M, S, POS = 256, 512, 257, 200
dev = "cuda"
q = torch.randn(B, NQ, HD, device=dev, dtype=torch.bfloat16)
kc = torch.randn(S, M, NKV, HD, device=dev, dtype=torch.bfloat16); vc = torch.randn_like(kc)
start = torch.full((B,), POS, device=dev, dtype=torch.long); slot = torch.arange(B, device=dev)
o1 = torch.empty_like(q); o2 = torch.empty_like(q)
def bench(fn, n=50):
    for _ in range(5): fn()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(True), torch.cuda.Event(True); s.record()
    for _ in range(n): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / n * 1000
cur = lambda: slot_attn_gqa_kernel[(B, NKV, 1)](q, kc, vc, start, slot, o1, HD ** -0.5, 1, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_M=16, BLOCK_N=32, num_warps=8, num_stages=2)
kv_bytes = B * (POS + 1) * NKV * HD * 2 * 2
t = bench(cur); print(f"current (prefill kernel, T=1): {t:6.1f} us/layer  {kv_bytes/t/1e3:5.0f} GB/s")
best = None
for BN, nw, ns in itertools.product((16, 32, 64, 128), (1, 2, 4, 8), (1, 2, 3, 4)):
    try:
        fn = lambda: slot_decode_attn_kernel[(B, NKV)](q, kc, vc, start, slot, o2, HD ** -0.5, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_N=BN, num_warps=nw, num_stages=ns)
        t = bench(fn)
    except Exception:
        continue
    if best is None or t < best[0]: best = (t, BN, nw, ns)
t, BN, nw, ns = best
print(f"decode kernel best:            {t:6.1f} us/layer  {kv_bytes/t/1e3:5.0f} GB/s  (BLOCK_N={BN} warps={nw} stages={ns})")
print(f"memory floor @864 GB/s:        {kv_bytes/864e3:6.1f} us/layer")
cur(); slot_decode_attn_kernel[(B, NKV)](q, kc, vc, start, slot, o2, HD ** -0.5, M=M, NQ=NQ, NKV=NKV, HD=HD, GROUP=2, BLOCK_N=BN, num_warps=nw, num_stages=ns)
print(f"max|diff| vs current: {(o1.float()-o2.float()).abs().max().item():.4f}")
