import collections, sys, torch
from torch.profiler import profile, ProfilerActivity
from encoder import load_weights
from batch_lm import BatchLM
w = load_weights(); lm = BatchLM(w)
B, T = int(sys.argv[1]), int(sys.argv[2])
xw = torch.randn(T, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
args = ([xw] * B, list(range(B)), [int(sys.argv[3]) if len(sys.argv) > 3 else 150] * B)
for _ in range(3): lm.run(*args)
torch.cuda.synchronize()
N = 5
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N): lm.run(*args)
    torch.cuda.synchronize()
ev = [x for x in prof.events() if x.device_type == torch.autograd.DeviceType.CUDA]
def cat(n):
    for k in ("slot_attn", "qk_rope", "add_rmsnorm", "silu_mul", "argmax", "index"):
        if k in n: return k
    if "gemm" in n or "cutlass" in n or "sm80" in n or "gemv" in n or "ampere" in n: return "matmul"
    return "other: " + n[:40]
tot = collections.defaultdict(float); cnt = collections.Counter()
for x in ev: tot[cat(x.name)] += x.device_time; cnt[cat(x.name)] += 1
busy = sum(tot.values()) / N
print(f"B={B} T={T}: GPU busy {busy/1000:.2f} ms, kernels {len(ev)//N}")
for k, t in sorted(tot.items(), key=lambda kv: -kv[1]): print(f"  {k:24s} {t/N/1000:7.2f} ms  {100*t/N/busy:5.1f}%")
