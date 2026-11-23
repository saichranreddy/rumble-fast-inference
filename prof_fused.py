import torch, collections
from torch.profiler import profile, ProfilerActivity
from encoder import load_weights
from fast3 import Engine3
eng = Engine3(load_weights())
eng.tok.fill_(1000); eng.pos.fill_(200)
for _ in range(20): eng.step(200)
torch.cuda.synchronize()
N = 50
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N): eng.step(200)
    torch.cuda.synchronize()
ev = sorted([e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA], key=lambda e: e.time_range.start)
tot = collections.defaultdict(float); cnt = collections.Counter()
def cat(n):
    if "gemv" in n or "gemm" in n or "sm80" in n or "cutlass" in n: return "matmul"
    for k in ("add_rmsnorm", "qk_norm_rope", "decode_attn", "silu_mul", "argmax", "index", "copy", "Memcpy", "memcpy"):
        if k.lower() in n.lower(): return k
    return n[:60]
for e in ev:
    tot[cat(e.name)] += e.device_time; cnt[cat(e.name)] += 1
busy = sum(tot.values()) / N
span = (ev[-1].time_range.end - ev[0].time_range.start) / N
print(f"wall per step (incl gaps) {span/1000:.3f} ms | GPU busy {busy/1000:.3f} ms | gaps {(span-busy)/1000:.3f} ms | kernels {len(ev)//N}")
for k, t in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"  {k:28s} {t/N:7.1f} us   x{cnt[k]//N:3d}   avg {t/cnt[k]:5.1f} us")
