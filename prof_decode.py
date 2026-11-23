import torch, collections
from torch.profiler import profile, ProfilerActivity
from encoder import load_weights
from fast import Engine
w = load_weights()
eng = Engine(w, use_graph=True, use_compile=True)
eng.pos.fill_(200); eng.tok.fill_(1000)
for _ in range(20): eng.step()
torch.cuda.synchronize()
N = 50
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N): eng.step()
    torch.cuda.synchronize()
ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
tot = collections.Counter(); cnt = collections.Counter()
for e in ev:
    tot[e.name] += e.device_time; cnt[e.name] += 1
all_us = sum(tot.values()) / N
print(f"GPU kernel time per step: {all_us/1000:.3f} ms, kernels per step: {sum(cnt.values())//N}")
for name, t in tot.most_common(14):
    print(f"{t/N:8.1f} us  x{cnt[name]//N:3d}/step  {name[:110]}")
