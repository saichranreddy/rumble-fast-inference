import collections, torch
from torch.profiler import profile, ProfilerActivity
from mel import mel_filters
from encoder import load_weights
from stream_encoder import StreamEncoder
w = load_weights(); fb = mel_filters().cuda()
B = 256
e = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton")
e.audio.normal_(0, 0.05)
for _ in range(3): e.run()
torch.cuda.synchronize()
N = 5
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(N): e.run()
    torch.cuda.synchronize()
ev = sorted([x for x in prof.events() if x.device_type == torch.autograd.DeviceType.CUDA], key=lambda x: x.time_range.start)
def cat(n):
    l = n.lower()
    if "fft" in l or "spectral" in l: return "stft (FFT)"
    if "conv1_gelu" in l: return "conv1+gelu (our Triton)"
    if "conv" in l or "implicit" in l or "fprop" in l or "cudnn" in l or "nhwc" in l: return "conv (cuDNN)"
    if "flash" in l or "fmha" in l or "attention" in l or "efficient" in l: return "attention"
    if "gemm" in l or "xmma" in l or "cutlass" in l or "ampere" in l or "sm89" in l or "sm80" in l or "gemv" in l: return "matmul (cuBLAS)"
    if "conv1_gelu" in l: return "conv1+gelu (our Triton)"
    if "triton" in l: return "triton fused (norm/gelu/log/...)"
    if "copy" in l or "memcpy" in l or "memset" in l: return "copy/memset"
    return "other: " + n[:50]
tot = collections.defaultdict(float); cnt = collections.Counter(); names = collections.defaultdict(collections.Counter)
for x in ev:
    c = cat(x.name); tot[c] += x.device_time; cnt[c] += 1; names[c][x.name[:90]] += x.device_time
busy = sum(tot.values()) / N
per = len(ev) // N
span = sum(ev[(i + 1) * per - 1].time_range.end - ev[i * per].time_range.start for i in range(N)) / N
print(f"B={B}: wall per replay {span/1000:.1f} ms | GPU busy {busy/1000:.1f} ms | idle gaps {(span-busy)/1000:.2f} ms | kernels/replay {per}")
for k, t in sorted(tot.items(), key=lambda kv: -kv[1]):
    print(f"  {k:36s} {t/N/1000:7.2f} ms  {100*t/N/busy:5.1f}%   x{cnt[k]//N}")
    for nm, tt in names[k].most_common(3):
        print(f"        {tt/N/1000:6.2f} ms  {nm}")
