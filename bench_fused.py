import glob, time, torch, soundfile as sf, collections
from torch.profiler import profile, ProfilerActivity
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import transcribe as eager_transcribe
from fast2 import Engine2
from fast3 import Engine3

w = load_weights(); fb = mel_filters().cuda()
files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
with torch.no_grad():
    embs = [encode(log_mel(torch.from_numpy(sf.read(p, dtype="float32")[0]).cuda(), fb), w) for p in files]
ref = [eager_transcribe(e, w)[1] for e in embs]

def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000

def measure(name, eng):
    eng.tok.fill_(1000); eng.pos.fill_(200)
    for _ in range(20): eng.step(200)
    t0 = now()
    for _ in range(300): eng.step(200)
    ms = (now() - t0) / 300
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(10): eng.step(200)
        torch.cuda.synchronize()
    nk = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA) // 10
    eng.k.zero_(); eng.v.zero_()
    res = [eng.transcribe(e)[1] for e in embs]
    same = sum(r == x for r, x in zip(res, ref))
    print(f"{name:34s} decode {ms:5.3f} ms/tok   kernels/step {nk:4d}   same-as-eager {same}/10   setup {eng.setup_s:5.1f}s", flush=True)
    return res

c = measure("C compiled (fused qkv, kv buckets)", Engine2(w, fuse=True, kv_buckets=(128, 256, 384, 512)))
t = measure("E triton fused kernels", Engine3(w))
from decoder import tok
for i, (a, b) in enumerate(zip(c, t)):
    if a != b:
        print(f"  clip {i}: compiled: {tok.decode(a)}\n          triton  : {tok.decode(b)}")
