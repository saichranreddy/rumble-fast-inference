import sys, glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import transcribe as eager_transcribe
from fast2 import Engine2

w = load_weights(); fb = mel_filters().cuda()
files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
with torch.no_grad():
    embs = [encode(log_mel(torch.from_numpy(sf.read(p, dtype="float32")[0]).cuda(), fb), w) for p in files]
ref = [eager_transcribe(e, w)[1] for e in embs]

def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000

configs = {
    "A baseline (7 matmuls/layer, attend 512)": dict(fuse=False, kv_buckets=(512,)),
    "B + fused qkv & gate-up (4 matmuls/layer)": dict(fuse=True, kv_buckets=(512,)),
    "C + KV-length buckets (128/256/384/512)":   dict(fuse=True, kv_buckets=(128, 256, 384, 512)),
    "D + max-autotune kernels":                  dict(fuse=True, kv_buckets=(128, 256, 384, 512), compile_mode="max-autotune"),
}
for name, kw in configs.items():
    eng = Engine2(w, **kw)
    # raw per-step time at a realistic position (~200: typical prompt + some text)
    eng.tok.fill_(1000); eng.pos.fill_(200)
    for _ in range(20): eng.step(200)
    t0 = now()
    for _ in range(300): eng.step(200)
    ms = (now() - t0) / 300
    eng.k.zero_(); eng.v.zero_()
    same = sum(eng.transcribe(e)[1] == r for e, r in zip(embs, ref))
    print(f"{name:45s} decode {ms:5.3f} ms/tok   same-as-eager {same}/10   (setup {eng.setup_s:5.1f}s)", flush=True)
    del eng; torch.cuda.empty_cache()
