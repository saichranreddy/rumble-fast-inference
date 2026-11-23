import torch, time, glob, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import build_prompt, AUDIO_PAD
from fast import Engine
w = load_weights(); fb = mel_filters().cuda()
t0 = time.time(); eng = Engine(w, use_graph=True, use_compile=True)
print("setup %.1fs" % (time.time() - t0), {k: round(v) for k, v in eng.setup_ms.items()})
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
same = 0
for p in sorted(glob.glob("clips/*.flac")):
    a = sf.read(p, dtype="float32")[0]
    with torch.no_grad():
        emb = encode(log_mel(torch.from_numpy(a).cuda(), fb), w)
        ids = build_prompt(emb.shape[0]).cuda(); x = eng.E[ids].clone(); x[ids == AUDIO_PAD] = emb
        r = int(eng.prefill_eager(x))
        ts = []
        for _ in range(5):
            t0 = now(); g = int(eng.prefill(x)); ts.append(now() - t0)
        te = now(); eng.prefill_eager(x); te = now() - te
    same += r == g
    print(f"{p.split('/')[-1][:22]:22s} len {len(ids):3d}  eager {te:5.1f} ms  graph {min(ts):5.2f} ms  first token same: {r == g}")
print("first token match", same, "/10")
