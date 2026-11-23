import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import transcribe as eager_transcribe
from fast3 import Engine3
w = load_weights(); fb = mel_filters().cuda()
files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
with torch.no_grad():
    embs = [encode(log_mel(torch.from_numpy(sf.read(p, dtype="float32")[0]).cuda(), fb), w) for p in files]
ref = [eager_transcribe(e, w)[1] for e in embs]
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
for splits in (0, 4, 8):
    eng = Engine3(w, splits=splits)
    row = []
    for p in (100, 200, 400):
        eng.tok.fill_(1000); eng.pos.fill_(p)
        for _ in range(20): eng.step(p)
        t0 = now()
        for _ in range(300): eng.step(p)
        row.append((now() - t0) / 300)
    eng.k.zero_(); eng.v.zero_()
    same = sum(eng.transcribe(e)[1] == r for e, r in zip(embs, ref))
    print(f"splits={splits}:  ms/tok @pos100 {row[0]:.3f}  @pos200 {row[1]:.3f}  @pos400 {row[2]:.3f}   same-as-eager {same}/10", flush=True)
    del eng
