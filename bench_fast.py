import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import transcribe as eager_transcribe
from fast import Engine

w = load_weights(); fb = mel_filters().cuda()
files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
embs = []
with torch.no_grad():
    for p in files:
        embs.append(encode(log_mel(torch.from_numpy(sf.read(p, dtype="float32")[0]).cuda(), fb), w))
ref = [eager_transcribe(e, w)[1] for e in embs]

def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000

for name, kw in [("eager(static)", dict(use_graph=False)), ("cudagraph", dict(use_graph=True)),
                 ("compile+cudagraph", dict(use_graph=True, use_compile=True))]:
    t0 = now(); eng = Engine(w, **kw); setup = now() - t0
    eng.transcribe(embs[0])                                     # warm
    tot_dec = tot_tok = tot_pre = 0; match = 0
    for e, r in zip(embs, ref):
        t0 = now(); _, ids = eng.transcribe(e, max_new=0); t1 = now()   # prefill only
        t2 = now(); _, ids = eng.transcribe(e); t3 = now()
        tot_pre += t1 - t0; tot_dec += (t3 - t2) - (t1 - t0); tot_tok += len(ids); match += ids == r
    extra = getattr(eng, "setup_ms", {})
    print(f"{name:18s} setup {setup/1000:6.1f}s {extra and '(warmup %.0f ms, capture %.0f ms)' % (extra['warmup'], extra['capture']) or '':34s}"
          f" prefill avg {tot_pre/len(embs):5.1f} ms | decode {tot_dec/tot_tok:5.2f} ms/tok | same tokens as eager {match}/{len(embs)}")
