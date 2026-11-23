import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import build_prompt, AUDIO_PAD, EOS
from fast import Engine

w = load_weights(); fb = mel_filters().cuda()
eng = Engine(w, use_graph=True, use_compile=True)

def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000

@torch.no_grad()
def run(a):
    t0 = now()
    mel = log_mel(torch.from_numpy(a).cuda(), fb);           t1 = now()
    emb = encode(mel, w);                                     t2 = now()
    ids = build_prompt(emb.shape[0]).cuda()
    x = eng.E[ids].clone(); x[ids == AUDIO_PAD] = emb
    nxt = eng.prefill(x);                                     t3 = now()
    n, p = 0, len(ids)
    while True:
        t = int(nxt)
        if t in EOS or n >= 256: break
        eng.tok.copy_(nxt); eng.pos.fill_(p); p += 1; n += 1
        nxt = eng.step()
    t4 = now()
    return t1-t0, t2-t1, t3-t2, len(ids), t4-t3, n, t4-t0

files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
for p in files[:2]: run(sf.read(p, dtype="float32")[0])
print(f"{'clip':22s} {'dur':>5s} {'mel':>5s} {'enc':>5s} {'prefill':>7s} {'(len)':>5s} {'decode':>6s} {'tok':>4s} {'ms/tok':>6s} {'total':>6s}")
for p in files:
    a = sf.read(p, dtype="float32")[0]
    m, e, pf, L, d, n, tot = run(a)
    print(f"{p.split('/')[-1][:22]:22s} {len(a)/16000:5.1f} {m:5.1f} {e:5.1f} {pf:7.1f} {L:5d} {d:6.1f} {n:4d} {d/max(n,1):6.2f} {tot:6.1f}")
