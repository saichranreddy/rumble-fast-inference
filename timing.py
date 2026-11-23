import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import build_prompt, KVCache, forward, AUDIO_PAD, EOS, P

w = load_weights(); fb = mel_filters().cuda()
E = w[P + "embed_tokens.weight"]

def now():
    torch.cuda.synchronize(); return time.perf_counter() * 1000

@torch.no_grad()
def run(a):
    t0 = now()
    mel = log_mel(torch.from_numpy(a).cuda(), fb);                    t1 = now()
    emb = encode(mel, w);                                              t2 = now()
    ids = build_prompt(emb.shape[0]).cuda()
    x = E[ids].clone(); x[ids == AUDIO_PAD] = emb
    cache = KVCache()
    logits = forward(x, w, cache);                                     t3 = now()
    n = 0
    while True:
        t = int(logits.argmax(-1))
        if t in EOS or n >= 256: break
        logits = forward(E[t][None], w, cache); n += 1
    t4 = now()
    return dict(mel=t1-t0, enc=t2-t1, prefill=t3-t2, prompt_len=len(ids), dec=t4-t3, ntok=n, total=t4-t0)

files = sorted(glob.glob("/home/riftuser/r8/clips/*.flac"))
for p in files[:2]: run(sf.read(p, dtype="float32")[0])          # warm-up
print(f"{'clip':22s} {'dur':>5s} {'mel':>6s} {'enc':>6s} {'prefill':>8s} {'(len)':>5s} {'decode':>7s} {'tok':>4s} {'ms/tok':>7s} {'total':>7s}")
for p in files:
    a = sf.read(p, dtype="float32")[0]
    r = run(a)
    print(f"{p.split('/')[-1][:22]:22s} {len(a)/16000:5.1f} {r['mel']:6.1f} {r['enc']:6.1f} {r['prefill']:8.1f} {r['prompt_len']:5d} "
          f"{r['dec']:7.1f} {r['ntok']:4d} {r['dec']/max(r['ntok'],1):7.2f} {r['total']:7.1f}")
