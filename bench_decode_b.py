import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import build_prompt, AUDIO_PAD, EOS, P, tok
from batch_lm import BatchLM
from fast3 import Engine3

w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
files = sorted(glob.glob("/home/riftuser/r8/pipecat1000/audio/*.wav"))
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
SCRATCH = 256                                       # extra slot used by padding rows

def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000


def batched_transcribe(lm, embs, max_new=200):
    """embs: list of audio embeddings. Staged batched prefill (prompt start / 104-token windows / tail), then batched greedy decode."""
    n = len(embs)
    segs = []
    for e in embs:
        ids = build_prompt(e.shape[0]).cuda()
        x = E[ids].clone(); x[ids == AUDIO_PAD] = e
        a0 = int((ids == AUDIO_PAD).nonzero()[0]); a1 = a0 + e.shape[0]
        s, k = [x[:a0]], a0
        while a1 - k >= 104: s.append(x[k:k + 104]); k += 104
        s.append(x[k:]); segs.append(s)
    pos, nxt, cur = [0] * n, [0] * n, [None] * n
    t0 = now()
    while any(nxt[i] < len(segs[i]) for i in range(n)):                # ---- batched prefill rounds
        act = [i for i in range(n) if nxt[i] < len(segs[i])]
        out = lm.run([segs[i][nxt[i]] for i in act], act, [pos[i] for i in act]).tolist()
        for j, i in enumerate(act):
            pos[i] += segs[i][nxt[i]].shape[0]; nxt[i] += 1
            if nxt[i] == len(segs[i]): cur[i] = out[j]
    t1 = now()
    texts, alive, steps, step_ms = [[] for _ in range(n)], [i for i in range(n) if cur[i] not in EOS], 0, []
    while alive:                                                        # ---- batched decode steps
        for i in alive: texts[i].append(cur[i])
        B = next(b for b in BUCKETS if b >= len(alive))
        pad = B - len(alive)
        xs = [E[cur[i]][None] for i in alive] + [E[0][None]] * pad
        sl = alive + [SCRATCH] * pad
        st = [pos[i] for i in alive] + [0] * pad
        s0 = now()
        out = lm.run(xs, sl, st).tolist()
        step_ms.append((len(alive), now() - s0))
        nxt_alive = []
        for j, i in enumerate(alive):
            pos[i] += 1; cur[i] = out[j]
            if cur[i] not in EOS and len(texts[i]) < max_new: nxt_alive.append(i)
        alive = nxt_alive; steps += 1
    t2 = now()
    return texts, t1 - t0, t2 - t1, steps, step_ms


lm = BatchLM(w, slots=257)
# ---------- correctness: 64 clips batched vs single-stream Engine3 ----------
NC = 64
with torch.no_grad():
    embs = [encode(log_mel(torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda(), fb), w) for f in files[:NC]]
eng = Engine3(w)
ref = [eng.transcribe(e)[1] for e in embs]
del eng; torch.cuda.empty_cache()
texts, tp, td, steps, _ = batched_transcribe(lm, embs)
same = sum(a == b for a, b in zip(texts, ref))
print(f"correctness: {NC} clips batched vs single-stream: identical {same}/{NC}", flush=True)
for i, (a, b) in enumerate(zip(texts, ref)):
    if a != b:
        print(f"  clip {i}\n    single : {tok.decode(b)}\n    batched: {tok.decode(a)}")

# ---------- decode step time vs B (context ~200) ----------
print(f"\n{'B':>4s} | step ms | ms per stream-token", flush=True)
for B in (1, 8, 32, 64, 128, 256):
    xs = [E[1000][None]] * B; sl = list(range(B)); st = [200] * B
    for _ in range(3): lm.run(xs, sl, st)
    t0 = now()
    for _ in range(50): lm.run(xs, sl, st)
    ms = (now() - t0) / 50
    print(f"{B:4d} | {ms:7.2f} | {ms/B:8.3f}", flush=True)
