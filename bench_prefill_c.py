import glob, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import build_prompt, AUDIO_PAD, KVCache, forward, P
from batch_lm import BatchLM as BatchPrefill

w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
files = sorted(glob.glob("/home/riftuser/r8/pipecat1000/audio/*.wav"))

# ---------- correctness: staged batched prefill == one full prefill ----------
NCLIP = 24
seqs, ref_tok = [], []
with torch.no_grad():
    for f in files[:NCLIP]:
        a = torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda()
        emb = encode(log_mel(a, fb), w)
        ids = build_prompt(emb.shape[0]).cuda()
        x = E[ids].clone(); x[ids == AUDIO_PAD] = emb
        ref_tok.append(int(forward(x, w, KVCache()).argmax(-1)))      # stage-0 eager single-stream prefill
        a0 = int((ids == AUDIO_PAD).nonzero()[0]); a1 = a0 + emb.shape[0]
        segs = [x[:a0]]                                                  # prompt start (up to <|audio_start|>)
        k = a0
        while a1 - k >= 104:                                             # full 8 s windows
            segs.append(x[k:k + 104]); k += 104
        segs.append(x[k:])                                               # last partial window + closing tokens
        seqs.append(segs)

bp = BatchPrefill(w)
first = [None] * NCLIP
pos = [0] * NCLIP; nxt = [0] * NCLIP
rounds = 0
while any(nxt[i] < len(seqs[i]) for i in range(NCLIP)):
    act = [i for i in range(NCLIP) if nxt[i] < len(seqs[i])]
    out = bp.run([seqs[i][nxt[i]] for i in act], act, [pos[i] for i in act], mode="graph")
    for j, i in enumerate(act):
        pos[i] += seqs[i][nxt[i]].shape[0]; nxt[i] += 1
        if nxt[i] == len(seqs[i]): first[i] = int(out[j])
    rounds += 1
same = sum(a == b for a, b in zip(first, ref_tok))
print(f"correctness: {NCLIP} clips, {rounds} batched rounds, first token same as single full prefill: {same}/{NCLIP}", flush=True)
del bp; torch.cuda.empty_cache()

# ---------- speed: B streams x one 104-token window ----------
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
bp = BatchPrefill(w)
xw = torch.randn(104, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
print(f"\n{'B':>4s} | {'eager':>8s} {'graph':>8s} | graph ms/stream | capture", flush=True)
for B in (1, 8, 32, 64, 128, 256):
    xs, sl, st = [xw] * B, list(range(B)), [20] * B
    for _ in range(2): bp.run(xs, sl, st, "eager")
    t0 = now(); [bp.run(xs, sl, st, "eager") for _ in range(5)]; te = (now() - t0) / 5
    t0 = time.time(); bp.run(xs, sl, st, "graph"); cap = time.time() - t0
    for _ in range(3): bp.run(xs, sl, st, "graph")
    t0 = now(); [bp.run(xs, sl, st, "graph") for _ in range(10)]; tg = (now() - t0) / 10
    print(f"{B:4d} | {te:8.2f} {tg:8.2f} | {tg/B:15.3f} | {cap:5.1f}s", flush=True)
