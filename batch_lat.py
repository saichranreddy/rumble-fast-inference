"""Offline request latency at fixed concurrency (like "N concurrent requests"): N files in flight, a new file is admitted
the moment one finishes. Each file = one request with all its audio available. Reports p50/p90/p99 request latency
(admission -> full transcript) and overall RTFx.
Per loop pass: encode up to 256 pending 8 s windows (any files), prefill the next window of every file (in order),
one decode round for every decoding file (CTC-draft verify rounds, or plain greedy with CTC=0).
usage: python batch_lat.py <clip_dir> <concurrency> [<concurrency> ...]      env: CTC (1), SPEC_T (32), MAX_NEW (600)"""
import sys, os, time, glob, json, math, torch, soundfile as sf
import torch.nn.functional as F
from mel import mel_filters
from encoder import load_weights
from decoder import build_prompt, AUDIO_PAD, EOS, P, tok
from stream_encoder import StreamEncoder, window_tokens, WIN_SAMPLES, CTX, FRAMES
from batch_lm import BatchLM

CLIPDIR, CONCS = sys.argv[1], [int(c) for c in sys.argv[2:]]
USE_CTC = os.environ.get("CTC", "1") == "1"
SPEC_T = int(os.environ.get("SPEC_T", 32)); MAX_NEW = int(os.environ.get("MAX_NEW", 600))
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
paths = sorted(glob.glob(CLIPDIR + "/audio/*.wav"))
files = [torch.from_numpy(sf.read(f, dtype="float32")[0]).pin_memory() for f in paths]   # CPU; copied to GPU on admission
total_s = sum(a.shape[0] for a in files) / 16000; max_s = max(a.shape[0] for a in files) / 16000
print(f"{len(files)} files, {total_s/3600:.2f} h audio (mean {total_s/len(files):.0f} s, max {max_s:.0f} s), CTC {USE_CTC}", flush=True)

from safetensors.torch import load_file
_d = os.environ.get("RUMBLE_DIR", "rumble")
_sd = load_file(os.path.join(_d, "ctc/ctc_head.safetensors"), device="cuda")
_voc = json.load(open(os.path.join(_d, "ctc/ctc_vocab.json")))
CTC_W = (_sd["weight"].to(torch.bfloat16).contiguous(), _sd["bias"].to(torch.bfloat16))
CLS2TOK, BLANK, IM_END = _voc["token_ids"], _voc["blank"], 99564
def ctc_draft(frames):
    out, prev = [], None
    for c in frames:
        if c != prev and c != BLANK: out.append(CLS2TOK[c])
        prev = c
    t = tok.decode(out).strip()
    if not t: return [IM_END]
    t = t[0].upper() + t[1:]
    if t[-1] not in ".?!": t += "."
    return tok.encode(t, add_special_tokens=False).ids + [IM_END]
ids = build_prompt(10); a0 = int((ids == AUDIO_PAD).nonzero()[0])
PREFIX, SUFFIX = E[ids[:a0].cuda()].clone(), E[ids[a0 + 10:].cuda()].clone()
win = torch.hann_window(400, device="cuda")
def global_max(a):                                    # whole-file log-mel max (offline normalisation)
    st = torch.stft(a, 400, 160, window=win, return_complex=True)
    return float(torch.clamp(fb @ (st.abs() ** 2), min=1e-10).log10().max())

t0 = time.time(); encs, pool = {}, None
for B in BUCKETS:
    encs[B] = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton", pool=pool, ctc=CTC_W); pool = encs[B].pool
print(f"encoder graphs ready in {time.time()-t0:.0f}s", flush=True)
NMAX = max(CONCS); maxlen = 12 + math.ceil(max_s * 13) + 9 + MAX_NEW + SPEC_T + 16
lm = BatchLM(w, slots=NMAX + 1, maxlen=maxlen); SCRATCH = NMAX
z = lambda T: torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)
for B in BUCKETS:
    if B > max(NMAX, 1) and B > 1: break
    for T in (1, 16, 104, 128): lm.run([z(T)] * B, [SCRATCH] * B, [0] * B)
    lm.verify([z(SPEC_T)] * B, [SCRATCH] * B, [0] * B)
torch.cuda.synchronize(); print(f"decoder graphs ready (KV maxlen {maxlen}, {NMAX} slots)", flush=True)


class Req:
    def __init__(self, fi, slot, t):
        a = files[fi].cuda(non_blocking=True); self.fi, self.slot, self.t0 = fi, slot, t
        self.pad = F.pad(a[None, None], (CTX, CTX), mode="reflect")[0, 0]
        self.TF = a.shape[0] // 160; self.W = max(1, math.ceil(self.TF / FRAMES)); self.gmax = global_max(a)
        self.next_enc, self.ready, self.next_pre, self.frames = 0, {}, 0, {}
        self.pos, self.phase, self.text, self.cur, self.draft, self.dp = 0, "audio", [], None, None, 0

def run(N):
    nxt, reqs, lat, slots = 0, [], [], list(range(N))
    t_begin = time.perf_counter()
    while nxt < len(files) and slots: reqs.append(Req(nxt, slots.pop(), time.perf_counter())); nxt += 1
    while reqs:
        # ---- encode: up to 256 pending windows, oldest requests first ----
        todo = []
        for r in reqs:
            while r.next_enc < r.W and len(todo) < 256: todo.append((r, r.next_enc)); r.next_enc += 1
            if len(todo) >= 256: break
        if todo:
            B = next(b for b in BUCKETS if b >= len(todo)); e = encs[B]; nts = []
            for j, (r, wi) in enumerate(todo):
                seg = r.pad[wi * WIN_SAMPLES: wi * WIN_SAMPLES + WIN_SAMPLES + 2 * CTX]
                e.audio[j, :seg.shape[0]] = seg; e.audio[j, seg.shape[0]:] = 0
                nf = min(FRAMES, r.TF - wi * FRAMES); nts.append(window_tokens(nf))
                e.rmax[j] = r.gmax; e.nframes[j] = nf; e.ntok[j] = nts[-1]
            for j in range(len(todo), B): e.nframes[j] = FRAMES; e.ntok[j] = 104
            emb, _, ctc = e.run(); ctcl = ctc[:len(todo)].tolist()
            for j, (r, wi) in enumerate(todo):
                r.ready[wi] = emb[j, :nts[j]].clone(); r.frames[wi] = ctcl[j][:nts[j]]
        # ---- prefill: next window of every request (in order) ----
        grp = [r for r in reqs if r.phase == "audio" and r.next_pre in r.ready]
        for c0 in range(0, len(grp), 256):
            g = grp[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(g)); xs = []
            for r in g:
                wi = r.next_pre
                xs.append(torch.cat(([PREFIX] if wi == 0 else []) + [r.ready.pop(wi)] + ([SUFFIX] if wi == r.W - 1 else [])))
            out = lm.run(xs + [xs[0]] * (B - len(g)), [r.slot for r in g] + [SCRATCH] * (B - len(g)),
                         [r.pos for r in g] + [0] * (B - len(g))).tolist()
            for j, r in enumerate(g):
                r.pos += xs[j].shape[0]; r.next_pre += 1
                if r.next_pre == r.W:
                    r.phase, r.cur = "decode", out[j]
                    if USE_CTC: r.draft = ctc_draft([c for k in range(r.W) for c in r.frames[k]])
        # ---- decode: one round for every decoding request ----
        dec = [r for r in reqs if r.phase == "decode" and r.cur not in EOS and len(r.text) < MAX_NEW]
        for c0 in range(0, len(dec), 256):
            g = dec[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(g)); props = []
            for r in g:
                if not USE_CTC: props.append([]); continue
                d, c, best = r.draft, r.cur, None
                for m in range(max(0, r.dp - 3), min(len(d), r.dp + 8)):
                    if d[m] == c and (best is None or abs(m - r.dp) < abs(best - r.dp)): best = m
                if best is None: props.append(d[r.dp: r.dp + SPEC_T - 1])
                else: r.dp = best + 1; props.append(d[best + 1: best + SPEC_T])
            xs = [E[torch.tensor([r.cur] + p, device="cuda")] for r, p in zip(g, props)]
            fn = lm.verify if USE_CTC else lm.run
            o = fn(xs + [xs[0]] * (B - len(g)), [r.slot for r in g] + [SCRATCH] * (B - len(g)),
                   [r.pos for r in g] + [0] * (B - len(g))).tolist()
            for j, (r, p) in enumerate(zip(g, props)):
                r.text.append(r.cur)
                if not USE_CTC: r.cur = o[j]; r.pos += 1; continue
                pr = o[j]; k = 0
                while k < len(p) and p[k] == pr[k] and pr[k] not in EOS: k += 1
                r.text.extend(p[:k]); r.cur = pr[k]; r.pos += 1 + k; r.dp += k
        # ---- finish / admit ----
        tnow = time.perf_counter()
        for r in [r for r in reqs if r.phase == "decode" and (r.cur in EOS or len(r.text) >= MAX_NEW)]:
            lat.append((tnow - r.t0, files[r.fi].shape[0] / 16000)); reqs.remove(r); slots.append(r.slot)
            if nxt < len(files): reqs.append(Req(nxt, slots.pop(), tnow)); nxt += 1
    wall = time.perf_counter() - t_begin
    L = sorted(x[0] for x in lat); q = lambda p: L[min(len(L) - 1, int(p * len(L)))]
    print(f"conc {N:4d}: RTFx {total_s/wall:7,.0f} | request latency s  p50 {q(.5):6.2f}  p90 {q(.9):6.2f}  p99 {q(.99):6.2f}  "
          f"max {L[-1]:6.2f}  mean {sum(L)/len(L):6.2f}   ({len(L)} files, wall {wall:.0f} s)", flush=True)

for N in CONCS: run(N)
