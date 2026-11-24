"""Offline batch throughput (RTFx) on one-minute files, like Baseten's batch number.
Files: Pipecat clips concatenated (in sorted order) and cut into 60 s pieces.
Waves of up to 256 files: window k of every file is encoded in one batch, then prefilled into each file's KV slot;
then all files decode together, either plain greedy (fast decode path) or with the CTC draft (verify rounds).
Timing starts with the audio already on the GPU (mel included).    usage: python batch_bench.py <clip_dir> [seconds_per_file | 0 = use files as they are]   env: WAVE, MAX_NEW, SPEC_T"""
import sys, os, time, glob, json, math, torch, soundfile as sf
import torch.nn.functional as F
from mel import mel_filters
from encoder import load_weights
from decoder import build_prompt, AUDIO_PAD, EOS, P, tok
from stream_encoder import StreamEncoder, window_tokens, WIN_SAMPLES, CTX, FRAMES
from batch_lm import BatchLM

CLIPDIR = sys.argv[1]
FILE_S = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
WAVE = int(os.environ.get("WAVE", 256))
SPEC_T = int(os.environ.get("SPEC_T", 32))            # tokens per verify round (1 real + SPEC_T-1 draft)
MAX_NEW = int(os.environ.get("MAX_NEW", 600))
BUCKETS = tuple(b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256) if b <= WAVE)

w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
# ---- one-minute files ----
paths = sorted(glob.glob(CLIPDIR + "/audio/*.wav"))
if FILE_S > 0:                                         # concatenate and cut into FILE_S pieces
    audio = torch.cat([torch.from_numpy(sf.read(f, dtype="float32")[0]) for f in paths])
    L = int(FILE_S * 16000)
    files = [audio[i:i + L].cuda() for i in range(0, audio.shape[0] - L + 1, L)]
    REF = None
else:                                                  # use files as they are (+ reference text from meta*.jsonl)
    files = [torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda() for f in paths]
    meta = {}
    for m in glob.glob(CLIPDIR + "/meta*.jsonl"):
        for line in open(m): r = json.loads(line); meta[r["file"]] = r["text"]
    REF = [meta.get(os.path.basename(f)) for f in paths]
    FILE_S = max(a.shape[0] for a in files) / 16000
total_s = sum(a.shape[0] for a in files) / 16000
print(f"{len(files)} files, {total_s/3600:.2f} h audio (max {max(a.shape[0] for a in files)/16000:.0f} s), wave {WAVE}", flush=True)

# ---- CTC head ----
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

# ---- graphs ----
t0 = time.time(); encs, pool = {}, None
for B in BUCKETS:
    encs[B] = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton", pool=pool, ctc=CTC_W); pool = encs[B].pool
print(f"encoder graphs ready in {time.time()-t0:.0f}s", flush=True)
maxlen = 12 + math.ceil(FILE_S * 13) + 9 + MAX_NEW + SPEC_T + 16
lm = BatchLM(w, slots=WAVE + 1, maxlen=maxlen); SCRATCH = WAVE
t0 = time.time()
z = lambda T: torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)
for B in BUCKETS:
    for T in (1, 16, 104, 128): lm.run([z(T)] * B, [SCRATCH] * B, [0] * B)
    lm.capture_decode(B)
    lm.verify([z(SPEC_T)] * B, [SCRATCH] * B, [0] * B)
torch.cuda.synchronize(); print(f"decoder graphs ready in {time.time()-t0:.0f}s  (KV maxlen {maxlen})", flush=True)


def run_wave(fs, use_ctc, stats):
    n = len(fs)
    pad = [F.pad(a[None, None], (CTX, CTX), mode="reflect")[0, 0] for a in fs]
    TF = [a.shape[0] // 160 for a in fs]; W = [max(1, math.ceil(t / FRAMES)) for t in TF]
    rmax, pos, frames, cur = [-1e30] * n, [0] * n, [[] for _ in range(n)], [None] * n
    for wi in range(max(W)):
        act = [i for i in range(n) if wi < W[i]]
        B = next(b for b in BUCKETS if b >= len(act)); e = encs[B]; nfs = []
        for j, i in enumerate(act):
            seg = pad[i][wi * WIN_SAMPLES: wi * WIN_SAMPLES + WIN_SAMPLES + 2 * CTX]
            e.audio[j, :seg.shape[0]] = seg; e.audio[j, seg.shape[0]:] = 0
            nf = min(FRAMES, TF[i] - wi * FRAMES); nfs.append(nf)
            e.rmax[j] = rmax[i]; e.nframes[j] = nf; e.ntok[j] = window_tokens(nf)
        for j in range(len(act), B): e.nframes[j] = FRAMES; e.ntok[j] = 104
        torch.cuda.synchronize(); ta = time.perf_counter()
        emb, mx, ctc = e.run(); mxl = mx.tolist(); ctcl = ctc[:len(act)].tolist()
        xs = []
        for j, i in enumerate(act):
            nt = window_tokens(nfs[j]); rmax[i] = mxl[j]; frames[i].extend(ctcl[j][:nt])
            parts = ([PREFIX] if wi == 0 else []) + [emb[j, :nt]] + ([SUFFIX] if wi == W[i] - 1 else [])
            xs.append(torch.cat(parts))
        tb = time.perf_counter(); stats["enc"] += tb - ta
        out = lm.run(xs + [xs[0]] * (B - len(act)), act + [SCRATCH] * (B - len(act)), [pos[i] for i in act] + [0] * (B - len(act))).tolist()
        for j, i in enumerate(act):
            pos[i] += xs[j].shape[0]
            if wi == W[i] - 1: cur[i] = out[j]
        stats["pre"] += time.perf_counter() - tb
    text = [[] for _ in range(n)]
    if not use_ctc:                                                    # plain greedy, fast decode path
        alive = [i for i in range(n) if cur[i] not in EOS]
        while alive:
            B = next(b for b in BUCKETS if b >= len(alive))
            lm.set_decode_rows(B, [cur[i] for i in alive], alive, [pos[i] for i in alive], SCRATCH)
            for _ in range(4):
                for i in alive: text[i].append(cur[i])
                o = lm.decode_step(B)[:len(alive)].tolist(); stats["passes"] += 1
                for j, i in enumerate(alive): pos[i] += 1; cur[i] = o[j]
                if any(cur[i] in EOS or len(text[i]) >= MAX_NEW for i in alive): break
            alive = [i for i in alive if cur[i] not in EOS and len(text[i]) < MAX_NEW]
        return text
    draft = [ctc_draft(f) for f in frames]; dp = [0] * n            # CTC draft: verify rounds of SPEC_T tokens
    alive = [i for i in range(n) if cur[i] not in EOS]
    while alive:
        B = next(b for b in BUCKETS if b >= len(alive)); props = []
        for i in alive:
            d, c, best = draft[i], cur[i], None
            for m in range(max(0, dp[i] - 3), min(len(d), dp[i] + 8)):
                if d[m] == c and (best is None or abs(m - dp[i]) < abs(best - dp[i])): best = m
            if best is None: props.append(d[dp[i]: dp[i] + SPEC_T - 1])
            else: dp[i] = best + 1; props.append(d[best + 1: best + SPEC_T])
        xs = [E[torch.tensor([cur[i]] + p, device="cuda")] for i, p in zip(alive, props)]
        o = lm.verify(xs + [xs[0]] * (B - len(alive)), alive + [SCRATCH] * (B - len(alive)),
                      [pos[i] for i in alive] + [0] * (B - len(alive))).tolist(); stats["passes"] += 1
        for j, (i, p) in enumerate(zip(alive, props)):
            pr = o[j]; text[i].append(cur[i]); k = 0
            while k < len(p) and p[k] == pr[k] and pr[k] not in EOS: k += 1
            text[i].extend(p[:k]); cur[i] = pr[k]; pos[i] += 1 + k; dp[i] += k
        alive = [i for i in alive if cur[i] not in EOS and len(text[i]) < MAX_NEW]
    return text


results = {}
for mode in ("greedy", "ctc"):
    stats = {"passes": 0, "enc": 0.0, "pre": 0.0}; outs = []
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for c0 in range(0, len(files), WAVE):
        outs += run_wave(files[c0:c0 + WAVE], mode == "ctc", stats)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    results[mode] = outs
    ntok = sum(len(t) for t in outs)
    print(f"[{mode:6s}] {total_s/3600:.2f} h in {dt:.1f} s  ->  RTFx {total_s/dt:,.0f}   "
          f"({ntok} text tokens, {ntok/dt:,.0f} tok/s, {stats['passes']} decode passes)  enc {stats['enc']:.1f}s pre {stats['pre']:.1f}s dec {dt-stats['enc']-stats['pre']:.1f}s", flush=True)
same = sum(a == b for a, b in zip(results["greedy"], results["ctc"]))
print(f"ctc vs greedy: identical transcripts {same}/{len(files)}")
print("sample:", tok.decode(results["ctc"][0])[:300])

if REF is not None:                                    # WER vs the TTS reference text
    import re
    norm = lambda x: re.sub(r"[^a-z0-9' ]", " ", x.lower()).split()
    def edits(r, h):
        d = list(range(len(h) + 1))
        for i in range(1, len(r) + 1):
            p, d[0] = d[0], i
            for j in range(1, len(h) + 1):
                p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
        return d[len(h)]
    for mode in ("greedy", "ctc"):
        e = n = 0
        for ref, hyp in zip(REF, results[mode]):
            if ref is None: continue
            a, b = norm(ref), norm(tok.decode(hyp)); e += edits(a, b); n += len(a)
        print(f"[{mode:6s}] WER vs TTS reference text: {e/max(n,1)*100:.2f}%  ({n} ref words)")
