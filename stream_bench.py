"""Streaming benchmark: CONC concurrent real-time streams, kept full (each stream starts its next clip as soon as its
transcript is ready), until every clip in CLIP_DIR has been transcribed once. Everything runs in one process
(no network / VAD). TTFS = time the final transcript is ready - time the clip's audio ended.
Also prints the TTFS breakdown (wait / encode / prefill / decode).   usage: python stream_bench.py 256 <clip_dir>"""
import sys, os, time, glob, math, random, json, torch, soundfile as sf
import torch.nn.functional as F
from mel import mel_filters
from encoder import load_weights
from decoder import build_prompt, AUDIO_PAD, EOS, P, tok
from stream_encoder import StreamEncoder, window_tokens, WIN_SAMPLES, CTX, FRAMES
from batch_lm import BatchLM

CONC, CLIPDIR = int(sys.argv[1]), sys.argv[2]
DECODE_STEPS_PER_ITER = 4
USE_CTC = os.environ.get("CTC", "0") == "1"        # CTC-draft speculative decoding
MAX_DRAFT, VERIFY_BMAX = 64, 32
MAX_TEXT = int(os.environ.get("MAX_TEXT", 200))      # max text tokens per utterance (raise for long files)
BUCKETS = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 256) if b <= max(CONC, 1) * 2][:9]
random.seed(0)
w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
files = sorted(glob.glob(CLIPDIR + "/audio/*.wav"))
clips = [torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda() for f in files]
ids = build_prompt(10); a0 = int((ids == AUDIO_PAD).nonzero()[0])
PREFIX, SUFFIX = E[ids[:a0].cuda()].clone(), E[ids[a0 + 10:].cuda()].clone()
CTC_W, CLS2TOK, BLANK = None, None, None
if USE_CTC:
    from safetensors.torch import load_file
    _d = os.environ.get("RUMBLE_DIR", "rumble")
    _sd = load_file(os.path.join(_d, "ctc/ctc_head.safetensors"), device="cuda")
    _voc = json.load(open(os.path.join(_d, "ctc/ctc_vocab.json")))
    CTC_W = (_sd["weight"].to(torch.bfloat16).contiguous(), _sd["bias"].to(torch.bfloat16))
    CLS2TOK, BLANK = _voc["token_ids"], _voc["blank"]
IM_END = 99564
SPEC_T = 16                                            # tokens per speculative decode round (1 real + 15 draft)
def ctc_draft(frames):
    """greedy CTC -> text -> capitalised, re-tokenised with the decoder's tokenizer, + <|im_end|>"""
    out, prev = [], None
    for c in frames:
        if c != prev and c != BLANK: out.append(CLS2TOK[c])
        prev = c
    t = tok.decode(out).strip()
    if not t: return [IM_END]
    t = t[0].upper() + t[1:]
    if t[-1] not in ".?!": t += "."                  # the decoder almost always ends with punctuation
    return tok.encode(t, add_special_tokens=False).ids + [IM_END]
def propose(s):
    """find the token about to be fed (s.cur) in the draft near the pointer; propose what follows it"""
    d, c = s.draft, s.cur
    best = None
    for m in range(max(0, s.dp - 3), min(len(d), s.dp + 8)):
        if d[m] == c and (best is None or abs(m - s.dp) < abs(best - s.dp)): best = m
    if best is None: return d[s.dp: s.dp + SPEC_T - 1]      # decoder inserted a token: assume the draft resumes here
    s.dp = best + 1
    return d[best + 1: best + SPEC_T]
print(f"CTC draft: {USE_CTC}", flush=True)
print(f"prompt prefix {PREFIX.shape[0]} tok, suffix {SUFFIX.shape[0]} tok; {len(clips)} clips; conc {CONC}", flush=True)

t0 = time.time(); encs, pool = {}, None
for B in BUCKETS:
    encs[B] = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton", pool=pool, ctc=CTC_W); pool = encs[B].pool
print(f"encoder graphs {BUCKETS} ready in {time.time()-t0:.0f}s", flush=True)
_kvp = os.environ.get("KV_PAGES")                      # paged KV pool size (default: same memory as fixed slots)
lm = BatchLM(w, slots=CONC + 1, maxlen=int(os.environ.get("MAXLEN", 512)), pages=int(_kvp) if _kvp else None); SCRATCH = CONC
t0 = time.time()
for B in BUCKETS:
    for T in (1, 16, 104, 128):
        lm.run([torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)] * B, [SCRATCH] * B, [0] * B)
for B in BUCKETS: lm.capture_decode(B)
if USE_CTC:
    for B in [b for b in BUCKETS if b <= VERIFY_BMAX]:
        for T in lm.VT:
            lm.verify([torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)] * B, [SCRATCH] * B, [0] * B)
torch.cuda.synchronize(); print(f"decoder graphs ready in {time.time()-t0:.0f}s", flush=True)


class Stream:
    def __init__(self, slot): self.slot = slot
    def start(self, ci, t0):
        self.ci, self.a, self.t0 = ci, clips[ci], t0
        self.n = self.a.shape[0]; self.dur = self.n / 16000; self.TF = self.n // 160
        self.W = max(1, math.ceil(self.TF / FRAMES))
        self.enc_w, self.queue, self.pos, self.rmax = 0, [], 0, -1e30
        self.phase, self.text, self.cur, self.padded = "wait", [], None, None
        self.frames, self.draft, self.acc, self.dp, self.rounds = [], [], 0, 0, 0
    def avail(self, now): return int(min(self.n, max(0.0, now - self.t0) * 16000))
    def ended(self, now): return now >= self.t0 + self.dur
    def window_ready(self, now):
        if self.enc_w >= self.W or self.phase == "wait": return False
        if self.ended(now): return True
        nf = min(FRAMES, self.TF - self.enc_w * FRAMES)
        return nf == FRAMES and self.avail(now) >= (self.enc_w + 1) * WIN_SAMPLES + CTX and self.enc_w < self.W - 1
    def window_buf(self, now):
        wi, s0 = self.enc_w, self.enc_w * WIN_SAMPLES
        if self.ended(now):
            if self.padded is None: self.padded = F.pad(self.a[None, None], (CTX, CTX), mode="reflect")[0, 0]
            seg = self.padded[s0:s0 + WIN_SAMPLES + 2 * CTX]
        else:
            left = self.a[1:CTX + 1].flip(0) if wi == 0 else self.a[s0 - CTX:s0]
            seg = torch.cat([left, self.a[s0:s0 + WIN_SAMPLES + CTX]])
        return seg, min(FRAMES, self.TF - wi * FRAMES)

streams = [Stream(i) for i in range(CONC)]
next_clip = 0
def take_clip():
    global next_clip
    if next_clip >= len(clips): return None
    c = next_clip; next_clip += 1; return c

T_BEGIN = time.perf_counter()
for s in streams: s.start(take_clip(), T_BEGIN + random.uniform(0, 10.0))
idle = set()
results, busy = [], {"enc": 0.0, "pre": 0.0, "dec": 0.0}
dec_ids, dec_B = [], 1
dec_batch_sizes, it = [], 0
def now(): return time.perf_counter()

while len(idle) < CONC:
    it += 1; worked = False
    t = now()
    for s in streams:
        if s in idle: continue
        if s.phase == "wait" and t >= s.t0: s.phase = "prefix"
    # ---- 1. encoder: all streams with a ready window, batched ----
    ready = [s for s in streams if s not in idle and s.window_ready(t)]
    for c0 in range(0, len(ready), 256):
        grp = ready[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(grp)); e = encs[B]
        t1 = now(); nfs = []
        for s in grp:
            if s.ended(t) and s.enc_w == s.W - 1: s.t_enc0 = t1; s.enc_B = B
        for j, s in enumerate(grp):
            seg, nf = s.window_buf(t)
            e.audio[j, :seg.shape[0]] = seg; e.audio[j, seg.shape[0]:] = 0
            e.rmax[j] = s.rmax; e.nframes[j] = nf; e.ntok[j] = window_tokens(nf); nfs.append(nf)
        for j in range(len(grp), B): e.nframes[j] = FRAMES; e.ntok[j] = 104
        o = e.run(); emb, mx = o[0], o[1]; mxl = mx.tolist()
        ctcl = o[2][:len(grp)].tolist() if USE_CTC else None
        for j, s in enumerate(grp):
            nt = window_tokens(nfs[j]); final = s.enc_w == s.W - 1
            s.queue.append((emb[j, :nt].clone(), final)); s.rmax = mxl[j]; s.enc_w += 1
            if USE_CTC: s.frames.extend(ctcl[j][:nt])
        torch.cuda.synchronize(); te = now(); busy["enc"] += te - t1; worked = True
        for s in grp:
            if getattr(s, 't_enc0', None) == t1: s.t_enc1 = te
    # ---- 2. prefill: prompt starts / full windows / final tails (grouped by size) ----
    groups = {"prefix": [], "win": [], "final": []}
    for s in streams:
        if s in idle: continue
        if s.phase == "prefix": groups["prefix"].append((s, PREFIX))
        elif s.phase == "audio" and s.queue:
            x, final = s.queue.pop(0)
            if final and USE_CTC:
                s.dfull = ctc_draft(s.frames); s.draft = s.dfull[:max(0, min(MAX_DRAFT, lm.M - s.pos - x.shape[0] - SUFFIX.shape[0] - 8,
                                                          192 - x.shape[0] - SUFFIX.shape[0]))]
                s.nbase = x.shape[0] + SUFFIX.shape[0]
                xs = [x, SUFFIX] + ([E[torch.tensor(s.draft, device="cuda")]] if s.draft else [])
                groups["final"].append((s, torch.cat(xs)))
            else:
                groups["final" if final else "win"].append((s, torch.cat([x, SUFFIX]) if final else x))
    for kind in ("prefix", "win", "final"):
        g = groups[kind]
        CH = VERIFY_BMAX if (kind == "final" and USE_CTC) else 256
        for c0 in range(0, len(g), CH):
            grp = g[c0:c0 + CH]; B = next(b for b in BUCKETS if b >= len(grp)); pad = B - len(grp)
            t1 = now()
            if kind == 'final':
                for s, _ in grp: s.t_pre0 = t1; s.pre_B = B
            fn = lm.verify if (kind == "final" and USE_CTC) else lm.run
            out = fn([x for _, x in grp] + [grp[0][1]] * pad, [s.slot for s, _ in grp] + [SCRATCH] * pad,
                     [s.pos for s, _ in grp] + [0] * pad).tolist()
            tp = now(); busy["pre"] += tp - t1; worked = True
            if kind == 'final':
                for s, _ in grp: s.t_pre1 = tp
            for j, (s, x) in enumerate(grp):
                if kind == "final" and USE_CTC:              # accept the longest draft prefix the decoder agrees with
                    preds = out[j][s.nbase - 1: s.nbase + len(s.draft)]
                    k = 0
                    while k < len(s.draft) and preds[k] == s.draft[k] and preds[k] not in EOS: k += 1
                    s.text, s.cur, s.acc, s.dp = list(s.draft[:k]), preds[k], k, k
                    s.draft = s.dfull                         # later rounds draw from the full draft, not the first-pass slice
                    s.pos += s.nbase + k; s.phase = "decode"; continue
                s.pos += x.shape[0]
                if kind == "prefix": s.phase = "audio"
                elif kind == "final": s.phase, s.cur = "decode", out[j]
    # ---- 3. decode fast path: up to DECODE_STEPS_PER_ITER graph replays ----
    done = []
    for _step in range(DECODE_STEPS_PER_ITER if USE_CTC else 0):      # speculative rounds against the CTC draft
        live = []
        for s in streams:
            if s.phase != "decode" or s in done: continue
            if s.cur in EOS or len(s.text) >= MAX_TEXT: done.append(s)
            else: live.append(s)
        if not live: break
        t1 = now()
        for c0 in range(0, len(live), VERIFY_BMAX):
            grp = live[c0:c0 + VERIFY_BMAX]; B = next(b for b in BUCKETS if b >= len(grp)); pad = B - len(grp)
            props = [propose(s) for s in grp]
            xs = [E[torch.tensor([s.cur] + p, device="cuda")] for s, p in zip(grp, props)]
            out = lm.verify(xs + [xs[0]] * pad, [s.slot for s in grp] + [SCRATCH] * pad, [s.pos for s in grp] + [0] * pad).tolist()
            for j, (s, p) in enumerate(zip(grp, props)):
                preds = out[j]; s.text.append(s.cur); k = 0
                while k < len(p) and p[k] == preds[k] and preds[k] not in EOS: k += 1
                s.text.extend(p[:k]); s.cur = preds[k]; s.pos += 1 + k; s.dp += k; s.rounds += 1
        busy["dec"] += now() - t1; dec_batch_sizes.append(len(live)); worked = True
    for _step in range(0 if USE_CTC else DECODE_STEPS_PER_ITER):
        live = []
        for s in streams:
            if s.phase != "decode" or s in done: continue
            if s.cur in EOS or len(s.text) >= MAX_TEXT: done.append(s)
            else: live.append(s)
        if not live: break
        if [id(s) for s in live] != dec_ids:                    # membership changed -> rewrite GPU rows once
            dec_ids = [id(s) for s in live]
            dec_B = next(b for b in BUCKETS if b >= len(live))
            lm.set_decode_rows(dec_B, [s.cur for s in live], [s.slot for s in live], [s.pos for s in live], SCRATCH)
        for s in live: s.text.append(s.cur)
        t1 = now()
        out = lm.decode_step(dec_B)[:len(live)].tolist()
        busy["dec"] += now() - t1; dec_batch_sizes.append(len(live)); worked = True
        for j, s in enumerate(live): s.pos += 1; s.cur = out[j]
    tf = now()
    active = CONC - len(idle)
    for s in done:
        speech_end = s.t0 + s.dur
        results.append(dict(clip=s.ci, dur=s.dur, ttfs=(tf - speech_end) * 1000, ntok=len(s.text), text=s.text,
                            active=active, t=tf - T_BEGIN,
                            wait=(s.t_enc0 - speech_end) * 1000, enc=(s.t_enc1 - s.t_enc0) * 1000, gap1=(s.t_pre0 - s.t_enc1) * 1000,
                            pre=(s.t_pre1 - s.t_pre0) * 1000, dec=(tf - s.t_pre1) * 1000, enc_B=s.enc_B, pre_B=s.pre_B,
                            ndraft=len(s.draft), acc=s.acc, draft=list(s.draft), rounds=s.rounds))
        c = take_clip()
        if c is None: idle.add(s); s.phase = "idle"; continue
        s.start(c, tf)                                # client immediately sends its next utterance
        s.phase = "prefix"
    if not worked: time.sleep(0.0005)

wall = now() - T_BEGIN
def report(name, rs):
    lat = sorted(r["ttfs"] for r in rs)
    if not lat: print(name, "none"); return
    pct = lambda p: lat[min(len(lat) - 1, int(p / 100 * len(lat)))]
    print(f"{name}: {len(lat)} utterances | TTFS ms  p50 {pct(50):.0f}  p90 {pct(90):.0f}  p95 {pct(95):.0f}  p99 {pct(99):.0f}  max {lat[-1]:.0f}  mean {sum(lat)/len(lat):.0f}")
print(f"\n=== {len(results)} clips ({sum(r['dur'] for r in results)/3600:.2f} h audio) transcribed in {wall:.0f} s wall, {CONC} concurrent real-time streams ===")
report("ALL clips", results)
report(f"steady state (all {CONC} streams busy)", [r for r in results if r["active"] == CONC and r["t"] > 15])
print(f"KV pool: {lm.NP} pages x 32 pos ({lm.NP*32*57344/2**30:.1f} GB), peak used {lm.peak_pages} pages ({lm.peak_pages*32*57344/2**30:.1f} GB)")
print(f"GPU loop time share: encoder {busy['enc']/wall*100:.1f}%  prefill {busy['pre']/wall*100:.1f}%  decode {busy['dec']/wall*100:.1f}%   loop iterations {it}")
if dec_batch_sizes:
    d = sorted(dec_batch_sizes); print(f"decode batch size: mean {sum(d)/len(d):.1f}  p50 {d[len(d)//2]}  max {d[-1]}")
json.dump(results, open(f"stream_results_{CONC}{'_ctc' if USE_CTC else ''}.json", "w"))

import statistics as st
R = [r for r in results if r["active"] == CONC and r["t"] > 15]
def q(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
print("\nTTFS breakdown (steady state), ms:   p50 / p90 / p99 / mean")
for k in ("wait", "enc", "gap1", "pre", "dec", "ttfs"):
    v = [r[k] for r in R]; print(f"  {k:5s} {q(v,.5):6.1f} {q(v,.9):6.1f} {q(v,.99):6.1f} {st.mean(v):6.1f}")
v = [r["ntok"] for r in R]; print(f"  text tokens: p50 {q(v,.5)} p90 {q(v,.9)} p99 {q(v,.99)} mean {st.mean(v):.1f}")
v = [r["dec"] / max(r["ntok"], 1) for r in R]; print(f"  decode ms per token (incl. interleaving): p50 {q(v,.5):.2f} p90 {q(v,.9):.2f} mean {st.mean(v):.2f}")
slow = sorted(R, key=lambda r: -r["ttfs"])[:int(len(R) * .01) + 1]
print("  slowest 1%: mean " + "  ".join(f"{k} {st.mean([r[k] for r in slow]):.0f}" for k in ("wait", "enc", "gap1", "pre", "dec", "ntok")) + f"  enc_B {st.mean([r['enc_B'] for r in slow]):.0f} pre_B {st.mean([r['pre_B'] for r in slow]):.0f}")
if USE_CTC:
    full = sum(1 for r in R if r["acc"] == r["ndraft"] and r["ntok"] == r["acc"])
    print(f"  CTC draft: len p50 {q([r['ndraft'] for r in R],.5)}  accepted mean {st.mean([r['acc'] for r in R]):.1f} / {st.mean([r['ndraft'] for r in R]):.1f}"
          f"  accepted fraction of output {sum(r['acc'] for r in R)/max(1,sum(r['ntok'] for r in R))*100:.1f}%"
          f"  fully accepted (0 decode steps) {full/len(R)*100:.1f}%")
    print(f"  decode rounds after the draft verify: p50 {q([r['rounds'] for r in R],.5)}  p90 {q([r['rounds'] for r in R],.9)}  p99 {q([r['rounds'] for r in R],.99)}  mean {st.mean([r['rounds'] for r in R]):.1f}")
