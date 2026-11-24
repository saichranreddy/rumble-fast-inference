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
USE_CTC = os.environ.get("CTC", "0") == "1"                 # CTC draft off by default
SPEC_T = int(os.environ.get("SPEC_T", 32)); MAX_NEW = int(os.environ.get("MAX_NEW", 600))
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
ONE_PREFILL = os.environ.get("ONE_PREFILL", "1") == "1"   # whole file in one prefill call (vs one window per loop pass)
PB = int(os.environ.get("PB", 32))                          # max files per whole-file prefill call
TBUCKETS = (1, 16, 104, 128, 256, 512, 832, 1024)
ENC_PAR = os.environ.get("ENC_PAR", "1") == "1"   # encoder on its own CUDA stream, overlapped with prefill/decode
ENC_DEPTH = int(os.environ.get("ENC_DEPTH", 2))      # encoder batches in flight
w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
paths = sorted(glob.glob(CLIPDIR + "/audio/*.wav"))
files = [torch.from_numpy(sf.read(f, dtype="float32")[0]).pin_memory() for f in paths]   # CPU; copied to GPU on admission
total_s = sum(a.shape[0] for a in files) / 16000; max_s = max(a.shape[0] for a in files) / 16000
print(f"{len(files)} files, {total_s/3600:.2f} h audio (mean {total_s/len(files):.0f} s, max {max_s:.0f} s), CTC {USE_CTC}, ENC_PAR {ENC_PAR}", flush=True)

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
def global_max(a):                                    # whole-file log-mel max (offline normalisation), stays on the GPU
    st = torch.stft(a, 400, 160, window=win, return_complex=True)
    return torch.clamp(fb @ (st.abs() ** 2), min=1e-10).log10().max()

t0 = time.time(); encs, pool = {}, None
for B in BUCKETS:
    encs[B] = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton", pool=pool, ctc=CTC_W if USE_CTC else None); pool = encs[B].pool
print(f"encoder graphs ready in {time.time()-t0:.0f}s", flush=True)
t_needed_min = 12 + 9 + 1
NMAX = max(CONCS); maxlen = 12 + math.ceil(max_s * 13) + 9 + MAX_NEW + SPEC_T + 16
lm = BatchLM(w, slots=NMAX + 1, maxlen=maxlen, tbuckets=TBUCKETS if ONE_PREFILL else (1, 16, 104, 128)); SCRATCH = NMAX
PROMPT_MAX = 12 + math.ceil(max_s * 13) + 9
assert not ONE_PREFILL or PROMPT_MAX <= max(TBUCKETS), f"file prompt {PROMPT_MAX} > {max(TBUCKETS)} tokens"
z = lambda T: torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)
for B in BUCKETS:
    if B > max(NMAX, 1) and B > 1: break
    for T in (1, 16, 104, 128): lm.run([z(T)] * B, [SCRATCH] * B, [0] * B)
    if ONE_PREFILL and B <= PB:
        for T in [t for t in TBUCKETS if t > 128 and t >= 0]:
            if t_needed_min <= T <= lm.T_for(PROMPT_MAX): lm.run([z(T)] * B, [SCRATCH] * B, [0] * B)
    if USE_CTC: lm.verify([z(SPEC_T)] * B, [SCRATCH] * B, [0] * B)
torch.cuda.synchronize(); print(f"decoder graphs ready (KV maxlen {maxlen}, {NMAX} slots)", flush=True)


ENC_S = torch.cuda.Stream() if ENC_PAR else torch.cuda.current_stream()
LM_S = torch.cuda.current_stream()

class Req:
    def __init__(self, fi, slot, t):
        self.fi, self.slot, self.t0 = fi, slot, t
        with torch.cuda.stream(ENC_S):                 # audio upload + padding + loudness max on the encoder lane
            a = files[fi].cuda(non_blocking=True)
            self.pad = F.pad(a[None, None], (CTX, CTX), mode="reflect")[0, 0]
            self.gmax = global_max(a)
        self.TF = a.shape[0] // 160; self.W = max(1, math.ceil(self.TF / FRAMES))
        self.next_enc, self.ready, self.next_pre, self.frames = 0, {}, 0, {}
        self.pos, self.phase, self.text, self.cur, self.draft, self.dp = 0, "audio", [], None, None, 0
        self.t_enc0 = self.t_enc1 = self.t_pre1 = None; self.passes = 0; self.nenc = 0

def run(N):
    nxt, reqs, lat, slots = 0, [], [], list(range(N)); busy = {"enc": 0.0, "pre": 0.0, "dec": 0.0}
    t_begin = time.perf_counter()
    while nxt < len(files) and slots: reqs.append(Req(nxt, slots.pop(), time.perf_counter())); nxt += 1
    inflight = []                                      # encoder batches launched on ENC_S: (done_event, files, t_launch, ev0)
    enc_gpu = 0.0
    while reqs:
        if ENC_PAR:
            # ---- encoder lane: collect finished batches (non-blocking) ----
            while inflight and inflight[0][0].query():
                ev, grp_e, tl, ev0, ctc_buf = inflight.pop(0); tnow = time.perf_counter(); enc_gpu += ev0.elapsed_time(ev) / 1e3
                ctcl = ctc_buf.tolist() if ctc_buf is not None else None
                for j, (r, wi, nt) in enumerate(grp_e):
                    if ctcl is not None: r.frames[wi] = ctcl[j][:nt]
                    r.nenc += 1
                    if r.nenc == r.W: r.t_enc1 = tnow; r.enc_ev = ev
            # ---- encoder lane: launch the next batch of WHOLE files (oldest first, never split a file) ----
            while len(inflight) < ENC_DEPTH:
                todo = []
                for r in reqs:
                    if r.next_enc > 0: continue
                    if todo and len(todo) + r.W > 256: break
                    for wi in range(r.W): todo.append((r, wi))
                    r.next_enc = r.W
                if not todo: break
                B = next(b for b in BUCKETS if b >= len(todo)); e = encs[B]; tl = time.perf_counter()
                with torch.cuda.stream(ENC_S):
                    ev0 = torch.cuda.Event(enable_timing=True); ev0.record()
                    grp_e = []
                    for j, (r, wi) in enumerate(todo):
                        seg = r.pad[wi * WIN_SAMPLES: wi * WIN_SAMPLES + WIN_SAMPLES + 2 * CTX]
                        e.audio[j, :seg.shape[0]] = seg; e.audio[j, seg.shape[0]:] = 0
                        nf = min(FRAMES, r.TF - wi * FRAMES); nt = window_tokens(nf)
                        e.rmax[j] = r.gmax; e.nframes[j] = nf; e.ntok[j] = nt; grp_e.append((r, wi, nt))
                    for j in range(len(todo), B): e.nframes[j] = FRAMES; e.ntok[j] = 104
                    e.g.replay(); o = e.out
                    for j, (r, wi, nt) in enumerate(grp_e): r.ready[wi] = o[0][j, :nt].clone()
                    ctc_buf = o[2][:len(todo)].clone() if USE_CTC else None
                    ev = torch.cuda.Event(enable_timing=True); ev.record()
                for r, wi, nt in grp_e:
                    if r.t_enc0 is None: r.t_enc0 = tl
                inflight.append((ev, grp_e, tl, ev0, ctc_buf))
        # ---- encode: up to 256 pending windows, oldest requests first ----
        todo = []
        for r in ([] if ENC_PAR else reqs):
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
            ta = time.perf_counter()
            o = e.run(); emb = o[0]; ctcl = o[2][:len(todo)].tolist() if USE_CTC else [[]] * len(todo)
            tb = time.perf_counter(); busy["enc"] += tb - ta
            for j, (r, wi) in enumerate(todo):
                r.ready[wi] = emb[j, :nts[j]].clone(); r.frames[wi] = ctcl[j][:nts[j]]
                if r.t_enc0 is None: r.t_enc0 = ta
                r.nenc += 1
                if r.nenc == r.W: r.t_enc1 = tb
        # ---- prefill, whole file in one call: [prefix + all windows + suffix] ----
        if ONE_PREFILL:
            grp = sorted([r for r in reqs if r.phase == "audio" and r.nenc == r.W], key=lambda r: r.W)
            for c0 in range(0, len(grp), PB):
                g = grp[c0:c0 + PB]; B = next(b for b in BUCKETS if b >= len(g))
                for r in g:
                    if getattr(r, "enc_ev", None) is not None: LM_S.wait_event(r.enc_ev)
                xs = [torch.cat([PREFIX] + [r.ready.pop(k) for k in range(r.W)] + [SUFFIX]) for r in g]
                ta = time.perf_counter()
                out = lm.run(xs + [xs[0]] * (B - len(g)), [r.slot for r in g] + [SCRATCH] * (B - len(g)), [0] * B).tolist()
                tb = time.perf_counter(); busy["pre"] += tb - ta
                for j, r in enumerate(g):
                    r.pos = xs[j].shape[0]; r.next_pre = r.W
                    r.phase, r.cur, r.t_pre1 = "decode", out[j], tb
                    if USE_CTC: r.draft = ctc_draft([c for k in range(r.W) for c in r.frames[k]])
        # ---- prefill: next window of every request (in order) ----
        grp = [] if ONE_PREFILL else [r for r in reqs if r.phase == "audio" and r.next_pre in r.ready]
        for c0 in range(0, len(grp), 256):
            g = grp[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(g)); xs = []
            for r in g:
                wi = r.next_pre
                xs.append(torch.cat(([PREFIX] if wi == 0 else []) + [r.ready.pop(wi)] + ([SUFFIX] if wi == r.W - 1 else [])))
            ta = time.perf_counter()
            out = lm.run(xs + [xs[0]] * (B - len(g)), [r.slot for r in g] + [SCRATCH] * (B - len(g)),
                         [r.pos for r in g] + [0] * (B - len(g))).tolist()
            tb = time.perf_counter(); busy["pre"] += tb - ta
            for j, r in enumerate(g):
                r.pos += xs[j].shape[0]; r.next_pre += 1
                if r.next_pre == r.W:
                    r.phase, r.cur, r.t_pre1 = "decode", out[j], tb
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
            ta = time.perf_counter()
            o = fn(xs + [xs[0]] * (B - len(g)), [r.slot for r in g] + [SCRATCH] * (B - len(g)),
                   [r.pos for r in g] + [0] * (B - len(g))).tolist()
            busy["dec"] += time.perf_counter() - ta
            for j, (r, p) in enumerate(zip(g, props)):
                r.text.append(r.cur); r.passes += 1
                if not USE_CTC: r.cur = o[j]; r.pos += 1; continue
                pr = o[j]; k = 0
                while k < len(p) and p[k] == pr[k] and pr[k] not in EOS: k += 1
                r.text.extend(p[:k]); r.cur = pr[k]; r.pos += 1 + k; r.dp += k
        if ENC_PAR and not dec and not grp and inflight: time.sleep(0.0002)   # only the encoder has work: don't spin hard
        # ---- finish / admit ----
        tnow = time.perf_counter()
        for r in [r for r in reqs if r.phase == "decode" and (r.cur in EOS or len(r.text) >= MAX_NEW)]:
            lat.append(dict(total=tnow - r.t0, wait=r.t_enc0 - r.t0, enc=r.t_enc1 - r.t_enc0, pre=r.t_pre1 - r.t_enc1,
                            dec=tnow - r.t_pre1, passes=r.passes, ntok=len(r.text)))
            reqs.remove(r); slots.append(r.slot)
            if nxt < len(files): reqs.append(Req(nxt, slots.pop(), tnow)); nxt += 1
    wall = time.perf_counter() - t_begin
    if ENC_PAR: busy["enc"] = enc_gpu
    def q(k, p): v = sorted(x[k] for x in lat); return v[min(len(v) - 1, int(p * len(v)))]
    mean = lambda k: sum(x[k] for x in lat) / len(lat)
    print(f"\n=== conc {N} (encoder {'parallel lane' if ENC_PAR else 'sequential'}): {len(lat)} files, wall {wall:.1f} s, RTFx {total_s/wall:,.0f}   "
          f"time in: encode {busy['enc']:.1f}s  prefill {busy['pre']:.1f}s  decode {busy['dec']:.1f}s"
          + ("  (encode overlaps prefill/decode)" if ENC_PAR else f"  (other/CPU {wall-sum(busy.values()):.1f}s)"))
    print("  per-request ms        p50       p90       p99      mean")
    for k, name in (("wait", "admit->1st encode"), ("enc", "encode (all windows)"), ("pre", "last enc->prefill done"),
                    ("dec", "decode"), ("total", "TOTAL latency")):
        print(f"  {name:22s} {q(k,.5)*1e3:8.0f}  {q(k,.9)*1e3:8.0f}  {q(k,.99)*1e3:8.0f}  {mean(k)*1e3:8.0f}")
    print(f"  decode passes: p50 {q('passes',.5)}  p99 {q('passes',.99)}   text tokens: p50 {q('ntok',.5)}  mean {mean('ntok'):.0f}", flush=True)

for N in CONCS: run(N)
