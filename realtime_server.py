"""OpenAI-Realtime-compatible transcription WebSocket server (subset used by Pipecat's OpenAIRealtimeSTTService),
backed by our batched streaming Rumble engine.

Protocol:  connect ws://host:PORT/v1/realtime?intent=transcription
  server -> session.created ; client -> session.update ; server -> session.updated
  client -> input_audio_buffer.append {audio: base64 PCM16 24 kHz}   (many)
  client -> input_audio_buffer.commit   (Pipecat sends this when its local VAD says the user stopped)
  server -> input_audio_buffer.committed, then conversation.item.input_audio_transcription.completed {transcript}
"""
import asyncio, base64, json, math, sys, threading, time, uuid
import numpy as np, torch
from scipy.signal import resample_poly
from websockets.asyncio.server import serve
from mel import mel_filters
from encoder import load_weights
from decoder import build_prompt, AUDIO_PAD, EOS, P, tok
from stream_encoder import StreamEncoder, window_tokens, WIN_SAMPLES, CTX, FRAMES
from batch_lm import BatchLM

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 384
DECODE_STEPS_PER_ITER = 4
BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)

w = load_weights(); fb = mel_filters().cuda(); E = w[P + "embed_tokens.weight"]
ids = build_prompt(10); a0 = int((ids == AUDIO_PAD).nonzero()[0])
PREFIX, SUFFIX = E[ids[:a0].cuda()].clone(), E[ids[a0 + 10:].cuda()].clone()
t0 = time.time(); encs, pool = {}, None
for B in BUCKETS:
    encs[B] = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1="triton", pool=pool); pool = encs[B].pool
lm = BatchLM(w, slots=SLOTS + 1); SCRATCH = SLOTS
for B in BUCKETS:
    for T in (1, 16, 104, 128):
        lm.run([torch.zeros(T, 1024, device="cuda", dtype=torch.bfloat16)] * B, [SCRATCH] * B, [0] * B)
for B in BUCKETS: lm.capture_decode(B)
torch.cuda.synchronize()
print(f"engine ready in {time.time()-t0:.0f}s, slots {SLOTS}", flush=True)


class Turn:
    """One user turn = audio from first append until commit."""
    def __init__(self, sess, slot):
        self.sess, self.slot = sess, slot
        self.buf24, self.n24 = [], 0
        self.a16, self.a16_n = None, -1
        self.ended, self.t_commit, self.dead = False, None, False
        self.enc_w, self.queue, self.pos, self.rmax = 0, [], 0, -1e30
        self.final_queued = False
        self.phase, self.text, self.cur = "prefix", [], None
        self.item_id = "item_" + uuid.uuid4().hex[:16]
    def n16(self): return self.n24 * 2 // 3
    def audio16(self):
        n = self.n24
        if self.a16_n != n:
            x = np.concatenate(self.buf24[:]).astype(np.float32) / 32768.0
            self.a16, self.a16_n = resample_poly(x, 2, 3).astype(np.float32), n
        return self.a16
    def TF(self): return len(self.audio16()) // 160
    def W(self): return max(1, math.ceil(self.TF() / FRAMES))
    def window_ready(self):
        if self.ended:
            return self.enc_w < self.W()
        return self.n16() >= (self.enc_w + 1) * WIN_SAMPLES + CTX + 400
    def window_buf(self):
        a = self.audio16(); wi, s0 = self.enc_w, self.enc_w * WIN_SAMPLES
        if self.ended:
            pad = np.pad(a, (CTX, CTX), mode="reflect")
            seg, nf = pad[s0:s0 + WIN_SAMPLES + 2 * CTX], min(FRAMES, self.TF() - wi * FRAMES)
        else:
            left = a[1:CTX + 1][::-1] if wi == 0 else a[s0 - CTX:s0]
            seg, nf = np.concatenate([left, a[s0:s0 + WIN_SAMPLES + CTX]]), FRAMES
        return torch.from_numpy(np.ascontiguousarray(seg)).cuda(non_blocking=True), nf


class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.free = list(range(SLOTS)); self.turns = []
        self.loop = None; self.stats = []
        self.dec_ids, self.dec_B = [], 1
    def new_turn(self, sess):
        with self.lock:
            if not self.free: return None
            t = Turn(sess, self.free.pop()); self.turns.append(t); return t
    def _finish(self, t, text):
        with self.lock:
            if t in self.turns: self.turns.remove(t)
            self.free.append(t.slot)
        if t.dead or not t.ended: return
        lat = (time.perf_counter() - t.t_commit) * 1000
        self.stats.append(lat)
        asyncio.run_coroutine_threadsafe(t.sess.send_completed(t, text), self.loop)

    def run(self):
        torch.cuda.set_device(0)
        while True:
            worked = False
            with self.lock: turns = list(self.turns)
            for t in turns:
                if t.dead and t.phase != "decode": self._finish(t, "")
            # ---- encoder: every turn with a ready 8 s window (or its final window after commit) ----
            ready = [t for t in turns if not t.dead and t.window_ready()]
            for c0 in range(0, len(ready), 256):
                grp = ready[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(grp)); e = encs[B]
                metas = []
                for j, t in enumerate(grp):
                    seg, nf = t.window_buf()
                    e.audio[j, :seg.shape[0]] = seg; e.audio[j, seg.shape[0]:] = 0
                    e.rmax[j] = t.rmax; e.nframes[j] = max(nf, 1); e.ntok[j] = max(window_tokens(max(nf, 1)), 1)
                    metas.append((t, nf, t.ended and t.enc_w == t.W() - 1))
                for j in range(len(grp), B): e.nframes[j] = FRAMES; e.ntok[j] = 104
                emb, mx = e.run(); mxl = mx.tolist()
                for j, (t, nf, final) in enumerate(metas):
                    nt = window_tokens(nf) if nf > 0 else 0
                    t.queue.append((emb[j, :nt].clone(), final)); t.rmax = mxl[j]; t.enc_w += 1
                    if final: t.final_queued = True
                worked = True
            for t in turns:                                   # commit landed exactly on a window edge
                if t.ended and not t.final_queued and t.enc_w >= t.W() and not t.dead:
                    t.queue.append((SUFFIX[:0], True)); t.final_queued = True
            # ---- prefill ----
            groups = {"prefix": [], "win": [], "final": []}
            for t in turns:
                if t.dead: continue
                if t.phase == "prefix": groups["prefix"].append((t, PREFIX))
                elif t.phase == "audio" and t.queue:
                    x, final = t.queue.pop(0)
                    groups["final" if final else "win"].append((t, torch.cat([x, SUFFIX]) if final else x))
            for kind in ("prefix", "win", "final"):
                g = groups[kind]
                for c0 in range(0, len(g), 256):
                    grp = g[c0:c0 + 256]; B = next(b for b in BUCKETS if b >= len(grp)); pad = B - len(grp)
                    out = lm.run([x for _, x in grp] + [grp[0][1]] * pad, [t.slot for t, _ in grp] + [SCRATCH] * pad,
                                 [t.pos for t, _ in grp] + [0] * pad).tolist()
                    for j, (t, x) in enumerate(grp):
                        t.pos += x.shape[0]
                        if kind == "prefix": t.phase = "audio"
                        elif kind == "final": t.phase, t.cur = "decode", out[j]
                    worked = True
            # ---- decode (fast path): up to DECODE_STEPS_PER_ITER graph replays, tokens stay on the GPU ----
            for _ in range(DECODE_STEPS_PER_ITER):
                live = []
                for t in turns:
                    if t.phase != "decode": continue
                    if t.cur in EOS or len(t.text) >= 200 or t.pos >= lm.M - 1:
                        t.phase = "done"; self._finish(t, tok.decode(t.text).strip())
                    else: live.append(t)
                if not live: break
                if [id(t) for t in live] != self.dec_ids:          # decoding set changed -> rewrite GPU rows once
                    self.dec_ids = [id(t) for t in live]
                    self.dec_B = next(b for b in BUCKETS if b >= len(live))
                    lm.set_decode_rows(self.dec_B, [t.cur for t in live], [t.slot for t in live], [t.pos for t in live], SCRATCH)
                for t in live: t.text.append(t.cur)
                out = lm.decode_step(self.dec_B)[:len(live)].tolist()
                for j, t in enumerate(live): t.pos += 1; t.cur = out[j]
                worked = True
            if not worked: time.sleep(0.0005)


engine = Engine()


class Session:
    def __init__(self, ws): self.ws, self.turn = ws, None
    async def send(self, obj): await self.ws.send(json.dumps(obj))
    async def send_completed(self, t, text):
        try:
            await self.send({"type": "conversation.item.input_audio_transcription.completed",
                             "item_id": t.item_id, "content_index": 0, "transcript": text})
        except Exception:
            pass


async def handler(ws):
    sess = Session(ws)
    await sess.send({"type": "session.created", "session": {"id": "sess_" + uuid.uuid4().hex[:12], "type": "transcription"}})
    try:
        async for msg in ws:
            evt = json.loads(msg); ty = evt.get("type", "")
            if ty == "input_audio_buffer.append":
                pcm = np.frombuffer(base64.b64decode(evt["audio"]), dtype=np.int16)
                if sess.turn is None:
                    sess.turn = engine.new_turn(sess)
                    if sess.turn is None:
                        await sess.send({"type": "error", "error": {"message": "server full"}}); continue
                sess.turn.buf24.append(pcm); sess.turn.n24 += len(pcm)
            elif ty == "input_audio_buffer.commit":
                t, sess.turn = sess.turn, None
                if t is None: continue
                await sess.send({"type": "input_audio_buffer.committed", "item_id": t.item_id})
                t.t_commit = time.perf_counter(); t.ended = True
            elif ty == "input_audio_buffer.clear":
                if sess.turn is not None: sess.turn.dead = True; sess.turn = None
            elif ty == "session.update":
                await sess.send({"type": "session.updated", "session": evt.get("session", {})})
    except Exception:
        pass
    finally:
        if sess.turn is not None: sess.turn.dead = True


async def stats_printer():
    last = 0
    while True:
        await asyncio.sleep(10)
        s = engine.stats[last:]; last = len(engine.stats)
        if s:
            s = sorted(s); q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
            print(f"[server] last 10 s: {len(s)} turns, commit->transcript ms p50 {q(.5):.0f} p95 {q(.95):.0f} p99 {q(.99):.0f}; active {len(engine.turns)}", flush=True)


async def main():
    engine.loop = asyncio.get_running_loop()
    threading.Thread(target=engine.run, daemon=True).start()
    asyncio.create_task(stats_printer())
    async with serve(handler, "0.0.0.0", PORT, max_size=2**24, ping_interval=None):
        print(f"listening ws://0.0.0.0:{PORT}/v1/realtime", flush=True)
        await asyncio.Future()

asyncio.run(main())
