import glob, json, time, torch, soundfile as sf
import torch.nn.functional as F
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from stream_encoder import StreamEncoder, WIN_SAMPLES, CTX, FRAMES

w = load_weights(); fb = mel_filters().cuda()
files = sorted(glob.glob("/home/riftuser/r8/pipecat1000/audio/*.wav"))

# ---- correctness: window 0 of a >8 s clip == first 104 tokens of whole-clip encode (fp32) ----
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
w32 = {k: v.float() for k, v in w.items()}
clips = [torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda() for f in files[:40]]
clips = [c for c in clips if c.shape[0] > WIN_SAMPLES + CTX][:4]
enc = StreamEncoder(w32, fb, B=len(clips), mode="eager", channels_last=False)
enc.pos = enc.pos.float()
for i, a in enumerate(clips):
    left = F.pad(a[None, None, :CTX + 1], (CTX, 0), mode="reflect")[0, 0, :CTX]        # same as center=True reflect
    enc.audio[i] = torch.cat([left, a[:WIN_SAMPLES + CTX]])
    enc.rmax[i] = torch.clamp(fb @ (torch.stft(a, 400, 160, window=torch.hann_window(400, device="cuda"), return_complex=True)[..., :-1].abs() ** 2), min=1e-10).log10().max()
old = torch.Tensor.to
emb, _ = enc._core()
rel = [((emb[i].float() - encode(log_mel(a, fb), w32)[:104]).norm() / emb[i].float().norm()).item() for i, a in enumerate(clips)]
print("window vs whole-clip encode (fp32) rel diff:", ["%.1e" % r for r in rel], flush=True)
del w32, enc
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

# ---- speed: B streams x one 8 s window ----
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
src = torch.from_numpy(sf.read(files[0], dtype="float32")[0]).cuda()
print(f"\n{'B':>4s} | {'eager NCHW':>10s} {'eager CL':>9s} {'graph CL':>9s} | graph ms/stream | graph setup", flush=True)
for B in (1, 8, 32, 64, 128, 256):
    row, setup = [], 0
    for mode, cl in (("eager", False), ("eager", True), ("graph", True)):
        e = StreamEncoder(w, fb, B, mode=mode, channels_last=cl)
        e.audio.normal_(0, 0.05)
        for _ in range(3): e.run()
        t0 = now()
        for _ in range(10): e.run()
        row.append((now() - t0) / 10)
        if mode == "graph": setup = e.setup_s
        del e; torch.cuda.empty_cache()
    print(f"{B:4d} | {row[0]:10.2f} {row[1]:9.2f} {row[2]:9.2f} | {row[2]/B:15.3f} | {setup:6.1f}s", flush=True)
