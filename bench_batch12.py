import glob, json, time, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from batch import batched_log_mel, encode_batch

w = load_weights(); fb = mel_filters().cuda()
meta = [json.loads(l) for l in open("/home/riftuser/r8/pipecat1000/meta.jsonl")]
files = sorted(glob.glob("/home/riftuser/r8/pipecat1000/audio/*.wav"))
audios = [torch.from_numpy(sf.read(f, dtype="float32")[0]).cuda() for f in files[:256]]

# ---- correctness: batched vs one-by-one on 32 clips ----
sub = audios[:32]
with torch.no_grad():
    mel_b, T = batched_log_mel(sub, fb)
    md = max((mel_b[i, :, :T[i]] - log_mel(a, fb)).abs().max().item() for i, a in enumerate(sub))
    emb_b = encode_batch(mel_b, T, w)
    rel = []
    for i, a in enumerate(sub):
        e1 = encode(log_mel(a, fb), w)
        assert e1.shape == emb_b[i].shape, (e1.shape, emb_b[i].shape)
        rel.append(((emb_b[i].float() - e1.float()).norm() / e1.float().norm()).item())
print(f"mel   batched vs single: max|diff| {md:.2e}")
print(f"enc   batched vs single (bf16): rel diff max {max(rel):.4f} mean {sum(rel)/len(rel):.4f}  shapes all equal")

# fp32 exactness check on 8 clips
w32 = {k: v.float() for k, v in w.items()}
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
with torch.no_grad():
    mel_b, T = batched_log_mel(sub[:8], fb)
    eb = encode_batch(mel_b, T, w32)
    r32 = max(((eb[i] - encode(log_mel(a, fb), w32)).norm() / eb[i].norm()).item() for i, a in enumerate(sub[:8]))
print(f"enc   batched vs single (fp32): rel diff max {r32:.2e}")
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
del w32

# ---- speed ----
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
print(f"\n{'batch':>5s} {'audio s':>8s} | {'mel ms':>7s} {'enc ms':>7s} | {'enc ms/clip':>11s} | one-by-one enc ms/clip")
with torch.no_grad():
    for B in (1, 8, 32, 64, 128, 256):
        a = audios[:B]
        for _ in range(2): m, T = batched_log_mel(a, fb); encode_batch(m, T, w)
        t0 = now(); m, T = batched_log_mel(a, fb); t1 = now(); encode_batch(m, T, w); t2 = now()
        t3 = now()
        for x in a[:min(B, 16)]: encode(log_mel(x, fb), w)
        single = (now() - t3) / min(B, 16)
        print(f"{B:5d} {sum(x.shape[0] for x in a)/16000:8.0f} | {t1-t0:7.1f} {t2-t1:7.1f} | {(t2-t1)/B:11.2f} | {single:.2f}", flush=True)
