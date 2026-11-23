"""Download Pipecat STT-benchmark clips exactly like pipecat-ai/stt-benchmark's DatasetDownloader:
pipecat-ai/smart-turn-data-v3.1-train, language == eng and synthetic is False, streaming shuffle(seed=42), first N,
16 kHz int16. N=1000 is the published leaderboard set; N=6158 is every English real-speech clip.
Needs datasets<3.0 (separate venv).   usage: python download_pipecat.py N OUT_DIR"""
import hashlib, json, os, sys, time, uuid
import numpy as np, soundfile as sf
from scipy import signal
from datasets import load_dataset

N, SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 42
OUT = os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else "~/r8/pipecat1000")
os.makedirs(f"{OUT}/audio", exist_ok=True)

def sample_id(i, aid):
    return str(uuid.UUID(bytes=hashlib.md5(f"{i}:{aid}".encode()).digest()))

ds = load_dataset("pipecat-ai/smart-turn-data-v3.1-train", split="train", streaming=True)
ds = ds.filter(lambda x: x["language"] == "eng" and x["synthetic"] is False)
ds = ds.shuffle(seed=SEED)

meta, t0 = [], time.time()
with open(f"{OUT}/meta.jsonl", "w") as f:
    for i, item in enumerate(ds):
        if i >= N:
            break
        a = item["audio"]; arr = np.asarray(a["array"], dtype=np.float32); sr = a["sampling_rate"]
        if sr != 16000:
            arr = signal.resample(arr, int(len(arr) * 16000 / sr))
        pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16)        # identical to benchmark
        sid = sample_id(i, item.get("id", str(i)))
        sf.write(f"{OUT}/audio/{i:04d}_{sid}.wav", pcm, 16000, subtype="PCM_16")
        row = dict(index=i, sample_id=sid, id=item.get("id"), duration=len(pcm) / 16000, orig_sr=sr,
                   spoken_text=item.get("spoken_text"), dataset=item.get("dataset"), endpoint_bool=item.get("endpoint_bool"))
        f.write(json.dumps(row) + "\n"); f.flush()
        if (i + 1) % 50 == 0:
            print(f"{i+1}/{N} samples  {time.time()-t0:.0f}s", flush=True)
print(f"DONE {N} samples in {time.time()-t0:.0f}s", flush=True)
