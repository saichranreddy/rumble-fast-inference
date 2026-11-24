"""Synthetic test clips with Kokoro-82M: N clips each of 10 s, 60 s, 300 s (16 kHz mono wav + meta.jsonl with reference text).
Text = real voice-agent utterances (transcripts of the Pipecat clips), shuffled, joined with 0.4 s pauses, cut at an utterance
boundary near the target length. One random voice per clip.
usage: python gen_tts.py <texts.json> <out_dir> <worker_id> <n_workers> [n_per_set]"""
import sys, os, json, random, warnings, numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly
warnings.filterwarnings("ignore")
from kokoro import KPipeline

texts = json.load(open(sys.argv[1])); OUT = sys.argv[2]
wid, nw = int(sys.argv[3]), int(sys.argv[4]); N = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
VOICES = {"a": ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "am_adam", "am_michael", "am_fenrir", "am_puck"],
          "b": ["bf_emma", "bf_isabella", "bm_george", "bm_fable", "bm_lewis"]}
pipes = {k: KPipeline(lang_code=k, device="cuda") for k in VOICES}
GAP = np.zeros(int(0.4 * 24000), dtype=np.float32)

def synth(pipe, text, voice):
    return np.concatenate([r.audio.cpu().numpy() for r in pipe(text, voice=voice)])

jobs = [(name, T, i) for name, T in (("s10", 10, ), ("s60", 60), ("s300", 300)) for i in range(N)]
for name, T, i in jobs[wid::nw]:
    path = f"{OUT}/{name}/audio/{i:05d}.wav"
    if os.path.exists(path): continue
    rng = random.Random(f"{name}-{i}")
    lang = rng.choice("aaab"); voice = rng.choice(VOICES[lang]); pipe = pipes[lang]
    parts, used, dur = [], [], 0.0
    tries = 0
    while dur < 0.9 * T and tries < 200:
        tries += 1
        t = rng.choice(texts)
        a = synth(pipe, t, voice); d = len(a) / 24000 + (0.4 if parts else 0)
        if dur + d > 1.15 * T and parts: continue            # too long: try another utterance
        if parts: parts.append(GAP)
        parts.append(a); used.append(t); dur += d
    wav = resample_poly(np.concatenate(parts), 2, 3).astype(np.float32)   # 24 kHz -> 16 kHz
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, wav, 16000, subtype="PCM_16")
    with open(f"{OUT}/{name}/meta_{wid}.jsonl", "a") as f:
        f.write(json.dumps({"file": os.path.basename(path), "dur": len(wav) / 16000, "voice": voice, "text": " ".join(used)}) + "\n")
print("worker", wid, "done", flush=True)
