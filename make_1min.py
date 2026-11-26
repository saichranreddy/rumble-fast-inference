"""Club Pipecat clips into ~1-minute files: file i = clip i + clip i+1 + ... (wrapping) until >= 55 s.
Whole clips only (no cut words), 0.3 s of silence between clips.
usage: python make_1min.py <src_clip_dir> <dst_dir> [n_files]"""
import sys, os, glob, json, numpy as np, soundfile as sf

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst + "/audio", exist_ok=True)
paths = sorted(glob.glob(src + "/audio/*.wav")); N = len(paths)
n_out = int(sys.argv[3]) if len(sys.argv) > 3 else N
clips = [sf.read(p, dtype="float32")[0] for p in paths]
gap = np.zeros(int(0.3 * 16000), dtype=np.float32)
lens = []
with open(dst + "/meta.jsonl", "w") as m:
    for i in range(n_out):
        parts, src_ids, j, tot = [], [], i, 0
        while tot < 55 * 16000:
            c = clips[j % N]
            parts += [c, gap]; src_ids.append(os.path.basename(paths[j % N])); tot += len(c) + len(gap); j += 1
        a = np.concatenate(parts[:-1]); name = f"{i:04d}.wav"
        sf.write(f"{dst}/audio/{name}", a, 16000); lens.append(len(a) / 16000)
        m.write(json.dumps({"file": name, "duration": len(a) / 16000, "sources": src_ids}) + "\n")
l = np.array(lens)
print(f"{n_out} files, {l.sum()/3600:.1f} h | duration s: min {l.min():.1f} p50 {np.median(l):.1f} "
      f"mean {l.mean():.1f} max {l.max():.1f}")
