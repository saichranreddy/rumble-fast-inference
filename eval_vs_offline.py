"""Compare streamed transcripts (JSON from stream_bench.py) with offline whole-clip transcripts of the same clips.
usage: python eval_vs_offline.py stream_results.json <clip_dir>"""
import json, re, sys, glob, torch, soundfile as sf
from mel import mel_filters, log_mel
from encoder import load_weights, encode
from decoder import tok
from batch_lm import BatchLM
from offline import batched_transcribe

res = json.load(open(sys.argv[1]))
files = sorted(glob.glob(sys.argv[2] + "/audio/*.wav"))
w = load_weights(); fb = mel_filters().cuda()
lm = BatchLM(w, slots=257)
clips = sorted(set(r["clip"] for r in res))
ref = {}
for c0 in range(0, len(clips), 256):
    grp = clips[c0:c0 + 256]
    with torch.no_grad():
        embs = [encode(log_mel(torch.from_numpy(sf.read(files[c], dtype="float32")[0]).cuda(), fb), w) for c in grp]
    for c, t in zip(grp, batched_transcribe(lm, w, embs, scratch=256)): ref[c] = t

norm = lambda s: re.sub(r"[^a-z0-9' ]", "", s.lower()).split()
def edits(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)]
same_tok = sum(r["text"] == ref[r["clip"]] for r in res)
same_w = e = n = 0
for r in res:
    a, b = norm(tok.decode(ref[r["clip"]])), norm(tok.decode(r["text"]))
    same_w += a == b; e += edits(a, b); n += len(a)
print(f"{len(res)} streamed utterances vs offline: identical tokens {same_tok/len(res)*100:.1f}%, "
      f"identical words {same_w/len(res)*100:.1f}%, word diff rate {e/max(n,1)*100:.2f}%")
