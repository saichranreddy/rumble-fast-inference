import json, sys, glob, re, torch, soundfile as sf
from offline_batch import batched_transcribe, w, fb, files
from mel import log_mel
from encoder import encode
from decoder import tok
from batch_lm import BatchLM
res = json.load(open(sys.argv[1]))
clips = sorted(set(r["clip"] for r in res))
lm = BatchLM(w, slots=257)
ref = {}
for c0 in range(0, len(clips), 256):
    grp = clips[c0:c0 + 256]
    with torch.no_grad():
        embs = [encode(log_mel(torch.from_numpy(sf.read(files[c], dtype="float32")[0]).cuda(), fb), w) for c in grp]
    texts = batched_transcribe(lm, embs)[0]
    for c, t in zip(grp, texts): ref[c] = t
norm = lambda s: re.sub(r"[^a-z0-9' ]", "", s.lower()).split()
def wer(r, h):
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
    return d[len(h)], len(r)
same = sum(r["text"] == ref[r["clip"]] for r in res)
same_norm = sum(norm(tok.decode(r["text"])) == norm(tok.decode(ref[r["clip"]])) for r in res)
e = n = 0
for r in res:
    a, b = wer(norm(tok.decode(ref[r["clip"]])), norm(tok.decode(r["text"]))); e += a; n += b
print(f"{len(res)} streamed utterances vs offline whole-clip: identical tokens {same/len(res)*100:.1f}%, identical words (lowercase, no punct) {same_norm/len(res)*100:.1f}%, word diff rate {e/n*100:.2f}%")
shown = 0
for r in res:
    if norm(tok.decode(r["text"])) != norm(tok.decode(ref[r["clip"]])) and shown < 4:
        print("  offline :", tok.decode(ref[r["clip"]])); print("  stream  :", tok.decode(r["text"])); shown += 1
