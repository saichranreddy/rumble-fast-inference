"""Offline (whole-clip) batched transcription with the same BatchLM engine.
Used as the accuracy reference for the streaming results (eval_vs_offline.py)."""
import torch
from decoder import build_prompt, AUDIO_PAD, EOS, P

BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def batched_transcribe(lm, w, embs, scratch, max_new=200):
    """embs: list of whole-clip audio embeddings [N_i, 1024]. Returns list of token-id lists.
    Prefill in batched rounds (prompt start / 104-token windows / tail), then batched greedy decode.
    Slots 0..len(embs)-1 are used; `scratch` is a spare slot for padding rows."""
    E = w[P + "embed_tokens.weight"]
    n = len(embs)
    segs = []
    for e in embs:
        ids = build_prompt(e.shape[0]).cuda()
        x = E[ids].clone(); x[ids == AUDIO_PAD] = e
        a0 = int((ids == AUDIO_PAD).nonzero()[0]); a1 = a0 + e.shape[0]
        s, k = [x[:a0]], a0
        while a1 - k >= 104: s.append(x[k:k + 104]); k += 104
        s.append(x[k:]); segs.append(s)
    pos, nxt, cur = [0] * n, [0] * n, [None] * n
    while any(nxt[i] < len(segs[i]) for i in range(n)):                 # batched prefill rounds
        act = [i for i in range(n) if nxt[i] < len(segs[i])]
        out = lm.run([segs[i][nxt[i]] for i in act], act, [pos[i] for i in act]).tolist()
        for j, i in enumerate(act):
            pos[i] += segs[i][nxt[i]].shape[0]; nxt[i] += 1
            if nxt[i] == len(segs[i]): cur[i] = out[j]
    texts, alive = [[] for _ in range(n)], [i for i in range(n) if cur[i] not in EOS]
    while alive:                                                         # batched greedy decode
        for i in alive: texts[i].append(cur[i])
        B = next(b for b in BUCKETS if b >= len(alive)); pad = B - len(alive)
        out = lm.run([E[cur[i]][None] for i in alive] + [E[0][None]] * pad, alive + [scratch] * pad,
                     [pos[i] for i in alive] + [0] * pad).tolist()
        nxt_alive = []
        for j, i in enumerate(alive):
            pos[i] += 1; cur[i] = out[j]
            if cur[i] not in EOS and len(texts[i]) < max_new: nxt_alive.append(i)
        alive = nxt_alive
    return texts
