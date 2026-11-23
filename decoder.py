import os
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

H, NQ, NKV, HD, LAYERS = 1024, 16, 8, 128, 14
EPS, THETA = 1e-6, 1_000_000.0
AUDIO_PAD, EOS = 99595, {99562, 99564}
P = "model.language_model."

tok = Tokenizer.from_file(os.path.join(os.environ.get("RUMBLE_DIR", "rumble"), "tokenizer.json"))


def build_prompt(n_audio: int, language="English", digits=True, filler=False, verbatim=True):
    """Token ids for the chat prompt, with n_audio <|audio_pad|> placeholders."""
    ctl = ("<digits>" if digits else "<nodigits>") + ("<filler>" if filler else "<nofiller>") + \
          ("<verbatim>" if verbatim else "<noverbatim>")
    before = f"<|im_start|>system\n{ctl}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
    after = f"<|audio_end|><|im_end|>\n<|im_start|>assistant\n" + (f"language {language}<asr_text>" if language else "")
    ids = tok.encode(before, add_special_tokens=False).ids + [AUDIO_PAD] * n_audio + \
          tok.encode(after, add_special_tokens=False).ids
    return torch.tensor(ids)


def rms_norm(x, weight):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return weight * xf.to(x.dtype)


def rope_cos_sin(positions, device):
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=device).float() / HD))   # [64]
    f = positions.float()[:, None] * inv[None, :]                                    # [T, 64]
    emb = torch.cat([f, f], dim=-1)                                                  # [T, 128]
    return emb.cos(), emb.sin()


def apply_rope(x, cos, sin):            # x [T, heads, 128]
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos[:, None] + rot.float() * sin[:, None]).to(x.dtype)


class KVCache:
    """Pre-allocated per-layer K/V: [layers, max_len, 8 heads, 128]."""
    def __init__(self, max_len=2048, device="cuda", dtype=torch.bfloat16):
        self.k = torch.zeros(LAYERS, max_len, NKV, HD, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.len = 0


def forward(x, w, cache: KVCache):
    """x: [T, 1024] embeddings of NEW tokens. Appends their K/V to cache. Returns logits of last token."""
    T = x.shape[0]
    start = cache.len
    pos = torch.arange(start, start + T, device=x.device)
    cos, sin = rope_cos_sin(pos, x.device)

    for L in range(LAYERS):
        q = f"{P}layers.{L}."
        h = rms_norm(x, w[q + "input_layernorm.weight"])
        Q = (h @ w[q + "self_attn.q_proj.weight"].T).view(T, NQ, HD)
        K = (h @ w[q + "self_attn.k_proj.weight"].T).view(T, NKV, HD)
        V = (h @ w[q + "self_attn.v_proj.weight"].T).view(T, NKV, HD)
        Q = apply_rope(rms_norm(Q, w[q + "self_attn.q_norm.weight"]), cos, sin)   # QK-norm then RoPE
        K = apply_rope(rms_norm(K, w[q + "self_attn.k_norm.weight"]), cos, sin)

        cache.k[L, start:start + T] = K                   # write new K/V
        cache.v[L, start:start + T] = V
        Kall = cache.k[L, :start + T]                      # read all K/V so far
        Vall = cache.v[L, :start + T]

        # SDPA wants [1, heads, T, 128]; causal mask must be offset by `start` for new tokens
        qh, kh, vh = (z.transpose(0, 1).unsqueeze(0) for z in (Q, Kall, Vall))
        if T == 1:
            o = F.scaled_dot_product_attention(qh, kh, vh, enable_gqa=True)
        else:
            mask = torch.ones(T, start + T, dtype=torch.bool, device=x.device).tril(diagonal=start)
            o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, enable_gqa=True)
        o = o[0].transpose(0, 1).reshape(T, NQ * HD)
        x = x + o @ w[q + "self_attn.o_proj.weight"].T

        h = rms_norm(x, w[q + "post_attention_layernorm.weight"])
        g = h @ w[q + "mlp.gate_proj.weight"].T
        u = h @ w[q + "mlp.up_proj.weight"].T
        x = x + (F.silu(g) * u) @ w[q + "mlp.down_proj.weight"].T

    cache.len = start + T
    last = rms_norm(x[-1:], w[P + "norm.weight"])
    return last @ w[P + "embed_tokens.weight"].T          # tied LM head -> [1, 99630]


@torch.no_grad()
def transcribe(audio_emb, w, max_new=256, **prompt_kw):
    """audio_emb [N, 1024] from encoder -> text."""
    ids = build_prompt(audio_emb.shape[0], **prompt_kw).to(audio_emb.device)
    x = w[P + "embed_tokens.weight"][ids].clone()        # [T, 1024]
    x[ids == AUDIO_PAD] = audio_emb.to(x.dtype)           # splice audio vectors into placeholders

    cache = KVCache(device=x.device)
    logits = forward(x, w, cache)                         # prefill
    out = []
    for _ in range(max_new):
        t = int(logits.argmax(-1))
        if t in EOS:
            break
        out.append(t)
        logits = forward(w[P + "embed_tokens.weight"][t][None], w, cache)   # one decode step
    return tok.decode(out), out


if __name__ == "__main__":
    import glob, time, soundfile as sf
    from mel import mel_filters, log_mel
    from encoder import load_weights, encode
    w = load_weights()
    fb = mel_filters().cuda()
    for p in sorted(glob.glob("clips/*.flac")):
        a, _ = sf.read(p, dtype="float32")
        torch.cuda.synchronize(); t0 = time.perf_counter()
        emb = encode(log_mel(torch.from_numpy(a).cuda(), fb), w)
        text, ids = transcribe(emb, w)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
        print(f"{p.split('/')[-1]:26s} {len(a)/16000:5.1f}s {ms:6.0f} ms {len(ids):3d} tok | {text}")
