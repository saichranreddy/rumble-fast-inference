import math, os
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

CHUNK = 100          # mel frames per conv chunk (1 s)
WIN_CHUNKS = 8       # attention window = 8 chunks = 8 s = 104 tokens
N_HEADS = 14
D = 896


def load_weights(path=os.path.join(os.environ.get("RUMBLE_DIR", "rumble"), "model.safetensors"), device="cuda"):
    w = load_file(path, device=device)          # dict: name -> bf16 tensor on GPU
    return w


def sinusoids(length, channels, max_timescale=10000):
    inc = math.log(max_timescale) / (channels // 2 - 1)
    inv = torch.exp(-inc * torch.arange(channels // 2).float())
    t = torch.arange(length)[:, None] * inv[None, :]
    return torch.cat([t.sin(), t.cos()], dim=1)  # [length, channels]


def post_conv_len(n):                            # 3 convs, kernel 3, stride 2, pad 1
    for _ in range(3):
        n = (n - 1) // 2 + 1 if n > 0 else 0
    return n


def encode(mel: torch.Tensor, w: dict) -> torch.Tensor:
    """mel [128, T] float -> audio embeddings [N_tokens, 1024] bf16 (encoder + projector)."""
    p = "model.audio_tower."
    T = mel.shape[1]

    # 1. pad to whole 1 s chunks and split: [n_chunks, 1, 128, 100]
    n_chunks = math.ceil(T / CHUNK)
    mel = F.pad(mel, (0, n_chunks * CHUNK - T))
    x = mel.view(128, n_chunks, CHUNK).permute(1, 0, 2).unsqueeze(1).to(next(iter(w.values())).dtype)

    # 2. three stride-2 convs: 128x100 -> 64x50 -> 32x25 -> 16x13
    for i in (1, 2, 3):
        x = F.gelu(F.conv2d(x, w[f"{p}conv2d{i}.weight"], w[f"{p}conv2d{i}.bias"], stride=2, padding=1))
    n, c, f, t = x.shape                                           # [n_chunks, 480, 16, 13]
    x = x.permute(0, 3, 1, 2).reshape(n, t, c * f)                 # [n_chunks, 13, 7680]
    x = x @ w[f"{p}conv_out.weight"].T                             # [n_chunks, 13, 896]
    x = x + sinusoids(t, D).to(x)                                  # positions 0..12, same in every chunk

    # 3. keep only real (non-padding) frames of each chunk, flatten to one sequence
    lens = [post_conv_len(min(CHUNK, T - i * CHUNK)) for i in range(n_chunks)]
    x = torch.cat([x[i, :l] for i, l in enumerate(lens)])          # [N_tokens, 896]

    # 4. attention windows: every 8 chunks = 104 tokens (last window may be shorter)
    win = 13 * WIN_CHUNKS
    bounds = list(range(0, x.shape[0], win)) + [x.shape[0]]

    # 5. 18 transformer layers (pre-LN, bidirectional attention inside each window)
    for L in range(18):
        q = f"{p}layers.{L}."
        h = F.layer_norm(x, (D,), w[q + "self_attn_layer_norm.weight"], w[q + "self_attn_layer_norm.bias"])
        Q = F.linear(h, w[q + "self_attn.q_proj.weight"], w[q + "self_attn.q_proj.bias"])
        K = F.linear(h, w[q + "self_attn.k_proj.weight"], w[q + "self_attn.k_proj.bias"])
        V = F.linear(h, w[q + "self_attn.v_proj.weight"], w[q + "self_attn.v_proj.bias"])
        outs = []
        for s, e in zip(bounds[:-1], bounds[1:]):
            # [len, 896] -> [1, 14 heads, len, 64]
            qs, ks, vs = (z[s:e].view(e - s, N_HEADS, -1).transpose(0, 1).unsqueeze(0) for z in (Q, K, V))
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=False)
            outs.append(o[0].transpose(0, 1).reshape(e - s, D))
        a = torch.cat(outs)
        x = x + F.linear(a, w[q + "self_attn.out_proj.weight"], w[q + "self_attn.out_proj.bias"])

        h = F.layer_norm(x, (D,), w[q + "final_layer_norm.weight"], w[q + "final_layer_norm.bias"])
        h = F.gelu(F.linear(h, w[q + "fc1.weight"], w[q + "fc1.bias"]))
        x = x + F.linear(h, w[q + "fc2.weight"], w[q + "fc2.bias"])

    x = F.layer_norm(x, (D,), w[p + "ln_post.weight"], w[p + "ln_post.bias"])

    # 6. projector: 896 -> 896 -> GELU -> 1024 (decoder width)
    m = "model.multi_modal_projector."
    x = F.gelu(F.linear(x, w[m + "linear_1.weight"], w[m + "linear_1.bias"]))
    x = F.linear(x, w[m + "linear_2.weight"], w[m + "linear_2.bias"])
    return x                                                       # [N_tokens, 1024]


if __name__ == "__main__":
    import soundfile as sf
    from mel import mel_filters, log_mel
    w = load_weights()
    a, _ = sf.read("clips/eng_00_liva_1.flac", dtype="float32")
    mel = log_mel(torch.from_numpy(a).cuda(), mel_filters().cuda())
    emb = encode(mel, w)
    print("mel", tuple(mel.shape), "-> audio tokens", tuple(emb.shape), emb.dtype)
