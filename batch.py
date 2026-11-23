"""Offline batched pipeline: step 1 = batched mel, step 2 = batched encoder (eager)."""
import math, torch
import torch.nn.functional as F
from mel import N_FFT, HOP
from encoder import sinusoids, post_conv_len, N_HEADS, D

WIN = 104   # tokens per encoder attention window (8 chunks x 13)


# ---------------- step 1: batched mel ----------------
def batched_log_mel(audios, filters):
    """audios: list of 1-D float GPU tensors (16 kHz). Returns mel [B,128,Tmax] and frame counts T[i].
    Same result as log_mel() per clip: each clip gets its OWN reflect padding and its OWN max-8 clamp."""
    B = len(audios)
    lens = [a.shape[0] for a in audios]
    T = [l // HOP for l in lens]                                   # frames per clip (last stft frame dropped)
    Lmax, pad = max(lens), N_FFT // 2
    buf = torch.zeros(B, Lmax + 2 * pad, device=audios[0].device)
    for i, a in enumerate(audios):                                 # per-clip reflect pad, like center=True
        buf[i, :lens[i] + 2 * pad] = F.pad(a[None, None], (pad, pad), mode="reflect")[0, 0]
    win = torch.hann_window(N_FFT, device=buf.device)
    stft = torch.stft(buf, N_FFT, HOP, window=win, center=False, return_complex=True)   # [B,201,frames]
    Tmax = max(T)
    power = stft[..., :Tmax].abs() ** 2
    mel = filters @ power                                          # [B,128,Tmax]
    log = torch.clamp(mel, min=1e-10).log10()
    valid = torch.arange(Tmax, device=buf.device)[None, :] < torch.tensor(T, device=buf.device)[:, None]  # [B,Tmax]
    mx = log.masked_fill(~valid[:, None, :], float("-inf")).amax(dim=(1, 2), keepdim=True)              # per-clip max
    log = torch.maximum(log, mx - 8.0)
    log = (log + 4.0) / 4.0
    return log.masked_fill(~valid[:, None, :], 0.0), T            # padding frames = 0 (like reference)


# ---------------- step 2: batched encoder ----------------
def encode_batch(mel, T, w):
    """mel [B,128,Tmax], T frame counts -> list of [N_i, 1024] audio embeddings (one per clip)."""
    p, dev, dt = "model.audio_tower.", mel.device, w["model.audio_tower.conv2d1.weight"].dtype
    B = mel.shape[0]
    C = [math.ceil(t / 100) for t in T]                            # real 1 s chunks per clip

    # a) all real chunks of all clips -> ONE conv batch  [sum C, 1, 128, 100]
    padded = F.pad(mel, (0, max(C) * 100 - mel.shape[2]))
    chunks = torch.cat([padded[i, :, :C[i] * 100].reshape(128, C[i], 100).permute(1, 0, 2) for i in range(B)])
    x = chunks.unsqueeze(1).to(dt)
    for i in (1, 2, 3):
        x = F.gelu(F.conv2d(x, w[f"{p}conv2d{i}.weight"], w[f"{p}conv2d{i}.bias"], stride=2, padding=1))
    n, c, f, t = x.shape
    x = x.permute(0, 3, 1, 2).reshape(n, t, c * f) @ w[f"{p}conv_out.weight"].T + sinusoids(t, D).to(x)   # [sumC,13,896]

    # b) pack tokens into 104-token windows; a window holds 8 chunks of ONE clip
    W = [math.ceil(ci / 8) for ci in C]
    nwin = sum(W)
    win_tok = torch.zeros(nwin * WIN, D, device=dev, dtype=x.dtype)
    nvalid = torch.zeros(nwin, dtype=torch.long)
    dst, src, out_index = [], [], []                               # flat index maps
    chunk0, win0 = 0, 0
    for i in range(B):
        valid_per_chunk = [13] * (C[i] - 1) + [post_conv_len(T[i] - (C[i] - 1) * 100)]
        idx_i = []
        for c_ in range(C[i]):
            wslot, inwin = win0 + c_ // 8, (c_ % 8) * 13
            for t_ in range(valid_per_chunk[c_]):
                dst.append(wslot * WIN + inwin + t_)
                src.append((chunk0 + c_) * 13 + t_)
            nvalid[wslot] += valid_per_chunk[c_]
        out_index.append(len(dst))
        chunk0 += C[i]; win0 += W[i]
    dst_t = torch.tensor(dst, device=dev); src_t = torch.tensor(src, device=dev)
    win_tok[dst_t] = x.reshape(-1, D)[src_t]
    # valid tokens inside a window are contiguous only per chunk; build exact key mask from dst
    keyvalid = torch.zeros(nwin * WIN, dtype=torch.bool, device=dev); keyvalid[dst_t] = True
    keymask = keyvalid.view(nwin, 1, 1, WIN)

    # c) 18 layers on all windows at once
    x = win_tok
    for L in range(18):
        q = f"{p}layers.{L}."
        h = F.layer_norm(x, (D,), w[q + "self_attn_layer_norm.weight"], w[q + "self_attn_layer_norm.bias"])
        Q, K, V = (F.linear(h, w[q + f"self_attn.{nm}_proj.weight"], w[q + f"self_attn.{nm}_proj.bias"])
                   .view(nwin, WIN, N_HEADS, -1).transpose(1, 2) for nm in ("q", "k", "v"))
        o = F.scaled_dot_product_attention(Q, K, V, attn_mask=keymask)
        x = x + F.linear(o.transpose(1, 2).reshape(nwin * WIN, D), w[q + "self_attn.out_proj.weight"], w[q + "self_attn.out_proj.bias"])
        h = F.layer_norm(x, (D,), w[q + "final_layer_norm.weight"], w[q + "final_layer_norm.bias"])
        x = x + F.linear(F.gelu(F.linear(h, w[q + "fc1.weight"], w[q + "fc1.bias"])), w[q + "fc2.weight"], w[q + "fc2.bias"])
    x = F.layer_norm(x, (D,), w[p + "ln_post.weight"], w[p + "ln_post.bias"])
    m = "model.multi_modal_projector."
    x = x[dst_t]                                                   # keep only real tokens, in clip order
    x = F.linear(F.gelu(F.linear(x, w[m + "linear_1.weight"], w[m + "linear_1.bias"])), w[m + "linear_2.weight"], w[m + "linear_2.bias"])
    return list(torch.split(x, [b - a for a, b in zip([0] + out_index[:-1], out_index)]))
