"""Triton kernel: encoder conv1 (1 -> 480 ch, 3x3, stride 2, pad 1) + GELU, written straight to NHWC (channels_last)."""
import torch
import triton
import triton.language as tl


@triton.jit
def conv1_gelu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, NPIX,
                      H_IN: tl.constexpr, W_IN: tl.constexpr, H_OUT: tl.constexpr, W_OUT: tl.constexpr,
                      C: tl.constexpr, CP: tl.constexpr, BLOCK_P: tl.constexpr):
    # each program: BLOCK_P output pixels x all 480 channels
    pix = tl.program_id(0).to(tl.int64) * BLOCK_P + tl.arange(0, BLOCK_P)   # flat (n, h, w); int64: N*H*W*C > 2^31
    pmask = pix < NPIX
    wo = pix % W_OUT
    t = pix // W_OUT
    ho = t % H_OUT
    n = t // H_OUT
    c = tl.arange(0, CP)
    cmask = c < C
    acc = tl.zeros([BLOCK_P, CP], tl.float32)
    for kh in tl.static_range(3):
        for kw in tl.static_range(3):
            hi = ho * 2 - 1 + kh
            wi = wo * 2 - 1 + kw
            ok = pmask & (hi >= 0) & (hi < H_IN) & (wi >= 0) & (wi < W_IN)
            xv = tl.load(x_ptr + (n * H_IN + hi) * W_IN + wi, mask=ok, other=0.0).to(tl.float32)   # 1 input channel
            wv = tl.load(w_ptr + c * 9 + kh * 3 + kw, mask=cmask, other=0.0).to(tl.float32)
            acc += xv[:, None] * wv[None, :]
    acc += tl.load(b_ptr + c, mask=cmask, other=0.0).to(tl.float32)[None, :]
    y = acc.to(tl.bfloat16).to(tl.float32)                              # conv output rounded like cuDNN's bf16 output
    y = 0.5 * y * (1.0 + tl.erf(y * 0.7071067811865476))                # exact GELU (same as F.gelu default)
    tl.store(out_ptr + pix[:, None] * C + c[None, :], y.to(tl.bfloat16), mask=pmask[:, None] & cmask[None, :])


def conv1_gelu(x, w, b, out=None, BLOCK_P=16, num_warps=4):
    """x [N,1,128,100] bf16 contiguous -> [N,480,64,50] bf16 in channels_last memory."""
    N, _, H, W = x.shape
    Ho, Wo = (H - 1) // 2 + 1, (W - 1) // 2 + 1
    if out is None:
        out = torch.empty(N, 480, Ho, Wo, device=x.device, dtype=torch.bfloat16, memory_format=torch.channels_last)
    npix = N * Ho * Wo
    conv1_gelu_kernel[(triton.cdiv(npix, BLOCK_P),)](x, w, b, out, npix, H_IN=H, W_IN=W, H_OUT=Ho, W_OUT=Wo,
                                                      C=480, CP=512, BLOCK_P=BLOCK_P, num_warps=num_warps)
    return out
