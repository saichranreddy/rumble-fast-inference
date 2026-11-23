"""Hand-written Triton kernels for the 1-token decode step (everything between the matmuls)."""
import triton
import triton.language as tl


@triton.jit
def add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, h_ptr, eps, N: tl.constexpr, HAS_RES: tl.constexpr):
    # x = x + r (in place, the residual stream);  h = rmsnorm(x) * w
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + offs)
    if HAS_RES:
        x = (x.to(tl.float32) + tl.load(r_ptr + offs).to(tl.float32)).to(tl.bfloat16)
        tl.store(x_ptr + offs, x)
    xf = x.to(tl.float32)
    y = (xf * tl.rsqrt(tl.sum(xf * xf, 0) / N + eps)).to(tl.bfloat16)
    w = tl.load(w_ptr + offs)
    tl.store(h_ptr + offs, (w.to(tl.float32) * y.to(tl.float32)).to(tl.bfloat16))


@triton.jit
def qk_norm_rope_cache_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, pos_ptr, kc_ptr, vc_ptr, q_out_ptr, eps,
                              MAXLEN: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
    # one program per head: programs 0..15 = q heads, 16..23 = k heads (which also copy their v head)
    pid = tl.program_id(0)
    pos = tl.load(pos_ptr)
    half = tl.arange(0, HD // 2)
    if pid < NQ:
        base = pid * HD
        wp = qn_ptr
    else:
        base = NQ * HD + (pid - NQ) * HD
        wp = kn_ptr
    a = tl.load(qkv_ptr + base + half).to(tl.float32)              # first half of the head
    b = tl.load(qkv_ptr + base + HD // 2 + half).to(tl.float32)    # second half
    r = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / HD + eps)  # per-head RMSNorm (QK-norm)
    a = ((a * r).to(tl.bfloat16).to(tl.float32) * tl.load(wp + half).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    b = ((b * r).to(tl.bfloat16).to(tl.float32) * tl.load(wp + HD // 2 + half).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ca = tl.load(cos_ptr + pos * HD + half); cb = tl.load(cos_ptr + pos * HD + HD // 2 + half)
    sa = tl.load(sin_ptr + pos * HD + half); sb = tl.load(sin_ptr + pos * HD + HD // 2 + half)
    oa = (a * ca - b * sa).to(tl.bfloat16)                          # RoPE (rotate-half form)
    ob = (b * cb + a * sb).to(tl.bfloat16)
    if pid < NQ:
        tl.store(q_out_ptr + pid * HD + half, oa)
        tl.store(q_out_ptr + pid * HD + HD // 2 + half, ob)
    else:
        j = pid - NQ
        dst = j * MAXLEN * HD + pos * HD                            # cache[layer][kv_head j][pos]
        tl.store(kc_ptr + dst + half, oa)
        tl.store(kc_ptr + dst + HD // 2 + half, ob)
        d = tl.arange(0, HD)
        tl.store(vc_ptr + dst + d, tl.load(qkv_ptr + NQ * HD + NKV * HD + j * HD + d))


@triton.jit
def decode_attn_kernel(q_ptr, kc_ptr, vc_ptr, pos_ptr, o_ptr, scale,
                       MAXLEN: tl.constexpr, HD: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    # one program per q head; reads only cache positions 0..pos (online softmax, flash-decoding style)
    h = tl.program_id(0)
    base = (h // GROUP) * MAXLEN * HD                               # GQA: 2 q heads share 1 kv head
    n = tl.load(pos_ptr) + 1
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * HD + d).to(tl.float32) * scale
    m_i = tl.max(tl.full([BLOCK], -1e30, tl.float32), 0)
    l_i = tl.sum(tl.zeros([BLOCK], tl.float32), 0)
    acc = tl.zeros([HD], tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        msk = offs < n
        k = tl.load(kc_ptr + base + offs[:, None] * HD + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        s = tl.where(msk, tl.sum(k * q[None, :], 1), -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + base + offs[:, None] * HD + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    tl.store(o_ptr + h * HD + d, (acc / l_i).to(tl.bfloat16))


@triton.jit
def silu_mul_kernel(gu_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    # gu = [gate | up] from the fused matmul -> silu(gate) * up
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gu_ptr + offs).to(tl.float32)
    u = tl.load(gu_ptr + N + offs).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (s * u).to(tl.bfloat16))


# ---------------- split-KV attention (flash-decoding): more programs -> more SMs busy ----------------
@triton.jit
def decode_attn_split_kernel(q_ptr, kc_ptr, vc_ptr, pos_ptr, part_o_ptr, part_ml_ptr, scale,
                             MAXLEN: tl.constexpr, HD: tl.constexpr, GROUP: tl.constexpr,
                             BLOCK: tl.constexpr, SPLITS: tl.constexpr):
    # program (head h, split s) handles cache positions [s*CH, (s+1)*CH) where CH = ceil(n/SPLITS)
    h = tl.program_id(0); sp = tl.program_id(1)
    base = (h // GROUP) * MAXLEN * HD
    n = tl.load(pos_ptr) + 1
    ch = (n + SPLITS - 1) // SPLITS
    lo = sp * ch
    hi = tl.minimum(lo + ch, n)
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * HD + d).to(tl.float32) * scale
    m_i = tl.max(tl.full([BLOCK], -1e30, tl.float32), 0)
    l_i = tl.sum(tl.zeros([BLOCK], tl.float32), 0)
    acc = tl.zeros([HD], tl.float32)
    for start in range(lo, hi, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        msk = offs < hi
        k = tl.load(kc_ptr + base + offs[:, None] * HD + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        s = tl.where(msk, tl.sum(k * q[None, :], 1), -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + base + offs[:, None] * HD + d[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        l_i = l_i * alpha + tl.sum(p, 0)
        m_i = m_new
    idx = h * SPLITS + sp
    tl.store(part_o_ptr + idx * HD + d, acc)                 # un-normalized partial output
    tl.store(part_ml_ptr + idx * 2, m_i)                     # partial max
    tl.store(part_ml_ptr + idx * 2 + 1, l_i)                 # partial sum of exp


@triton.jit
def decode_attn_combine_kernel(part_o_ptr, part_ml_ptr, o_ptr, HD: tl.constexpr, SPLITS: tl.constexpr):
    # merge the SPLITS partial softmaxes of head h:  o = sum_s e^(m_s-M) acc_s / sum_s e^(m_s-M) l_s
    h = tl.program_id(0)
    s = tl.arange(0, SPLITS); d = tl.arange(0, HD)
    m = tl.load(part_ml_ptr + (h * SPLITS + s) * 2)
    l = tl.load(part_ml_ptr + (h * SPLITS + s) * 2 + 1)
    M = tl.max(m, 0)
    sc = tl.exp(m - M)
    acc = tl.load(part_o_ptr + (h * SPLITS + s)[:, None] * HD + d[None, :])
    o = tl.sum(acc * sc[:, None], 0) / tl.sum(l * sc, 0)
    tl.store(o_ptr + h * HD + d, o.to(tl.bfloat16))
