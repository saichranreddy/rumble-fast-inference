"""Triton kernels for the batched decoder (B streams x T new tokens; T=1 is batched decode)."""
import triton
import triton.language as tl


@triton.jit
def rows_add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, h_ptr, eps, N: tl.constexpr, HAS_RES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, N)
    x = tl.load(x_ptr + row * N + offs)
    if HAS_RES:
        x = (x.to(tl.float32) + tl.load(r_ptr + row * N + offs).to(tl.float32)).to(tl.bfloat16)
        tl.store(x_ptr + row * N + offs, x)
    xf = x.to(tl.float32)
    y = (xf * tl.rsqrt(tl.sum(xf * xf, 0) / N + eps)).to(tl.bfloat16)
    tl.store(h_ptr + row * N + offs, (tl.load(w_ptr + offs).to(tl.float32) * y.to(tl.float32)).to(tl.bfloat16))


@triton.jit
def rows_qk_rope_cache_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, start_ptr, slot_ptr, ntok_ptr,
                              kc_ptr, vc_ptr, q_out_ptr, eps, T,
                              M: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
    # program (row r = b*T + t, head h): QK-norm + RoPE; K/V written straight into stream b's slot at its position
    r = tl.program_id(0).to(tl.int64); h = tl.program_id(1)
    b = r // T; t = r % T
    pos = tl.load(start_ptr + b) + t
    half = tl.arange(0, HD // 2)
    QKV = (NQ + 2 * NKV) * HD
    if h < NQ:
        base = r * QKV + h * HD
        wp = qn_ptr
    else:
        base = r * QKV + NQ * HD + (h - NQ) * HD
        wp = kn_ptr
    a = tl.load(qkv_ptr + base + half).to(tl.float32)
    c = tl.load(qkv_ptr + base + HD // 2 + half).to(tl.float32)
    rs = tl.rsqrt((tl.sum(a * a, 0) + tl.sum(c * c, 0)) / HD + eps)
    a = ((a * rs).to(tl.bfloat16).to(tl.float32) * tl.load(wp + half).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    c = ((c * rs).to(tl.bfloat16).to(tl.float32) * tl.load(wp + HD // 2 + half).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    ca = tl.load(cos_ptr + pos * HD + half); cb = tl.load(cos_ptr + pos * HD + HD // 2 + half)
    sa = tl.load(sin_ptr + pos * HD + half); sb = tl.load(sin_ptr + pos * HD + HD // 2 + half)
    oa = (a * ca - c * sa).to(tl.bfloat16)
    ob = (c * cb + a * sb).to(tl.bfloat16)
    if h < NQ:
        dst = (r * NQ + h) * HD
        tl.store(q_out_ptr + dst + half, oa); tl.store(q_out_ptr + dst + HD // 2 + half, ob)
    else:
        if t < tl.load(ntok_ptr + b):                                   # padded tokens never touch the cache
            j = h - NQ
            slot = tl.load(slot_ptr + b).to(tl.int64)
            dst = ((slot * M + pos) * NKV + j) * HD
            tl.store(kc_ptr + dst + half, oa); tl.store(kc_ptr + dst + HD // 2 + half, ob)
            d = tl.arange(0, HD)
            tl.store(vc_ptr + dst + d, tl.load(qkv_ptr + r * QKV + NQ * HD + NKV * HD + j * HD + d))


@triton.jit
def slot_attn_kernel(q_ptr, kc_ptr, vc_ptr, start_ptr, slot_ptr, o_ptr, scale, T,
                     M: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                     GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # flash attention: queries = stream b's new tokens, keys = stream b's slot positions 0..(its position), causal
    b = tl.program_id(0); h = tl.program_id(1); mb = tl.program_id(2)
    start = tl.load(start_ptr + b)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    tq = mb * BLOCK_M + tl.arange(0, BLOCK_M)
    qmask = tq < T
    qpos = start + tq
    d = tl.arange(0, HD)
    rows = (b * T + tq).to(tl.int64)
    q = tl.load(q_ptr + (rows[:, None] * NQ + h) * HD + d[None, :], mask=qmask[:, None], other=0.0)
    kbase = slot * M * NKV * HD + (h // GROUP) * HD
    m_i = tl.full([BLOCK_M], -1e30, tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HD], tl.float32)
    end = start + tl.minimum(T, (mb + 1) * BLOCK_M)                 # keys this query block can see
    for n0 in range(0, end, BLOCK_N):
        kn = n0 + tl.arange(0, BLOCK_N)
        kmask = kn < end
        k = tl.load(kc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((kn[None, :] <= qpos[:, None]) & kmask[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=kmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + (rows[:, None] * NQ + h) * HD + d[None, :], o.to(tl.bfloat16), mask=qmask[:, None])


@triton.jit
def rows_silu_mul_kernel(gu_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gu_ptr + r * 2 * N + offs).to(tl.float32)
    u = tl.load(gu_ptr + r * 2 * N + N + offs).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * N + offs, (s * u).to(tl.bfloat16))


# ---------------- v2: one program per token row, all 32 heads at once ----------------
@triton.jit
def rows_qk_rope_cache_v2_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, start_ptr, slot_ptr, ntok_ptr,
                                 kc_ptr, vc_ptr, q_out_ptr, eps, T,
                                 M: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    b = r // T; t = r % T
    pos = tl.load(start_ptr + b) + t
    valid = t < tl.load(ntok_ptr + b)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    hh = tl.arange(0, 32)                                 # 0..15 q, 16..23 k, 24..31 v
    half = tl.arange(0, HD // 2)
    row = qkv_ptr + r * (32 * HD)
    a = tl.load(row + hh[:, None] * HD + half[None, :]).to(tl.float32)            # [32,64] first halves
    c = tl.load(row + hh[:, None] * HD + HD // 2 + half[None, :]).to(tl.float32)  # [32,64] second halves
    is_q = hh < NQ
    is_k = (hh >= NQ) & (hh < NQ + NKV)
    wa = tl.where(is_q[:, None], tl.load(qn_ptr + half)[None, :], tl.load(kn_ptr + half)[None, :]).to(tl.float32)
    wc = tl.where(is_q[:, None], tl.load(qn_ptr + HD // 2 + half)[None, :], tl.load(kn_ptr + HD // 2 + half)[None, :]).to(tl.float32)
    rs = tl.rsqrt((tl.sum(a * a, 1) + tl.sum(c * c, 1)) / HD + eps)[:, None]
    an = ((a * rs).to(tl.bfloat16).to(tl.float32) * wa).to(tl.bfloat16).to(tl.float32)
    cn = ((c * rs).to(tl.bfloat16).to(tl.float32) * wc).to(tl.bfloat16).to(tl.float32)
    ca = tl.load(cos_ptr + pos * HD + half)[None, :]; cb = tl.load(cos_ptr + pos * HD + HD // 2 + half)[None, :]
    sa = tl.load(sin_ptr + pos * HD + half)[None, :]; sb = tl.load(sin_ptr + pos * HD + HD // 2 + half)[None, :]
    oa = (an * ca - cn * sa).to(tl.bfloat16)
    ob = (cn * cb + an * sb).to(tl.bfloat16)
    # q heads -> q_out[r, h]
    qd = q_out_ptr + (r * NQ + hh[:, None]) * HD
    tl.store(qd + half[None, :], oa, mask=is_q[:, None])
    tl.store(qd + HD // 2 + half[None, :], ob, mask=is_q[:, None])
    # k heads -> cache[slot, pos, j];  v heads (raw) -> cache[slot, pos, j]
    j = tl.where(is_k, hh - NQ, hh - NQ - NKV)
    cd = ((slot * M + pos) * NKV + j[:, None]) * HD
    km = (is_k & valid)[:, None]
    vm = ((hh >= NQ + NKV) & valid)[:, None]
    tl.store(kc_ptr + cd + half[None, :], oa, mask=km)
    tl.store(kc_ptr + cd + HD // 2 + half[None, :], ob, mask=km)
    tl.store(vc_ptr + cd + half[None, :], a.to(tl.bfloat16), mask=vm)
    tl.store(vc_ptr + cd + HD // 2 + half[None, :], c.to(tl.bfloat16), mask=vm)


# ---------------- v2 attention: one program = both q heads of a GQA group (K/V loaded once) ----------------
@triton.jit
def slot_attn_gqa_kernel(q_ptr, kc_ptr, vc_ptr, start_ptr, slot_ptr, o_ptr, scale, T,
                         M: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                         GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0); kvh = tl.program_id(1); mb = tl.program_id(2)
    start = tl.load(start_ptr + b)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    i = tl.arange(0, GROUP * BLOCK_M)                    # rows: [head 2kvh: BLOCK_M tokens][head 2kvh+1: BLOCK_M tokens]
    head = kvh * GROUP + i // BLOCK_M
    tq = mb * BLOCK_M + i % BLOCK_M
    qmask = tq < T
    qpos = start + tq
    d = tl.arange(0, HD)
    rows = (b * T + tq).to(tl.int64)
    qoff = (rows[:, None] * NQ + head[:, None]) * HD + d[None, :]
    q = tl.load(q_ptr + qoff, mask=qmask[:, None], other=0.0)
    kbase = slot * M * NKV * HD + kvh * HD
    m_i = tl.full([GROUP * BLOCK_M], -1e30, tl.float32)
    l_i = tl.zeros([GROUP * BLOCK_M], tl.float32)
    acc = tl.zeros([GROUP * BLOCK_M, HD], tl.float32)
    end = start + tl.minimum(T, (mb + 1) * BLOCK_M)
    for n0 in range(0, end, BLOCK_N):
        kn = n0 + tl.arange(0, BLOCK_N)
        kmask = kn < end
        k = tl.load(kc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((kn[None, :] <= qpos[:, None]) & kmask[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=kmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    tl.store(o_ptr + qoff, (acc / l_i[:, None]).to(tl.bfloat16), mask=qmask[:, None])


# ---------------- dedicated batched DECODE attention (T=1): program = (stream b, kv head) -> both q heads ----------------
@triton.jit
def slot_decode_attn_kernel(q_ptr, kc_ptr, vc_ptr, start_ptr, slot_ptr, o_ptr, scale,
                            M: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                            GROUP: tl.constexpr, BLOCK_N: tl.constexpr):
    b = tl.program_id(0); kvh = tl.program_id(1)
    n = tl.load(start_ptr + b) + 1                                  # keys 0..pos (pos = start, the new token)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    g = tl.arange(0, GROUP); d = tl.arange(0, HD)
    qoff = (b.to(tl.int64) * NQ + kvh * GROUP + g[:, None]) * HD + d[None, :]
    q = tl.load(q_ptr + qoff).to(tl.float32) * scale                # [2,128]
    kbase = slot * M * NKV * HD + kvh * HD
    m_i = tl.full([GROUP], -1e30, tl.float32); l_i = tl.zeros([GROUP], tl.float32)
    acc = tl.zeros([GROUP, HD], tl.float32)
    for n0 in range(0, n, BLOCK_N):
        kn = n0 + tl.arange(0, BLOCK_N); km = kn < n
        k = tl.load(kc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=km[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[:, None, :] * k[None, :, :], 2)                # [2, BLOCK_N]
        s = tl.where(km[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None]); alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + kbase + kn[:, None] * (NKV * HD) + d[None, :], mask=km[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], 1)
        l_i = l_i * alpha + tl.sum(p, 1); m_i = m_new
    tl.store(o_ptr + qoff, (acc / l_i[:, None]).to(tl.bfloat16))
