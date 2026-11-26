"""Triton kernels for the batched decoder (B streams x T new tokens each; T=1 is batched decode).

rows_add_rmsnorm_kernel    residual add + RMSNorm, one program per token row
rows_qk_rope_cache_kernel  QK-norm + RoPE for all 32 heads of a row; K/V written straight into the stream's KV slot
slot_attn_kernel           flash attention over a stream's KV (causal by absolute position), both GQA q-heads per program
split_attn_kernel          flash-decoding: same, but the KV range is split across SPLITS programs (partial m, l, acc)
split_merge_kernel         merges the SPLITS partials into the attention output
Paged KV: the cache is a pool of pages [n_pages, PAGE, NKV, HD]; ptab[slot, i] = physical page of positions i*PAGE..(i+1)*PAGE-1.
rows_silu_mul_kernel       silu(gate) * up
"""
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
def rows_silu_mul_kernel(gu_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(gu_ptr + r * 2 * N + offs).to(tl.float32)
    u = tl.load(gu_ptr + r * 2 * N + N + offs).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + r * N + offs, (s * u).to(tl.bfloat16))


@triton.jit
def rows_qk_rope_cache_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, start_ptr, slot_ptr, ntok_ptr,
                                 kc_ptr, vc_ptr, q_out_ptr, eps, T, ptab_ptr,
                                 MAXP: tl.constexpr, PAGE: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr):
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
    page = tl.load(ptab_ptr + slot * MAXP + pos // PAGE, mask=valid, other=0).to(tl.int64)
    cd = ((page * PAGE + pos % PAGE) * NKV + j[:, None]) * HD
    km = (is_k & valid)[:, None]
    vm = ((hh >= NQ + NKV) & valid)[:, None]
    tl.store(kc_ptr + cd + half[None, :], oa, mask=km)
    tl.store(kc_ptr + cd + HD // 2 + half[None, :], ob, mask=km)
    tl.store(vc_ptr + cd + half[None, :], a.to(tl.bfloat16), mask=vm)
    tl.store(vc_ptr + cd + HD // 2 + half[None, :], c.to(tl.bfloat16), mask=vm)


@triton.jit
def _kv_rows(ptab_ptr, slot, kn, MAXP: tl.constexpr, PAGE: tl.constexpr):
    """logical positions kn -> physical rows in the page pool"""
    pg = tl.load(ptab_ptr + slot * MAXP + kn // PAGE).to(tl.int64)
    return pg * PAGE + kn % PAGE


@triton.jit
def _attn_range(q, kc_ptr, vc_ptr, ptab_ptr, slot, kvh, qpos, lo, hi, scale,
                MAXP: tl.constexpr, PAGE: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                ROWS: tl.constexpr, BLOCK_N: tl.constexpr):
    d = tl.arange(0, HD)
    m_i = tl.full([ROWS], -1e30, tl.float32)
    l_i = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HD], tl.float32)
    for n0 in range(lo, hi, BLOCK_N):
        kn = n0 + tl.arange(0, BLOCK_N)
        kmask = kn < hi
        r = _kv_rows(ptab_ptr, slot, tl.where(kmask, kn, 0), MAXP, PAGE)
        off = (r[:, None] * NKV + kvh) * HD + d[None, :]
        k = tl.load(kc_ptr + off, mask=kmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((kn[None, :] <= qpos[:, None]) & kmask[None, :], s, -1e30)
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        v = tl.load(vc_ptr + off, mask=kmask[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        l_i = l_i * alpha + tl.sum(p, 1)
        m_i = m_new
    return m_i, l_i, acc


@triton.jit
def slot_attn_kernel(q_ptr, kc_ptr, vc_ptr, start_ptr, slot_ptr, o_ptr, scale, T, ptab_ptr,
                         MAXP: tl.constexpr, PAGE: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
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
    end = start + tl.minimum(T, (mb + 1) * BLOCK_M)
    m_i, l_i, acc = _attn_range(q, kc_ptr, vc_ptr, ptab_ptr, slot, kvh, qpos, 0, end, scale,
                                MAXP, PAGE, NKV, HD, GROUP * BLOCK_M, BLOCK_N)
    tl.store(o_ptr + qoff, (acc / l_i[:, None]).to(tl.bfloat16), mask=qmask[:, None])


@triton.jit
def split_attn_kernel(q_ptr, kc_ptr, vc_ptr, start_ptr, slot_ptr, pm_ptr, pl_ptr, pacc_ptr, scale, T, ptab_ptr,
                          MAXP: tl.constexpr, PAGE: tl.constexpr, NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                          GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLITS: tl.constexpr):
    """flash-decoding, T <= BLOCK_M: program (b, kvh, sp) covers KV chunk sp of [0, start+T)."""
    b = tl.program_id(0); kvh = tl.program_id(1); sp = tl.program_id(2)
    start = tl.load(start_ptr + b)
    slot = tl.load(slot_ptr + b).to(tl.int64)
    ROWS: tl.constexpr = GROUP * BLOCK_M
    i = tl.arange(0, ROWS)
    head = kvh * GROUP + i // BLOCK_M
    tq = i % BLOCK_M
    qmask = tq < T
    qpos = start + tq
    d = tl.arange(0, HD)
    rows = (b * T + tq).to(tl.int64)
    q = tl.load(q_ptr + (rows[:, None] * NQ + head[:, None]) * HD + d[None, :], mask=qmask[:, None], other=0.0)
    end = start + T
    chunk = tl.cdiv(tl.cdiv(end, SPLITS), BLOCK_N) * BLOCK_N
    lo = sp * chunk
    hi = tl.minimum(end, lo + chunk)
    m_i, l_i, acc = _attn_range(q, kc_ptr, vc_ptr, ptab_ptr, slot, kvh, qpos, lo, hi, scale,
                                MAXP, PAGE, NKV, HD, ROWS, BLOCK_N)
    pid = ((b * NKV + kvh) * SPLITS + sp).to(tl.int64)
    tl.store(pm_ptr + pid * ROWS + i, m_i)
    tl.store(pl_ptr + pid * ROWS + i, l_i)
    tl.store(pacc_ptr + (pid * ROWS + i[:, None]) * HD + d[None, :], acc)


@triton.jit
def split_merge_kernel(pm_ptr, pl_ptr, pacc_ptr, o_ptr, T,
                           NQ: tl.constexpr, NKV: tl.constexpr, HD: tl.constexpr,
                           GROUP: tl.constexpr, BLOCK_M: tl.constexpr, SPLITS: tl.constexpr):
    b = tl.program_id(0); kvh = tl.program_id(1)
    ROWS: tl.constexpr = GROUP * BLOCK_M
    i = tl.arange(0, ROWS)
    d = tl.arange(0, HD)
    base = ((b * NKV + kvh) * SPLITS).to(tl.int64)
    M = tl.full([ROWS], -1e30, tl.float32)
    for sp in range(SPLITS):
        M = tl.maximum(M, tl.load(pm_ptr + (base + sp) * ROWS + i))
    L = tl.zeros([ROWS], tl.float32)
    acc = tl.zeros([ROWS, HD], tl.float32)
    for sp in range(SPLITS):
        w = tl.exp(tl.load(pm_ptr + (base + sp) * ROWS + i) - M)
        L += w * tl.load(pl_ptr + (base + sp) * ROWS + i)
        acc += w[:, None] * tl.load(pacc_ptr + ((base + sp) * ROWS + i[:, None]) * HD + d[None, :])
    head = kvh * GROUP + i // BLOCK_M
    tq = i % BLOCK_M
    rows = (b * T + tq).to(tl.int64)
    tl.store(o_ptr + (rows[:, None] * NQ + head[:, None]) * HD + d[None, :], (acc / L[:, None]).to(tl.bfloat16),
             mask=(tq < T)[:, None])
