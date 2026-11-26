"""Batched decoder: B streams x T new tokens per call, per-stream KV slots, Triton kernels + cuBLAS, CUDA graph per (B,T).
T=104/128 -> batched prefill of a window;  T=1 -> batched decode.
Paged KV: one pool of PAGE-position pages shared by all streams; a stream takes pages as it grows and gives them
back when it starts a new utterance (a call at start position 0). maxlen is only a logical limit per stream.
Flash-decoding (FLASHDEC=1, off by default): for T <= 16 and small B, attention splits each stream's KV range."""
import os, time, torch
import torch.nn.functional as F
from decoder import H, NQ, NKV, HD, LAYERS, EPS, THETA, P
from kernels_batch import (rows_add_rmsnorm_kernel, rows_qk_rope_cache_kernel, slot_attn_kernel, rows_silu_mul_kernel,
                           split_attn_kernel, split_merge_kernel)

QD, KD, FF = NQ * HD, NKV * HD, 3072
PAGE = 32                                            # positions per KV page (= attention BLOCK_N)
FLASHDEC = os.environ.get("FLASHDEC", "0") == "1"    # 1 = split-K attention (off by default: ~no gain on short clips)
def n_splits(B):
    """KV splits so that B x 8 KV heads x splits fills the 142 SMs ~twice; 1 = plain kernel"""
    if not FLASHDEC or B > 32: return 1
    return {1: 16, 2: 16, 4: 8, 8: 4, 16: 2, 32: 2}.get(B, 1)


class BatchLM:
    def __init__(self, w, slots=256, maxlen=512, bmax=256, tmax=192, pages=None):
        dev = "cuda"
        self.S, self.M = slots, maxlen
        self.E, self.norm_w = w[P + "embed_tokens.weight"], w[P + "norm.weight"]
        self.L = []
        for i in range(LAYERS):
            q = f"{P}layers.{i}."
            self.L.append(dict(
                ln1=w[q + "input_layernorm.weight"], ln2=w[q + "post_attention_layernorm.weight"],
                qn=w[q + "self_attn.q_norm.weight"], kn=w[q + "self_attn.k_norm.weight"], o=w[q + "self_attn.o_proj.weight"],
                qkv=torch.cat([w[q + f"self_attn.{n}_proj.weight"] for n in "qkv"]).contiguous(),
                gu=torch.cat([w[q + "mlp.gate_proj.weight"], w[q + "mlp.up_proj.weight"]]).contiguous(),
                down=w[q + "mlp.down_proj.weight"]))
        # paged KV pool [layer, page, pos-in-page, head, 128] + page table [slot, logical page]
        self.MAXP = (maxlen + tmax + PAGE - 1) // PAGE
        self.NP = pages if pages is not None else slots * ((maxlen + PAGE - 1) // PAGE)
        self.k = torch.zeros(LAYERS, self.NP, PAGE, NKV, HD, device=dev, dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        self.ptab_cpu = torch.zeros(slots, self.MAXP, dtype=torch.int32)
        self.ptab = torch.zeros(slots, self.MAXP, dtype=torch.int32, device=dev)
        self.free = list(range(self.NP - 1, -1, -1)); self.owned = [[] for _ in range(slots)]
        self.peak_pages, self._dirty = 0, False
        # flash-decoding partials (max B*splits = 64 programs per KV head, 32 rows each)
        self.pm = torch.empty(64 * NKV * 32, device=dev, dtype=torch.float32)
        self.pl = torch.empty_like(self.pm)
        self.pacc = torch.empty(64 * NKV * 32, HD, device=dev, dtype=torch.float32)
        self._dslot_cpu, self._dpos_cpu = [], []
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
        f = torch.arange(maxlen + tmax, device=dev).float()[:, None] * inv[None]
        self.cos, self.sin = torch.cat([f, f], -1).cos().contiguous(), torch.cat([f, f], -1).sin().contiguous()
        self.xbuf = torch.zeros(bmax * tmax, H, device=dev, dtype=torch.bfloat16)      # static inputs
        self.slot = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.start = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.ntok = torch.ones(bmax, dtype=torch.long, device=dev)
        self.arb = torch.arange(bmax, device=dev)
        self.graphs, self.outs, self.pool = {}, {}, None
        self.vgraphs, self.vouts = {}, {}
        # fast decode path: tokens / slots / positions live on the GPU between steps
        self.dtok = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.dslot = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.dpos = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.dgraphs = {}

    def _core(self, B: int, T: int, allpos: bool = False):
        R = B * T
        x = self.xbuf[:R].clone()                                        # residual stream [R,1024]
        h = torch.empty_like(x)
        q = torch.empty(R, NQ, HD, device="cuda", dtype=torch.bfloat16)
        o = torch.empty_like(q)
        act = torch.empty(R, FF, device="cuda", dtype=torch.bfloat16)
        slot, start, ntok = self.slot[:B], self.start[:B], self.ntok[:B]
        BM = 64 if T > 16 else 16
        SP = n_splits(B) if T <= 16 else 1
        rows_add_rmsnorm_kernel[(R,)](x, x, self.L[0]["ln1"], h, EPS, N=H, HAS_RES=False)
        for i, d in enumerate(self.L):
            qkv = F.linear(h, d["qkv"])
            rows_qk_rope_cache_kernel[(R,)](qkv, d["qn"], d["kn"], self.cos, self.sin, start, slot, ntok,
                                               self.k[i], self.v[i], q, EPS, T, self.ptab,
                                               MAXP=self.MAXP, PAGE=PAGE, NQ=NQ, NKV=NKV, HD=HD, num_warps=4)
            if SP > 1:                                                   # flash-decoding: split KV, then merge
                split_attn_kernel[(B, NKV, SP)](q, self.k[i], self.v[i], start, slot, self.pm, self.pl, self.pacc,
                                                HD ** -0.5, T, self.ptab, MAXP=self.MAXP, PAGE=PAGE, NQ=NQ, NKV=NKV,
                                                HD=HD, GROUP=NQ // NKV, BLOCK_M=16, BLOCK_N=PAGE, SPLITS=SP,
                                                num_warps=4, num_stages=2)
                split_merge_kernel[(B, NKV)](self.pm, self.pl, self.pacc, o, T, NQ=NQ, NKV=NKV, HD=HD,
                                             GROUP=NQ // NKV, BLOCK_M=16, SPLITS=SP, num_warps=4)
            else:
                slot_attn_kernel[(B, NKV, triton_cdiv(T, BM))](q, self.k[i], self.v[i], start, slot, o, HD ** -0.5, T,
                                                                  self.ptab, MAXP=self.MAXP, PAGE=PAGE, NQ=NQ, NKV=NKV,
                                                                  HD=HD, GROUP=NQ // NKV, BLOCK_M=BM, BLOCK_N=PAGE,
                                                                  num_warps=8, num_stages=2)
            a = F.linear(o.view(R, QD), d["o"])
            rows_add_rmsnorm_kernel[(R,)](x, a, d["ln2"], h, EPS, N=H, HAS_RES=True)
            gu = F.linear(h, d["gu"])
            rows_silu_mul_kernel[(R, FF // 1024)](gu, act, N=FF, BLOCK=1024)
            m = F.linear(act, d["down"])
            nw = self.L[i + 1]["ln1"] if i + 1 < LAYERS else self.norm_w
            rows_add_rmsnorm_kernel[(R,)](x, m, nw, h, EPS, N=H, HAS_RES=True)
        if allpos:                                                       # verify: argmax at every position [B, T]
            return torch.cat([F.linear(h[i:i + 2048], self.E).argmax(-1) for i in range(0, R, 2048)]).view(B, T)
        last = h.index_select(0, self.arb[:B] * T + ntok - 1)            # final-normed hidden of each stream's last real token
        return F.linear(last, self.E).argmax(-1)

    def _load(self, x_list, slots, starts, T):
        B = len(x_list)
        xb = self.xbuf[:B * T].view(B, T, H)
        for b, xe in enumerate(x_list):
            xb[b, :xe.shape[0]] = xe
            xb[b, xe.shape[0]:] = 0
        self.slot[:B] = torch.tensor(slots); self.start[:B] = torch.tensor(starts)
        self.ntok[:B] = torch.tensor([xe.shape[0] for xe in x_list])
        for sl, st in zip(slots, starts): self.ensure(sl, st + T, new=(st == 0))
        self.sync_ptab()
        return B

    # ---------------- paged KV allocator (CPU side) ----------------
    def ensure(self, slot, upto, new=False):
        """make sure positions [0, upto) of slot have pages; new=True first returns the slot's old pages"""
        own = self.owned[slot]
        if new and own:
            self.free.extend(own); own.clear()
        need = (upto + PAGE - 1) // PAGE
        while len(own) < need:
            if not self.free: raise RuntimeError(f"KV pool out of pages ({self.NP} pages of {PAGE})")
            pg = self.free.pop(); self.ptab_cpu[slot, len(own)] = pg; own.append(pg); self._dirty = True
        self.peak_pages = max(self.peak_pages, self.NP - len(self.free))

    def sync_ptab(self):
        if self._dirty:
            self.ptab.copy_(self.ptab_cpu); self._dirty = False      # ordered copy (CPU may edit ptab_cpu right after)

    def pages_used(self):
        return self.NP - len(self.free)

    @staticmethod
    def T_for(n):
        return next(t for t in (1, 16, 104, 128) if t >= n)

    @torch.no_grad()
    def run(self, x_list, slots, starts, mode="graph"):
        T = self.T_for(max(xe.shape[0] for xe in x_list))
        B = self._load(x_list, slots, starts, T)
        if mode == "eager":
            return self._core(B, T)
        if (B, T) not in self.graphs:
            self.capture(B, T)
        self.graphs[(B, T)].replay()
        return self.outs[(B, T)]

    VT = (16, 32, 64, 128, 192)

    @torch.no_grad()
    def verify(self, x_list, slots, starts):
        """Like run(), but returns the argmax at every position: [B, T] (T = bucket)."""
        T = next(t for t in self.VT if t >= max(xe.shape[0] for xe in x_list))
        B = self._load(x_list, slots, starts, T)
        if (B, T) not in self.vgraphs:
            self.capture(B, T, allpos=True)
        self.vgraphs[(B, T)].replay()
        return self.vouts[(B, T)]

    def capture(self, B, T, allpos=False):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2): self._core(B, T, allpos)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = self._core(B, T, allpos)
        self.pool = g.pool()
        if allpos: self.vouts[(B, T)], self.vgraphs[(B, T)] = out, g
        else: self.outs[(B, T)], self.graphs[(B, T)] = out, g


    # ---------------- fast decode path ----------------
    def _decode_core(self, B: int):
        self.xbuf[:B].copy_(self.E[self.dtok[:B]])          # embedding lookup on the GPU
        self.slot[:B].copy_(self.dslot[:B]); self.start[:B].copy_(self.dpos[:B]); self.ntok[:B].fill_(1)
        nxt = self._core(B, 1)
        self.dtok[:B].copy_(nxt)                            # next input token, stays on the GPU
        self.dpos[:B].add_(1)                               # advance positions on the GPU
        return self.dtok

    def capture_decode(self, B):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        save = (self.dtok.clone(), self.dpos.clone())
        with torch.cuda.stream(s):
            for _ in range(2): self._decode_core(B)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._decode_core(B)
        self.pool = g.pool(); self.dgraphs[B] = g
        self.dtok.copy_(save[0]); self.dpos.copy_(save[1])

    def set_decode_rows(self, B, toks, slots, pos, scratch):
        """Only called when the set of decoding streams changes."""
        pad = B - len(toks)
        self.dtok[:B].copy_(torch.tensor(toks + [0] * pad))
        self.dslot[:B].copy_(torch.tensor(slots + [scratch] * pad))
        self.dpos[:B].copy_(torch.tensor(pos + [0] * pad))
        self._dslot_cpu, self._dpos_cpu = slots + [scratch] * pad, pos + [0] * pad

    def decode_step(self, B):
        if B not in self.dgraphs: self.capture_decode(B)
        if self._dpos_cpu:                                  # pages for the position this step writes
            for j in range(B):
                p = self._dpos_cpu[j]
                if p % PAGE == 0 or p >= len(self.owned[self._dslot_cpu[j]]) * PAGE: self.ensure(self._dslot_cpu[j], p + 1)
                self._dpos_cpu[j] = p + 1
            self.sync_ptab()
        self.dgraphs[B].replay()
        return self.dtok


def triton_cdiv(a, b):
    return (a + b - 1) // b
