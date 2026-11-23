"""Stage 1b: decode step = 4 cuBLAS matmuls + hand-written Triton kernels per layer, in one CUDA graph."""
import torch
import torch.nn.functional as F
from fast2 import Engine2, MAXLEN, QD
from decoder import NQ, NKV, HD, LAYERS, EPS
from kernels import (add_rmsnorm_kernel, qk_norm_rope_cache_kernel, decode_attn_kernel, silu_mul_kernel,
                     decode_attn_split_kernel, decode_attn_combine_kernel)

FF = 3072


def add_rmsnorm(x, r, w, h):
    add_rmsnorm_kernel[(1,)](x, r if r is not None else x, w, h, EPS, N=1024, HAS_RES=r is not None)


class Engine3(Engine2):
    def __init__(self, w, splits=8, **kw):
        self.splits = splits                      # 0 = one program per head; >0 = split-KV attention
        super().__init__(w, fuse=True, kv_buckets=(512,), compile_step=False, **kw)

    def _attn(self, q, i, o):
        if not self.splits:
            decode_attn_kernel[(NQ,)](q, self.k[i], self.v[i], self.pos, o, HD ** -0.5,
                                      MAXLEN=MAXLEN, HD=HD, GROUP=NQ // NKV, BLOCK=64)
            return
        S = self.splits
        part_o = torch.empty(NQ * S, HD, device="cuda", dtype=torch.float32)
        part_ml = torch.empty(NQ * S, 2, device="cuda", dtype=torch.float32)
        decode_attn_split_kernel[(NQ, S)](q, self.k[i], self.v[i], self.pos, part_o, part_ml, HD ** -0.5,
                                          MAXLEN=MAXLEN, HD=HD, GROUP=NQ // NKV, BLOCK=32, SPLITS=S)
        decode_attn_combine_kernel[(NQ,)](part_o, part_ml, o, HD=HD, SPLITS=S)

    def _step(self, kvlen: int):
        x = self.E[self.tok].clone()                    # [1,1024] residual stream
        h = torch.empty_like(x)
        q = torch.empty(NQ, HD, device="cuda", dtype=torch.bfloat16)
        o = torch.empty_like(q)
        act = torch.empty(1, FF, device="cuda", dtype=torch.bfloat16)
        add_rmsnorm(x, None, self.L[0]["ln1"], h)
        for i, d in enumerate(self.L):
            qkv = F.linear(h, d["qkv"])                                                       # matmul 1
            qk_norm_rope_cache_kernel[(NQ + NKV,)](qkv, d["qn"], d["kn"], self.cos, self.sin, self.pos,
                                                   self.k[i], self.v[i], q, EPS, MAXLEN=MAXLEN, NQ=NQ, NKV=NKV, HD=HD)
            self._attn(q, i, o)
            a = F.linear(o.view(1, QD), d["o"])                                               # matmul 2
            add_rmsnorm(x, a, d["ln2"], h)
            gu = F.linear(h, d["gu"])                                                         # matmul 3
            silu_mul_kernel[(FF // 1024,)](gu, act, N=FF, BLOCK=1024)
            m = F.linear(act, d["down"])                                                      # matmul 4
            add_rmsnorm(x, m, self.L[i + 1]["ln1"] if i + 1 < LAYERS else self.norm_w, h)
        return F.linear(h, self.E).argmax(-1)
