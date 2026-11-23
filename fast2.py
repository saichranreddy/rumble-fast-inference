"""Stage 1 decoder: fused QKV / gate-up weights, KV-length decode buckets, optional max-autotune."""
import time, torch
import torch._dynamo
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.cache_size_limit = 256
import torch.nn.functional as F
from decoder import H, NQ, NKV, HD, LAYERS, EPS, THETA, AUDIO_PAD, EOS, P, build_prompt, tok

MAXLEN = 512
QD, KD = NQ * HD, NKV * HD                     # 2048, 1024


def rms_norm(x, w):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)


def rope(x, cos, sin):
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return (x.float() * cos[:, None] + torch.cat([-x2, x1], -1).float() * sin[:, None]).to(x.dtype)


class Engine2:
    PREFILL_BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512)

    def __init__(self, w, fuse=True, kv_buckets=(128, 256, 384, 512), compile_mode="default", compile_step=True):
        dev = "cuda"
        self.fuse = fuse
        self.E = w[P + "embed_tokens.weight"]
        self.norm_w = w[P + "norm.weight"]
        # ---- per-layer weights; optionally stacked so one matmul does q,k,v (and one does gate,up)
        self.L = []
        for i in range(LAYERS):
            q = f"{P}layers.{i}."
            d = dict(ln1=w[q + "input_layernorm.weight"], ln2=w[q + "post_attention_layernorm.weight"],
                     qn=w[q + "self_attn.q_norm.weight"], kn=w[q + "self_attn.k_norm.weight"],
                     o=w[q + "self_attn.o_proj.weight"], down=w[q + "mlp.down_proj.weight"])
            if fuse:
                d["qkv"] = torch.cat([w[q + "self_attn.q_proj.weight"], w[q + "self_attn.k_proj.weight"],
                                      w[q + "self_attn.v_proj.weight"]]).contiguous()          # [4096, 1024]
                d["gu"] = torch.cat([w[q + "mlp.gate_proj.weight"], w[q + "mlp.up_proj.weight"]]).contiguous()  # [6144, 1024]
            else:
                d.update(q=w[q + "self_attn.q_proj.weight"], k=w[q + "self_attn.k_proj.weight"],
                         v=w[q + "self_attn.v_proj.weight"], g=w[q + "mlp.gate_proj.weight"], u=w[q + "mlp.up_proj.weight"])
            self.L.append(d)

        self.k = torch.zeros(LAYERS, NKV, MAXLEN, HD, device=dev, dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
        f = torch.arange(MAXLEN, device=dev).float()[:, None] * inv[None]
        self.cos, self.sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
        self.ar = torch.arange(MAXLEN, device=dev)
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        self.xbuf = torch.zeros(MAXLEN, H, device=dev, dtype=torch.bfloat16)
        self.last = torch.zeros(1, dtype=torch.long, device=dev)

        opts = dict(fullgraph=True, dynamic=False)
        if compile_mode == "max-autotune":
            opts["mode"] = "max-autotune-no-cudagraphs"          # autotune kernels; we do graphs ourselves
        step_fn = torch.compile(self._step, **opts) if compile_step else self._step
        pre_fn = torch.compile(self._prefill, **opts)

        t0 = time.perf_counter()
        self.kv_buckets = kv_buckets
        self.dgraphs, self.dout, pool = {}, {}, None
        for kvlen in kv_buckets:                                 # one decode graph per KV length
            self.dgraphs[kvlen], self.dout[kvlen], pool = self._cap(lambda kv=kvlen: step_fn(kv), pool)
        self.pgraphs, self.pout = {}, {}
        for B in self.PREFILL_BUCKETS:                           # one prefill graph per prompt length
            self.pgraphs[B], self.pout[B], pool = self._cap(lambda b=B: pre_fn(b), pool)
        self.k.zero_(); self.v.zero_()
        self.setup_s = time.perf_counter() - t0

    @staticmethod
    def _cap(fn, pool):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool):
            out = fn()
        torch.cuda.synchronize()
        return g, out, g.pool()

    # -------- shared layer math --------
    def _qkv(self, h, d, T):
        if self.fuse:
            qkv = F.linear(h, d["qkv"])                         # ONE matmul -> [T, 4096]
            Q, K, V = qkv.split([QD, KD, KD], -1)
        else:
            Q, K, V = F.linear(h, d["q"]), F.linear(h, d["k"]), F.linear(h, d["v"])
        return Q.reshape(T, NQ, HD), K.reshape(T, NKV, HD), V.reshape(T, NKV, HD)

    def _mlp(self, h, d):
        if self.fuse:
            g, u = F.linear(h, d["gu"]).chunk(2, -1)            # ONE matmul -> [T, 6144]
        else:
            g, u = F.linear(h, d["g"]), F.linear(h, d["u"])
        return F.linear(F.silu(g) * u, d["down"])

    # -------- decode: 1 token, attends to cache[:kvlen] --------
    def _step(self, kvlen: int):
        pos = self.pos
        x = self.E[self.tok]
        cos, sin = self.cos[pos], self.sin[pos]
        mask = (self.ar[:kvlen] <= pos)[None, None, None, :]
        for i, d in enumerate(self.L):
            h = rms_norm(x, d["ln1"])
            Q, K, V = self._qkv(h, d, 1)
            Q = rope(rms_norm(Q, d["qn"]), cos, sin)
            K = rope(rms_norm(K, d["kn"]), cos, sin)
            self.k[i].index_copy_(1, pos, K.transpose(0, 1))
            self.v[i].index_copy_(1, pos, V.transpose(0, 1))
            o = F.scaled_dot_product_attention(Q.transpose(0, 1)[None], self.k[i, :, :kvlen][None],
                                               self.v[i, :, :kvlen][None], attn_mask=mask, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(1, QD), d["o"])
            x = x + self._mlp(rms_norm(x, d["ln2"]), d)
        return F.linear(rms_norm(x, self.norm_w), self.E).argmax(-1)

    # -------- prefill: B tokens (padded), causal --------
    def _prefill(self, B: int):
        x = self.xbuf[:B]
        cos, sin = self.cos[:B], self.sin[:B]
        for i, d in enumerate(self.L):
            h = rms_norm(x, d["ln1"])
            Q, K, V = self._qkv(h, d, B)
            Q = rope(rms_norm(Q, d["qn"]), cos, sin)
            K = rope(rms_norm(K, d["kn"]), cos, sin)
            self.k[i, :, :B] = K.transpose(0, 1); self.v[i, :, :B] = V.transpose(0, 1)
            o = F.scaled_dot_product_attention(Q.transpose(0, 1)[None], K.transpose(0, 1)[None],
                                               V.transpose(0, 1)[None], is_causal=True, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(B, QD), d["o"])
            x = x + self._mlp(rms_norm(x, d["ln2"]), d)
        last = x.index_select(0, self.last)
        return F.linear(rms_norm(last, self.norm_w), self.E).argmax(-1)

    # -------- runtime --------
    def prefill(self, x):
        T = x.shape[0]
        B = next(b for b in self.PREFILL_BUCKETS if b >= T)
        self.xbuf[:T].copy_(x); self.xbuf[T:B].zero_(); self.last.fill_(T - 1)
        self.pgraphs[B].replay()
        return self.pout[B]

    def step(self, p):
        kv = next(b for b in self.kv_buckets if b > p)         # smallest graph whose cache covers position p
        self.dgraphs[kv].replay()
        return self.dout[kv]

    @torch.no_grad()
    def transcribe(self, audio_emb, max_new=256):
        ids = build_prompt(audio_emb.shape[0]).cuda()
        x = self.E[ids].clone(); x[ids == AUDIO_PAD] = audio_emb.to(x.dtype)
        nxt = self.prefill(x)
        out, p = [], len(ids)
        for _ in range(max_new):
            t = int(nxt)
            if t in EOS:
                break
            out.append(t)
            self.tok.copy_(nxt); self.pos.fill_(p)
            nxt = self.step(p); p += 1
        return tok.decode(out), out
