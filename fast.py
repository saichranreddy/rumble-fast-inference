"""Decoder with static buffers -> CUDA-graph-capturable decode step (+ optional torch.compile)."""
import time, torch
import torch.nn.functional as F
from decoder import H, NQ, NKV, HD, LAYERS, EPS, THETA, AUDIO_PAD, EOS, P, build_prompt, tok

MAXLEN = 512   # max prompt + output tokens per stream (30 s audio ~ 400 audio tokens + text)


def rms_norm(x, w):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(x.dtype)


def rope(x, cos, sin):                       # x [T, heads, 128], cos/sin [T, 128]
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x.float() * cos[:, None] + rot.float() * sin[:, None]).to(x.dtype)


class Engine:
    def __init__(self, w, use_graph=True, use_compile=False):
        self.w, dev = w, "cuda"
        self.E = w[P + "embed_tokens.weight"]
        # KV cache laid out [layer, kv_head, position, 128] so attention reads it contiguously
        self.k = torch.zeros(LAYERS, NKV, MAXLEN, HD, device=dev, dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        # RoPE table for every position, computed once
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
        f = torch.arange(MAXLEN, device=dev).float()[:, None] * inv[None]
        emb = torch.cat([f, f], -1)
        self.cos, self.sin = emb.cos(), emb.sin()
        self.ar = torch.arange(MAXLEN, device=dev)
        # STATIC input buffers: the graph always reads from these exact addresses
        self.tok = torch.zeros(1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)

        step = self._step
        if use_compile:
            step = torch.compile(step, fullgraph=True)
        self.step_fn = step
        self.graph = None
        self.setup_ms = {}
        if use_graph:
            self._capture()
            self._capture_prefill(use_compile)

    # ---------- one decode step: reads self.tok / self.pos, returns next token id ----------
    def _step(self):
        w, pos = self.w, self.pos
        x = self.E[self.tok]                                    # [1, 1024]
        cos, sin = self.cos[pos], self.sin[pos]                 # [1, 128]
        valid = (self.ar <= pos)[None, None, None, :]           # attend to positions 0..pos only
        for L in range(LAYERS):
            q = f"{P}layers.{L}."
            h = rms_norm(x, w[q + "input_layernorm.weight"])
            Q = F.linear(h, w[q + "self_attn.q_proj.weight"]).view(1, NQ, HD)
            K = F.linear(h, w[q + "self_attn.k_proj.weight"]).view(1, NKV, HD)
            V = F.linear(h, w[q + "self_attn.v_proj.weight"]).view(1, NKV, HD)
            Q = rope(rms_norm(Q, w[q + "self_attn.q_norm.weight"]), cos, sin)
            K = rope(rms_norm(K, w[q + "self_attn.k_norm.weight"]), cos, sin)
            self.k[L].index_copy_(1, pos, K.transpose(0, 1))   # write at position `pos` (tensor, not int!)
            self.v[L].index_copy_(1, pos, V.transpose(0, 1))
            o = F.scaled_dot_product_attention(Q.transpose(0, 1)[None], self.k[L][None], self.v[L][None],
                                               attn_mask=valid, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(1, NQ * HD), w[q + "self_attn.o_proj.weight"])
            h = rms_norm(x, w[q + "post_attention_layernorm.weight"])
            g = F.linear(h, w[q + "mlp.gate_proj.weight"]); u = F.linear(h, w[q + "mlp.up_proj.weight"])
            x = x + F.linear(F.silu(g) * u, w[q + "mlp.down_proj.weight"])
        logits = F.linear(rms_norm(x, w[P + "norm.weight"]), self.E)
        return logits.argmax(-1)                                # [1]

    def _capture(self):
        t0 = time.perf_counter()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):                               # warm-up (cuBLAS/compile init) off the graph
            for _ in range(3):
                self.step_fn()
        torch.cuda.current_stream().wait_stream(s)
        t1 = time.perf_counter()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):                       # RECORD: kernels are saved, not run
            self.out = self.step_fn()
        torch.cuda.synchronize()
        self.k.zero_(); self.v.zero_()
        self.setup_ms.update(warmup=(t1 - t0) * 1000, capture=(time.perf_counter() - t1) * 1000)

    def step(self):
        if self.graph is not None:
            self.graph.replay()                                  # ONE launch for all ~840 kernels
            return self.out
        return self.step_fn()

    # ---------- prefill with CUDA graphs: pad prompt length up to a bucket ----------
    # Causal attention: padding tokens sit AFTER the real ones, so real tokens never see them.
    # Their junk K/V (positions >= T) is masked out in decode and later overwritten.
    BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512)

    def _prefill_core(self, B: int):
        w, x = self.w, self.xbuf[:B]
        cos, sin = self.cos[:B], self.sin[:B]
        for L in range(LAYERS):
            q = f"{P}layers.{L}."
            h = rms_norm(x, w[q + "input_layernorm.weight"])
            Q = F.linear(h, w[q + "self_attn.q_proj.weight"]).view(B, NQ, HD)
            K = F.linear(h, w[q + "self_attn.k_proj.weight"]).view(B, NKV, HD)
            V = F.linear(h, w[q + "self_attn.v_proj.weight"]).view(B, NKV, HD)
            Q = rope(rms_norm(Q, w[q + "self_attn.q_norm.weight"]), cos, sin)
            K = rope(rms_norm(K, w[q + "self_attn.k_norm.weight"]), cos, sin)
            self.k[L, :, :B] = K.transpose(0, 1); self.v[L, :, :B] = V.transpose(0, 1)
            o = F.scaled_dot_product_attention(Q.transpose(0, 1)[None], K.transpose(0, 1)[None],
                                               V.transpose(0, 1)[None], is_causal=True, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(B, NQ * HD), w[q + "self_attn.o_proj.weight"])
            h = rms_norm(x, w[q + "post_attention_layernorm.weight"])
            x = x + F.linear(F.silu(F.linear(h, w[q + "mlp.gate_proj.weight"])) * F.linear(h, w[q + "mlp.up_proj.weight"]),
                             w[q + "mlp.down_proj.weight"])
        last = x.index_select(0, self.last)                      # hidden state of the real last token
        return F.linear(rms_norm(last, w[P + "norm.weight"]), self.E).argmax(-1)

    def _capture_prefill(self, use_compile):
        self.xbuf = torch.zeros(MAXLEN, H, device="cuda", dtype=torch.bfloat16)   # static prompt buffer
        self.last = torch.zeros(1, dtype=torch.long, device="cuda")              # static index of last real token
        fn = torch.compile(self._prefill_core, dynamic=False, fullgraph=True) if use_compile else self._prefill_core
        self.pgraphs, self.pout = {}, {}
        pool = None
        t0 = time.perf_counter()
        for B in self.BUCKETS:
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn(B)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self.pout[B] = fn(B)
            pool = g.pool()                                        # bucket graphs share one memory pool
            self.pgraphs[B] = g
        torch.cuda.synchronize()
        self.k.zero_(); self.v.zero_()
        self.setup_ms["prefill_graphs"] = (time.perf_counter() - t0) * 1000

    @torch.no_grad()
    def prefill(self, x):
        T = x.shape[0]
        if getattr(self, "pgraphs", None) is None:
            return self.prefill_eager(x)
        B = next(b for b in self.BUCKETS if b >= T)
        self.xbuf[:T].copy_(x); self.xbuf[T:B].zero_()
        self.last.fill_(T - 1)
        self.pgraphs[B].replay()
        return self.pout[B]

    # ---------- prefill eager (reference) ----------
    @torch.no_grad()
    def prefill_eager(self, x):
        T, w = x.shape[0], self.w
        cos, sin = self.cos[:T], self.sin[:T]
        for L in range(LAYERS):
            q = f"{P}layers.{L}."
            h = rms_norm(x, w[q + "input_layernorm.weight"])
            Q = F.linear(h, w[q + "self_attn.q_proj.weight"]).view(T, NQ, HD)
            K = F.linear(h, w[q + "self_attn.k_proj.weight"]).view(T, NKV, HD)
            V = F.linear(h, w[q + "self_attn.v_proj.weight"]).view(T, NKV, HD)
            Q = rope(rms_norm(Q, w[q + "self_attn.q_norm.weight"]), cos, sin)
            K = rope(rms_norm(K, w[q + "self_attn.k_norm.weight"]), cos, sin)
            self.k[L, :, :T] = K.transpose(0, 1); self.v[L, :, :T] = V.transpose(0, 1)
            o = F.scaled_dot_product_attention(Q.transpose(0, 1)[None], self.k[L, :, :T][None],
                                               self.v[L, :, :T][None], is_causal=True, enable_gqa=True)
            x = x + F.linear(o[0].transpose(0, 1).reshape(T, NQ * HD), w[q + "self_attn.o_proj.weight"])
            h = rms_norm(x, w[q + "post_attention_layernorm.weight"])
            x = x + F.linear(F.silu(F.linear(h, w[q + "mlp.gate_proj.weight"])) * F.linear(h, w[q + "mlp.up_proj.weight"]),
                             w[q + "mlp.down_proj.weight"])
        return F.linear(rms_norm(x[-1:], w[P + "norm.weight"]), self.E).argmax(-1)

    @torch.no_grad()
    def transcribe(self, audio_emb, max_new=256):
        ids = build_prompt(audio_emb.shape[0]).cuda()
        x = self.E[ids].clone(); x[ids == AUDIO_PAD] = audio_emb.to(x.dtype)
        nxt = self.prefill(x)
        out, p = [], len(ids)
        for _ in range(max_new):
            t = int(nxt)                                         # GPU->CPU sync to check EOS
            if t in EOS:
                break
            out.append(t)
            self.tok.copy_(nxt); self.pos.fill_(p); p += 1       # overwrite static inputs, then replay
            nxt = self.step()
        return tok.decode(out), out
