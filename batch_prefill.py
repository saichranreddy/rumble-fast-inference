"""Batched prefill: B streams x T new tokens each, appended into per-stream KV slots."""
import time, torch
import torch._dynamo
import torch.nn.functional as F
from decoder import H, NQ, NKV, HD, LAYERS, EPS, THETA, P
from fast2 import rms_norm, rope

torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.cache_size_limit = 256
QD, KD = NQ * HD, NKV * HD


class BatchPrefill:
    def __init__(self, w, slots=256, maxlen=512, bmax=256, tmax=128):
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
        # KV cache: one slot per stream.  [layer, slot, position, kv_head, 128]
        self.k = torch.zeros(LAYERS, slots, maxlen, NKV, HD, device=dev, dtype=torch.bfloat16)
        self.v = torch.zeros_like(self.k)
        inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
        f = torch.arange(maxlen + tmax, device=dev).float()[:, None] * inv[None]
        self.cos, self.sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
        self.ar = torch.arange(max(maxlen, tmax, bmax), device=dev)
        # static inputs
        self.xbuf = torch.zeros(bmax, tmax, H, device=dev, dtype=torch.bfloat16)
        self.slot = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.start = torch.zeros(bmax, dtype=torch.long, device=dev)
        self.ntok = torch.ones(bmax, dtype=torch.long, device=dev)
        self.graphs, self.outs, self.pool = {}, {}, None
        self._compiled = torch.compile(self._core, fullgraph=True, dynamic=False)

    def _core(self, B: int, T: int):
        M = self.M
        x = self.xbuf[:B, :T].reshape(B * T, H)
        slot, start, ntok = self.slot[:B], self.start[:B], self.ntok[:B]
        pos = start[:, None] + self.ar[:T][None, :]                         # [B,T] absolute positions
        cos, sin = self.cos[pos].reshape(B * T, HD), self.sin[pos].reshape(B * T, HD)
        flat = (slot[:, None] * M + pos).reshape(-1)                        # where each new token goes in the cache
        mask = (self.ar[:M][None, None, :] <= pos[:, :, None]).unsqueeze(1)  # [B,1,T,M] causal over this slot
        for i, d in enumerate(self.L):
            h = rms_norm(x, d["ln1"])
            Q, K, V = F.linear(h, d["qkv"]).split([QD, KD, KD], -1)
            Q = rope(rms_norm(Q.reshape(B * T, NQ, HD), d["qn"]), cos, sin)
            K = rope(rms_norm(K.reshape(B * T, NKV, HD), d["kn"]), cos, sin)
            kc, vc = self.k[i].view(self.S * M, NKV, HD), self.v[i].view(self.S * M, NKV, HD)
            kc.index_copy_(0, flat, K); vc.index_copy_(0, flat, V.reshape(B * T, NKV, HD))
            Kall, Vall = self.k[i][slot], self.v[i][slot]                    # [B,M,8,128] this batch's slots
            o = F.scaled_dot_product_attention(Q.view(B, T, NQ, HD).transpose(1, 2), Kall.transpose(1, 2),
                                               Vall.transpose(1, 2), attn_mask=mask, enable_gqa=True)
            x = x + F.linear(o.transpose(1, 2).reshape(B * T, QD), d["o"])
            g, u = F.linear(rms_norm(x, d["ln2"]), d["gu"]).chunk(2, -1)
            x = x + F.linear(F.silu(g) * u, d["down"])
        last = x.view(B, T, H)[self.ar[:B], ntok - 1]                       # last REAL token of each stream
        return F.linear(rms_norm(last, self.norm_w), self.E).argmax(-1)     # first text token (if this is the final chunk)

    def _load(self, x_list, slots, starts):
        B, T = len(x_list), self.T_for(x_list)
        for b, xe in enumerate(x_list):
            self.xbuf[b, :xe.shape[0]] = xe
            self.xbuf[b, xe.shape[0]:T] = 0
        self.slot[:B] = torch.tensor(slots); self.start[:B] = torch.tensor(starts)
        self.ntok[:B] = torch.tensor([xe.shape[0] for xe in x_list])
        return B, T

    @staticmethod
    def T_for(x_list):
        n = max(xe.shape[0] for xe in x_list)
        return next(t for t in (16, 104, 128) if t >= n)

    @torch.no_grad()
    def run(self, x_list, slots, starts, mode="eager"):
        """x_list: per-stream new-token embeddings [T_i,1024]; slots/starts: python lists. Returns argmax [B]."""
        B, T = self._load(x_list, slots, starts)
        if mode == "eager":
            return self._core(B, T)
        if mode == "compile":
            return self._compiled(B, T)
        key = (B, T)
        if key not in self.graphs:
            self.capture(B, T)
        self.graphs[key].replay()
        return self.outs[key]

    def capture(self, B, T):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2): self._compiled(B, T)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self.outs[(B, T)] = self._compiled(B, T)
        self.pool = g.pool(); self.graphs[(B, T)] = g
