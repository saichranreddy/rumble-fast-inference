"""Encoder + projector with fixed-size buckets -> torch.compile + CUDA graph per bucket."""
import math, time, torch
import torch.nn.functional as F
from encoder import sinusoids, post_conv_len, N_HEADS, D

WIN = 104                                   # tokens per attention window (8 chunks x 13)


class FastEncoder:
    BUCKETS = (2, 4, 8, 16, 24, 32)         # number of 1 s chunks (seconds of audio)

    def __init__(self, w, use_compile=True):
        self.w = w
        maxc = self.BUCKETS[-1]
        self.melbuf = torch.zeros(128, maxc * 100, device="cuda", dtype=torch.bfloat16)  # static input
        self.nvalid = torch.zeros(1, dtype=torch.long, device="cuda")                  # real token count
        self.pos = sinusoids(13, D).cuda().to(torch.bfloat16)
        self.ar = torch.arange(math.ceil(maxc * 13 / WIN) * WIN, device="cuda")
        fn = torch.compile(self._core, dynamic=False, fullgraph=True) if use_compile else self._core
        self.graphs, self.out, pool = {}, {}, None
        t0 = time.perf_counter()
        for C in self.BUCKETS:
            self.nvalid.fill_(C * 13)
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    fn(C)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                self.out[C] = fn(C)
            pool = g.pool()
            self.graphs[C] = g
        torch.cuda.synchronize()
        self.setup_ms = (time.perf_counter() - t0) * 1000

    def _core(self, C: int):
        w, p = self.w, "model.audio_tower."
        # convs on C chunks of 100 mel frames -> 13 frames each
        x = self.melbuf[:, :C * 100].view(128, C, 100).permute(1, 0, 2).unsqueeze(1)
        for i in (1, 2, 3):
            x = F.gelu(F.conv2d(x, w[f"{p}conv2d{i}.weight"], w[f"{p}conv2d{i}.bias"], stride=2, padding=1))
        x = x.permute(0, 3, 1, 2).reshape(C, 13, 480 * 16) @ w[f"{p}conv_out.weight"].T + self.pos
        x = x.reshape(C * 13, D)
        # pad token count to whole 104-token windows; batch the windows
        nwin = math.ceil(C * 13 / WIN)
        x = F.pad(x, (0, 0, 0, nwin * WIN - C * 13))
        keymask = (self.ar[:nwin * WIN] < self.nvalid).view(nwin, 1, 1, WIN)   # hide padding keys
        for L in range(18):
            q = f"{p}layers.{L}."
            h = F.layer_norm(x, (D,), w[q + "self_attn_layer_norm.weight"], w[q + "self_attn_layer_norm.bias"])
            Q, K, V = (F.linear(h, w[q + f"self_attn.{n}_proj.weight"], w[q + f"self_attn.{n}_proj.bias"])
                       .view(nwin, WIN, N_HEADS, -1).transpose(1, 2) for n in ("q", "k", "v"))
            o = F.scaled_dot_product_attention(Q, K, V, attn_mask=keymask)          # [nwin, 14, 104, 64]
            x = x + F.linear(o.transpose(1, 2).reshape(nwin * WIN, D), w[q + "self_attn.out_proj.weight"],
                             w[q + "self_attn.out_proj.bias"])
            h = F.layer_norm(x, (D,), w[q + "final_layer_norm.weight"], w[q + "final_layer_norm.bias"])
            x = x + F.linear(F.gelu(F.linear(h, w[q + "fc1.weight"], w[q + "fc1.bias"])), w[q + "fc2.weight"], w[q + "fc2.bias"])
        x = F.layer_norm(x, (D,), w[p + "ln_post.weight"], w[p + "ln_post.bias"])
        m = "model.multi_modal_projector."
        x = F.gelu(F.linear(x, w[m + "linear_1.weight"], w[m + "linear_1.bias"]))
        return F.linear(x, w[m + "linear_2.weight"], w[m + "linear_2.bias"])       # [nwin*104, 1024]

    @torch.no_grad()
    def __call__(self, mel):
        T = mel.shape[1]
        C = math.ceil(T / 100)
        B = next(b for b in self.BUCKETS if b >= C)
        self.melbuf[:, :T] = mel
        self.melbuf[:, T:B * 100] = 0
        n = 13 * (T // 100) + post_conv_len(T % 100)
        self.nvalid.fill_(n)
        self.graphs[B].replay()
        return self.out[B][:n]
