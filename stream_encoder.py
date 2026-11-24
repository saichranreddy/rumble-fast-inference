"""Fixed-shape window encoder for streaming: B streams x one 8 s window -> mel + encoder + projector, one CUDA graph.

Inputs (static buffers the caller fills before replay):
  audio   [B, 128400] float32 : 8 s window + 200 samples context on each side (real audio, or reflect pad at clip edges)
  rmax    [B]         float32 : running max of log-mel for this stream so far (for the max-8 clamp); -inf at start
  nframes [B]         long    : real mel frames in this window (800 for a full window, less for the last one)
Outputs: emb [B, 104, 1024] bf16 (only first post-conv tokens are valid for a partial window), new_max [B],
         ctc [B, 104] long: argmax class of the auxiliary CTC head per encoder frame (only if ctc weights are given)
"""
import time, torch
import torch._dynamo
torch._dynamo.config.recompile_limit = 256
torch._dynamo.config.cache_size_limit = 256
import torch.nn.functional as F
from encoder import sinusoids, post_conv_len, N_HEADS, D
from kernels_enc import conv1_gelu

WIN_SAMPLES, CTX, FRAMES, TOK = 8 * 16000, 200, 800, 104


def window_tokens(nframes):
    """valid encoder tokens for a window with nframes mel frames."""
    full, rem = divmod(nframes, 100)
    return full * 13 + post_conv_len(rem)


class StreamEncoder:
    def __init__(self, w, filters, B, mode="graph", channels_last=True, conv1="cudnn", pool=None, ctc=None):
        dev = "cuda"
        self.ctc = ctc                                    # (weight [99631, 896], bias) of the CTC head, or None
        self.B, self.w, self.cl = B, w, channels_last
        self.conv1 = conv1
        self.fb = filters
        self.win = torch.hann_window(400, device=dev)
        self.audio = torch.zeros(B, WIN_SAMPLES + 2 * CTX, device=dev)
        self.rmax = torch.full((B,), -1e30, device=dev)
        self.nframes = torch.full((B,), FRAMES, dtype=torch.long, device=dev)
        self.ntok = torch.full((B,), TOK, dtype=torch.long, device=dev)
        self.pos = sinusoids(13, D).to(dev, torch.bfloat16)
        self.ar_f = torch.arange(FRAMES, device=dev)
        self.ar_t = torch.arange(TOK, device=dev)
        p = "model.audio_tower."
        self.cw = {i: w[f"{p}conv2d{i}.weight"] for i in (1, 2, 3)}
        if channels_last:
            self.cw = {i: v.contiguous(memory_format=torch.channels_last) for i, v in self.cw.items()}
        self.mode = mode
        if conv1 == "triton":
            a, b = self._part_a, self._part_b
            if mode == "graph":
                a = torch.compile(a, fullgraph=True, dynamic=False)
                b = torch.compile(b, fullgraph=True, dynamic=False)
            fn = lambda: self._split_core(a, b)
        else:
            fn = self._core
            if mode == "graph":
                fn = torch.compile(self._core, fullgraph=True, dynamic=False)
        self.fn = fn
        t0 = time.perf_counter()
        if mode == "graph":
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2): fn()
            torch.cuda.current_stream().wait_stream(s)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g, pool=pool):
                self.out = fn()
            torch.cuda.synchronize()
            self.pool = self.g.pool()
        self.setup_s = time.perf_counter() - t0

    @torch.no_grad()
    def _core(self):
        B, w, p, dt = self.B, self.w, "model.audio_tower.", self.cw[1].dtype
        # ---- mel for all B windows at once (no Python loop) ----
        st = torch.stft(self.audio, 400, 160, window=self.win, center=False, return_complex=True)[..., :FRAMES]
        log = torch.clamp(self.fb @ (st.abs() ** 2), min=1e-10).log10()                 # [B,128,800]
        fvalid = (self.ar_f[None, :] < self.nframes[:, None])[:, None, :]                # [B,1,800]
        mx = torch.maximum(self.rmax, log.masked_fill(~fvalid, -1e30).amax(dim=(1, 2)))  # running max per stream
        log = (torch.maximum(log, (mx - 8.0)[:, None, None]) + 4.0) / 4.0
        mel = log.masked_fill(~fvalid, 0.0)
        # ---- convs on B*8 one-second chunks ----
        x = mel.view(B, 128, 8, 100).permute(0, 2, 1, 3).reshape(B * 8, 1, 128, 100).to(dt)
        if self.cl:
            x = x.contiguous(memory_format=torch.channels_last)
        for i in (1, 2, 3):
            x = F.gelu(F.conv2d(x, self.cw[i], w[f"{p}conv2d{i}.bias"], stride=2, padding=1))
        return self._after_conv(x, mx)

    # ---- split version: mel part, custom conv1, rest ----
    def _part_a(self):
        B = self.B
        st = torch.stft(self.audio, 400, 160, window=self.win, center=False, return_complex=True)[..., :FRAMES]
        log = torch.clamp(self.fb @ (st.abs() ** 2), min=1e-10).log10()
        fvalid = (self.ar_f[None, :] < self.nframes[:, None])[:, None, :]
        mx = torch.maximum(self.rmax, log.masked_fill(~fvalid, -1e30).amax(dim=(1, 2)))
        log = (torch.maximum(log, (mx - 8.0)[:, None, None]) + 4.0) / 4.0
        mel = log.masked_fill(~fvalid, 0.0)
        x = mel.view(B, 128, 8, 100).permute(0, 2, 1, 3).reshape(B * 8, 1, 128, 100).to(self.cw[1].dtype).contiguous()
        return x, mx

    def _part_b(self, x, mx):
        w, p = self.w, "model.audio_tower."
        for i in (2, 3):
            x = F.gelu(F.conv2d(x, self.cw[i], w[f"{p}conv2d{i}.bias"], stride=2, padding=1))
        return self._after_conv(x, mx)

    def _split_core(self, a, b):
        x, mx = a()
        x = conv1_gelu(x, self.cw[1], self.w["model.audio_tower.conv2d1.bias"])   # Triton: conv1 + GELU -> NHWC
        return b(x, mx)

    def _after_conv(self, x, mx):
        B, w, p = self.B, self.w, "model.audio_tower."
        dt = x.dtype
        x = x.permute(0, 3, 1, 2).reshape(B * 8, 13, 480 * 16) @ w[f"{p}conv_out.weight"].T + self.pos.to(dt)
        x = x.reshape(B * TOK, D)
        # ---- 18 bidirectional layers, one 104-token window per stream ----
        keymask = (self.ar_t[None, :] < self.ntok[:, None]).view(B, 1, 1, TOK)
        for L in range(18):
            q = f"{p}layers.{L}."
            h = F.layer_norm(x, (D,), w[q + "self_attn_layer_norm.weight"], w[q + "self_attn_layer_norm.bias"])
            Q, K, V = (F.linear(h, w[q + f"self_attn.{n}_proj.weight"], w[q + f"self_attn.{n}_proj.bias"])
                       .view(B, TOK, N_HEADS, -1).transpose(1, 2) for n in ("q", "k", "v"))
            o = F.scaled_dot_product_attention(Q, K, V, attn_mask=keymask)
            x = x + F.linear(o.transpose(1, 2).reshape(B * TOK, D), w[q + "self_attn.out_proj.weight"], w[q + "self_attn.out_proj.bias"])
            h = F.layer_norm(x, (D,), w[q + "final_layer_norm.weight"], w[q + "final_layer_norm.bias"])
            x = x + F.linear(F.gelu(F.linear(h, w[q + "fc1.weight"], w[q + "fc1.bias"])), w[q + "fc2.weight"], w[q + "fc2.bias"])
        x = F.layer_norm(x, (D,), w[p + "ln_post.weight"], w[p + "ln_post.bias"])
        ctc = None
        if self.ctc is not None:                          # CTC head on ln_post, in row chunks (full logits at B=256 are 5 GB)
            cw, cb = self.ctc
            ctc = torch.cat([F.linear(x[i:i + 4096], cw, cb).argmax(-1) for i in range(0, B * TOK, 4096)]).view(B, TOK)
        m = "model.multi_modal_projector."
        x = F.linear(F.gelu(F.linear(x, w[m + "linear_1.weight"], w[m + "linear_1.bias"])), w[m + "linear_2.weight"], w[m + "linear_2.bias"])
        if ctc is not None:
            return x.view(B, TOK, -1), mx, ctc
        return x.view(B, TOK, -1), mx

    def run(self):
        if self.mode == "graph":
            self.g.replay()
            return self.out
        return self.fn()
