import time, torch, torch.nn.functional as F
from mel import mel_filters
from encoder import load_weights
from stream_encoder import StreamEncoder
from kernels_enc import conv1_gelu
w = load_weights(); fb = mel_filters().cuda()
cw, cb = w["model.audio_tower.conv2d1.weight"], w["model.audio_tower.conv2d1.bias"]

# 1) unit test: Triton conv1+gelu vs cuDNN conv + F.gelu
x = torch.randn(64, 1, 128, 100, device="cuda").to(torch.bfloat16)
ref = F.gelu(F.conv2d(x, cw, cb, stride=2, padding=1))
out = conv1_gelu(x, cw, cb)
d = (out.float() - ref.float())
print(f"conv1 unit test: max|diff| {d.abs().max().item():.4f}  rel {(d.norm()/ref.float().norm()).item():.2e}  "
      f"channels_last={out.is_contiguous(memory_format=torch.channels_last)}", flush=True)

# 2) speed of conv1 alone at B=256 streams (2048 chunks)
def now(): torch.cuda.synchronize(); return time.perf_counter() * 1000
x = torch.randn(2048, 1, 128, 100, device="cuda").to(torch.bfloat16)
cwl = cw.contiguous(memory_format=torch.channels_last)
for f, name in ((lambda: F.gelu(F.conv2d(x, cw, cb, stride=2, padding=1)).contiguous(memory_format=torch.channels_last), "cuDNN conv1 + gelu + to NHWC"),):
    for _ in range(3): f()
    t0 = now(); [f() for _ in range(5)]; print(f"  {name:32s} {(now()-t0)/5:6.1f} ms")
for bp, nw in ((16, 4), (32, 4), (32, 8), (64, 8)):
    for _ in range(3): conv1_gelu(x, cw, cb, BLOCK_P=bp, num_warps=nw)
    t0 = now(); [conv1_gelu(x, cw, cb, BLOCK_P=bp, num_warps=nw) for _ in range(5)]
    print(f"  Triton conv1+gelu BLOCK_P={bp:2d} warps={nw}   {(now()-t0)/5:6.1f} ms", flush=True)

# 3) whole window encoder: old vs new
print(f"\n{'B':>4s} | {'graph (cuDNN conv1)':>20s} {'graph (Triton conv1)':>21s} | out rel diff", flush=True)
for B in (1, 8, 64, 256):
    res = []
    for c1 in ("cudnn", "triton"):
        e = StreamEncoder(w, fb, B, mode="graph", channels_last=True, conv1=c1)
        torch.manual_seed(0); e.audio.normal_(0, 0.05)
        for _ in range(3): e.run()
        t0 = now()
        for _ in range(10): e.run()
        res.append(((now() - t0) / 10, e.out[0].clone()))
        del e; torch.cuda.empty_cache()
    rd = ((res[1][1].float() - res[0][1].float()).norm() / res[0][1].float().norm()).item()
    print(f"{B:4d} | {res[0][0]:17.2f} ms {res[1][0]:18.2f} ms | {rd:.4f}", flush=True)
