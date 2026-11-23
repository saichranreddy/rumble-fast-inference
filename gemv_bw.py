import torch, torch.nn.functional as F
shapes = {"qkv      4096x1024": (4096, 1024), "o_proj   1024x2048": (1024, 2048), "gate_up  6144x1024": (6144, 1024),
          "down     1024x3072": (1024, 3072), "lm_head 99630x1024": (99630, 1024)}
for name, (n, k) in shapes.items():
    copies = 14 if n < 50000 else 2                  # like 14 layers: too big for 96 MB L2 cache
    Ws = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) for _ in range(copies)]
    h = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    for W in Ws: F.linear(h, W)
    with torch.cuda.graph(g):
        for _ in range(4):
            for W in Ws: F.linear(h, W)
    g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(10): g.replay()
    e.record(); torch.cuda.synchronize()
    us = s.elapsed_time(e) * 1000 / (10 * 4 * copies)
    mb = n * k * 2 / 1e6
    print(f"{name}  {mb:6.1f} MB  {us:6.1f} us  {mb / us * 1000:5.0f} GB/s  ({mb / us * 1000 / 864 * 100:3.0f}% of 864)  ideal {mb / 864 * 1000:5.1f} us")
