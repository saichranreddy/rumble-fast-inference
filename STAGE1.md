# Stage 1 — decode step 1.60 -> 1.16 ms/token (kernel fusion, BF16, no accuracy change)

| step | change | ms/tok | kernels/step |
|---|---|---|---|
| A | stage-0 compiled decode (7 matmuls/layer, attend 512) | 1.60 | 333 |
| B | fused q+k+v and gate+up weights (4 matmuls/layer) | 1.53 | |
| C | KV-length decode buckets | 1.48 | 291 |
| D | max-autotune (12 min compile, dropped) | 1.46 | |
| E | hand-written Triton kernels (kernels.py) | 1.24 | 130 |
| F | split-KV attention, 8 splits | 1.16 | ~145 |

All variants 10/10 token-identical to eager.
Remaining: cuBLAS matmuls ~1.02 ms (bandwidth-bound, 73-100% of peak), everything else ~0.14 ms.
Next lever for decode: FP8 weights (halve bytes).

Per-clip totals now 13–48 ms (timing4.py / stage-1 table), was 17–64 ms at stage 0.

Files: fast2.py (fused weights, buckets), kernels.py (Triton), fast3.py (Engine3), gemv_bw.py (matmul bandwidth), prof_*.py.
