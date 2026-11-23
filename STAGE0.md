# Stage 0 — Rumble-2-Flash inference from scratch (PyTorch), offline full-clip

GPU: L40S (48 GB). Model: ~/r8/rumble (Qwen3-ASR-0.6B fine-tune, 14-layer decoder, vocab 99,630).

## Files
- mel.py          — 128-bin log-mel (Whisper recipe). Matches reference extractor exactly (diff 0.0).
- encoder.py      — eager encoder: 1 s conv chunks -> 18 layers (8 s / 104-token windows) -> projector. fp32 match 1e-6.
- decoder.py      — eager Qwen3 decoder + KV cache + greedy loop. fp32: 10/10 clips token-identical to reference.
- fast.py         — static-buffer decoder: compiled + CUDA-graph decode step, bucketed CUDA-graph prefill.
- encoder_fast.py — compiled + CUDA-graph encoder, buckets of 2/4/8/16/24/32 chunks.
- timing*.py, bench_fast.py — measurements. timing3.log = final stage-0 numbers.

## Results (single stream, warm, L40S)
| stage    | eager         | compile + CUDA graph |
|----------|---------------|----------------------|
| mel      | ~1 ms         | 0.3–0.7 ms           |
| encoder  | 6–26 ms       | 1.5–2.3 ms           |
| prefill  | ~13–17 ms     | ~2 ms                |
| decode   | 12–15 ms/tok  | 1.63 ms/tok          |
| total    | 120–470 ms    | 17–64 ms             |

All 10 clips token-identical to eager. One-time compile: ~55 s encoder, ~13 s decoder.

## Next
- decode 1.63 -> ~0.75 ms/tok (bandwidth floor)
- streaming engine with KV reuse across 8 s windows
