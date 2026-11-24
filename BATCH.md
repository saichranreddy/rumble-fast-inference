# Offline batch transcription (branch `offline-batch`)

Whole files with all audio available. This branch reuses the streaming engine (`stream_encoder.py`, `batch_lm.py`) and changes none of it.

| File | What it does |
|---|---|
| `gen_tts.py` | Synthetic test sets with Kokoro-82M: 1000 clips each of 10 s, 1 min and 5 min. Uses 14 English voices; the text is real voice-agent utterances; writes reference text to `meta_*.jsonl`. |
| `batch_bench.py` | Throughput (RTFx). Files run in waves of `WAVE`: window k of every file is encoded in one batch and prefilled into each file's KV slot, then all files decode together, plain greedy vs CTC draft. Reports WER vs the reference text. |
| `batch_lat.py` | Request latency at fixed concurrency: N files in flight, and a new one starts as soon as one finishes. Reports p50/p90/p99 from admission to full transcript, plus RTFx. |

```bash
python gen_tts.py tts_texts.json synth <worker_id> <n_workers> 1000      # e.g. 8 workers in parallel
WAVE=256 MAX_NEW=600  python batch_bench.py synth/s60 0                 # 0 = use files as they are
WAVE=64  MAX_NEW=1600 python batch_bench.py synth/s300 0
MAX_NEW=600 python batch_lat.py synth/s60 1 16 64 256                   # concurrency levels
```

## Results: one L40S, Kokoro-82M synthetic speech, 1000 files per set

**Throughput (`batch_bench.py`):**

| Set | Audio | Wave | RTFx greedy | RTFx CTC | Decode passes | WER greedy / CTC |
|---|---|---|---|---|---|---|
| 10 s (mean 11 s) | 3.14 h | 256 | **3,178** | 2,564 | 224 → 77 | 0.59% / 0.58% |
| 1 min | 16.54 h | 256 | 2,385 | **2,997** | 876 → 233 | 0.57% / 0.57% |
| 5 min | 76.56 h | 64 | 827 | **2,010** | 14,750 → 4,303 | 0.68% / 0.68% |

**Request latency, CTC draft on (`batch_lat.py`):**

| Set | Concurrency | RTFx | p50 | p90 | p99 |
|---|---|---|---|---|---|
| 10 s | 1 | 663 | 0.02 s | 0.02 | 0.03 |
| 10 s | 16 | 2,014 | 0.08 s | 0.14 | 0.20 |
| 10 s | 64 | 2,283 | 0.30 s | 0.50 | 0.75 |
| 10 s | 256 | 2,274 | 1.17 s | 2.05 | 2.99 |
| 1 min | 1 | 685 | 0.08 s | 0.11 | 0.13 |
| 1 min | 16 | 2,261 | 0.41 s | 0.55 | 0.67 |
| 1 min | 64 | 2,675 | 1.39 s | 1.85 | 2.32 |
| 1 min | 256 | 2,553 | 5.71 s | 7.93 | 9.99 |

5-minute latency numbers are still to do.

**Notes:**
- Baseten reports batch RTFx 8,000 on one-minute audio on an RTX PRO 6000, which has about 2× the L40S's memory bandwidth and compute.
- At high batch, decode is limited by KV memory bandwidth. An FP8 KV cache is the next step.
- The CTC draft helps more as files get longer: it is 2.4× faster at 5 min, and slower on 10 s clips at batch 256.
