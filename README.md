# rumble-fast-inference

A streaming inference engine for **Reson8 Rumble-2-Flash**, written from scratch in PyTorch and Triton. Rumble-2-Flash is a fine-tune of Qwen3-ASR-0.6B with a 14-layer decoder and a 99,630-token vocabulary. There is no vLLM and no transformers model code.

The engine serves **up to 1,000 concurrent real-time streams on one L40S**. With CTC-draft speculative decoding and a paged KV cache, the final transcript is ready **23 ms (p50) / 70 ms (p99)** after the audio ends at 256 streams, and **46 / 160 ms** at 1,000 streams.

## Results (one L40S 48 GB, BF16)

**CTC-draft speculative decoding (`CTC=1`), all 6,158 Pipecat clips (16.46 h), steady state (all streams busy):**

Clip durations: min 0.6 s, p10 3.4, p50 10.9, mean 9.6, p90 14.9, max 16.0 s.


| Streams | TTFS p50 | p90 | p95 | p99 | KV memory used (peak) |
|---|---|---|---|---|---|
| 256 | **23 ms** | 47 | 54 | **70** | 3.4 GB |
| 500 | **29 ms** | 57 | 67 | **88** | |
| 750 (`KV_PAGES=7000`) | **37 ms** | 71 | 83 | **110** | 10.2 GB |
| 1,000 (`KV_PAGES=9000`) | **46 ms** | 91 | 110 | **160** | 13.9 GB |

**One-minute files** (1,024 files built by joining consecutive Pipecat clips, `make_1min.py`; `MAXLEN=1400 MAX_TEXT=600`), 256 streams: TTFS p50 **143 ms**, p90 200, p99 267. All ~165 text tokens are written after the audio ends: 44 verify rounds at p50.

Without the CTC draft, 256 streams gave p50 66 / p99 99 ms. Accuracy is unchanged: 98.3% of clips have identical words to offline, with a 0.13% word difference rate. The decoder verifies every draft token, so the output is exactly its own greedy output.

**How the CTC draft works:**
- Rumble-2-Flash ships an auxiliary CTC head (`ctc/ctc_head.safetensors`: one linear layer, 896 → 99,631, on the encoder's `ln_post`). The window encoder graph also computes its argmax per frame.
- At end of speech, the draft is made: collapse repeats, drop blanks, decode to text, capitalize, add final punctuation, re-tokenize with the decoder's tokenizer, and append `<|im_end|>`.
- The final prefill is [last window, suffix, draft]. The argmax at every position verifies the whole draft in one pass, and the matching prefix plus one bonus token is accepted.
- Every later decode round feeds [token, next 15 draft tokens] from the full draft (the first pass checks at most 64). It re-finds the token in the draft, or keeps the pointer when the decoder inserted a token the CTC missed.
- Decode drops from ~33 passes (~58 ms) to ~5 passes (~12 ms) at p50.

**Without CTC (decoder only):**


**Streaming, 256 concurrent real-time streams.** Pipecat STT-benchmark clips (English, real speech). Each stream starts its next clip as soon as its transcript is ready, so 256 are always busy.

| Run | Clips | Audio | TTFS p50 | p90 | p95 | p99 |
|---|---|---|---|---|---|---|
| All 6,158 clips | 6,158 | 16.46 h in 248 s | 71 ms | 93 | 99 | 111 |
| 1,000-clip leaderboard set, fast decode path | 1,000 | 2.66 h | **65 ms** | 85 | 90 | **99** |

TTFS here is the time from the end of a clip's audio to its final transcript, measured inside one process. It does not include VAD or the network. Pipecat's VAD waits 200 ms of silence before it signals the end, and that comes on top.

Streamed transcripts match offline whole-clip transcripts on **98.3%** of clips (identical words), with a 0.13% word difference rate. The differences come from the running per-window loudness max used in streaming.

**Through Pipecat's own `stt-benchmark` harness** (`OpenAIRealtimeSTTService` pointed at `realtime_server.py`), 20 samples at concurrency 1: TTFS median **237 ms**, P95 278 ms, including the 200 ms VAD wait. Concurrency 256 can't be measured on this 11-core box: the harness starts one Python bot per sample, and the client CPU saturates. It needs a separate many-core client machine.

**Where the streaming TTFS goes (256 streams, p50):** wait 3 ms, encode the final window 2 ms, prefill 2 ms, **decode ~58 ms** (~33 tokens × ~1.9 ms). The CTC draft above cuts this decode to ~12 ms.

## How it works

```
audio ──► mel ──► 3 convs + 18-layer encoder (8 s windows) ──► projector ──► 14-layer Qwen3 decoder ──► text
          └──────────── stream_encoder.py (one CUDA graph) ─────────────┘     └──── batch_lm.py ────┘
```

- **One 8 s window at a time.** The encoder's attention is bidirectional inside 8 s windows (104 tokens). Each window is encoded **once** when it completes, and the last partial window is encoded when the audio ends.
- **Paged KV cache.** All streams share one pool of 32-position pages (`[14 layers × pages × 32 × 8 heads × 128]` BF16); a page table maps each stream's positions to pages. A stream takes pages as it grows and returns them when its next utterance starts, so memory follows real lengths instead of the maximum (`MAXLEN` is only a logical limit; `KV_PAGES` sets the pool). Each piece is prefilled **once** and appended to the stream: the prompt start, then each 104-token window, then the final window plus the closing tokens. The decoder never re-reads earlier audio.
- **Everything is batched.** In one loop pass, all ready windows across streams are encoded together, all pending prefills run together, and all decoding streams take a step together.
- **CUDA graphs everywhere.**
  - Encoder graphs: one per batch size (1…256).
  - Decoder graphs: one per batch size and token count (T ∈ {1, 16, 104, 128}).
  - The **fast decode path** keeps tokens and positions on the GPU between steps.
- **Custom Triton kernels:**
  - conv1 + GELU written straight to NHWC (`kernels_enc.py`): 85 → 9.5 ms at 256 streams.
  - Residual add + RMSNorm, and SiLU×up (`kernels_batch.py`).
  - QK-norm + RoPE + KV-slot write in one kernel.
  - Flash attention that reads each stream's pages through the page table. Both GQA heads share one K/V load, so there's no mask tensor.
  - Optional flash-decoding (`FLASHDEC=1`): split-K attention for decode/verify passes with few streams. About −24% per decode step at ~900 positions, no gain on short clips, so it is off by default.

### Batched numbers (B streams in one call)

| B | Window encoder (mel → projector, 8 s each) | Prefill (104 tokens each) | Decode step (1 token each, ~200 KV) |
|---|---|---|---|
| 1 | 1.45 ms | 1.6 ms | 1.31 ms |
| 64 | 35 ms | 19.9 ms | 2.64 ms |
| 256 | 140 ms | 97 ms | 6.71 ms |

At B = 256, decode is ~70% attention. That's reading ~2.9 GB of KV per step at ~80% of memory bandwidth.

## Files

| File | What it is |
|---|---|
| `mel.py` | 128-bin log-mel (Whisper recipe); identical to the reference extractor |
| `encoder.py` | weight loading + eager whole-clip encoder (reference) |
| `decoder.py` | model constants, prompt builder, tokenizer, eager decoder (reference) |
| `stream_encoder.py`, `kernels_enc.py` | batched 8 s window encoder (mel + convs + 18 layers + projector) in one CUDA graph |
| `batch_lm.py`, `kernels_batch.py` | batched decoder with per-stream KV slots: prefill (T > 1) and decode (T = 1) |
| `stream_bench.py` | streaming benchmark: N concurrent real-time streams over a clip folder, with TTFS breakdown |
| `realtime_server.py` | OpenAI-Realtime-compatible transcription WebSocket server backed by the engine |
| `offline.py`, `eval_vs_offline.py` | offline whole-clip transcription; compare streamed vs offline transcripts |
| `download_pipecat.py` | downloads the Pipecat benchmark clips exactly like `stt-benchmark` does |
| `pipecat_harness/` | registers this server as a service in `pipecat-ai/stt-benchmark` and runs it |
| `clips/` | 10 sample clips |

Git tags `stage0` (single-stream, compile + graphs), `stage1` (fused single-stream decode, 1.16 ms/token) and `stage2` (batched streaming) hold the earlier versions.

## Run

```bash
# 1. environment (PyTorch from the PyTorch index; the rest from PyPI)
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install safetensors huggingface_hub tokenizers soundfile numpy scipy websockets triton
hf download reson8/rumble-2-flash --local-dir rumble        # weights (not in this repo)
#   the code reads weights/tokenizer from $RUMBLE_DIR (default: ./rumble)

# 2. benchmark clips (needs datasets<3.0, use a separate venv)
uv venv .venv-data && VIRTUAL_ENV=.venv-data uv pip install "datasets<3.0" scipy soundfile numpy librosa
.venv-data/bin/python download_pipecat.py 1000 pipecat1000      # leaderboard set; 6158 = all

# 3. streaming benchmark: 256 concurrent real-time streams
python stream_bench.py 256 pipecat1000
CTC=1 python stream_bench.py 256 pipecat1000              # CTC-draft speculative decoding
KV_PAGES=9000 CTC=1 python stream_bench.py 1000 pipecat_all   # 1,000 streams (15.4 GB paged KV pool)
python make_1min.py pipecat_all pipecat_1min_1k 1024        # ~1-minute files from joined clips
MAXLEN=1400 MAX_TEXT=600 CTC=1 python stream_bench.py 256 pipecat_1min_1k
python eval_vs_offline.py stream_results_256.json pipecat1000   # accuracy vs offline

# 4. WebSocket server (OpenAI Realtime transcription protocol)
python realtime_server.py 8765 384        # port, KV slots

# 5. Pipecat's own harness against the server
git clone https://github.com/pipecat-ai/stt-benchmark && cd stt-benchmark && uv sync
../.venv/bin/python ../pipecat_harness/add_service.py     # adds service "reson8_rumble_2_flash"
.venv/bin/stt-benchmark download --num-samples 1000
cd .. && pipecat_harness/run_one.sh 1 100                 # concurrency, samples
```

Startup takes ~15 s (encoder graph compile plus capture). The default KV pool for 257 streams is 7 GB; 256 streams of short clips use 3.4 GB of it at peak. `test_paged.py` checks the paged attention against PyTorch.

Triton needs the Python headers: `sudo apt install python3.12-dev` on a fresh Ubuntu box.
