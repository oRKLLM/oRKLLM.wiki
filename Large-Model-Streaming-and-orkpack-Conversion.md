# Large-Model Streaming & `.orkpack` Conversion

How oRKLLM runs GGUF models **larger than the NPU's 4 GiB address window** on the open stack (ork-driver → ggml-ork → llama.cpp), and how the `.orkpack` conversion cache makes loading fast. The driver-level mechanics live in the **[ork-driver wiki → Layer-Streaming and `.orkpack` Persist](https://github.com/oRKLLM/ork-driver/wiki/Exp-2026-06-25-Layer-Streaming-and-Persist)**; this page covers the **oRKLLM/ggml-ork** integration and the **user-facing conversion flow**.

## The constraint (one sentence)

The RK3588 NPU's IOMMU (`rk_iommu`, 32-bit) can map only **~4 GiB at once** — a hardware limit, proven with `tools/dma_probe.c` (fails at exactly 4.23 GB). So a 13.5 GB int4 27B or 9 GB int8 9B **cannot be kept NPU-resident**; weights must be **streamed** through the window, and `librkllmrt` does the same (model in CPU RAM, layers DMA'd through per step — which is why its decode is bandwidth-bound).

## How ggml-ork handles it

The ggml-ork `wcache` is a **byte-budgeted LRU** (`ORK_WCACHE_BUDGET_MB`, default 3072 — under 4 GiB with headroom for activations). When packing a weight would exceed budget, it evicts the least-recently-used weight (reclaiming its NPU IOVA). In one **prefill** pass each weight is packed once and reused for the whole token batch, so the DMA amortizes — the verify/prefill shape. **Decode (M=1) is not run on the streamed big model** (it would re-stream every layer per token); decode runs on a small resident draft. This is exactly the speculative-decode split: **streamed 27B verifier + resident 0.8B draft**.

## `.orkpack` — the conversion cache (GGUF → NPU-native)

Streaming alone still re-does dequant→quant→tile every time a layer cycles in. `.orkpack` caches the **pre-tiled int8 weight bytes** (plus per-column scales) so a re-pack becomes a plain DMA copy:

- **Self-populating.** `ORK_PERSIST=<path>`: if the file exists it's mmap'd and weights load straight into DMA (no dequant/quant/tile); if not, the run builds it (one slow pass) and atomically renames `.tmp`→`.orkpack`.
- **Format.** Magic `ORKPK01`, a tensor-name-keyed index (`name → K,N,dtype,offset,size,bscale`) + blobs + footer. Each weight's `(K,N,dtype)` is **re-checked on load**, so a stale file can never feed wrong weights.
- **It is effectively a model conversion** — int8/int4 in the NPU's tiled layout, a different artifact from the GGUF (the open-stack analog of `.rkllm`). Once built, loading skips the GGUF dequant *and* the tiling.
- **Measured:** a forced-streaming 1.7B reloads from `.orkpack` **5.2× faster** (160 s convert → 31 s reload) with byte-identical output.

Conventionally the cache lives next to the model: `<model>.gguf` → `<model>.orkpack` (+ a transient `<model>.orkpack.json` for in-progress state).

## User-facing conversion flow (Models page)

The Models page surfaces each `.gguf`'s conversion state (field `orkConversion` on `/v1/models`, reflecting filesystem state only):

- **`done`** → green **"ork-gguf converted"** chip — loads fast.
- **`converting`** → a live progress bar.
- **`queued`** → "ORK conversion queued" chip.
- **Load is always available.** Loading an unconverted model **foregrounds its conversion** (full speed, no idle-yielding) and the load just takes longer; the tooltip says so.

## Conversion scheduler (design)

Conversion is a one-time, off-hot-path cost, so it's scheduled rather than blocking:

- **Startup enqueue.** On boot, scan the models dir and enqueue every servable `.gguf` that lacks a valid `.orkpack` (covers models dropped in manually, not just downloaded ones). This makes "converted" the steady state without user action.
- **One model at a time.** Conversions run **serially** — the NPU is single-stream and a conversion saturates it; concurrency would thrash. A single worker drains the queue.
- **Idle-driven + preemptible.** Convert during idle; if the user **Loads** an unconverted (or mid-conversion) model, promote that conversion to the foreground so the load completes (slower) rather than waiting on the idle scheduler.
- **Progress + atomicity.** Write to `.tmp` and rename on completion so a crash never leaves a half-file that reads as `done`; surface progress via the chip/bar.

## Knobs

`ORK_PERSIST=<path>` (read if present, else build) · `ORK_WCACHE_BUDGET_MB` (default 3072) · `ORK_EVICT_SRC=1` (evict source GGUF pages as packed — cuts convert peak RAM ~30 GB → ~6 GB) · always `--no-repack` (keeps weights host so the NPU offload fires). Decode stays on the draft; the streamed model is verify/prefill-only.

## Status

Driver primitives + ggml-ork streaming/`.orkpack` integration: **built and validated** (ork-driver `main`). The Models-page conversion UI shipped on the oRKLLM alpha channel. The startup conversion **scheduler** (enqueue-unconverted, serial worker, idle/preempt) is the remaining oRKLLM piece.
