# NPU Inference Optimization — Research Findings

Empirical results from hardware experiments on the NanoPi M5 (RK3576). Read before attempting related work.

> Migrated from `AGENTS.md` §9 (2026-06-11). The code these notes describe lives in `src/pool.js`, `src/cache.js`, and `src/addon/`.

## 0. CPU Affinity — keep orchestration off the big cores (shipped `alpha`, 2026-06-24)

oRKLLM inference runs in **forked worker processes**; the main server process only orchestrates (event loop + dashboard `/ws/metrics` polling). If that orchestration process sits on a **big core**, its frequent metric-poll wakes preempt the latency-sensitive NPU-submit thread of any co-resident NPU runtime (e.g. the open `ggml-ork`/ork-driver stack) — crushing *that* runtime's **decode ~40×** (tg 4.0 → <0.1 tok/s on RK3588) **even though oRKLLM is idle and holds no NPU handle**. It is CPU-scheduler contention, not the NPU. (Full mechanism + proof: ork-driver wiki [CPU Big-Core Contention](https://github.com/oRKLLM/ork-driver/wiki/CPU-Big-Core-Contention).)

**Fix (`perf_governor.js`):** detect big.LITTLE from `cpu_capacity`, then `pinOrchestrationToLittle()` pins the server process to the little cores at startup and `pinWorkerToBig()` pins each forked inference worker (and the EAGLE draft worker) to the big cores. So oRKLLM's *own* inference still gets the big cores; only the idle orchestration yields them. No-ops on uniform-core SoCs; gated by `manage_performance`. Deploy is via `apt` on the alpha channel. Manual stopgap on an un-upgraded box: `sudo taskset -acp 0-3 $(pgrep -f server.js)`.

## 1. Speculative Decoding

**Standard draft+target (separate models): no measurable speedup on a single NPU.** Implemented as `pool.generateSpeculative()` (draft generates `k` tokens serially, target verifies in one pass via `RKLLM_INFER_GET_LOGITS`). On a single NPU only one model fits at a time, so draft and target run sequentially; at comparable per-token throughput the draft+verify overhead negates any acceptance-rate gain. Speedup needs the draft to be substantially faster than the target *on the same hardware* — not the case here.

**Eagle-3 IS applicable and IS implemented** (`pool.generateEagle3()` + `src/eagle.js`). Unlike standard draft+target: the draft head runs on the **Mali GPU** (separate hardware) while the target verifies on the **NPU** via `GET_LOGITS`; the two run **concurrently** — Mali is meant to hide inside the NPU's ~2200ms verification window. **3.73× (k=8, 80% acceptance) is a feasibility *projection*** (see [NPU Parallelism and Eagle-3 Feasibility](NPU-Parallelism-and-Eagle3-Feasibility)), **not yet validated end-to-end on-board** — the implemented path was later found not to run as modeled (blocked on the real Mali draft-head cost + a hidden-state issue; see [Eagle-3 Debugging Session — 2026-06-11](Eagle3-Debugging-Session-2026-06-11)). Re-measure on real hardware before quoting the speedup.

**Key IPC race (fixed):** `rkllm_abort` is asynchronous; stale tokens from the old run leak into the next listener unless code waits for `state === 2` first. Fix: `abortAndFinish()` in `pool.js` sends abort then awaits `state: 2` with a 500ms timeout.

## 2. prefillAndCache — 63–100% prefill reduction; requires model reload between warm and serve

`pool.prefillAndCache(prompt, savePath)` runs `rkllm_run` with `saveCachePath` and aborts immediately after the first decode token; RKLLM saves the KV state before returning `state: 2`, yielding a prefill-only snapshot.

| Model | Baseline prefill | Cached prefill | Reduction | Warm cost |
|-------|-----------------|----------------|-----------|-----------|
| Qwen3-4B-Base | 69 tok / 1446 ms | 9 tok / 361 ms | **75%** | 692 ms |
| Qwen3-8B-Base | 57 tok / 1495 ms | 0 tok / 0 ms | **100%** | 831 ms |

The saved cache is a clean prefill snapshot (first token after load is the first *new* decode token, not a duplicate; the 9 residual 4B tokens are template-framing tokens RKLLM always re-processes).

**Critical constraint — model reload required:** calling `rkllm_run` with `loadCachePath` immediately after `prefillAndCache` crashes the worker (`state: 500`) — the abort leaves the engine's KV state dirty. Fix: unload and reload the model between warm and serve. Workflow: `load → prefillAndCache(systemPrompt, path) → unload → load → serve with loadCachePath`.

**vs `cache.js`:** both use the same `saveCachePath`/`loadCachePath` mechanism. `cache.js` is *reactive* (caches after first response; user #1 pays full prefill). `prefillAndCache` is *proactive* (warms at startup so even user #1 benefits) — narrow advantage for single-user, meaningful for multi-tenant fixed system prompts.

**Endpoints:** `POST /api/admin/prefill-cache {prompt, savePath}` → `{firstToken, savedPath}`; `POST /api/admin/infer-with-cache {prompt, loadCachePath?, saveCachePath?, maxTokens?}` → `{text, perf}` (test/debug; accepts empty `prompt` when `loadCachePath` set).

## 2a. Radix prefix caching & paged KV — runtime/server level (2026-06-26)

`prefillAndCache` (§2) warms a *single, fixed* system prompt. Agentic and coding loops need more: a **shared, multi-turn** prefix (system prompt + tool definitions + conversation history) that should stay hot across requests instead of being re-prefilled every turn. Two server-level mechanisms attack this; both manage **RAM**, not NPU IOVA (attention-over-KV runs on CPU/GPU, not the NPU), so they are orthogonal to the 4 GiB window.

### Radix-tree prefix caching (HIGH ROI for agentic/coding)

Keep the shared system-prompt / tool-definition / conversation-history KV **hot and resident across turns**, keyed by token prefix in a radix tree (à la SGLang RadixAttention / vLLM prefix caching). Multi-turn agentic loops then **re-prefill only the divergent suffix**, not the shared prefix every request — the dominant prefill waste in tool-calling and coding sessions where the prefix is large and stable.

- **Attacks PREFILL waste.** Orthogonal to **PolarQuant**, which shrinks KV *size* (§ TurboQuant/PolarQuant KV work), and to **EAGLE-3**, which speeds *decode*. Composes with both: compressed KV → **more prefixes stay resident** in the same RAM budget.
- **Caveat — eviction policy required.** Cached prefix KV stays resident and **competes for the 32 GB UMA** against the model backbone, experts, and live KV. Needs an LRU/LFU eviction (the radix tree's leaf-age is the natural signal) so a long-lived agent session doesn't starve the resident model.

### Paged KV cache (PagedAttention)

vLLM-style **paged KV in RAM**: the KV cache is allocated in fixed-size pages rather than one contiguous per-sequence block. Since attention-over-KV runs on CPU/GPU (not the NPU IOVA), this is pure **RAM management** — it **eliminates long-context KV fragmentation** and lets sequences share physical pages. It is the **substrate the radix prefix tree is built on**: the prefix tree references shared pages, copy-on-write on divergence. Pair it with the prefix cache above — paged allocation first, radix sharing on top.

## 3. FP8 KV Cache — not supported

RK3576 NPU has no FP8 hardware (FP8 needs tensor cores present only on H100/Ada-class data-centre GPUs); it operates at INT8/INT16/FP16. `RKLLMParam` exposes no KV-cache dtype field, and a `strings` scan of `librkllmrt-aarch64-v1.2.3.so` finds no `fp8`/`kv_quant`/`cache_quant`. INT8 KV quantisation is also absent from the API.

## 4. `.rkllmcache` File Format — fully reverse-engineered

Three-section binary. `file_size = 615,371 + 147,472 × n_tokens` (exact, verified across 5 files).

| Section | Offset | Size | Content |
|---------|--------|------|---------|
| Metadata header | `0x000–0x125` | 294 B | 10× LE int32: `H[0]=43`, `H[1]=n_kv_heads (8)`, `H[2]=n_tokens`, `H[3]=151644`, … |
| Fixed model overhead | `0x126–0x963ca` | 615,077 B | Constant per model regardless of context. FP16 in `[0.0, 0.65]` — likely quant scales or RoPE tables. **Do not modify** (not fully decoded). |
| FP16 KV tensor data | `0x963cb–EOF` | `147,472 × n_tokens` B | Token-sequential `[tok_0 K+V]…`. Per token: `2 × 36L × 8H × 128D × 2B FP16 + 16B padding = 147,472`. |

Measurements (4B, 61-token): FP16 KV range −117..+293, mean |abs| ≈ 1.07; token 0 (BOS) ≈ all-zero K+V; zlib only compresses 7% (high-entropy activations).

**INT8 quantisation of the KV section is feasible** (per layer×head scale): INT8 values 73,728 B + FP32 scales 2,304 B = 76,032 B/token vs 147,472 FP16 (**48%/token**, ~45% full file). Path: copy `0x000–0x963ca` verbatim, then per-token reshape `36×8×2×128` FP16 → per-(layer,head,K/V) INT8 scale+zero-point (preserve 16B padding); store `.q8cache`, dequantise to a temp FP16 file before `loadCachePath` (~10ms). Do **not** touch the fixed overhead (possibly per-dim scales or a RoPE table — modifying risks corruption).
