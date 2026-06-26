# NPU Parallelism, GET_LOGITS Scaling, and Eagle-3 Feasibility

Empirical findings (NanoPi M5 / RK3576). Read before attempting related work.

> Migrated from `AGENTS.md` §10 (2026-06-11). For the debugging session that found why the implemented Eagle-3 path didn't actually run on-board, see [Eagle-3 Debugging Session — 2026-06-11](Eagle3-Debugging-Session-2026-06-11).

## 1. NPU Core Count — `npu_core_num: 2`

Every `rkllm_init` logs `npu_core_num`: **RK3576 = 2 cores**, **RK3588 = 3 cores** (confirmed on the Rock 5B: `npu_core_num: 3, target_platform: RK3588`). The advertised TOPS is total compute; the cores are its internal subdivision. `RKLLMExtendParam.base_domain_id` picks the starting domain/core.

**Per-worker core pinning works (PoC-validated).** A single model left unpinned claims all cores — which means a *second* `rkllm_init` has no core left and fails to load. Pinning each worker process to its own `base_domain_id` (1, 2, 3…) lets up to `npu_core_num` models load and run in **parallel, one core each**. The engine pool now does this automatically: `getNpuCoreCount()` (`src/config.js`) drives the pool-size cap and per-slot `base_domain_id=(slot%cores)+1` (a single slot stays unpinned for max single-model throughput). Earlier notes that "`base_domain_id=2` has no effect on RK3576" referred to a *single* model still spanning both domains — distinct from the multi-worker parallel case above, which does isolate per core.

## 2. Parallel NPU Inference — two models simultaneously

Two worker processes, each loading a different model (0.6B + 1.7B), run concurrently:

| Config | 0.6B | 1.7B | Wall |
|---|---|---|---|
| Sequential | 4.0s | 6.5s | 10.5s |
| **Parallel** | **4.4s** | **6.5s** | **6.5s** |

Both `rkllm_init` calls succeed and produce valid output; each runs at ~85–90% of single-model throughput (not 50% — memory-bandwidth stall windows let the second model's compute slip through). **Two models CAN run simultaneously** — the hardware foundation for multi-worker serving and Eagle-3.

## 3. RKLLM Inference Modes (`RKLLMInferMode`, wired in `orkllm_napi.cpp`)

| Mode | Value | Returns | Use |
|------|-------|---------|-----|
| `RKLLM_INFER_GENERATE` | 0 | autoregressive tokens | default path |
| `RKLLM_INFER_GET_LAST_HIDDEN_LAYER` | 1 | `hidden_states [num_tokens × embd_size]` | Eagle-3 draft input |
| `RKLLM_INFER_GET_LOGITS` | 2 | `logits [vocab_size × num_tokens]` | Eagle-3 verification |

Exposed via `infer_mode` in `run` IPC and the `POST /api/admin/infer-with-cache` endpoint.

> **Caveat found 2026-06-11:** for modes 1 and 2 this runtime delivers the result in a single `state=0` (NORMAL) callback and **never fires `state=2` (FINISH)**. Code that waits for FINISH hangs. See the [debugging session](Eagle3-Debugging-Session-2026-06-11).

## 4. GET_LOGITS scales as constant time (parallel prefill)

`eagle_verify_bench.mjs`, GET_LOGITS vs k sequential GENERATE (1.7B, 5 trials):

| k | k × GENERATE | GET_LOGITS | ratio |
|---|---|---|---|
| 1 | 2201ms | 2201ms | 100% |
| 2 | 4635ms | 2203ms | **48%** |
| 4 | 9503ms | 2194ms | **23%** |
| 8 | 19359ms | 2229ms | **12%** |

**RKLLM processes k tokens via GET_LOGITS in constant time** — a true parallel prefill batch. Verifying k draft tokens costs the same as verifying 1. This is the decisive enabler for Eagle-3 (measured, not assumed).

## 5. Eagle-3 feasibility — empirical verdict

Phase 4 of `eagle_verify_bench.mjs` (pipelined sim via `Promise.all([NPU verify, setTimeout(60ms)])`). Pipeline: NPU runs `GET_LAST_HIDDEN_LAYER`→`GET_LOGITS verify_N`→`verify_N+1` while Mali drafts `N+1`,`N+2` inside the 2200ms verify window.

| Config (k=4, 80% accept) | tok/s |
|---|---|
| Baseline (sequential GENERATE) | 0.5 |
| Sequential Eagle (no pipeline) | 0.4 ← slower |
| **Pipelined Eagle (NPU+Mali concurrent)** | **1.7** |
| **Speedup** | **3.73×** |

Fast because: GET_LOGITS(k) ≈ GET_LOGITS(1); Mali draft (~60ms) hides in the 2200ms NPU window; ~3.8 tokens/batch at 80% accept ÷ 2.2s = 1.7 tok/s. Sequential Eagle is slower than baseline because verify + sequential GENERATE exceeds k baseline generates. **Eagle-3 is definitively worthwhile on RK3576.**

> **Reality check (2026-06-11, RK3588 + Qwen3-VL-4B):** the real Mali draft-head forward pass measured **~2250 ms** for k=5, not the ~60 ms this feasibility sim assumed (a 445M head's LM-head matmul dominates). At that cost the draft is roughly equal to the NPU verify window rather than hidden inside it — Eagle-3's speedup on this head/board is unproven. Benchmark the real head before relying on the 3.73× figure. See the [debugging session](Eagle3-Debugging-Session-2026-06-11).

## 6. Eagle-3 implementation (`src/eagle.js`)

**Optimal k = 8** (not 4): GET_LOGITS is constant-time in k, so k=8 → ~6× theoretical at 90% accept vs ~3.4× at k=4. Default in `src/eagle.js` and `src/api/routes.js`.

**Tokenizer-free design** via two addon/worker features: `RKLLM_INPUT_TOKEN` (`input_type=1`) passes `token_ids: Int32Array` directly — RKLLM decodes them with its own tokenizer and reports decoded text via the per-token callback (collected in `_tokenTexts`); `keep_history=1` appends new tokens to the existing KV cache so verification processes only the k draft IDs, not the whole context. No external tokenizer needed.

**KV rollback on partial rejection:** `keep_history=1` appends all k draft tokens; on partial accept (j<k) the rejected ones must be removed but RKLLM has no partial-rollback API. Approach: send `{type:'clear_cache'}` IPC (`rkllm_clear_kv_cache`), then re-run `GET_LAST_HIDDEN_LAYER(currentPrompt, keep_history=false)` to restore KV to the accepted prefix and get fresh hidden states. Cost at k=8/80%: rollback ≈ 0.20 × 2200ms = 440ms/batch vs 15,400ms/batch saved — still >3×.

> **Cost concern (2026-06-11):** the rollback re-runs `GET_LAST_HIDDEN_LAYER` on the *full* `currentPrompt`, which grows with the generation. At low acceptance every step is a partial rejection → a full re-prefill *per token*, so the loop degrades to roughly 2× a plain GENERATE and feels like it "runs forever." A robust implementation needs either a cheaper rollback or a minimum-acceptance guard that falls back to plain generation.

Loop: `GET_LAST_HIDDEN_LAYER(prompt)` → draft `[d0..dk]` → **(concurrent)** NPU `GET_LOGITS(token_ids=[d0..dk], keep_history=true)` + Mali drafts next k → `rejectionSample(logits, draft)` → emit accepted via `_tokenTexts[i].text` → on partial rejection clearKV + re-run hidden-layer.

**Draft compute target (`eagle3_strategy`): `cpu` | `npu` | `vulkan`.** Dispatched via `draftTokens()` in `src/eagle.js`. `cpu` = `cpuPlaceholderDraft` (loop validation, ~0% accept). `npu` = `.rkllm` head on a spare NPU core (uses the dynamic core-count pinning — natural on RK3588's 3rd core); still a stub (`npuDraft`). `vulkan` = the EAGLE-3 `.safetensors` head runs on the Mali GPU via oRKLLM's own SPIR-V compute shaders (`src/addon/vk_eagle.hpp` + `vk_eagle_{gemv,layernorm,swiglu}.comp`), reached through the `eagleDraftTokens` N-API export and `vulkanDraft()` in `src/eagle.js`. No GGUF conversion, no ggml-vulkan dependency — the head is read straight from `.safetensors`. Falls back to `cpuPlaceholderDraft` whenever the addon/GPU/head/embeddings are unavailable.

**Vulkan draft head — architecture & I/O.** `VkEagleDraftHead` (singleton) parses the AngelSlim EAGLE-3 head directly from `.safetensors`, uploads each BF16 tensor into UMA buffers, and runs one decoder layer + LM head per draft step. Confirmed layout (Qwen3-VL-4B-Instruct_eagle3): embd 2560, draft-vocab 32000, attn 32 q / 8 kv heads (GQA 4:1, head_dim 128), SwiGLU intermediate 9728, `d2t` I64[32000] offset table (`target = draft + d2t[draft]`). The head ships **no `embed_tokens`** — EAGLE-3 deliberately shares the *target* model's embedding table (`tie_word_embeddings: true`). The Vulkan draft needs an `embeddings.safetensors` (just `embed_tokens.weight`) next to the head; the addon `pread`s one row per draft step. The base model is chosen **explicitly** (HF metadata doesn't name it and repo names aren't reliable): `POST /api/admin/eagle3/embeddings {headDir, baseRepoId}` range-downloads only the embed tensor from a HF repo, or `{headDir, baseDir}` slices it from an already-downloaded base model (`src/hf_embeddings.js`). Hyperparameters come from the head's `config.json`: `src/eagle.js` reads `rope_theta` (5e6 for this head — *not* 1e6) and `rms_norm_eps`. **v1 approximation:** RKLLM exposes only the target's *last* hidden layer via `GET_LAST_HIDDEN_LAYER`, but `fc` was trained on concat(low, mid, high) — v1 replicates the last layer 3× into `fc`. This is the main acceptance-rate risk and must be measured on-board; if acceptance is near zero the head needs retraining on last-layer features.

**Packaging:** the CI arm64 build container installs `libvulkan-dev` (release.yml) so the bundled `kvcache_quant_napi.node` compiles with `HAS_VULKAN`; the `.deb` `Depends` on `libvulkan1` + `mesa-vulkan-drivers` (the panvk/panfrost ICD for Mali). The systemd unit runs as **root**, so it can open `/dev/dri/renderD*` without group changes (a non-root dev launch needs the user in the `render` group). SPIR-V is compiled offline with `glslangValidator` into committed `*_spv.h` headers — `npm install` does not compile shaders.

**Why 445M:** untied LM head `nn.Linear(2048, 151936)` = 311M; 2-layer SwiGLU body (intermediate 8192) = 134M. fp32 ~1.78GB, bf16 release ~891MB, w4a16 ~222MB on disk.

## 7. Phase-aware multi-engine scheduler (2026-06-26, RK3588)

The saturation endgame splits on a single axis — **what bounds the current phase** — because the right engine assignment is opposite for the two phases. Hardware-validated reasoning on RK3588 (`10.3.0.236`):

### Prefill = compute-bound → NPU-centric

Prefill is a large-M matmul batch and the NPU's int8 throughput (**~6 TOPS**) dwarfs CPU NEON and Mali int8. Crucially, **partitioning the matmul across slower engines STARVES the NPU**: a layer's latency is `max(engine_time)` across the engines you split it onto, so the slowest engine sets the pace and the NPU sits idle. Therefore:

- **The NPU does the matmul.**
- **CPU/GPU FEED it** — prefetch + int4→int8 inflate the next slices, and run the non-matmul ops (softmax, RoPE, norm) so they don't block the NPU.

### Decode = bandwidth-bound → partition for additive bandwidth

Decode (M = 1) is memory-bound, so the win is **three concurrent memory paths** (NPU + GPU + CPU) summing their bandwidth:

- **int4 weights → GPU/CPU** — native int4, **zero-copy from RAM** (no IOVA cap, no write-combine penalty).
- **int8 weights → NPU** — resident in the `dma_buf`.
- Only **tiny activations cross engines**; the weights stay put.
- Upside is **Amdahl-limited to ~1.5–2×** by the serial intra-layer dependency chain (you can't overlap a layer with itself).

### Speculation unifies the two

EAGLE-3 is the bridge between the phases:

- **Verify** is an M = k batch → **compute-bound → NPU-centric** (`run_chain` + `run_stream`).
- **Draft** (M = 1) → **GPU**.
- Running **verify-on-NPU ∥ draft-on-GPU** converts the bandwidth-bound decode loop into a **compute-bound verification** — exactly what the NPU is best at — with cross-engine concurrency that **avoids the intra-layer starvation** the prefill partition would suffer.

The **tier-map** (see the [`.orkpack` v2 mixed-precision tiers](Large-Model-Streaming-and-orkpack-Conversion#orkpack-v2--mixed-int8--int4-nf4-2026-06-26)) doubles as the **engine-assignment oracle**: int8 tier → NPU, int4 tier → GPU/CPU.

### MoE decode hot-expert cache — routing skew makes it viable (M3, 2026-06-26)

The decode partition above has a sharper form for **sparse-MoE** models: experts can't all be NPU-resident (an 8B MoE's int8 experts already blow the 4 GiB cap — see [the orkpack MoE-expert persist result](Large-Model-Streaming-and-orkpack-Conversion#orkpack-v2--routed-moe-experts-m1a-2026-06-26)), so the question is *which* experts to keep resident. Profiling the routing answers it.

**Routing is skewed, and the skew is precision-invariant** (profiled on the UD-Q4 GGUF via instrumented `llama.cpp`; the router gate stays high-precision in UD/k-quants, so the routing distribution doesn't move with weight precision). Both target candidates skew heavily, and **skew rises with layer depth**:

| Model | Routing Gini |
|---|---|
| LFM2-8B-A1B | 0.44 |
| **Qwen3.6-35B-A3B** (target) | **0.65** |

Hot-cache hit-rate vs cache size — Qwen3.6-35B-A3B, top-K experts per layer, per-expert int8 = **3.15 MB**:

| Cache (top-K / 256 per layer) | Resident size | Decode lookups NPU-resident |
|---|---|---|
| 10 % (≈26) | 3.3 GB | **48 %** |
| 20 % | 6.4 GB | 67 % |
| 30 % | 9.7 GB | 79 % |
| 50 % | 16 GB | 92 % |

**Verdict — the decode partition is VIABLE.** A **~3–3.5 GB hot cache (≈26–28 / 256 experts per layer)** keeps **~50 % of decode expert lookups NPU-resident** alongside the pinned backbone, all inside the 4 GiB window; the cold ~50 % routes to CPU/GPU per the additive-bandwidth split above. Policy is **per-layer top-K** (skew differs per layer). Pushing past 50 % resident needs **streaming the cold tail** rather than a bigger cache. This is the concrete sizing for the **decode half of the saturation scheduler**.

## 8. Dynamic draft sizing & lookahead fallback (2026-06-26)

Two refinements to the speculation loop, both riding the same batched-verify spine the rest of this page establishes (`GET_LOGITS(k) ≈ GET_LOGITS(1)`).

### Dynamic draft sizing (HIGH ROI)

**Acceptance rate is the master dial — so adapt the draft depth to it, online.** A fixed k is wrong on both ends: text that drafts well wants a *deeper* tree (verify is constant-time in k, so a longer accepted run is nearly free), while code/reasoning where acceptance tanks wants a *shallow* one (every rejected speculative tail is wasted full-depth compute and burned memory bandwidth). The mechanism is a per-step feedback loop: track the running acceptance rate and **grow the draft tree when the recent accept rate is high, shrink it when it drops**. This cuts the full-depth compute spent on rejected tails and reduces bandwidth contention on the rejected path.

It directly mediates the **MoE batched-verify tension** (see [phase-aware scheduler §7](#7-phase-aware-multi-engine-scheduler-2026-06-26-rk3588) and the [`.orkpack` v2 tier-map](Large-Model-Streaming-and-orkpack-Conversion#orkpack-v2--mixed-int8--int4-nf4-2026-06-26)): a bigger draft → a bigger `M=k` verify batch → **more expert-swap amortization** (the dominant cost when experts stream through the 4 GiB window), BUT a **lower acceptance tail** (deep drafts reject more). The two pull in opposite directions; the feedback loop is exactly the controller that balances them per-step instead of guessing a static k.

### Lookahead / Jacobi decoding (contingency)

A **zero-draft-model** speculation fallback. Lookahead/Jacobi decoding generates candidate n-grams from the target model's own forward pass (no separate trained drafter), so it **saves the ~0.5–1 GB the EAGLE-3/DFlash draft head costs**. The right Plan B **if** the draft model's footprint becomes the binding constraint against the MoE backbone + experts in the 32 GB budget — not before. Tradeoff: lower acceptance than a trained drafter → smaller effective verify batches → less expert-swap amortization. But it rides the **same batched-verify spine** (`GET_LOGITS` over k candidates), so the runtime plumbing is shared with EAGLE-3. **Flag as a contingency, not the primary path** — pursue only when footprint, not acceptance, is what's binding.

## 9. Medusa Heads — revisit later

**TODO: evaluate as an alternative/complement to Eagle-3.** Medusa uses multiple independent heads on the target's `GET_LAST_HIDDEN_LAYER` output (no recurrent transformer): simpler to train, all heads run in one Vulkan dispatch on Mali, each predicts a different future position (token tree, not chain) for potentially higher acceptance via tree sampling. Uses the same `RKLLM_INPUT_TOKEN` + `keep_history` infra already wired. Deferred until Eagle-3 end-to-end is validated.
