# Eagle-3 Debugging Session — 2026-06-11

**Board:** `khazad-dum` (RK3588, Mali-G610), running the `.deb`-installed service from `/usr/lib/orkllm` as root.
**Target model:** `Qwen3-VL-4B-Instruct-rk3588-w8a8-normal-v1.2.3-RKLLM.rkllm` (pinned).
**Draft head:** `Qwen3-VL-4B-Instruct_eagle3/model.safetensors` (+ `embeddings.safetensors`), `eagle3_strategy=vulkan`, `spec_draft_tokens=5`.

## Symptom

> "The Eagle-3 implementation runs forever on the NPU even for a simple `hi` prompt, and seems to not invoke the GPU at all. The NPU runs but the GPU never does."

The service logged `[Eagle-3] target=… draft=vulkan` and then nothing — no completion, no error, no draft activity. The NPU sat at 100% indefinitely; the Mali GPU stayed at 0.

## Method

1. Read the Eagle-3 path: `src/api/routes.js` → `pool.generateEagle3()` → `src/eagle.js` `eagle3Generate()`; the GPU draft is `src/addon/vk_eagle.hpp` `VkEagleDraftHead`, reached via `eagleDraftTokens` in `kvcache_quant_napi.cpp`.
2. Verified config on-board: settings correct (`speculative_mode=eagle3`, `eagle3_strategy=vulkan`, weights path set), head + `embeddings.safetensors` present, Vulkan stack healthy (`vulkaninfo` shows Mali-G610; addon links `libvulkan.so.1`; service runs as root → `/dev/dri/renderD*` accessible).
3. **Isolated probe** — a standalone Node script calling `addon.eagleDraftTokens()` with a synthetic hidden-state buffer, timed, while sampling `/sys/class/devfreq/fb000000.gpu/load`.
4. **Live instrumentation** — temporary `console.error` traces injected into the deployed `eagle.js` to see how far the loop got and what the worker IPC actually returned.

The combination of an isolated component probe + targeted live tracing was decisive — each symptom had a different root cause, and reasoning alone kept producing plausible-but-wrong hypotheses.

## Root causes (four distinct bugs)

| # | Bug | Effect | Fix |
|---|-----|--------|-----|
| 1 | **Safetensors parser rejects `__metadata__`** | Draft head never loads → GPU never runs | Fixed in `vk_eagle.hpp` |
| 2 | **Loop waits for a FINISH callback that never comes** | Infinite hang at step 0; NPU pegged, GPU never reached | Fixed in `eagle.js` |
| 3 | **`fork()` without advanced serialization** | `hidden_states`/`logits` Float32Arrays mangled across worker→main IPC | Fixed in `pool.js` |
| 4 | **Hidden-state dim mismatch → then: VL hidden states are zero** | `forward()` returns empty; root cause is RKLLM bug #462 — Qwen3-VL `GET_LAST_HIDDEN_LAYER` zeroes all but the first ~4 tokens | Investigated 2026-06-12 — **blocked upstream** (see below) |

### #1 — Safetensors parser rejects `__metadata__` (`unexpected field: format`)

The probe failed immediately:

```
[Eagle-3] load_weights failed: unexpected field: format
THREW in 105 ms : Eagle-3 draft head weights failed to load
```

`parse_safetensors_header()` in `vk_eagle.hpp` walked every top-level key as a tensor descriptor and only skipped `__metadata__` *after* parsing its inner object — but every safetensors file's `__metadata__` is `{"format":"pt", …}`, and the parser threw on the unrecognized `format` field before it ever reached the skip. So `load_weights` always failed → `eagleDraftTokens` rejected → `eagle.js` fell back to the CPU placeholder draft (silently — `vulkanDraft`'s catch logs a warning, but #2 meant the loop never even reached the draft in the live server).

**Fix:** added a `skip_value()` helper (skips any JSON value with quote/brace tracking); skip the `__metadata__` value wholesale; treat unknown per-tensor fields as forward-compat skips instead of throwing.

**Verified:** after the fix the probe loads the head (`[Eagle-3] d2t loaded: 32000 entries`) and **the Mali GPU spikes to 87–97%** during the call — the draft genuinely runs on the GPU.

### #2 — Loop hangs on a FINISH callback that never fires

Live trace of step 0 (`GET_LAST_HIDDEN_LAYER`):

```
[E3dbg] SEND run inferMode=1 keep=false plen=52
[E3dbg] NPUPrompt msg state=0 hidden=true tid=0
            ← (nothing further, ever)
```

`runNPUPrompt`/`runNPUTokens` in `eagle.js` resolved their promise **only on `state===2` (RKLLM_RUN_FINISH)**. But for `GET_LAST_HIDDEN_LAYER` and `GET_LOGITS`, this RKLLM runtime delivers the result in a single `state=0` (NORMAL) callback and **never issues FINISH**. So step 0's promise never resolved: the NPU work was done (hidden states in hand), but the loop blocked forever — NPU at 100%, GPU draft never reached. (A hung Eagle request also leaves `slot.activeGeneration` set, so the pool's `finally` never runs `processQueue`, blocking subsequent generations until a restart.)

**Fix:** resolve as soon as the needed payload arrives — `msg.hidden_states` (or `msg.logits` in `runNPUTokens`) — falling back to `state===2` if a FINISH ever does come. Added a `settled` guard so it resolves exactly once.

**Verified:** the loop now proceeds past step 0, loads the head, and invokes the GPU draft.

### #3 — Worker IPC drops the typed arrays

Once the loop ran, the trace showed:

```
[E3dbg] REAL embd=10240 ntok=17 hiddenLen=0 vocab=151936
```

`hiddenLen=0` while `embd`/`ntok` were non-zero: the scalar fields survived IPC but the `hidden_states` **Float32Array did not**. `src/pool.js` spawns workers with `fork(workerPath)` and **no `serialization: 'advanced'`**, so the default JSON IPC can't carry a typed array — it arrives as a plain object with no `.length`, and `new Float32Array(thatObject)` yields length 0.

**Fix:** `fork(workerPath, { serialization: 'advanced' })` at both fork sites (`pool.js:310`, `:441`). v8 serialization preserves `TypedArray`s. Masked by #4, but it must be fixed for the GPU path to ever receive real hidden states. *(Applied 2026-06-11; ships once the code is released — the on-board verification above predates this fix and still hit #4 regardless.)*

### #4 — Hidden-state dimension mismatch (10240 vs 2560)

`VkEagleDraftHead::forward()` bails when `embd_size != EMBD` (2560) — `vk_eagle.hpp:98`. The probe passed 2560 and ran; the **real model's `GET_LAST_HIDDEN_LAYER` returns `embd=10240`** (= 4 × 2560), so `forward()` returns empty and the loop falls back to the CPU placeholder:

```
[Eagle-3] d2t loaded: 32000 entries, max=119646, mode=offset
[Eagle-3] vulkanDraft failed: Eagle-3 forward pass failed — using placeholder
```

This is architectural, not a one-line fix. The draft head (and `run_draft`, which hard-codes `EMBD` for the hidden layout) expects a 2560-dim per-token hidden vector; RKLLM hands back 10240. **Until resolved, Eagle-3 cannot accelerate on this model** — it will load, run on the GPU, then reject every batch and fall back to CPU. The root cause was pinned down the next day — see below.

## #4 root-cause investigation (2026-06-12)

Goal: figure out the 10240 layout and which 3×2560 slice the head's `fc [2560, 7680]` wants — then discover the slicing is moot.

**Head architecture (from its safetensors header):** `fc.weight [2560, 7680]` (EAGLE-3's 3-layer low/mid/high concat → 2560), `self_attn.q_proj [4096, 5120]` (5120 = 2×2560 = `[embedding, fused_feature]`), `lm_head [32000, 2560]`, `d2t I64[32000]`, `t2d BOOL[151936]`, mlp intermediate 9728. Standard EAGLE-3. Base `Qwen3-VL-4B-Instruct`: hidden 2560, 36 layers, intermediate 9728 (matches).

**Research (rknn-llm + EAGLE-3 paper):** RKLLM documents nothing about a 4×hidden `GET_LAST_HIDDEN_LAYER`. EAGLE-3 concatenates **3** aux layers (`fc` = 3×hidden) and the decoder layer separately takes `2×hidden = [token_embedding, fused]`. Best inference for the 4 blocks: **3 aux hidden layers + 1 token-embedding block**. Crucially, the research surfaced **rknn-llm issue #462: Qwen3-VL `last_hidden_layer` comes back all zeros.**

**On-board capture (decisive).** With the IPC fix (#3) delivering the buffer intact, dumped the real `GET_LAST_HIDDEN_LAYER` output for a `hi` prompt (`embd=10240`, `ntok=17`) and counted nonzeros per token:

```
token 0-3 : nonzero = 10240/10240   (fully populated)
token 4   : nonzero =  2560/10240   (one block)
token 5-16: nonzero =      0/10240   (ALL ZERO)
```

Only the first ~4 prompt tokens carry data; **the last token (position 16) — the one the draft head reads to predict the next token — is entirely zero.** So the slicing question is moot: the draft input is zeros no matter which blocks we pick. This is issue #462 manifesting as "first few positions filled, rest zeroed."

**Control — non-VL model works.** Loaded `Qwen3-1.7B-Base` (non-VL) standalone and ran `GET_LAST_HIDDEN_LAYER`:

```
embd = 2048  (= 1× hidden, a single last layer — NOT 4×)
all 27 tokens: nonzero = 2048/2048   (fully populated)
```

Two conclusions: (1) the zero-hidden bug is **Qwen3-VL-specific** (the runtime works fine on a normal model); (2) RKLLM's *standard* `GET_LAST_HIDDEN_LAYER` returns only **one** layer (`embd = hidden_size`) — which is exactly why the addon's v1 approximation replicates the last layer 3×. The VL model's `10240 = 4×2560` is special: it's an **EAGLE-exported** model that genuinely captures the 4 blocks EAGLE-3 needs, but the VL runtime path zeroes all positions past the first ~4.

### Verdict on #4

Eagle-3 with this head **cannot work on this Qwen3-VL target** until RKLLM fixes #462 — there is no API to obtain non-zero last-token hidden states for Qwen3-VL. The addon dim-mismatch (`embd != 2560`) is a real but secondary issue; even fixing it to slice the 10240 correctly would feed zeros. Resolution paths, best first:

1. **Upstream fix for #462** (Qwen3-VL hidden states) — out of our control; track the issue. If fixed, the VL model's 10240 should give the real 3-aux-layers + embedding, and the addon can slice them properly (no v1 approximation needed) — the optimistic outcome.
2. **Use a non-VL EAGLE-3 head + non-VL target** (e.g. a Qwen3-4B head, hidden 2560). `GET_LAST_HIDDEN_LAYER` works there, but returns only **1** layer — so the head must be trained to take the last layer (the v1 approximation as a *design*, not a hack), since RKLLM can't supply the 3-layer concat for normal models.
3. **Drop the GPU draft for Medusa-style heads** that predict from a single last-layer hidden (no 3-layer concat requirement) — better matched to what RKLLM actually exposes for normal models. (See the Medusa note in [NPU Parallelism and Eagle-3 Feasibility](NPU-Parallelism-and-Eagle3-Feasibility).)

The addon's `EMBD=2560` assumption + 3×-replication should still be reworked into a configurable target-width + real slice once a working hidden-state source exists — but it's not worth doing until #462 is fixed or a non-VL path is chosen.

### Follow-up (2026-06-12): addon generalized; PyTorch-head converter added

Two pieces of the non-VL path are now in (alpha):

- **Pure-Node PyTorch→safetensors converter** (`src/pt_to_safetensors.js`, `scripts/convert-pt-to-safetensors.mjs`). Several EAGLE-3 heads (e.g. `AngelSlim/Qwen3-1.7B_eagle3`) ship only as `pytorch_model.bin`; the Vulkan loader reads safetensors. The converter reads the torch ZIP + protocol-2 pickle and copies contiguous storage bytes verbatim — validated byte-exact on the 1.7B head (15 tensors, F16/I64/BOOL). The downloader accepts `.bin`/`.pt`/`.pth` and auto-converts on completion.
- **`vk_eagle.hpp` is no longer hard-coded to Qwen3-VL-4B.** All dims (embd, attn_in, q/kv, intermediate, draft vocab) are derived from the head's safetensors shapes at load; `head_dim` comes from the head's `config.json`; **F16** weights/embeddings are accepted (converted to BF16 for the GEMV shader). Validated on the 1.7B F16 head: loads, derives `embd=2048 q=2048 kv=1024 heads=16/8 inter=6144 vocab=32000`, runs on the Mali GPU (88–92% load).

What this does **not** fix: it's still the v1 single-last-layer-replicated-3× approximation for `fc`. On a normal (non-eagle-export) target like `Qwen3-1.7B-Base`, RKLLM only exposes one hidden layer, so the genuine 3-layer concat is unavailable regardless — acceptance still rides on the v1 approximation. The mechanical path now works end-to-end for any EAGLE-3 head; the open question remains acceptance quality (needs measurement) and a multi-layer feature source.

### End-to-end run on the 1.7B non-VL head (2026-06-12): v1 ≈ 0% + a verify crash

Drove the full pipeline on `Qwen3-1.7B-Base` (target) + `AngelSlim/Qwen3-1.7B_eagle3` (head, converted + base embeddings from `Qwen/Qwen3-1.7B-Base`). Two findings, both important:

1. **v1 acceptance ≈ 0% — the draft is degenerate.** A controlled single-batch probe (GET_HIDDEN → GPU draft → verify) produced `draft=[16485,16485,16485,16485,16485,16485,16485,16485]` — the same token eight times, `accepted=0/8`. The single-last-layer-replicated-3× `fc` input collapses to a fixed argmax that reproduces itself when fed back. This confirms the v1 approximation is **not viable**; the head needs the real low/mid/high features (or retraining on last-layer features). *(Caveat: this AngelSlim head's `eos=151645` suggests it was trained for the instruct model, while the board target is `-Base` — a base-vs-instruct mismatch compounds the v1 problem.)*

2. **The verify path itself segfaults the runtime.** `GET_LOGITS` over draft tokens trips an internal **ggml** assert and crashes:
   ```
   :0: GGML_ASSERT(mask->ne[0] == a->ne[0]) failed   → SIGSEGV
   ```
   Isolated per-variant probes pinned it down:
   | verify call | result |
   |---|---|
   | token-input + `keep_history=true` (what Eagle uses) | **segfault** (ggml mask assert) |
   | prompt-input + `keep_history=false` | **works** — returns full logits `[151936 × ntok]` |

   So the crash is specific to the **append-k-draft-tokens-with-keep_history** verification, not `GET_LOGITS` itself. A workaround direction: verify by reprocessing the context fresh (no `keep_history` append) — costs a full re-prefill per step but avoids the assert. **Not worth implementing until the draft produces non-degenerate tokens (finding 1).**

3. **A crashed worker leaks the NPU handle.** When the rkllm worker segfaults, leftover processes keep the NPU allocated (`RKNN: failed to allocate handle ... Bad address`), wedging *all* subsequent loads until they're `kill -9`'d. The board recovered fully once the stuck PIDs were killed.

**Robustness fix shipped (alpha):** a dead worker no longer crashes the server. Previously the worker's IPC `'error'` (`ERR_IPC_CHANNEL_CLOSED` on send to a dead channel) was unhandled and took the whole process down. Now the pool attaches persistent `'error'`/`'exit'` guards at the fork sites (marks the slot unloaded on unexpected exit) and `eagle.js` rejects cleanly on worker death / send failure and ends generation gracefully on a rollback failure.

**Net:** Eagle-3 on RKLLM faces three stacked blockers — degenerate v1 draft (needs real multi-layer features), the `GET_LOGITS` keep_history verify crash, and (for VL) the #462 zero-hidden bug.

### Multi-layer hidden states: rkllm-toolkit ruled out; runtime is llama.cpp (2026-06-12)

Investigated whether the 3 aux layers can be obtained:

- **rkllm-toolkit EAGLE export — confirmed NOT supported.** Read the actual `rkllm/api/rkllm.py` source (extracted from the 1.2.3 wheel) and string-scanned all compiled `.so` modules: zero hits for `eagle|speculat|draft|aux_hidden|num_hidden_layers_to_export`. `build()`/`load_huggingface()` have no such parameter; no EAGLE workflow exists toolkit- or runtime-side (`RKLLMInferMode` has exactly GENERATE/GET_LAST_HIDDEN_LAYER/GET_LOGITS). The Qwen3-VL `10240 = 4×2560` return is a **VL quirk/bug**, not a deliberate multi-aux-layer feature. So there is no supported route to remove the v1 approximation.
- **Binary patching — feasibility recon done.** `librkllmrt.so` turns out to be a **stripped llama.cpp + ggml** with a proprietary NPU backend (build `77daf2e2`, 1.2.3). Per-layer residuals are ggml tensors (capturable, not NPU-opaque), so exposing 3 layers is feasible-but-hard (hook the ggml NPU-backend compute, or match the stripped graph-build against the llama.cpp base revision). Full recon + verdict: **[RKLLM Runtime Internals](RKLLM-Runtime-Internals)**.

Given both: the lowest-risk route to a usable draft is **training a single-last-layer draft head** (EAGLE retrained on last-layer features, or Medusa) that fits RKLLM's native 1-layer output — no runtime changes. The `GET_LOGITS` keep_history verify crash still needs a keep_history-free path regardless.

## Outcome

- **Symptoms fixed:** no more infinite hang (#2); GPU head loads and runs (#1) — both verified on-board.
- **Eagle-3 still not accelerating** end-to-end pending #3 (IPC) and #4 (dim mismatch).
- The CPU-placeholder fallback is ~0% acceptance, so even without the hang the loop does a full KV-rollback re-prefill per token — impractically slow. **Recommendation:** keep `speculative_mode` off (plain generate) for this model until #3 + #4 land.

## Environment / driver notes

- Non-root Vulkan probes log `MESA: … renderD129 Permission denied` / `VK_ERROR_INCOMPATIBLE_DRIVER` for the freedreno/turnip ICDs — harmless; the panfrost/Mali ICD still binds (GPU load confirms). The systemd service runs as root and is unaffected.
- A typical user does **not** need a build toolchain — the `.deb` ships the addon prebuilt from CI (which has `libvulkan-dev`). `build-essential` + `libvulkan-dev` were installed on this board **only** to rebuild and verify the fix locally before it goes through the normal CI → `.deb` release path.
- `config.json` was absent from the head dir, so `eagle.js` passed `rope_theta=0`. Harmless here: the addon's built-in default `ROPE_THETA = 5000000.0f` already matches this head, and the EOS ids are hardcoded for Qwen3.

## Follow-ups

- [x] Apply #3: `fork(..., { serialization: 'advanced' })` in `pool.js`. *(done 2026-06-11)*
- [x] Investigate #4: root cause is rknn-llm **issue #462** — Qwen3-VL `GET_LAST_HIDDEN_LAYER` returns zeros for all but the first ~4 tokens; non-VL models work and return a single layer. *(2026-06-12)*
- [ ] Track [rknn-llm #462](https://github.com/airockchip/rknn-llm/issues/462); re-test the VL 10240 path once fixed.
- [ ] Decide the Eagle-3 direction: wait on #462 (VL), pivot to a non-VL head/target (single-layer-trained), or pursue Medusa (single last-layer heads, better matched to RKLLM's normal `GET_LAST_HIDDEN_LAYER`).
- [x] Generalize the addon dims (derive from safetensors shapes) + accept F16 heads; add a pure-Node PyTorch→safetensors converter. *(2026-06-12; validated on AngelSlim/Qwen3-1.7B_eagle3)*
- [x] Measure v1 acceptance on the 1.7B head: **≈ 0% (degenerate draft, same token ×8)** — v1 single-layer replication is not viable. *(2026-06-12)*
- [x] Harden against worker crashes so a dead worker can't take down the server. *(2026-06-12, alpha)*
- [ ] Replace the 3×-replication with a real low/mid/high slice — needs a non-zero multi-layer source (rkllm-toolkit EAGLE export of a non-VL target, or #462 fix).
- [ ] Verify path: implement a `keep_history`-free GET_LOGITS verify (reprocess context) to dodge the `GGML_ASSERT(mask->ne[0]==a->ne[0])` segfault — only once the draft is non-degenerate.
- [ ] Add a minimum-acceptance guard so Eagle-3 falls back to plain generate instead of grinding on full per-token KV rollback.
- [ ] Benchmark the real Mali draft-head forward (~2250 ms measured for k=5) against the NPU verify window before trusting the 3.73× feasibility figure.
