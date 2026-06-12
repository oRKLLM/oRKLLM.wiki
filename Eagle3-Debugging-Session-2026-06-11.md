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
| 4 | **Hidden-state dim mismatch** | RKLLM returns `embd=10240`, head expects `2560` → `forward()` returns empty → CPU-placeholder fallback | Identified — architectural |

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

This is architectural, not a one-line fix. The draft head (and `run_draft`, which hard-codes `EMBD` for the hidden layout) expects a 2560-dim per-token hidden vector; RKLLM hands back 10240. Open question: what is the 10240 layout (concatenated layers? padded representation?), which 2560-slice the head needs, and whether this head is even matched to this target. **Until resolved, Eagle-3 cannot accelerate on this model** — it will load, run on the GPU, then reject every batch and fall back to CPU.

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
- [ ] Resolve #4: determine the 10240 hidden layout and the correct 2560 slice (or confirm the head is mismatched / needs retraining on last-layer features).
- [ ] Add a minimum-acceptance guard so Eagle-3 falls back to plain generate instead of grinding on full per-token KV rollback.
- [ ] Benchmark the real Mali draft-head forward (~2250 ms measured for k=5) against the NPU verify window before trusting the 3.73× feasibility figure.
