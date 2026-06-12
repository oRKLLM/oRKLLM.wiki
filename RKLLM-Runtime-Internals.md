# RKLLM Runtime Internals (`librkllmrt.so`)

Reverse-engineering recon of Rockchip's closed `librkllmrt.so`, done 2026-06-12 to assess whether the EAGLE-3 3-layer hidden-state problem (see [Eagle-3 Debugging Session](Eagle3-Debugging-Session-2026-06-11)) is solvable by patching the runtime. Recon only — no patching done.

## What it is

**`librkllmrt.so` is a stripped, modified [llama.cpp](https://github.com/ggml-org/llama.cpp) + ggml with a proprietary NPU ggml-backend.** This is the single most important fact for any RE work: the runtime is *not* a black box — its graph structure, KV cache, sampling, and embeddings/output machinery are open-source llama.cpp; only the NPU backend (the matmul offload to `/dev/rknpu`) is Rockchip-proprietary.

Evidence (string scan of `librkllmrt-aarch64-v1.2.3.so`, 7.5 MB):
- Build banner: `RKLLM SDK (version: 1.2.3 | target: Linux | build: 77daf2e2 2025-11-22 17:09:29)`
- llama.cpp internals (mangled symbols in RTTI/asserts): `llama_build_graph`, `llama_build_graph_defrag/_k_shift/_s_copy`, `llama_context`, `llama_batch`, `llama_tensor_quantize_internal`, `SchemaConverter` (grammar), `nlohmann::json`.
- ggml: `ggml_object`, `ggml_rope_back`, `ggml_backend_buffer_*`, `ggml_cpu_has_sve`, `GGML_MEM_ALIGN`, `cplan->work_size`.
- NPU backend: `/dev/rknpu`, `/%04d-npu_matmul-`, `config size_e: %d, NPU not support!`, `D rkllm: malloc input_embed_data mem error`, `banks num invalid, input_bank_num/weight_bank_num`.
- llama.cpp CLI arg strings are linked in (from `common`): `--model-draft`, `--gpu-layers-draft`, `--threads-draft`, `--embeddings`, `--embd-normalize`, `--multiline-input`. (Their presence shows the llama.cpp **speculative** and **embeddings** code is compiled in; it is *not* wired to the public `rkllm_*` API.)

## Binary properties

- ELF aarch64, **stripped** — `nm` shows **0 internal symbols**, only **27 exported** (all `rkllm_*`).
- Exported API: `rkllm_init`, `rkllm_run`, `rkllm_run_async`, `rkllm_abort`, `rkllm_destroy`, `rkllm_clear_kv_cache`, `rkllm_get_kv_cache_size`, `rkllm_load_prompt_cache`, `rkllm_release_prompt_cache`, `rkllm_load_lora`, `rkllm_set_chat_template`, `rkllm_set_cross_attn_params`, `rkllm_set_function_tools`, `rkllm_createDefaultParam`, `rkllm_get_timings`, `rkllm_print_timings`, `rkllm_print_memorys`, `rkllm_accuracy_analysis`, `rkllm_is_running` (+ a few more).
- `GET_LAST_HIDDEN_LAYER` maps onto llama.cpp's embeddings output path (`lctx.embd_size`, `n_outputs`, `output_ids`, `batch.embd`, `backend_embd`, `corrupt output buffer (n_outputs=%d)`). I.e. it returns the **final-layer** hidden states via the same mechanism `llama_get_embeddings` uses.

## Feasibility verdict for exposing the 3 aux hidden layers

**Feasible in principle, hard in practice — but the open-source base changes the calculus.**

- The per-layer residual stream in `llama_build_graph` is a sequence of **ggml tensors**. Since `GET_LAST_HIDDEN_LAYER` already returns the last one as CPU-readable floats, intermediate layers are *also* ggml tensors that flow back from the NPU backend — i.e. **capturable**, not NPU-opaque.
- The clean way to expose 3 layers is the way upstream llama.cpp/EAGLE does it: mark layers L_low/L_mid/L_high outputs as graph outputs. But the binary is **stripped**, so you can't just call `llama_build_graph`; you'd either (a) **hook the ggml NPU-backend compute** entry and snapshot the residual at the target layer indices, or (b) match the stripped code against the exact llama.cpp base revision to locate the graph-build and output-selection logic.
- The NPU backend (the matmul offload) is the only proprietary piece; everything around it is known. A hook at the ggml-backend boundary is the most tractable instrumentation point.
- **Legal:** `librkllmrt.so` is Apache-2.0 (modification permitted); a patched variant would be a separate artifact, not the unmodified one oRKLLM ships.

**Caveats that still apply even with the 3 layers:**
- The `GET_LOGITS` verify path segfaults with `keep_history` (ggml attention-mask assert) — a separate runtime blocker, see the [debugging session](Eagle3-Debugging-Session-2026-06-11).
- Per-version fragility: any of this is tied to build `77daf2e2`/1.2.3 and would need redoing per runtime release.

## Practical recommendation

Don't start with core dumps. Start with: (1) identify the **llama.cpp base revision** the build tracks (diff behaviour/strings against tagged llama.cpp releases near 2025-11), (2) locate the **ggml NPU-backend compute** function (it reads/writes the residual tensors), (3) prototype a hook (LD_PRELOAD on a ggml-backend symbol if one is dynamically resolved, else a trampoline) that copies the residual at chosen layer indices. This is a multi-week effort and version-fragile; weigh it against **training a single-last-layer draft head** (works within RKLLM's native 1-layer output — see the debugging page's options) which needs no runtime changes.
