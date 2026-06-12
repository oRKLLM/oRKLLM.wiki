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

## Located addresses (build 77daf2e2 / v1.2.3, file offset == vaddr)

From a deterministic ARM64 ADRP+ADD reference scan (r2's batch xref analysis couldn't resolve these; a ~40-line Python scanner did — decode every `adrp` + following `add #imm` and match the composed target):

| Address | What | How found |
|---|---|---|
| `0x2937d4` | **`ggml_abort`** — the single assert/abort handler every `GGML_ASSERT` calls | 738 sites do `adrp/add x3=<expr>; adrp/add x2=<"GGML_ASSERT(%s) failed" @0x5c76a8>; adrp/add x0=<file>; mov w1=<line>; bl 0x2937d4` |
| `0x1cae6c` | **`llama_output_reserve`** assert site (`(n_outputs_prev+n_outputs_new)*n_embd <= lctx.embd_size`) — hidden-state/logits output-buffer sizing | xref to assert string `0x5db218` |
| `0x1ba7c0`, `0x1bab04` | decode output-copy (`corrupt output buffer (n_outputs=%d)` @ `0x5d9a90`) — moves graph results into the output buffer | xref to `0x5d9a90` |

Anchor strings: `0x5c76a8` `GGML_ASSERT(%s) failed`; `0x5db218` the embd_size assert; `0x5d9a90` corrupt-output.

### Patch verdict (2026-06-12, attempted)

- **Multi-layer hidden export — NOT a constant flip.** The 3 aux layers are never written to the output buffer, so there's nothing in `llama_output_reserve`/the copy to redirect. They'd have to be **added as graph outputs in `llama_build_graph`** (code insertion → detour/code-cave) + the buffer resized + copied. Deep surgery into stripped optimized ARM64; multi-week, version-fragile, and high-risk for the shared runtime. Not done.
- **Verify-crash assert — the only single-site lever is global and unsafe.** All asserts funnel through `ggml_abort` @ `0x2937d4`; NOP-ing it to `ret` (`0xd65f03c0`) would bypass *every* `GGML_ASSERT` during normal inference too (clean aborts → silent corruption), and wouldn't fix the underlying `mask->ne[0]==a->ne[0]` dimension mismatch. Bypassing a single specific site needs locating that assert's conditional branch (one of 738) and is still risky. Not applied to the live runtime.

**Verify crash is a real dimension bug, not just an assert (located 2026-06-12).** The `mask->ne[0]==a->ne[0]` assert string is at `0x5e8508`; its abort tail is at `0x2b56c8` (sibling `mask->ne[1]>=a->ne[1]` at `0x2b56b8`), inside `ggml_soft_max_ext`'s shape validation. The assert fires during the EAGLE verify (`GET_LOGITS`, token-input, `keep_history=true`) because RKLLM builds that graph with a KQ-mask whose `ne[0]` (n_kv) genuinely mismatches the scores tensor. So NOP-ing the guard would let `soft_max` run against a wrong-sized mask → OOB/garbage logits, **not** a correct verify. The fix would have to correct how the verify graph sizes the mask under `keep_history` — inside the graph build, not at the assert.

**Conclusion:** binary-patching `librkllmrt.so` to make Eagle-3 accelerate is a genuine multi-week RE project (interactive Ghidra + hardware debugger + matched llama.cpp base revision), not an in-session task. Every tractable single-site patch was found to be either insufficient or unsafe:
- Multi-layer hidden export → needs code insertion in `llama_build_graph` (no constant to flip); and truncating the layer loop yields `output_norm(h_L)`, not the *raw* residual the EAGLE head's `fc` was trained on.
- Verify `keep_history` crash → a real mask-dimension bug in the graph build; bypassing the assert gives garbage, not correct logits.
- Global `ggml_abort` NOP (`0x2937d4`) → unsafe for the shared runtime.

The lower-risk route to a *working* Eagle-3 remains **training a single-last-layer draft head** that fits RKLLM's native 1-layer `GET_LAST_HIDDEN_LAYER` output — no runtime modification.

## Practical recommendation

Don't start with core dumps. Start with: (1) identify the **llama.cpp base revision** the build tracks (diff behaviour/strings against tagged llama.cpp releases near 2025-11), (2) locate the **ggml NPU-backend compute** function (it reads/writes the residual tensors), (3) prototype a hook (LD_PRELOAD on a ggml-backend symbol if one is dynamically resolved, else a trampoline) that copies the residual at chosen layer indices. This is a multi-week effort and version-fragile; weigh it against **training a single-last-layer draft head** (works within RKLLM's native 1-layer output — see the debugging page's options) which needs no runtime changes.
