# RKNPU regcmd Runtime — Roadmap

**Goal:** an *open* full-model NPU runtime for RK3576/RK3588 that drives the NPU
directly via raw **register-command (regcmd)** submission to `/dev/dri/renderD129`
(the RKNPU DRM driver), with **all model weights staged resident** in NPU memory.
This is the only path that closes the prefill gap (librkllmrt ~134 tok/s vs CPU
~95) in an open stack — and it unblocks multi-layer hidden states (EAGLE-3, [#462]).

## Why regcmd, and why not just patch the `rknn_matmul_api` limit
`rknn_matmul_api` (closed `librknnrt.so`) allocates per-matmul **contexts**, each
with its own NPU buffers + IOMMU mappings, and dies at ~150 contexts — far fewer
than a model's ~200 weight matrices. That ceiling lives in the closed library /
vendor kernel; patching it is fragile **and doesn't help** (you still re-upload
per context, never staging weights once). regcmd **structurally bypasses** it:
one large resident weight arena (`RKNPU_MEM_CREATE`, bounded only by the IOMMU
domain — multi-GB), with the command stream referencing weights *by offset*.
That's exactly how librkllmrt avoids the wall.

## Hardware context (recap from [ggml-backend-rknpu] / [RKLLM-Runtime-Internals])
The RK3588 NPU is an NVDLA-derived fixed-function INT8/FP16 accelerator. A regcmd
is a list of `(register-offset, value)` writes programming its blocks (CNA conv,
core/MAC array, DPU, PPU) plus DMA descriptors for input/weight/output buffers.
We drive it via `RKNPU_SUBMIT` (`struct rknpu_submit` → `rknpu_task[]`, each task
carrying `regcmd_addr`, `regcfg_amount`). Decode = batch-1 GEMV (bandwidth-bound);
prefill = batched GEMM (the NPU's strength — the target).

---

## Phase 0 — Foundations ✅ (done)
| | status |
|---|---|
| RKNPU DRM uapi transcribed + verified (`rknpu_ioctl.h`, kernel 6.1.115, drv v0.9.8) | ✅ |
| `rknpu_probe`: `MEM_CREATE → MEM_MAP → mmap → write → SYNC → DESTROY` round-trip | ✅ |
| `rknn_matmul_api` reference matmul validated (`[4×32]×[32×16]` all-ones → 32) — our **oracle** | ✅ |
| ggml-rknpu backend (rknn_matmul path), numerically validated vs CPU; perf characterized | ✅ |

These give us a known-good NPU result to diff against and the memory layer we need.

---

## Phase 1 — Capture & decode the regcmd ISA  🔬 (next)
The keystone RE. We have a *validated* matmul (`mmtest`); capture the regcmd it
makes, then learn the format by perturbation.

- **M1.1 — ioctl trace shim.** `LD_PRELOAD` an `ioctl()` interposer that logs every
  RKNPU ioctl during `mmtest`: `MEM_CREATE` (size/handle/`dma_addr`/flags),
  `MEM_MAP`, `SUBMIT` (`regcfg_amount`, task count, `core_mask`, `task_obj_addr`).
  *Verify:* full call sequence + buffer inventory printed for the known matmul.
- **M1.2 — regcmd dump.** Track `dma_addr ↔ mmap'd CPU pointer` (hook `MEM_MAP`/`mmap`);
  on `SUBMIT`, dump the `regcfg_amount` words at each task's `regcmd_addr`, plus the
  input/weight/output buffer bytes. *Verify:* a complete hex dump of one real regcmd.
- **M1.3 — register dictionary.** Sweep matmul dims (M,K,N), quant, addresses; diff
  the regcmds to localize which words encode dims, strides, DMA addresses, quant
  scales, and the opcode/block-enable bits. *Verify:* annotated regcmd template with
  every field's meaning; documented in [RKLLM-Runtime-Internals].
- **Decision gate:** if the ISA proves too opaque to generalize, fall back to
  *replaying captured regcmds for fixed shapes* (limited but real), or stop here.

## Phase 2 — Replay & synthesize a single matmul
- **M2.1 — verbatim replay.** Re-issue a captured regcmd via our own `RKNPU_SUBMIT`
  (our `MEM_CREATE` buffers, patched addresses) → reproduce the result **without
  librknnrt**. *Verify:* matches the oracle bit-for-bit.
- **M2.2 — parameterized fp16 GEMM.** Generate the regcmd from scratch for arbitrary
  (M,K,N). *Verify:* matches CPU across a shape sweep. **← make-or-break milestone.**
- **M2.3 — int8 / w8a8 GEMM.** The quant format librkllmrt uses (per-channel scales).
  *Verify:* matches a quantized CPU reference within tolerance.

## Phase 3 — Resident weights & a GEMM library
- **M3.1 — single resident arena.** Upload all weights once into one `MEM_CREATE`
  region; matmuls reference by offset. *Verify:* hundreds of matmuls, zero re-upload,
  **no 150-context wall.**
- **M3.2 — prefill GEMM.** NPU-expected weight tiling + batched M. *Verify:* a single
  layer's matmul hits librkllmrt-class throughput.
- **M3.3 — decode GEMV (M=1).** *Verify:* confirm bandwidth-bound (≈ CPU); decide
  NPU-vs-CPU routing for decode (likely keep decode on CPU).

## Phase 4 — Transformer ops beyond matmul
- **M4.1 — non-matmul ops:** RoPE, attention/softmax, RMSNorm, SwiGLU. Simplest first
  pass: **matmul on NPU, everything else on CPU** (ggml hybrid graph).
- **M4.2 — KV cache** (host or on-NPU).
- **M4.3 — numerics:** match quant + RoPE; *verify:* perplexity vs CPU within tolerance.

## Phase 5 — Integrate into the ggml / llama.cpp fork
- **M5.1 — resident-regcmd GEMM in the ggml-rknpu backend**, replacing the
  rknn_matmul path. *Verify:* prefill re-benchmark vs librkllmrt (target: close 134).
- **M5.2 — end-to-end forward** for one architecture (Qwen3) via the
  [`oRKLLM/llama.cpp-rockchip`](https://github.com/oRKLLM/llama.cpp-rockchip) fork.
  *Verify:* `llama-bench` prefill ≈ librkllmrt; correct output.
- **M5.3 — productionize:** 3-core scheduling, error handling, per-arch graphs.

## Phase 6 — Payoff
- **M6.1 — multi-layer hidden states** → resolves [#462], enables **open EAGLE-3**.
- **M6.2 — open NPU prefill engine** selectable in oRKLLM (the two-engine model:
  open-NPU/llama.cpp for everything, no closed `librkllmrt` dependency).

---

## Risks & honest framing
- **Multi-month, mostly reverse-engineering.** M1.3 + M2.2 are the make-or-break;
  if regcmd can't be generalized across shapes, the project caps at fixed-shape replay.
- **Per-architecture graphs** (like librkllmrt) and exact-numerics matching are required
  for quality.
- **Maintenance** is tied to the NPU driver/hardware.
- **It is a research / sovereignty play**, not near-term ROI: for plain serving,
  librkllmrt already delivers prefill and the prefix cache hides most of it. The win
  is *NPU prefill + full openness + features the closed runtime lacks* (multi-layer
  EAGLE-3), together — which nothing else gives.

## Tooling we build along the way
- `rknpu_trace.so` — the `LD_PRELOAD` ioctl/regcmd capture shim (M1.1–M1.2).
- `regcmd_diff` — perturb-and-diff register localizer (M1.3).
- CPU oracle + `mmtest` — the correctness reference at every step.

[#462]: https://github.com/airockchip/rknn-llm/issues/462
[ggml-backend-rknpu]: https://github.com/oRKLLM/oRKLLM/wiki/ggml-backend-rknpu
[RKLLM-Runtime-Internals]: https://github.com/oRKLLM/oRKLLM/wiki/RKLLM-Runtime-Internals
