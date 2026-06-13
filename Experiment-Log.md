# Experiment Log

A running blog of NPU experiments for the open inference stack (**ork-driver** → **ggml-ork** → llama.cpp). Each entry is a short writeup with a benchmark table; click through to the full page for the hypothesis, the **actual code** (commit + symbol + env-knob), the method, and the verdict.

> **Ground rule:** every entry records the implementing code so a "ruled-out" approach can be re-run later (bigger model, new SoC, kernel update). Experiments are kept runnable behind env flags rather than deleted. All perf numbers come from the standardized **same-model, warm, governor-verified** benchmark — never extrapolated. See **[Benchmark Standards & Methodology](Benchmark-Standards-and-Methodology)** for the exact procedure and env knobs.

**Reference model:** Qwen3-1.7B-w8a8 on RK3588 (10.3.0.236), DDR 2112 MHz / A76 2.4 GHz, `llama-bench -p 512 -n 128 -r 2`, warm. **Closed-runtime reference: librkllmrt v1.2.3 on the *same* `.rkllm` model — prefill 183.9 / decode 11.71 tok/s** (`rkllm_bench`, fresh 2026-06-13). Every applicable table carries that rkllm row; librkllmrt has no env knobs, so it is a single fixed point, not an A/B arm. All tables are tok/s (pp512 = prefill, tg128 = decode) unless noted.

---

### 2026-06-13 — ✅ Hybrid M-gate: decode on CPU, prefill on NPU
**[→ full writeup](Exp-2026-06-13-Hybrid-M-Gate)** · commit `4956b054` · knob `ORK_MINM=32`

The offload gate `(M>=min || N>=min)` always passed (every weight has large N), so M=1 decode was dragged onto the NPU — a ~2× loss. Gating on **M only** routes decode→CPU, prefill→NPU. Keeps the prefill win, kills the decode penalty.

| Config | pp512 | tg128 |
|---|---|---|
| **Hybrid (`ORK_MINM=32`)** | **135.3** | **9.52** |
| All-NPU (`ORK_MINM=1`) | 131.4 | 5.03 |
| Pure CPU (`ORK_OFF=1`) | 35.5 | 9.43 |
| **librkllmrt (closed, same model)** | **183.9** | **11.71** |

### 2026-06-13 — 🎯 run_multicore phase profiling (Tier-1)
**[→ full writeup](Exp-2026-06-13-Run-Multicore-Profiling)** · commit `bd900ae` · `ork_npu_run_timing()`, `ORK_PROFILE=1`

Tested whether the open-vs-closed gap was in `run()` CPU machinery. Hypothesis **refuted** — machinery is 3%, the rest is the genuine NPU submit. Redirected effort to *which* matmuls offload (→ M-gate).

| Phase (per decode matmul) | time | share |
|---|---|---|
| setup (checks + memset) | 11.9 µs | 3% |
| **submit (NPU)** | **365.8 µs** | **97%** |
| copy (cres→C) | 1.1 µs | 0% |

*rkllm comparison:* librkllmrt is closed (no per-matmul instrumentation); its effective decode of 11.71 tok/s (~86 ms ÷ ~197 matmuls) implies it pays a similar ~1-submit-per-matmul floor — i.e. the floor is the runtime-independent wall, not an ork-driver `run()` artifact.

### 2026-06-13 — 📊 Apples-to-apples: open vs closed (same 1.7B)
**[→ full writeup](Exp-2026-06-13-Open-vs-Closed)**

Forced a fair comparison after earlier over-optimistic claims. Standardized (`llama-bench`/`rkllm_bench`, warm, same model) the gap is **1.36× prefill / 1.23× decode** — not the "3.9× / 2.6×" from the old `llama-cli` numbers (those were polluted by short prompts + the lazy weight-pack).

| Path | pp512 | tg128 |
|---|---|---|
| ggml-ork hybrid (shipped) | 135.3 | 9.52 |
| ggml-ork all-NPU | 131.4 | 5.03 |
| **librkllmrt (closed)** | **183.9** | **11.71** |

### 2026-06-13 — ✅ Activation-quant reuse
**[→ full writeup](Exp-2026-06-13-Activation-Quant-Reuse)** · commit `b72a84a4` · knob `ORK_NOREUSE=1`

Skip re-quantizing the activation when consecutive matmuls share `src1` (Q/K/V, gate/up). The standard relocates the benefit to **prefill (~8%)**; decode is neutral (quant is ~2% of the NPU-floor decode). Free + correct → kept on.

| Config | pp512 | tg128 |
|---|---|---|
| reuse on (default) | **131.4** | 5.03 |
| reuse off (`ORK_NOREUSE=1`) | 121.7 | 5.13 |
| librkllmrt (closed ref) | 183.9 | 11.71 |

### 2026-06-13 — ⚖️ QKV / gate-up matmul fusion
**[→ full writeup](Exp-2026-06-13-QKV-GateUp-Fusion)** · commit `1a0a39e8` · knob `ORK_FUSE=1`

Fuse same-input matmuls into one wide submit. **Revised under the standard:** on the 1.7B it's **neutral** (within noise) — not the decode 9.4→6.4 loss seen earlier on 0.5B/`llama-cli`. Buys nothing measurable here + adds complexity, so off by default.

| Config | pp512 | tg128 |
|---|---|---|
| all-NPU (`ORK_MINM=1`) | 131.4 | 5.03 |
| + fusion (`ORK_FUSE=1`) | 136.0 | 5.10 |
| librkllmrt (closed ref) | 183.9 | 11.71 |

### 2026-06-13 — ❌ Task-batching per RKNPU_SUBMIT
**[→ full writeup](Exp-2026-06-13-Task-Batching)** · commit `95f2481` · `tools/batch_probe`

Tried `task_number>1` (many matmuls per ioctl). Kernel-level submit probe (not tok/s): the batched ioctl **times out**, NPU dispatches nothing. The closed runtime's 12-task submit is *one* matmul's program, not batched matmuls — the submit floor is inherent.

| Probe (int8 896×896) | result |
|---|---|
| ntask=2, one batched `RKNPU_SUBMIT` | timed out (rc=-1) |

*rkllm comparison:* librkllmrt hits the same ~11.7 tok/s decode wall on this model — consistent with it also paying ~1 submit/matmul (it does **not** batch matmuls per submit either).

### 2026-06-13 — ⚖️ Quant/dequant SIMD + OpenMP threading
**[→ full writeup](Exp-2026-06-13-Quant-SIMD-Threading)** · commit `20186ed2`

SIMD-friendly loops kept; OpenMP threading reverted (net-hurt: ~400 tiny parallel regions/token). The reference profile shows quant/dequant is too small to matter — no quant micro-opt can move decode.

| Section (all-NPU decode) | share |
|---|---|
| quant | 1% |
| **NPU run** | **98%** |
| dequant | 1% |

*rkllm comparison:* the closed runtime's decode (11.71) is bounded by the same NPU run, not by quant — so this CPU-side lever is irrelevant to both.

### 2026-06-13 — ⚠️ Perf/watt & thermal proxy
**[→ full writeup](Exp-2026-06-13-Perf-Per-Watt)**

No software wattmeter (USB-C PD reports the 45 W *contract*, not draw). Thermal proxy: NPU ~7–9 °C cooler (lower instantaneous power), but energy/token likely favours the CPU on small models. Power is the missing axis — needs an external meter + a 1.5B+ model.

| Config | pp512 | tg128 |
|---|---|---|
| hybrid (NPU prefill + CPU decode) | 135.3 | 9.52 |
| pure CPU | 35.5 | 9.43 |
| librkllmrt (closed, all-NPU) | 183.9 | 11.71 |

### 2026-06-12 — 🎯 Submit-latency floor profiling (root cause)
**[→ full writeup](Exp-2026-06-12-Submit-Floor-Profiling)** · commit `60a83221` · `ORK_PROFILE=1`

Decode is **submit-latency-floor-bound**: a small projection costs the same ~ per-matmul as a giant one because the `RKNPU_SUBMIT` round-trip dominates. ~197 matmuls/token → the floor. The central finding framing every decode experiment.

| Metric (reference, all-NPU decode) | value |
|---|---|
| NPU run share | 98% |
| µs / matmul (overall) | 386 |
| µs / matmul (decode, M=1) | 359 |

*rkllm comparison:* librkllmrt decode 11.71 tok/s ≈ 86 ms/token ÷ ~197 matmuls ≈ ~440 µs effective/matmul (with some CPU/NPU overlap) — the same order as our 359–386 µs. The closed runtime hits the identical floor; it just shaves the per-submit cost and overlaps better, which is the remaining ~1.2× decode gap.

### 2026-06-12 — 🧪 int4 W4A4 grouped path
**[→ full writeup](Exp-2026-06-12-Int4-W4A4)** · commit `81533e27` · knob `ORK_QUANT=4`

Per-group int4 weights + activations (same-precision MAC ⇒ no w4a16). Runs, but output is incoherent (~9.5% error, needs Hadamard) and ~36× slower on prefill — `K/G` submits multiply the floor. Strictly worse than int8 here.

| Config | pp512 | tg128 |
|---|---|---|
| int4 W4A4 (`ORK_QUANT=4`) | 3.66 | 2.53 |
| int8 W8A8 (`ORK_MINM=1`) | 131.4 | 5.03 |
| librkllmrt w8a8 (closed ref) | 183.9 | 11.71 |

*rkllm 4-bit note:* rkllm's own 4-bit is **w4a16** (weight-only 4-bit, ≠ our W4A4) — a different scheme — and its 1.7B w4a16 `.rkllm` **failed to load** on this board (`target_platform does not match`), so no rkllm 4-bit point is available here; the w8a8 reference stands in.

### 2026-06-12 — ✅ int8 W8A8 path (default)
**[→ full writeup](Exp-2026-06-12-Int8-W8A8)** · commit `0eabf5f`

Per-channel int8 weights + per-row int8 activations, int32 accumulate, fp32 dequant. Coherent, ~1% error, half the bytes of fp16. The practical default; natural target from GGUF Q8_0 — and the same scheme librkllmrt uses (W8A8).

| Config | pp512 | tg128 |
|---|---|---|
| int8 hybrid (shipped) | 135.3 | 9.52 |
| int8 all-NPU | 131.4 | 5.03 |
| int4 all-NPU | 3.66 | 2.53 |
| pure CPU | 35.5 | 9.43 |
| **librkllmrt W8A8 (closed)** | **183.9** | **11.71** |

### 2026-06-12 — ✅ Weight caching (NPU-resident)
**[→ full writeup](Exp-2026-06-12-Weight-Caching)** · commit `4484b5b` · knob `ORK_NOCACHE=1`

Pack+quantize each weight once, keyed by host pointer, NPU-resident. Standardized A/B is **binary**: without it (re-pack every matmul) the run dies with `CREATE: Bad address` — at 1.7B it's a correctness prerequisite, not just a speedup. (On 135M, when no-cache still limped: decode 17×, 0.53→9.34.)

| Config | pp512 | tg128 |
|---|---|---|
| cache on (default) | 131.4 | 5.03 |
| cache off (`ORK_NOCACHE=1`) | `CREATE: Bad address` (fails) | — |
| librkllmrt (closed ref) | 183.9 | 11.71 |

*rkllm comparison:* librkllmrt packs weights once at model-load (resident for the session) — the same strategy this experiment introduced; it never re-packs per matmul.
