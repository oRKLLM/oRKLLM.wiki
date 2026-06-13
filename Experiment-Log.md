# Experiment Log

A running blog of NPU experiments for the open inference stack (**ork-driver** → **ggml-ork** → llama.cpp). Each entry is a short writeup; click through to the full page for the hypothesis, the **actual code** (commit + symbol + env-knob), the method, and the measured result.

> **Ground rule:** every entry records the implementing code so a "ruled-out" approach can be re-run later (bigger model, new SoC, kernel update). Experiments are kept runnable behind env flags rather than deleted. All perf numbers come from the standardized **same-model, warm, governor-verified** benchmark — never extrapolated.

**Reference model:** Qwen3-1.7B-w8a8 on RK3588 (10.3.0.236), DDR 2112 MHz / A76 2.4 GHz. Closed-runtime baseline: librkllmrt **184** prefill / **11.58** decode tok/s.

---

### 2026-06-13 — ✅ Hybrid M-gate: decode on CPU, prefill on NPU
**[→ full writeup](Exp-2026-06-13-Hybrid-M-Gate)** · commit `4956b054` · knob `ORK_MINM=32`

The offload gate `(M>=min || N>=min)` always passed (every weight has large N), so M=1 decode was dragged onto the NPU — a 2× loss. Gating on **M only** routes decode→CPU, prefill→NPU. Result: pp512 **130.9** / tg128 **9.46** (vs all-NPU 129/4.7, vs pure CPU 35/9.5). Keeps the 3.7× prefill win, kills the decode penalty.

### 2026-06-13 — ❌→🎯 run_multicore phase profiling (Tier-1)
**[→ full writeup](Exp-2026-06-13-Run-Multicore-Profiling)** · commit `bd900ae` · `ork_npu_run_timing()`, `ORK_PROFILE=1`

Tested whether the open-vs-closed gap was in `run()` CPU machinery. Per decode matmul: setup 9 µs / **submit 365 µs** / copy 1 µs → machinery is only **3%**. Hypothesis refuted; redirected effort to *which* matmuls offload (→ M-gate).

### 2026-06-13 — 📊 Apples-to-apples: open vs closed (same 1.7B)
**[→ full writeup](Exp-2026-06-13-Open-vs-Closed)**

Forced a fair comparison after earlier over-optimistic claims. Same model, same path, warm: ggml-ork 46.8/4.49 vs librkllmrt 184/11.58 → closed is **3.9× / 2.6×** faster. The gap is in the per-node submit count (3% is quant/dequant), not the fp32↔int8 round-trip.

### 2026-06-13 — ✅ Activation-quant reuse
**[→ full writeup](Exp-2026-06-13-Activation-Quant-Reuse)** · commit `b72a84a4`

Skip re-quantizing the activation when consecutive matmuls share `src1` (Q/K/V, gate/up). Quant time −37% but **<1%** end-to-end — confirms the CPU-side ceiling is ~3%; decode floor is hardware. Kept (free).

### 2026-06-13 — ❌ QKV / gate-up matmul fusion
**[→ full writeup](Exp-2026-06-13-QKV-GateUp-Fusion)** · commit `1a0a39e8` · knob `ORK_FUSE=1`

Fuse same-input matmuls into one wide submit. Correct, fewer submits — but **slower** (decode 9.4→6.4): NPU cost scales with work, it's not a fixed floor fusion can amortize. Left opt-in for larger models.

### 2026-06-13 — ❌ Task-batching per RKNPU_SUBMIT
**[→ full writeup](Exp-2026-06-13-Task-Batching)** · commit `95f2481` · `tools/batch_probe`

Tried `task_number>1` (many matmuls per ioctl). The batched ioctl **times out** (NPU dispatches nothing); and the closed runtime's 12-task submit is *one* matmul's program, not batched matmuls. The submit floor is inherent.

### 2026-06-13 — ⚖️ Quant/dequant SIMD + OpenMP threading
**[→ full writeup](Exp-2026-06-13-Quant-SIMD-Threading)** · commit `20186ed2`

SIMD-friendly loops: 9.66→9.78 (kept). OpenMP threading them: 9.66→**5.69** (reverted — ~400 tiny parallel regions/token). Established that the path is submit-floor-bound, not quant-bound.

### 2026-06-13 — ⚠️ Perf/watt & thermal proxy
**[→ full writeup](Exp-2026-06-13-Perf-Per-Watt)**

No software wattmeter (USB-C PD reports the 45 W *contract*, not draw). Thermal proxy: NPU runs ~7–9 °C cooler (lower instantaneous power), but energy/token likely favours the CPU on small models (it's 2.9× faster). Needs an external meter + a 1.5B+ model.

### 2026-06-12 — 🎯 Submit-latency floor profiling (root cause)
**[→ full writeup](Exp-2026-06-12-Submit-Floor-Profiling)** · commit `60a83221` · `ORK_PROFILE=1`

Decode breakdown: NPU run **97%**, ~205 µs/matmul — a small 0.5B projection costs the same as a giant standalone matmul because the `RKNPU_SUBMIT` round-trip dominates. ~168 matmuls/token → ~34 ms floor/token. The central finding framing every decode experiment.

### 2026-06-12 — 🧪 int4 W4A4 grouped path
**[→ full writeup](Exp-2026-06-12-Int4-W4A4)** · commit `81533e27` · knob `ORK_QUANT=4`

Per-group int4 weights + activations (same-precision MAC ⇒ no w4a16). Runs, but output is incoherent (~9.5% error floor, needs Hadamard) and slower (K/G submits). Experimental; kept runnable.

### 2026-06-12 — ✅ int8 W8A8 path (default)
**[→ full writeup](Exp-2026-06-12-Int8-W8A8)** · commit `0eabf5f`

Per-channel int8 weights + per-row int8 activations, int32 accumulate, fp32 dequant. Coherent, ~1% error, half the bytes of fp16. The practical default. Natural target from GGUF Q8_0.

### 2026-06-12 — ✅ Weight caching (NPU-resident)
**[→ full writeup](Exp-2026-06-12-Weight-Caching)** · commit `4484b5b`

Pack+quantize each weight once, keyed by host pointer, NPU-resident. **Decode 17×: 0.53 → 9.34 tok/s**, and fixed the `CREATE: Bad address` churn. Foundational — and the reason benchmarks must warm up (lazy first-use pack).
