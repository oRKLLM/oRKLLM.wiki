# Experiment — Apples-to-apples: open ggml-ork vs closed librkllmrt

**Date:** 2026-06-13 · **Status:** 📊 MEASUREMENT (corrects earlier over-optimism) · **Path:** `ggml-ork` vs `librkllmrt`

## Hypothesis / motivation

Earlier notes claimed *"ggml-ork prefill 280 tok/s beats librkllmrt's 181, decode matches."* That was **apples-to-oranges**: the 280 was a smaller **0.5B** model, and the "decode match" was the **standalone** `examples/bench.c` kernel loop — **not** the llama.cpp integration. This experiment forces a fair comparison: **same model, same path, warm.**

## Method

- Model: **Qwen3-1.7B-w8a8** — Q8_0 GGUF for `ggml-ork`, matching `.rkllm` (v1.2.3) for librkllmrt.
- `ggml-ork`: llama.cpp integration, warmed up. librkllmrt: `tools/rkllm_bench` (dlopen's the runtime; packs at model load, outside the timed window).
- RK3588, governors verified (DDR 2112 / A76 2.4 GHz).

```bash
# governors must be pinned BEFORE timing (else DDR parks low and ~halves decode)
cat /sys/class/devfreq/dmc/governor                       # -> performance
cat /sys/devices/system/cpu/cpu4/cpufreq/scaling_governor  # -> performance

# ggml-ork integration (warm; ORK_OFF=1 for CPU baseline, ORK_PROFILE=1 for the breakdown)
sudo build/bin/llama-cli -m /tmp/gguf/qwen3_1.7b.gguf -p '<prompt>' -n 64 -t 8 -no-cnv

# closed librkllmrt (tools/rkllm_bench dlopen's the runtime; packs at model load)
sudo env LD_LIBRARY_PATH=/tmp/rknn /tmp/rknn/rkllm_bench <librkllmrt-v1.2.3.so> <model.rkllm> 64
```

## Results

Standardized (`llama-bench -r 2`, DDR 2112 / CPU 2.4 GHz, 2026-06-13):

| Path | pp512 (prefill) | tg128 (decode) |
|---|---|---|
| ggml-ork all-NPU (`ORK_MINM=1`) | 131.42 ± 2.29 | 5.03 ± 0.15 |
| ggml-ork hybrid (`ORK_MINM=32`, shipped) | 135.28 ± 0.97 | 9.52 ± 0.04 |
| **librkllmrt (closed, same model, `rkllm_bench`)** | **183.9** | **11.71** |
| → closed vs the shipped hybrid | 1.36× | 1.23× |

> The original llama-cli figures (prefill 46.8 / decode 4.49, "3.9× / 2.6×") were measured **before** the [Hybrid M-Gate](Exp-2026-06-13-Hybrid-M-Gate) and **before** switching to `llama-bench` (those numbers were polluted by short prompts + the lazy weight-pack — see the lesson below). The clean standardized gap is **1.36× prefill / 1.22× decode**, not 3.9× / 2.6×.

## Where the gap is — NOT the fp32↔int8 round-trip

Profiling (`ORK_PROFILE=1`): quant 2% + dequant 1% = only **3%** of decode. The remaining **97% is the per-node `ork_mm_run`** (NPU submit). The closed runtime almost certainly issues **fewer, bigger** NPU programs (a whole-graph / per-layer plan that amortizes the submit floor), where ggml fires ~197 separate per-node matmul submits/token.

## Verdict

📊 On the **same** model and **same** path, the closed runtime is meaningfully faster. The open stack's value is **prefill** (NPU genuinely wins vs CPU) and **power/simplicity**, not raw decode speed. This result is why the project adopted the rule: *always run the standardized same-model warm benchmark before any perf claim.*
