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

| Path | prefill tok/s | decode tok/s |
|---|---|---|
| ggml-ork integration (all-NPU) | 46.8 | 4.49 |
| librkllmrt (closed) | **184** | **11.58** |
| → closed is faster by | **3.9×** | **2.6×** |

(After the [Hybrid M-Gate](Exp-2026-06-13-Hybrid-M-Gate) + a proper `llama-bench` harness, the open integration's *clean* prefill rose to 130.9 — still 71% of librkllmrt; decode is CPU-bound at ~9.5.)

## Where the gap is — NOT the fp32↔int8 round-trip

Profiling (`ORK_PROFILE=1`): quant 2% + dequant 1% = only **3%** of decode. The remaining **97% is the per-node `ork_mm_run`** (NPU submit). The closed runtime almost certainly issues **fewer, bigger** NPU programs (a whole-graph / per-layer plan that amortizes the submit floor), where ggml fires ~197 separate per-node matmul submits/token.

## Verdict

📊 On the **same** model and **same** path, the closed runtime is meaningfully faster. The open stack's value is **prefill** (NPU genuinely wins vs CPU) and **power/simplicity**, not raw decode speed. This result is why the project adopted the rule: *always run the standardized same-model warm benchmark before any perf claim.*
