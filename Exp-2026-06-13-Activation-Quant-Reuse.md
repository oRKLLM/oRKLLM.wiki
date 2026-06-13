# Experiment — Activation-quant reuse

**Date:** 2026-06-13 · **Status:** ✅ KEPT (default on) · **Path:** `ggml-ork`

## Hypothesis

In a transformer block, Q/K/V projections share the same (normed) hidden-state activation, and gate/up share their input. The int8 path re-quantizes the activation (F32 → per-row int8) on every matmul. **Hypothesis:** skip re-quantizing when the previous matmul had the same `src1` (same M, K) — the cached `ai`/`as` buffers still hold it (mathematically identical). This is the safe, salvageable part of fusion without the slow wide matmul.

## Implementation

- **Commit:** `b72a84a4` (oRKLLM/llama.cpp-rockchip, `ork-backend`)
- **Symbol:** `ggml-ork.cpp : ggml_backend_ork_mul_mat_i8` — reuse gate `src1->data == ctx->last_src1 && M==last_M && K==last_K`; the fused-group path sets `last_src1 = nullptr` to avoid stale reuse.
- Always on (no knob); verified coherent output.

```cpp
// activation: per-row int8 quant. Reused if the previous matmul had the SAME src1
// (QKV / gate-up share their input) — ai/as still hold it.
const bool reuse_act = (src1->data == ctx->last_src1) && (M == ctx->last_M) && (K == ctx->last_K)
                       && i12 == 0 && i13 == 0;
if (!reuse_act) {
    for (int m = 0; m < M; m++) {
        const float * yr = y + (size_t) m*K; int8_t * ar = ai + (size_t) m*K;
        float mx = 1e-9f;
        for (int k = 0; k < K; k++) { float v = fabsf(yr[k]); mx = v > mx ? v : mx; }
        as[m] = mx / 127.0f; const float inv = 127.0f / mx;
        for (int k = 0; k < K; k++) {
            float q = yr[k] * inv; int qi = (int) (q + copysignf(0.5f, q));
            ar[k] = (int8_t) (qi > 127 ? 127 : qi < -127 ? -127 : qi);
        }
    }
    ctx->last_src1 = src1->data; ctx->last_M = M; ctx->last_K = K;   // remember for next matmul
}
```

The ctx fields that carry the cached activation between calls:

```cpp
const void * last_src1 = nullptr; int last_M = 0, last_K = 0;   // holds while ctx->ai/as match
```

## Results

- Activation-quant time **−37%** (40 ms → 25 ms over the run).
- **End-to-end decode: <1% change** — quant was only ~2% of the 98%-NPU-floor decode.

## Verdict

✅ Kept (it's free and correct), but **marginal**. Confirms the CPU-side ceiling is ~3% (quant 2% + dequant 1%); the decode floor (~11 tok/s) is hardware (submit latency), not quant. This was the **last** bit of decode headroom on the CPU side — now exhausted. The real decode answer turned out to be [routing decode to the CPU entirely](Exp-2026-06-13-Hybrid-M-Gate).
