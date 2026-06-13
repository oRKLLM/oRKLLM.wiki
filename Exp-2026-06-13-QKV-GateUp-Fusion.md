# Experiment — QKV / gate-up matmul fusion

**Date:** 2026-06-13 · **Status:** ❌ RULED OUT (opt-in, off by default) · **Path:** `ggml-ork`

## Hypothesis

If the per-matmul NPU cost is a fixed **submit-latency floor**, then fusing independent same-input matmuls (Q/K/V; gate/up) into one wider matmul — concatenating weights along N, quantizing the shared activation once, **one** submit, then scattering the wide result — should cut submits/token and speed up decode.

## Implementation

- **Commit:** `1a0a39e8` (oRKLLM/llama.cpp-rockchip, `ork-backend`)
- **Symbol:** `ggml-ork.cpp : ggml_backend_ork_mul_mat_group_i8` + detection in `graph_compute` (adjacent same-`src1` 2D MUL_MATs → grouped call).
- **Knob:** `ORK_FUSE=1` (off by default).

Detection in `graph_compute` — group adjacent MUL_MATs sharing `src1`:

```cpp
const int fuse = (ctx->qbits == 8) && (getenv("ORK_FUSE") != nullptr);
// ...
struct ggml_tensor * grp[16]; int ng = 1; grp[0] = node;
if (fuse && node->ne[2] == 1 && node->ne[3] == 1) {
    while (i + ng < cgraph->n_nodes && ng < 16) {
        struct ggml_tensor * nj = cgraph->nodes[i + ng];
        if (nj->op == GGML_OP_MUL_MAT && nj->src[1] == node->src[1] &&
            nj->src[0]->ne[0] == node->src[0]->ne[0] && nj->ne[2] == 1 && nj->ne[3] == 1)
            grp[ng++] = nj;
        else break;
    }
}
if (ng >= 2) { ggml_backend_ork_mul_mat_group_i8(ctx, grp, ng); i += ng - 1; }
```

The grouped path — concat weights along N, quantize the shared activation **once**, ONE submit, scatter:

```cpp
int Ntot = 0, off[16];
for (int i = 0; i < ng; i++) { off[i] = Ntot; Ntot += (int) g[i]->src[0]->ne[1]; }
// ...build/pack the fused weight [K, Ntot] once, keyed by g[0]->src[0]->data...
ctx->last_src1 = nullptr;                      // group overwrote ctx->ai — kill reuse cache
// quantize shared activation once into ai/as ...
if (ork_mm_run_i8(ctx->npu, ow.w, M, ai, ci)) return false;   // ONE submit for all ng matmuls
for (int i = 0; i < ng; i++) {                 // scatter + dequant into each dst
    const int Ni = (int) g[i]->src[0]->ne[1]; const int o = off[i];
    float * dbase = (float *) g[i]->data;
    for (int m = 0; m < M; m++) { const float rs = as[m]; const int32_t * cr = ci + (size_t) m*Ntot + o;
        float * dr = dbase + (size_t) m*Ni; for (int n = 0; n < Ni; n++) dr[n] = rs * bs[o+n] * (float) cr[n]; }
}
```

## Results

- Correct (coherent output); matmul count dropped **7951 → 6821**.
- **Decode: 9.4 → 6.4 tok/s — SLOWER.**

## Verdict

❌ Ruled out. The wide fused matmul + strided scatter cost **more** than the 2 saved submits. The premise was wrong: the NPU per-matmul cost **scales with work**, it is not a fixed floor that fusion can amortize. Three small multi-core submits already overlap the 3 NPU cores; one wide submit serializes that. Left in behind `ORK_FUSE=1` for resurrection on larger models / a tuned scatter, per the "keep experiments runnable" rule. This closed the last *theoretical* on-NPU decode lever.
