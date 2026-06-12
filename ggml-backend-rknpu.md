# ggml-backend-rknpu — a from-scratch ggml backend for the RK3588 NPU

Goal: write a fresh `ggml_backend_rknpu` that drives the Rockchip NPU directly through its DRM kernel driver (`/dev/dri/renderD*`), so a current llama.cpp/ggml (with native EAGLE-3, multi-layer hidden states, speculative decoding) can run on the NPU — instead of being stuck on Rockchip's frozen, closed `librkllmrt.so` fork. This is the "sustainable architecture" identified in [RKLLM Runtime Internals](RKLLM-Runtime-Internals).

Code lives in the oRKLLM repo under `experimental/ggml-rknpu/`. This page is the running engineering log.

## TL;DR feasibility

- **Device + memory + job-submission plumbing: buildable, and the memory layer is now validated on real hardware** (see Milestone 1). The DRM uapi is fully known.
- **The matmul compute is the wall.** The RK3588 NPU is a fixed-function NVDLA-derived **INT8/FP16 convolution** accelerator, not a programmable matmul unit. Two routes to matmul, both hard:
  1. **`rknn_matmul_api`** (closed `librknnrt.so`) lowers matmul→1×1 conv for you (supports FP16, INT8, INT4, FP16×INT4) — but needs offline weight relayout to native `NC1HWC2`, and a prior ggml RKNPU2 backend ([marty1885](https://github.com/marty1885/llama.cpp/tree/rknpu2)) found it impractical for LLM *decode* (batch-1 GEMV is far below the conv array's GEMM peak; INT8-only mixing; relayout fights ggml).
  2. **Raw DRM regcmd** — bypass the runtime and emit register-command buffers ourselves. The opcode table / `RKNPU_OFFSET_PC_*` register values are **undocumented**; only [mtx512/rk3588-npu](https://github.com/mtx512/rk3588-npu) has partially RE'd them.
- **Honest verdict:** buildable as a research backend; the practicality wall (LLM decode is GEMV-bound and the NPU wants big INT8 GEMM/conv) is well-documented and independently reproduced. We proceed eyes-open — even a partial backend (e.g. INT8 GEMM offload for prefill/prompt) is useful and is genuinely novel open work.

## Target interface (verified on the board)

- Board: RK3588, kernel `6.1.115-vendor-rk35xx`, RKNPU driver (debugfs reports hw v0.9.8; ioctl drv_version 0.3.140), 3 NPU cores @ 1 GHz, IOMMU enabled.
- NPU = DRM render node **`/dev/dri/renderD129`** (`DRIVER=RKNPU`, `of_node=npu`). Render node ⇒ no DRM auth/master needed; user needs the `render` group (or root).
- UAPI: `drivers/rknpu/include/rknpu_ioctl.h` (Rockchip BSP `develop-6.1`), transcribed verbatim into `experimental/ggml-rknpu/rknpu_ioctl.h`.
- Ioctls (`DRM_IOWR('d', 0x40+n, struct)`): `RKNPU_ACTION`(0), `RKNPU_SUBMIT`(1), `RKNPU_MEM_CREATE`(2), `RKNPU_MEM_MAP`(3), `RKNPU_MEM_DESTROY`(4), `RKNPU_MEM_SYNC`(5).
- Submission model: `RKNPU_SUBMIT` carries a `rknpu_task[]` array (in a GEM buffer at `task_obj_addr`); each `rknpu_task.regcmd_addr` points at a register-command buffer of `regcfg_amount` 64-bit `(op,reg,value)` words that program the conv/MAC engine. `core_mask` (bit per core) + `subcore_task[5]` partition work across the 3 cores.

## Milestone 1 (2026-06-12): device + memory layer validated ✅

`experimental/ggml-rknpu/rknpu_probe.c` (self-contained C, no libdrm) opens `renderD129`, queries the driver, and does a full GEM buffer round-trip. On the board:

```
opened /dev/dri/renderD129 (fd=3)
  hw_version    = 0x46495245      ("FIRE" magic)
  drv_version   = 0.3.140
  iommu_enabled = 1
  freq          = 1000000000 Hz
  total/free_sram = 0
MEM_CREATE ok: handle=1 dma_addr=0xfffff000 obj_addr=0xffff00014404dc00 size=4096
mmap+write+sync ok: first bytes a5 a5 a5 ...
MEM_DESTROY ok
```

So from our own code we can: talk to the driver, allocate IOMMU-mapped DMA buffers, `mmap` them to the CPU, write, and sync to device. That is exactly `ggml_backend_buffer` / `ggml_backend_buffer_type` in ggml terms — the backend's allocator is effectively done.

Notes: `MEM_CREATE` flags used = `NON_CONTIGUOUS|CACHEABLE|IOMMU|ZEROING|KERNEL_MAPPING`. `dma_addr` is the device IOVA to feed into regcmd/task buffers. `total_sram=0` ⇒ this board exposes no on-chip SRAM scratch (everything via DDR+IOMMU).

## Milestone 2 (2026-06-12): NPU matmul validated via `rknn_matmul_api` ✅

`experimental/ggml-rknpu/rknpu_matmul_test.c` runs a real FP16 matmul on the NPU through Rockchip's `rknn_matmul_api` (closed `librknnrt.so`, fetched from rknn-toolkit2). A=`[4×32]`=1.0, B=`[32×16]`=1.0 → C should be all `K=32`:

```
created. io sizes A=256 B=1024 C=256
C[0..4] = 32.0 32.0 32.0 32.0   (expect 32)
NPU matmul result: CORRECT
```

So from our own code the NPU now computes a numerically-correct matmul. Notes:
- `type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32`; `B_layout=0` (normal `[K,N]`, lib relayouts internally); RK3588 alignment: `K%32`, `N%16` for fp16.
- `io.{A,B,C}.size` report the per-tensor byte sizes to `rknn_create_mem`; `rknn_tensor_mem.virt_addr` is the CPU mapping.
- Relevant LLM dtype modes exist in the API: `RKNN_FLOAT16_MM_INT4_TO_FLOAT32` (7) and `…_TO_BFLOAT16` (12) — the weight-only-quant case, the next thing to validate.

**Where this leaves the backend:** both foundations are proven on hardware — the **memory layer** (Milestone 1, raw DRM) and the **compute layer** (Milestone 2, matmul). A `ggml_backend_rknpu` can now wrap `rknn_matmul_api` for its `GGML_OP_MUL_MAT` (route 1: fast to working, closed-lib dep). The raw-DRM regcmd route (route 2) reuses the Milestone-1 memory layer + the `RKNPU_SUBMIT` path but still needs the undocumented regcmd opcodes.

> **Toolchain note:** building these probes required `gcc` + `libc6-dev` + `linux-libc-dev` on the board, and the matmul test needs `librknnrt.so` + `rknn_api.h`/`rknn_matmul_api.h` from [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) (`rknpu2/runtime/Linux/librknn_api/`). The repo commits only the test sources, not the closed lib.

## Milestone 3 (2026-06-12): the backend is written and compiles into ggml ✅

`experimental/ggml-rknpu/ggml-rknpu.cpp` — the actual `ggml_backend_rknpu`, a BLAS-style CPU-assist backend: host (CPU) buffers, claims only `GGML_OP_MUL_MAT`, offloads it to the NPU via `rknn_matmul_api`. Implements the full ggml backend interface (backend/device/reg vtables, `supports_op`, `graph_compute`) + header + `CMakeLists.txt`, wired into ggml's build (`GGML_RKNPU` option, `ggml_add_backend(RKNPU)`, registration in `ggml-backend-reg.cpp`). `INTEGRATION.md` has the drop-in steps for any llama.cpp checkout.

Built against current llama.cpp on the board:
```
-- Including RKNPU backend
[ 6%] Building CXX object ggml/src/ggml-rknpu/.../ggml-rknpu.cpp.o
[ 8%] Linking CXX shared library bin/libggml-rknpu.so
[ 8%] Built target ggml-rknpu
```
Clean compile + link, no errors. The backend is a real, registered ggml device.

**MUL_MAT mapping** (v0): ggml `dst = src1 · src0ᵀ` → rknn `C[M,N] = A[M,K] · B[K,N]` with `A=src1` (M=ne11, K=ne10), `B=src0ᵀ` (K,N), `C→dst`. `supports_op` claims `MUL_MAT` only for FP16 weights × F32 activations, 2D, contiguous, `K%32==0 && N%16==0` (RK3588 fp16 alignment); the scheduler keeps everything else on CPU. Build deps: `gcc/g++/make/cmake` + `librknnrt.so` on the board.

## Milestone 4 (2026-06-12): MUL_MAT runs on the NPU inside ggml, correctly ✅

`experimental/ggml-rknpu/test_rknpu_mulmat.cpp` builds a ggml graph with one `MUL_MAT` (fp16 weight `[K=32,N=16]` × f32 activation `[K=32,M=4]`), allocates host tensors, and runs it via `ggml_backend_graph_compute(rknpu_backend, gf)`:
```
rknpu supports this MUL_MAT? 1
graph_compute status = 0
c[0..4] = 32.0 32.0 32.0 32.0   (expect 32)
NPU MUL_MAT in ggml: CORRECT
```
So the backend is validated **end-to-end through ggml's own framework**: `supports_op` claims it → the graph executes on the RKNPU backend → the op is offloaded to the NPU via `rknn_matmul_api` → result is numerically correct. **`ggml_backend_rknpu` is a working v0.**

Note on `test-backend-ops -b RKNPU -o MUL_MAT`: it reports `Backend RKNPU: OK` but every one of its generated cases printed `not supported [RKNPU]` and ran on CPU — they're all batched (`bs=[8,3]`) GEMV / f32×f32, none matching the v0 `supports_op` (fp16 weight × f32, 2D, aligned). That's correct gating (no wrong results, no crashes), not NPU execution — hence the targeted test above. Broadening `supports_op` (batching, GEMV, padding, quant) is the next work.

**Build speed:** `GGML_CCACHE=ON` (default) + `ccache` installed → incremental rebuilds of the backend are cached/fast.

## Milestone 5 (2026-06-12): generalized — padding, batching, F16/F32 ✅

Lifted three of the four v0 constraints (`experimental/ggml-rknpu/ggml-rknpu.cpp`):
- **Arbitrary K/N** — zero-pad to `Kp=align(K,32)`, `Np=align(N,16)` (padding K with zeros leaves the dot-product unchanged; extra N-columns are ignored on copy-out). M is unconstrained.
- **Batched / broadcast** — loop over `(i2,i3)` planes with ggml's broadcast (`r2=ne12/ne02`, `r3=ne13/ne03`), one NPU matmul per plane, reusing the rknn ctx.
- **F16 *or* F32** weights and activations — converted to fp16 for the NPU.

Validated with `test-backend-ops -b RKNPU -o MUL_MAT`:
```
total MUL_MAT cases:                      1409
ran on NPU (compared vs CPU): 181  -> all OK
gated to CPU (not supported): 1228
```
**181 cases now execute on the NPU and match the CPU reference** (was 0 in v0). The 1228 still on CPU are: quantized weights (q4_0/q8_0/…), permuted/non-contiguous (`per=[0,2,1,3]`), and some batched cases — all correctly gated. Incremental rebuild after editing the backend: **~5 s** (ccache + make).

### How to go beyond v1 (the remaining steps)

1. **Quantized weights (INT4/INT8) — the big LLM win, next.** Most real weights are `q4_0/q4_K/q8_0`. Two sub-routes:
   - *Dequant→fp16* (easy, low value): `ggml_get_type_traits(type)->to_float` the block-quant weight to fp16, feed the existing fp16 path. Works for any quant, but loses the NPU's INT throughput and the memory-bandwidth win.
   - *Native INT4/INT8* (`RKNN_FLOAT16_MM_INT4_TO_FLOAT32` / `INT8_MM_INT8`): repack ggml quant blocks → RKNN native layout (`rknn_B_normal_layout_to_native_layout`, C2 packing, N→64B for INT4) + per-group scales (`B_quant_type=2`, `group_size`). This is the real path; the byte-exact native layout is the hard, under-documented part.
2. **Permuted / non-contiguous src** — handle `nb`-strided access (or insist the scheduler inserts a CONT) so attention's permuted matmuls qualify.
3. **Perf: cache the rknn ctx + native-relayout'd weight per src0** (`B_layout=1`, relayout once at first use, keyed by the weight tensor). Today every call re-creates the ctx and re-transposes B on the CPU — fine for correctness, fatal for speed. **This must land before any benchmark is meaningful.**
4. **GEMV-vs-GEMM benchmark** (after #3) — the decisive question: does batch-1 decode (`m=1`-ish GEMV) actually beat the CPU, or only prefill (large-M GEMM)? Determines whether this backend helps decode, prefill-only, or neither.

## Milestone 6 (2026-06-12): quantized weights run on the NPU ✅

`supports_op` now accepts any block-quantized `src0` that has a `to_float` (q4_0/q8_0/q4_K/…); `mul_mat` dequantizes each weight row (`ggml_get_type_traits(type)->to_float`) to fp32→fp16 and feeds the existing NPU path. `test-backend-ops -b RKNPU -o MUL_MAT`:
```
ran on NPU (vs CPU): 631  -> all OK   (was 181; now includes q4_0 & friends)
gated to CPU:        778  (permuted/non-contiguous, some k_v variants)
```
So real LLM weights (4-bit/8-bit) now execute on the NPU and match the CPU reference. Caveat: this is **dequant→fp16** — correct and broad coverage, but it throws away the INT throughput and the memory-bandwidth win (weights still read as 4-bit but expand to fp16 on the host before the NPU). Native INT4/INT8 (`RKNN_*_INT4/INT8`) is the throughput follow-on.

## Milestone 7 (2026-06-12): benchmark — the GEMV-vs-GEMM verdict ✅

Steady-state NPU matmul, FP16, weight pre-loaded (`experimental/ggml-rknpu/rknpu_bench.c`):

| Workload | shape | NPU throughput |
|---|---|---|
| **decode** GEMV (proj) | M=1, K=2048, N=2048 | **8.1 GFLOP/s** (1.04 ms/call) |
| decode GEMV (ffn up) | M=1, N=5504 | 9.0 GFLOP/s |
| decode GEMV (lm_head) | M=1, N=32000 | 10.9 GFLOP/s |
| **prefill** GEMM | M=256, K=2048, N=2048 | **442 GFLOP/s** |
| prefill GEMM | M=512 | **548 GFLOP/s** |

**~60× gap between prefill (GEMM) and decode (GEMV).** The conv/MAC array is starved at batch-1 (decode is a memory-bound matrix-vector product), but near-peak for large-M GEMM (prefill processes the whole prompt at once). This empirically reproduces the wall that [marty1885](https://clehaxze.tw) and Tomeu Vizoso describe.

**Verdict:** an RKNPU ggml backend is **worthwhile for prefill** (offload prompt processing → faster time-to-first-token) and **not for decode** (~8 GFLOP/s loses to a multi-core A76 CPU; keep decode on CPU). The natural design is a **hybrid `offload_op` policy**: route large-M MUL_MAT (prefill) to the NPU, leave M≈1 GEMV (decode) on the CPU.

### Perf note (Step 3, weight cache)
A cross-call weight cache keyed by `src0->data` was tried and reverted — it caused 316 `test-backend-ops` failures because ggml reuses leaf/compute buffers across tensors (stale `B` returned for a different weight at the same address). The dequant+transpose of `B` is the per-call integration overhead; a *safe* per-weight cache must hang off the tensor/buffer (an `extra`/buffer hook with a free path), not a raw pointer map. The benchmark above sidesteps this by pre-loading the weight, so it measures the true steady-state matmul cost.

## Next steps (worklist)

- [x] **Memory layer** validated on hardware (Milestone 1, raw DRM `MEM_*`).
- [x] **Matmul compute** validated on hardware (Milestone 2, FP16 via `rknn_matmul_api`).
- [ ] **ggml backend skeleton** — implement `ggml_backend_i` + `ggml_backend_buffer_type_i` (buffers via the Milestone-1 ioctls *or* `rknn_create_mem`) and `GGML_OP_MUL_MAT` via `rknn_matmul_api` (Milestone 2). Register a `ggml_backend_rknpu` device. Needs a ggml/llama.cpp checkout to compile against.
- [ ] **FP16×INT4 weight-quant matmul** (`RKNN_FLOAT16_MM_INT4_TO_FLOAT32`) + the native weight relayout (`rknn_B_normal_layout_to_native_layout`, inner pack C2=16 INT8 / 8 FP16, N→64B align for INT4) — the LLM-relevant path.
- [ ] **Benchmark GEMV (batch-1 decode) vs GEMM (prefill)** on-NPU vs CPU — this is the practicality question marty1885 hit; decides whether the backend helps decode, prefill-only, or neither.
- [ ] **(route 2, no closed lib)** `RKNPU_SUBMIT` smoke test → emit matmul regcmd ourselves (needs the undocumented opcode table + `RKNPU_OFFSET_PC_*`; reuses the Milestone-1 memory layer).

## Sources

- rknpu DRM driver + uapi: https://github.com/rockchip-linux/kernel/tree/develop-6.1/drivers/rknpu
- Tomeu Vizoso RK3588 NPU RE / mainline `rocket` driver + Mesa Teflon: https://blog.tomeuvizoso.net , https://docs.kernel.org/accel/rocket/index.html
- Raw-DRM RE PoC: https://github.com/mtx512/rk3588-npu
- Prior ggml RKNPU2 backend (via rknn_matmul_api) + verdict: https://github.com/marty1885/llama.cpp/tree/rknpu2 , https://clehaxze.tw
- `rknn_matmul_api.h`: https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h
