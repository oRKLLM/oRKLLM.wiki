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

## Next steps (worklist)

1. **`RKNPU_SUBMIT` smoke test** — build a trivial `rknpu_task` + a minimal regcmd buffer and submit it, to confirm the job path + completion/fence works end-to-end (even a no-op/identity task). Needs a couple of `RKNPU_OFFSET_PC_*` values — from the BSP `rknpu_job.c` / mtx512's RE.
2. **ggml backend skeleton** — implement `ggml_backend_i` + `ggml_backend_buffer_type_i` wrapping the validated MEM_* ioctls; register a `ggml_backend_rknpu` device.
3. **First real op: INT8 matmul** — via the conv mapping (`Mx1xK` × `1x1xNxK`). Decide route: drive `rknn_matmul_api` first (faster to a working GEMM, validates numerics) vs. raw regcmd (no closed-lib dep, but undocumented). Start with `rknn_matmul_api` for numeric ground-truth, then attempt regcmd.
4. **Weight relayout** to native `NC1HWC2` (the `rknn_B_normal_layout_to_native_layout` transform; inner pack C2=16 INT8 / 8 FP16).

## Sources

- rknpu DRM driver + uapi: https://github.com/rockchip-linux/kernel/tree/develop-6.1/drivers/rknpu
- Tomeu Vizoso RK3588 NPU RE / mainline `rocket` driver + Mesa Teflon: https://blog.tomeuvizoso.net , https://docs.kernel.org/accel/rocket/index.html
- Raw-DRM RE PoC: https://github.com/mtx512/rk3588-npu
- Prior ggml RKNPU2 backend (via rknn_matmul_api) + verdict: https://github.com/marty1885/llama.cpp/tree/rknpu2 , https://clehaxze.tw
- `rknn_matmul_api.h`: https://github.com/airockchip/rknn-toolkit2/blob/master/rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h
