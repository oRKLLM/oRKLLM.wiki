# TurboQuant KV-Cache on RK3588 — GPU Placement Failure (2026-06-18)

**Verdict:** On an RK3588, selecting **TurboQuant** for the in-context KV V-cache (`kv_type_v = turbo3`) on a hybrid-MoE GGUF model did **not** put the turbo compression on the Mali GPU. The turbo V-cache was allocated in a **CPU buffer**, the GPU stayed idle, decode fell off the NPU onto the CPU (~2.1 tok/s, single reading), and a follow-up turn **hard-wedged the board** (required a power-cycle). oRKLLM's wiring was confirmed correct — this is a **runtime/backend placement** problem, not an oRKLLM bug. Default KV stays **f16**; turbo is selectable but **not recommended** until the runtime places the turbo V-cache on the GPU.

> ⚠️ These are **single-session observations**, not a standardized benchmark run (see [ork-driver → Benchmark Standards & Methodology](https://github.com/oRKLLM/ork-driver/wiki/Benchmark-Standards-and-Methodology)). The `2.1 tok/s` figure is a single user-reported reading; treat it as directional, not a measured rate.

---

## Setup

| | |
|---|---|
| **Board** | RK3588 (`khazad-dum`, `10.3.0.236`), 31.8 GB RAM, Mali-G610 |
| **Model** | `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf` — `arch=qwen35moe`, `isRecurrentArch=false`. **Hybrid / SWA attention**: only 10 of 40 layers carry a full KV cache (layers 3,7,11,…39 `dev=CPU`; the rest report `filtered`) |
| **oRKLLM** | `alpha.130` — turbo UI + split prefix cache (commits `8d57bee`, `2e49f9b`) |
| **Config under test** | per-model **KV Cache Compression = turbo3** |
| **Runtimes** | `b9700-ork` (libllama `0.0.9194`, ggml `0.12.0`) → then `b9704-ork` (libllama `0.0.9690`, ggml `0.15.1`, ork-driver `ea5e400`) |

### Exact knobs (for reproduction)

The per-model `kv_cache_quant='turbo3'` setting is mapped in `pool.js` (gguf branch) to:

```
kv_type_v   = turbo3        # GGML_TYPE_TURBO3_0 (43)
kv_type_k   = q8_0          # asymmetric policy: never lead with turbo K
vk_mode     = turboquant    # ggml_vk_set_mode(TURBOQUANT) before model load
n_gpu_layers= 0             # weights/layers stay off Vulkan (intended: on the NPU)
use_mmap    = false
```

The worker keeps the **Vulkan backend enabled** (does *not* set `GGML_DISABLE_VULKAN`) because turbo was requested. oRKLLM sets **no `ORK_*` env**, so ggml-ork runs its default hybrid offload (FFN/attn matmuls → NPU via W8A8). Intended behaviour: `vk_mode=turboquant` scopes Vulkan to **only** the KV/turbo ops while model layers stay on the NPU.

---

## Observations

### Baseline — f16 KV (same model, b9700)

- Decode ran on the **NPU** (dashboard NPU gauge + DDR-bandwidth active; `/sys/.../dmc/load` spiking 38–57%). GPU idle (Vulkan disabled by design for non-turbo loads).
- Worker RSS ≈ **21.4 GB** at load; total RAM climbed **21.9 → 28.2 GB (~89%)** across two turns as the f16 KV cache filled. Output coherent.
- This is the working path and the reference point.

### Turbo3 run #1 — b9700-ork

Init log confirms turbo **was** allocated correctly:

```
llama_kv_cache: ... K (q8_0): 21.25 MiB, V (turbo3): 7.81 MiB
sched_reserve: Flash Attention was auto, set to enabled
```

But the cache landed on the **CPU**, not the GPU:

```
llama_kv_cache: layer 3: dev = CPU      (and 7,11,...,39; the rest "filtered")
llama_kv_cache: CPU KV buffer size = 29.06 MiB
sched_reserve: Vulkan_Host compute buffer size = 80.02 MiB
```

- **GPU devfreq load = 0%** for the entire decode (`/sys/class/devfreq/*gpu*/load`).
- Decode **~2.1 tok/s** (single user reading) — *slower* than the f16 NPU path.
- **Turn 2 → client "network error."** The request logged as `[Cache] MISS` with no completion following — i.e. the CPU-bound decode on the longer turn-2 context outran the client/proxy timeout. Not a crash at this point; the worker stayed alive (~22.9 GB RSS).

### Turbo run #2 — b9704-ork (after Settings → sync + Unload/Load)

Telemetry (sampling NPU/GPU/DMC/RAM + the worker's mapped `libggml-vulkan` version every 3 s) captured the reload:

- Worker recycled (RSS → 0), new worker re-forked and **mapped the new libs** (`libggml-vulkan.so.0.15.1`), model back at **~22 GB**, decode running (DMC 30–40%).
- **GPU still 0%.**
- The board then went **unreachable** — SSH connect-timeout across 3 patient attempts (a hard wedge / CPU saturation, distinct from the earlier Dropbear `255` rate-limit drops). Recovered by **power-cycling the Rock 5B smart plug** via Home Assistant; the board booted clean (~20 s to SSH, service `active`, no stale lock this time).

> **Caveat:** SSH died before the b9704 run's `K (q8_0)/V (...)` init line could be read, so that run's *exact* KV type is unconfirmed — but the symptom pattern (GPU 0%, CPU-bound, wedge) matches run #1.

---

## Analysis

**Confirmed correct (not the cause):**
- oRKLLM param wiring — `kv_type_v=turbo3`, `kv_type_k=q8_0`, flash-attn enabled, all present in the init log.
- Recurrent-arch gating — `isRecurrentArch=false`, so the prefix cache is *not* auto-disabled (correctly).
- Prefix-cache restore — turn 2 was a `[Cache] MISS`, so no KV-state reload was involved in the failure.

**Root cause (hypothesis):** the turbo V-cache is allocated on a **CPU buffer** rather than the Vulkan backend, so the WHT/turbo compression is not GPU-accelerated (GPU idle). And with `vk_mode=turboquant` + `n_gpu_layers=0`, **enabling the Vulkan backend appears to displace the ggml-ork NPU decode offload** — the f16 baseline decoded on the NPU, but turbo decoded CPU-bound. Net effect: turbo **gave up the NPU decode and did not gain the GPU**, the worst of both, ending in a CPU-saturation wedge. This matches the long-standing concern that "the GPU splitting tensors slows the NPU."

**Secondary:** the model is hybrid/SWA (10 of 40 layers with a full KV cache). Noted as a possible interacting factor, not established as causal.

---

## Open questions / next steps

1. **Why does the turbo V-cache land on a CPU buffer?** Does `ggml_vk_set_mode(TURBOQUANT)` require `n_gpu_layers > 0` to give Vulkan a device buffer the KV cache can attach to? With `n_gpu_layers=0` the scheduler may have no Vulkan-resident anchor for the KV tensors.
2. **Does enabling Vulkan inherently displace the ggml-ork NPU decode offload**, independent of `vk_mode`? (The f16-vs-turbo NPU/CPU swing suggests yes.)
3. **Try `n_gpu_layers > 0` with turbo** to see whether the turbo KV then lands on the GPU — accepting that some layers move onto Vulkan, which risks the recurrent/multi-turn corruption and the NPU↔GPU tensor-split slowdown documented elsewhere.
4. **Reproduce on a dense (non-hybrid/SWA) model** to isolate the SWA factor.
5. Capture the b9704 init `K/V` line + a `ggml` backend-buffer dump (`ORK_BUFPROBE`/Vulkan device-buffer report) on a controlled, abortable run so the board can't wedge mid-decode.

---

## Status

- **TurboQuant KV-on-GPU is not functional** on RK3588 for this hybrid-MoE 35B on either `b9700-ork` or `b9704-ork`: it reverts to CPU decode and can hard-wedge the board.
- oRKLLM defaults remain **f16 KV**; the turbo option is selectable in the per-model KV Cache Compression control but **not recommended** until the runtime places the turbo V-cache on the GPU.
- Operational note: this session's power-cycle motivated the **stale node-sqlite3-wasm lock self-heal** (`db.js` `clearStaleWasmLock` + a `debian/orkllm.service` `ExecStartPre` net), shipped in `alpha.131`, so a hard power-cut no longer crash-loops the service on the next boot.
