# Serving Prefill Gap — oRKLLM vs the same addon call (2026-09-01)

**Verdict: partially solved — two causes fixed, one partial cause found, ~2.6× still unexplained.**

Served prefill went **25.5 → 78.3 tok/s (3.1×)** across this investigation, from two fixes: an
unconditional `llama_context_params.embeddings`, and a big-core classification that pinned inference
workers to half the big cluster. A warm 519-token prefill now measures **~251 tok/s** driving the addon
from a plain `node` process on the same four cores and **~71–80 tok/s** through the running service, so
roughly **3.2× remains**. Every environment-level hypothesis has been excluded by measurement; what is
fork+IPC topology has since been excluded too. What remains is a per-chain difference inside ggml-ork
that black-box probing from oRKLLM cannot see — see "Where it actually still is" below.

Board: Radxa ROCK 5B (RK3588, 32 GB), kernel `6.1.115-vendor-rk35xx-fence #59`.
Model: `Qwen3-1.7B-UD-Q4_K_XL.gguf` → int4 `.orkpack` (196 weights, 923.8 MiB, 2.24–2.35 GiB resident).
Runtimes: measured across `b10701-ork`, `b10729-ork`, `b10739-ork` — the ratio is the same on all three.

## One real fix came out of it

`llama_context_params.embeddings` was set unconditionally in
`src/addon/orkllm_llama_napi.cpp:InitModel`. In that mode the graph produces output for **every**
position rather than only the one the batch flags, so the `lm_head` projection (2048 × 151936) runs once
per prompt token. Every chat completion paid it. Ordering-controlled probe, same process/model/pack,
varying only that flag:

```
emb=1 outs=512  (what we built)          13088.1 ms    39.12 tok/s
emb=0 outs=512                            3845.4 ms   133.15 tok/s
emb=0 outs=1    (generation needs only)   3688.7 ms   138.80 tok/s
emb=1 outs=512  (repeat, ordering check) 12656.8 ms    40.45 tok/s
```

The repeat lands on the opener, so it is the flag and not first-touch cost. Only `infer_mode: 1`
(last hidden layer, Eagle-3) needs it; `/v1/embeddings` is a mock that never reaches the addon. Now a load
option defaulting false, resolved from the model's `speculative_mode` and part of the slot-reuse key
(`oRKLLM@d41e3e0`). Served prefill went 25.5 → 68.9 tok/s on `b10701-ork`.

That accounted for ~2.7× of the gap.

## Second fix: inference workers were pinned to half the big cluster

`perf_governor.js:detectCoreSets()` classified a core as big when `cpu_capacity === max`. RK3588's four
A76s sit in **two clusters at slightly different clocks**, so exact equality selected only the top tier:

```
cpu0-3  405   A55 @ 1.80 GHz
cpu4-5  1003  A76 @ 2.304 GHz   <- classified as little
cpu6-7  1024  A76 @ 2.352 GHz   <- the only "big" cores
```

Every worker therefore ran on **2 cores while asking for 4 threads** (`n_threads_batch = 4`). Measured on
a 512-token prefill, same pack, warm, same shape:

```
pinned 6,7   (what it chose)     176.3 / 176.9 tok/s
pinned 4-7   (the real cluster)  251.6 / 250.9 tok/s
unrestricted 0-7                 237.8 / 237.0 tok/s
```

1.42x lost to the mis-pin — and note `4-7` beats unrestricted, so the pinning idea was sound and only the
classification was wrong. `splitCoreSets()` now splits on the largest **relative** capacity gap
(405 -> 1003 is 2.48x; 1003 -> 1024 is 1.02x), with a `MIN_TIER_RATIO` floor so a same-cluster clock skew
is not mistaken for a boundary and a uniform SoC still no-ops (`oRKLLM@73650ab`, 6 unit tests). Deployed
in `alpha.52`: the worker's affinity went `6,7` -> `4-7` and served prefill went 57.0 -> 78.3 tok/s.

The asymmetry itself may be a kernel/DTB problem rather than silicon binning — both big-cluster OPP tables
are described identically in the device tree (2304/2352/**2400** MHz) yet neither cluster reaches 2400 and
they are capped differently. Filed as `ork-driver#6`; not blocking, since the gap-based split is correct
either way.

The remaining ~3.2x is what the rest of this page is about.

## Exclusion table

All rows: same pack, same runtime, warm, 512/519-token prefill.

| Hypothesis | Result | Verdict |
|---|---|---|
| Context params (`n_ctx`, `offload_kqv`, `n_rs_seq`, `n_outputs_max`) | oRKLLM's exact shape was the **fastest** config measured, 241.9 tok/s; ctx512 233.4, kqv=0 233.2, rs=1 230.8 | excluded |
| Runtime version | in-process 138.8 (`b10701`) → 237.3 (`b10729`) → 239.7 (`b10739`); serving stayed 62 → 62 → 57 | excluded |
| Stub vs source GGUF | loading the extracted `.orkpack.gguf` with the worker's env: **236.0** vs 241.9 on the plain GGUF | excluded |
| `ORK_EVICT_SRC=1` (worker sets it) | 238.0 with, 237.5 without | excluded |
| Decode on a fresh thread (`Run()` spawns one per request) | fresh 223.8 / 223.7 vs creating-thread 233.9, control 234.4 | ~4%, not the cause |
| Node hosting (V8/libuv in-process) | node + shipped addon, warm: **237.3 / 237.0** | excluded |
| Model reload per request | 1 × `Slot 0: loaded`, 0 unloads, 1 × `full model resident` across a 7-request run | excluded |
| ~~CPU contention with the service~~ | **WAS A REAL CAUSE — see the affinity fix above.** The original test (llama-bench 261.3 with the service running vs 253.2 stopped) was valid only for an *external* process, which runs unrestricted. It said nothing about the confined worker, pinned to 2 cores. | **corrected** |
| CPU affinity of the worker | worker had `6,7`; a probe pinned there gives 176.3 vs 251.6 on `4-7` | **cause, fixed** |
| Scheduler priority (`nice -19`, what the worker runs at) | 251.4 / 250.4 at `nice -19` vs 251.2 / 250.7 at `nice 0`, both on cores 4-7 | excluded |
| cgroup CPU limits | service cgroup has no `cpu.max` / `cpu.weight` / `cpuset` controller; `cpu.pressure` 0.00 | excluded |
| `fork()` + IPC topology | forked child driven over IPC: 250.9 / 250.4 vs 251.4 standalone | excluded |
| `silent:true` piped stdio (what `pool.js` uses, so the Logs page can capture libllama's stderr) | 251.5 / 251.4 piped+drained vs 251.3 inherited; child emitted ~0 lines | excluded |
| Addon binary (probe used an out-of-tree build) | shipped `.deb` addon via `ADDON=`: 250.7 / 251.4. Later bind-mounted the instrumented build OVER the installed one, so the served path ran the probe's binary — still slow | excluded |
| `n_ctx` (worker resolves `ctx_window: 32768`, probe used 4096) | 252.1 at 32768 vs 250.0 at 4096 | excluded |
| Run options (`routes.js` samplers, `messages` for chat templating) | baseline 249.7; no change | excluded |
| `orkd` daemon vs direct lib | both report `direct in-process lib (single-stream)`; no `orkd` process running | excluded |
| Op routing / kernel selection | `ORK_VERBOSE` diff: both paths run `mul_mat_i8`, zero `mul_mat_i4`, zero declines | excluded |
| M=511 vs M=512 boundary | C++ probe: 245.6 at 511, 245.5 at 512 | excluded |
| Sub-`ORK_MINM` chunk remainder | probe 251 (511 tok, one chunk) -> 201 (528 tok = 512+16) | **partial cause, ~20%** |
| Shape re-warm (see below) | six **identical** 519-token requests: 42.6, 55.1, 60.4, 56.4, 61.5, 57.0 — no convergence | excluded |
| Batch construction in `Run()` | `batch_build=0.02 ms` vs `llama_decode=2153 ms` | excluded |

Reference points on the same pack: `llama-bench` `pp512` = **236.1 ± 0.3** (ORK only), and prefill is flat
from 128 tokens up (`pp64` 188.7, `pp128` 244.5, `pp256` 253.2, `pp512` 234.5) so prompt length is not a
factor in the plateau.

## Two methodology errors worth inheriting

**1. Prompt length varied across measurements.** `prefill-scale.sh` measured 43/77/145/281/553 tokens and
reported a flat ~16 ms/token, which I read as "constant per-token cost, no fixed overhead". But NPU prefill
warm-up is **shape-dependent** — `ork_bench` states it outright:

> run a warmup decode at the EXACT prefill shape (full `nt` tokens) BEFORE timing … they are
> SHAPE-DEPENDENT: a smaller-M warmup loaded the weights but left the M=nt prefill paying a schedule
> re-warm.

So every point in that series was a first touch at a fresh M. Measured directly at 9 tokens: run 1 = 3.42
tok/s, runs 2–6 = 22.4–23.3 tok/s — a **6.8× warm-up effect**. Any prefill number taken at a
not-previously-seen shape is understated. (Re-measuring at a single repeated shape did not close the 4×,
so this corrected the method without changing the verdict.)

**2. A cold decode nearly became a false 2×.** The first node measurement was 120 tok/s and I almost
attributed it to node hosting. It was the graph-alloc/first-touch decode — the bare C++ probe's own warm-up
was 4267.3 ms / 119.98 tok/s, essentially the same number. With a warm-up added, node reaches 237.3. **The
first decode after context creation costs ~2× the steady-state one** and must be discarded.

## Method

Four probes, all `dlopen`ing the runtime's own `libllama.so` so they measure the same code the service does.
Each varies exactly one thing and repeats the first configuration last as an ordering control.

- `ctxprobe.cpp` — context-param matrix
- `thrprobe.cpp` — decode on the creating thread vs a freshly spawned one
- `pfdrv.js` — drives the **shipped addon** from plain node with `pool.js`'s resolved options; three runs so
  runs 2–3 are steady state
- `samem.js` — six identical requests through the HTTP API, to separate shape re-warm from steady state

Instrumentation added under `ORKLLM_PREFILL_DEBUG=1` (not committed): `[PF-CPAR]` dumps the context params
as actually built, `[PF-DECODE]` times batch-build and `llama_decode` separately and names pid/tid. That is
how the params were confirmed identical rather than assumed:

```
[PF-CPAR] n_ctx=4096 n_batch=512 n_ubatch=512 n_outputs_max=1 offload_kqv=1 flash=-1
          type_k=1 type_v=1 n_rs_seq=16 n_threads=4 n_threads_batch=4 emb=0 ngl=999
[PF-DECODE] chunk n_tokens=511 n_past=0 batch_build=0.02 ms llama_decode=2153 ms = 4.21 ms/token
```

Timing boundary, checked in source rather than assumed: `t0` in `Run()` sits **after** tokenization and
after `clearCtxMemory()`, `t1` immediately after the last decode. So `perf.prefill_time_ms` covers batch
construction plus `llama_decode` only — the same span the probes time.

## What is left

~3.2x: **~251 tok/s** in-process on cores 4-7 versus **~76-80 tok/s** served, after both fixes.

### The decisive measurement: the slow path burns MORE CPU

Bind-mounting the instrumented addon over the installed one put `[PF-DECODE]` inside the real serving
path — proving the addon binary is not a variable, and giving a like-for-like decode timing:

```
             tok/s   llama_decode        cores busy (peak)
probe         250      2032 ms  (511 tok)      1.18
worker         76      6386 ms  (512 tok)      1.97
```

Both at `n_past=0`, both `batch_build` ~0.03 ms, so the whole difference is inside `llama_decode`.

**The served path uses ~1.7x the CPU to run the same call 3.1x slower.** That excludes the entire class of
starvation explanations — cores, threads, priority, cgroup — which is most of what had been tested. The
shape instead suggests work that belongs on the NPU is falling back to the CPU in the served path only:
the probe at 1.18 cores is largely *waiting* on the NPU, which is where the matmuls should be.

Every environment-level hypothesis is now exhausted — the probe has been matched to the worker on context
params, runtime, model file, env vars, decode thread, host process, core set and scheduler priority, and
still runs 3.2x faster. The one remaining structural difference is process topology: `pool.js` `fork()`s
`src/worker.js` from the Fastify parent and drives it over IPC, where `pfdrv.js` is a fresh `node` process
calling the addon directly. Worth checking whether the fork inherits state a fresh process does not —
allocator arenas, `ulimit`, cgroup `AllowedCPUs`, inherited signal masks — and whether the IPC round trip
or anything in the parent perturbs the decode.

### A partial cause: the sub-`ORK_MINM` remainder chunk

The addon chunks prefill at 512. A 519-token prompt becomes 512 + **7**, and 7 is below `ORK_MINM = 32`,
so the remainder cannot use the NPU's amortised path — `ORK_VERBOSE` shows 551 separate `i8 chain: M=7`
entries where a single-chunk prompt shows only clean `M=511` chains. Reproduced in the probe by varying
only the prompt length:

```
511 tok (one chunk)      251 tok/s
528 tok (512 + 16)       201 tok/s     <- ~20% for the remainder
579 tok (512 + 67)       203 tok/s
```

Real, worth fixing, and **not the main cause**: a probe doing the same chunked work still runs 201 against
the served path's 76.

### Where it actually still is

The `[PF-DECODE]` instrumentation, running inside the served path via the bind mount, times the **512-token
chunk alone** at 6386 ms where the probe's equivalent is ~2030 ms — before any remainder is involved. So
~2.6x remains after every environment-level factor is excluded and after accounting for the chunk tail.

This is where black-box bisection from oRKLLM's side runs out. The two processes issue the same kernels
with the same shapes on the same cores against the same pack, and one is 2.6x slower per chain. The next
step is instrumentation *inside* ggml-ork — per-chain timing for the same `i8 chain: M=512`, compared
between the two processes — rather than more probing from outside.

**Lesson from the affinity find.** Every hypothesis excluded above was excluded by varying it *in a probe*.
Affinity was missed for a long time precisely because it is not visible in the env, the context params, or
anything the process can see about itself without asking — and the one test that appeared to rule out
contention measured an unrestricted external process, not the confined worker. When comparing a service
against a probe, enumerate what the OS is doing *to* the process, not only what the process is doing.

## Related

- [Large-Model Streaming & `.orkpack` Conversion](Large-Model-Streaming-and-orkpack-Conversion)
- [NPU Inference Optimization](NPU-Inference-Optimization)
- Upstream fixes found along the way: `llama.cpp-rockchip#4` (`--pack-bits` set the pack signature but not
  its tier), `ork-driver#4` (`ork_ppl` scored max-entropy for int8 packs — fusion-aware preload was loading
  per-tensor geometry under the fused cache key), `ork-driver#3` (`rknpu_job_next` UAF, fix on a branch).
