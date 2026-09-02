# Large-Model Streaming & `.orkpack` Conversion

How oRKLLM runs GGUF models **larger than the NPU's 4 GiB address window** on the open stack (ork-driver → ggml-ork → llama.cpp), and how the `.orkpack` conversion cache makes loading fast. The driver-level mechanics live in the **[ork-driver wiki → Layer-Streaming and `.orkpack` Persist](https://github.com/oRKLLM/ork-driver/wiki/Exp-2026-06-25-Layer-Streaming-and-Persist)**; this page covers the **oRKLLM/ggml-ork** integration and the **user-facing conversion flow**.

## The constraint (one sentence)

The RK3588 NPU's IOMMU (`rk_iommu`, 32-bit) can map only **~4 GiB at once** — a hardware limit, proven with `tools/dma_probe.c` (fails at exactly 4.23 GB). So a 13.5 GB int4 27B or 9 GB int8 9B **cannot be kept NPU-resident**; the NPU's slice of the weights must be **streamed** through the window, and `librkllmrt` does the same (model in CPU RAM, layers DMA'd through per step — which is why its decode is bandwidth-bound).

> The 4 GiB cap is the **NPU's** partition of the 32 GB UMA, not a model-size ceiling for the whole board — int4 weight bulk lives resident in CPU/GPU RAM with no IOVA cap. See [Fit-by-partition memory model](#fit-by-partition-memory-model-uma) below; streaming is the fallback for what genuinely overflows the partition budget, and (per the [corrected economics](#streaming-economics--corrected-2026-06-26)) it is bandwidth-walled only at decode.

## How ggml-ork handles it

The ggml-ork `wcache` is a **byte-budgeted LRU** (`ORK_WCACHE_BUDGET_MB`, default 3072 — under 4 GiB with headroom for activations). When packing a weight would exceed budget, it evicts the least-recently-used weight (reclaiming its NPU IOVA). In one **prefill** pass each weight is packed once and reused for the whole token batch, so the DMA amortizes — the verify/prefill shape. **Decode (M=1) is not run on the streamed big model** (it would re-stream every layer per token); decode runs on a small resident draft. This is exactly the speculative-decode split: **streamed 27B verifier + resident 0.8B draft**.

## `.orkpack` — the conversion cache (GGUF → NPU-native)

Streaming alone still re-does dequant→quant→tile every time a layer cycles in. `.orkpack` caches the **pre-tiled int8 weight bytes** (plus per-column scales) so a re-pack becomes a plain DMA copy:

- **Self-populating.** `ORK_PERSIST=<path>`: if the file exists it's mmap'd and weights load straight into DMA (no dequant/quant/tile); if not, the run builds it (one slow pass) and atomically renames `.tmp`→`.orkpack`.
- **Format.** Magic `ORKPK01`, a tensor-name-keyed index (`name → K,N,dtype,offset,size,bscale`) + blobs + footer. Each weight's `(K,N,dtype)` is **re-checked on load**, so a stale file can never feed wrong weights.
- **It is effectively a model conversion** — int8/int4 in the NPU's tiled layout, a different artifact from the GGUF (the open-stack analog of `.rkllm`). Once built, loading skips the GGUF dequant *and* the tiling.
- **Measured:** a forced-streaming 1.7B reloads from `.orkpack` **5.2× faster** (160 s convert → 31 s reload) with byte-identical output.

Conventionally the cache lives next to the model: `<model>.gguf` → `<model>.orkpack` (+ a transient `<model>.orkpack.json` for in-progress state).

## `.orkpack` v2 — mixed int8 / int4-NF4 (2026-06-26)

`.orkpack` is now **per-tensor mixed-precision**, carrying each tensor's tier in the existing `dtype` index field (`1` = int8, `4` = int4) — so **v1 files still load unchanged**. The load path dispatches on `dtype`: int4 tiers were packed via `ork_mm_pack_i4a8` + `ork_w_dump_i4a8`, int8 via `ork_w_dump`. Validated on **Qwen3.5-0.8B-Q8**: an int8 pack of **108.3 MB** shrinks to **99.1 MB** with the FFN tiers dropped to int4, **output identical** on a deterministic prompt. (ggml-ork board branch `feature/mixed-orkpack-v2`.)

**Tier control** — three layered selectors, applied in this order:

- `ORK_ORKPACK_TIERMAP=<file>` — an explicit `name → tier` map (emitted by `gguf_tier_map --emit-map`). Overrides source-type, so an **fp16 source can inherit a `Q4_K_M`'s int4/int8 split** (use the GGUF only as an allocation oracle, never re-quant its bytes).
- `ORK_IMATRIX=<file>` — loads a **GGUF imatrix** → per-input-channel importance → routes int4 tiers through `ork_mm_pack_i4a8_im` (importance-weighted int4).
- **tier-from-source** (default) — `ggml_type → bits → tier`.

**Chain-persist completeness fix:** `ork_resolve_weight_i8` is now shared by the chain and non-chain paths, so a convert run captures **all** matmul weights (was **47 → 57** tensors on Qwen3.5-0.8B — the chained matmuls had been skipped by persist).

### PPL result (wikitext-2, Qwen3-1.7B)

| Config | PPL |
|---|---|
| Q4_K_M (native) | 10.92 |
| **fp16-values + Q4_K_M-allocation + imatrix + NF4** | **11.33** |
| all-int8 | 11.19 |
| double-quant | 12.48 |
| UD-Q4_K_XL | 17.91 |

The mixed path lands **within 0.41 PPL of native Q4_K_M at ~58 % storage**. This validates the thesis: **fp16 source + GGUF as allocation-oracle-only (never re-quant its bytes)** beats re-quantizing already-quantized bytes (double-quant) by a wide margin.

## `.orkpack` v2 — routed MoE experts (M1a, 2026-06-26)

The mixed `.orkpack` now captures **routed sparse-MoE `_exps` (`MUL_MAT_ID`) tensors**, not just the dense backbone. Previously a convert run persisted backbone + router + the dense shared expert but **zero** routed experts, so a streamed MoE re-did the dequant→quant→tile of every expert on every layer cycle. (ggml-ork board branch `feature/mixed-orkpack-v2`, commit `c89cf8654`; + ork-driver `6b0d568`.)

- Each routed expert is persisted under a **synthetic per-expert key `<name>#<e>`**. At convert, the path persists **all `n_expert` slices** via `ork_orkpack_tier` (int8/int4 per source type); at load it does `ork_mm_load_i8` / `ork_mm_load_i4a8` — a plain DMA copy, **no dequant + repack**.
- **Validated on LFM2.5-8B-A1B:** `2112` `_exps` entries (264 × 8) vs **0** before; reload-from-disk output is **bit-identical** to a CPU int8 reference.

> ★ **The IOVA reality this exposed.** Running the *real* experts on the NPU walks straight into the **4 GiB IOMMU cap**: an 8B MoE's int8 experts exceed 4 GiB, and the run hits `compute status -1` once **~1900 distinct experts** accumulate resident. So **resident-all-experts is impossible beyond a tiny model** — which is exactly *why* the MoE path must be streamed/partitioned rather than resident. This is the same 4 GiB-window story as the dense backbone (see [the constraint](#the-constraint-one-sentence) and [fit-by-partition](#fit-by-partition-memory-model-uma)): the runtime needs a **hot-expert cache for decode** + **tile-streaming for prefill**, not a flat resident set. ⚠️ **UPDATE (2026-08-19): the IOVA conclusion held, but the resolution differs — the experts moved to the CPU, not to a hot NPU cache.** NF4 experts computed with a batched NEON GEMM beat native ggml **1.59× at prefill**, and NPU-resident experts lose at decode **at any hit-rate** (3.86 vs ~5.7–7.5 t/s native), so the hot-cache sizing below is no longer the plan. See [`.orkpack` v3](#orkpack-v3--derived-path-one-scheme-per-model-type-and-the-gguf-recipe-that-matters-2026-08-19). The decode hot-cache sizing is worked out on the [NPU Parallelism page §7](NPU-Parallelism-and-Eagle3-Feasibility#7-phase-aware-multi-engine-scheduler-2026-06-26-rk3588).

## `.orkpack` v3 — derived path, one scheme per model type, and the GGUF recipe that matters (2026-08-19)

Three changes to how a pack is named, what goes in it, and — the big one — **how the source GGUF should be
quantized**. (Backend detail: fork `llama.cpp-rockchip` `diverged-history` `58f52c75f`, ork-driver `f968b56`.)

### The path is DERIVED — no env var
`ORK_PERSIST` is **removed and now aborts with guidance**. The `.orkpack` path is derived from the loaded
model as `<model-dir>/<model-basename>.orkpack`; if it is absent it is **built once** and reused. The fork's
loader publishes the resolved path internally, and the backend falls back to deriving it from the command line,
so *every* entry point (llama-cli/-bench/-server, `ork_bench`, `ork_ppl`) behaves the same with **zero
configuration**. `ORK_ORKPACK_PATH` remains as a **development override only** (e.g. pointing several GGUFs at
one pack). Practical consequence for the Models page: a converted model is simply `model.gguf` +
`model.orkpack` side by side — no bookkeeping.

### One model type ⇒ one pack scheme
For a routed-MoE model the expert tier is now **int4 with the NF4 codebook chosen by MODEL TYPE**, not by the
source tensor's bit-width. Previously NF4 was only selected for f16+ sources, so a pack built from an
already-quantized GGUF silently fell back to uniform int4 — which measures **1.4× slower in the M=1 kernel**
(90 vs 65 µs/expert) and is no more accurate. Re-quantizing NF4 from an already-Q4_K GGUF costs only **+0.6 %
PPL**, so the zero-config derived pack needs **no f16 source** to be good.

> ★ **This vindicates the IOVA conclusion on this page.** Resident-all-experts is impossible past a tiny MoE, so
> the shipped answer is **experts computed on the CPU** from NF4 pack bytes (batched NEON GEMM) with
> attention/dense int8 on the NPU: **prefill 36.9 vs 23.3 t/s native = 1.59×** on Qwen3.6-35B-A3B. Not a
> hot-expert NPU cache — the CPU *is* the expert engine, and the pack is what makes it fast.

### ★ The GGUF quantize recipe is the single biggest lever — bigger than any kernel work
Attention precision in the **source GGUF** trades prefill against decode, because the backend **declines any
sub-5-bit source** for the NPU (`sbits < 5.0` — re-quantizing q4→int8 is lossy double-quant). Below 5 bits the
NPU never sees attention at all and the prefill path is lost:

| attention precision in the GGUF | prefill t/s | decode t/s |
|---|---|---|
| f16 (16 b) | 38.4 | 5.26 |
| **q8_0 (8 b) — balanced optimum** | **36.9** | **6.59** |
| Q4_K (4.5 b — NPU declines it) | 26.8 | 7.42 |

Recommended conversion for a GDN-MoE (Qwen3.5+/3.6) model:

```
llama-quantize --tensor-type attn=q8_0 --tensor-type shexp=q8_0 <f16.gguf> <out.gguf> Q4_K_M
```

Moving attention f16 → q8_0 was worth **+25 % decode** at ~4 % prefill cost — a *file* property, no code.
Expert precision in the GGUF is irrelevant (experts come from the pack).

- ⬜ **Open candidate: add `--tensor-type ssm=q8_0`.** The Q4_K **`ssm_*` (GDN) projections** are the largest
  CPU-backend item at prefill — **1132 ms / 31 %, n=78 ≈ 4 projections × 18 GDN layers** — and they are declined
  purely for being sub-5-bit while the NPU sits at ~11.6 % utilisation. Verify the `ssm` pattern actually matches
  `ssm_in/ssm_out/ssm_beta/ssm_alpha` in the quantize log. A code-free speed probe that avoids the requantize is
  tracked on the [fork roadmap §4c](https://github.com/oRKLLM/llama.cpp-rockchip/wiki/SBC-Performance-Optimization-Roadmap);
  if it wins, this recipe line is the durable fix.

## Quantization tiers measured — throughput and perplexity (2026-09-01)

All three tiers built from ONE source (`Qwen3-1.7B-UD-Q4_K_XL.gguf`) on one runtime (`b10739-ork`,
ork-driver 1.0.105), RK3588 / kernel `#59`. Perplexity: `ork_ppl`, `wiki_sub.txt`, `window=512
ubatch=512 maxwin=16`, `GGML_DISABLE_VULKAN=1`, identical for every tier. Throughput: warm, same shape.

| tier | pack | NPU-resident | perplexity | prefill |
|---|---|---|---|---|
| **int8** | 1584.2 MiB | 1.16 GiB, 70 weights | **23.59** | ~10.5 tok/s |
| **mixed** | 986.8 MiB | 2.29 GiB, 196 weights | 30.21 | ~69 tok/s |
| **int4** | 923.8 MiB | 2.24 GiB, 196 weights | 38.79 | ~69 tok/s |

**Mixed precision earns its keep.** 63 MiB — 6.8% more pack — buys **22% lower perplexity** than int4 at
no measurable throughput cost (69.4 vs 68.9 tok/s). The promotion is qerr-ranked and picked exactly the
11 worst-qerr weights, all `ffn_down`; the budget arithmetic corroborates it independently, since
`ffn_down` is 6144x2048 so `K*N/2` is 6 MiB each and 5x6 = the 30 MiB reported at a 32 MiB budget.

**int8 is the accuracy winner but pays for it twice** — 1.7x the disk and ~6.6x the prefill time. Its
residency explains the speed: only **70** weights pack against int4's **196** (1.16 GiB vs 2.24), so much
less of the model is on the accelerator. That is a residency story, not a slower kernel.

Practical read: **mixed is the default worth having** — near-int4 size and speed, a third of the way to
int8 on quality. Choose int8 only when accuracy dominates and the prefill penalty is acceptable.

### The promotion budget is a curve, and one weight carries it (2026-09-01)

Mixed precision is a ratio, not a point — `--pack-budget` decides how many qerr-ranked weights are
promoted. Sweeping it, with the uniform int4 pack built once and reused as the qerr source for every
point, and each scored identically:

| promoted | pack MiB | perplexity | delta |
|---|---|---|---|
| 0 (int4) | 923.8 | 38.79 | — |
| 5 | 953.8 | 38.32 | — |
| 6 | 959.8 | 38.10 | -0.22 |
| **7** | **965.8** | **31.94** | **-6.16** |
| 8 | 971.8 | 31.66 | -0.28 |
| 9 | 977.8 | 31.56 | -0.11 |
| 10 | 983.8 | 30.44 | -1.12 |
| 11 | 986.8 | 30.21 | -0.23 |
| 12 | 995.8 | 30.08 | -0.13 |
| all (int8) | 1584.2 | 23.59 | — |

**It is not a knee, it is a single weight.** The 7th promotion moves perplexity by 6.16 where its
neighbours move it by 0.1-1.1 — about 25x. From the qerr ranking that weight is
**`blk.27.ffn_down.weight`** (qerr 0.2031), and nothing in the ranking distinguishes it: ranks 6 and 8
(`blk.20`, `blk.21`) have qerr within 2% of it and contribute almost nothing.

`blk.27` is the **last layer** of this 28-layer model, so its error reaches the output projection with no
subsequent layers to attenuate it. The same layer appeared in the `b10687-ork` stub-fusion bug
(`blk.27.ffn_gate`/`ffn_up`), which also manifested as a flattened logit distribution — the same
"error lands on the logits undiluted" mechanism.

**qerr orders the promotion but does not predict the benefit.** That is the finding worth carrying
upstream: a last-layer bias (or any position weighting) would likely beat pure qerr ranking. Note also
that `qerr_min = 0.05` filters nothing here — all 196 entries clear it, the lowest ranked being ~0.2.

Practical: ~6 MiB gets ~80% of the available benefit if it buys `blk.27.ffn_down`; a budget below ~42 MiB
is close to worthless on this model because qerr ranks the decisive weight 7th; and upstream's default
`promote_budget_mb = 8` promotes 1-2 weights and never reaches it.

### Two things this measurement had to survive

**int8 perplexity was unmeasurable until `b10729-ork`.** It returned `PPL = 151936.0000` — exactly
`ln(n_vocab)`, the max-entropy score — while the same pack generated perfectly coherent text. Root cause
was in `ggml_backend_ork_preload()`: the pack persists fused weights under `"<first-member>#grp<ng>x<Ntot>"`
and preload was filling that key with the **per-tensor** geometry, so the op path got a weight of the wrong
shape (`ork-driver#4`). Fixed upstream with a shape check that turns a mismatch into a cache miss.

**The numbers are stable across runtimes.** Re-measured on `b10739-ork` after that fix, int4 and mixed
reproduced their earlier `b10701-ork` values to four decimals (38.7938 and 30.2086). Only int8 moved. So
the fused-preload fix touched int8 alone, and comparing an int8 number from one runtime against int4/mixed
from another — which both this page's earlier draft and upstream's report did — happened to be safe.

## User-facing conversion flow (Models page)

The Models page surfaces each `.gguf`'s conversion state (field `orkConversion` on `/v1/models`, reflecting filesystem state only):

- **`done`** → green **"ork-gguf converted"** chip — loads fast.
- **`converting`** → a live progress bar.
- **`queued`** → "ORK conversion queued" chip.
- **Load is always available.** Loading an unconverted model **foregrounds its conversion** (full speed, no idle-yielding) and the load just takes longer; the tooltip says so.

## Conversion scheduler (design)

Conversion is a one-time, off-hot-path cost, so it's scheduled rather than blocking:

- **Startup enqueue.** On boot, scan the models dir and enqueue every servable `.gguf` that lacks a valid `.orkpack` (covers models dropped in manually, not just downloaded ones). This makes "converted" the steady state without user action.
- **One model at a time.** Conversions run **serially** — the NPU is single-stream and a conversion saturates it; concurrency would thrash. A single worker drains the queue.
- **Idle-driven + preemptible.** Convert during idle; if the user **Loads** an unconverted (or mid-conversion) model, promote that conversion to the foreground so the load completes (slower) rather than waiting on the idle scheduler.
- **Progress + atomicity.** Write to `.tmp` and rename on completion so a crash never leaves a half-file that reads as `done`; surface progress via the chip/bar.

## Streaming economics — corrected (2026-06-26)

> **This supersedes any earlier "~1.06 GB/s fill wall" note.** That number was an artifact of the **zero-copy `0x401`** path (write-combine, uncached). The real **cacheable `0x403`** weight-tile fill runs at **~10 GB/s**.

- A pre-tiled int8 fill of a **14B slice is ~7 ms**.
- A **direct int4 → int8 inflate** (skipping the f32 round-trip) is **2.2–5× faster** than the old dequant→quant→tile path and **bit-identical**.
- **Per-slice streaming prep hides behind compute only at large M** (prefill) — the crossover is **~M = 64**. At decode (M = 1) the prep does **not** hide; streaming stays bandwidth-walled for decode, which is why decode runs on a resident draft, not the streamed model.

## Fit-by-partition memory model (UMA)

The 4 GiB IOVA cap is best understood as **one partition of the 32 GB UMA**, not a hard model-size ceiling:

- The **NPU runs int8**, so a resident w4a8 weight occupies the `dma_buf` as **int8** — the int4 win is in the **source bytes and the CPU/GPU copies**, not in NPU residency.
- A **~35B mixed model (~20 GB)** can be kept **resident across engines**: NPU **≤ 4 GB int8-tier** (carved from the 32 GB) + CPU/GPU **~28 GB** (int4 bulk native zero-copy from RAM — no IOVA cap, no write-combine penalty — plus int8 overflow) + KV cache.
- **Streaming is the fallback**, not the primary path: it is bandwidth-walled for decode, so prefer fit-by-partition residency and reserve streaming for slices that genuinely exceed the partition budget.

## Knobs

`.orkpack` path is **derived from the model** — no env var (`ORK_PERSIST` is **retired and aborts**; `ORK_ORKPACK_PATH=<file>` is a development override only) · `ORK_WCACHE_BUDGET_MB` (default 3072) · `ORK_EVICT_SRC=1` (evict source GGUF pages as packed — cuts convert peak RAM ~30 GB → ~6 GB) · always `--no-repack` (keeps weights host so the NPU offload fires). Decode stays on the draft; the streamed model is verify/prefill-only.

## Status

Driver primitives + ggml-ork streaming/`.orkpack` integration: **built and validated** (ork-driver `main`). The Models-page conversion UI shipped on the oRKLLM alpha channel. The startup conversion **scheduler** (enqueue-unconverted, serial worker, idle/preempt) is the remaining oRKLLM piece.
