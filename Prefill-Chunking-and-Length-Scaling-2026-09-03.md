# Prefill Chunk Division and Length Scaling (2026-09-03)

Two findings from one session on the RK3588 board, both measured on
`Qwen3-1.7B-GGUF/Qwen3-1.7B-UD-Q4_K_XL.orkpack` under llama runtime `b10701-ork`, served through
oRKLLM's own HTTP path (`/v1/chat/completions` with `no_cache: true`, 5 reps per length, "settled" =
mean of the last 3):

1. **How a prompt divides into `n_batch` chunks is worth ~5.6%**, and the fix is a floor on the tail.
   `borrow` + floor 192 is now the shipped default (`src/addon/orkllm_llama_napi.cpp:ork_chunk_strategy`,
   `:ork_chunk_floor`).
2. **Prefill throughput collapses with prompt length** — 87 tok/s at 402 tokens down to 17 tok/s at
   5913 — following `7.53 + 0.00849·n` ms/token. Attention is 82–87% of prefill time by 4–6k tokens
   and is not on the NPU. **A 10k-token prompt is ~16 minutes of prefill and is not currently
   practical.** This dwarfs finding 1 at any length above ~2k.

---

## 1. Chunk division

Prefill is issued in chunks of at most `n_batch` (512). The division is not neutral: the default
`fill` strategy leaves `n % cap` as the tail, so a 520-token prompt becomes `[512, 8]` and that
8-token chunk pays a whole call's fixed cost.

**The headline symptom:** a 402-token prompt prefills at **87.4 tok/s**; adding 118 tokens to make
520 **drops it to 72.8**. Growing the prompt made it slower in absolute terms.

Three strategies were implemented behind `ORKLLM_CHUNK_STRATEGY` and measured against each other
(`scripts/bench-prefill-chunking.mjs`; `ORKLLM_PREFILL_DEBUG=1` prints the actual `[PF-PLAN]`, which
is the only proof the strategy took effect):

| tokens | fill | balanced | borrow |
|--------|------|----------|--------|
| 402 *(control — one chunk in all three)* | 87.4 `[402]` | 85.4 | 90.0 |
| **520** | 72.8 `[512 8]` | 77.2 `[260 260]` | **81.8** `[392 128]` |
| **529** | 74.7 `[512 17]` | **79.8** `[265 264]` | 78.5 `[401 128]` |
| **639** | 74.5 `[512 127]` | **76.8** `[320 319]` | 75.7 `[511 128]` |
| 696 | 72.6 `[512 184]` | 73.0 | 71.3 *(plan identical to fill)* |
| 1021 | 63.0 `[512 509]` | 61.5 | 63.7 *(plan identical to fill)* |
| **geomean** | 73.84 | 75.24 | **76.41** |

The recovered penalty **shrinks as the tail grows** — tail 8 → +6%, 17 → +7%, 127 → +3%, 184 → nothing.
That decay is why a *floor* is the right shape of fix rather than an even split.

### Why borrow rather than balanced

They are only ~1.5% apart on the geomean, so the tiebreak is structural:

- **borrow is a local repair.** Chunks stay at the cap; only a sub-floor tail and its donor are
  rewritten. For most prompts the plan is byte-identical to `fill`. `balanced` makes *every* chunk a
  function of `n`.
- **The benchmark is biased toward balanced.** It replays six fixed lengths, so balanced's derived
  chunk size is warm by rep 2. Real traffic varies prompt length continuously, and `ork_bench`
  documents NPU prefill warm-up as shape-dependent. Borrow won anyway.

### Floor sweep

| tokens | floor 128 | floor 192 | floor 256 |
|--------|-----------|-----------|-----------|
| 520 | **82.2** | 81.7 | 79.9 |
| 529 | 78.3 | 80.6 | **81.8** |
| 639 | 74.0 | 76.2 | **76.4** |
| 696 | 71.3 | 72.9 | **73.3** |
| **geomean** | 76.33 | **77.76** | **77.77** |

192 and 256 tie (0.01 apart) and both beat 128 by ~1.9%. **192 is chosen** because at 256 a two-chunk
prompt *degenerates into balanced* — `n=520` plans as `[264 256]`, an even split sized from `n` —
reintroducing the novel-shape cost borrow exists to avoid; and 520 is exactly where 256 measured worst.

Net effect of the new defaults vs the shipped `fill`/128 behaviour, over the four over-cap lengths:
**73.66 → 77.76 tok/s, +5.6%.** Verified live on the board with no env overrides:
`n=521 strategy=2 floor=192 chunks=[329 192]`.

### Long prompts: borrow already does the "only fix the last chunk" thing

For a 10k-token prompt, borrow keeps all leading chunks at 512 and touches only the final two:

```
10245  fill    [512 x20 ... 512 5]        borrow  [512 x20 ... 325 192]
10000  fill    [512 x19 ... 512 272]      borrow  identical — tail 272 >= floor, declines entirely
```

With cap 512 and floor 192, **borrow can never decline for lack of a donor** (the donor needs
`512 - (192 - tail) >= 192`, true for all `tail >= 0`).

But the *value* of the repair falls as `1/n`: it removes one badly-shaped call, worth ~0.8 s, which is
~11% of a 520-token request and well under 1% of a 10k one. **Untested caveat:** every length measured
here is a 2-chunk prompt. For a 21-chunk prompt the shape-warm argument shifts toward `balanced`, whose
single novel chunk size is reused 20 times *within the same request* while borrow's donor is used once.

---

> **Reality check (2026-09-03, same day):** every "served" number in section 2 was measured with the
> board's saved per-model `kv_cache_quant` = **turbo3** (`[CPAR-DBG]` shows `type_k=8` (q8_0),
> `type_v=43` (turbo3), `n_ctx=32768`, `ngl=0`), NOT the f16 default that was assumed and never verified.
> The curve below is therefore a *turbo3* curve. The f16 baseline, measured with `llama-bench` on the same
> model/pack/board, is **`3.57 + 0.00206·n` ms/token** — 2.1× better on the constant and **4.1× better on
> the attention slope**. Corrected figures: attention is ~56 GFLOP/s (≈36% of the A76 cluster's fp32 NEON
> peak, not the 13.5 GFLOP/s / 18% stated below), and a 10245-token prompt extrapolates to **~4.2 minutes,
> not ~16**. What survives unchanged: the O(n²) shape, attention being CPU-side and off the NPU (still ~70%
> of prefill at n=4000 even on f16), and all of section 1 — the chunk-strategy runs shared one config, so
> the ranking is unaffected.
>
> The apparent "server is 4× slower than the CLI" gap was **not** serving overhead (not IPC, not the Node
> event loop, not the abort callback — all of which are O(1) per request and cannot produce a slope). It
> was this configuration difference. Always read `[CPAR-DBG]` before comparing two processes.

## 2. Prefill length scaling — the dominant effect

| tokens | 402 | 991 | 2073 | 3451 | 4142 | 5913 |
|--------|-----|-----|------|------|------|------|
| tok/s | 87.4 | 63.0 | 39.9 | 27.5 | 24.0 | 17.1 |
| ms/token | 11.5 | 15.9 | 25.1 | 36.4 | 41.7 | 58.6 |

Per-token cost is **linear in `n`** — `ms/token = 7.53 + 0.00849·n`, within 2.4% at every point, and it
retro-predicts the chunking run (60.6 vs 63.0 measured at 1021; 80.3 vs 81.8 for borrow at 520). That is
textbook O(n²) attention with no mitigation.

Consequences:

- **Attention share of prefill:** 82% at 4142 tokens, 87% at 5913.
- **Attention throughput ~13.5 GFLOP/s**, consistent at both points (1.97 TFLOP / 146 s and
  4.01 TFLOP / 297 s, causal, 28 layers × 16 q-heads × head_dim 128). That is roughly 18% of the big
  cluster's fp32 NEON peak — mediocre but not pathological. The problem is not the per-op rate, it is
  that the O(n²) term runs off the NPU at all.
- **10245 tokens extrapolates to ~94 ms/token ≈ 16 minutes**, and the curve runs slightly *steeper*
  than linear past 4k (the fit under-predicted 5913 by 4.6% before refitting), so treat 16 min as a
  lower bound. A first attempt at a 10245-token request returned `prefill_tokens: 0` rather than a
  result — consistent with that runtime.

### Why it is O(n²) — root cause (desk analysis, 2026-09-03)

**The O(n²) itself is not a defect.** Causal attention computes a score for every (query, key) pair, so a
prompt of n tokens has n(n+1)/2 pairs. Per *token* that is O(n) work, which is exactly the `B·n` term in
the fit; the weight matmuls are the same fixed matrices for every token, which is the constant `A`. The
two measured terms map one-to-one onto the two kinds of work — nothing is anomalous about the shape.

**What IS anomalous is where it bites.** For Qwen3-1.7B (hidden 2048, 28 layers, 16 q / 8 kv heads,
head_dim 128, ffn 6144):

| | per token | measured rate | crossover |
|---|---|---|---|
| weight matmuls | 2.82 GFLOP (constant) | **374 GFLOP/s** — NPU, int8, pre-tiled pack | — |
| attention | 114.7 kFLOP × n | **13.5 GFLOP/s** — CPU, 4× A76 | — |
| **attention == weights** | | | **24,576 tokens in FLOPs, 887 in TIME** |

The two crossovers differ by **27.7×**, which is exactly the ratio of the two effective throughputs. So
attention overtakes the weights ~28× earlier than its FLOP count says it should, purely because it runs
on a path ~28× slower per FLOP.

**Why attention is on the CPU** — three nested reasons, in increasing order of how hard they are to fix:

1. **Policy.** `ork_supports_op_inner` (ggml-ork.cpp:9749) declines it outright:
   `case GGML_OP_FLASH_ATTN_EXT: … if (getenv("ORK_ATTN") == nullptr) return false;`, and the same gate
   covers batched `MUL_MAT` (`ne[2]>1` — the QKᵀ / A·V pair) and `SOFT_MAX`. oRKLLM's `workerEnv()`
   never sets `ORK_ATTN`, so serving always takes the CPU path. The gate's own comment marks it
   experimental: *"measure NPU% + coherence before enabling by default."*
2. **Architecture.** ork-driver's contract is `ork_npu_init / ork_pack / ork_run` — **pack a static
   weight once, then stream activations through it**; the `.orkpack` is precisely that pre-tiled cache.
   Attention has **no static operand**: Q, K and V are all per-request data, so there is nothing to
   pre-tile and no pack cost to amortise. ggml-ork says this itself where it refuses to let "a dynamic
   KV-cache operand fall into the int8 static-weight resolve path (which packs it as a weight ->
   'not in orkpack' slow live-convert)."
3. **Numerics.** The fast MAC is symmetric W8A8/W4A4 with per-tensor scales fixed at pack time. Attention
   scores need per-block dynamic range, so the `ORK_ATTN` route is a *separate fp16* `ork_bmm` kernel
   (requiring K%32, N%16), not the int8 one — a different and much less developed path.

**Ruled out as causes** (so they are not mistaken for fixes):

- *Flash attention being off.* It is on. `flash_attn_type` is left at AUTO, and AUTO always resolves to
  enabled in this fork (`llama-context.cpp:519-523` — the device-mismatch disable branch is commented
  out). The naive materialise-the-n×n-matrix path is already avoided.
- *Thread starvation.* `cpar.n_threads = n_threads_batch = 4`, matching the 4 A76s the worker is pinned to.
- *Chunk division.* Affects only the constant term; see above.

**Open: is CPU attention compute- or bandwidth-bound?** Not settled, and it decides which fix is worth
doing. The KV cache is **112 KiB/token** (2 × 8 kv-heads × 128 × f16 × 28 layers) = **678 MB at n=5913**,
far beyond any cache, so every attention op streams it from DRAM. Arithmetic intensity is **2.0 FLOP/byte**
before query-block reuse, against an RK3588 machine balance of ~15 FLOP/byte — so it needs a query block
of ≳8 merely to be compute-bound at all. A no-reuse upper bound on traffic at n=5913 is 2.0 TB over 297 s
= **6.8 GB/s**, which is the same order as the board's usable DRAM bandwidth. Flash attention does tile,
so real traffic is lower and this is an upper bound, not a verdict.

**ANSWERED (2026-09-03): compute-bound, and quantised KV is a large prefill REGRESSION.**
`llama-bench`, same model/pack/board, `-fa on -t 4 -b 512 -ub 512 -ngl 99 -dev ORK`, ORK_QUANT=4, 3 reps:

| prompt | KV f16 | KV q8_0 | change |
|--------|--------|---------|--------|
| pp400 | 227.07 ± 1.18 | 167.20 ± 0.17 | −26% |
| pp2000 | 130.19 ± 0.12 | 56.27 ± 0.04 | −57% |
| pp4000 | 84.56 ± 0.04 | 26.77 ± 0.03 | **−68%** |

- **f16: `3.57 + 0.00206·n` ms/token** — fits all three points to 0.2%.
- **q8_0: attention slope 0.00872** — **4.2× WORSE**, and superlinear (a linear fit misses the short end
  by 13%, so it degrades faster than n).

Halving the KV bytes made attention **4.2× slower**, where a bandwidth-bound path would have predicted
roughly 0.5×. So the hypothesis is **refuted**: attention here is compute-bound, and ggml's CPU
flash-attention pays more to unpack q8_0 K/V blocks inside the inner loop than it saves in traffic. The
earlier 6.8 GB/s traffic estimate was an explicit no-reuse upper bound; with FA's tiling the real traffic
never approaches the board's bandwidth, so there was no wall to hit.

**The full KV matrix (llama-bench, same model/pack/board, 3 reps, `-fa on`).** Attention slope is
(ms/token at 2000 − ms/token at 400) / 1600:

| type_k | type_v | pp400 | pp2000 | slope | vs f16 | processor |
|--------|--------|-------|--------|-------|--------|-----------|
| f16 | f16 | 227.07 | 130.19 | **0.00205** | 1.0× | CPU |
| q8_0 | q8_0 | 167.20 | 56.27 | 0.00737 | 3.6× | CPU |
| q8_0 | f16 | 161.25 | 40.36 | 0.01161 | 5.7× | CPU |
| f16 | q8_0 | 145.72 | 35.55 | 0.01329 | 6.5× | CPU |
| q8_0 | turbo3 | *(served)* | | 0.00842 | 4.1× | Mali GPU |

**Two independent penalties stack:**

1. **Quantising KV at all — 3.6×.** Matched q8_0 vs matched f16. This is dequantisation inside ggml's CPU
   flash-attention inner loop, and it is why the bandwidth hypothesis failed: halving the bytes costs more
   in ALU than it saves in traffic.
2. **MIXING the two types — a further ~1.6-1.8×.** Both mixed pairs are worse than *both* matched pairs,
   including worse than quantising both sides. That is the signature of falling off a specialised
   (type_k, type_v) flash-attention kernel onto a generic path.

**The GPU is not the culprit.** q8_0 runs entirely on the CPU with `GGML_DISABLE_VULKAN=1` and shows the
same ~4× as turbo3 on the Mali (0.00737 vs 0.00842). Two different processors, same cost, because both pay
per-access dequant. For reference the Mali-G610 reports `fp16: 1, bf16: 0, int dot: 1, matrix cores: none`
— no MAC array, so it has no fast matmul path in *any* dtype; but that is not what this measurement is
showing.

**This lands on oRKLLM's own policy.** `pool.js` forces `kv_type_k = q8_0` whenever V is turbo or q8_0 (the
"never lead with turbo K" rule, motivated by K error being amplified through the softmax while V error
averages out). That is sound on quality grounds, but it means every turbo user runs a **mixed pair by
construction** and pays penalty 2 on top of penalty 1. **Unmeasured and worth measuring: `(turbo3, turbo3)`
matched.** If a matched turbo pair recovers the ~1.7× mixing penalty, the asymmetric policy becomes an
explicit quality-vs-speed trade rather than an unexamined default. It cannot be measured through
llama-bench (turbo needs `ggml_vk_set_mode`, which only the addon calls), but `pool.js` honours a saved
`kv_type_k` ahead of the forced value, so a throwaway instance can reach it.

**Matched turbo3 tested — the "keep K and V the same type" rule does NOT transfer to turbo.** Run on a
throwaway instance (fresh DB, `n_ctx=4096`, `[CPAR-DBG]`-verified types) so production was untouched:

| tokens | q8_0 K + turbo3 V (`type_k=8 type_v=43`) | turbo3/turbo3 (`type_k=43 type_v=43`) |
|--------|------------------------------------------|-----------------------------------------|
| 402 | **91.60** | 69.57 (**−24%**) |
| 1975 | 41.10 | 40.80 (tie) |
| 3943 | 24.48 | 24.96 (+2%, within noise) |

turbo-on-K has a *worse fixed cost* but a *slightly better slope*, so a 2-point fit projected an 11% matched
win at 4000. **Measured, it was 2% — inside noise.** The projection was wrong; matched turbo never
meaningfully wins in the measured range. The reason mixing hurts for q8_0/f16 but not for turbo is that
turbo's codec (inverse WHT + polar dequant) is far heavier than a q8_0 scale-multiply, and K is read in
QKᵀ — so putting turbo on K costs more than any kernel specialisation returns.

**Conclusion: oRKLLM's existing `never lead with turbo K` policy is correct on speed as well as quality,
and needs no change.** Its motivation was error amplification through the softmax (K perturbs the scores,
V error averages out); it also happens to be the faster arrangement at every length measured.

**Control that retired an `n_ctx` confound:** `(q8_0, turbo3)` measured 91.60/41.10 at `n_ctx=4096` vs
90.47/41.04 at `n_ctx=32768` on production — context *allocation* size does not affect prefill throughput,
so the turbo-vs-f16 comparison was never contaminated by it. (`ORKLLM_LOGIT_DEBUG`'s `[BATCH-DBG]` logging
costs ≤1% — same control.)

> **Correction (2026-09-03): the ~365 µs "NPU submit floor" is path-specific, not a hardware property.**
> ggml-ork has two submit paths: the blocking mcworker (`run_i8`) — which is what that comment measured —
> and the **non-blocking doorbell** (`ork_submit_async` / `ork_dyn_begin_mc`, `ork_mm_run_sliced`,
> `run_i4_bchain_db`). The ork-driver wiki already had the numbers on record: `tools/chain_probe`
> ([ork-driver wiki → MoE PC-Chaining](https://github.com/oRKLLM/ork-driver/wiki/Exp-2026-06-21-Mixture-of-Experts-PC-Chaining-and-Scheduler-Programming))
> measured **58.1 µs/matmul across 8 separate submits vs 5.2 µs/matmul in one chained submit (11.21×,
> "zero CPU intervention")**, and the
> [Dynamic Submit API & Doorbell](https://github.com/oRKLLM/ork-driver/wiki/Exp-2026-07-16-Dynamic-Submit-API-and-Doorbell)
> page puts NONBLOCK per-op progress overhead at **"a few µs/op"** (its ~167 µs figure is the NONBLOCK
> *submit*, not a per-op cost); `ggml-ork.cpp:398` measures chained doorbell at M=1 at 1.18× the
> per-channel cost. So it is **~5 µs per op inside a chain and no per-op submit cost while spinning**.
> Any reasoning that multiplies 365 µs by a submit count is therefore measuring the wrong path.
>
> This matters well beyond KV: the comment justifying `ORK_MINM` and decode-on-CPU argues *"~197
> submits/token at 365 µs each is ~72 ms before any compute benefit"*. On a spinning doorbell that ~72 ms
> largely evaporates, so **both the `ORK_MINM` threshold and the M=1-decode-is-a-CPU-path policy are
> calibrated against a cost the doorbell path does not pay** — worth re-deriving the crossover with the
> doorbell forced. ggml-ork.cpp:6062 already anticipates this ("the thread-free doorbell should overlap
> for free"; the blocking rendezvous "lost net (profiled)").
>
> It also strengthens the heterogeneous-overlap case: with no dispatch tax while spinning, pipelining
> layer *i*'s FFN on the NPU against layer *i−1*'s KV work on the GPU has essentially no per-op cost —
> the blocker is that ggml's scheduler assigns whole ops to backends with a sync at each boundary and has
> no multi-stream/software-pipelining model. What it does *not* change: flash attention still cannot be
> decomposed across processors (its efficiency comes from never materialising the n×n intermediate), and
> the dequant cost lives *inside* that fused loop, so cheaper dispatch cannot reach it.

**Serving overhead: there is none.** With KV type matched, served f16 (`3.23 + 0.00214·n`) equals the CLI
baseline (`3.57 + 0.00206·n`) — served is in fact marginally *faster* at every length (244.66/136.30/85.59
vs 227.07/130.19/84.56). **This closes the ~2.6× residual from
[Serving Prefill Gap (2026-09-01)](Serving-Prefill-Gap-Investigation-2026-09-01): it was the per-model
turbo3 KV setting, not serving overhead.** That investigation's exclusion table was right about every
mechanism it tested (orkd, op routing, fork+IPC, cgroup, affinity, priority); the variable nobody checked
was oRKLLM's own saved KV setting. Read `[CPAR-DBG]` before comparing two processes.

**Controlled turbo3 vs f16, both in the serving path:**

| tokens | served turbo3 | served f16 | turbo3 cost |
|--------|---------------|-----------|-------------|
| 402 | 90.47 | 244.66 | 2.70× |
| 1975 | 41.04 | 136.30 | 3.32× |
| 3943 | 24.48 | 85.59 | 3.50× |

turbo3 = `7.67 + 0.00842·n`, f16 = `3.23 + 0.00214·n` — 2.4× on the constant, 3.9× on the slope. CPU load
average during the two runs: **1.3-2.0 (turbo3) vs 3.6 (f16)**, i.e. the CPU idles while the Mali works.

**Consequences.**
- **KV quantisation is not a prefill optimisation — it is a prefill regression** on this path. It remains a
  legitimate *memory-capacity* feature (112 KiB/token at f16 is what makes long contexts expensive), but the
  Models UI "KV Cache Compression" dropdown offers it with no indication that it can more than halve
  prompt-processing speed. Worth a caption.
- **The board was serving this model on turbo3**, i.e. paying that regression by default — see the reality
  check above.
- **The remaining prefill fix has to be compute-side**: `ORK_ATTN` (batched QKᵀ/A·V onto the NPU; the code
  exists, is off by default, marked experimental) or a better CPU kernel (f16 KV + head_dim 128 should admit
  fp16 NEON at ~2× the fp32 rate).
- **Turbo KV still needs its own measurement.** It runs the KV ops on the Mali GPU rather than the CPU, so it
  is a different mechanism from q8_0 — not a further step along the same axis. The served turbo3 curve
  suggests it is worse than q8_0, but that was never a controlled comparison.

**Expected payoff.** At 4142 tokens attention is 82% of prefill; at 5913, 87%. A 4× attention speedup
moves the time crossover from ~890 to ~3,500 tokens and cuts 6k-token prefill roughly 2.5×. That is
worth far more than anything chunk division can offer (+5.6%).

### Method notes

- **The harness must calibrate chars-per-token.** It originally assumed 4.6; the real ratio on this
  corpus/model is **6.83**, so every requested length came out ~33% short and five of six landed *under*
  the 512 cap — where all three strategies are identical by construction. The run would have reported
  three tied strategies and proved nothing. `scripts/bench-prefill-chunking.mjs` now derives the ratio
  from one probe request against the server's own `prefill_tokens`.
- **Noise floor: 1–2%** for over-cap prompts, estimated from pairs whose plans are *identical*
  (fill vs borrow at 696 and 1021). The floor sweep independently replicated borrow at 520 and 529 to
  within 0.5%.
- **Do not normalise by a short-prompt control.** Dividing by each strategy's own 402 result *added*
  noise — it inflated an identical-plan pair (696: fill vs borrow, same plan) from a 1.8% raw gap to
  4.7%. Raw same-length comparison is the honest one.
- Strategy is read once per worker fork, so it must be set for the service
  (`/etc/orkllm/orkllm.conf` + restart), not in the client's environment.
- `ORKLLM_VERBOSE=2` logs each chunk's `llama_decode` time; there is no `[PF-DECODE]` line.

### Correction

An earlier statement in this session put attention at "~1 GFLOP/s, far below what NEON should manage."
That was wrong — it omitted the 28-layer factor and used the wrong head geometry. The correct figure is
**~13.5 GFLOP/s**, about 18% of fp32 NEON peak on the A76 cluster.

---

## Open questions

- **Is the O(n²) term on CPU, and can it go to the NPU or the Mali GPU?** At 87% of prefill time by 6k
  tokens this is the single largest prefill win available — far larger than anything chunk division can
  offer. Candidate for a ggml-ork issue.
- **Does flash attention change the constant?** The turbo KV path already forces it on; this run used
  f16 KV with `flash_attn_type` at AUTO.
- **Chunk strategy at 20+ chunks is unmeasured** (see the caveat above). If long prompts become
  practical, re-run the three-way comparison at 4k–10k before trusting `borrow` there.
- Related: [Serving Prefill Gap — oRKLLM vs the same addon call (2026-09-01)](Serving-Prefill-Gap-Investigation-2026-09-01),
  whose ~2.6× unexplained residual was measured at short prompt lengths where this length scaling is
  not yet dominant.
