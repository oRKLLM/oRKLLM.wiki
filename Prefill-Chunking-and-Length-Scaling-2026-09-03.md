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
