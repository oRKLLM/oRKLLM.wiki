# oRKLLM Wiki

Engineering investigations, hardware research, and findings for **oRKLLM** — the OpenAI-compatible LLM inference server for Rockchip NPU platforms (RK3576 / RK3588).

> **For architecture, setup, deployment, and API reference, see [`AGENTS.md`](https://github.com/oRKLLM/oRKLLM/blob/main/AGENTS.md) and [`README.md`](https://github.com/oRKLLM/oRKLLM/blob/main/README.md) in the repo.** This wiki is for *investigations and findings* — empirical hardware research, debugging sessions, and conclusions that inform the code but don't belong in the architecture docs.

## Experiment Log (in the ork-driver wiki)

The running blog of NPU experiments for the open inference stack (ork-driver → ggml-ork → llama.cpp) lives in the **ork-driver** wiki:

- **[ork-driver wiki → Experiment Log](https://github.com/oRKLLM/ork-driver/wiki/Experiment-Log)** — most recent on top; each entry has a benchmark table and a full writeup (actual code, method, librkllmrt comparison, verdict).
- **[ork-driver wiki → Benchmark Standards & Methodology](https://github.com/oRKLLM/ork-driver/wiki/Benchmark-Standards-and-Methodology)** — the canonical procedure every NPU perf number must follow.

## Investigations & Findings

- **[Large-Model Streaming & `.orkpack` Conversion](Large-Model-Streaming-and-orkpack-Conversion)** — **quantization tiers measured (2026-09-01: int8 PPL 23.59 / mixed 30.21 / int4 38.79, mixed buys 22% quality for 6.8% size at no throughput cost)**, running GGUF models larger than the NPU's 4 GiB address window (budgeted-LRU streaming), the `.orkpack` self-populating conversion cache (GGUF → NPU-native, 5.2× faster reload), the Models-page conversion UI, and the startup conversion-scheduler design (enqueue-unconverted, serial, idle/preempt).
- **[NPU Inference Optimization](NPU-Inference-Optimization)** — speculative decoding, `prefillAndCache`, FP8 KV cache verdict, the reverse-engineered `.rkllmcache` format.
- **[NPU Parallelism and Eagle-3 Feasibility](NPU-Parallelism-and-Eagle3-Feasibility)** — NPU core count, parallel inference, `GET_LOGITS` constant-time scaling, Eagle-3 feasibility verdict and implementation.
- **[Eagle-3 Debugging Session — 2026-06-11](Eagle3-Debugging-Session-2026-06-11)** — why Eagle-3 hung forever on the NPU and never used the GPU; four root-cause bugs (safetensors parser, FINISH-state hang, IPC serialization, embd mismatch), plus the 1.7B run (v1 draft ≈ 0%, verify segfault) and worker-crash hardening.
- **[RKLLM Runtime Internals](RKLLM-Runtime-Internals)** — recon of `librkllmrt.so`: it's a stripped llama.cpp + ggml with a proprietary NPU backend; exported API, how `GET_LAST_HIDDEN_LAYER` works, and the feasibility verdict for patching in multi-layer hidden states.
- **[TurboQuant KV-Cache on RK3588 — GPU Placement Failure (2026-06-18)](TurboQuant-KV-Cache-Debugging-2026-06-18)** — selecting `turbo3` for the in-context KV V-cache on a hybrid-MoE GGUF didn't reach the Mali GPU: the turbo V-cache landed on a CPU buffer, decode fell off the NPU onto the CPU (~2.1 tok/s, single reading), and a follow-up turn hard-wedged the board. oRKLLM wiring confirmed correct; runtime/backend placement issue on `b9700-ork`/`b9704-ork`. Default KV stays f16.
- **[Prefill Chunk Division and Length Scaling (2026-09-03)](Prefill-Chunking-and-Length-Scaling-2026-09-03)** — how a prompt divides into `n_batch` chunks is worth **+5.6%** (a 402-token prompt prefills at 87 tok/s; adding 118 tokens to make 520 DROPS it to 73 because the plan becomes `[512, 8]`). Three strategies measured; `borrow` + floor 192 shipped as the default. Also, and much larger: **prefill throughput collapses with length** — 87 tok/s at 402 tokens to 17 at 5913, fitting `7.53 + 0.00849n` ms/token, with attention at 82-87% of prefill time by 4-6k and ~13.5 GFLOP/s off-NPU. **A 10k-token prompt is ~16 min of prefill.**
- **[Serving Prefill Gap — oRKLLM vs the same addon call (2026-09-01)](Serving-Prefill-Gap-Investigation-2026-09-01)** — served prefill went 25.5 → 78 tok/s (3.1×) from two fixes (`llama_context_params.embeddings` unconditionally on; big-core classification pinning workers to 2 of 4 A76s), plus a partial cause (sub-`ORK_MINM` chunk remainder, ~20%). **~2.6× still unexplained** with every environment factor excluded — including `orkd` vs direct lib, op routing, fork+IPC, cgroup, affinity and priority — and the slow path burning *more* CPU. Handed to ggml-ork for per-chain instrumentation. Includes the full exclusion table and four methodology corrections.
- **[SBC Storage & NVMe Read-Ahead Optimization](SBC-Storage-and-NVMe-Read-Ahead-Optimization)** — hardware & physical link limits, the OS kernel page-fault serialization bottleneck, and kernel-level read-ahead tuning on Rockchip SBCs (Radxa ROCK 5B).
- **Open NPU driver → [oRKLLM/ork-driver](https://github.com/oRKLLM/ork-driver)** — the from-scratch regcmd userspace NPU driver (raw DRM, no `librknnrt`) graduated into its own repo, where it now runs a real model end-to-end. Its reverse-engineering record moved with it to the [ork-driver wiki](https://github.com/oRKLLM/ork-driver/wiki) ([regcmd ISA Reference](https://github.com/oRKLLM/ork-driver/wiki/regcmd-ISA-Reference), [RE Roadmap](https://github.com/oRKLLM/ork-driver/wiki/Reverse-Engineering-Roadmap), [Feasibility Log](https://github.com/oRKLLM/ork-driver/wiki/Feasibility-Log)). The old wiki pages ([ggml-backend-rknpu](ggml-backend-rknpu), [RKNPU regcmd Runtime — Roadmap](RKNPU-regcmd-Runtime-Roadmap)) are now redirect stubs.

## Contributing

- **[Recording Investigation Notes](Recording-Investigation-Notes)** — how and when to add findings to this wiki (and what stays in `AGENTS.md`).
