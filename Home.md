# oRKLLM Wiki

Engineering investigations, hardware research, and findings for **oRKLLM** — the OpenAI-compatible LLM inference server for Rockchip NPU platforms (RK3576 / RK3588).

> **For architecture, setup, deployment, and API reference, see [`AGENTS.md`](https://github.com/oRKLLM/oRKLLM/blob/main/AGENTS.md) and [`README.md`](https://github.com/oRKLLM/oRKLLM/blob/main/README.md) in the repo.** This wiki is for *investigations and findings* — empirical hardware research, debugging sessions, and conclusions that inform the code but don't belong in the architecture docs.

## Investigations & Findings

- **[NPU Inference Optimization](NPU-Inference-Optimization)** — speculative decoding, `prefillAndCache`, FP8 KV cache verdict, the reverse-engineered `.rkllmcache` format.
- **[NPU Parallelism and Eagle-3 Feasibility](NPU-Parallelism-and-Eagle3-Feasibility)** — NPU core count, parallel inference, `GET_LOGITS` constant-time scaling, Eagle-3 feasibility verdict and implementation.
- **[Eagle-3 Debugging Session — 2026-06-11](Eagle3-Debugging-Session-2026-06-11)** — why Eagle-3 hung forever on the NPU and never used the GPU; four root-cause bugs (safetensors parser, FINISH-state hang, IPC serialization, embd mismatch), plus the 1.7B run (v1 draft ≈ 0%, verify segfault) and worker-crash hardening.
- **[RKLLM Runtime Internals](RKLLM-Runtime-Internals)** — recon of `librkllmrt.so`: it's a stripped llama.cpp + ggml with a proprietary NPU backend; exported API, how `GET_LAST_HIDDEN_LAYER` works, and the feasibility verdict for patching in multi-layer hidden states.
- **[ggml-backend-rknpu](ggml-backend-rknpu)** — building a from-scratch ggml backend for the RK3588 NPU via the `/dev/dri/renderD129` DRM driver. Running engineering log; device+memory layer validated on hardware. Verdict (M13–16): per-op offload can't beat CPU for serving; the prefill gap is structural (only full-model residency closes it).
- **[RKNPU regcmd Runtime — Roadmap](RKNPU-regcmd-Runtime-Roadmap)** — the multi-month path to an *open* full-model NPU runtime via raw register-command submission (weights staged resident, bypassing the rknn_matmul_api ~150-context wall). Phased milestones, decision gates, and the make-or-break ISA-decode step.

## Contributing

- **[Recording Investigation Notes](Recording-Investigation-Notes)** — how and when to add findings to this wiki (and what stays in `AGENTS.md`).
