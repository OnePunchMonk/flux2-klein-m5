# Independent first-principles review: AGY Neon High

On 2026-12-19, `agy --model gemini-4-neon-high --mode plan` was given a bounded, self-contained summary of the goal and existing measurements. It was instructed not to inspect local files or use tools. Its response is advisory; it did not inspect or validate this implementation.

## Useful hypotheses from Neon

1. **Capacity before kernel tuning.** Separate text encoder, transformer, VAE, activations and allocator overhead; measure phase lifetimes and swap. A nominal model parameter count or bits-per-weight alone cannot establish whether the full pipeline fits in 24 GB.
2. **Offline quantization versus on-load conversion.** Compare a saved Q4/Q8 checkpoint with the exact same on-load quantization, then compare each against BF16 with quality tests. Separate conversion, load, first inference and warm inference.
3. **Profile compilation and attention.** Compare equivalent eager/compiled graphs where support permits, and inspect actual MLX kernels before assuming an attention matrix is materialized. Check output parity and memory as well as latency.
4. **Keep the execution path in MLX first.** A Rust or Go interface can orchestrate a persistent worker without rewriting the model; only consider native bindings after there is measured evidence that Python/runtime packaging is a bottleneck.

## Corrections and limitations

- Neon's suggested ~14–16 GB universal non-swapping ceiling is not established. The observed 15.5 GB was MLX peak allocation and the swap change was system-wide; concurrent processes, memory compression, allocation types and system state matter.
- Its suggestion that the large GEMMs are compute-bound is a hypothesis, not a measured M5 roofline. Nominal arithmetic-intensity estimates omit activation traffic, attention, kernel tiling, quantization overhead and achieved bandwidth/throughput. Theoretical weight-read lower bounds are not an end-to-end latency prediction.
- Neither model parameter count nor nominal Q4 size guarantees support for all sub-30B diffusion models on this machine. Encoder, VAE, workspace, quantization metadata, architecture and resolution matter.
- Neon proposed example PSNR/SSIM and swap thresholds. These are candidate experiment gates, not universal guarantees of quality, numerical equivalence, or causal attribution. We must select criteria per model and include task-level inspection.
- Reference MLX currently exposes [Python and C++ APIs](https://mlx-framework.org/); existing [FLUX MLX examples](https://github.com/ml-explore/mlx-examples/blob/main/flux/README.md) illustrate a Python-based implementation. A Rust interface via bindings or a worker has different completeness and lifetime requirements.

## Decision for this project

Keep FLUX.2 Klein 4B as the first target. The new Rust crate is a **client for a Python MLX worker**, not a native MLX runtime. It can use the existing mflux on-load quantizer or a locally saved mflux-compatible quantized checkpoint. Explicitly benchmark staged lifetimes and saved weights before claiming performance gains. Additional architectures require their own model adapters, checkpoint formats and quality gates; they are not implemented by this crate.

## Follow-up: bounded lossy changes accepted

The user clarified that slight, measured quality loss is acceptable. A second AGY Neon High call (same scoped, no-tools approach) ranked: (1) a 4-to-3-step experiment on distilled Klein, (2) selective mixed precision, (3) early-step spatial/token reduction, and (4) a model-compatible distilled decoder or encoder pruning if profiling supports it. It suggested deferring temporal cache/step skipping for multi-step models, because adjacent states in a four-step distilled schedule can differ substantially. It proposed multi-prompt, multi-seed latency and quality comparison, task-specific checks (especially text and faces), and blinded image review.

These are hypotheses, not validated results or rankings. A three-step mflux schedule is not a retuned or retrained model, and dropping a distilled step can degrade quality. Mixed precision needs checkpoint-format-aware conversion and calibration. LPIPS, CLIP/DINO and OCR are complementary diagnostics, not ground truth. Neon described DiT as bandwidth-bound in this follow-up, contradicting its earlier compute-bound claim; no bottleneck should be asserted without measured kernel traces. Its suggested zero global swap and 15% visual-review thresholds are not universal guarantees; system-wide swap includes unrelated workloads and a threshold must be set for a particular use case.
