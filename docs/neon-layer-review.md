# Neon component review and verified next experiment

On 2026-12-19, AGY `gemini-4-neon-high` was sent one overall question and six separate, scoped questions: encoder, normalization/modulation, QKV/RoPE, attention, MLP, and VAE/scheduler. The prompts contained benchmark facts only, and explicitly disallowed file inspection or tool use. These are reviews by component type, **not** 25 independent block-by-block reviews. Results are hypotheses, not measured gains.

## Component-by-component synthesis

| Component | Neon proposal | Current evidence / gate |
|---|---|---|
| Encoder / conditioning | Bounded conditioning cache; bucketed padding only where padding is truly masked; staged encoder lifetime | A per-instance bounded cache exists. Check tokenizer, masks and attention semantics before removing padding. Test different prompts, lengths, seeds, model and adapter changes. |
| Norm / modulation / residual | Fuse norm and modulation or gated residual, preserve FP32 reductions | Profile first. `mx.compile` is already used by Klein on this M5; do not assume a source expression becomes a fused GPU kernel. Compare intermediate tensors and full output. |
| QKV / RoPE | Combine compatible Q/K/V projections; fuse QK norm, RoPE and layout | **Single-stream QKV+MLP is already combined.** Dual-stream Q, K and V remain separate in each of the five double blocks. Saved Q4 metadata supports a small feasibility experiment below. |
| Attention | Audit MLX attention dispatch; consider chunking or spatial token merging only where justified | mflux calls `mlx.core.fast.scaled_dot_product_attention`; this API call alone does not identify the actual kernel or guarantee lack of fallback. Token merging is lossy and needs quality tests. |
| MLP / SwiGLU | Profile gate/up and nonlinear intermediates; investigate group size or selective quantization | Single-block QKV + two MLP branches are already one projection. Double-block `linear_in` already produces two MLP branches. Do not add a duplicate concatenation. |
| VAE / scheduler | Profile decode and schedule; vary decode precision or 3-step schedule only with quality gates | 3-step is available experimentally, but visual geometry changed; no evidence that the loss is acceptable broadly. Perceptual and text checks remain missing. |

## Source-checked correction to the overall review

Installed mflux 0.24.0 Klein `_predict` calls `mx.compile(predict)` on this M5; its single-stream attention calls `AttentionUtils.compute_attention`, which uses `mlx.core.fast.scaled_dot_product_attention`. These facts do not prove every operation is fused, or identify actual GPU kernel selection. Neon did not inspect these sources and suggested adding compilation and QKV fusion as though absent. Its suggested absolute thresholds are examples rather than established model-independent quality guarantees. PSNR alone does not measure perceptual quality, and global swap is not process attribution. Neon gave no empirical answer to the compute-versus-memory bottleneck.

## Ranked first patch: dual-stream Q4 QKV fusion

Offline audit `experiments/audit_qkv.py` inspected the actual locally saved Q4 safetensors metadata: in **all 10 groups** (five double blocks × image/text streams), the Q/K/V `weight`, `scales` and `biases` each match in shape and dtype within the group. In the first image stream, each packed weight is `[3072,384]` U32 and scales/biases `[3072,48]` BF16. Matching metadata does **not** establish quantization-layout compatibility, numerical parity, or speed. Text and image streams remain distinct, and LoRA/adapters or other models might require different handling.

1. **CPU-only:** inspect quantized linear configuration and confirm concatenation preserves group layout and ordering; exercise missing/mismatched checkpoint metadata. No model conversion or GPU work yet.
2. **Bounded GPU microbench:** one dual-stream layer, original three Q4 projections versus a concatenated projection; compare Q/K/V after splitting on small and target sequence lengths, including actual dtype and group config. Warm up, alternate arms, synchronize, record peak memory and max/relative error. Stop if packing, correctness, or performance fails.
3. **One-block and model gate:** test both image/text paths and all five blocks; compare intermediate tensors and full fixed-seed images, then 1024px end-to-end repeats on multiple prompts/seeds with global swap recorded. Stop if no repeatable latency win or memory/quality regresses beyond an explicit tolerance. Quantization format and architecture are assumptions, not model-agnostic guarantees.

This is prioritized because it is grounded in an observed source-level difference, not because a gain has been measured. Kernel fusion, 3-step schedules, precision changes, padding removal and watermark eviction remain separate experiments.
