# FLUX.2 Klein M5 serving framework: implementation plan

The goal is fast, correct serving on this M5 Pro, using the official 4B distilled checkpoint. The current code includes an experiment harness, attention prototype and experimental local sequential resident adapter over mflux. It is not a standalone backend or production server.

## Measurement contract

- Compare the exact same model revision, prompt, seed, dimensions, scheduler, guidance and number of steps. Distinguish fresh process with cached weights, resident model warm request, model download and model conversion.
- Establish an unmodified baseline and an intervention on the same machine with interleaved repeats. Synchronize GPU work at timing boundaries. Record stage time, per-step time, total request time, memory and swap; avoid interpreting one sample as a stable gain.
- Lossless candidates must match relevant tensor values within a declared dtype-dependent tolerance. Quantization, cache and different conditioning are quality experiments: compare images and task quality across prompts/seeds. Pixel differences alone do not establish semantic quality, LPIPS, or near-losslessness.
- Stop a candidate if it fails parity, consumes too much memory, or is slower on the target workload; retain raw results and failed candidates.

## Proposed architecture

1. **Loader and state:** pinned checkpoint, model-specific dtype/quantization policy, explicit ownership and synchronization. Distinguish mmap/unmap from freeing actual MLX or Metal allocations. Current mflux evicts the text encoder even without `--low-ram`; low-RAM additionally changes cache and transformer lifetime. Measure each before reinventing it.
2. **Request path:** encode prompt, denoise four steps, VAE decode. Keep a resident warm-serving mode and a low-memory mode; profile them independently.
3. **Backend interface:** preserve model semantics and permit a switch between MLX built-ins and candidate kernels. Default to a proven implementation; a correct-but-slower reference kernel stays out of the production path.
4. **Evidence:** save configuration, stage times, outputs, memory observations, and source revision for every candidate. Protect the user from misleading comparisons across precisions and cold/warm runs.

## Candidate status

| Idea | Current status | Gate |
|---|---|---|
| Staged release / mflux low-RAM | Existing mflux option, being compared | Peak memory and latency vs resident mode |
| FP16 compute | Existing mflux option, being compared | Repeated speed and image quality |
| Q4 model weights | Existing mflux broad module quantization, being compared | Quality over a prompt suite; separate initialization from warm inference |
| Text-only Q4 | Not implemented | Paired embeddings, generation quality and memory |
| Dynamic text unpadding | Not implemented | Check attention masking and original conditioning semantics first |
| Metal 4 matmul / fused epilogues | Not implemented | Matched GEMM and block tests, hardware/API availability |
| Tiled online attention | Not implemented | D=128 BF16 correctness across lengths, masks, shapes, then speed vs MLX SDPA |
| Existing online attention prototype | Implemented, small/long selected-row correctness only | Slower than MLX on prior small test; not integrated |
| ICB / command scheduling | Not implemented | Profiling must establish dispatch overhead |
| SVDQuant / mixed selective quant | Not implemented | Real checkpoint conversion, calibration and quality gates |
| Cache for base model | Not implemented | Separate 28-step base checkpoint, matched CFG/scheduler and quality checks |

No projected multiplicative speedups or sub-second target is treated as measured. Several candidates are substantial projects and cannot be inferred from one benchmark.
