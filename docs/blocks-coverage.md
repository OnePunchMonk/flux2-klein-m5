# FLUX.2 Klein 4B block projection coverage

Q4 saved checkpoint, synthetic BF16 inputs, M5 Pro. Each timing below is the median of 3 synchronized calls after compilation. These are individual projection microbenchmarks and cannot be summed into model latency. Weight sizes and token lengths are benchmark configurations; 512 text tokens is not a claim about every request; the 4144 single-stream length assumes 4096 image plus 48 text tokens. All measured max absolute differences were 0 for the tested inputs.

## Double blocks (5)

| Block | Image 4096: separate / fused ms | Text 512: separate / fused ms |
|---|---:|---:|
| 0 | 9.441 / 9.488 | 1.419 / 2.078 |
| 1 | 9.436 / 9.489 | 1.378 / 1.386 |
| 2 | 9.508 / 9.557 | 1.319 / 1.379 |
| 3 | 9.383 / 9.513 | 1.384 / 1.535 |
| 4 | 9.377 / 9.329 | 1.329 / 1.331 |

## Single blocks (20)

| Block | Existing fused / split QKV+MLP input projection, 4144 tokens (ms) |
|---|---:|
| 0 | 27.998 / 29.922 |
| 1 | 27.877 / 29.690 |
| 2 | 28.299 / 29.972 |
| 3 | 28.626 / 30.437 |
| 4 | 28.097 / 30.152 |
| 5 | 28.488 / 30.198 |
| 6 | 27.795 / 29.600 |
| 7 | 27.879 / 29.649 |
| 8 | 27.870 / 29.581 |
| 9 | 27.850 / 29.900 |
| 10 | 28.109 / 29.620 |
| 11 | 28.073 / 30.007 |
| 12 | 28.305 / 30.011 |
| 13 | 28.543 / 30.171 |
| 14 | 28.375 / 30.582 |
| 15 | 28.715 / 30.805 |
| 16 | 28.476 / 30.567 |
| 17 | 28.434 / 29.933 |
| 18 | 28.846 / 30.249 |
| 19 | 28.148 / 30.469 |

## Scope and remaining work

Metadata audit checks 210 packed weights/scales/biases across 70 projections in 25 blocks. It does not check every tensor. The QKV experiment only concatenated projection weights and did not implement full double blocks. Single-block timings cover only the first projection; full attention, QK norm, RoPE, modulation, activations, output projection, numerical drift across steps, model image quality, and end-to-end serving performance remain untested by these microbenchmarks. No inference path was changed. The data does not establish that all 25 blocks are optimized.

Commands: `experiments/audit_blocks.py`, `experiments/bench_qkv.py`, `experiments/bench_single_linear.py` (see their --help). Raw local data are gitignored; summarized measurements are in `experiments/block-projection-pilot-2026-12-19.json`.
