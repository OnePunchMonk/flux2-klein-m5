# Klein Q4 stage coverage

Synthetic BF16 inputs at 4144 tokens, saved Q4 Klein 4B, M5 Pro; each number below is a median of three synchronized compiled microbenchmarks. The 4144 length assumes 4096 image + 48 text tokens and does not represent every prompt. Experiments are isolated operations, not additive full-model timings.

| Single block | QK norm+RoPE: baseline / candidate (ms) | Output projection: baseline / candidate (ms) |
|---|---:|---:|
| 0 | 7.154 / 6.084 | 13.240 / 13.021 |
| 1 | 7.201 / 6.042 | 13.220 / 12.964 |
| 2 | 7.299 / 6.189 | 13.951 / 13.636 |
| 3 | 7.609 / 6.555 | 13.306 / 12.991 |
| 4 | 7.246 / 6.074 | 13.236 / 12.961 |
| 5 | 7.588 / 6.451 | 13.280 / 12.895 |
| 6 | 7.308 / 6.159 | 13.408 / 13.392 |
| 7 | 7.488 / 6.333 | 13.940 / 13.453 |
| 8 | 7.556 / 6.394 | 13.265 / 13.093 |
| 9 | 7.173 / 6.065 | 13.243 / 12.979 |
| 10 | 7.197 / 6.041 | 13.311 / 12.951 |
| 11 | 7.149 / 6.044 | 13.254 / 12.911 |
| 12 | 7.137 / 6.117 | 13.253 / 12.974 |
| 13 | 7.193 / 6.102 | 13.272 / 12.892 |
| 14 | 7.255 / 6.182 | 13.204 / 12.917 |
| 15 | 7.185 / 6.043 | 13.168 / 12.901 |
| 16 | 7.174 / 6.059 | 13.399 / 13.018 |
| 17 | 7.231 / 6.004 | 13.258 / 12.909 |
| 18 | 7.151 / 6.055 | 13.254 / 12.879 |
| 19 | 7.099 / 6.135 | 13.205 / 12.922 |

The candidate BF16 QK norm differs numerically from the FP32-input reference. Across tested 20 blocks maximum absolute Q/K element difference was 0.0625. A fixed-order 1024px end-to-end test with two prompts and two seeds had median 8.612 s baseline versus 8.917 s candidate and all four images changed; PSNR ranged 30.81–42.13 dB. Pixel metrics do not establish perceptual quality. Candidate was removed from the engine; `experiments/qknorm_worker.py` retains it only as a research harness.

Output projection candidate performs two quantized matmuls and adds them rather than one concatenated matmul. Across 20 blocks the max synthetic element difference was 0.125, and median of block medians was 13.256 ms baseline versus 12.963 ms candidate. This is a small isolated difference with rounding drift; no full-model validation or deployment.

For synthetic 24-head attention at 4144 tokens, MLX SDPA median was 10.620 ms versus the existing scalar online prototype 131.229 ms (3 samples); max BF16 absolute difference 0.000977. The prototype is not a tiled flash attention implementation and remains out of the engine. These figures do not identify the actual GPU kernel or prove model-level performance.

Not covered: five dual-stream norm/RoPE paths, full 25-block intermediate outputs, activation/residual fidelity over complete trajectories, perceptual quality, and production throughput. See `experiments/stage-pilot-2026-12-19.json` and the scripts `bench_qknorm_rope.py`, `bench_output_projection.py`, `bench_attention_full.py`, and `qknorm_suite.py`.
