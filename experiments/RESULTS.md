# 1024px ablation pilot: 17 Dec 2026

M5 Pro 24 GB, macOS 26.5.2, mflux 0.24.0, MLX 0.32.5; official FLUX.2-klein-4B revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`, cached BF16 source weights, fresh process for each image. Prompt: “A red ceramic fox on a wooden table, soft daylight”; seed 42, 1024x1024, 4 steps, guidance 1.0, mflux flow-match scheduler. Runs sequential and interleaved in the fixed order below, three repeats per arm. `wall` includes process initialization, conversion, generation and save; this is not resident-server throughput.

| Variant | Wall seconds, three runs | Median | Peak MLX GB | Pixel PSNR vs BF16 |
|---|---|---:|---:|---:|
| BF16 + `--low-ram` | 10.573, 10.832, 12.056 | 10.832 | 9.21 | identical reference |
| Above + FP16 compute | 11.175, 11.882, 11.757 | 11.757 | 9.28 | 33.752 dB |
| Above + `--quantize 4` | 11.172, 13.596, 12.731 | 12.731 | 9.16 | 17.660 dB |

The two candidates were not faster in this small fresh-process pilot. Q4 is mflux's broad quantization of eligible modules, not a text-only quantizer or SVDQuant. Peak is end-to-end and includes conversion/loading; it does not establish steady-state weight residency. Pixel PSNR and cosine are diagnostics, not LPIPS, semantic quality, or proof of losslessness. One prompt/seed cannot establish quality; visual differences and timing distributions must be evaluated over a wider set.

An additional **single pair** compared `--low-ram` vs no flag: 11.334 vs 14.278 s wall, and 10.42 vs 12.54 GB peak process footprint respectively; RGB images were identical. This is suggestive only, not a reliable speedup estimate. mflux's standard mode also evicts the text encoder; low-RAM changes other lifetimes and cache limits. `/usr/bin/time`'s per-process `swaps` value is not a system-wide swap delta.

The standalone Q4 setting starts from the same BF16 source checkpoint and quantizes on load. Saved/prequantized weights and resident repeated requests require separate experiments before deciding whether Q4 helps deployment. Fixed arm order and possible contention/thermal variation limit conclusions. None of these runs exercised our custom attention prototype. The JSON records are committed next to this file; generated PNGs and verbose logs are local and gitignored.
