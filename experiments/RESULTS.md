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

## Resident repeated-prompt cache: diagnostic pilot

The profiling wrapper forces `mx.eval` at prompt, each DiT prediction and VAE boundaries; its times are diagnostic and cannot be equated with uninstrumented service latency. With `--seed 42 42`, mflux retains encoder and transformer for two requests in one process. The cache is an in-process prototype for a single fixed model/config, keyed by prompt, negative prompt and guidance. It is not a general server cache and has no eviction or concurrency policy.

| Pair | Second request, no cache | Second request, cache hit | RGB parity |
|---|---:|---:|---|
| 1 | 20.819 s (encode 7.509 s) | 9.203 s (encode 0.000012 s) | identical |
| 2 | 15.748 s (encode 4.426 s) | 10.998 s (encode 0.000011 s) | identical |

All four runs reported 15.53 GB peak MLX allocation. Same prompt and seed, BF16, 1024px; only one prompt was tested. Request duration excludes saving the image. Cache hits improve this repeated-prompt diagnostic, but fixed arm order, different non-encode stage times and two observations prevent attributing the entire request delta to the cache. Cache misses, changed prompts, bounded memory, keys including model/adapters/encoder config, lifecycle, concurrent access and true uninstrumented warm server latency remain to be tested. The profiler's model-init duration is not full load time because MLX work is lazy.

## Experimental resident engine path

The `flux_engine` adapter uses mflux for the actual model execution. It retains model components and adds a bounded per-instance exact-prompt LRU; requests are serialized. Cache off (`--cache-mb 0`) and on (64 MB) ran in separate fresh processes, each issuing two 1024px requests with the same prompt and seed. This is a single pair, not an established median. The second `generate_image` call, excluding model initialization and PNG save, was **10.495 s off vs 9.003 s on**. Both 1024px RGB outputs matched each other and the prior mflux BF16 baseline pixel-for-pixel. Both processes reported 15.53 GB peak MLX allocation. Cache entry: 7,872,512 logical array bytes. Note physical allocation and process footprint can differ.

A 512px smoke covered cache miss, exact-prompt hit, and changed-prompt miss; repeated outputs matched and changing the prompt changed the image. Unit tests check LRU limits, failure/oversize behavior, and simultaneous requests for one cache key. They do not establish safety under model hot reload, adapter changes, multiple model instances, arbitrary external mutation of cached arrays, or high concurrent throughput. The current engine is an experimental local JSONL adapter, not a production service or a standalone implementation of FLUX.2.

## Repeated resident cache suite and projection candidate

Two prompts (red ceramic fox; blue paper boat), seeds 42/43/42, 1024px, four steps, one resident process per arm. Six cache-off requests and six matched cache-on requests ran in a fixed order; the first occurrence of each prompt is a cache miss. All six paired RGB images were identical.

| Arm | Request times, seconds | Peak MLX | Peak process footprint |
|---|---|---:|---:|
| Cache off | 13.96, 17.14, 10.66, 9.87, 9.72, 9.86 | 15.53 GB | 16.78 GB |
| Cache on | 9.91, 9.12, 8.99, 10.24, 9.18, 9.06 | 15.54 GB | 16.64 GB |

For the four matching cache-hit positions, medians were 10.26 s off and 9.09 s on. **Do not treat this as a clean speedup**: global swap used grew from 3.53 GB to 9.27 GB during the off arm, while the on arm started with that existing swap and ended at 9.05 GB. Global pageouts rose 1,106 and 406 respectively. These are system-wide observations, not proof of process-specific paging; fixed ordering and external load confound comparison. Peak MLX allocation, physical resident footprint and global swap are distinct measures.

A separate two-prompt, one-seed-per-prompt pilot tested hoisting the text context projection outside the compiled denoising graph, with prompt cache disabled in both arms. Off times were 9.728 and 9.561 s; hoisted times 9.634 and 10.012 s. Both paired images matched exactly, but no consistent win was observed. The experimental change was removed. An earlier attempt to evaluate a projection inside `mx.compile` failed because MLX disallows `mx.eval` inside transformed functions; the tested version moved it outside the compiled graph. This is not a comprehensive projection performance study.

Reproduce the cache comparison with `.venv312/bin/python experiments/resident_suite.py`. The removed projection candidate cannot be rerun without reimplementing it. Curated records: `resident-suite-2026-12-17.json`. Raw images and system samples remain local in `experiments/results/resident-suite/` and are not committed.

## Saved Q4 vs on-load Q4: 19 Dec 2026

The official cached Klein 4B model was converted locally with mflux 0.24.0 `mflux-save -q 4`. Saved checkpoint occupied **4.3 GiB** on disk. The Rust client was exercised end-to-end at 512px using both the saved checkpoint and on-load quantization; its outputs had identical RGB pixels. This compares two ways of loading the same Q4 quantization, not Q4 against BF16.

At 1024px, fresh-process runs in ABBA order (on-load, saved, saved, on-load), prompt fox/seed 42, 4 steps, resident adapter with prompt cache disabled:

| | On-load Q4 (2 runs) | Saved Q4 (2 runs) |
|---|---|---|
| Whole process wall (s) | 10.902, 11.522 | 10.066, 9.835 |
| Generation only (s) | 9.724, 10.363 | 8.490, 8.664 |
| Peak MLX reported (GB) | 10.92, 10.94 | 5.39, 5.39 |
| Peak process footprint (GB) | 12.23, 12.22 | 6.65, 6.64 |
| RGB outputs | identical across all four runs | identical across all four runs |

System-wide swap used rose about 146 MB and 645 MB across the two on-load runs; it did not change during the two saved-Q4 runs. These are global measurements and do not prove causation. These are two samples per arm, one prompt, and are not enough for a stable latency claim. In this experiment saved Q4 cut measured allocation/footprint and avoided loading-time conversion. It does not prove Q4 is lossless against BF16; the earlier BF16/Q4 comparison showed substantial pixel changes. Hardware, thermal state and load also matter.

Reproduce after creating the local checkpoint using the commands in the project README: `.venv312/bin/python experiments/prequant_compare.py`. The checkpoint and generated images remain local and are gitignored; summary is in `prequant-pilot-2026-12-19.json`.

## Saved-Q4 allocator and 3-step pilots: 19 Dec 2026

**Allocator:** Two prompts, request seeds 42/43/42, 1024px, saved Q4, four steps, prompt cache disabled, one fresh resident process per arm, fixed clear-cache then retain-cache order. Default clear-after-loop arm: 8.496, 8.492, 8.467, 8.487, 8.604, 8.989 s (median **8.494 s**). Experimental bounded allocator retention: 9.009, 9.299, 9.320, 9.379, 9.362, 9.602 s (median **9.341 s**). All six pairs had identical RGB output; both arms peaked at 5.486 GB MLX and about 6.76 GB process footprint. System-wide swap was stable across the first arm and fell slightly across the second. Two prompts and fixed ordering are insufficient to generalize, but this pilot gives no reason to enable retention by default. It remains opt-in only to reproduce the experiment.

**3 steps:** Same checkpoint, 1024px, two prompts, seeds 42/43/42 (four unique prompt/seed pairs, two repeats), prompt cache disabled, fixed four-step then three-step order. Four steps: 8.698, 8.830, 8.992, 9.251, 9.476, 9.565 s (median **9.122 s**). Three steps: 7.526, 7.503, 7.494, 7.498, 7.630, 7.500 s (median **7.502 s**). This is about 18% lower median generation time in this pilot, not a production p50 or a causal benchmark under alternating order. System-wide swap was unchanged within each arm; peak MLX was 5.486 GB. Model load and PNG save are excluded. Three steps uses mflux's normal scheduler for that step count; it was not retrained or specially retuned.

No 3-step image matched its 4-step pair pixel-for-pixel. Pair PSNR range was **16.70–24.51 dB**, a pixel diagnostic, not a perceptual-quality score. In the paper-boat example the fold and composition changed. There is no LPIPS/CLIP/OCR or blinded assessment, and two prompts cannot establish the degree of quality loss. Four steps remains the default; three is explicitly experimental. A mixed 4-step then 3-step same-process run hit the prompt cache on request 2 and each output matched its separate-process reference exactly.

As a separate diagnostic, previously generated BF16 versus saved-Q4 four-step images for the same two prompts/seeds had PSNR **12.72–17.66 dB**. These differences include pixel/composition changes and neither PSNR nor pixel differences alone determine perceived quality or prompt adherence. Q4 versus BF16 must be evaluated independently from 3 versus 4 steps; losses can compound.

Commands: `.venv312/bin/python experiments/allocator_suite.py`, `.venv312/bin/python experiments/steps_suite.py`, and `.venv312/bin/python experiments/quality_compare.py` (the latter requires both previous BF16 and saved-Q4 local images). Both suite scripts require the locally converted saved-Q4 checkpoint. Detailed local images/logs remain gitignored; summarized raw results are in `lossy-pilot-2026-12-19.json`.

## Q4 attention, QK norm / RoPE and output projections

Isolated synthetic 24-head, 4144-token BF16 attention: MLX SDPA median 10.620 ms versus the scalar online prototype 131.229 ms (3 calls); max absolute difference 0.000977. This is not a whole block benchmark and the prototype is not tiled FlashAttention.

Across 20 real checkpoint single-block QK-norm weights, changing the norm input from FP32 to BF16 before RoPE reduced the median of block-level microbenchmark medians from 7.199 to 6.093 ms, with maximum synthetic Q/K element error 0.0625. In a fixed-order full-model Q4 test (1024px, 4 steps, two prompts × two seeds, prompt cache disabled), the baseline requests were 8.705/8.653/8.572/8.566 s (median 8.612), candidate 8.660/8.893/8.941/9.177 s (median 8.917). Four images changed, PSNR 30.81–42.13 dB; this is not an LPIPS or quality guarantee. System-wide swap was unchanged in each arm; pageouts increased 634 then 118, and cannot be attributed solely to the process. The candidate was removed from the serving engine. The fixed ordering and small sample do not prove a general slowdown, but do not justify deploying it.

A separate approximate split output projection gave 13.256 vs 12.963 ms median of 20 block microbenchmark medians, with maximum element difference 0.125, synthetic inputs. No full model run was done and it is not integrated. Full details and limitations: `docs/stage-coverage.md`; curated raw records: `experiments/stage-pilot-2026-12-19.json`.
