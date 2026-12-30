# FLUX.2 Klein 4B: M5 Pro experiments

This project contains M5 GPU probes, a correctness-first attention prototype, an actual FLUX.2 Klein 4B baseline, and an ablation harness. It is not yet a standalone serving engine. Model weights are needed only for end-to-end experiments.

## Build and run

```sh
cd ~/flux2-klein-m5
clang++ -fobjc-arc -framework Foundation -framework Metal metal_probe.mm -o metal_probe
clang++ -O2 -fobjc-arc -framework Foundation -framework Metal -framework MetalPerformanceShaders bench_gemm.mm -o bench_gemm
./metal_probe
./bench_gemm 32 64 128 3
./bench_gemm 4144 27648 3072 5
./bench_gemm 4144 3072 12288 5
```

Metal device access may be restricted inside a sandbox; run in a normal macOS terminal if the probe reports no device. The probe compiles its tiny shader at runtime, so the standalone `metal` compiler is not necessary for it.

The matrices use constant inputs and validate every output against the expected FP16-input result. This catches basic indexing/execution errors but is not a representative numerical accuracy test. Two warmups precede measurements; reported time is GPU command-buffer time, excluding allocation and CPU initialization. We run the two GEMMs independently, with artificial data, not as a block. TFLOPS counts two operations per multiply-add. Do not extrapolate to full generation.

## Measurements, 2026-12-17

MacBook Pro, M5 Pro 16-core GPU, 24 GB unified memory, macOS 26.5.2, recommended Metal working set 17.76 GiB. MPS FP16, 5 measured runs after 2 warmups, S=4144 assumed, non-transposed synthetic matrices:

| GEMM | Median GPU ms | Range ms | TFLOPS | Max absolute error |
|---|---:|---:|---:|---:|
| [4144,3072] x [3072,27648] | 27.558 | 27.506–27.655 | 25.54 | 0.000244141 |
| [4144,12288] x [12288,3072] | 12.790 | 12.640–13.288 | 24.46 | 0.000244141 |

No performance claim is implied for BF16, Metal 4 cooperative tensors, attention, or the full model. These are single-run-session measurements; repeat under controlled thermal/load conditions before comparisons.

## Correct model dimensions and next work

The official [config](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/transformer/config.json) and [model source](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/model.py) specify 3072 hidden, 3x MLP width (9216), and SwiGLU's two input branches. Thus single-block linear1 output is 3*3072 + 2*9216 = 27648 and linear2 input is 3072 + 9216 = 12288. Its pre-norm is LayerNorm, while Q/K use QK normalization. There are 20 single and 5 double blocks with different operations, so multiplying a single block by 25 is invalid.

The official model weights are now cached locally. Neither mflux nor mlx was installed in system Python at the initial check; Xcode command-line tools are present but the standalone `metal` compiler is absent. A full baseline requires a reproducible installation, model download, fixed prompt/seed/scheduler, and instrumented stage timings. Keep cold and warm results separate and compare matched precision and quality. Quantization and removing padded tokens are not automatically lossless; verify against the actual pipeline and its masking/conditioning semantics. The Metal recommended working set is a budget, not evidence that a particular workload has swapped.

Next: profile stage times and resident requests, then implement and compare a genuine tiled Metal attention kernel with a CPU/PyTorch FP32 reference including irregular lengths. Establish BF16 support and numerical parity before optimization. Measure peak process/system memory and swap over the run. The benchmark above is not that attention kernel.

## MLX and attention prototype

Python 3.12 environment: `.venv312` contains mflux 0.24.0, MLX 0.32.5 and PyTorch. Run outside the GPU-restricting sandbox:

```sh
.venv312/bin/python test_attention.py
.venv312/bin/python bench_attention.py --seq 256 --heads 4 --reps 5
```

`attention.py` is a correctness-first Metal kernel using a SIMD group per query and FP32 running online softmax. It is not tiled FlashAttention, does not use Metal 4 cooperative matrix ops, and supports matching contiguous `[B,H,S,128]` Q/K/V with no mask only. The test compares FP32, FP16, and BF16 (same quantized inputs) against CPU PyTorch FP32 SDPA for S=1,7,33,129; including high-magnitude logits at S=129; maximum BF16 absolute error was 0.007807. It is not a full-model parity or quality test.

On one small S=256, H=4 BF16 test, warm synchronized wall-time median over five calls was 0.707 ms for this prototype and 0.322 ms for MLX built-in SDPA. These are short and noisy, not full-size performance estimates. The built-in was faster; the prototype is not integrated into inference.

A full BF16 weights download was initiated for the 1024x1024, 4-step, seed 42 mflux baseline using `--low-ram`. Loading, generation and stage timings are separate from the attention microbenchmarks. The command is:

```sh
/usr/bin/time -l .venv312/bin/mflux-generate-flux2 --model flux2-klein-4b --prompt 'A red ceramic fox on a wooden table, soft daylight' --seed 42 --width 1024 --height 1024 --steps 4 --guidance 1 --low-ram --make-conf --output baseline.png
```

The [before/after architecture reading guide](docs/diagrams/README.md) links editable Excalidraw files and PNG previews. The first BF16 download failed with an Xet response decoding error. A retry with Xet disabled succeeded. `test_attention_long.py` adds a bounded one-head 4144-token BF16 test against four FP32 SDPA query rows; it is a synthetic correctness test, not full model validation.

## 1024px mflux baseline (2026-12-17)

Official black-forest-labs/FLUX.2-klein-4B, revision `e7b7dc27f91deacad38e78976d1f2b499d76a294`, mflux 0.24.0, MLX 0.32.5, M5 Pro 24 GB, BF16 weights, `--low-ram`, seed 42, 4 steps, 1024x1024, guidance 1. The prompt and command are above.

One fresh-process run with weights cached and `HF_HUB_OFFLINE=1` took **10.65 s wall clock**, including model setup and image save, with 7.52 s reported for the four-step progress loop. The first download-inclusive run reported 12.3 s for that loop; its 1065 s wall time includes downloading and is not inference latency. Both outputs had identical RGB pixels. Peak MLX memory was 9.21 GB on each run. No per-stage timings or warm resident-server measurements yet; these are single observations, not a statistically stable benchmark. The custom attention kernel was not used.

See the [ablation results](experiments/RESULTS.md) and [framework implementation plan](docs/framework-plan.md).

Track [model coverage and blockers](experiments/MODEL_STATUS.md), including the interrupted Z-Image-Turbo smoke, before drawing cross-model conclusions.

## Experimental resident engine

`flux_engine` is a local sequential FLUX.2 Klein 4B JSONL adapter over mflux, with an optional bounded per-model prompt embedding cache. It is not a standalone backend. Run outside a GPU-restricted sandbox with cached official weights:

```sh
echo '{"prompt":"A ceramic fox", "seed":42, "output":"fox.png"}' | HF_HUB_OFFLINE=1 .venv312/bin/python -m flux_engine
.venv312/bin/python -m unittest discover -s tests -v
```

Set `--cache-mb 0` to disable caching. Keep the process alive to submit additional JSON lines. The adapter retains model components and can use substantially more memory than single-request `--low-ram`; see [measurements and limitations](experiments/RESULTS.md).

## Rust client and local Q4 checkpoints

The experimental Rust crate [`rust/flux-engine-client`](rust/flux-engine-client) starts the Python `flux_engine` worker and exchanges JSONL. It is **not** a native Rust MLX runtime; it currently supports only this Klein 4B adapter. Install the Python worker in a Python 3.12 environment, with the official model weights available, then:

```sh
.venv312/bin/pip install -e .
cargo test --offline --manifest-path rust/flux-engine-client/Cargo.toml
FLUX_ENGINE_PYTHON="$PWD/.venv312/bin/python" HF_HUB_OFFLINE=1 \
  cargo run --offline --manifest-path rust/flux-engine-client/Cargo.toml --example generate -- output.png
```

The example uses on-load Q4. To prepare and load an mflux-compatible saved Q4 model instead:

```sh
HF_HUB_OFFLINE=1 .venv312/bin/mflux-save --model flux2-klein-4b --quantize 4 \
  --path experiments/results/quantized/klein4b-q4
FLUX_ENGINE_PYTHON="$PWD/.venv312/bin/python" \
  FLUX_ENGINE_MODEL_PATH="$PWD/experiments/results/quantized/klein4b-q4" HF_HUB_OFFLINE=1 \
  cargo run --offline --manifest-path rust/flux-engine-client/Cargo.toml --example generate -- output.png
```

The saved checkpoint takes multiple gigabytes and is not included in this repository. Paths are local; use your existing Hugging Face authentication and accept any applicable model terms when acquiring weights. See [Q4 pilot results](experiments/RESULTS.md) and the [Neon review](docs/neon-review.md). The Python worker also exposes `--quantize` for on-load quantization and `--model-path` for saved mflux-compatible checkpoints; other quantization formats have not been verified.

A request may also set `"reuse_steps":[2]`: at those steps the engine repeats the previous transformer output instead of running it. It is **lossy** and off by default. In a 4-prompt, 1-seed pilot at 1024px it saved about 1.4 s on the saved Q4 model; layout and large text held, small details changed.

Start the worker with `--taef2` (install `pip install -e '.[taef2]'`) to decode with [TAEF2](https://huggingface.co/madebyollin/taef2) through [mlx-taef](https://github.com/IonDen/mlx-taef). It is **lossy** and off by default: decode took 0.12 s against 1.50 s for the full VAE (M5 Pro, 1024px), with slightly more saturated colours. End to end on the saved Q4 model (6 alternating runs in one process, one prompt): 9.71 s default, 8.24 s with `--taef2`, 6.21 s with `--taef2` and `"reuse_steps":[2]`.

The client is a sequential prototype. `Client::spawn` starts a process but does not wait for model readiness; `request` blocks without a timeout, and `shutdown` waits for the worker to exit. It has no model registry, network API, production concurrency, or crash recovery yet.

For FLUX.2 Klein, JSONL requests default to the model's 4-step path. An explicit `"steps":3` selects an **experimental lossy** 3-step schedule; the model has not been retrained for it and quality has not been validated across tasks. The optional `--retain-mlx-cache` flag reproduces an allocator experiment that was slower in our pilot; it is off by default. See the [paired results](experiments/RESULTS.md).

[Neon component-by-component review and Q4 QKV audit](docs/neon-layer-review.md) records six separate reviews, source-checked existing fusion, and a bounded next experiment.

See the [25-block projection coverage](docs/blocks-coverage.md) for measured Q4 projection tests and remaining layer work.

[Q4 stage coverage](docs/stage-coverage.md) records attention, single-block QK norm/RoPE and output-projection experiments and their limits.
