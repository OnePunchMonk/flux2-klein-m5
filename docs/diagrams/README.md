# Reading guide

1. **[Before: current mflux path](01-current.png)** ([editable](01-current.excalidraw)) follows the installed mflux 0.24.0 request and the Python/MLX process boundary. The four denoising steps and block shapes are model facts; see the project README for the measured 1024px baseline.
2. **[After: proposed staged design](02-proposed.png)** ([editable](02-proposed.excalidraw)) shows target ownership and lifetimes. It is a design, not a claim that hard eviction, fused GEMMs, quantization, or cache have been implemented or validated.

3. **[Single-block LLD](03-single-block.png)** ([editable](03-single-block.excalidraw)) traces LayerNorm, the QKV/MLP split, attention, SwiGLU and the residual using the corrected shapes.

4. **[Resident prompt-cache LLD](04-resident-cache.png)** ([editable](04-resident-cache.excalidraw)) shows the experimental resident engine, bounded prompt cache, one 1024px pair and validation limits.

5. **[Rust + MLX worker LLD](05-rust-mlx.png)** ([editable](05-rust-mlx.excalidraw)) shows the experimental client, worker, and quantized checkpoint paths.

6. **[3-step trade-off LLD](06-steps-tradeoff.png)** ([editable](06-steps-tradeoff.excalidraw)) shows the experimental schedule and its limited Q4 pilot.

7. **[25-block projection audit](07-block-audit.png)** ([editable](07-block-audit.excalidraw)) summarizes the projection-only checks and measured limits.

8. **[Attention and QK norm audit](08-stage-audit.png)** ([editable](08-stage-audit.excalidraw)) compares isolated stage results with the full-pipeline pilot.

9. **[Where the time goes](09-klein-pipeline.png)** ([editable](09-klein-pipeline.excalidraw)) shows the request path, the two opt-in lossy speedups and their measured 1024px timings.

10. **[Speed ideas tried](10-klein-ideas.png)** ([editable](10-klein-ideas.excalidraw)) lists every idea by stage, kept or rejected, with the reason.

PNG previews were rendered with a local fallback after the skill renderer could not load its external module; they were visually inspected.

Open an `.excalidraw` file in Excalidraw to edit. Solid arrows show the request/data flow. Stage releases must wait for outstanding GPU work, and a Python reference disappearing alone does not prove that physical memory was reclaimed.

Sources: installed `mflux/models/flux2/variants/txt2img/flux2_klein.py`, `flux2_initializer.py`, `prompt_encoder.py`; [official model implementation](https://github.com/black-forest-labs/flux2/blob/main/src/flux2/model.py) and [config](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/main/transformer/config.json). Current kernel code is `../../attention.py`.
