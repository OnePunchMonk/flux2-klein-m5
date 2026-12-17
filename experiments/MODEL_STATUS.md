# Model coverage status

The requested target is ten DiT models. Do not treat an installed CLI or a downloaded checkpoint as model support. Each model needs an exact revision and license, a completed generation, correctness/quality reference, measured end-to-end latency and memory, and tested optimizations. A cross-model performance ranking must account for differing architectures, settings and output quality.

| Model | Status | Evidence and next gate |
|---|---|---|
| FLUX.2-klein-4B distilled | End-to-end baseline and experimental prompt-cache pilot | 1024px BF16 mflux generation; repeated-prompt cache diagnostic only. Not an independent production serving engine. |
| Z-Image-Turbo | BF16 smoke blocked by memory pressure | 512px, 8 steps, low-RAM run reached step 1/8; severe slowdown, interrupted at about 119 s; MLX peak 24.98 GB, process peak footprint 25.36 GB. No completed image or valid timing. Investigate prequantized weights and bounded memory before retry. |
| Models 3-10 | Not selected or tested | Exact list and image/video scope are pending. |

The Z-Image run is not evidence of inherent model speed and is not comparable to the 1024px Klein run. No system-wide swap delta was captured for that run. The reported peak is an allocation statistic, not proof that the 24 GB machine physically held that many resident bytes.
