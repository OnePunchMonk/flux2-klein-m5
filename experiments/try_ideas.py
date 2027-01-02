#!/usr/bin/env python3
"""A/B one latency idea against saved-Q4 Klein via runtime patches; engine code is unchanged.

Run one variant per process:  try_ideas.py VARIANT TAG
Summarise all runs:           try_ideas.py report
Compare decoders only:        try_ideas.py decoders
The `taef2` variant needs the `taef2` extra.
"""
import json
import math
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "experiments/results/ideas"
MODEL = ROOT / "experiments/results/quantized/klein4b-q4"
PROMPTS = {
    "fox": "A red ceramic fox on a wooden table, soft daylight",
    "sign": "A shop window with a hand painted sign that reads OPEN SUNDAYS, rainy street",
    "face": "Close-up portrait of an elderly fisherman with a grey beard, golden hour, sharp detail",
    "count": "Exactly three blue paper boats and one yellow duck floating in a white bathtub, top view",
}
VARIANTS = ["base", "small_decoder", "taef2", "vae_async", "vae_strip512",
            "small_text", "trim_text", "lowres_step0",
            "reuse_step2", "linear_step2", "tome25", "tome50"]


def merged_attention(attn, ratio, text=512):
    """ToMe-style: attend over fewer image tokens, then copy each result back to its merged sources."""
    def run(x, rope, **kwargs):
        n = x.shape[1] - text  # square image grid, batch of one
        grid = np.arange(n).reshape(math.isqrt(n), -1)
        anchors = grid[::2, ::2].ravel()
        dst, src = mx.array(anchors), mx.array(np.setdiff1d(grid, anchors))
        image = x[0, text:].astype(mx.float32)
        unit = image / mx.linalg.norm(image, axis=1, keepdims=True)
        similarity = unit[src] @ unit[dst].T
        best, order = mx.argmax(similarity, axis=1), mx.argsort(-mx.max(similarity, axis=1))
        merged, kept = order[:int(ratio * n)], order[int(ratio * n):]
        keep = mx.concatenate([dst, src[kept]])
        slot = mx.zeros(n, mx.int32)
        slot[keep] = mx.arange(keep.size)
        slot[src[merged]] = best[merged]  # anchors come first in keep
        total = mx.zeros((keep.size, x.shape[2])).at[slot].add(image)
        count = mx.zeros((keep.size, 1)).at[slot].add(mx.ones((n, 1)))
        small = mx.concatenate([x[0, :text], (total / count).astype(x.dtype)])[None]
        rows = mx.concatenate([mx.arange(text), text + keep])
        out = attn(small, (rope[0][rows], rope[1][rows]), **kwargs)
        return mx.concatenate([out[:, :text], out[:, text:][:, slot]], axis=1)

    return run


def patch(variant, model, state):
    """Apply one idea to an already constructed engine model."""
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
    from mflux.models.flux2.model.flux2_text_encoder.prompt_encoder import Flux2PromptEncoder
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE

    if variant == "small_decoder":
        from mflux.models.flux2.model.flux2_vae.small_decoder import Flux2SmallDecoderLoader
        model.vae = Flux2SmallDecoderLoader.with_small_decoder(model.vae, bits=model.bits)
        model.small_decoder = True
    elif variant == "small_text":
        from mflux.models.flux2.model.flux2_text_encoder.small_text_encoder import Flux2SmallTextEncoder
        model.text_encoder = Flux2SmallTextEncoder.load(bits=model.bits)
        model.small_text_encoder = True
    elif variant == "taef2":
        from flux_engine.engine import use_taef2
        use_taef2(model.vae)
    elif variant == "vae_async":
        def queued(x):
            mx.async_eval(x)
            return x

        VAEBlockDecoder._evaluated = staticmethod(queued)
    elif variant == "vae_strip512":
        VAEBlockDecoder.STRIP_ROWS = 512
    elif variant == "trim_text":
        original = Flux2PromptEncoder._get_qwen3_prompt_embeds

        def trimmed(prompt, tokenizer, text_encoder, max_sequence_length, hidden_state_layers):
            used = int(tokenizer.tokenize(prompt=prompt, max_length=max_sequence_length).attention_mask.sum())
            state["tokens"] = min(max_sequence_length, 64 * math.ceil(used / 64))
            return original(prompt, tokenizer, text_encoder, state["tokens"], hidden_state_layers)

        Flux2PromptEncoder._get_qwen3_prompt_embeds = staticmethod(trimmed)
    elif variant in ("reuse_step2", "linear_step2"):
        from experiments.ideogram_probe import step_cache
        original_predict = model._predict
        model._predict = lambda transformer: step_cache(
            original_predict(transformer), {2}, variant.startswith("linear"), [])
    elif variant.startswith("tome"):
        for block in model.transformer.single_transformer_blocks:
            block.attn = merged_attention(block.attn, int(variant[4:]) / 100)
    elif variant == "lowres_step0":
        original_predict = model._predict

        def make_predict(transformer):
            predict = original_predict(transformer)
            calls = []

            def inner(**kw):
                calls.append(1)
                if len(calls) > 1:
                    return predict(**kw)
                # Step 0 at 768px, then lift the clean estimate to 1024px. Sigma is 1 here, so
                # returning (noise - x0) makes the scheduler produce s1*noise + (1-s1)*x0.
                low, low_ids, h, w = Flux2LatentCreator.prepare_packed_latents(state["seed"], 768, 768, 1)
                x0 = low - predict(**{**kw, "latents": low, "latent_ids": low_ids})
                x0 = Flux2VAE._unpatchify_latents(x0.transpose(0, 2, 1).reshape(1, -1, h, w))
                x0 = nn.Upsample(4 / 3, mode="linear", align_corners=False)(x0.transpose(0, 2, 3, 1))
                x0 = Flux2LatentCreator.patchify_latents(x0.transpose(0, 3, 1, 2))
                return kw["latents"] - Flux2LatentCreator.pack_latents(x0)

            return inner

        model._predict = make_predict


def run(variant, tag):
    from flux_engine.engine import KleinEngine

    OUT.mkdir(parents=True, exist_ok=True)
    engine = KleinEngine(cache_bytes=0, model_path=str(MODEL))
    state = {"seed": 42}
    patch(variant, engine.model, state)
    # mflux never overwrites: it would save name_1.png and leave the stale image for report().
    for stale in [*OUT.glob(f"{variant}-*.png"), *OUT.glob("warmup*.png")]:
        stale.unlink()
    vae_seconds = []
    decode = engine.model.vae.decode_packed_latents

    def timed_decode(*args, **kwargs):
        start = time.perf_counter()
        image = decode(*args, **kwargs)
        mx.eval(image)
        vae_seconds.append(time.perf_counter() - start)
        return image

    engine.model.vae.decode_packed_latents = timed_decode
    engine.generate(prompt=PROMPTS["fox"], seed=42, output=OUT / "warmup.png")
    records = []
    for name, prompt in PROMPTS.items():
        result = engine.generate(prompt=prompt, seed=42, output=OUT / f"{variant}-{name}.png")
        records.append({"prompt": name, "seconds": result["generation_seconds"],
                        "vae_seconds": vae_seconds[-1], "peak_bytes": result["peak_mlx_bytes"],
                        "text_tokens": state.get("tokens")})
        print(variant, tag, name, f"{result['generation_seconds']:.3f}", flush=True)
    (OUT / f"run-{variant}-{tag}.json").write_text(json.dumps(records, indent=2) + "\n")


def decoders(rounds=7):
    """Time every decoder on one identical latent, alternating, so machine drift hits all arms."""
    from flux_engine.engine import KleinEngine
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    engine = KleinEngine(cache_bytes=0, model_path=str(MODEL))
    model, captured = engine.model, []
    full = model.vae
    original = full.decode_packed_latents
    full.decode_packed_latents = lambda x, tiling_config=None: captured.append(x) or original(x, tiling_config)
    engine.generate(prompt=PROMPTS["sign"], seed=42, output=OUT / "warmup.png")
    latent = captured[0]
    mx.eval(latent)
    full.decode_packed_latents = original

    stock = (VAEBlockDecoder.__dict__["_evaluated"], VAEBlockDecoder.STRIP_ROWS)
    arms = {"base": original}
    for variant in ("small_decoder", "taef2"):
        model.vae = full
        if variant == "taef2":
            model.vae = type(full)()  # patch() replaces a method, so give it its own instance
        patch(variant, model, {})
        arms[variant] = model.vae.decode_packed_latents
    model.vae = full
    seconds = {name: [] for name in [*arms, "vae_async", "vae_strip512"]}
    for i in range(rounds + 1):
        order = list(seconds)
        for name in order if i % 2 else order[::-1]:
            VAEBlockDecoder._evaluated, VAEBlockDecoder.STRIP_ROWS = stock
            if name not in arms:
                patch(name, model, {})
            mx.clear_cache()
            mx.reset_peak_memory()
            start = time.perf_counter()
            mx.eval(arms.get(name, original)(latent))
            if i:  # round 0 is warmup
                seconds[name].append((time.perf_counter() - start, mx.get_peak_memory()))
    for name, values in seconds.items():
        times = [t for t, _ in values]
        print(f"{name:14} n={len(times)} median={statistics.median(times):.3f} "
              f"range={min(times):.3f}-{max(times):.3f} peakGB={max(m for _, m in values) / 1e9:.2f}")


def report():
    def pixels(variant, name):
        return np.asarray(Image.open(OUT / f"{variant}-{name}.png").convert("RGB"), dtype=np.float64)

    done = [v for v in VARIANTS if list(OUT.glob(f"run-{v}-*.json"))]
    base = None
    for variant in done:
        runs = [r for p in sorted(OUT.glob(f"run-{variant}-*.json")) for r in json.loads(p.read_text())]
        seconds = statistics.median(r["seconds"] for r in runs)
        vae = statistics.median(r["vae_seconds"] for r in runs)
        base = base or seconds
        psnr = []
        for name in PROMPTS:
            error = np.mean((pixels(variant, name) - pixels("base", name)) ** 2)
            psnr.append("same" if error == 0 else f"{10 * math.log10(255**2 / error):.1f}")
        print(f"{variant:14} n={len(runs)} total={seconds:.3f} saved={base - seconds:+.3f} vae={vae:.3f} "
              f"peakGB={max(r['peak_bytes'] for r in runs) / 1e9:.2f} psnr={psnr}")
    sheet = Image.new("RGB", (512 * len(PROMPTS), 532 * len(done)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, variant in enumerate(done):
        draw.text((8, 532 * row + 4), variant, fill="black")
        for column, name in enumerate(PROMPTS):
            image = Image.open(OUT / f"{variant}-{name}.png").resize((512, 512))
            sheet.paste(image, (512 * column, 532 * row + 20))
    sheet.save(OUT / "sheet.jpg", quality=92)


if __name__ == "__main__":
    command = {"report": report, "decoders": decoders}.get(sys.argv[1])
    command() if command else run(*sys.argv[1:])
