#!/usr/bin/env python3
"""Step reuse probes for Ideogram 4.6 dev and Krea 2 Turbo (needs mflux 0.25 and a saved MLX model).

Set MODEL=krea2 for Krea 2; SEED changes the seed.

ARM is `base`, `steps9` (fewer steps), `reuse:4,6` (repeat the last velocity at those steps)
or `linear:4,6` (extrapolate from the last two computed velocities). One arm per process.

    ideogram_probe.py ARM MODEL_DIR OUT_DIR [SIZE]
    ideogram_probe.py report OUT_DIR
"""
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw

SEED = int(os.environ.get("SEED", 42))
PROMPTS = {
    "typography": "A vintage travel poster with the headline 'VISIT THE MOUNTAINS' in bold serif letters and the small line 'open all year' below",
    "neon": "A busy street market at night with neon signs reading 'OPEN' and 'NOODLES'",
    "photo": "A photorealistic portrait of an elderly fisherman mending a blue net on a wooden dock at golden hour",
    "counting": "Exactly four white ceramic mugs in a row on a shelf, each with a different fruit painted on it",
}
TEXT = {"typography": ["visit the mountains", "open all year"], "neon": ["open", "noodles"]}


def step_cache(predict, skip, linear, log):
    """Wrap a per-request velocity predictor; make a new one for every image."""
    computed, calls = [], []

    def inner(**kw):
        step = len(calls)
        calls.append(step)
        start = time.perf_counter()
        if step in skip and computed:
            index, velocity = computed[-1]
            if linear and len(computed) > 1:
                before, older = computed[-2]
                velocity = velocity + (velocity - older) * ((step - index) / (index - before))
        else:
            velocity = predict(**kw)
            mx.eval(velocity)
            change = None
            if computed:
                last = computed[-1][1]
                change = float(mx.linalg.norm(velocity - last) / mx.linalg.norm(last))
            computed.append((step, velocity))
            log.append({"step": step, "seconds": time.perf_counter() - start, "change": change})
        return velocity

    return inner


def load_ideogram(model_dir, size):
    from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder import Ideogram46PromptEncoder
    from mflux.models.ideogram4_6.variants.txt2img.ideogram4_6 import Ideogram46

    model = Ideogram46(model_path=model_dir)
    for prompt in PROMPTS.values():
        tokens = Ideogram46PromptEncoder.tokenize(model.tokenizers["ideogram4_6"], prompt, add_generation_prompt=True)
        inputs = Ideogram46PromptEncoder.build_inputs(
            tokens, height=size, width=size, ref_in_channels=model.transformer.config.ref_in_channels,
            ref_latents=None, ref_positions=None)
        model.prompt_cache[prompt] = Ideogram46PromptEncoder.encode_prompt(model.text_encoder, inputs)
        mx.eval(model.prompt_cache[prompt])
    return model


def load_krea2(model_dir, size):
    from mflux.models.krea2.variants.txt2img.krea2 import Krea2

    # With mlx 0.32.5 the compiled Q4 transformer returned NaN from the third image of a process on.
    mx.disable_compile()
    model = Krea2(model_path=model_dir)
    for prompt in PROMPTS.values():
        mx.eval(model._encode_prompts(prompt=prompt, negative_prompt=None, guidance=1.0)[0])
    return model


def run(arm, model_dir, out_dir, size="512"):
    name_of_model = os.environ.get("MODEL", "ideogram")
    size, out = int(size), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    kind, _, value = arm.partition(":")
    steps = int(kind[5:]) if kind.startswith("steps") else {"ideogram": 12, "krea2": 8}[name_of_model]
    skip = {int(s) for s in value.split(",")} if value else set()

    model = {"ideogram": load_ideogram, "krea2": load_krea2}[name_of_model](model_dir, size)
    # The text encoder and the transformer do not fit comfortably together.
    model.text_encoder = None
    mx.clear_cache()

    log, latents = [], {}
    original_predict = model._predict
    model._predict = lambda *args: step_cache(original_predict(*args), skip, kind == "linear", log)
    if name_of_model == "ideogram":
        from mflux.models.ideogram4_6.latent_creator import Ideogram46LatentCreator
        unpack = Ideogram46LatentCreator.unpack_latents
    records = {}
    for name, prompt in PROMPTS.items():
        if name_of_model == "ideogram":
            def capture(z, height, width):
                latents[name] = unpack(z, height, width)
                mx.eval(latents[name])
                return latents[name]

            Ideogram46LatentCreator.unpack_latents = capture
        log.clear()
        start = time.perf_counter()
        image = model.generate_image(seed=SEED, prompt=prompt, num_inference_steps=steps, width=size, height=size)
        image.image.save(out / f"{arm}-{name}.png")
        records[name] = {"seconds": time.perf_counter() - start, "steps": list(log)}
        print(arm, name, f"{records[name]['seconds']:.1f}s", flush=True)
    if latents:
        mx.save_safetensors(str(out / f"{arm}.latents.safetensors"), latents)
    (out / f"{arm}.json").write_text(json.dumps(records, indent=2) + "\n")


def report(out_dir):
    import lpips
    import torch
    from ocrmac import ocrmac

    out = Path(out_dir)
    loss = lpips.LPIPS(net="alex", verbose=False)

    def tensor(path):
        return torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), np.float32)).permute(2, 0, 1)[None] / 127.5 - 1

    def clean(text):
        return "".join(c for c in text.lower() if c.isalnum())

    arms = sorted((p.stem for p in out.glob("*.json")), key=lambda a: (a != "base", a))
    for arm in arms:
        records = json.loads((out / f"{arm}.json").read_text())
        # Median step x computed steps: the first steps of each image are dominated by paging.
        step = float(np.median([s["seconds"] for r in records.values() for s in r["steps"]]))
        computed = len(next(iter(records.values()))["steps"])
        with torch.no_grad():
            distance = [loss(tensor(out / f"{arm}-{n}.png"), tensor(out / f"base-{n}.png")).item() for n in records]
        kept = total = 0
        for name, lines in TEXT.items():
            found = clean(" ".join(t for t, _, _ in ocrmac.OCR(str(out / f"{arm}-{name}.png")).recognize()))
            kept += sum(clean(line) in found for line in lines)
            total += len(lines)
        print(f"{arm:14} computed={computed:2} step={step:.2f}s denoise={step * computed:5.1f}s lpips={np.mean(distance):.3f} "
              f"worst={max(distance):.3f} text={kept}/{total}")
    sheet = Image.new("RGB", (512 * len(PROMPTS), 532 * len(arms)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, arm in enumerate(arms):
        draw.text((8, 532 * row + 4), arm, fill="black")
        for column, name in enumerate(PROMPTS):
            sheet.paste(Image.open(out / f"{arm}-{name}.png").resize((512, 512)), (512 * column, 532 * row + 20))
    sheet.save(out / "sheet.jpg", quality=92)


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else run(*sys.argv[1:])
