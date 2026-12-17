#!/usr/bin/env python3
"""Instrument mflux FLUX.2 CLI in-process; forced synchronization adds overhead.

Example: HF_HUB_OFFLINE=1 python experiments/profile_resident.py --width 512 ...
This intentionally preserves the CLI and asks for two seeds so text encoder and DiT
remain resident. Timings are diagnostic, not comparable to an uninstrumented run.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path
import mlx.core as mx
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
from mflux.models.flux2.cli.flux2_generate import main

records = []

def evaluate(value):
    if isinstance(value, mx.array): mx.eval(value)
    elif isinstance(value, (list, tuple)):
        for x in value: evaluate(x)
    elif isinstance(value, dict):
        for x in value.values(): evaluate(x)

def wrap(cls, name, label):
    original = getattr(cls, name)
    def wrapped(*args, **kwargs):
        start = time.perf_counter()
        result = original(*args, **kwargs)
        evaluate(result)
        records.append({'stage': label, 'seconds': round(time.perf_counter() - start, 6),
                        'mlx_active_bytes': mx.get_active_memory(),
                        'mlx_peak_bytes': mx.get_peak_memory()})
        return result
    setattr(cls, name, wrapped)

wrap(Flux2Klein, '__init__', 'model_init')
original_encode = Flux2Klein._encode_prompt_pair
prompt_cache = {}
def timed_encode(self, *args, **kwargs):
    start = time.perf_counter()
    enabled = os.environ.get('FLUX_PROFILE_PROMPT_CACHE') == '1'
    # This diagnostic runs one fixed model, tokenizer and configuration in-process.
    key = (kwargs.get('prompt'), kwargs.get('negative_prompt'), kwargs.get('guidance'))
    hit = enabled and key in prompt_cache
    result = prompt_cache[key] if hit else original_encode(self, *args, **kwargs)
    evaluate(result)
    if enabled and not hit: prompt_cache[key] = result
    records.append({'stage': 'prompt_encode', 'seconds': round(time.perf_counter() - start, 6),
                    'cache_hit': hit, 'mlx_active_bytes': mx.get_active_memory(),
                    'mlx_peak_bytes': mx.get_peak_memory()})
    return result
Flux2Klein._encode_prompt_pair = timed_encode
wrap(Flux2VAE, 'decode_packed_latents', 'vae_decode')
wrap(Flux2Klein, 'generate_image', 'request')
original_predict = Flux2Klein._predict

def timed_predict(*args, **kwargs):
    predict = original_predict(*args, **kwargs)
    def inner(*a, **kw):
        start = time.perf_counter()
        noise = predict(*a, **kw)
        mx.eval(noise)
        records.append({'stage':'dit_prediction', 'seconds':round(time.perf_counter()-start, 6),
                        'mlx_active_bytes':mx.get_active_memory(), 'mlx_peak_bytes':mx.get_peak_memory()})
        return noise
    return inner
Flux2Klein._predict = staticmethod(timed_predict)

output = Path('experiments/results/resident-profile.json')
output.parent.mkdir(parents=True, exist_ok=True)
try:
    main()
finally:
    output.write_text(json.dumps({'note':'Diagnostic timing with additional mx.eval synchronization; see CLI arguments.',
                                  'argv':sys.argv[1:], 'prompt_cache_enabled':os.environ.get('FLUX_PROFILE_PROMPT_CACHE') == '1', 'records':records}, indent=2)+'\n')
    print(f'Profile written to {output}', flush=True)
