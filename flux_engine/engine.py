"""Experimental resident FLUX.2 Klein 4B adapter over mflux, not a standalone backend."""
import threading
import time
from pathlib import Path
import mlx.core as mx
from mflux.callbacks.instances.memory_saver import MemorySaver
from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
from .cache import BoundedCache, reuse_steps as reuse_outputs


def _arrays(value):
    if isinstance(value, mx.array):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _arrays(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _arrays(item)

class _CachedKlein(Flux2Klein):
    def __init__(self, cache_bytes, quantize=None, model_path=None):
        super().__init__(quantize=quantize, model_path=model_path)
        # Each cache is owned by one immutable model instance; it cannot be reused
        # across checkpoints, encoders, quantization modes, or adapter changes.
        self._prompt_cache = BoundedCache(cache_bytes, max_entries=16)
        self._last_cache_hit = False
        self._reuse_steps = frozenset()

    def _predict(self, transformer):
        return reuse_outputs(Flux2Klein._predict(transformer), self._reuse_steps)

    def _encode_prompt_pair(self, *, prompt, negative_prompt, guidance):
        key = (prompt, negative_prompt, guidance)
        def build():
            value = super(_CachedKlein, self)._encode_prompt_pair(
                prompt=prompt, negative_prompt=negative_prompt, guidance=guidance)
            arrays = list(_arrays(value))
            if arrays:
                mx.eval(*arrays)
            return value
        value, self._last_cache_hit = self._prompt_cache.get_or_compute(
            key, build, lambda x: sum(a.nbytes for a in _arrays(x)))
        return value

class _ResidentMemorySaver(MemorySaver):
    """Experimental: retain the bounded allocator cache after each request."""
    def call_after_loop(self, seed, prompt, latents, config):
        self.peak_memory = mx.get_peak_memory()

def use_taef2(vae):
    """Decode with the TAEF2 tiny autoencoder instead of the full VAE decoder (lossy)."""
    from mlx_taef import TAEF2
    taef = TAEF2.from_pretrained(include_encoder=False, dtype=mx.bfloat16)

    def decode(packed_latents, tiling_config=None):
        latents = vae._unpatchify_latents(packed_latents).transpose(0, 2, 3, 1)
        # ImageUtil.to_image expects NCHW in [-1, 1].
        return taef.decode(latents).transpose(0, 3, 1, 2) * 2 - 1

    vae.decode_packed_latents = decode

class KleinEngine:
    """One fixed BF16 Klein model; sequential requests, exact-prompt cache only."""
    def __init__(self, *, cache_bytes=64_000_000, quantize=None, model_path=None, retain_mlx_cache=False, taef2=False):
        if quantize not in (None, 3, 4, 5, 6, 8):
            raise ValueError('quantize must be 3, 4, 5, 6 or 8')
        self._lock = threading.Lock()
        self._retain_mlx_cache = retain_mlx_cache
        self.model = _CachedKlein(cache_bytes, quantize=quantize, model_path=model_path)
        self._taef2 = taef2
        if taef2:
            use_taef2(self.model.vae)
        # This is a resident mode, not the single-request mflux --low-ram policy.
        saver = _ResidentMemorySaver if retain_mlx_cache else MemorySaver
        self.model.callbacks.register(saver(
            model=self.model, keep_transformer=True, keep_text_encoder=True,
            cache_limit_bytes=1_000_000_000, num_seeds=2))

    def generate(self, *, prompt, seed, output, width=1024, height=1024, steps=4,
                 reuse_steps=()):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('prompt must be non-empty')
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError('seed must be an integer')
        if not isinstance(steps, int) or isinstance(steps, bool) or steps not in (3, 4):
            raise ValueError('steps must be 3 or 4')
        if any(not isinstance(n, int) or isinstance(n, bool) or n < 64 or n % 16 for n in (width, height)):
            raise ValueError('width and height must be multiples of 16 and at least 64')
        if not isinstance(reuse_steps, (list, tuple)) or any(
                not isinstance(n, int) or isinstance(n, bool) or not 0 < n < steps for n in reuse_steps):
            raise ValueError('reuse_steps must list step indices from 1 to steps - 1')
        with self._lock:
            self.model._reuse_steps = frozenset(reuse_steps)
            start = time.perf_counter()
            image = self.model.generate_image(seed=seed, prompt=prompt, width=width,
                                              height=height, num_inference_steps=steps, guidance=1.0)
            generation_seconds = time.perf_counter() - start
            path = Path(output)
            image.save(path=str(path))
            return {'output': str(path), 'generation_seconds': generation_seconds,
                    'cache_hit': self.model._last_cache_hit,
                    'steps': steps,
                    'reuse_steps': sorted(self.model._reuse_steps),
                    'quantization_bits': self.model.bits,
                    'taef2': self._taef2,
                    'retain_mlx_cache': self._retain_mlx_cache,
                    'cache': self.model._prompt_cache.stats(),
                    'peak_mlx_bytes': mx.get_peak_memory()}
