#!/usr/bin/env python3
"""Experimental worker for the rejected single-block BF16 QK norm candidate.

Only a research harness; production engine remains unchanged. It monkeypatches
one instance's 20 single-block norms after loading the model. Use with --model-path
for the saved Q4 Klein checkpoint. Pixel output can change.
"""
import mlx.core as mx
from mlx import nn
from flux_engine.engine import KleinEngine
from flux_engine.__main__ import main

class ExperimentalBF16QKNorm(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.weight = original.weight
        self.eps = original.eps
    def __call__(self, x):
        return mx.fast.rms_norm(x.astype(mx.bfloat16), self.weight, self.eps)

_original_init = KleinEngine.__init__
def _experimental_init(self, *args, **kwargs):
    _original_init(self, *args, **kwargs)
    for block in self.model.transformer.single_transformer_blocks:
        block.attn.norm_q = ExperimentalBF16QKNorm(block.attn.norm_q)
        block.attn.norm_k = ExperimentalBF16QKNorm(block.attn.norm_k)
KleinEngine.__init__ = _experimental_init
if __name__ == '__main__': main()
