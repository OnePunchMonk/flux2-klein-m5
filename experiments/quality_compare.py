#!/usr/bin/env python3
"""Pixel diagnostics for paired BF16 and Q4 images; not a perceptual quality metric."""
import json, math
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
bf16=ROOT/'experiments/results/resident-suite'
q4=ROOT/'experiments/results/allocator-suite'
rows=[]
for p in range(2):
    for i,seed in enumerate([42,43,42]):
        name=f'off-p{p}-r{i}.png'
        x=np.asarray(Image.open(bf16/name).convert('RGB'),dtype=np.float32)
        y=np.asarray(Image.open(q4/name).convert('RGB'),dtype=np.float32)
        if x.shape!=y.shape: raise ValueError('mismatched image shapes')
        diff=x-y; mse=float(np.mean(diff*diff))
        rows.append({'prompt_index':p,'seed':seed,'iteration':i,'rmse':math.sqrt(mse),
                     'psnr_db':10*math.log10(255**2/mse) if mse else None,
                     'max_abs_8bit':float(np.max(np.abs(diff)))})
print(json.dumps({'pairs':rows,'note':'Pixel differences are not perceptual quality or prompt adherence.'},indent=2))
