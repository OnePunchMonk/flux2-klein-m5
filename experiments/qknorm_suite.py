#!/usr/bin/env python3
"""Saved-Q4 single-block QK norm precision A/B; excludes image save/init."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from PIL import Image
import numpy as np
import math

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments/results/qknorm-suite'
MODEL = ROOT / 'experiments/results/quantized/klein4b-q4'
PROMPTS = ['A red ceramic fox on a wooden table, soft daylight',
           'A blue paper boat floating in a rain puddle, city reflections']
SEEDS = [42, 43]

def system_sample():
    def cmd(*args):
        p = subprocess.run(args, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else None
    return {'swapusage':cmd('/usr/sbin/sysctl', '-n', 'vm.swapusage'),
            'vm_stat':cmd('/usr/bin/vm_stat')}

def run_arm(name, candidate):
    requests = []
    for p_idx, prompt in enumerate(PROMPTS):
        for idx, seed in enumerate(SEEDS):
            requests.append({'prompt':prompt, 'seed':seed, 'width':1024, 'height':1024,
                             'steps':4,'output':str(OUT / f'{name}-p{p_idx}-r{idx}.png')})
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1')
    cmd = ['/usr/bin/time','-l',str(ROOT/'.venv312/bin/python'),'-m','flux_engine','--cache-mb','0','--model-path',str(MODEL)]
    if candidate:
        cmd[3:5] = [str(ROOT/'experiments/qknorm_worker.py')]
    print('Running',name,flush=True)
    before = system_sample(); start = time.monotonic()
    p = subprocess.run(cmd, input=''.join(json.dumps(x)+'\n' for x in requests), text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT, env=env, timeout=900)
    elapsed = time.monotonic()-start; after = system_sample()
    (OUT/f'{name}.log').write_text(p.stderr)
    if p.returncode: raise RuntimeError(f'{name} exited {p.returncode}; see {name}.log')
    lines = [json.loads(x) for x in p.stdout.splitlines() if x.strip()]
    if len(lines) != len(requests) or not all(x.get('ok') for x in lines):
        raise RuntimeError(f'{name}: expected {len(requests)} successful JSON responses: {p.stdout}')
    match = re.search(r'(\d+)\s+peak memory footprint', p.stderr)
    return {'arm':name, 'total_process_seconds':elapsed, 'requests':requests, 'responses':lines,
            'peak_process_footprint_bytes':int(match.group(1)) if match else None,
            'system_before':before,'system_after':after}

def main():
    if not MODEL.is_dir(): raise SystemExit('create local saved Q4 checkpoint first')
    OUT.mkdir(parents=True, exist_ok=True)
    # Fixed arm ordering is a limitation.
    arms = [run_arm('off',False),run_arm('on',True)]
    metrics=[]
    for i,(a,b) in enumerate(zip(arms[0]['requests'], arms[1]['requests'])):
        x=np.asarray(Image.open(a['output']).convert('RGB'),dtype=np.float32)
        y=np.asarray(Image.open(b['output']).convert('RGB'),dtype=np.float32)
        mse=float(np.mean((x-y)**2))
        row={'case':i,'psnr_db':10*math.log10(255**2/mse) if mse else None,
             'rmse':math.sqrt(mse),'identical':mse==0}
        metrics.append(row)
        print(json.dumps(row),flush=True)
    output={'model':'black-forest-labs/FLUX.2-klein-4B', 'resolution':[1024,1024],
            'steps':[4,4], 'precision':'saved mflux Q4', 'arms':arms,'pixel_diagnostics':metrics,
            'note':'Two prompts, seeds 42/43, no prompt cache, baseline then single-block BF16 QK norm. Pixel metrics are not perceptual quality.'}
    (OUT/'suite.json').write_text(json.dumps(output,indent=2)+'\n')
    return 0
if __name__ == '__main__': sys.exit(main())
