#!/usr/bin/env python3
"""Fresh-process matched mflux ablations; keeps raw logs and generated images local."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'experiments' / 'results'
VARIANTS = {
    'baseline': ['--low-ram'],
    'fp16_compute': ['--low-ram', '--compute-precision', 'float16'],
    'quant4': ['--low-ram', '--quantize', '4'],
    'no_low_ram': [],
}
PROMPT = 'A red ceramic fox on a wooden table, soft daylight'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--output-dir', type=Path, default=ROOT / 'experiments' / 'results')
    args = ap.parse_args()
    if args.repeats < 1: ap.error('--repeats must be positive')
    global OUT
    OUT = args.output_dir.resolve()
    if not OUT.is_relative_to(ROOT): ap.error("output directory must be inside project")
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONUNBUFFERED='1')
    binary = ROOT / '.venv312/bin/mflux-generate-flux2'
    records = []
    for rep in range(args.repeats):
        for name in args.variants:
            path = OUT / f'{name}-{rep}.png'
            path.unlink(missing_ok=True)
            cmd = ['/usr/bin/time', '-l', str(binary), '--model', 'flux2-klein-4b',
                   '--prompt', PROMPT, '--seed', '42', '--width', '1024', '--height', '1024',
                   '--steps', '4', '--guidance', '1', '--output', str(path)] + VARIANTS[name]
            print(f'START {name} repeat={rep}', flush=True)
            start = time.monotonic()
            try:
                proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, timeout=600)
                output, code = proc.stdout, proc.returncode
            except subprocess.TimeoutExpired as e:
                output = (e.stdout or b'').decode(errors='replace') if isinstance(e.stdout, bytes) else (e.stdout or '')
                code = 124
            elapsed = time.monotonic() - start
            if code == 0 and not path.is_file():
                output += '\nERROR: process exited successfully without producing an image\n'
                code = 1
            (OUT / f'{name}-{rep}.log').write_text(output)
            # Last tqdm summary carries wall seconds for the full denoising loop.
            loop = re.findall(r'4/4 \[([^\]]+)\]', output)
            memory = re.findall(r'Peak MLX memory:\s*([\d.]+)\s*GB', output)
            footprint = re.findall(r'(\d+)\s+peak memory footprint', output)
            record = {'variant': name, 'repeat': rep, 'returncode': code, 'wall_seconds': round(elapsed, 3),
                      'loop_progress': loop[-1] if loop else None,
                      'peak_mlx_gb': float(memory[-1]) if memory else None,
                      'peak_footprint_bytes': int(footprint[-1]) if footprint else None,
                      'flags': VARIANTS[name], 'image': str(path.relative_to(ROOT)) if path.exists() else None}
            records.append(record)
            print(json.dumps(record), flush=True)
            (OUT / 'results.json').write_text(json.dumps(records, indent=2)+'\n')
            if code != 0:
                print(output[-3000:], file=sys.stderr, flush=True)
                print('Stopping after failure.', file=sys.stderr, flush=True)
                break
        if records[-1]['returncode'] != 0: break
    base = OUT / 'baseline-0.png'
    if base.exists():
        a = np.asarray(Image.open(base).convert('RGB'), dtype=np.float64).reshape(-1)
        for r in records:
            if not r['image']: continue
            b = np.asarray(Image.open(ROOT / r['image']).convert('RGB'), dtype=np.float64).reshape(-1)
            mse = float(np.mean((a-b)**2))
            denom = float(np.linalg.norm(a)*np.linalg.norm(b))
            r['pixel_rmse'] = math.sqrt(mse)
            r['pixel_psnr_db'] = round(10 * math.log10(255**2/mse), 3) if mse else None
            r['pixel_cosine'] = float(np.dot(a,b)/denom) if denom else None
            r['pixel_identical'] = mse == 0
        (OUT / 'results.json').write_text(json.dumps(records, indent=2)+'\n')
    return int(any(r['returncode'] != 0 for r in records))
if __name__ == '__main__': sys.exit(main())
