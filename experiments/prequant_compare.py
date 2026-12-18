#!/usr/bin/env python3
"""Matched on-load vs saved-Q4 fresh-process comparison, FLUX.2 Klein."""
import json, os, re, subprocess, sys, time
from pathlib import Path
from PIL import Image, ImageChops
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/prequant'
MODEL=ROOT/'experiments/results/quantized/klein4b-q4'
PROMPT='A red ceramic fox on a wooden table, soft daylight'

def swap():
    p=subprocess.run(['/usr/sbin/sysctl','-n','vm.swapusage'],text=True,capture_output=True)
    return p.stdout.strip() if p.returncode==0 else None

def main():
    if not MODEL.is_dir(): raise SystemExit('create the local Q4 model first; see README')
    OUT.mkdir(parents=True,exist_ok=True); results=[]
    for index,mode in enumerate(['on_load','prequant','prequant','on_load']):
        image=OUT/f'{index}-{mode}.png'
        args=['/usr/bin/time','-l',str(ROOT/'.venv312/bin/python'),'-m','flux_engine','--cache-mb','0']
        args += ['--quantize','4'] if mode=='on_load' else ['--model-path',str(MODEL)]
        request={'prompt':PROMPT,'seed':42,'width':1024,'height':1024,'output':str(image)}
        before=swap(); start=time.monotonic(); print(f'START {mode} {index}',flush=True)
        p=subprocess.run(args,input=json.dumps(request)+'\n',text=True,stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE,env=dict(os.environ,HF_HUB_OFFLINE='1'),cwd=ROOT,timeout=600)
        wall=time.monotonic()-start; after=swap(); (OUT/f'{index}-{mode}.log').write_text(p.stderr)
        if p.returncode: raise RuntimeError(f'{mode} failed; see {index}-{mode}.log')
        response=json.loads(p.stdout.strip())
        if not response.get('ok') or not image.is_file(): raise RuntimeError(str(response))
        m=re.search(r'(\d+)\s+peak memory footprint',p.stderr)
        result={'mode':mode,'wall_seconds':round(wall,3),'generation_seconds':round(response['generation_seconds'],3),
                'peak_mlx_bytes':response['peak_mlx_bytes'],'peak_footprint_bytes':int(m.group(1)) if m else None,
                'quantization_bits':response['quantization_bits'],'swap_before':before,'swap_after':after,'image':str(image)}
        results.append(result); print(json.dumps(result),flush=True)
    reference=Image.open(results[0]['image']).convert('RGB')
    parity=[ImageChops.difference(reference,Image.open(r['image']).convert('RGB')).getbbox() is None for r in results]
    (OUT/'results.json').write_text(json.dumps({'results':results,'identical_rgb':parity},indent=2)+'\n')
    print('rgb_identical',parity,flush=True)
    return 0 if all(parity) else 1
if __name__=='__main__': sys.exit(main())
