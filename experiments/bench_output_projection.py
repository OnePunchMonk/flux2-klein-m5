#!/usr/bin/env python3
"""Compare concat+one Q4 output projection vs two Q4 matmuls+sum.

Uses real Klein Q4 single-block weights and synthetic inputs; intentionally tests
an approximate rearrangement, not a complete block or image generation.
"""
import argparse,json,statistics,time
from pathlib import Path
import mlx.core as mx

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('checkpoint',type=Path);p.add_argument('--block',type=int,default=0,choices=range(20));p.add_argument('--seq',type=int,default=16);p.add_argument('--reps',type=int,default=5)
 a=p.parse_args()
 if a.seq<1 or a.reps<1:p.error('seq and reps must be positive')
 root=a.checkpoint/'transformer';index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
 prefix=f'single_transformer_blocks.{a.block}.attn.to_out';keys=[f'{prefix}.{k}' for k in ('weight','scales','biases')];shards={}
 for key in keys:
  n=index[key]
  if n not in shards:shards[n]=mx.load(str(root/n))
 w,s,b=[shards[index[k]][k] for k in keys]
 if tuple(w.shape)!=(3072,1536) or tuple(s.shape)!=(3072,192) or tuple(b.shape)!=(3072,192):raise ValueError('unsupported Q4 packing')
 wa,wb=w[:,:384],w[:,384:];sa,sb=s[:,:48],s[:,48:];ba,bb=b[:,:48],b[:,48:]
 mx.random.seed(42)
 x=mx.random.normal((1,a.seq,3072)).astype(mx.bfloat16);y=mx.random.normal((1,a.seq,9216)).astype(mx.bfloat16)
 mx.eval(x,y,w,s,b,wa,wb,sa,sb,ba,bb)
 def base(x,y):return mx.quantized_matmul(mx.concatenate([x,y],axis=-1),w,s,b,group_size=64,bits=4)
 def candidate(x,y):return mx.quantized_matmul(x,wa,sa,ba,group_size=64,bits=4)+mx.quantized_matmul(y,wb,sb,bb,group_size=64,bits=4)
 base=mx.compile(base);candidate=mx.compile(candidate)
 ref=base(x,y);got=candidate(x,y);mx.eval(ref,got)
 diff=mx.abs(ref.astype(mx.float32)-got.astype(mx.float32)); mx.eval(diff)
 max_abs=float(mx.max(diff).item());mean_abs=float(mx.mean(diff).item())
 def measure(fn):
  start=time.perf_counter();z=fn(x,y);mx.eval(z);return (time.perf_counter()-start)*1000
 baseline=[];cand=[]
 for i in range(a.reps):
  if i%2: cand.append(measure(candidate));baseline.append(measure(base))
  else: baseline.append(measure(base));cand.append(measure(candidate))
 print(json.dumps({'block':a.block,'seq':a.seq,'reps':a.reps,'max_abs':max_abs,'mean_abs':mean_abs,
                   'baseline_ms':baseline,'candidate_ms':cand,'baseline_median_ms':statistics.median(baseline),
                   'candidate_median_ms':statistics.median(cand),'peak_mlx_bytes':mx.get_peak_memory(),
                   'note':'Q4 real weights, synthetic BF16 inputs; approximate candidate; no full model validation'},indent=2))
 return 0
if __name__=='__main__': raise SystemExit(main())
