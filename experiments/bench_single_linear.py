#!/usr/bin/env python3
"""Compare existing single-block QKV+MLP Q4 projection with two projections."""
import argparse,json,statistics,time
from pathlib import Path
import mlx.core as mx

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('--block',type=int,default=0,choices=range(20));p.add_argument('--seq',type=int,default=4144);p.add_argument('--reps',type=int,default=5);a=p.parse_args()
 if a.seq<1 or a.reps<1:p.error('seq and reps must be positive')
 root=a.checkpoint/'transformer';index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']; prefix=f'single_transformer_blocks.{a.block}.attn.to_qkv_mlp_proj'
 keys=[f'{prefix}.{k}' for k in ('weight','scales','biases')];shards={}
 for k in keys:
  n=index[k]
  if n not in shards:shards[n]=mx.load(str(root/n))
 w,s,b=[shards[index[k]][k] for k in keys]
 if tuple(w.shape)!=(27648,384) or tuple(s.shape)!=(27648,48) or tuple(b.shape)!=(27648,48): raise ValueError('unsupported Q4 packing')
 mx.random.seed(42);x=mx.random.normal((1,a.seq,3072)).astype(mx.bfloat16)
 parts=[(v[:9216],v[9216:]) for v in (w,s,b)];mx.eval(x,w,s,b,*sum(([u,v] for u,v in parts),[]))
 def fused(x):return mx.quantized_matmul(x,w,s,b,group_size=64,bits=4)
 def split(x):
  y=mx.quantized_matmul(x,parts[0][0],parts[1][0],parts[2][0],group_size=64,bits=4)
  z=mx.quantized_matmul(x,parts[0][1],parts[1][1],parts[2][1],group_size=64,bits=4)
  return mx.concatenate([y,z],axis=-1)
 fused=mx.compile(fused);split=mx.compile(split);y=fused(x);z=split(x);mx.eval(y,z)
 err=mx.abs(y.astype(mx.float32)-z.astype(mx.float32));mx.eval(err);maxerr=float(mx.max(err).item())
 def measure(fn):
  t=time.perf_counter();y=fn(x);mx.eval(y);return (time.perf_counter()-t)*1000
 f=[];samp=[]
 for i in range(a.reps):
  if i%2:f.append(measure(fused));samp.append(measure(split))
  else:samp.append(measure(split));f.append(measure(fused))
 print(json.dumps({'block':a.block,'seq':a.seq,'reps':a.reps,'max_abs':maxerr,'fused_ms':f,'split_ms':samp,'fused_median_ms':statistics.median(f),'split_median_ms':statistics.median(samp),'peak_mlx_bytes':mx.get_peak_memory(),'note':'Synthetic input, saved checkpoint Q4 weights; not full block timing.'},indent=2))
 return int(maxerr>0.02)
if __name__=='__main__':raise SystemExit(main())
