#!/usr/bin/env python3
"""Compare existing correctness-first online attention with MLX SDPA."""
import argparse,json,statistics,time,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
from attention import attention

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seq',type=int,default=4144);p.add_argument('--heads',type=int,default=24);p.add_argument('--reps',type=int,default=3);a=p.parse_args()
 if min(a.seq,a.heads,a.reps)<1:p.error('positive shapes and reps required')
 mx.random.seed(42);q,k,v=[mx.random.normal((1,a.heads,a.seq,128)).astype(mx.bfloat16) for _ in range(3)];mx.eval(q,k,v)
 def reference():return mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-0.5)
 def prototype():return attention(q,k,v)
 ref=reference();out=prototype();mx.eval(ref,out)
 d=mx.abs(ref.astype(mx.float32)-out.astype(mx.float32));mx.eval(d)
 error={'max_abs':float(mx.max(d).item()),'mean_abs':float(mx.mean(d).item())}
 def measure(fn):
  t=time.perf_counter();x=fn();mx.eval(x);return (time.perf_counter()-t)*1000
 base=[];cand=[]
 for i in range(a.reps):
  if i%2:cand.append(measure(prototype));base.append(measure(reference))
  else:base.append(measure(reference));cand.append(measure(prototype))
 print(json.dumps({'heads':a.heads,'seq':a.seq,'dtype':'bf16','error_vs_mlx_sdpa':error,
  'sdpa_ms':base,'prototype_ms':cand,'sdpa_median_ms':statistics.median(base),
  'prototype_median_ms':statistics.median(cand),'peak_mlx_bytes':mx.get_peak_memory(),
  'note':'Synthetic independent inputs; not a full block or proof of exact Metal kernel selection.'},indent=2))
 return 0
if __name__=='__main__':raise SystemExit(main())
