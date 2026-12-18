#!/usr/bin/env python3
"""Q4 dual-stream Q/K/V concatenation microbenchmark using real checkpoint weights.

Compares three quantized matmuls with one over concatenated packed output rows.
This is not a full transformer or quality benchmark. No checkpoint files are modified.
"""
import argparse
import json
from pathlib import Path
import statistics
import time
import mlx.core as mx


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('--block',type=int,default=0,choices=range(5))
    p.add_argument('--stream',choices=['image','text'],default='image')
    p.add_argument('--seq',type=int,default=16)
    p.add_argument('--reps',type=int,default=5)
    args=p.parse_args()
    if args.seq<1 or args.reps<1: p.error('seq and reps must be positive')
    root=args.checkpoint/'transformer'
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    names=['to_q','to_k','to_v'] if args.stream=='image' else ['add_q_proj','add_k_proj','add_v_proj']
    keys=[[f'transformer_blocks.{args.block}.attn.{name}.{part}' for part in ('weight','scales','biases')] for name in names]
    shards={}
    for key in sum(keys,[]):
        filename=index[key]
        if filename not in shards: shards[filename]=mx.load(str(root/filename))
    weights=[[shards[index[k]][k] for k in group] for group in keys]
    signatures=[[(tuple(t.shape),str(t.dtype)) for t in group] for group in weights]
    if not all(v==signatures[0] for v in signatures): raise ValueError('QKV metadata mismatch')
    if signatures[0] != [((3072,384),'mlx.core.uint32'),((3072,48),'mlx.core.bfloat16'),((3072,48),'mlx.core.bfloat16')]:
        raise ValueError(f'unsupported packing/quantization metadata: {signatures[0]}')
    packed=[mx.concatenate([group[i] for group in weights],axis=0) for i in range(3)]
    mx.eval(*sum(weights,[]),*packed)
    mx.random.seed(42); x=mx.random.normal((1,args.seq,3072)).astype(mx.bfloat16); mx.eval(x)
    def separate(x):
        return tuple(mx.quantized_matmul(x,w,scales=s,biases=b,group_size=64,bits=4) for w,s,b in weights)
    def fused(x):
        return mx.quantized_matmul(x,*packed,group_size=64,bits=4)
    separate=mx.compile(separate); fused=mx.compile(fused)
    ref=separate(x); got=fused(x); mx.eval(*ref,got)
    parts=mx.split(got,3,axis=-1)
    errors=[]
    for a,b in zip(ref,parts):
        diff=mx.abs(a.astype(mx.float32)-b.astype(mx.float32)); mx.eval(diff)
        errors.append({'max_abs':float(mx.max(diff).item()),'mean_abs':float(mx.mean(diff).item())})
    def measure(fn):
        start=time.perf_counter(); y=fn(x)
        mx.eval(*(y if isinstance(y,tuple) else (y,)))
        return [(time.perf_counter()-start)*1000]
    # Alternate order and warm each compiled function above.
    a=[];b=[]
    for i in range(args.reps):
        if i%2==0: a+=measure(separate); b+=measure(fused)
        else: b+=measure(fused); a+=measure(separate)
    print(json.dumps({'block':args.block,'stream':args.stream,'seq':args.seq,'dtype':'bfloat16','bits':4,'group_size':64,
      'errors':errors,'separate_ms_median':statistics.median(a),'fused_ms_median':statistics.median(b),
      'separate_ms':a,'fused_ms':b,'peak_mlx_bytes':mx.get_peak_memory(),
      'note':'Real checkpoint weights, synthetic inputs, compiled functions; not full-model timing.'},indent=2))
    return 0 if max(e['max_abs'] for e in errors)<=0.02 else 1
if __name__=='__main__': raise SystemExit(main())
