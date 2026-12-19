#!/usr/bin/env python3
"""Synthetic Q/K norm+RoPE microbenchmark with real Klein Q4 checkpoint norm weights."""
import argparse,json,statistics,time
from pathlib import Path
import mlx.core as mx
from mflux.models.flux.model.flux_transformer.common.attention_utils import AttentionUtils
from mflux.models.flux2.model.flux2_transformer.pos_embed import Flux2PosEmbed

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('--block',type=int,default=0,choices=range(20));p.add_argument('--seq',type=int,default=64);p.add_argument('--reps',type=int,default=5);a=p.parse_args()
 if a.seq<1 or a.reps<1:p.error('seq and reps must be positive')
 root=a.checkpoint/'transformer';index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map'];prefix=f'single_transformer_blocks.{a.block}.attn';keys=[f'{prefix}.norm_q.weight',f'{prefix}.norm_k.weight'];shards={}
 for k in keys:
  n=index[k]
  if n not in shards:shards[n]=mx.load(str(root/n))
 wq,wk=[shards[index[k]][k] for k in keys]
 if tuple(wq.shape)!=(128,) or tuple(wk.shape)!=(128,):raise ValueError('unsupported head dimension')
 mx.random.seed(42);q=mx.random.normal((1,24,a.seq,128)).astype(mx.bfloat16);k=mx.random.normal((1,24,a.seq,128)).astype(mx.bfloat16)
 ids=mx.stack([mx.zeros((a.seq,),dtype=mx.int32),mx.arange(a.seq,dtype=mx.int32),mx.zeros((a.seq,),dtype=mx.int32),mx.zeros((a.seq,),dtype=mx.int32)],axis=-1)
 cos,sin=Flux2PosEmbed()(ids);mx.eval(q,k,wq,wk,cos,sin)
 def reference(q,k):
  q=mx.fast.rms_norm(q.astype(mx.float32),wq,1e-5).astype(mx.bfloat16)
  k=mx.fast.rms_norm(k.astype(mx.float32),wk,1e-5).astype(mx.bfloat16)
  return AttentionUtils.apply_rope_bshd(q,k,cos,sin)
 def candidate(q,k):
  q=mx.fast.rms_norm(q,wq,1e-5).astype(mx.bfloat16)
  k=mx.fast.rms_norm(k,wk,1e-5).astype(mx.bfloat16)
  return AttentionUtils.apply_rope_bshd(q,k,cos,sin)
 reference=mx.compile(reference);candidate=mx.compile(candidate);ref=reference(q,k);out=candidate(q,k);mx.eval(*ref,*out)
 errors=[]
 for x,y in zip(ref,out):
  diff=mx.abs(x.astype(mx.float32)-y.astype(mx.float32));mx.eval(diff)
  errors.append({'max_abs':float(mx.max(diff).item()),'mean_abs':float(mx.mean(diff).item())})
 def measure(f):
  t=time.perf_counter();z=f(q,k);mx.eval(*z);return (time.perf_counter()-t)*1000
 old=[];new=[]
 for i in range(a.reps):
  if i%2:new.append(measure(candidate));old.append(measure(reference))
  else:old.append(measure(reference));new.append(measure(candidate))
 print(json.dumps({'block':a.block,'heads':24,'seq':a.seq,'head_dim':128,'reps':a.reps,'errors':errors,
  'baseline_ms':old,'candidate_ms':new,'baseline_median_ms':statistics.median(old),'candidate_median_ms':statistics.median(new),
  'peak_mlx_bytes':mx.get_peak_memory(),'note':'Synthetic input; real Q/K norm weights; 4D RoPE layout; compiled isolated ops only.'},indent=2))
 return 0
if __name__=='__main__':raise SystemExit(main())
