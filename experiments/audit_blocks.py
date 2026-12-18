#!/usr/bin/env python3
"""Read-only metadata coverage of all 25 Klein 4B transformer blocks."""
import argparse, json
from pathlib import Path
from safetensors import safe_open

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('checkpoint',type=Path); args=p.parse_args()
    root=args.checkpoint/'transformer'
    weights=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    records=[]
    for block in range(5):
        for stream,names in [('image',['to_q','to_k','to_v']),('text',['add_q_proj','add_k_proj','add_v_proj'])]:
            for projection in names:
                records.append((f'transformer_blocks.{block}.attn.{projection}',(3072,384),(3072,48)))
    for block in range(20):
        prefix=f'single_transformer_blocks.{block}.attn'
        records.extend([(f'{prefix}.to_qkv_mlp_proj',(27648,384),(27648,48)),
                        (f'{prefix}.to_out',(3072,1536),(3072,192))])
    failures=[]
    for prefix,wshape,sshape in records:
        for kind,shape,dtype in [('weight',wshape,'U32'),('scales',sshape,'BF16'),('biases',sshape,'BF16')]:
            key=f'{prefix}.{kind}'
            if key not in weights:
                failures.append({'key':key,'error':'missing'});continue
            with safe_open(root/weights[key],framework='numpy') as f:
                sl=f.get_slice(key); actual=(tuple(sl.get_shape()),sl.get_dtype())
            if actual != (shape,dtype): failures.append({'key':key,'expected':[shape,dtype],'actual':actual})
    print(json.dumps({'double_blocks':5,'single_blocks':20,'projection_groups':len(records),
                      'tensors_checked':len(records)*3,'failures':failures,
                      'note':'Metadata only, not parity, performance, or all operations in the blocks.'},indent=2))
    return int(bool(failures))
if __name__=='__main__': raise SystemExit(main())
