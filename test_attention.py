import time
import numpy as np
import torch
import torch.nn.functional as F
import mlx.core as mx
from attention import attention

def main():
    rng=np.random.default_rng(17)
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        for s in (1, 7, 33, 129):
            shape=(1,2,s,128)
            vals=[rng.normal(0, 8 if s == 129 and i < 2 else 1, shape).astype(np.float32) for i in range(3)]
            q,k,v=[mx.array(x).astype(dtype) for x in vals]
            # Reference uses the same quantized inputs, accumulated in FP32.
            qf,kf,vf=[np.array(x.astype(mx.float32)) for x in (q,k,v)]
            logits=(qf @ kf.swapaxes(-1,-2)) / np.sqrt(128.0)
            p=np.exp(logits-logits.max(axis=-1,keepdims=True)); p /= p.sum(axis=-1,keepdims=True)
            ref=p @ vf
            torch_ref=F.scaled_dot_product_attention(torch.from_numpy(qf), torch.from_numpy(kf), torch.from_numpy(vf)).numpy()
            assert np.max(np.abs(ref-torch_ref)) < 2e-4
            ref=torch_ref
            start=time.perf_counter(); out=attention(q,k,v); mx.eval(out); elapsed=time.perf_counter()-start
            actual=np.array(out.astype(mx.float32)); err=float(np.max(np.abs(actual-ref)))
            tol=0.01 if dtype == mx.bfloat16 else 0.002
            print(f'dtype={dtype} S={s} max_abs_err={err:.7f} first_call_ms={elapsed*1000:.2f}',flush=True)
            assert err < tol, (dtype,s,err,tol)
    print('PASS: online Metal attention matches FP32 PyTorch SDPA reference')

if __name__=='__main__': main()
