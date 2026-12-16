"""Compare correctness-first custom attention with MLX built-in SDPA, same inputs."""
import argparse, statistics, time
import mlx.core as mx
from attention import attention

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seq',type=int,default=256); p.add_argument('--heads',type=int,default=4); p.add_argument('--reps',type=int,default=5); a=p.parse_args()
    mx.random.seed(42)
    q,k,v=[mx.random.normal((1,a.heads,a.seq,128)).astype(mx.bfloat16) for _ in range(3)]; mx.eval(q,k,v)
    funcs={'online_prototype':lambda:attention(q,k,v),'mlx_fast_sdpa':lambda:mx.fast.scaled_dot_product_attention(q,k,v,scale=128**-0.5)}
    for name,fn in funcs.items():
        mx.eval(fn()); times=[]
        for _ in range(a.reps):
            start=time.perf_counter(); out=fn(); mx.eval(out); times.append((time.perf_counter()-start)*1000)
        print(f'{name} S={a.seq} heads={a.heads} median_ms={statistics.median(times):.3f} range_ms={min(times):.3f}-{max(times):.3f}')
if __name__=='__main__': main()
