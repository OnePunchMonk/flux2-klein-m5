"""Bounded full-sequence check: one head, selected query rows vs FP32 SDPA."""
import argparse
import time
import numpy as np
import mlx.core as mx
import torch
import torch.nn.functional as F
from attention import attention

p = argparse.ArgumentParser()
p.add_argument('--seq', type=int, default=4144)
a = p.parse_args()
mx.random.seed(41)
q, k, v = [mx.random.normal((1, 1, a.seq, 128)).astype(mx.bfloat16) for _ in range(3)]
mx.eval(q, k, v)
start = time.perf_counter()
out = attention(q, k, v)
mx.eval(out)
elapsed = time.perf_counter() - start
rows = sorted(set([0, a.seq // 3, a.seq // 2, a.seq - 1]))
def cpu(x):
    return torch.from_numpy(np.array(x.astype(mx.float32)))
qf, kf, vf = map(cpu, (q, k, v))
ref = F.scaled_dot_product_attention(qf[:, :, rows, :], kf, vf).numpy()
actual = np.array(out[:, :, rows, :].astype(mx.float32))
err = float(np.max(np.abs(actual - ref)))
print(f'S={a.seq}, heads=1, dtype=bf16, selected_rows={rows}, max_abs_err={err:.7f}, first_call_wall_ms={elapsed*1000:.1f}')
assert np.isfinite(actual).all() and err < 0.01
print('PASS: selected rows agree with FP32 PyTorch SDPA')
