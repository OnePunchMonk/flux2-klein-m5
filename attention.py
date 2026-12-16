"""Correctness-first Metal online softmax attention, D=128, contiguous [B,H,S,D].
One SIMD group per query. Not tiled, not fast FlashAttention, no masking.
"""
import math
import mlx.core as mx

_SOURCE = r'''
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    uint rows = uint(B * H * S);
    if (row >= rows) return;
    uint query = row % uint(S);
    uint head_batch = row / uint(S);
    uint base = head_batch * uint(S) * 128;
    float qv[4];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint t=0; t<4; t++) qv[t] = float(q[base + query*128 + lane + t*32]);
    float maxv = -INFINITY;
    float sumv = 0.0f;
    for (uint j=0; j<uint(S); j++) {
        float partial = 0.0f;
        for (uint t=0; t<4; t++) partial += qv[t] * float(k[base + j*128 + lane + t*32]);
        float score = simd_sum(partial) * 0.08838834764831845f;
        float nextmax = max(maxv, score);
        float oldscale = exp(maxv - nextmax);
        float weight = exp(score - nextmax);
        sumv = sumv * oldscale + weight;
        for (uint t=0; t<4; t++) acc[t] = acc[t] * oldscale + weight * float(v[base + j*128 + lane + t*32]);
        maxv = nextmax;
    }
    for (uint t=0; t<4; t++) out[base + query*128 + lane + t*32] = T(acc[t] / sumv);
'''
_KERNEL = mx.fast.metal_kernel(name='online_attention_d128', input_names=['q','k','v'], output_names=['out'], source=_SOURCE)

def attention(q, k, v):
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape or q.shape[-1] != 128:
        raise ValueError('expected matching [batch, heads, sequence, 128] tensors')
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError('expected matching float16, bfloat16 or float32 tensors')
    b,h,s,d = q.shape
    if not b or not h or not s:
        raise ValueError('empty dimensions are unsupported')
    return _KERNEL(inputs=[q,k,v], template=[('T',q.dtype),('B',b),('H',h),('S',s)],
                   grid=(b*h*s*32,1,1), threadgroup=(32,1,1),
                   output_shapes=[q.shape], output_dtypes=[q.dtype])[0]
