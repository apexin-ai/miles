// SM90a (Hopper H20-3e / H100 / H200) Fused FP8 Blockwise MoE Helper Kernels
// Zero-spill CUDA kernels paired with DeepGEMM m_grouped / k_grouped FP8 WGMMA GEMMs:
//   1. launch_pad_quant_row_and_kpack: 128-aligned expert padding + 1x128 row FP8 + optional 128x1 k-packed FP8
//   2. launch_clamped_weighted_swiglu_bwd_kpack: clamped weighted SwiGLU bwd + dprobs + a_kpack FP8
//   3. launch_quant_weights_block128: 128x128 blockwise FP8 weight quant + optional transpose for NT dgrad
//   4. launch_unpad_copy_bf16: 128-bit vectorized expert unpadding

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float halfwarp_max(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

template <bool DO_KPACK>
__global__ void __launch_bounds__(256) pad_quant_row_and_kpack_sm90_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ row_fp8,
    float* __restrict__ row_sf_buf,
    __nv_fp8_e4m3* __restrict__ kpack_fp8,
    float* __restrict__ kpack_sf_buf,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_m,
    const int32_t* __restrict__ in_offsets,
    const int32_t* __restrict__ out_offsets,
    const int32_t* __restrict__ counts,
    const int32_t* __restrict__ pad_counts,
    int K,
    int aligned_m
) {
    __shared__ __nv_bfloat16 smem[128][130];

    const int pid_t = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int e = tile_expert[pid_t];
    const int local_m = tile_local_m[pid_t];
    const int in_off = in_offsets[e];
    const int out_off = out_offsets[e];
    const int cnt = counts[e];
    const int pad_cnt = pad_counts[e];
    const int k_base = pid_k * 128;

    const int half_warp = threadIdx.x >> 4;
    const int hlane = threadIdx.x & 15;
    const int col_local = hlane * 8;
    const int col_global = k_base + col_local;
    const bool col_full = (col_global + 7 < K);
    const bool col_any = (col_global < K);

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int m_rel = half_warp * 8 + r;
        const int m_in = local_m + m_rel;
        float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        __nv_bfloat16 b[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = __float2bfloat16(0.f);

        if (m_in < cnt && col_any) {
            const int64_t row_off = (int64_t)(in_off + m_in) * K + col_global;
            if (col_full && ((row_off & 7) == 0)) {
                uint4 ld = *reinterpret_cast<const uint4*>(x + row_off);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&ld);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    b[2 * i] = p[i].x;
                    b[2 * i + 1] = p[i].y;
                    float2 f = __bfloat1622float2(p[i]);
                    v[2 * i] = f.x;
                    v[2 * i + 1] = f.y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (col_global + i < K) {
                        b[i] = x[row_off + i];
                        v[i] = __bfloat162float(b[i]);
                    }
                }
            }
        }

        if constexpr (DO_KPACK) {
#pragma unroll
            for (int i = 0; i < 8; ++i) smem[m_rel][col_local + i] = b[i];
        }

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])))
        );
        amax = halfwarp_max(amax);
        float scale = fmaxf(amax / 448.0f, 1e-12f);
        float inv_scale = 1.0f / scale;

        const int64_t m_out = (int64_t)(out_off + m_in);
        if (col_any) {
            uint8_t q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = __nv_fp8_e4m3(v[i] * inv_scale).__x;
            const int64_t out_off_e = m_out * K + col_global;
            if (col_full && ((out_off_e & 7) == 0)) {
                uint2 pk;
                pk.x = (uint32_t)q[0] | ((uint32_t)q[1] << 8) | ((uint32_t)q[2] << 16) | ((uint32_t)q[3] << 24);
                pk.y = (uint32_t)q[4] | ((uint32_t)q[5] << 8) | ((uint32_t)q[6] << 16) | ((uint32_t)q[7] << 24);
                *reinterpret_cast<uint2*>(row_fp8 + out_off_e) = pk;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (col_global + i < K) row_fp8[out_off_e + i].__x = q[i];
                }
            }
        }
        if (hlane == 0) row_sf_buf[(int64_t)pid_k * aligned_m + m_out] = scale;
    }

    if constexpr (DO_KPACK) {
        __syncthreads();
        const int warp_id = threadIdx.x >> 5;
        const int lane_id = threadIdx.x & 31;
        const int64_t base_fp8 = (int64_t)out_off * K;
        const int64_t base_sf = (int64_t)((out_off + local_m) >> 7) * K;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int c_local = warp_id * 16 + j;
            const int c_global = k_base + c_local;
            if (c_global >= K) continue;

            float v0 = __bfloat162float(smem[lane_id + 0][c_local]);
            float v1 = __bfloat162float(smem[lane_id + 32][c_local]);
            float v2 = __bfloat162float(smem[lane_id + 64][c_local]);
            float v3 = __bfloat162float(smem[lane_id + 96][c_local]);
            float amax = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            float scale = fmaxf(amax / 448.0f, 1e-12f);
            float inv_scale = 1.0f / scale;

            __nv_fp8_e4m3* dst = kpack_fp8 + base_fp8 + (int64_t)c_global * pad_cnt + local_m;
            dst[lane_id + 0] = __nv_fp8_e4m3(v0 * inv_scale);
            dst[lane_id + 32] = __nv_fp8_e4m3(v1 * inv_scale);
            dst[lane_id + 64] = __nv_fp8_e4m3(v2 * inv_scale);
            dst[lane_id + 96] = __nv_fp8_e4m3(v3 * inv_scale);
            if (lane_id == 0) kpack_sf_buf[base_sf + c_global] = scale;
        }
    }
}

__global__ void __launch_bounds__(256) clamped_weighted_swiglu_bwd_kpack_sm90_kernel(
    const __nv_bfloat16* __restrict__ y1,
    const __nv_bfloat16* __restrict__ da,
    const float* __restrict__ probs,
    __nv_bfloat16* __restrict__ dy1,
    float* __restrict__ dprobs,
    __nv_fp8_e4m3* __restrict__ a_kpack_fp8,
    float* __restrict__ a_kpack_sf_buf,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_m,
    const int32_t* __restrict__ out_offsets,
    const int32_t* __restrict__ pad_counts,
    int FFN,
    float clamp_val
) {
    __shared__ __nv_bfloat16 smem_a[128][130];

    const int pid_t = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int e = tile_expert[pid_t];
    const int local_m = tile_local_m[pid_t];
    const int out_off = out_offsets[e];
    const int pad_cnt = pad_counts[e];
    const int k_base = pid_k * 128;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int col_local = lane_id * 4;
    const int col_global = k_base + col_local;
    const bool col_full = (col_global + 3 < FFN);
    const bool col_any = (col_global < FFN);
    const bool use_clamp = (clamp_val > 0.0f);

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int m_rel = warp_id * 16 + r;
        const int64_t m_out = (int64_t)(out_off + local_m + m_rel);
        const float p = probs[m_out];

        float g[4] = {0.f, 0.f, 0.f, 0.f};
        float u[4] = {0.f, 0.f, 0.f, 0.f};
        float d[4] = {0.f, 0.f, 0.f, 0.f};

        if (col_any) {
            const int64_t y1_row = m_out * (2 * FFN);
            const int64_t da_row = m_out * FFN;
            if (col_full && (((y1_row + col_global) & 3) == 0) && (((da_row + col_global) & 3) == 0)) {
                uint2 lg = *reinterpret_cast<const uint2*>(y1 + y1_row + col_global);
                uint2 lu = *reinterpret_cast<const uint2*>(y1 + y1_row + FFN + col_global);
                uint2 ld = *reinterpret_cast<const uint2*>(da + da_row + col_global);
                float2 fg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lg.x));
                float2 fg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lg.y));
                float2 fu0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lu.x));
                float2 fu1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lu.y));
                float2 fd0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ld.x));
                float2 fd1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ld.y));
                g[0] = fg0.x; g[1] = fg0.y; g[2] = fg1.x; g[3] = fg1.y;
                u[0] = fu0.x; u[1] = fu0.y; u[2] = fu1.x; u[3] = fu1.y;
                d[0] = fd0.x; d[1] = fd0.y; d[2] = fd1.x; d[3] = fd1.y;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (col_global + i < FFN) {
                        g[i] = __bfloat162float(y1[y1_row + col_global + i]);
                        u[i] = __bfloat162float(y1[y1_row + FFN + col_global + i]);
                        d[i] = __bfloat162float(da[da_row + col_global + i]);
                    }
                }
            }
        }

        float dg[4], du[4];
        float dp_acc = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            bool valid = (col_global + i < FFN);
            float gc = use_clamp ? fminf(g[i], clamp_val) : g[i];
            float uc = use_clamp ? fmaxf(fminf(u[i], clamp_val), -clamp_val) : u[i];
            float sig = 1.0f / (1.0f + __expf(-gc));
            float silu_g = gc * sig;
            float sw = silu_g * uc;
            if (valid) dp_acc += d[i] * sw;
            float da_p = d[i] * p;
            float dsilu = sig * (1.0f + gc * (1.0f - sig));
            dg[i] = (!use_clamp || g[i] <= clamp_val) ? (da_p * uc * dsilu) : 0.0f;
            du[i] = (!use_clamp || (u[i] >= -clamp_val && u[i] <= clamp_val)) ? (da_p * silu_g) : 0.0f;
            smem_a[m_rel][col_local + i] = __float2bfloat16(valid ? (sw * p) : 0.0f);
        }

        dp_acc = warp_sum(dp_acc);
        if (lane_id == 0) atomicAdd(dprobs + m_out, dp_acc);

        if (col_any) {
            const int64_t y1_row = m_out * (2 * FFN);
            if (col_full && (((y1_row + col_global) & 3) == 0)) {
                __nv_bfloat162 bg0 = __floats2bfloat162_rn(dg[0], dg[1]);
                __nv_bfloat162 bg1 = __floats2bfloat162_rn(dg[2], dg[3]);
                __nv_bfloat162 bu0 = __floats2bfloat162_rn(du[0], du[1]);
                __nv_bfloat162 bu1 = __floats2bfloat162_rn(du[2], du[3]);
                *reinterpret_cast<uint2*>(dy1 + y1_row + col_global) = {
                    *reinterpret_cast<uint32_t*>(&bg0), *reinterpret_cast<uint32_t*>(&bg1)
                };
                *reinterpret_cast<uint2*>(dy1 + y1_row + FFN + col_global) = {
                    *reinterpret_cast<uint32_t*>(&bu0), *reinterpret_cast<uint32_t*>(&bu1)
                };
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (col_global + i < FFN) {
                        dy1[y1_row + col_global + i] = __float2bfloat16(dg[i]);
                        dy1[y1_row + FFN + col_global + i] = __float2bfloat16(du[i]);
                    }
                }
            }
        }
    }

    __syncthreads();
    const int64_t base_fp8 = (int64_t)out_off * FFN;
    const int64_t base_sf = (int64_t)((out_off + local_m) >> 7) * FFN;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int cl = warp_id * 16 + j;
        const int cg = k_base + cl;
        if (cg >= FFN) continue;
        float v0 = __bfloat162float(smem_a[lane_id + 0][cl]);
        float v1 = __bfloat162float(smem_a[lane_id + 32][cl]);
        float v2 = __bfloat162float(smem_a[lane_id + 64][cl]);
        float v3 = __bfloat162float(smem_a[lane_id + 96][cl]);
        float scale = fmaxf(warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))) / 448.0f, 1e-12f);
        float inv_s = 1.0f / scale;
        __nv_fp8_e4m3* dst = a_kpack_fp8 + base_fp8 + (int64_t)cg * pad_cnt + local_m;
        dst[lane_id + 0] = __nv_fp8_e4m3(v0 * inv_s);
        dst[lane_id + 32] = __nv_fp8_e4m3(v1 * inv_s);
        dst[lane_id + 64] = __nv_fp8_e4m3(v2 * inv_s);
        dst[lane_id + 96] = __nv_fp8_e4m3(v3 * inv_s);
        if (lane_id == 0) a_kpack_sf_buf[base_sf + cg] = scale;
    }
}

template <bool DO_TRANS>
__global__ void __launch_bounds__(256) quant_weights_block128_sm90_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float* __restrict__ w_sf,
    __nv_fp8_e4m3* __restrict__ wT_fp8,
    float* __restrict__ wT_sf,
    int E,
    int N,
    int K,
    int Nb,
    int Kb
) {
    __shared__ __nv_bfloat16 smem[128][130];
    __shared__ float warp_maxs[8];

    const int e = blockIdx.x;
    const int pn = blockIdx.y;
    const int pk = blockIdx.z;
    const int n_base = pn * 128;
    const int k_base = pk * 128;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int col_local = lane_id * 4;
    const int col_global = k_base + col_local;
    const bool col_full = (col_global + 3 < K);
    const bool col_any = (col_global < K);
    const int64_t e_base = (int64_t)e * N * K;

    float local_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int nr = warp_id * 16 + r;
        const int ng = n_base + nr;
        __nv_bfloat16 b0 = __float2bfloat16(0.f), b1 = b0, b2 = b0, b3 = b0;
        if (ng < N && col_any) {
            const int64_t off = e_base + (int64_t)ng * K + col_global;
            if (col_full && ((off & 3) == 0)) {
                uint2 ld = *reinterpret_cast<const uint2*>(w + off);
                __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&ld.x);
                __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&ld.y);
                b0 = p0.x; b1 = p0.y; b2 = p1.x; b3 = p1.y;
                float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            } else {
                if (col_global + 0 < K) { b0 = w[off + 0]; local_max = fmaxf(local_max, fabsf(__bfloat162float(b0))); }
                if (col_global + 1 < K) { b1 = w[off + 1]; local_max = fmaxf(local_max, fabsf(__bfloat162float(b1))); }
                if (col_global + 2 < K) { b2 = w[off + 2]; local_max = fmaxf(local_max, fabsf(__bfloat162float(b2))); }
                if (col_global + 3 < K) { b3 = w[off + 3]; local_max = fmaxf(local_max, fabsf(__bfloat162float(b3))); }
            }
        }
        smem[nr][col_local + 0] = b0;
        smem[nr][col_local + 1] = b1;
        smem[nr][col_local + 2] = b2;
        smem[nr][col_local + 3] = b3;
    }

    local_max = warp_max(local_max);
    if (lane_id == 0) warp_maxs[warp_id] = local_max;
    __syncthreads();
    float blk_max = warp_max((lane_id < 8) ? warp_maxs[lane_id] : 0.0f);
    float scale = fmaxf(blk_max / 448.0f, 1e-12f);
    float inv_s = 1.0f / scale;

    if (threadIdx.x == 0) {
        w_sf[(int64_t)e * Nb * Kb + (int64_t)pn * Kb + pk] = scale;
        if constexpr (DO_TRANS) wT_sf[(int64_t)e * Kb * Nb + (int64_t)pk * Nb + pn] = scale;
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int nr = warp_id * 16 + r;
        const int ng = n_base + nr;
        if (ng < N && col_any) {
            __nv_fp8_e4m3 q0(__bfloat162float(smem[nr][col_local + 0]) * inv_s);
            __nv_fp8_e4m3 q1(__bfloat162float(smem[nr][col_local + 1]) * inv_s);
            __nv_fp8_e4m3 q2(__bfloat162float(smem[nr][col_local + 2]) * inv_s);
            __nv_fp8_e4m3 q3(__bfloat162float(smem[nr][col_local + 3]) * inv_s);
            const int64_t off = e_base + (int64_t)ng * K + col_global;
            if (col_full && ((off & 3) == 0)) {
                *reinterpret_cast<uint32_t*>(w_fp8 + off) =
                    (uint32_t)q0.__x | ((uint32_t)q1.__x << 8) | ((uint32_t)q2.__x << 16) | ((uint32_t)q3.__x << 24);
            } else {
                if (col_global + 0 < K) w_fp8[off + 0] = q0;
                if (col_global + 1 < K) w_fp8[off + 1] = q1;
                if (col_global + 2 < K) w_fp8[off + 2] = q2;
                if (col_global + 3 < K) w_fp8[off + 3] = q3;
            }
        }
    }

    if constexpr (DO_TRANS) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int kl = warp_id * 16 + j;
            const int kg = k_base + kl;
            if (kg >= K) continue;
            __nv_fp8_e4m3* dst = wT_fp8 + e_base + (int64_t)kg * N + n_base;
            if (n_base + lane_id + 0 < N) dst[lane_id + 0] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 0][kl]) * inv_s);
            if (n_base + lane_id + 32 < N) dst[lane_id + 32] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 32][kl]) * inv_s);
            if (n_base + lane_id + 64 < N) dst[lane_id + 64] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 64][kl]) * inv_s);
            if (n_base + lane_id + 96 < N) dst[lane_id + 96] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 96][kl]) * inv_s);
        }
    }
}

__global__ void __launch_bounds__(256) unpad_copy_bf16_sm90_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_m,
    const int32_t* __restrict__ in_offsets,
    const int32_t* __restrict__ out_offsets,
    const int32_t* __restrict__ counts,
    int K
) {
    const int e = tile_expert[blockIdx.x];
    const int lm = tile_local_m[blockIdx.x];
    const int in_off = in_offsets[e];
    const int out_off = out_offsets[e];
    const int cnt = counts[e];
    const int rsub = threadIdx.x >> 4;
    const int cg = blockIdx.y * 128 + (threadIdx.x & 15) * 8;
    if (cg >= K) return;
    const bool full = (cg + 7 < K);
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int mi = lm + it * 16 + rsub;
        if (mi < cnt) {
            const int64_t so = (int64_t)(out_off + mi) * K + cg;
            const int64_t doff = (int64_t)(in_off + mi) * K + cg;
            if (full && ((so & 7) == 0) && ((doff & 7) == 0)) {
                *reinterpret_cast<uint4*>(dst + doff) = *reinterpret_cast<const uint4*>(src + so);
            } else {
                for (int i = 0; i < 8 && cg + i < K; ++i) dst[doff + i] = src[so + i];
            }
        }
    }
}

extern "C" {

int launch_pad_quant_row_and_kpack(
    const void* x, void* rf, void* rs, void* kf, void* ks,
    const int32_t* te, const int32_t* tlm, const int32_t* io, const int32_t* oo,
    const int32_t* cnt, const int32_t* pcnt,
    int nt, int K, int am, int dk, void* st
) {
    if (nt <= 0) return 0;
    dim3 g(nt, (K + 127) / 128);
    if (dk) {
        pad_quant_row_and_kpack_sm90_kernel<true><<<g, 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)x, (__nv_fp8_e4m3*)rf, (float*)rs, (__nv_fp8_e4m3*)kf, (float*)ks,
            te, tlm, io, oo, cnt, pcnt, K, am
        );
    } else {
        pad_quant_row_and_kpack_sm90_kernel<false><<<g, 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)x, (__nv_fp8_e4m3*)rf, (float*)rs, (__nv_fp8_e4m3*)kf, (float*)ks,
            te, tlm, io, oo, cnt, pcnt, K, am
        );
    }
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_bwd_kpack(
    const void* y1, const void* da, const void* p, void* dy1, void* dp, void* akf, void* aks,
    const int32_t* te, const int32_t* tlm, const int32_t* oo, const int32_t* pcnt,
    int nt, int FFN, float cv, void* st
) {
    if (nt <= 0) return 0;
    clamped_weighted_swiglu_bwd_kpack_sm90_kernel<<<dim3(nt, (FFN + 127) / 128), 256, 0, (cudaStream_t)st>>>(
        (const __nv_bfloat16*)y1, (const __nv_bfloat16*)da, (const float*)p,
        (__nv_bfloat16*)dy1, (float*)dp, (__nv_fp8_e4m3*)akf, (float*)aks,
        te, tlm, oo, pcnt, FFN, cv
    );
    return (int)cudaGetLastError();
}

int launch_quant_weights_block128(
    const void* w, void* wf, void* ws, void* wTf, void* wTs,
    int E, int N, int K, int dt, void* st
) {
    int Nb = (N + 127) / 128;
    int Kb = (K + 127) / 128;
    if (dt) {
        quant_weights_block128_sm90_kernel<true><<<dim3(E, Nb, Kb), 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)w, (__nv_fp8_e4m3*)wf, (float*)ws, (__nv_fp8_e4m3*)wTf, (float*)wTs, E, N, K, Nb, Kb
        );
    } else {
        quant_weights_block128_sm90_kernel<false><<<dim3(E, Nb, Kb), 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)w, (__nv_fp8_e4m3*)wf, (float*)ws, (__nv_fp8_e4m3*)wTf, (float*)wTs, E, N, K, Nb, Kb
        );
    }
    return (int)cudaGetLastError();
}

int launch_unpad_copy_bf16(
    const void* s, void* d, const int32_t* te, const int32_t* tlm,
    const int32_t* io, const int32_t* oo, const int32_t* cnt, int nt, int K, void* st
) {
    if (nt <= 0) return 0;
    unpad_copy_bf16_sm90_kernel<<<dim3(nt, (K + 127) / 128), 256, 0, (cudaStream_t)st>>>(
        (const __nv_bfloat16*)s, (__nv_bfloat16*)d, te, tlm, io, oo, cnt, K
    );
    return (int)cudaGetLastError();
}

}  // extern "C"
