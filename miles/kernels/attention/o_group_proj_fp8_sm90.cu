// SM90a (Hopper H20-3e / H100 / H200) Fused Inverse-RoPE + Blockwise FP8 Quantization Kernels
// for DeepSeek-V4.1 Attention Output Projection (`o_group_proj`).
//
// Reads `o` [B*S, H_local, 512] bf16 READ-ONLY (never mutates `o`, preserving `o` for DSA backward's
// `delta = sum(o * do)`!), applies inverse RoPE on the trailing 64 dims of each 512-dim head on the fly
// in registers, and emits both row-wise FP8 (1x128) for DeepGEMM fwd NT and optional col-wise FP8
// (128x1) for DeepGEMM wgrad NT. Eliminates the 671 MB `torch.cat` + `clone()` copy completely!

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

template <bool DO_COL>
__global__ void __launch_bounds__(256) inv_rope_quant_row_col_sm90_kernel(
    const __nv_bfloat16* __restrict__ o,
    const float* __restrict__ freqs,
    __nv_fp8_e4m3* __restrict__ row_fp8,
    float* __restrict__ row_sf_buf,
    __nv_fp8_e4m3* __restrict__ col_fp8,
    float* __restrict__ col_sf_buf,
    int S,
    int K,
    int aligned_S
) {
    __shared__ __nv_bfloat16 smem[128][130];

    const int pid_m = blockIdx.x;
    const int pid_k = blockIdx.y;
    const int m_base = pid_m * 128;
    const int k_base = pid_k * 128;
    const bool is_rope_blk = ((pid_k & 3) == 3);  // d = 384..511 inside each 512-dim head

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int col_local = lane_id * 4;
    const int col_global = k_base + col_local;
    const bool is_rope_lane = is_rope_blk && (lane_id >= 16);  // d = 448..511 (last 64 dims)
    const int freq_off = (lane_id - 16) * 4;

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int m_rel = warp_id * 16 + r;
        const int s_idx = m_base + m_rel;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        if (s_idx < S) {
            uint2 ld = *reinterpret_cast<const uint2*>(o + (int64_t)s_idx * K + col_global);
            float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ld.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ld.y));
            v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
            if (is_rope_lane) {
                float4 fr = *reinterpret_cast<const float4*>(freqs + (int64_t)s_idx * 64 + freq_off);
                float r0 = v0 * fr.x + v1 * fr.y;
                float i0 = -v0 * fr.y + v1 * fr.x;
                float r1 = v2 * fr.z + v3 * fr.w;
                float i1 = -v2 * fr.w + v3 * fr.z;
                v0 = __bfloat162float(__float2bfloat16(r0));
                v1 = __bfloat162float(__float2bfloat16(i0));
                v2 = __bfloat162float(__float2bfloat16(r1));
                v3 = __bfloat162float(__float2bfloat16(i1));
            }
        }
        if constexpr (DO_COL) {
            smem[m_rel][col_local + 0] = __float2bfloat16(v0);
            smem[m_rel][col_local + 1] = __float2bfloat16(v1);
            smem[m_rel][col_local + 2] = __float2bfloat16(v2);
            smem[m_rel][col_local + 3] = __float2bfloat16(v3);
        }
        if (s_idx < S) {
            float amax = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            float scale = fmaxf(amax / 448.0f, 1e-12f);
            float inv_s = 1.0f / scale;
            __nv_fp8_e4m3 q0(v0 * inv_s), q1(v1 * inv_s), q2(v2 * inv_s), q3(v3 * inv_s);
            uint32_t packed = (uint32_t)q0.__x | ((uint32_t)q1.__x << 8) | ((uint32_t)q2.__x << 16) | ((uint32_t)q3.__x << 24);
            *reinterpret_cast<uint32_t*>(row_fp8 + (int64_t)s_idx * K + col_global) = packed;
            if (lane_id == 0) row_sf_buf[(int64_t)pid_k * aligned_S + s_idx] = scale;
        }
    }

    if constexpr (DO_COL) {
        __syncthreads();
        const int64_t sf_base = (int64_t)pid_m * K;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int cl = warp_id * 16 + j;
            const int cg = k_base + cl;
            float v0 = __bfloat162float(smem[lane_id + 0][cl]);
            float v1 = __bfloat162float(smem[lane_id + 32][cl]);
            float v2 = __bfloat162float(smem[lane_id + 64][cl]);
            float v3 = __bfloat162float(smem[lane_id + 96][cl]);
            float amax = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            float scale = fmaxf(amax / 448.0f, 1e-12f);
            float inv_s = 1.0f / scale;
            __nv_fp8_e4m3* dst = col_fp8 + (int64_t)cg * S + m_base;
            if (m_base + lane_id + 0 < S) dst[lane_id + 0] = __nv_fp8_e4m3(v0 * inv_s);
            if (m_base + lane_id + 32 < S) dst[lane_id + 32] = __nv_fp8_e4m3(v1 * inv_s);
            if (m_base + lane_id + 64 < S) dst[lane_id + 64] = __nv_fp8_e4m3(v2 * inv_s);
            if (m_base + lane_id + 96 < S) dst[lane_id + 96] = __nv_fp8_e4m3(v3 * inv_s);
            if (lane_id == 0) col_sf_buf[sf_base + cg] = scale;
        }
    }
}

__global__ void __launch_bounds__(256) fwd_rope_tail64_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ dx,
    const float* __restrict__ freqs,
    int S,
    int H
) {
    const int s_idx = blockIdx.x;
    if (s_idx >= S) return;
    const int h = threadIdx.x >> 5;
    const int pair = threadIdx.x & 31;
    if (h >= H) return;
    __nv_bfloat16* ptr = dx + ((int64_t)s_idx * H + h) * 512 + 448 + pair * 2;
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(ptr);
    float2 vf = __bfloat1622float2(v);
    float2 fr = *reinterpret_cast<const float2*>(freqs + (int64_t)s_idx * 64 + pair * 2);
    float outr = vf.x * fr.x - vf.y * fr.y;
    float outi = vf.x * fr.y + vf.y * fr.x;
    *reinterpret_cast<__nv_bfloat162*>(ptr) = __floats2bfloat162_rn(outr, outi);
}

__global__ void __launch_bounds__(256) quant_row_col_2d_sm90_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_fp8_e4m3* __restrict__ row_fp8,
    float* __restrict__ row_sf_buf,
    __nv_fp8_e4m3* __restrict__ col_fp8,
    float* __restrict__ col_sf_buf,
    int M,
    int K,
    int aligned_M
) {
    __shared__ __nv_bfloat16 smem[128][130];
    const int pid_m = blockIdx.x, pid_k = blockIdx.y;
    const int m_base = pid_m * 128, k_base = pid_k * 128;
    const int warp_id = threadIdx.x >> 5, lane_id = threadIdx.x & 31;
    const int col_local = lane_id * 4, col_global = k_base + col_local;

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int m_rel = warp_id * 16 + r, m_idx = m_base + m_rel;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        __nv_bfloat16 b0 = __float2bfloat16(0.f), b1 = b0, b2 = b0, b3 = b0;
        if (m_idx < M) {
            uint2 ld = *reinterpret_cast<const uint2*>(x + (int64_t)m_idx * K + col_global);
            __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&ld.x);
            __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&ld.y);
            b0 = p0.x; b1 = p0.y; b2 = p1.x; b3 = p1.y;
            float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        }
        smem[m_rel][col_local + 0] = b0;
        smem[m_rel][col_local + 1] = b1;
        smem[m_rel][col_local + 2] = b2;
        smem[m_rel][col_local + 3] = b3;
        if (m_idx < M) {
            float scale = fmaxf(warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))) / 448.0f, 1e-12f);
            float inv_s = 1.0f / scale;
            __nv_fp8_e4m3 q0(v0 * inv_s), q1(v1 * inv_s), q2(v2 * inv_s), q3(v3 * inv_s);
            *reinterpret_cast<uint32_t*>(row_fp8 + (int64_t)m_idx * K + col_global) =
                (uint32_t)q0.__x | ((uint32_t)q1.__x << 8) | ((uint32_t)q2.__x << 16) | ((uint32_t)q3.__x << 24);
            if (lane_id == 0) row_sf_buf[(int64_t)pid_k * aligned_M + m_idx] = scale;
        }
    }
    __syncthreads();
    const int64_t sf_base = (int64_t)pid_m * K;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int cl = warp_id * 16 + j, cg = k_base + cl;
        float v0 = __bfloat162float(smem[lane_id + 0][cl]);
        float v1 = __bfloat162float(smem[lane_id + 32][cl]);
        float v2 = __bfloat162float(smem[lane_id + 64][cl]);
        float v3 = __bfloat162float(smem[lane_id + 96][cl]);
        float scale = fmaxf(warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)))) / 448.0f, 1e-12f);
        float inv_s = 1.0f / scale;
        __nv_fp8_e4m3* dst = col_fp8 + (int64_t)cg * M + m_base;
        if (m_base + lane_id + 0 < M) dst[lane_id + 0] = __nv_fp8_e4m3(v0 * inv_s);
        if (m_base + lane_id + 32 < M) dst[lane_id + 32] = __nv_fp8_e4m3(v1 * inv_s);
        if (m_base + lane_id + 64 < M) dst[lane_id + 64] = __nv_fp8_e4m3(v2 * inv_s);
        if (m_base + lane_id + 96 < M) dst[lane_id + 96] = __nv_fp8_e4m3(v3 * inv_s);
        if (lane_id == 0) col_sf_buf[sf_base + cg] = scale;
    }
}

template <bool DO_TRANS>
__global__ void __launch_bounds__(256) quant_weight_2d_block128_sm90_kernel(
    const __nv_bfloat16* __restrict__ w,
    __nv_fp8_e4m3* __restrict__ w_fp8,
    float* __restrict__ w_sf,
    __nv_fp8_e4m3* __restrict__ wT_fp8,
    float* __restrict__ wT_sf,
    int N,
    int K,
    int Nb,
    int Kb
) {
    __shared__ __nv_bfloat16 smem[128][130];
    __shared__ float warp_maxs[8];
    const int pn = blockIdx.x, pk = blockIdx.y;
    const int n_base = pn * 128, k_base = pk * 128;
    const int warp_id = threadIdx.x >> 5, lane_id = threadIdx.x & 31;
    const int col_local = lane_id * 4, col_global = k_base + col_local;

    float local_max = 0.0f;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int nr = warp_id * 16 + r, ng = n_base + nr;
        uint2 ld = *reinterpret_cast<const uint2*>(w + (int64_t)ng * K + col_global);
        __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&ld.x);
        __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&ld.y);
        smem[nr][col_local + 0] = p0.x;
        smem[nr][col_local + 1] = p0.y;
        smem[nr][col_local + 2] = p1.x;
        smem[nr][col_local + 3] = p1.y;
        float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    local_max = warp_max(local_max);
    if (lane_id == 0) warp_maxs[warp_id] = local_max;
    __syncthreads();
    float blk_max = warp_max((lane_id < 8) ? warp_maxs[lane_id] : 0.0f);
    float scale = fmaxf(blk_max / 448.0f, 1e-12f);
    float inv_s = 1.0f / scale;
    if (threadIdx.x == 0) {
        w_sf[(int64_t)pn * Kb + pk] = scale;
        if constexpr (DO_TRANS) wT_sf[(int64_t)pk * Nb + pn] = scale;
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int nr = warp_id * 16 + r, ng = n_base + nr;
        __nv_fp8_e4m3 q0(__bfloat162float(smem[nr][col_local + 0]) * inv_s);
        __nv_fp8_e4m3 q1(__bfloat162float(smem[nr][col_local + 1]) * inv_s);
        __nv_fp8_e4m3 q2(__bfloat162float(smem[nr][col_local + 2]) * inv_s);
        __nv_fp8_e4m3 q3(__bfloat162float(smem[nr][col_local + 3]) * inv_s);
        *reinterpret_cast<uint32_t*>(w_fp8 + (int64_t)ng * K + col_global) =
            (uint32_t)q0.__x | ((uint32_t)q1.__x << 8) | ((uint32_t)q2.__x << 16) | ((uint32_t)q3.__x << 24);
    }
    if constexpr (DO_TRANS) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int kl = warp_id * 16 + j, kg = k_base + kl;
            __nv_fp8_e4m3* dst = wT_fp8 + (int64_t)kg * N + n_base;
            dst[lane_id + 0] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 0][kl]) * inv_s);
            dst[lane_id + 32] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 32][kl]) * inv_s);
            dst[lane_id + 64] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 64][kl]) * inv_s);
            dst[lane_id + 96] = __nv_fp8_e4m3(__bfloat162float(smem[lane_id + 96][kl]) * inv_s);
        }
    }
}

extern "C" {

int launch_inv_rope_quant(
    const void* o, const void* freqs, void* row_fp8, void* row_sf, void* col_fp8, void* col_sf,
    int S, int K, int aligned_S, int do_col, void* stream
) {
    dim3 grid((S + 127) / 128, K / 128);
    cudaStream_t st = (cudaStream_t)stream;
    if (do_col) {
        inv_rope_quant_row_col_sm90_kernel<true><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)o, (const float*)freqs, (__nv_fp8_e4m3*)row_fp8, (float*)row_sf,
            (__nv_fp8_e4m3*)col_fp8, (float*)col_sf, S, K, aligned_S
        );
    } else {
        inv_rope_quant_row_col_sm90_kernel<false><<<grid, 256, 0, st>>>(
            (const __nv_bfloat16*)o, (const float*)freqs, (__nv_fp8_e4m3*)row_fp8, (float*)row_sf,
            (__nv_fp8_e4m3*)col_fp8, (float*)col_sf, S, K, aligned_S
        );
    }
    return (int)cudaGetLastError();
}

int launch_fwd_rope_tail64_inplace(void* dx, const void* freqs, int S, int H, void* stream) {
    fwd_rope_tail64_inplace_bf16_kernel<<<S, 256, 0, (cudaStream_t)stream>>>((__nv_bfloat16*)dx, (const float*)freqs, S, H);
    return (int)cudaGetLastError();
}

int launch_quant_row_col_2d(
    const void* x, void* rf, void* rs, void* cf, void* cs, int M, int K, int aligned_M, void* st
) {
    quant_row_col_2d_sm90_kernel<<<dim3((M + 127) / 128, K / 128), 256, 0, (cudaStream_t)st>>>(
        (const __nv_bfloat16*)x, (__nv_fp8_e4m3*)rf, (float*)rs, (__nv_fp8_e4m3*)cf, (float*)cs, M, K, aligned_M
    );
    return (int)cudaGetLastError();
}

int launch_quant_weight_2d_block128(
    const void* w, void* wf, void* ws, void* wTf, void* wTs, int N, int K, int do_trans, void* st
) {
    int Nb = N / 128, Kb = K / 128;
    if (do_trans) {
        quant_weight_2d_block128_sm90_kernel<true><<<dim3(Nb, Kb), 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)w, (__nv_fp8_e4m3*)wf, (float*)ws, (__nv_fp8_e4m3*)wTf, (float*)wTs, N, K, Nb, Kb
        );
    } else {
        quant_weight_2d_block128_sm90_kernel<false><<<dim3(Nb, Kb), 256, 0, (cudaStream_t)st>>>(
            (const __nv_bfloat16*)w, (__nv_fp8_e4m3*)wf, (float*)ws, (__nv_fp8_e4m3*)wTf, (float*)wTs, N, K, Nb, Kb
        );
    }
    return (int)cudaGetLastError();
}

}  // extern "C"
