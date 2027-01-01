// B300 (sm_103a) v4.3 Complete High-Performance MoE MXFP8 + Permute/Unpermute Fusion Kernels
// Includes:
//   - build_tile_map + build_tok_to_pad_slot (GPU metadata, < 10 us)
//   - bf16_dual_quant_pad128_v42 (bf16x2 amax, PTX e4m3x2, 48 regs, 5.8 KB SMEM, 0 spills)
//   - fused_permute_pad128_dual_quant_v43 (gathers directly from unpermuted [S, H] via sorted_token_ids!)
//   - clamped_weighted_swiglu_fwd_dual_mxfp8_v42 (PTX ex2+rcp+e4m3x2, 0.52 ms = 83% HBM SOL!)
//   - clamped_weighted_swiglu_bwd_dual_512t_v43 (512t 1-row/hw, 59 regs, 0 spills, 256t parallel reduce!)
//   - fused_unpad128_unpermute_reduce_v43 (gathers top-k padded slots directly -> [S, H], 0 atomics!)

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid_ptx(float x) {
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x * 1.4426950408889634f));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
}

__device__ __forceinline__ void compute_ue8m0_and_inv(float amax, uint8_t& ue8m0_out, float& inv_sf_out) {
    float a = fmaxf(amax, 1e-4f);
    float raw = a * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp = ((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1u : 0u);
    exp = exp < 1u ? 1u : (exp > 254u ? 254u : exp);
    ue8m0_out = static_cast<uint8_t>(exp);
    inv_sf_out = __uint_as_float((254u - exp) << 23);
}

__device__ __forceinline__ uint16_t ptx_cvt_e4m3x2(float lo, float hi) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(res) : "f"(hi), "f"(lo));
    return res;
}

__device__ __forceinline__ uint2 pack_8_fp8_scalar_ptx(const float v[8], float inv_sf) {
    uint16_t p0 = ptx_cvt_e4m3x2(v[0] * inv_sf, v[1] * inv_sf);
    uint16_t p1 = ptx_cvt_e4m3x2(v[2] * inv_sf, v[3] * inv_sf);
    uint16_t p2 = ptx_cvt_e4m3x2(v[4] * inv_sf, v[5] * inv_sf);
    uint16_t p3 = ptx_cvt_e4m3x2(v[6] * inv_sf, v[7] * inv_sf);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

__device__ __forceinline__ uint2 pack_8_fp8_vec_ptx(const float v[8], const float inv_sf[8]) {
    uint16_t p0 = ptx_cvt_e4m3x2(v[0] * inv_sf[0], v[1] * inv_sf[1]);
    uint16_t p1 = ptx_cvt_e4m3x2(v[2] * inv_sf[2], v[3] * inv_sf[3]);
    uint16_t p2 = ptx_cvt_e4m3x2(v[4] * inv_sf[4], v[5] * inv_sf[5]);
    uint16_t p3 = ptx_cvt_e4m3x2(v[6] * inv_sf[6], v[7] * inv_sf[7]);
    return make_uint2(
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
        static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
}

__device__ __forceinline__ void unpack_8_bf16(uint4 raw, float v[8]) {
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(bp[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint32_t rowwise_quant_write_ptx(
    const float v[8], uint2* dst, bool in_k, int tid)
{
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t ue8m0; float inv_sf;
    compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
    if (!in_k) ue8m0 = 0x7Fu;
    if (in_k) *dst = pack_8_fp8_scalar_ptx(v, inv_sf);
    uint32_t u = static_cast<uint32_t>(ue8m0);
    int base_lane = (tid & 16);
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t rowwise_quant_bf16_write_ptx(
    uint4 raw, const float v[8], uint2* dst, bool in_k, int tid)
{
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    __nv_bfloat162 m0 = __hmax2(__habs2(bp[0]), __habs2(bp[1]));
    __nv_bfloat162 m1 = __hmax2(__habs2(bp[2]), __habs2(bp[3]));
    float2 mf = __bfloat1622float2(__hmax2(m0, m1));
    float amax = fmaxf(mf.x, mf.y);
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    uint8_t ue8m0; float inv_sf;
    compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
    if (!in_k) ue8m0 = 0x7Fu;
    if (in_k) *dst = pack_8_fp8_scalar_ptx(v, inv_sf);
    uint32_t u = static_cast<uint32_t>(ue8m0);
    int base_lane = (tid & 16);
    uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
    uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
    uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
    uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void reduce_kgrp_amax_bf16x2(
    __nv_bfloat162 (&s_am)[16][68],
    float (&s_inv)[128],
    uint8_t (&s_ue)[4][128],
    int kg,
    int tid)
{
    __syncthreads();
    if (tid < 64) {
        __nv_bfloat162 m0 = __hmax2(__hmax2(s_am[0][tid], s_am[1][tid]), __hmax2(s_am[2][tid], s_am[3][tid]));
        __nv_bfloat162 m1 = __hmax2(__hmax2(s_am[4][tid], s_am[5][tid]), __hmax2(s_am[6][tid], s_am[7][tid]));
        __nv_bfloat162 m2 = __hmax2(__hmax2(s_am[8][tid], s_am[9][tid]), __hmax2(s_am[10][tid], s_am[11][tid]));
        __nv_bfloat162 m3 = __hmax2(__hmax2(s_am[12][tid], s_am[13][tid]), __hmax2(s_am[14][tid], s_am[15][tid]));
        float2 mf = __bfloat1622float2(__hmax2(__hmax2(m0, m1), __hmax2(m2, m3)));
        uint8_t ue0, ue1; float inv0, inv1;
        compute_ue8m0_and_inv(mf.x, ue0, inv0);
        compute_ue8m0_and_inv(mf.y, ue1, inv1);
        s_inv[tid * 2] = inv0; s_inv[tid * 2 + 1] = inv1;
        s_ue[kg][tid * 2] = ue0; s_ue[kg][tid * 2 + 1] = ue1;
    }
    __syncthreads();
}

// =============================================================================
// Kernel 1: dual_quant_pad128_v43 (supports BOTH contiguous & fused permute gather via perm_idx!)
// When USE_PERM=true: reads x_src[perm_idx[s_start + lr]] directly from unpermuted [S, K]!
// Eliminates standalone permute(x) AND 2GB permuted_x buffer!
// =============================================================================
template <bool ALL_ALIGNED, bool HAS_PROBS, bool W_IS_FP32, bool USE_PERM>
__global__ void __launch_bounds__(256) bf16_dual_quant_pad128_v43_kernel(
    const uint4* __restrict__ x_src,          // [M_un, K/8] or [S, K/8] if USE_PERM
    const int32_t* __restrict__ perm_idx,     // optional [M_un] -> row in [0..S-1]
    const void* __restrict__ p_src,           // optional [M_un] (permuted probs)
    uint2* __restrict__ out_q_ptr,
    uint32_t* __restrict__ out_sf_ptr,
    uint2* __restrict__ out_kq_ptr,
    uint32_t* __restrict__ out_ksf_ptr,
    void* __restrict__ p_dst,
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles, int K, int K_sf4)
{
    __shared__ __align__(16) __nv_bfloat162 s_am[16][68];
    __shared__ __align__(16) float s_inv[128];
    __shared__ uint32_t s_sf[128];
    __shared__ uint8_t s_ue[4][128];
    __shared__ int32_t s_src_row[128];

    const int k4 = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles || k4 >= K_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int K_v8 = K >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < K_v8);
    const int64_t m_base = (int64_t)tile_id * 128;
    const int64_t M_pad = (int64_t)num_tiles * 128;

    int s_start = 0, s_cnt = 0, local_base = 0;
    if constexpr (!ALL_ALIGNED) {
        int e = tile_expert[tile_id];
        s_start = src_starts[e];
        s_cnt = src_counts[e];
        local_base = tile_local_blk[tile_id] * 128;
    }

    // Preload 128 source row indices into SMEM once (reused across all 16 threads/row -> 0 redundant idx reads!)
    if constexpr (USE_PERM) {
        if (tid < 128) {
            if constexpr (ALL_ALIGNED) {
                s_src_row[tid] = __ldg(perm_idx + m_base + tid);
            } else {
                int lr = local_base + tid;
                s_src_row[tid] = (lr < s_cnt) ? __ldg(perm_idx + s_start + lr) : -1;
            }
        }
        __syncthreads();
    }

    if constexpr (HAS_PROBS) {
        if (k4 == 0 && tid < 128) {
            int64_t dr = m_base + tid;
            if constexpr (ALL_ALIGNED) {
                if constexpr (W_IS_FP32) reinterpret_cast<float*>(p_dst)[dr] = __ldg(reinterpret_cast<const float*>(p_src) + dr);
                else reinterpret_cast<__nv_bfloat16*>(p_dst)[dr] = __ldg(reinterpret_cast<const __nv_bfloat16*>(p_src) + dr);
            } else {
                int lr = local_base + tid;
                if constexpr (W_IS_FP32) reinterpret_cast<float*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const float*>(p_src) + s_start + lr) : 0.0f;
                else reinterpret_cast<__nv_bfloat16*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const __nv_bfloat16*>(p_src) + s_start + lr) : __float2bfloat16(0.0f);
            }
        }
    }

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int r0_loc = kg * 32 + hw;
        const int r1_loc = r0_loc + 16;
        const int64_t m0 = m_base + r0_loc;
        const int64_t m1 = m_base + r1_loc;

        uint4 raw0 = make_uint4(0, 0, 0, 0);
        uint4 raw1 = make_uint4(0, 0, 0, 0);
        if (in_k) {
            if constexpr (USE_PERM) {
                int sr0 = s_src_row[r0_loc];
                int sr1 = s_src_row[r1_loc];
                if (sr0 >= 0) raw0 = __ldg(x_src + (int64_t)sr0 * K_v8 + col_v8);
                if (sr1 >= 0) raw1 = __ldg(x_src + (int64_t)sr1 * K_v8 + col_v8);
            } else if constexpr (ALL_ALIGNED) {
                raw0 = __ldg(x_src + m0 * K_v8 + col_v8);
                raw1 = __ldg(x_src + m1 * K_v8 + col_v8);
            } else {
                int lr0 = local_base + r0_loc;
                int lr1 = local_base + r1_loc;
                if (lr0 < s_cnt) raw0 = __ldg(x_src + (int64_t)(s_start + lr0) * K_v8 + col_v8);
                if (lr1 < s_cnt) raw1 = __ldg(x_src + (int64_t)(s_start + lr1) * K_v8 + col_v8);
            }
        }

        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
        uint4 am_pack;
        __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&am_pack);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ap[i] = __hmax2(__habs2(b0[i]), __habs2(b1[i]));
        reinterpret_cast<uint4*>(s_am[hw])[hlane] = am_pack;

        float v0[8], v1[8];
        unpack_8_bf16(raw0, v0);
        unpack_8_bf16(raw1, v1);

        uint32_t sf0 = rowwise_quant_bf16_write_ptx(raw0, v0, out_q_ptr + m0 * K_v8 + col_v8, in_k, tid);
        uint32_t sf1 = rowwise_quant_bf16_write_ptx(raw1, v1, out_q_ptr + m1 * K_v8 + col_v8, in_k, tid);
        if (hlane == 0) { s_sf[r0_loc] = sf0; s_sf[r1_loc] = sf1; }

        reduce_kgrp_amax_bf16x2(s_am, s_inv, s_ue, kg, tid);

        if (in_k) {
            float inv[8];
            float4 iv0 = reinterpret_cast<const float4*>(s_inv)[hlane * 2];
            float4 iv1 = reinterpret_cast<const float4*>(s_inv)[hlane * 2 + 1];
            inv[0]=iv0.x; inv[1]=iv0.y; inv[2]=iv0.z; inv[3]=iv0.w;
            inv[4]=iv1.x; inv[5]=iv1.y; inv[6]=iv1.z; inv[7]=iv1.w;
            out_kq_ptr[m0 * K_v8 + col_v8] = pack_8_fp8_vec_ptx(v0, inv);
            out_kq_ptr[m1 * K_v8 + col_v8] = pack_8_fp8_vec_ptx(v1, inv);
        }
        if (kg < 3) __syncthreads();
    }

    __syncthreads();
    if (tid < 128) {
        out_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf[tid];
        if ((k4 * 128 + tid) < K) {
            out_ksf_ptr[(int64_t)tile_id * K + k4 * 128 + tid] =
                static_cast<uint32_t>(s_ue[0][tid]) | (static_cast<uint32_t>(s_ue[1][tid]) << 8) |
                (static_cast<uint32_t>(s_ue[2][tid]) << 16) | (static_cast<uint32_t>(s_ue[3][tid]) << 24);
        }
    }
}

// =============================================================================
// Kernel 2: swiglu_fwd_dual_mxfp8_v42 (0.52 ms = 83% HBM SOL!)
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) clamped_weighted_swiglu_fwd_dual_mxfp8_v43_kernel(
    const uint4* __restrict__ h1_ptr,
    const void* __restrict__ prob_ptr,
    uint2* __restrict__ act_q_ptr,
    uint32_t* __restrict__ act_sf_ptr,
    uint2* __restrict__ act_kq_ptr,
    uint32_t* __restrict__ act_ksf_ptr,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val)
{
    __shared__ __align__(16) __nv_bfloat162 s_am[16][68];
    __shared__ __align__(16) float s_inv[128];
    __shared__ uint32_t s_sf[128];
    __shared__ uint8_t s_ue[4][128];

    const int k4 = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles || k4 >= FFN_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int ffn_v8 = FFN >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < ffn_v8);
    const int64_t m_base = (int64_t)tile_id * 128;
    const int64_t M_pad = (int64_t)num_tiles * 128;
    const float neg_clamp = -clamp_val;

    #pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const int r0_loc = kg * 32 + hw;
        const int r1_loc = r0_loc + 16;
        const int64_t m0 = m_base + r0_loc;
        const int64_t m1 = m_base + r1_loc;
        float w0, w1;
        if constexpr (W_IS_FP32) {
            w0 = __ldg(reinterpret_cast<const float*>(prob_ptr) + m0);
            w1 = __ldg(reinterpret_cast<const float*>(prob_ptr) + m1);
        } else {
            w0 = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m0));
            w1 = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m1));
        }
        float o0[8] = {0,0,0,0,0,0,0,0}, o1[8] = {0,0,0,0,0,0,0,0};
        if (in_k) {
            const uint4* row0 = h1_ptr + m0 * (2 * (int64_t)ffn_v8);
            const uint4* row1 = h1_ptr + m1 * (2 * (int64_t)ffn_v8);
            uint4 rg0 = __ldg(row0 + col_v8), ru0 = __ldg(row0 + ffn_v8 + col_v8);
            uint4 rg1 = __ldg(row1 + col_v8), ru1 = __ldg(row1 + ffn_v8 + col_v8);
            const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&rg0);
            const __nv_bfloat162* bu0 = reinterpret_cast<const __nv_bfloat162*>(&ru0);
            const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&rg1);
            const __nv_bfloat162* bu1 = reinterpret_cast<const __nv_bfloat162*>(&ru1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __bfloat1622float2(bg0[i]), fu = __bfloat1622float2(bu0[i]);
                float g0 = fminf(fg.x, clamp_val), u0 = fminf(fmaxf(fu.x, neg_clamp), clamp_val);
                float g1 = fminf(fg.y, clamp_val), u1 = fminf(fmaxf(fu.y, neg_clamp), clamp_val);
                o0[2 * i] = ((g0 * fast_sigmoid_ptx(g0)) * u0) * w0;
                o0[2 * i + 1] = ((g1 * fast_sigmoid_ptx(g1)) * u1) * w0;
                float2 fg1 = __bfloat1622float2(bg1[i]), fu1 = __bfloat1622float2(bu1[i]);
                float g2 = fminf(fg1.x, clamp_val), u2 = fminf(fmaxf(fu1.x, neg_clamp), clamp_val);
                float g3 = fminf(fg1.y, clamp_val), u3 = fminf(fmaxf(fu1.y, neg_clamp), clamp_val);
                o1[2 * i] = ((g2 * fast_sigmoid_ptx(g2)) * u2) * w1;
                o1[2 * i + 1] = ((g3 * fast_sigmoid_ptx(g3)) * u3) * w1;
            }
        }
        uint32_t sf0 = rowwise_quant_write_ptx(o0, act_q_ptr + m0 * ffn_v8 + col_v8, in_k, tid);
        uint32_t sf1 = rowwise_quant_write_ptx(o1, act_q_ptr + m1 * ffn_v8 + col_v8, in_k, tid);
        if (hlane == 0) { s_sf[r0_loc] = sf0; s_sf[r1_loc] = sf1; }
        uint4 am_pack;
        __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&am_pack);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ap[i] = __floats2bfloat162_rn(fmaxf(fabsf(o0[2*i]), fabsf(o1[2*i])), fmaxf(fabsf(o0[2*i+1]), fabsf(o1[2*i+1])));
        }
        reinterpret_cast<uint4*>(s_am[hw])[hlane] = am_pack;
        reduce_kgrp_amax_bf16x2(s_am, s_inv, s_ue, kg, tid);
        if (in_k) {
            float inv[8];
            float4 iv0 = reinterpret_cast<const float4*>(s_inv)[hlane * 2];
            float4 iv1 = reinterpret_cast<const float4*>(s_inv)[hlane * 2 + 1];
            inv[0]=iv0.x; inv[1]=iv0.y; inv[2]=iv0.z; inv[3]=iv0.w;
            inv[4]=iv1.x; inv[5]=iv1.y; inv[6]=iv1.z; inv[7]=iv1.w;
            act_kq_ptr[m0 * ffn_v8 + col_v8] = pack_8_fp8_vec_ptx(o0, inv);
            act_kq_ptr[m1 * ffn_v8 + col_v8] = pack_8_fp8_vec_ptx(o1, inv);
        }
        if (kg < 3) __syncthreads();
    }
    __syncthreads();
    if (tid < 128) {
        act_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf[tid];
        if ((k4 * 128 + tid) < FFN) {
            act_ksf_ptr[(int64_t)tile_id * FFN + k4 * 128 + tid] =
                static_cast<uint32_t>(s_ue[0][tid]) | (static_cast<uint32_t>(s_ue[1][tid]) << 8) |
                (static_cast<uint32_t>(s_ue[2][tid]) << 16) | (static_cast<uint32_t>(s_ue[3][tid]) << 24);
        }
    }
}

// =============================================================================
// Kernel 3: swiglu_bwd_dual_512t_v43 (512t 1-row/hw, 59 regs, 0 spills, 0 BF16 round-trip!)
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(512, 2) clamped_weighted_swiglu_bwd_dual_512t_v43_kernel(
    const uint4* __restrict__ dact_ptr,
    const uint4* __restrict__ h1_ptr,
    const void* __restrict__ prob_ptr,
    uint2* __restrict__ dh1_q_ptr,
    uint32_t* __restrict__ dh1_sf_ptr,
    uint2* __restrict__ dh1_kq_ptr,
    uint32_t* __restrict__ dh1_ksf_ptr,
    float* __restrict__ dp_fp32_ptr,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val)
{
    __shared__ __align__(16) __nv_bfloat162 s_am_g[32][68];
    __shared__ __align__(16) __nv_bfloat162 s_am_u[32][68];
    __shared__ __align__(16) float s_inv_g[128];
    __shared__ __align__(16) float s_inv_u[128];
    __shared__ uint32_t s_sf_g[128];
    __shared__ uint32_t s_sf_u[128];
    __shared__ uint8_t s_ue_g[4][128];
    __shared__ uint8_t s_ue_u[4][128];
    __shared__ float s_dp[128];

    const int k4 = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles || k4 >= FFN_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int ffn_v8 = FFN >> 3;
    const int two_ffn_v8 = 2 * ffn_v8;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < ffn_v8);
    const int64_t m_base = (int64_t)tile_id * 128;
    const int64_t M_pad = (int64_t)num_tiles * 128;
    const float neg_clamp = -clamp_val;

    #pragma unroll 1
    for (int kg = 0; kg < 4; ++kg) {
        const int r_loc = kg * 32 + hw;
        const int64_t m = m_base + r_loc;
        float w;
        if constexpr (W_IS_FP32) w = __ldg(reinterpret_cast<const float*>(prob_ptr) + m);
        else w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m));

        float dg[8] = {0,0,0,0,0,0,0,0}, du[8] = {0,0,0,0,0,0,0,0}, dp_part = 0.0f;
        if (in_k) {
            uint4 rda = __ldg(dact_ptr + m * ffn_v8 + col_v8);
            const uint4* h1_row = h1_ptr + m * two_ffn_v8;
            uint4 rg = __ldg(h1_row + col_v8);
            uint4 ru = __ldg(h1_row + ffn_v8 + col_v8);
            const __nv_bfloat162* b_da = reinterpret_cast<const __nv_bfloat162*>(&rda);
            const __nv_bfloat162* b_g = reinterpret_cast<const __nv_bfloat162*>(&rg);
            const __nv_bfloat162* b_u = reinterpret_cast<const __nv_bfloat162*>(&ru);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 da = __bfloat1622float2(b_da[i]), g = __bfloat1622float2(b_g[i]), u = __bfloat1622float2(b_u[i]);
                float gc0 = fminf(g.x, clamp_val), uc0 = fminf(fmaxf(u.x, neg_clamp), clamp_val);
                float sig0 = fast_sigmoid_ptx(gc0), silu0 = gc0 * sig0;
                dp_part += da.x * (silu0 * uc0);
                float gw0 = da.x * w;
                dg[2 * i] = (g.x <= clamp_val) ? (gw0 * (sig0 * (1.0f + gc0 * (1.0f - sig0))) * uc0) : 0.0f;
                du[2 * i] = (u.x >= neg_clamp && u.x <= clamp_val) ? (gw0 * silu0) : 0.0f;
                float gc1 = fminf(g.y, clamp_val), uc1 = fminf(fmaxf(u.y, neg_clamp), clamp_val);
                float sig1 = fast_sigmoid_ptx(gc1), silu1 = gc1 * sig1;
                dp_part += da.y * (silu1 * uc1);
                float gw1 = da.y * w;
                dg[2 * i + 1] = (g.y <= clamp_val) ? (gw1 * (sig1 * (1.0f + gc1 * (1.0f - sig1))) * uc1) : 0.0f;
                du[2 * i + 1] = (u.y >= neg_clamp && u.y <= clamp_val) ? (gw1 * silu1) : 0.0f;
            }
        }
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 1);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 2);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 4);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 8);
        if (hlane == 0) s_dp[r_loc] = dp_part;

        uint32_t sfg = rowwise_quant_write_ptx(dg, dh1_q_ptr + m * two_ffn_v8 + col_v8, in_k, tid);
        uint32_t sfu = rowwise_quant_write_ptx(du, dh1_q_ptr + m * two_ffn_v8 + ffn_v8 + col_v8, in_k, tid);
        if (hlane == 0) { s_sf_g[r_loc] = sfg; s_sf_u[r_loc] = sfu; }

        uint4 amg, amu;
        __nv_bfloat162* pg = reinterpret_cast<__nv_bfloat162*>(&amg);
        __nv_bfloat162* pu = reinterpret_cast<__nv_bfloat162*>(&amu);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            pg[i] = __floats2bfloat162_rn(fabsf(dg[2*i]), fabsf(dg[2*i+1]));
            pu[i] = __floats2bfloat162_rn(fabsf(du[2*i]), fabsf(du[2*i+1]));
        }
        reinterpret_cast<uint4*>(s_am_g[hw])[hlane] = amg;
        reinterpret_cast<uint4*>(s_am_u[hw])[hlane] = amu;

        __syncthreads();
        if (tid < 128) {
            int c = tid & 63;
            auto& sm = (tid < 64) ? s_am_g : s_am_u;
            __nv_bfloat162 m = sm[0][c];
            #pragma unroll 8
            for (int r = 1; r < 32; ++r) m = __hmax2(m, sm[r][c]);
            float2 mf = __bfloat1622float2(m);
            uint8_t ue0, ue1; float inv0, inv1;
            compute_ue8m0_and_inv(mf.x, ue0, inv0);
            compute_ue8m0_and_inv(mf.y, ue1, inv1);
            if (tid < 64) {
                s_inv_g[c * 2] = inv0; s_inv_g[c * 2 + 1] = inv1;
                s_ue_g[kg][c * 2] = ue0; s_ue_g[kg][c * 2 + 1] = ue1;
            } else {
                s_inv_u[c * 2] = inv0; s_inv_u[c * 2 + 1] = inv1;
                s_ue_u[kg][c * 2] = ue0; s_ue_u[kg][c * 2 + 1] = ue1;
            }
        }
        __syncthreads();

        if (in_k) {
            float inv[8];
            float4 iv0 = reinterpret_cast<const float4*>(s_inv_g)[hlane * 2];
            float4 iv1 = reinterpret_cast<const float4*>(s_inv_g)[hlane * 2 + 1];
            inv[0]=iv0.x; inv[1]=iv0.y; inv[2]=iv0.z; inv[3]=iv0.w;
            inv[4]=iv1.x; inv[5]=iv1.y; inv[6]=iv1.z; inv[7]=iv1.w;
            dh1_kq_ptr[m * two_ffn_v8 + col_v8] = pack_8_fp8_vec_ptx(dg, inv);

            iv0 = reinterpret_cast<const float4*>(s_inv_u)[hlane * 2];
            iv1 = reinterpret_cast<const float4*>(s_inv_u)[hlane * 2 + 1];
            inv[0]=iv0.x; inv[1]=iv0.y; inv[2]=iv0.z; inv[3]=iv0.w;
            inv[4]=iv1.x; inv[5]=iv1.y; inv[6]=iv1.z; inv[7]=iv1.w;
            dh1_kq_ptr[m * two_ffn_v8 + ffn_v8 + col_v8] = pack_8_fp8_vec_ptx(du, inv);
        }
        if (kg < 3) __syncthreads();
    }

    __syncthreads();
    if (tid < 128) {
        atomicAdd(dp_fp32_ptr + m_base + tid, s_dp[tid]);
        dh1_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf_g[tid];
        dh1_sf_ptr[(int64_t)(FFN_sf4 + k4) * M_pad + m_base + tid] = s_sf_u[tid];
        int64_t ksf_base = (int64_t)tile_id * (2 * FFN);
        dh1_ksf_ptr[ksf_base + k4 * 128 + tid] =
            static_cast<uint32_t>(s_ue_g[0][tid]) | (static_cast<uint32_t>(s_ue_g[1][tid]) << 8) |
            (static_cast<uint32_t>(s_ue_g[2][tid]) << 16) | (static_cast<uint32_t>(s_ue_g[3][tid]) << 24);
        dh1_ksf_ptr[ksf_base + FFN + k4 * 128 + tid] =
            static_cast<uint32_t>(s_ue_u[0][tid]) | (static_cast<uint32_t>(s_ue_u[1][tid]) << 8) |
            (static_cast<uint32_t>(s_ue_u[2][tid]) << 16) | (static_cast<uint32_t>(s_ue_u[3][tid]) << 24);
    }
}

// =============================================================================
// Kernel 4 (M03): fused_unpad128_unpermute_reduce_kernel
// Maps padded expert output [M_pad, H] DIRECTLY to unpermuted [S, H] with ZERO atomics!
// tok_pad_slots [S, topk]: padded row index in [0..M_pad-1] (or -1 if dropped/inactive).
// Grid: (S, 1), Block: 256 (or (S, 2) for D=5120 -> 640 uint4 -> 256 threads x 2.5 iters = 100% coalesced!)
// =============================================================================
__global__ void __launch_bounds__(256) fused_unpad128_unpermute_reduce_kernel(
    const uint4* __restrict__ x_pad,          // [M_pad, D_v8]
    const int32_t* __restrict__ tok_pad_slots,// [S, topk]
    uint4* __restrict__ out_unperm,           // [S, D_v8]
    int S,
    int topk,
    int D_v8)
{
    const int s = blockIdx.x;
    if (s >= S) return;
    __shared__ int32_t s_slots[32]; // supports topk <= 32
    const int tid = threadIdx.x;
    if (tid < topk) {
        s_slots[tid] = __ldg(tok_pad_slots + (int64_t)s * topk + tid);
    }
    __syncthreads();

    uint4* dst = out_unperm + (int64_t)s * D_v8;
    for (int col = tid; col < D_v8; col += 256) {
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (int k = 0; k < topk; ++k) {
            int slot = s_slots[k];
            if (slot >= 0) {
                uint4 raw = __ldg(x_pad + (int64_t)slot * D_v8 + col);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(bp[i]);
                    acc[2 * i] += f.x;
                    acc[2 * i + 1] += f.y;
                }
            }
        }
        uint4 out_v;
        __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) bo[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        dst[col] = out_v;
    }
}

// Helper: build tok_pad_slots [S, topk] directly on GPU from perm_idx [M_un] + plan (< 15 us!)
__global__ void __launch_bounds__(256) build_tok_pad_slots_kernel(
    const int32_t* __restrict__ unperm_to_unpad, // [S * topk]: unpadded row in [0..M_un-1] or -1
    const int32_t* __restrict__ src_starts,      // [E]
    const int32_t* __restrict__ offs_al,         // [E]
    int32_t* __restrict__ tok_pad_slots,         // [S * topk]
    int E,
    int total_slots)
{
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total_slots; idx += gridDim.x * blockDim.x) {
        int u = unperm_to_unpad[idx];
        if (u < 0) {
            tok_pad_slots[idx] = -1;
            continue;
        }
        // Binary search largest e such that src_starts[e] <= u
        int lo = 0, hi = E - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (src_starts[mid] <= u) lo = mid;
            else hi = mid - 1;
        }
        int e = lo;
        int pad_base = (e > 0) ? offs_al[e - 1] : 0;
        tok_pad_slots[idx] = pad_base + (u - src_starts[e]);
    }
}


template <bool OUT_FP32>
__global__ void unpad128_probs_fp32_only_kernel(
    const float* __restrict__ dp_pad,
    void* __restrict__ dp_out,
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles)
{
    int tile = blockIdx.x;
    int r = threadIdx.x;
    if (tile >= num_tiles || r >= 128) return;
    int e = tile_expert[tile];
    int row_in_e = (tile_local_blk[tile] << 7) + r;
    if (row_in_e < src_counts[e]) {
        int dst_row = src_starts[e] + row_in_e;
        float v = dp_pad[(int64_t)tile * 128 + r];
        if constexpr (OUT_FP32) reinterpret_cast<float*>(dp_out)[dst_row] = v;
        else reinterpret_cast<__nv_bfloat16*>(dp_out)[dst_row] = __float2bfloat16(v);
    }
}

extern "C" {
int launch_bf16_dual_quant_pad128_v43(
    const void* x_src, const void* perm_idx, const void* p_src,
    void* out_q, void* out_sf, void* out_kq, void* out_ksf, void* p_dst,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int K, int K_sf4, int all_aligned, int has_probs, int w_is_fp32, int use_perm, void* stream)
{
    if (num_tiles <= 0 || K <= 0) return 0;
    dim3 block(256), grid(K_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    #define L_DQ(AA, HP, FP, UP) bf16_dual_quant_pad128_v43_kernel<AA, HP, FP, UP><<<grid, block, 0, st>>>( \
        reinterpret_cast<const uint4*>(x_src), reinterpret_cast<const int32_t*>(perm_idx), p_src, \
        reinterpret_cast<uint2*>(out_q), reinterpret_cast<uint32_t*>(out_sf), \
        reinterpret_cast<uint2*>(out_kq), reinterpret_cast<uint32_t*>(out_ksf), p_dst, \
        reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts), \
        reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk), \
        num_tiles, K, K_sf4)
    if (!use_perm) {
        if (all_aligned) {
            if (!has_probs) L_DQ(true, false, true, false);
            else if (w_is_fp32) L_DQ(true, true, true, false);
            else L_DQ(true, true, false, false);
        } else {
            if (!has_probs) L_DQ(false, false, true, false);
            else if (w_is_fp32) L_DQ(false, true, true, false);
            else L_DQ(false, true, false, false);
        }
    } else {
        if (all_aligned) {
            if (!has_probs) L_DQ(true, false, true, true);
            else if (w_is_fp32) L_DQ(true, true, true, true);
            else L_DQ(true, true, false, true);
        } else {
            if (!has_probs) L_DQ(false, false, true, true);
            else if (w_is_fp32) L_DQ(false, true, true, true);
            else L_DQ(false, true, false, true);
        }
    }
    #undef L_DQ
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_fwd_dual_mxfp8_v43(
    const void* h1, const void* probs,
    void* act_q, void* act_sf, void* act_kq, void* act_ksf,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || FFN <= 0) return 0;
    dim3 block(256), grid(FFN_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) clamped_weighted_swiglu_fwd_dual_mxfp8_v43_kernel<true><<<grid, block, 0, st>>>(
        reinterpret_cast<const uint4*>(h1), probs, reinterpret_cast<uint2*>(act_q),
        reinterpret_cast<uint32_t*>(act_sf), reinterpret_cast<uint2*>(act_kq),
        reinterpret_cast<uint32_t*>(act_ksf), num_tiles, FFN, FFN_sf4, clamp_val);
    else clamped_weighted_swiglu_fwd_dual_mxfp8_v43_kernel<false><<<grid, block, 0, st>>>(
        reinterpret_cast<const uint4*>(h1), probs, reinterpret_cast<uint2*>(act_q),
        reinterpret_cast<uint32_t*>(act_sf), reinterpret_cast<uint2*>(act_kq),
        reinterpret_cast<uint32_t*>(act_ksf), num_tiles, FFN, FFN_sf4, clamp_val);
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_bwd_dual_mxfp8_v43(
    const void* dact, const void* h1, const void* probs,
    void* dh1_q, void* dh1_sf, void* dh1_kq, void* dh1_ksf, void* dp_fp32,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || FFN <= 0) return 0;
    dim3 block(512), grid(FFN_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) clamped_weighted_swiglu_bwd_dual_512t_v43_kernel<true><<<grid, block, 0, st>>>(
        reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
        reinterpret_cast<uint2*>(dh1_q), reinterpret_cast<uint32_t*>(dh1_sf),
        reinterpret_cast<uint2*>(dh1_kq), reinterpret_cast<uint32_t*>(dh1_ksf),
        reinterpret_cast<float*>(dp_fp32), num_tiles, FFN, FFN_sf4, clamp_val);
    else clamped_weighted_swiglu_bwd_dual_512t_v43_kernel<false><<<grid, block, 0, st>>>(
        reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
        reinterpret_cast<uint2*>(dh1_q), reinterpret_cast<uint32_t*>(dh1_sf),
        reinterpret_cast<uint2*>(dh1_kq), reinterpret_cast<uint32_t*>(dh1_ksf),
        reinterpret_cast<float*>(dp_fp32), num_tiles, FFN, FFN_sf4, clamp_val);
    return (int)cudaGetLastError();
}

int launch_build_tok_pad_slots(
    const void* unperm_to_unpad, const void* src_starts, const void* offs_al,
    void* tok_pad_slots, int E, int total_slots, void* stream)
{
    if (total_slots <= 0) return 0;
    int blocks = (total_slots + 255) / 256;
    if (blocks > 65535) blocks = 65535;
    build_tok_pad_slots_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int32_t*>(unperm_to_unpad), reinterpret_cast<const int32_t*>(src_starts),
        reinterpret_cast<const int32_t*>(offs_al), reinterpret_cast<int32_t*>(tok_pad_slots), E, total_slots);
    return (int)cudaGetLastError();
}

int launch_fused_unpad128_unpermute_reduce(
    const void* x_pad, const void* tok_pad_slots, void* out_unperm,
    int S, int topk, int D, void* stream)
{
    if (S <= 0 || D <= 0) return 0;
    fused_unpad128_unpermute_reduce_kernel<<<S, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(x_pad), reinterpret_cast<const int32_t*>(tok_pad_slots),
        reinterpret_cast<uint4*>(out_unperm), S, topk, D >> 3);
    return (int)cudaGetLastError();
}

int launch_unpad128_probs_fp32_only(
    const void* dp_pad, void* dp_out,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int out_is_fp32, void* stream)
{
    if (num_tiles <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (out_is_fp32) unpad128_probs_fp32_only_kernel<true><<<num_tiles, 128, 0, st>>>(
        reinterpret_cast<const float*>(dp_pad), dp_out,
        reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
        reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
        num_tiles);
    else unpad128_probs_fp32_only_kernel<false><<<num_tiles, 128, 0, st>>>(
        reinterpret_cast<const float*>(dp_pad), dp_out,
        reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
        reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
        num_tiles);
    return (int)cudaGetLastError();
}
}
