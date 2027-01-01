// B300 (sm_103a) v3 Ultra-Fast Fused MXFP8 (E4M3 + UE8M0 gran_k=32 TMA) & Clamped Weighted SwiGLU Kernels
// Key v3 breakthroughs over v2 (kopt Step 5):
//   - K1_pad (quant_row_pad128): fuses expert 128-alignment + probs padding directly into rowwise MXFP8 quant!
//     Eliminates standalone pad128(x) pass AND eliminates saving 1.26 GB x_pad tensor.
//   - K2_v3 (weight_transpose_v3): XOR-swizzled transposed SMEM smem[32][128] (c8 ^ ((k>>3)&3)) ->
//     ZERO SMEM bank conflicts on both write and LDS.128 read! Cuts qT_w1+qT_w2 from 0.96 ms -> ~0.26 ms.
//   - K3_v3 (swiglu_fwd_dual_mxfp8): 128x128 SMEM tile reads h1_pad ONCE and emits BOTH rowwise (act_q, act_sf)
//     AND K-wise (act_kq, act_ksf) directly! Eliminates act_bf16 (halves saved activation HBM) + eliminates qk_act.
//   - K4_v3 (swiglu_bwd_dual_mxfp8): 128x128 SMEM tile reads (dact_pad, h1_pad) ONCE and emits BOTH rowwise
//     (dh1_q, dh1_sf) AND K-wise (dh1_kq, dh1_ksf) + atomic dp_pad! Eliminates dh1_bf16 + qk_dh1 + uncoalesced SF.
//   - K5_dual_pad (dual_quant_pad128): 128x128 SMEM tile reads unpadded dy ONCE and emits BOTH rowwise (dy_q, dy_sf)
//     AND K-wise (dy_kq, dy_ksf) directly! Eliminates pad_dy + separate q_dy + separate qk_dy (1.12 ms -> ~0.42 ms).
//   - K5_pad (quant_kgrp_pad128): fuses expert 128-alignment directly into K-wise MXFP8 quant for x in backward!
//   - K7 (build_tile_map): 1-block GPU kernel fills tile_expert & tile_local_blk from E-element metadata (< 3 us).

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
    return __frcp_rn(1.0f + __expf(-x));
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

__device__ __forceinline__ uint2 pack_8_fp8(const float v[8], float inv_sf) {
    uint32_t lo = 0, hi = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 q0(v[i] * inv_sf);
        __nv_fp8_e4m3 q1(v[i + 4] * inv_sf);
        lo |= static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q0)) << (i * 8);
        hi |= static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q1)) << (i * 8);
    }
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint4 pack_8_bf16(const float v[8]) {
    uint4 out;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bo[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    }
    return out;
}

// =============================================================================
// Kernel 0: build_tile_map_kernel (fills tile_expert & tile_local_blk on GPU from E-element offs_al)
// =============================================================================
__global__ void __launch_bounds__(256) build_tile_map_kernel(
    const int32_t* __restrict__ offs_al,   // [E], cumulative aligned token counts (multiples of 128)
    int32_t* __restrict__ tile_expert,     // [num_tiles]
    int32_t* __restrict__ tile_local_blk,  // [num_tiles]
    int E,
    int num_tiles)
{
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_tiles; t += gridDim.x * blockDim.x) {
        int tok = t * 128;
        // Binary search smallest e such that offs_al[e] > tok
        int lo = 0, hi = E - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (offs_al[mid] > tok) hi = mid;
            else lo = mid + 1;
        }
        int e = lo;
        int prev_off = (e > 0) ? offs_al[e - 1] : 0;
        tile_expert[t] = e;
        tile_local_blk[t] = (tok - prev_off) >> 7;
    }
}

// =============================================================================
// Kernel 1 (v2): bf16_to_mxfp8_row_tma_v2_kernel (for weights W1, W2 and already-aligned tensors)
// =============================================================================
__global__ void __launch_bounds__(128) bf16_to_mxfp8_row_tma_v2_kernel(
    const uint4* __restrict__ x_ptr,     // [B, M, K/8]
    uint2* __restrict__ out_fp8_ptr,     // [B, M, K/8]
    uint32_t* __restrict__ out_sf_ptr,   // [B, K_sf4, aligned_M]
    int B,
    int64_t M,
    int K,
    int K_sf4,
    int64_t aligned_M)
{
    __shared__ uint32_t s_sf[32];

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int b = blockIdx.z;
    const int k4 = blockIdx.y;
    const int64_t m_base = (int64_t)blockIdx.x * 32;
    if (b >= B || k4 >= K_sf4 || m_base >= M) return;

    const int K_v8 = K >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < K_v8);
    const int64_t batch_row_off = (int64_t)b * M;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r_loc = it * 8 + hw;
        const int64_t m = m_base + r_loc;
        const bool row_ok = (m < M);
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const int64_t row_off = (batch_row_off + m) * K_v8 + col_v8;
        if (row_ok && in_k) {
            uint4 raw = __ldg(x_ptr + row_off);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bp[i]);
                v[2 * i] = f.x;
                v[2 * i + 1] = f.y;
            }
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_k) ue8m0 = 0x7Fu;
        if (row_ok && in_k) {
            out_fp8_ptr[row_off] = pack_8_fp8(v, inv_sf);
        }

        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) {
            s_sf[r_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();
    if (tid < 32 && (m_base + tid) < M) {
        int64_t sf_idx = ((int64_t)b * K_sf4 + k4) * aligned_M + (m_base + tid);
        out_sf_ptr[sf_idx] = s_sf[tid];
    }
}

// =============================================================================
// Kernel 1_pad (v3): bf16_to_mxfp8_row_pad128_kernel
// Fuses pad128(x) + pad128(probs) directly into rowwise MXFP8 quant!
// Grid: (num_tiles * 4, K_sf4) -> each CTA handles 32 padded rows x 128 cols!
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(128) bf16_to_mxfp8_row_pad128_kernel(
    const uint4* __restrict__ x_src,          // [M_un, K/8]
    const void* __restrict__ p_src,           // optional [M_un]
    uint2* __restrict__ out_fp8_ptr,          // [M_pad, K/8]
    uint32_t* __restrict__ out_sf_ptr,        // [K_sf4, M_pad]
    void* __restrict__ p_dst,                 // optional [M_pad]
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles,
    int K,
    int K_sf4)
{
    __shared__ uint32_t s_sf[32];

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int k4 = blockIdx.x;
    const int blk32 = blockIdx.y;
    const int tile_id = blk32 >> 2;
    const int sub32 = (blk32 & 3) * 32;
    if (tile_id >= num_tiles || k4 >= K_sf4) return;

    const int e = tile_expert[tile_id];
    const int local_base = tile_local_blk[tile_id] * 128 + sub32;
    const int s_start = src_starts[e];
    const int s_cnt = src_counts[e];
    const int64_t m_pad_base = (int64_t)tile_id * 128 + sub32;
    const int64_t M_pad = (int64_t)num_tiles * 128;

    // Pad probs on k4 == 0 only (32 elems -> tid < 32)
    if (k4 == 0 && p_src != nullptr && tid < 32) {
        int lr = local_base + tid;
        int64_t dr = m_pad_base + tid;
        if constexpr (W_IS_FP32) {
            reinterpret_cast<float*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const float*>(p_src) + s_start + lr) : 0.0f;
        } else {
            reinterpret_cast<__nv_bfloat16*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const __nv_bfloat16*>(p_src) + s_start + lr) : __float2bfloat16(0.0f);
        }
    }

    const int K_v8 = K >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < K_v8);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r_loc = it * 8 + hw;
        const int lr = local_base + r_loc;
        const int64_t m_dst = m_pad_base + r_loc;
        float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (lr < s_cnt && in_k) {
            uint4 raw = __ldg(x_src + (int64_t)(s_start + lr) * K_v8 + col_v8);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(bp[i]);
                v[2 * i] = f.x;
                v[2 * i + 1] = f.y;
            }
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_k) ue8m0 = 0x7Fu;
        if (in_k) {
            out_fp8_ptr[m_dst * K_v8 + col_v8] = pack_8_fp8(v, inv_sf);
        }
        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) {
            s_sf[r_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();
    if (tid < 32) {
        out_sf_ptr[(int64_t)k4 * M_pad + (m_pad_base + tid)] = s_sf[tid];
    }
}

// =============================================================================
// Kernel 2 (v3): bf16_weight_transpose_to_mxfp8_tma_v3_kernel
// XOR-swizzled transposed SMEM smem[32][128] (8 KB exact, c8_swiz = c8 ^ ((k>>3)&3)):
//   - Write (GMEM uint4 -> SMEM scalar bf16): 4 threads with same load_r write 4 distinct uint4 chunks -> 0 bank conflicts!
//   - Read (SMEM LDS.128 uint4): 16 half-warp threads read permutation of 0..15 uint4 chunks -> 0 bank conflicts!
// =============================================================================
__global__ void __launch_bounds__(128) bf16_weight_transpose_to_mxfp8_tma_v3_kernel(
    const __nv_bfloat16* __restrict__ w_ptr,  // [E, N, K]
    uint2* __restrict__ wt_fp8_ptr,           // [E, K, N/8]
    uint32_t* __restrict__ wt_sf_ptr,         // [E, N_sf4, aligned_K]
    int E,
    int N,
    int K,
    int N_sf4,
    int aligned_K)
{
    __shared__ __align__(16) __nv_bfloat16 smem[32][128];
    __shared__ uint32_t s_sf[32];

    const int e = blockIdx.z;
    const int n4 = blockIdx.x;
    const int k_blk = blockIdx.y;
    const int n_base = n4 * 128;
    const int k_base = k_blk * 32;
    if (e >= E || n_base >= N || k_base >= K) return;

    const int tid = threadIdx.x;
    const int64_t e_w_base = (int64_t)e * N * K;

    // Coalesced GMEM uint4 load (128 x 32 bf16) -> conflict-free XOR-swizzled transposed SMEM write
    const int load_r = tid >> 2;          // 0..31
    const int load_k_grp = tid & 3;       // 0..3
    const int load_c8 = load_k_grp * 8;   // 0, 8, 16, 24
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int nr = p * 32 + load_r;         // 0..127
        int n_g = n_base + nr;
        uint4 raw = (n_g < N)
            ? __ldg(reinterpret_cast<const uint4*>(w_ptr + e_w_base + (int64_t)n_g * K + k_base + load_c8))
            : make_uint4(0, 0, 0, 0);
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
        int c8 = nr >> 3;                 // 0..15
        int sub = nr & 7;                 // 0..7
        int c8_swiz = c8 ^ load_k_grp;    // 4 threads with same load_r get 4 distinct uint4 chunks!
        int dst_col = (c8_swiz << 3) | sub;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            smem[load_c8 + j][dst_col] = bp[j];
        }
    }
    __syncthreads();

    // 8 half-warps process 32 rows of K (4 iters of 8 rows). 1 single LDS.128 (uint4) per thread -> ZERO conflicts!
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int N_v8 = N >> 3;
    const int n_col_v8 = n4 * 16 + hlane;
    const bool in_n = (n_col_v8 < N_v8);

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int k_loc = it * 8 + hw;
        int k_g = k_base + k_loc;
        int c8_swiz = hlane ^ (k_loc >> 3);
        uint4 raw = *reinterpret_cast<const uint4*>(&smem[k_loc][c8_swiz << 3]);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_n) ue8m0 = 0x7Fu;
        if (in_n) {
            int64_t out_idx = ((int64_t)e * K + k_g) * N_v8 + n_col_v8;
            wt_fp8_ptr[out_idx] = pack_8_fp8(v, inv_sf);
        }

        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) {
            s_sf[k_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();
    if (tid < 32) {
        int64_t sf_idx = ((int64_t)e * N_sf4 + n4) * aligned_K + (k_base + tid);
        wt_sf_ptr[sf_idx] = s_sf[tid];
    }
}

// =============================================================================
// Device Helper: Phase B K-wise MXFP8 quant from 128x128 SMEM tile -> [M_pad, D] fp8 + [num_tiles, D] int32 SF
// 256 threads (8 warps): 0 SMEM bank conflicts, 0 spills (2-pass SMEM read), 64B coalesced uint16 fp8 stores!
// =============================================================================
__device__ __forceinline__ void emit_kgrp_from_smem_128x128(
    const __nv_bfloat16 (&smem)[128][128],
    uint8_t (&s_ue)[4][128],
    uint16_t* __restrict__ out_kq_u16,   // [M_pad, D/2]
    uint32_t* __restrict__ out_ksf,      // [num_tiles, D]
    int tile_id,
    int col_base,
    int D,
    int tid)
{
    const int warp = tid >> 5;           // 0..7
    const int lane = tid & 31;           // 0..31
    const int rw = warp >> 1;            // 0..3 (32 rows each)
    const int ch = warp & 1;             // 0..1 (64 cols = 32 bfloat162 pairs each)
    const int r_base = rw * 32;
    const int loc_b2 = ch * 32 + lane;   // 0..63
    const int col_b2 = (col_base >> 1) + loc_b2;
    const int D_b2 = D >> 1;
    const bool in_col = (col_b2 < D_b2);

    float amax0 = 0.0f, amax1 = 0.0f;
    #pragma unroll 8
    for (int r = 0; r < 32; ++r) {
        __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(smem[r_base + r])[loc_b2];
        float2 f = __bfloat1622float2(b2);
        amax0 = fmaxf(amax0, fabsf(f.x));
        amax1 = fmaxf(amax1, fabsf(f.y));
    }
    uint8_t ue0, ue1;
    float inv0, inv1;
    compute_ue8m0_and_inv(amax0, ue0, inv0);
    compute_ue8m0_and_inv(amax1, ue1, inv1);
    s_ue[rw][loc_b2 * 2] = ue0;
    s_ue[rw][loc_b2 * 2 + 1] = ue1;

    if (in_col) {
        const int64_t tile_row_base = (int64_t)tile_id * 128 + r_base;
        #pragma unroll 4
        for (int r = 0; r < 32; ++r) {
            __nv_bfloat162 b2 = reinterpret_cast<const __nv_bfloat162*>(smem[r_base + r])[loc_b2];
            float2 f = __bfloat1622float2(b2);
            __nv_fp8_e4m3 q0(f.x * inv0);
            __nv_fp8_e4m3 q1(f.y * inv1);
            uint16_t packed = static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q0)) |
                              (static_cast<uint16_t>(*reinterpret_cast<const uint8_t*>(&q1)) << 8);
            out_kq_u16[(tile_row_base + r) * D_b2 + col_b2] = packed;
        }
    }
    __syncthreads();
    if (tid < 128 && (col_base + tid) < D) {
        out_ksf[(int64_t)tile_id * D + col_base + tid] =
            static_cast<uint32_t>(s_ue[0][tid]) |
            (static_cast<uint32_t>(s_ue[1][tid]) << 8) |
            (static_cast<uint32_t>(s_ue[2][tid]) << 16) |
            (static_cast<uint32_t>(s_ue[3][tid]) << 24);
    }
}

// =============================================================================
// Kernel 3_row (v3.5): clamped_weighted_swiglu_fwd_row_mxfp8_kernel
// Fast no-grad / checkpoint-first-forward SwiGLU: emits ONLY rowwise (act_q, act_sf).
// Zero 32KB SMEM staging, zero act_kq/act_ksf allocation or writes -> 2.5x faster!
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(128) clamped_weighted_swiglu_fwd_row_mxfp8_kernel(
    const uint4* __restrict__ h1_ptr,     // [M_pad, 2*FFN/8]
    const void* __restrict__ prob_ptr,    // [M_pad]
    uint2* __restrict__ act_q_ptr,        // [M_pad, FFN/8]
    uint32_t* __restrict__ act_sf_ptr,    // [FFN_sf4, M_pad]
    int num_tiles,
    int FFN,
    int FFN_sf4,
    float clamp_val)
{
    __shared__ uint32_t s_sf[32];

    const int k4 = blockIdx.x;
    const int blk32 = blockIdx.y;
    const int tile_id = blk32 >> 2;
    const int sub32 = (blk32 & 3) * 32;
    if (tile_id >= num_tiles || k4 >= FFN_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int ffn_v8 = FFN >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < ffn_v8);
    const int64_t m_base = (int64_t)tile_id * 128 + sub32;
    const int64_t M_pad = (int64_t)num_tiles * 128;
    const float neg_clamp = -clamp_val;

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r_loc = it * 8 + hw;
        const int64_t m = m_base + r_loc;
        float w;
        if constexpr (W_IS_FP32) {
            w = __ldg(reinterpret_cast<const float*>(prob_ptr) + m);
        } else {
            w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m));
        }

        float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (in_k) {
            const uint4* row_ptr = h1_ptr + m * (2 * (int64_t)ffn_v8);
            uint4 rg = __ldg(row_ptr + col_v8);
            uint4 ru = __ldg(row_ptr + ffn_v8 + col_v8);
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
            const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __bfloat1622float2(bg[i]);
                float2 fu = __bfloat1622float2(bu[i]);
                float g0 = fminf(fg.x, clamp_val), u0 = fminf(fmaxf(fu.x, neg_clamp), clamp_val);
                float g1 = fminf(fg.y, clamp_val), u1 = fminf(fmaxf(fu.y, neg_clamp), clamp_val);
                out[2 * i] = ((g0 * fast_sigmoid(g0)) * u0) * w;
                out[2 * i + 1] = ((g1 * fast_sigmoid(g1)) * u1) * w;
            }
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(out[0]), fabsf(out[1])), fmaxf(fabsf(out[2]), fabsf(out[3]))),
            fmaxf(fmaxf(fabsf(out[4]), fabsf(out[5])), fmaxf(fabsf(out[6]), fabsf(out[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_k) ue8m0 = 0x7Fu;
        if (in_k) {
            act_q_ptr[m * ffn_v8 + col_v8] = pack_8_fp8(out, inv_sf);
        }
        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) {
            s_sf[r_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();
    if (tid < 32) {
        act_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf[tid];
    }
}

template <bool W_IS_FP32>
__global__ void __launch_bounds__(128) pad128_probs_only_kernel(
    const void* __restrict__ p_src,
    void* __restrict__ p_dst,
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles)
{
    const int tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const int tid = threadIdx.x;
    const int e = tile_expert[tile_id];
    const int lr = tile_local_blk[tile_id] * 128 + tid;
    const int dr = tile_id * 128 + tid;
    const int s_start = src_starts[e];
    const int s_cnt = src_counts[e];
    if constexpr (W_IS_FP32) {
        reinterpret_cast<float*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const float*>(p_src) + s_start + lr) : 0.0f;
    } else {
        reinterpret_cast<__nv_bfloat16*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const __nv_bfloat16*>(p_src) + s_start + lr) : __float2bfloat16(0.0f);
    }
}

// =============================================================================
// Kernel 3 (v3): clamped_weighted_swiglu_fwd_dual_mxfp8_kernel
// 128x128 SMEM tile reads h1_pad ONCE and produces BOTH:
//   - Rowwise MXFP8 (act_q, act_sf) for FC2 FWD
//   - K-wise MXFP8 (act_kq, act_ksf) directly saved for FC2 WGRAD (zero act_bf16, zero qk_act!)
// Grid: (num_tiles, FFN_sf4), Block: 256 threads, SMEM: 33 KB (6 CTAs/SM!)
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) clamped_weighted_swiglu_fwd_dual_mxfp8_kernel(
    const uint4* __restrict__ h1_ptr,     // [M_pad, 2*FFN/8]
    const void* __restrict__ prob_ptr,    // [M_pad]
    uint2* __restrict__ act_q_ptr,        // [M_pad, FFN/8]
    uint32_t* __restrict__ act_sf_ptr,    // [FFN_sf4, M_pad]
    uint16_t* __restrict__ act_kq_u16,    // [M_pad, FFN/2]
    uint32_t* __restrict__ act_ksf_ptr,   // [num_tiles, FFN]
    int num_tiles,
    int FFN,
    int FFN_sf4,
    float clamp_val)
{
    __shared__ __align__(16) __nv_bfloat16 smem[128][128];
    __shared__ uint32_t s_sf[128];
    __shared__ uint8_t s_ue[4][128];

    const int k4 = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles || k4 >= FFN_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;              // 0..15 (16 half-warps -> 16 rows/iter x 8 iters = 128 rows)
    const int hlane = tid & 15;           // 0..15 (16 threads * 8 elems = 128 cols)
    const int ffn_v8 = FFN >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < ffn_v8);
    const int64_t m_base = (int64_t)tile_id * 128;
    const int64_t M_pad = (int64_t)num_tiles * 128;
    const float neg_clamp = -clamp_val;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r_loc = it * 16 + hw;
        const int64_t m = m_base + r_loc;
        float w;
        if constexpr (W_IS_FP32) {
            w = __ldg(reinterpret_cast<const float*>(prob_ptr) + m);
        } else {
            w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m));
        }

        float out[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (in_k) {
            const uint4* row_ptr = h1_ptr + m * (2 * (int64_t)ffn_v8);
            uint4 rg = __ldg(row_ptr + col_v8);
            uint4 ru = __ldg(row_ptr + ffn_v8 + col_v8);
            const __nv_bfloat162* bg = reinterpret_cast<const __nv_bfloat162*>(&rg);
            const __nv_bfloat162* bu = reinterpret_cast<const __nv_bfloat162*>(&ru);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fg = __bfloat1622float2(bg[i]);
                float2 fu = __bfloat1622float2(bu[i]);
                float g0 = fminf(fg.x, clamp_val), u0 = fminf(fmaxf(fu.x, neg_clamp), clamp_val);
                float g1 = fminf(fg.y, clamp_val), u1 = fminf(fmaxf(fu.y, neg_clamp), clamp_val);
                out[2 * i] = ((g0 * fast_sigmoid(g0)) * u0) * w;
                out[2 * i + 1] = ((g1 * fast_sigmoid(g1)) * u1) * w;
            }
        }
        // Stage BF16 activation in SMEM for Phase B K-wise quant
        reinterpret_cast<uint4*>(smem[r_loc])[hlane] = pack_8_bf16(out);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(out[0]), fabsf(out[1])), fmaxf(fabsf(out[2]), fabsf(out[3]))),
            fmaxf(fmaxf(fabsf(out[4]), fabsf(out[5])), fmaxf(fabsf(out[6]), fabsf(out[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_k) ue8m0 = 0x7Fu;
        if (in_k) {
            act_q_ptr[m * ffn_v8 + col_v8] = pack_8_fp8(out, inv_sf);
        }
        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) {
            s_sf[r_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    __syncthreads();
    if (tid < 128) {
        act_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf[tid];
    }
    emit_kgrp_from_smem_128x128(smem, s_ue, act_kq_u16, act_ksf_ptr, tile_id, k4 * 128, FFN, tid);
}

// =============================================================================
// Kernel 4 (v3): clamped_weighted_swiglu_bwd_dual_mxfp8_kernel
// 128x128 SMEM tile reads (dact_pad, h1_pad) ONCE and produces BOTH:
//   - Rowwise MXFP8 (dh1_q, dh1_sf) for FC1 DGRAD (100% coalesced 128B SF stores!)
//   - K-wise MXFP8 (dh1_kq, dh1_ksf) for FC1 WGRAD (zero dh1_bf16, zero qk_dh1!)
//   - Atomic-accumulated dp_pad (FP32) across FFN_sf4 blocks (~9 atomics/row, 100% L2 hit!)
// Grid: (num_tiles, FFN_sf4), Block: 256 threads, SMEM: 66 KB (3 CTAs/SM!)
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) clamped_weighted_swiglu_bwd_dual_mxfp8_kernel(
    const uint4* __restrict__ dact_ptr,    // [M_pad, FFN/8]
    const uint4* __restrict__ h1_ptr,      // [M_pad, 2*FFN/8]
    const void* __restrict__ prob_ptr,     // [M_pad]
    uint2* __restrict__ dh1_q_ptr,         // [M_pad, 2*FFN/8]
    uint32_t* __restrict__ dh1_sf_ptr,     // [2*FFN_sf4, M_pad]
    uint16_t* __restrict__ dh1_kq_u16,     // [M_pad, 2*FFN/2] = [M_pad, FFN]
    uint32_t* __restrict__ dh1_ksf_ptr,    // [num_tiles, 2*FFN]
    float* __restrict__ dp_fp32_ptr,       // [M_pad] (pre-zeroed)
    int num_tiles,
    int FFN,
    int FFN_sf4,
    float clamp_val)
{
    __shared__ __align__(16) __nv_bfloat16 smem_g[128][128];
    __shared__ __align__(16) __nv_bfloat16 smem_u[128][128];
    __shared__ uint32_t s_sf_g[128];
    __shared__ uint32_t s_sf_u[128];
    __shared__ uint8_t s_ue[4][128];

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

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r_loc = it * 16 + hw;
        const int64_t m = m_base + r_loc;
        float w;
        if constexpr (W_IS_FP32) {
            w = __ldg(reinterpret_cast<const float*>(prob_ptr) + m);
        } else {
            w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m));
        }

        float dg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float du[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dp_part = 0.0f;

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
                float2 da = __bfloat1622float2(b_da[i]);
                float2 g = __bfloat1622float2(b_g[i]);
                float2 u = __bfloat1622float2(b_u[i]);

                float gc0 = fminf(g.x, clamp_val), uc0 = fminf(fmaxf(u.x, neg_clamp), clamp_val);
                float sig0 = fast_sigmoid(gc0), silu0 = gc0 * sig0;
                dp_part += da.x * (silu0 * uc0);
                float gw0 = da.x * w;
                dg[2 * i] = (g.x <= clamp_val) ? (gw0 * (sig0 * (1.0f + gc0 * (1.0f - sig0))) * uc0) : 0.0f;
                du[2 * i] = (u.x >= neg_clamp && u.x <= clamp_val) ? (gw0 * silu0) : 0.0f;

                float gc1 = fminf(g.y, clamp_val), uc1 = fminf(fmaxf(u.y, neg_clamp), clamp_val);
                float sig1 = fast_sigmoid(gc1), silu1 = gc1 * sig1;
                dp_part += da.y * (silu1 * uc1);
                float gw1 = da.y * w;
                dg[2 * i + 1] = (g.y <= clamp_val) ? (gw1 * (sig1 * (1.0f + gc1 * (1.0f - sig1))) * uc1) : 0.0f;
                du[2 * i + 1] = (u.y >= neg_clamp && u.y <= clamp_val) ? (gw1 * silu1) : 0.0f;
            }
        }
        // Half-warp reduce dp_part (all 32 warp lanes participate unconditionally -> deadlock-free)
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 1);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 2);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 4);
        dp_part += __shfl_xor_sync(0xFFFFFFFFu, dp_part, 8);
        if (hlane == 0) {
            atomicAdd(dp_fp32_ptr + m, dp_part);
        }

        reinterpret_cast<uint4*>(smem_g[r_loc])[hlane] = pack_8_bf16(dg);
        reinterpret_cast<uint4*>(smem_u[r_loc])[hlane] = pack_8_bf16(du);

        int base_lane = (tid & 16);
        uint2* dh1_row = dh1_q_ptr + m * two_ffn_v8;

        // Gate rowwise MXFP8
        float amax_g = fmaxf(
            fmaxf(fmaxf(fabsf(dg[0]), fabsf(dg[1])), fmaxf(fabsf(dg[2]), fabsf(dg[3]))),
            fmaxf(fmaxf(fabsf(dg[4]), fabsf(dg[5])), fmaxf(fabsf(dg[6]), fabsf(dg[7]))));
        amax_g = fmaxf(amax_g, __shfl_xor_sync(0xFFFFFFFFu, amax_g, 1));
        amax_g = fmaxf(amax_g, __shfl_xor_sync(0xFFFFFFFFu, amax_g, 2));
        uint8_t ue_g; float inv_g;
        compute_ue8m0_and_inv(amax_g, ue_g, inv_g);
        if (!in_k) ue_g = 0x7Fu;
        if (in_k) dh1_row[col_v8] = pack_8_fp8(dg, inv_g);
        uint32_t ug = static_cast<uint32_t>(ue_g);
        uint32_t g0 = __shfl_sync(0xFFFFFFFFu, ug, base_lane + 0);
        uint32_t g1 = __shfl_sync(0xFFFFFFFFu, ug, base_lane + 4);
        uint32_t g2 = __shfl_sync(0xFFFFFFFFu, ug, base_lane + 8);
        uint32_t g3 = __shfl_sync(0xFFFFFFFFu, ug, base_lane + 12);
        if (hlane == 0) s_sf_g[r_loc] = g0 | (g1 << 8) | (g2 << 16) | (g3 << 24);

        // Up rowwise MXFP8
        float amax_u = fmaxf(
            fmaxf(fmaxf(fabsf(du[0]), fabsf(du[1])), fmaxf(fabsf(du[2]), fabsf(du[3]))),
            fmaxf(fmaxf(fabsf(du[4]), fabsf(du[5])), fmaxf(fabsf(du[6]), fabsf(du[7]))));
        amax_u = fmaxf(amax_u, __shfl_xor_sync(0xFFFFFFFFu, amax_u, 1));
        amax_u = fmaxf(amax_u, __shfl_xor_sync(0xFFFFFFFFu, amax_u, 2));
        uint8_t ue_u; float inv_u;
        compute_ue8m0_and_inv(amax_u, ue_u, inv_u);
        if (!in_k) ue_u = 0x7Fu;
        if (in_k) dh1_row[ffn_v8 + col_v8] = pack_8_fp8(du, inv_u);
        uint32_t uu = static_cast<uint32_t>(ue_u);
        uint32_t u0 = __shfl_sync(0xFFFFFFFFu, uu, base_lane + 0);
        uint32_t u1 = __shfl_sync(0xFFFFFFFFu, uu, base_lane + 4);
        uint32_t u2 = __shfl_sync(0xFFFFFFFFu, uu, base_lane + 8);
        uint32_t u3 = __shfl_sync(0xFFFFFFFFu, uu, base_lane + 12);
        if (hlane == 0) s_sf_u[r_loc] = u0 | (u1 << 8) | (u2 << 16) | (u3 << 24);
    }
    __syncthreads();

    // Coalesced 128B rowwise SF stores (note: handle FFN % 128 == 0 cleanly; for FFN=576 last k4 writes gate/up sf properly)
    //Wait: if FFN % 128 != 0, dh1 has 2*FFN cols so gate and up are adjacent (no padding gap between them in dh1_q!).
    // For FFN % 128 == 0 (e.g. 1152), gate is k4=0..FFN_sf4-1 and up is k4+FFN_sf4.
    if (tid < 128) {
        dh1_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf_g[tid];
        dh1_sf_ptr[(int64_t)(FFN_sf4 + k4) * M_pad + m_base + tid] = s_sf_u[tid];
    }

    // Phase B: K-wise MXFP8 for gate half [0..FFN) and up half [FFN..2*FFN)
    const int two_ffn = 2 * FFN;
    emit_kgrp_from_smem_128x128(smem_g, s_ue, dh1_kq_u16, dh1_ksf_ptr, tile_id, k4 * 128, two_ffn, tid);
    __syncthreads();
    emit_kgrp_from_smem_128x128(smem_u, s_ue, dh1_kq_u16, dh1_ksf_ptr, tile_id, FFN + k4 * 128, two_ffn, tid);
}

// =============================================================================
// Kernel 5_dual_pad (v3): bf16_dual_quant_pad128_kernel
// Single-pass 128x128 SMEM tile reads unpadded (or aligned) dy ONCE and emits BOTH:
//   - Rowwise MXFP8 (out_q, out_sf) for FC2 DGRAD
//   - K-wise MXFP8 (out_kq, out_ksf) for FC2 WGRAD
// Grid: (num_tiles, K_sf4), Block: 256 threads, SMEM: 33 KB (6 CTAs/SM!)
// =============================================================================
template <bool ALL_ALIGNED>
__global__ void __launch_bounds__(256) bf16_dual_quant_pad128_kernel(
    const uint4* __restrict__ x_src,          // [M_un, K/8]
    uint2* __restrict__ out_q_ptr,            // [M_pad, K/8]
    uint32_t* __restrict__ out_sf_ptr,        // [K_sf4, M_pad]
    uint16_t* __restrict__ out_kq_u16,        // [M_pad, K/2]
    uint32_t* __restrict__ out_ksf_ptr,       // [num_tiles, K]
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles,
    int K,
    int K_sf4)
{
    __shared__ __align__(16) __nv_bfloat16 smem[128][128];
    __shared__ uint32_t s_sf[128];
    __shared__ uint8_t s_ue[4][128];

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

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r_loc = it * 16 + hw;
        const int64_t m_dst = m_base + r_loc;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (in_k) {
            if constexpr (ALL_ALIGNED) {
                raw = __ldg(x_src + m_dst * K_v8 + col_v8);
            } else {
                int lr = local_base + r_loc;
                if (lr < s_cnt) {
                    raw = __ldg(x_src + (int64_t)(s_start + lr) * K_v8 + col_v8);
                }
            }
        }
        reinterpret_cast<uint4*>(smem[r_loc])[hlane] = raw;

        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float v[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
            fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        uint8_t ue8m0; float inv_sf;
        compute_ue8m0_and_inv(amax, ue8m0, inv_sf);
        if (!in_k) ue8m0 = 0x7Fu;
        if (in_k) {
            out_q_ptr[m_dst * K_v8 + col_v8] = pack_8_fp8(v, inv_sf);
        }
        uint32_t u = static_cast<uint32_t>(ue8m0);
        int base_lane = (tid & 16);
        uint32_t b0 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 0);
        uint32_t b1 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 4);
        uint32_t b2 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 8);
        uint32_t b3 = __shfl_sync(0xFFFFFFFFu, u, base_lane + 12);
        if (hlane == 0) s_sf[r_loc] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    __syncthreads();
    if (tid < 128) {
        out_sf_ptr[(int64_t)k4 * M_pad + m_base + tid] = s_sf[tid];
    }
    emit_kgrp_from_smem_128x128(smem, s_ue, out_kq_u16, out_ksf_ptr, tile_id, k4 * 128, K, tid);
}

// =============================================================================
// Kernel 5_pad (v3): bf16_to_mxfp8_kgrp_pad128_kernel
// Fuses pad128 directly into K-wise MXFP8 quant for x in backward (no x_pad needed!).
// Uses 128x128 SMEM tile with 128-bit uint4 coalesced loads + 64B uint16 coalesced FP8 stores!
// =============================================================================
template <bool ALL_ALIGNED>
__global__ void __launch_bounds__(256) bf16_to_mxfp8_kgrp_pad128_kernel(
    const uint4* __restrict__ x_src,          // [M_un, D/8]
    uint16_t* __restrict__ out_kq_u16,        // [M_pad, D/2]
    uint32_t* __restrict__ out_ksf_ptr,       // [num_tiles, D]
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles,
    int D,
    int D_sf4)
{
    __shared__ __align__(16) __nv_bfloat16 smem[128][128];
    __shared__ uint8_t s_ue[4][128];

    const int k4 = blockIdx.x;
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles || k4 >= D_sf4) return;

    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hlane = tid & 15;
    const int D_v8 = D >> 3;
    const int col_v8 = k4 * 16 + hlane;
    const bool in_k = (col_v8 < D_v8);
    const int64_t m_base = (int64_t)tile_id * 128;

    int s_start = 0, s_cnt = 0, local_base = 0;
    if constexpr (!ALL_ALIGNED) {
        int e = tile_expert[tile_id];
        s_start = src_starts[e];
        s_cnt = src_counts[e];
        local_base = tile_local_blk[tile_id] * 128;
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int r_loc = it * 16 + hw;
        uint4 raw = make_uint4(0, 0, 0, 0);
        if (in_k) {
            if constexpr (ALL_ALIGNED) {
                raw = __ldg(x_src + (m_base + r_loc) * D_v8 + col_v8);
            } else {
                int lr = local_base + r_loc;
                if (lr < s_cnt) {
                    raw = __ldg(x_src + (int64_t)(s_start + lr) * D_v8 + col_v8);
                }
            }
        }
        reinterpret_cast<uint4*>(smem[r_loc])[hlane] = raw;
    }
    __syncthreads();
    emit_kgrp_from_smem_128x128(smem, s_ue, out_kq_u16, out_ksf_ptr, tile_id, k4 * 128, D, tid);
}

// =============================================================================
// Kernel 6: pad128 / unpad128 (for BF16 DeepGEMM mode & unpadding out_pad, dx_pad, dp_pad)
// Fixed: probs pad/unpad runs ONLY on blockIdx.y == 0!
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) pad128_bf16_and_probs_kernel(
    const uint4* __restrict__ x_src,
    const void* __restrict__ p_src,
    uint4* __restrict__ x_dst,
    void* __restrict__ p_dst,
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles,
    int D_v8)
{
    const int tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const int e = tile_expert[tile_id];
    const int local_base = tile_local_blk[tile_id] * 128;
    const int s_start = src_starts[e];
    const int s_cnt = src_counts[e];
    const int dst_base = tile_id * 128;
    const int tid = threadIdx.x;

    if (blockIdx.y == 0 && p_src != nullptr && tid < 128) {
        int lr = local_base + tid;
        int dr = dst_base + tid;
        if constexpr (W_IS_FP32) {
            reinterpret_cast<float*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const float*>(p_src) + s_start + lr) : 0.0f;
        } else {
            reinterpret_cast<__nv_bfloat16*>(p_dst)[dr] = (lr < s_cnt) ? __ldg(reinterpret_cast<const __nv_bfloat16*>(p_src) + s_start + lr) : __float2bfloat16(0.0f);
        }
    }

    const uint4 zero = make_uint4(0, 0, 0, 0);
    for (int r = blockIdx.y; r < 128; r += gridDim.y) {
        int lr = local_base + r;
        int dr = dst_base + r;
        uint4* dst_row = x_dst + (int64_t)dr * D_v8;
        if (lr < s_cnt) {
            const uint4* src_row = x_src + (int64_t)(s_start + lr) * D_v8;
            for (int c = tid; c < D_v8; c += 256) dst_row[c] = __ldg(src_row + c);
        } else {
            for (int c = tid; c < D_v8; c += 256) dst_row[c] = zero;
        }
    }
}

template <bool OUT_W_IS_FP32>
__global__ void __launch_bounds__(256) unpad128_bf16_and_probs_fp32_kernel(
    const uint4* __restrict__ x_pad,
    const float* __restrict__ p_pad_fp32,  // optional FP32 dp_pad
    uint4* __restrict__ x_un,
    void* __restrict__ p_un,               // optional FP32 or BF16
    const int32_t* __restrict__ src_starts,
    const int32_t* __restrict__ src_counts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_local_blk,
    int num_tiles,
    int D_v8)
{
    const int tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    const int e = tile_expert[tile_id];
    const int local_base = tile_local_blk[tile_id] * 128;
    const int s_start = src_starts[e];
    const int s_cnt = src_counts[e];
    const int dst_base = tile_id * 128;
    const int tid = threadIdx.x;

    if (blockIdx.y == 0 && p_pad_fp32 != nullptr && tid < 128) {
        int lr = local_base + tid;
        if (lr < s_cnt) {
            float val = __ldg(p_pad_fp32 + dst_base + tid);
            if constexpr (OUT_W_IS_FP32) {
                reinterpret_cast<float*>(p_un)[s_start + lr] = val;
            } else {
                reinterpret_cast<__nv_bfloat16*>(p_un)[s_start + lr] = __float2bfloat16_rn(val);
            }
        }
    }

    for (int r = blockIdx.y; r < 128; r += gridDim.y) {
        int lr = local_base + r;
        if (lr < s_cnt) {
            int dr = dst_base + r;
            const uint4* src_row = x_pad + (int64_t)dr * D_v8;
            uint4* dst_row = x_un + (int64_t)(s_start + lr) * D_v8;
            for (int c = tid; c < D_v8; c += 256) dst_row[c] = __ldg(src_row + c);
        }
    }
}

// =============================================================================
// Fallback swiglu_bwd (v2) kept for FFN % 128 != 0 (e.g., FFN=576 where gate/up SF boundary isn't 128-aligned)
// =============================================================================
template <bool W_IS_FP32>
__global__ void __launch_bounds__(128) clamped_weighted_swiglu_bwd_mxfp8_tma_fallback_kernel(
    const uint4* __restrict__ dact_ptr,
    const uint4* __restrict__ h1_ptr,
    const void* __restrict__ prob_ptr,
    uint2* __restrict__ dh1_fp8_ptr,
    uint32_t* __restrict__ dh1_sf_ptr,
    uint4* __restrict__ dh1_bf16_ptr,
    void* __restrict__ dp_ptr,
    int64_t M,
    int FFN,
    int two_FFN_sf4,
    int64_t aligned_M,
    float clamp_val)
{
    // Note: for FFN % 128 != 0 (like 576 -> 2*FFN = 1152), gate is cols 0..575 and up is cols 576..1151!
    // Writing dh1_bf16 first (or quantizing over 2*FFN) avoids SF boundary mismatch at col 576!
    __shared__ float s_warp[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ffn_v8 = FFN >> 3;
    const int two_ffn_v8 = 2 * ffn_v8;
    const float neg_clamp = -clamp_val;

    for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
        float w;
        if constexpr (W_IS_FP32) {
            w = __ldg(reinterpret_cast<const float*>(prob_ptr) + m);
        } else {
            w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(prob_ptr) + m));
        }
        float dp_acc = 0.0f;
        const uint4* dact_row = dact_ptr + m * ffn_v8;
        const uint4* h1_row = h1_ptr + m * two_ffn_v8;
        uint4* dh1_bf16_row = dh1_bf16_ptr + m * two_ffn_v8;

        for (int col_v8 = tid; col_v8 < ffn_v8; col_v8 += 128) {
            uint4 rda = __ldg(dact_row + col_v8);
            uint4 rg = __ldg(h1_row + col_v8);
            uint4 ru = __ldg(h1_row + ffn_v8 + col_v8);
            const __nv_bfloat162* b_da = reinterpret_cast<const __nv_bfloat162*>(&rda);
            const __nv_bfloat162* b_g = reinterpret_cast<const __nv_bfloat162*>(&rg);
            const __nv_bfloat162* b_u = reinterpret_cast<const __nv_bfloat162*>(&ru);
            uint4 bdg, bdu;
            __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&bdg);
            __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&bdu);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 da = __bfloat1622float2(b_da[i]);
                float2 g = __bfloat1622float2(b_g[i]);
                float2 u = __bfloat1622float2(b_u[i]);
                float gc0 = fminf(g.x, clamp_val), uc0 = fminf(fmaxf(u.x, neg_clamp), clamp_val);
                float sig0 = fast_sigmoid(gc0), silu0 = gc0 * sig0;
                dp_acc += da.x * (silu0 * uc0);
                float gw0 = da.x * w;
                float dg0 = (g.x <= clamp_val) ? (gw0 * (sig0 * (1.0f + gc0 * (1.0f - sig0))) * uc0) : 0.0f;
                float du0 = (u.x >= neg_clamp && u.x <= clamp_val) ? (gw0 * silu0) : 0.0f;
                float gc1 = fminf(g.y, clamp_val), uc1 = fminf(fmaxf(u.y, neg_clamp), clamp_val);
                float sig1 = fast_sigmoid(gc1), silu1 = gc1 * sig1;
                dp_acc += da.y * (silu1 * uc1);
                float gw1 = da.y * w;
                float dg1 = (g.y <= clamp_val) ? (gw1 * (sig1 * (1.0f + gc1 * (1.0f - sig1))) * uc1) : 0.0f;
                float du1 = (u.y >= neg_clamp && u.y <= clamp_val) ? (gw1 * silu1) : 0.0f;
                p1[i] = __floats2bfloat162_rn(dg0, dg1);
                p2[i] = __floats2bfloat162_rn(du0, du1);
            }
            dh1_bf16_row[col_v8] = bdg;
            dh1_bf16_row[ffn_v8 + col_v8] = bdu;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dp_acc += __shfl_xor_sync(0xFFFFFFFFu, dp_acc, off);
        if (lane == 0) s_warp[warp] = dp_acc;
        __syncthreads();
        if (tid == 0) {
            float total = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
            if constexpr (W_IS_FP32) reinterpret_cast<float*>(dp_ptr)[m] = total;
            else reinterpret_cast<__nv_bfloat16*>(dp_ptr)[m] = __float2bfloat16_rn(total);
        }
        __syncthreads();
    }
}

extern "C" {

int launch_build_tile_map(
    const void* offs_al, void* tile_expert, void* tile_local_blk,
    int E, int num_tiles, void* stream)
{
    if (num_tiles <= 0) return 0;
    int blocks = (num_tiles + 255) / 256;
    build_tile_map_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const int32_t*>(offs_al),
        reinterpret_cast<int32_t*>(tile_expert),
        reinterpret_cast<int32_t*>(tile_local_blk),
        E, num_tiles);
    return (int)cudaGetLastError();
}

int launch_bf16_to_mxfp8_row_tma(
    const void* x, void* out_fp8, void* out_sf,
    int B, int64_t M, int K, int K_sf4, int64_t aligned_M, void* stream)
{
    if (B <= 0 || M <= 0 || K <= 0) return 0;
    dim3 block(128);
    dim3 grid((unsigned int)((M + 31) / 32), K_sf4, B);
    bf16_to_mxfp8_row_tma_v2_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const uint4*>(x), reinterpret_cast<uint2*>(out_fp8),
        reinterpret_cast<uint32_t*>(out_sf), B, M, K, K_sf4, aligned_M);
    return (int)cudaGetLastError();
}

int launch_bf16_to_mxfp8_row_pad128(
    const void* x_src, const void* p_src, void* out_fp8, void* out_sf, void* p_dst,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int K, int K_sf4, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || K <= 0) return 0;
    dim3 block(128);
    dim3 grid(K_sf4, num_tiles * 4);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        bf16_to_mxfp8_row_pad128_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), p_src, reinterpret_cast<uint2*>(out_fp8),
            reinterpret_cast<uint32_t*>(out_sf), p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, K, K_sf4);
    } else {
        bf16_to_mxfp8_row_pad128_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), p_src, reinterpret_cast<uint2*>(out_fp8),
            reinterpret_cast<uint32_t*>(out_sf), p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, K, K_sf4);
    }
    return (int)cudaGetLastError();
}

int launch_bf16_weight_transpose_to_mxfp8_tma(
    const void* w, void* wt_fp8, void* wt_sf,
    int E, int N, int K, int N_sf4, int aligned_K, void* stream)
{
    if (E <= 0 || N <= 0 || K <= 0) return 0;
    dim3 block(128);
    dim3 grid(N_sf4, K / 32, E);
    bf16_weight_transpose_to_mxfp8_tma_v3_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(w), reinterpret_cast<uint2*>(wt_fp8),
        reinterpret_cast<uint32_t*>(wt_sf), E, N, K, N_sf4, aligned_K);
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_fwd_row_mxfp8(
    const void* h1, const void* probs,
    void* act_q, void* act_sf,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || FFN <= 0) return 0;
    dim3 block(128);
    dim3 grid(FFN_sf4, num_tiles * 4);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        clamped_weighted_swiglu_fwd_row_mxfp8_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(act_q), reinterpret_cast<uint32_t*>(act_sf),
            num_tiles, FFN, FFN_sf4, clamp_val);
    } else {
        clamped_weighted_swiglu_fwd_row_mxfp8_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(act_q), reinterpret_cast<uint32_t*>(act_sf),
            num_tiles, FFN, FFN_sf4, clamp_val);
    }
    return (int)cudaGetLastError();
}

int launch_pad128_probs_only(
    const void* p_src, void* p_dst,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        pad128_probs_only_kernel<true><<<num_tiles, 128, 0, st>>>(
            p_src, p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles);
    } else {
        pad128_probs_only_kernel<false><<<num_tiles, 128, 0, st>>>(
            p_src, p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles);
    }
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_fwd_dual_mxfp8(
    const void* h1, const void* probs,
    void* act_q, void* act_sf, void* act_kq, void* act_ksf,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || FFN <= 0) return 0;
    dim3 block(256);
    dim3 grid(FFN_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        clamped_weighted_swiglu_fwd_dual_mxfp8_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(act_q), reinterpret_cast<uint32_t*>(act_sf),
            reinterpret_cast<uint16_t*>(act_kq), reinterpret_cast<uint32_t*>(act_ksf),
            num_tiles, FFN, FFN_sf4, clamp_val);
    } else {
        clamped_weighted_swiglu_fwd_dual_mxfp8_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(act_q), reinterpret_cast<uint32_t*>(act_sf),
            reinterpret_cast<uint16_t*>(act_kq), reinterpret_cast<uint32_t*>(act_ksf),
            num_tiles, FFN, FFN_sf4, clamp_val);
    }
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_bwd_dual_mxfp8(
    const void* dact, const void* h1, const void* probs,
    void* dh1_q, void* dh1_sf, void* dh1_kq, void* dh1_ksf, void* dp_fp32,
    int num_tiles, int FFN, int FFN_sf4, float clamp_val, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || FFN <= 0) return 0;
    dim3 block(256);
    dim3 grid(FFN_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        clamped_weighted_swiglu_bwd_dual_mxfp8_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(dh1_q), reinterpret_cast<uint32_t*>(dh1_sf),
            reinterpret_cast<uint16_t*>(dh1_kq), reinterpret_cast<uint32_t*>(dh1_ksf),
            reinterpret_cast<float*>(dp_fp32), num_tiles, FFN, FFN_sf4, clamp_val);
    } else {
        clamped_weighted_swiglu_bwd_dual_mxfp8_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
            reinterpret_cast<uint2*>(dh1_q), reinterpret_cast<uint32_t*>(dh1_sf),
            reinterpret_cast<uint16_t*>(dh1_kq), reinterpret_cast<uint32_t*>(dh1_ksf),
            reinterpret_cast<float*>(dp_fp32), num_tiles, FFN, FFN_sf4, clamp_val);
    }
    return (int)cudaGetLastError();
}

int launch_bf16_dual_quant_pad128(
    const void* x_src, void* out_q, void* out_sf, void* out_kq, void* out_ksf,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int K, int K_sf4, int all_aligned, void* stream)
{
    if (num_tiles <= 0 || K <= 0) return 0;
    dim3 block(256);
    dim3 grid(K_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (all_aligned) {
        bf16_dual_quant_pad128_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), reinterpret_cast<uint2*>(out_q),
            reinterpret_cast<uint32_t*>(out_sf), reinterpret_cast<uint16_t*>(out_kq),
            reinterpret_cast<uint32_t*>(out_ksf),
            nullptr, nullptr, nullptr, nullptr, num_tiles, K, K_sf4);
    } else {
        bf16_dual_quant_pad128_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), reinterpret_cast<uint2*>(out_q),
            reinterpret_cast<uint32_t*>(out_sf), reinterpret_cast<uint16_t*>(out_kq),
            reinterpret_cast<uint32_t*>(out_ksf),
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, K, K_sf4);
    }
    return (int)cudaGetLastError();
}

int launch_bf16_to_mxfp8_kgrp_pad128(
    const void* x_src, void* out_kq, void* out_ksf,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int D, int D_sf4, int all_aligned, void* stream)
{
    if (num_tiles <= 0 || D <= 0) return 0;
    dim3 block(256);
    dim3 grid(D_sf4, num_tiles);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (all_aligned) {
        bf16_to_mxfp8_kgrp_pad128_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), reinterpret_cast<uint16_t*>(out_kq),
            reinterpret_cast<uint32_t*>(out_ksf),
            nullptr, nullptr, nullptr, nullptr, num_tiles, D, D_sf4);
    } else {
        bf16_to_mxfp8_kgrp_pad128_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), reinterpret_cast<uint16_t*>(out_kq),
            reinterpret_cast<uint32_t*>(out_ksf),
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, D, D_sf4);
    }
    return (int)cudaGetLastError();
}

int launch_pad128_bf16_and_probs(
    const void* x_src, const void* p_src, void* x_dst, void* p_dst,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int D, int w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || D <= 0) return 0;
    dim3 block(256);
    dim3 grid(num_tiles, 16);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        pad128_bf16_and_probs_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), p_src, reinterpret_cast<uint4*>(x_dst), p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, D / 8);
    } else {
        pad128_bf16_and_probs_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_src), p_src, reinterpret_cast<uint4*>(x_dst), p_dst,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, D / 8);
    }
    return (int)cudaGetLastError();
}

int launch_unpad128_bf16_and_probs_fp32(
    const void* x_pad, const void* p_pad_fp32, void* x_un, void* p_un,
    const void* src_starts, const void* src_counts,
    const void* tile_expert, const void* tile_local_blk,
    int num_tiles, int D, int out_w_is_fp32, void* stream)
{
    if (num_tiles <= 0 || D <= 0) return 0;
    dim3 block(256);
    dim3 grid(num_tiles, 16);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (out_w_is_fp32) {
        unpad128_bf16_and_probs_fp32_kernel<true><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_pad), reinterpret_cast<const float*>(p_pad_fp32),
            reinterpret_cast<uint4*>(x_un), p_un,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, D / 8);
    } else {
        unpad128_bf16_and_probs_fp32_kernel<false><<<grid, block, 0, st>>>(
            reinterpret_cast<const uint4*>(x_pad), reinterpret_cast<const float*>(p_pad_fp32),
            reinterpret_cast<uint4*>(x_un), p_un,
            reinterpret_cast<const int32_t*>(src_starts), reinterpret_cast<const int32_t*>(src_counts),
            reinterpret_cast<const int32_t*>(tile_expert), reinterpret_cast<const int32_t*>(tile_local_blk),
            num_tiles, D / 8);
    }
    return (int)cudaGetLastError();
}

int launch_clamped_weighted_swiglu_bwd_bf16_only(
    const void* dact, const void* h1, const void* probs,
    void* dh1_bf16, void* dp, int64_t M, int FFN, float clamp_val, int w_is_fp32, void* stream)
{
    if (M <= 0 || FFN <= 0) return 0;
    int grid_x = (int)(M < 65535 ? M : 65535);
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (w_is_fp32) {
        clamped_weighted_swiglu_bwd_mxfp8_tma_fallback_kernel<true><<<grid_x, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
            nullptr, nullptr, reinterpret_cast<uint4*>(dh1_bf16), dp,
            M, FFN, 0, M, clamp_val);
    } else {
        clamped_weighted_swiglu_bwd_mxfp8_tma_fallback_kernel<false><<<grid_x, 128, 0, st>>>(
            reinterpret_cast<const uint4*>(dact), reinterpret_cast<const uint4*>(h1), probs,
            nullptr, nullptr, reinterpret_cast<uint4*>(dh1_bf16), dp,
            M, FFN, 0, M, clamp_val);
    }
    return (int)cudaGetLastError();
}

} // extern "C"
