// P17D-1 v2: Full 128-bit uint4 vectorized THD RoPE (D=256, D_rot=64, bf16, non-interleaved)
// 1 warp (32 lanes) = 1 token across all H heads; EVERY load/store is 128-bit uint4 (8 bf16)!
// Strict IEEE (-O3, NO --use_fast_math).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ int find_seq_idx_i32(const int32_t* __restrict__ cu, int num_seqs, int t) {
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (cu[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  while (lo + 1 < num_seqs && cu[lo + 1] <= t) lo++;
  return lo;
}

template <bool IS_BWD>
__global__ void __launch_bounds__(256) fused_rope_thd_d256_r64_u4_kernel(
    const __nv_bfloat16* in_ptr,
    const float* __restrict__ freqs_ptr,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* out_ptr,
    int T,
    int H,
    int num_seqs,
    int64_t in_stride_t,
    int64_t in_stride_h,
    int64_t out_stride_t,
    int64_t out_stride_h) {
  const int warp_id = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;  // 0..31
  const int t = warp_id;
  if (t >= T) return;

  const bool can_u4 = (in_stride_h % 8 == 0) && (out_stride_h % 8 == 0) &&
                      (in_stride_t % 8 == 0) && (out_stride_t % 8 == 0) &&
                      (((uintptr_t)in_ptr & 15) == 0) && (((uintptr_t)out_ptr & 15) == 0);

  int pos = t;
  if (cu_seqlens != nullptr) {
    int first_start = (num_seqs > 0) ? __ldg(cu_seqlens) : 0;
    int last_end = (num_seqs > 0) ? __ldg(cu_seqlens + num_seqs) : 0;
    if (num_seqs <= 0 || t < first_start || t >= last_end) {
      if (out_ptr != in_ptr) {
        for (int h = 0; h < H; ++h) {
          const __nv_bfloat16* src_h = in_ptr + (int64_t)t * in_stride_t + (int64_t)h * in_stride_h;
          __nv_bfloat16* dst_h = out_ptr + (int64_t)t * out_stride_t + (int64_t)h * out_stride_h;
          if (can_u4) {
            reinterpret_cast<uint4*>(dst_h)[lane] = __ldg(reinterpret_cast<const uint4*>(src_h) + lane);
          } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) dst_h[lane + k * 32] = __ldg(src_h + lane + k * 32);
          }
        }
      }
      return;
    }
    int seq = find_seq_idx_i32(cu_seqlens, num_seqs, t);
    pos = t - __ldg(cu_seqlens + seq);
  }

  // Lanes 0..31 hold cos/sin for elem 0..31 and 32..63
  const float* f_row = freqs_ptr + (int64_t)pos * 64;
  float f0 = __ldg(f_row + lane);
  float f1 = __ldg(f_row + lane + 32);
  float s0, c0, s1, c1;
  sincosf(f0, &s0, &c0);
  if (f1 == f0) { s1 = s0; c1 = c0; }
  else { sincosf(f1, &s1, &c1); }

  if (can_u4) {
    // Use uint4 for ALL 256 elements (32 uint4s = 1 uint4 per lane)!
    // Lanes 0..7 load/store elements 0..63 via uint4, shuffle pairs across 4 lanes (lane ^ 4)!
    // Wait: lane 0 holds elems [0..7], lane 4 holds elems [32..39]!
    // Lane 0..3 need c0/s0 for 8 elements -> compute via 8-element loop only on lanes 0..3?
    // Even cleaner: pack 2 bf16 -> uint32 (float2) for lanes 0..31? No!
    // Lanes 0..3 own elems [8*l .. 8*l+7] and [32+8*l .. 39+8*l], lanes 8..31 own pass-through uint4s!
    // To avoid 4-lane serial sincosf, ALL 32 lanes compute sincosf above, then shuffle c0/s0/c1/s1 or store to tiny SMEM!
    __shared__ float s_cs[8][4][32];  // 8 warps * 4 arrays * 32 floats = 4 KB!
    const int w = threadIdx.x >> 5;
    s_cs[w][0][lane] = c0;
    s_cs[w][1][lane] = s0;
    s_cs[w][2][lane] = c1;
    s_cs[w][3][lane] = s1;
    __syncwarp();

    for (int h = 0; h < H; ++h) {
      const uint4* src_u4 = reinterpret_cast<const uint4*>(in_ptr + (int64_t)t * in_stride_t + (int64_t)h * in_stride_h);
      uint4* dst_u4 = reinterpret_cast<uint4*>(out_ptr + (int64_t)t * out_stride_t + (int64_t)h * out_stride_h);
      if (lane >= 8) {
        if (out_ptr != in_ptr) {
          dst_u4[lane] = __ldg(src_u4 + lane);
        }
      } else if (lane < 4) {
        uint4 u0 = src_u4[lane];
        uint4 u1 = src_u4[lane + 4];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        uint4 o_u0, o_u1;
        __nv_bfloat162* q0 = reinterpret_cast<__nv_bfloat162*>(&o_u0);
        __nv_bfloat162* q1 = reinterpret_cast<__nv_bfloat162*>(&o_u1);
        const int base = lane * 8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 a = __bfloat1622float2(p0[k]);
          float2 b = __bfloat1622float2(p1[k]);
          int i0 = base + k * 2;
          int i1 = i0 + 1;
          float c0a = s_cs[w][0][i0], s0a = s_cs[w][1][i0], c1a = s_cs[w][2][i0], s1a = s_cs[w][3][i0];
          float c0b = s_cs[w][0][i1], s0b = s_cs[w][1][i1], c1b = s_cs[w][2][i1], s1b = s_cs[w][3][i1];
          float r0a, r1a, r0b, r1b;
          if constexpr (!IS_BWD) {
            r0a = a.x * c0a - b.x * s0a; r1a = b.x * c1a + a.x * s1a;
            r0b = a.y * c0b - b.y * s0b; r1b = b.y * c1b + a.y * s1b;
          } else {
            r0a = a.x * c0a + b.x * s1a; r1a = b.x * c1a - a.x * s0a;
            r0b = a.y * c0b + b.y * s1b; r1b = b.y * c1b - a.y * s0b;
          }
          q0[k] = __floats2bfloat162_rn(r0a, r0b);
          q1[k] = __floats2bfloat162_rn(r1a, r1b);
        }
        dst_u4[lane] = o_u0;
        dst_u4[lane + 4] = o_u1;
      }
    }
  } else {
    for (int h = 0; h < H; ++h) {
      const __nv_bfloat16* src_h = in_ptr + (int64_t)t * in_stride_t + (int64_t)h * in_stride_h;
      __nv_bfloat16* dst_h = out_ptr + (int64_t)t * out_stride_t + (int64_t)h * out_stride_h;
      float v0 = __bfloat162float(__ldg(src_h + lane));
      float v1 = __bfloat162float(__ldg(src_h + lane + 32));
      float o0 = IS_BWD ? (v0 * c0 + v1 * s1) : (v0 * c0 - v1 * s0);
      float o1 = IS_BWD ? (v1 * c1 - v0 * s0) : (v1 * c1 + v0 * s1);
      dst_h[lane] = __float2bfloat16_rn(o0);
      dst_h[lane + 32] = __float2bfloat16_rn(o1);
      if (out_ptr != in_ptr) {
        #pragma unroll
        for (int k = 2; k < 8; ++k) dst_h[lane + k * 32] = __ldg(src_h + lane + k * 32);
      }
    }
  }
}

extern "C" {
int launch_fused_rope_thd_v2(
    const void* inp, const void* freqs, const void* cu_seqlens, void* out,
    int T, int H, int num_seqs,
    int64_t in_st, int64_t in_sh, int64_t out_st, int64_t out_sh,
    int is_bwd, cudaStream_t stream) {
  if (T <= 0 || H <= 0) return 0;
  int grid = (T + 7) / 8;
  if (!is_bwd) {
    fused_rope_thd_d256_r64_u4_kernel<false><<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)inp, (const float*)freqs, (const int32_t*)cu_seqlens, (__nv_bfloat16*)out,
        T, H, num_seqs, in_st, in_sh, out_st, out_sh);
  } else {
    fused_rope_thd_d256_r64_u4_kernel<true><<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)inp, (const float*)freqs, (const int32_t*)cu_seqlens, (__nv_bfloat16*)out,
        T, H, num_seqs, in_st, in_sh, out_st, out_sh);
  }
  return (int)cudaGetLastError();
}
}
