// Fast 1-pass warp-parallel FP32 Top-K kernel for MoE Router (N=512, K<=16, e.g., K=10)
// 1 warp (32 lanes) per row: each lane holds 16 elements in registers (4x float4 LDG.128).
// Exact deterministic tie-breaking: higher score, then lower expert index (matches torch.topk).
// 100% HBM-bandwidth bound, zero shared memory, single kernel launch (replaces 7-launch mbtopk).

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ bool better_pair(float v1, int i1, float v2, int i2) {
  // Strict total order: valid index > invalid (-1); NaN > finite (PyTorch topk); higher value > lower; lower index breaks ties.
  if (i1 < 0) return false;
  if (i2 < 0) return true;
  const bool n1 = isnan(v1);
  const bool n2 = isnan(v2);
  if (n1 != n2) return n1;
  if (n1 && n2) return i1 < i2;
  return (v1 > v2) || (v1 == v2 && i1 < i2);
}

template <int K_MAX>
__global__ void __launch_bounds__(256) moe_topk512_f32_kernel(
    const float* __restrict__ logits, // [T, 512] contiguous
    float* __restrict__ out_vals,     // [T, K]
    int64_t* __restrict__ out_idx,    // [T, K]
    int T,
    int K) {
  const int64_t warp_id = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= (int64_t)T) return;

  const float* row = logits + (size_t)warp_id * 512u;
  // Coalesced vectorized load: 4 x float4 per lane = 16 floats/lane across 32 lanes = 512 floats
  // Layout: lane l loads groups g=0..3 at indices (g * 128 + l * 4 + [0..3])
  float v[16];
  #pragma unroll
  for (int g = 0; g < 4; ++g) {
    int base = (g << 7) + (lane << 2);
    float4 f4 = *reinterpret_cast<const float4*>(row + base);
    v[g * 4 + 0] = f4.x;
    v[g * 4 + 1] = f4.y;
    v[g * 4 + 2] = f4.z;
    v[g * 4 + 3] = f4.w;
  }

  float* dst_v = out_vals + (size_t)warp_id * (size_t)K;
  int64_t* dst_i = out_idx + (size_t)warp_id * (size_t)K;
  const int lane4 = lane << 2;
  uint16_t alive = 0xFFFFu;

  for (int step = 0; step < K; ++step) {
    // 1. Local max across remaining alive registers
    float best_v = -INFINITY;
    int best_i = -1;
    int best_slot = -1;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (alive & (1u << j)) {
        const int cur_i = ((j >> 2) << 7) + lane4 + (j & 3);
        if (better_pair(v[j], cur_i, best_v, best_i)) {
          best_v = v[j];
          best_i = cur_i;
          best_slot = j;
        }
      }
    }

    // 2. Warp-wide max reduction (5 shuffles; total order guarantees all lanes agree)
    float wv = best_v;
    int wi = best_i;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
      int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
      if (better_pair(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }

    // 3. Lane 0 writes step-th topk output
    if (lane == 0) {
      dst_v[step] = wv;
      dst_i[step] = (int64_t)wi;
    }

    // 4. Winning lane clears its alive bit (handles -INFINITY and NaN without duplicates)
    if (best_i >= 0 && best_i == wi) {
      alive &= (uint16_t)~(1u << best_slot);
    }
  }
}

template <int K_MAX>
__global__ void __launch_bounds__(256) moe_topk256_f32_kernel(
    const float* __restrict__ logits, // [T, 256] contiguous
    float* __restrict__ out_vals,     // [T, K]
    int64_t* __restrict__ out_idx,    // [T, K]
    int T,
    int K) {
  const int64_t warp_id = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= (int64_t)T) return;

  const float* row = logits + (size_t)warp_id * 256u;
  // Coalesced vectorized load: 2 x float4 per lane = 8 floats/lane across 32 lanes = 256 floats
  // Layout: lane l loads groups g=0..1 at indices (g * 128 + l * 4 + [0..3])
  float v[8];
  #pragma unroll
  for (int g = 0; g < 2; ++g) {
    int base = (g << 7) + (lane << 2);
    float4 f4 = *reinterpret_cast<const float4*>(row + base);
    v[g * 4 + 0] = f4.x;
    v[g * 4 + 1] = f4.y;
    v[g * 4 + 2] = f4.z;
    v[g * 4 + 3] = f4.w;
  }

  float* dst_v = out_vals + (size_t)warp_id * (size_t)K;
  int64_t* dst_i = out_idx + (size_t)warp_id * (size_t)K;
  const int lane4 = lane << 2;
  uint32_t alive = 0xFFu;

  for (int step = 0; step < K; ++step) {
    float best_v = -INFINITY;
    int best_i = -1;
    int best_slot = -1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (alive & (1u << j)) {
        const int cur_i = ((j >> 2) << 7) + lane4 + (j & 3);
        if (better_pair(v[j], cur_i, best_v, best_i)) {
          best_v = v[j];
          best_i = cur_i;
          best_slot = j;
        }
      }
    }

    float wv = best_v;
    int wi = best_i;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
      int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
      if (better_pair(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }

    if (lane == 0) {
      dst_v[step] = wv;
      dst_i[step] = (int64_t)wi;
    }

    if (best_i >= 0 && best_i == wi) {
      alive &= ~(1u << best_slot);
    }
  }
}

extern "C" int launch_moe_topk512_f32(
    const float* logits, float* out_vals, int64_t* out_idx,
    int T, int K, cudaStream_t stream) {
  if (T <= 0 || K <= 0 || K > 16) return (T <= 0) ? 0 : -1;
  if (((uintptr_t)logits & 15) != 0) return -3;
  // 256 threads = 8 warps = 8 rows per CTA
  int grid = (int)(((int64_t)T + 7) / 8);
  moe_topk512_f32_kernel<16><<<grid, 256, 0, stream>>>(logits, out_vals, out_idx, T, K);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int launch_moe_topk256_f32(
    const float* logits, float* out_vals, int64_t* out_idx,
    int T, int K, cudaStream_t stream) {
  if (T <= 0 || K <= 0 || K > 16) return (T <= 0) ? 0 : -1;
  if (((uintptr_t)logits & 15) != 0) return -3;
  int grid = (int)(((int64_t)T + 7) / 8);
  moe_topk256_f32_kernel<16><<<grid, 256, 0, stream>>>(logits, out_vals, out_idx, T, K);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
