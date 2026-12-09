// Fast 1-pass warp-parallel FP32 Top-K kernel for MoE Router (N=512, K<=16, e.g., K=10)
// 1 warp (32 lanes) per row: each lane holds 16 elements in registers (4x float4 LDG.128).
// Exact deterministic tie-breaking: higher score, then lower expert index (matches torch.topk).
// 100% HBM-bandwidth bound, zero shared memory, single kernel launch (replaces 7-launch mbtopk).

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ bool better_pair(float v1, int i1, float v2, int i2) {
  // Higher value wins; NaN handling matches torch (or finite logits); tie -> lower index wins.
  return (v1 > v2) || (v1 == v2 && i1 < i2);
}

template <int K_MAX>
__global__ void __launch_bounds__(256) moe_topk512_f32_kernel(
    const float* __restrict__ logits, // [T, 512] contiguous
    float* __restrict__ out_vals,     // [T, K]
    int64_t* __restrict__ out_idx,    // [T, K]
    int T,
    int K) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_id >= T) return;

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
  const float neg_inf = -INFINITY;
  const int lane4 = lane << 2;

  for (int step = 0; step < K; ++step) {
    // 1. Local max across 16 registers
    float best_v = v[0];
    int best_i = lane4;
    int best_slot = 0;
    #pragma unroll
    for (int j = 1; j < 16; ++j) {
      const int cur_i = ((j >> 2) << 7) + lane4 + (j & 3);
      if (better_pair(v[j], cur_i, best_v, best_i)) {
        best_v = v[j];
        best_i = cur_i;
        best_slot = j;
      }
    }

    // 2. Warp-wide max reduction (5 shuffles)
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

    // 4. Winning lane invalidates its winning register
    if (best_i == wi) {
      // Unrolled masked clear so v[] stays in registers (no local memory spill!)
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        if (j == best_slot) v[j] = neg_inf;
      }
    }
  }
}

extern "C" int launch_moe_topk512_f32(
    const float* logits, float* out_vals, int64_t* out_idx,
    int T, int K, cudaStream_t stream) {
  if (T <= 0 || K <= 0 || K > 16) return (T <= 0) ? 0 : -1;
  // 256 threads = 8 warps = 8 rows per CTA
  int grid = (T + 7) / 8;
  moe_topk512_f32_kernel<16><<<grid, 256, 0, stream>>>(logits, out_vals, out_idx, T, K);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
