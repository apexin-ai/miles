// Fast 1-pass warp-parallel BF16 Top-K kernel for DSv4.1 MoE Router / FlexTokenDispatcher (N=384, K<=16, e.g. K=6).
// Dual-arch (sm_90a Hopper + sm_103a Blackwell):
// 1 warp (32 lanes) per row: each lane holds 12 elements in FP32 registers (3x uint2 LDG.64 = 384 bf16/warp,
// 256B coalesced per group load).
// Exact deterministic tie-breaking: higher score, then lower expert index (matches torch.topk on bfloat16 bit-for-bit).
// 100% HBM-bandwidth bound, zero shared memory, zero spills, single kernel launch.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ bool better_pair_bf16(float v1, int i1, float v2, int i2) {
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
__global__ void __launch_bounds__(256) moe_topk384_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,  // [T, 384] contiguous (row stride = 768B, 8B-aligned)
    __nv_bfloat16* __restrict__ out_vals,      // [T, K]
    int64_t* __restrict__ out_idx,             // [T, K]
    int T,
    int K) {
  const int64_t warp_id = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (warp_id >= (int64_t)T) return;

  const __nv_bfloat16* row = logits + (size_t)warp_id * 384u;
  // Coalesced vectorized load: 3 x uint2 (4x bf16 each) per lane = 12 bf16/lane across 32 lanes = 384 bf16
  // Layout: lane l loads groups g=0..2 at indices (g * 128 + l * 4 + [0..3])
  float v[12];
  #pragma unroll
  for (int g = 0; g < 3; ++g) {
    const int base = (g << 7) + (lane << 2);
    const uint2 packed = *reinterpret_cast<const uint2*>(row + base);
    __nv_bfloat162 b0, b1;
    memcpy(&b0, &packed.x, sizeof(b0));
    memcpy(&b1, &packed.y, sizeof(b1));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    v[g * 4 + 0] = f0.x;
    v[g * 4 + 1] = f0.y;
    v[g * 4 + 2] = f1.x;
    v[g * 4 + 3] = f1.y;
  }

  __nv_bfloat16* dst_v = out_vals + (size_t)warp_id * (size_t)K;
  int64_t* dst_i = out_idx + (size_t)warp_id * (size_t)K;
  const int lane4 = lane << 2;
  uint16_t alive = 0x0FFFu;  // 12 elements per lane

  for (int step = 0; step < K; ++step) {
    // 1. Local max across remaining alive registers
    float best_v = -INFINITY;
    int best_i = -1;
    int best_slot = -1;
    #pragma unroll
    for (int j = 0; j < 12; ++j) {
      if (alive & (1u << j)) {
        const int cur_i = ((j >> 2) << 7) + lane4 + (j & 3);
        if (better_pair_bf16(v[j], cur_i, best_v, best_i)) {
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
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
      if (better_pair_bf16(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }

    // 3. Lane 0 writes step-th topk output (lossless bf16->f32->bf16 roundtrip)
    if (lane == 0) {
      dst_v[step] = __float2bfloat16_rn(wv);
      dst_i[step] = (int64_t)wi;
    }

    // 4. Winning lane clears its alive bit (handles -INFINITY and NaN without duplicates)
    if (best_i >= 0 && best_i == wi) {
      alive &= (uint16_t)~(1u << best_slot);
    }
  }
}

extern "C" int launch_moe_topk384_bf16(
    const void* logits, void* out_vals, int64_t* out_idx,
    int T, int K, cudaStream_t stream) {
  if (T <= 0 || K <= 0 || K > 16) return (T <= 0) ? 0 : -1;
  if (((uintptr_t)logits & 7) != 0) return -3;
  // 256 threads = 8 warps = 8 rows per CTA
  const int grid = (int)(((int64_t)T + 7) / 8);
  moe_topk384_bf16_kernel<16><<<grid, 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(logits),
      reinterpret_cast<__nv_bfloat16*>(out_vals),
      out_idx,
      T,
      K);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
