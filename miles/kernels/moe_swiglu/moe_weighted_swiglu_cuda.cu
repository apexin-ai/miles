// P9A: Single-pass, 100%-lane-utilized, zero-spill sm_103a CUDA kernels for Megatron Weighted SwiGLU
// (MILES_MOE_SWIGLU_CUDA=1). Replaces torch.compile's 3 fragmented Triton kernels (432 ms/step):
//   - triton_poi_fused__to_copy_mul_silu_split_0 (127.0 ms)
//   - triton_poi_fused__to_copy_add_cat_mul_rsub_sigmoid_silu_split_0 (234.6 ms)
//   - triton_per_fused__to_copy_mul_silu_split_sum_1 (70.7 ms)
// Key wins:
//   1. Exact 5-warp (160 threads) geometry for d_ff=640 (0% wasted lanes vs Triton's 1024 padding!).
//   2. Backward fuses dy (dy1, dy2) AND dweights warp-reduction in ONE pass (reads y & g ONCE instead of 2x!).
//   3. Exact FP32 math matching Megatron's weighted_swiglu / weighted_swiglu_back.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void unpack_bf16x4(uint2 v, float out[4]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  float2 f0 = __bfloat1622float2(p[0]);
  float2 f1 = __bfloat1622float2(p[1]);
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
}

__device__ __forceinline__ uint2 pack_bf16x4(const float in[4]) {
  uint2 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
  p[0] = __floats2bfloat162_rn(in[0], in[1]);
  p[1] = __floats2bfloat162_rn(in[2], in[3]);
  return v;
}

// -----------------------------------------------------------------------------
// 1. Forward: out[m, c] = bf16( (silu(y1[m, c]) * y2[m, c]) * w[m] )
//    Specialized for d_ff=640: 160 threads (5 warps) per row, 4 bf16 (uint2) per thread.
//    Wait: 160 threads * 4 bf16 = 640 bf16 = 1280 bytes (100% coalesced 256B/warp!).
// -----------------------------------------------------------------------------
template <bool W_IS_FP32>
__global__ void __launch_bounds__(160) weighted_swiglu_fwd_d640_kernel(
    const uint2* __restrict__ y_ptr,   // bf16 [M, 1280] -> [M, 320] uint2
    const void* __restrict__ w_ptr,    // fp32 or bf16 [M]
    uint2* __restrict__ out_ptr,       // bf16 [M, 640]  -> [M, 160] uint2
    int64_t M) {
  const int tid = threadIdx.x;  // 0..159
  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    float w;
    if constexpr (W_IS_FP32) {
      w = __ldg(reinterpret_cast<const float*>(w_ptr) + m);
    } else {
      w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(w_ptr) + m));
    }
    const uint2* y_row = y_ptr + m * 320;
    float y1[4], y2[4], out[4];
    unpack_bf16x4(__ldg(y_row + tid), y1);
    unpack_bf16x4(__ldg(y_row + 160 + tid), y2);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float s = y1[k] * fast_sigmoid(y1[k]);
      out[k] = (s * y2[k]) * w;
    }
    out_ptr[m * 160 + tid] = pack_bf16x4(out);
  }
}

template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) weighted_swiglu_fwd_generic_kernel(
    const uint2* __restrict__ y_ptr,
    const void* __restrict__ w_ptr,
    uint2* __restrict__ out_ptr,
    int64_t M,
    int d_v4) {
  const int tid = threadIdx.x;
  const int row_v4 = d_v4 * 2;
  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    float w;
    if constexpr (W_IS_FP32) {
      w = __ldg(reinterpret_cast<const float*>(w_ptr) + m);
    } else {
      w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(w_ptr) + m));
    }
    const uint2* y_row = y_ptr + m * (int64_t)row_v4;
    uint2* out_row = out_ptr + m * (int64_t)d_v4;
    for (int i = tid; i < d_v4; i += 256) {
      float y1[4], y2[4], out[4];
      unpack_bf16x4(__ldg(y_row + i), y1);
      unpack_bf16x4(__ldg(y_row + d_v4 + i), y2);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float s = y1[k] * fast_sigmoid(y1[k]);
        out[k] = (s * y2[k]) * w;
      }
      out_row[i] = pack_bf16x4(out);
    }
  }
}

// -----------------------------------------------------------------------------
// 2. Backward: SINGLE-PASS dy1, dy2 + dw reduction!
//    Matches Megatron weighted_swiglu_back(g, y, weights):
//      gw = g * w
//      sig = sigmoid(y1)
//      silu = y1 * sig
//      dy1 = gw * sig * (1 + y1 * (1 - sig)) * y2
//      dy2 = gw * silu
//      dw  = sum_c (silu * y2 * g)   (in fp32)
// -----------------------------------------------------------------------------
template <bool W_IS_FP32>
__global__ void __launch_bounds__(160) weighted_swiglu_bwd_d640_kernel(
    const uint2* __restrict__ g_ptr,   // bf16 [M, 640]  -> [M, 160] uint2
    const uint2* __restrict__ y_ptr,   // bf16 [M, 1280] -> [M, 320] uint2
    const void* __restrict__ w_ptr,    // fp32 or bf16 [M]
    uint2* __restrict__ dy_ptr,        // bf16 [M, 1280] -> [M, 320] uint2
    void* __restrict__ dw_ptr,         // fp32 or bf16 [M]
    int64_t M) {
  const int tid = threadIdx.x;  // 0..159 (5 warps)
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_warp[5];

  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    float w;
    if constexpr (W_IS_FP32) {
      w = __ldg(reinterpret_cast<const float*>(w_ptr) + m);
    } else {
      w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(w_ptr) + m));
    }
    const uint2* y_row = y_ptr + m * 320;
    float gf[4], y1[4], y2[4], dy1[4], dy2[4];
    unpack_bf16x4(__ldg(g_ptr + m * 160 + tid), gf);
    unpack_bf16x4(__ldg(y_row + tid), y1);
    unpack_bf16x4(__ldg(y_row + 160 + tid), y2);

    float dw_local = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float sig = fast_sigmoid(y1[k]);
      float silu = y1[k] * sig;
      float sw = silu * y2[k];
      dw_local += sw * gf[k];
      float gw = gf[k] * w;
      dy1[k] = gw * (sig * (1.0f + y1[k] * (1.0f - sig))) * y2[k];
      dy2[k] = gw * silu;
    }
    uint2* dy_row = dy_ptr + m * 320;
    dy_row[tid] = pack_bf16x4(dy1);
    dy_row[160 + tid] = pack_bf16x4(dy2);

    // 5-warp reduction for dw[m]
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      dw_local += __shfl_xor_sync(0xFFFFFFFFu, dw_local, off);
    }
    if (lane == 0) s_warp[warp] = dw_local;
    __syncthreads();
    if (tid == 0) {
      float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] + s_warp[4];
      if constexpr (W_IS_FP32) {
        reinterpret_cast<float*>(dw_ptr)[m] = tot;
      } else {
        reinterpret_cast<__nv_bfloat16*>(dw_ptr)[m] = __float2bfloat16_rn(tot);
      }
    }
    __syncthreads();
  }
}

template <bool W_IS_FP32>
__global__ void __launch_bounds__(256) weighted_swiglu_bwd_generic_kernel(
    const uint2* __restrict__ g_ptr,
    const uint2* __restrict__ y_ptr,
    const void* __restrict__ w_ptr,
    uint2* __restrict__ dy_ptr,
    void* __restrict__ dw_ptr,
    int64_t M,
    int d_v4) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_v4 = d_v4 * 2;
  __shared__ float s_warp[8];

  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    float w;
    if constexpr (W_IS_FP32) {
      w = __ldg(reinterpret_cast<const float*>(w_ptr) + m);
    } else {
      w = __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(w_ptr) + m));
    }
    const uint2* g_row = g_ptr + m * (int64_t)d_v4;
    const uint2* y_row = y_ptr + m * (int64_t)row_v4;
    uint2* dy_row = dy_ptr + m * (int64_t)row_v4;
    float dw_local = 0.0f;
    for (int i = tid; i < d_v4; i += 256) {
      float gf[4], y1[4], y2[4], dy1[4], dy2[4];
      unpack_bf16x4(__ldg(g_row + i), gf);
      unpack_bf16x4(__ldg(y_row + i), y1);
      unpack_bf16x4(__ldg(y_row + d_v4 + i), y2);
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float sig = fast_sigmoid(y1[k]);
        float silu = y1[k] * sig;
        dw_local += (silu * y2[k]) * gf[k];
        float gw = gf[k] * w;
        dy1[k] = gw * (sig * (1.0f + y1[k] * (1.0f - sig))) * y2[k];
        dy2[k] = gw * silu;
      }
      dy_row[i] = pack_bf16x4(dy1);
      dy_row[d_v4 + i] = pack_bf16x4(dy2);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      dw_local += __shfl_xor_sync(0xFFFFFFFFu, dw_local, off);
    }
    if (lane == 0) s_warp[warp] = dw_local;
    __syncthreads();
    if (tid == 0) {
      float tot = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3] +
                  s_warp[4] + s_warp[5] + s_warp[6] + s_warp[7];
      if constexpr (W_IS_FP32) {
        reinterpret_cast<float*>(dw_ptr)[m] = tot;
      } else {
        reinterpret_cast<__nv_bfloat16*>(dw_ptr)[m] = __float2bfloat16_rn(tot);
      }
    }
    __syncthreads();
  }
}

extern "C" {

int launch_weighted_swiglu_fwd_bf16(
    const void* y, const void* w, void* out,
    int64_t M, int d_ff, int w_is_fp32, cudaStream_t stream) {
  if (M <= 0 || d_ff <= 0) return 0;
  if ((d_ff & 3) != 0) return -2;
  if (((uintptr_t)y & 7) != 0 || ((uintptr_t)out & 7) != 0 || (w_is_fp32 && ((uintptr_t)w & 3) != 0)) return -3;
  int blocks = (M < 1776) ? (int)M : 1776;  // 12 CTAs/SM * 148 SMs
  if (d_ff == 640) {
    if (w_is_fp32) {
      weighted_swiglu_fwd_d640_kernel<true><<<blocks, 160, 0, stream>>>((const uint2*)y, w, (uint2*)out, M);
    } else {
      weighted_swiglu_fwd_d640_kernel<false><<<blocks, 160, 0, stream>>>((const uint2*)y, w, (uint2*)out, M);
    }
  } else {
    if (w_is_fp32) {
      weighted_swiglu_fwd_generic_kernel<true><<<blocks, 256, 0, stream>>>((const uint2*)y, w, (uint2*)out, M, d_ff >> 2);
    } else {
      weighted_swiglu_fwd_generic_kernel<false><<<blocks, 256, 0, stream>>>((const uint2*)y, w, (uint2*)out, M, d_ff >> 2);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_weighted_swiglu_bwd_bf16(
    const void* g, const void* y, const void* w, void* dy, void* dw,
    int64_t M, int d_ff, int w_is_fp32, cudaStream_t stream) {
  if (M <= 0 || d_ff <= 0) return 0;
  if ((d_ff & 3) != 0) return -2;
  if (((uintptr_t)g & 7) != 0 || ((uintptr_t)y & 7) != 0 || ((uintptr_t)dy & 7) != 0 ||
      (w_is_fp32 && (((uintptr_t)w & 3) != 0 || ((uintptr_t)dw & 3) != 0))) return -3;
  int blocks = (M < 1776) ? (int)M : 1776;
  if (d_ff == 640) {
    if (w_is_fp32) {
      weighted_swiglu_bwd_d640_kernel<true><<<blocks, 160, 0, stream>>>((const uint2*)g, (const uint2*)y, w, (uint2*)dy, dw, M);
    } else {
      weighted_swiglu_bwd_d640_kernel<false><<<blocks, 160, 0, stream>>>((const uint2*)g, (const uint2*)y, w, (uint2*)dy, dw, M);
    }
  } else {
    if (w_is_fp32) {
      weighted_swiglu_bwd_generic_kernel<true><<<blocks, 256, 0, stream>>>((const uint2*)g, (const uint2*)y, w, (uint2*)dy, dw, M, d_ff >> 2);
    } else {
      weighted_swiglu_bwd_generic_kernel<false><<<blocks, 256, 0, stream>>>((const uint2*)g, (const uint2*)y, w, (uint2*)dy, dw, M, d_ff >> 2);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// -----------------------------------------------------------------------------
// 3. Unweighted SwiGLU (for 48 layers of Shared Experts, d_ff=640)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(160) swiglu_fwd_d640_kernel(
    const uint2* __restrict__ y_ptr,
    uint2* __restrict__ out_ptr,
    int64_t M) {
  const int tid = threadIdx.x;
  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    const uint2* y_row = y_ptr + m * 320;
    float y1[4], y2[4], out[4];
    unpack_bf16x4(__ldg(y_row + tid), y1);
    unpack_bf16x4(__ldg(y_row + 160 + tid), y2);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      out[k] = (y1[k] * fast_sigmoid(y1[k])) * y2[k];
    }
    out_ptr[m * 160 + tid] = pack_bf16x4(out);
  }
}

__global__ void __launch_bounds__(160) swiglu_bwd_d640_kernel(
    const uint2* __restrict__ g_ptr,
    const uint2* __restrict__ y_ptr,
    uint2* __restrict__ dy_ptr,
    int64_t M) {
  const int tid = threadIdx.x;
  for (int64_t m = (int64_t)blockIdx.x; m < M; m += (int64_t)gridDim.x) {
    const uint2* y_row = y_ptr + m * 320;
    float gf[4], y1[4], y2[4], dy1[4], dy2[4];
    unpack_bf16x4(__ldg(g_ptr + m * 160 + tid), gf);
    unpack_bf16x4(__ldg(y_row + tid), y1);
    unpack_bf16x4(__ldg(y_row + 160 + tid), y2);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float sig = fast_sigmoid(y1[k]);
      float silu = y1[k] * sig;
      dy1[k] = gf[k] * (sig * (1.0f + y1[k] * (1.0f - sig))) * y2[k];
      dy2[k] = gf[k] * silu;
    }
    uint2* dy_row = dy_ptr + m * 320;
    dy_row[tid] = pack_bf16x4(dy1);
    dy_row[160 + tid] = pack_bf16x4(dy2);
  }
}

int launch_swiglu_fwd_bf16_d640(const void* y, void* out, int64_t M, cudaStream_t stream) {
  if (M <= 0) return 0;
  if (((uintptr_t)y & 7) != 0 || ((uintptr_t)out & 7) != 0) return -3;
  int blocks = (M < 1776) ? (int)M : 1776;
  swiglu_fwd_d640_kernel<<<blocks, 160, 0, stream>>>((const uint2*)y, (uint2*)out, M);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_swiglu_bwd_bf16_d640(const void* g, const void* y, void* dy, int64_t M, cudaStream_t stream) {
  if (M <= 0) return 0;
  if (((uintptr_t)g & 7) != 0 || ((uintptr_t)y & 7) != 0 || ((uintptr_t)dy & 7) != 0) return -3;
  int blocks = (M < 1776) ? (int)M : 1776;
  swiglu_bwd_d640_kernel<<<blocks, 160, 0, stream>>>((const uint2*)g, (const uint2*)y, (uint2*)dy, M);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// Generic unweighted SwiGLU (any d_ff % 4 == 0, e.g. d_ff=160 for TP=4 SharedExpert or d_ff=640 for TP=1)
__global__ void __launch_bounds__(256) swiglu_fwd_generic_kernel(
    const uint2* __restrict__ y_ptr,
    uint2* __restrict__ out_ptr,
    int64_t M,
    int d_vec) {
  const int64_t total_vec = M * (int64_t)d_vec;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec; idx += stride) {
    const int64_t m = idx / d_vec;
    const int c = (int)(idx - m * d_vec);
    const uint2* y_row = y_ptr + m * (2 * d_vec);
    float y1[4], y2[4], out[4];
    unpack_bf16x4(__ldg(y_row + c), y1);
    unpack_bf16x4(__ldg(y_row + d_vec + c), y2);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      out[k] = (y1[k] * fast_sigmoid(y1[k])) * y2[k];
    }
    out_ptr[idx] = pack_bf16x4(out);
  }
}

__global__ void __launch_bounds__(256) swiglu_bwd_generic_kernel(
    const uint2* __restrict__ g_ptr,
    const uint2* __restrict__ y_ptr,
    uint2* __restrict__ dy_ptr,
    int64_t M,
    int d_vec) {
  const int64_t total_vec = M * (int64_t)d_vec;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total_vec; idx += stride) {
    const int64_t m = idx / d_vec;
    const int c = (int)(idx - m * d_vec);
    const uint2* y_row = y_ptr + m * (2 * d_vec);
    float gf[4], y1[4], y2[4], dy1[4], dy2[4];
    unpack_bf16x4(__ldg(g_ptr + idx), gf);
    unpack_bf16x4(__ldg(y_row + c), y1);
    unpack_bf16x4(__ldg(y_row + d_vec + c), y2);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float sig = fast_sigmoid(y1[k]);
      float silu = y1[k] * sig;
      dy1[k] = gf[k] * (sig * (1.0f + y1[k] * (1.0f - sig))) * y2[k];
      dy2[k] = gf[k] * silu;
    }
    uint2* dy_row = dy_ptr + m * (2 * d_vec);
    dy_row[c] = pack_bf16x4(dy1);
    dy_row[d_vec + c] = pack_bf16x4(dy2);
  }
}

int launch_swiglu_fwd_bf16(const void* y, void* out, int64_t M, int d_ff, cudaStream_t stream) {
  if (M <= 0 || d_ff <= 0) return 0;
  if ((d_ff & 3) != 0) return -2;
  if (((uintptr_t)y & 7) != 0 || ((uintptr_t)out & 7) != 0) return -3;
  if (d_ff == 640) {
    int blocks = (M < 1776) ? (int)M : 1776;
    swiglu_fwd_d640_kernel<<<blocks, 160, 0, stream>>>((const uint2*)y, (uint2*)out, M);
  } else {
    int d_vec = d_ff >> 2;
    int64_t total_vec = M * (int64_t)d_vec;
    int64_t need = (total_vec + 255) / 256;
    int blocks = (need < 1776) ? (int)need : 1776;
    swiglu_fwd_generic_kernel<<<blocks, 256, 0, stream>>>((const uint2*)y, (uint2*)out, M, d_vec);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_swiglu_bwd_bf16(const void* g, const void* y, void* dy, int64_t M, int d_ff, cudaStream_t stream) {
  if (M <= 0 || d_ff <= 0) return 0;
  if ((d_ff & 3) != 0) return -2;
  if (((uintptr_t)g & 7) != 0 || ((uintptr_t)y & 7) != 0 || ((uintptr_t)dy & 7) != 0) return -3;
  if (d_ff == 640) {
    int blocks = (M < 1776) ? (int)M : 1776;
    swiglu_bwd_d640_kernel<<<blocks, 160, 0, stream>>>((const uint2*)g, (const uint2*)y, (uint2*)dy, M);
  } else {
    int d_vec = d_ff >> 2;
    int64_t total_vec = M * (int64_t)d_vec;
    int64_t need = (total_vec + 255) / 256;
    int blocks = (need < 1776) ? (int)need : 1776;
    swiglu_bwd_generic_kernel<<<blocks, 256, 0, stream>>>((const uint2*)g, (const uint2*)y, (uint2*)dy, M, d_vec);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
