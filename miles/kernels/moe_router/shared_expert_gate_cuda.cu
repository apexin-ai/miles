// P11C: 128-bit Vectorized Fused Shared-Expert Scalar Gate Multiply (Fwd + Single-Pass Bwd)
// Replaces PyTorch non-vectorized elementwise_kernel<128,4> + MulBackward0 + reduce_kernel on
// [T, 2560] * [T, 1] (Qwen3.8 125B, 320 threads / 10 warps) and [T, 2048] * [T, 1] (Qwen4-35B,
// 256 threads / 8 warps). Strict IEEE FP32 accumulation (NO --use_fast_math).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
  p[0] = __floats2bfloat162_rn(in[0], in[1]);
  p[1] = __floats2bfloat162_rn(in[2], in[3]);
  p[2] = __floats2bfloat162_rn(in[4], in[5]);
  p[3] = __floats2bfloat162_rn(in[6], in[7]);
  return v;
}

template <int WARPS>
__device__ __forceinline__ float block_reduce_sum_warps(float val, float* s_warp) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    val += __shfl_xor_sync(0xFFFFFFFFu, val, off);
  }
  if (lane == 0) s_warp[warp] = val;
  __syncthreads();
  float tot = 0.0f;
  if (warp == 0) {
    tot = (lane < WARPS) ? s_warp[lane] : 0.0f;
    constexpr int START_OFF = (WARPS <= 8) ? 4 : 8;
    #pragma unroll
    for (int off = START_OFF; off >= 1; off >>= 1) {
      tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
    }
  }
  return tot;
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) shared_gate_mul_fwd_kernel(
    const uint4* __restrict__ x_ptr,          // bf16 [T, THREADS]
    const __nv_bfloat16* __restrict__ g_ptr,  // bf16 [T]
    uint4* __restrict__ y_ptr,                // bf16 [T, THREADS]
    int64_t T) {
  const int tid = threadIdx.x;
  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    const float gv = __bfloat162float(__ldg(g_ptr + t));
    const uint4 xv = __ldg(x_ptr + t * THREADS + tid);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float out[8];
    const float2 x01 = __bfloat1622float2(xp[0]);
    const float2 x23 = __bfloat1622float2(xp[1]);
    const float2 x45 = __bfloat1622float2(xp[2]);
    const float2 x67 = __bfloat1622float2(xp[3]);
    out[0] = x01.x * gv; out[1] = x01.y * gv;
    out[2] = x23.x * gv; out[3] = x23.y * gv;
    out[4] = x45.x * gv; out[5] = x45.y * gv;
    out[6] = x67.x * gv; out[7] = x67.y * gv;
    y_ptr[t * THREADS + tid] = pack_bf16x8(out);
  }
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) shared_gate_mul_bwd_kernel(
    const uint4* __restrict__ dy_ptr,         // bf16 [T, THREADS]
    const uint4* __restrict__ x_ptr,          // bf16 [T, THREADS]
    const __nv_bfloat16* __restrict__ g_ptr,  // bf16 [T]
    uint4* __restrict__ dx_ptr,               // bf16 [T, THREADS]
    __nv_bfloat16* __restrict__ dg_ptr,       // bf16 [T]
    int64_t T) {
  constexpr int WARPS = THREADS / 32;
  __shared__ float s_warp[WARPS];
  const int tid = threadIdx.x;
  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    const float gv = __bfloat162float(__ldg(g_ptr + t));
    const uint4 dyv = __ldg(dy_ptr + t * THREADS + tid);
    const uint4 xv  = __ldg(x_ptr + t * THREADS + tid);
    const __nv_bfloat162* dyp = reinterpret_cast<const __nv_bfloat162*>(&dyv);
    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);

    const float2 d01 = __bfloat1622float2(dyp[0]);
    const float2 x01 = __bfloat1622float2(xp[0]);
    const float2 d23 = __bfloat1622float2(dyp[1]);
    const float2 x23 = __bfloat1622float2(xp[1]);
    const float2 d45 = __bfloat1622float2(dyp[2]);
    const float2 x45 = __bfloat1622float2(xp[2]);
    const float2 d67 = __bfloat1622float2(dyp[3]);
    const float2 x67 = __bfloat1622float2(xp[3]);

    float dx[8];
    dx[0] = d01.x * gv; dx[1] = d01.y * gv;
    dx[2] = d23.x * gv; dx[3] = d23.y * gv;
    dx[4] = d45.x * gv; dx[5] = d45.y * gv;
    dx[6] = d67.x * gv; dx[7] = d67.y * gv;
    dx_ptr[t * THREADS + tid] = pack_bf16x8(dx);

    float acc = d01.x * x01.x + d01.y * x01.y
              + d23.x * x23.x + d23.y * x23.y
              + d45.x * x45.x + d45.y * x45.y
              + d67.x * x67.x + d67.y * x67.y;
    float tot = block_reduce_sum_warps<WARPS>(acc, s_warp);
    if (tid == 0) {
      dg_ptr[t] = __float2bfloat16_rn(tot);
    }
    __syncthreads();
  }
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) shared_gate_mul_add_fwd_kernel(
    const uint4* __restrict__ moe_ptr,        // bf16 [T, THREADS]
    const uint4* __restrict__ x_ptr,          // bf16 [T, THREADS]
    const __nv_bfloat16* __restrict__ g_ptr,  // bf16 [T]
    uint4* __restrict__ y_ptr,                // bf16 [T, THREADS]
    int64_t T) {
  const int tid = threadIdx.x;
  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    const float gv = __bfloat162float(__ldg(g_ptr + t));
    const uint4 mv = __ldg(moe_ptr + t * THREADS + tid);
    const uint4 xv = __ldg(x_ptr + t * THREADS + tid);
    const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&mv);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 m01 = __bfloat1622float2(mp[0]); const float2 x01 = __bfloat1622float2(xp[0]);
    const float2 m23 = __bfloat1622float2(mp[1]); const float2 x23 = __bfloat1622float2(xp[1]);
    const float2 m45 = __bfloat1622float2(mp[2]); const float2 x45 = __bfloat1622float2(xp[2]);
    const float2 m67 = __bfloat1622float2(mp[3]); const float2 x67 = __bfloat1622float2(xp[3]);
    float out[8];
    out[0] = m01.x + __bfloat162float(__float2bfloat16_rn(x01.x * gv));
    out[1] = m01.y + __bfloat162float(__float2bfloat16_rn(x01.y * gv));
    out[2] = m23.x + __bfloat162float(__float2bfloat16_rn(x23.x * gv));
    out[3] = m23.y + __bfloat162float(__float2bfloat16_rn(x23.y * gv));
    out[4] = m45.x + __bfloat162float(__float2bfloat16_rn(x45.x * gv));
    out[5] = m45.y + __bfloat162float(__float2bfloat16_rn(x45.y * gv));
    out[6] = m67.x + __bfloat162float(__float2bfloat16_rn(x67.x * gv));
    out[7] = m67.y + __bfloat162float(__float2bfloat16_rn(x67.y * gv));
    y_ptr[t * THREADS + tid] = pack_bf16x8(out);
  }
}

extern "C" {

// ---- Qwen3.8 125B (C=2560, 320 threads / 10 warps) ----
int launch_shared_gate_mul_fwd_c2560_bf16(
    const void* x, const void* g, void* y, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)x & 15) != 0 || ((uintptr_t)y & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_fwd_kernel<320><<<blocks, 320, 0, stream>>>(
      (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)y, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_shared_gate_mul_bwd_c2560_bf16(
    const void* dy, const void* x, const void* g, void* dx, void* dg, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)dy & 15) != 0 || ((uintptr_t)x & 15) != 0 || ((uintptr_t)dx & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_bwd_kernel<320><<<blocks, 320, 0, stream>>>(
      (const uint4*)dy, (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)dx, (__nv_bfloat16*)dg, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_shared_gate_mul_add_fwd_c2560_bf16(
    const void* moe, const void* x, const void* g, void* y, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)moe & 15) != 0 || ((uintptr_t)x & 15) != 0 || ((uintptr_t)y & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_add_fwd_kernel<320><<<blocks, 320, 0, stream>>>(
      (const uint4*)moe, (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)y, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// ---- Qwen4-35B (C=2048, 256 threads / 8 warps) ----
int launch_shared_gate_mul_fwd_c2048_bf16(
    const void* x, const void* g, void* y, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)x & 15) != 0 || ((uintptr_t)y & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_fwd_kernel<256><<<blocks, 256, 0, stream>>>(
      (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)y, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_shared_gate_mul_bwd_c2048_bf16(
    const void* dy, const void* x, const void* g, void* dx, void* dg, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)dy & 15) != 0 || ((uintptr_t)x & 15) != 0 || ((uintptr_t)dx & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_bwd_kernel<256><<<blocks, 256, 0, stream>>>(
      (const uint4*)dy, (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)dx, (__nv_bfloat16*)dg, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_shared_gate_mul_add_fwd_c2048_bf16(
    const void* moe, const void* x, const void* g, void* y, int64_t T, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (((uintptr_t)moe & 15) != 0 || ((uintptr_t)x & 15) != 0 || ((uintptr_t)y & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  shared_gate_mul_add_fwd_kernel<256><<<blocks, 256, 0, stream>>>(
      (const uint4*)moe, (const uint4*)x, (const __nv_bfloat16*)g, (uint4*)y, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
