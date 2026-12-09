// P17D-2: Single-pass 128-bit FP32 -> (BF16 hi, BF16 lo) exact residual split
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__global__ void __launch_bounds__(256) split_fp32_to_bf16_hilo_kernel(
    const float4* __restrict__ src,
    uint2* __restrict__ hi_dst,
    uint2* __restrict__ lo_dst,
    int64_t n_vec4) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = idx; i < n_vec4; i += stride) {
    float4 v = __ldg(src + i);
    __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
    float2 hf0 = __bfloat1622float2(h0);
    float2 hf1 = __bfloat1622float2(h1);
    float r0x = isfinite(hf0.x) ? (v.x - hf0.x) : 0.0f;
    float r0y = isfinite(hf0.y) ? (v.y - hf0.y) : 0.0f;
    float r1x = isfinite(hf1.x) ? (v.z - hf1.x) : 0.0f;
    float r1y = isfinite(hf1.y) ? (v.w - hf1.y) : 0.0f;
    __nv_bfloat162 l0 = __floats2bfloat162_rn(r0x, r0y);
    __nv_bfloat162 l1 = __floats2bfloat162_rn(r1x, r1y);
    uint2 hu, lu;
    hu.x = *reinterpret_cast<unsigned int*>(&h0);
    hu.y = *reinterpret_cast<unsigned int*>(&h1);
    lu.x = *reinterpret_cast<unsigned int*>(&l0);
    lu.y = *reinterpret_cast<unsigned int*>(&l1);
    hi_dst[i] = hu;
    lo_dst[i] = lu;
  }
}

extern "C" {
int launch_split_fp32_to_bf16_hilo(const void* src, void* hi, void* lo, int64_t numel, cudaStream_t stream) {
  if (numel <= 0) return 0;
  if ((numel & 3) != 0) return -1;
  if (((uintptr_t)src & 15) != 0 || ((uintptr_t)hi & 7) != 0 || ((uintptr_t)lo & 7) != 0) return -2;
  int64_t n4 = numel / 4;
  int grid = (int)((n4 + 255) / 256);
  if (grid > 4096) grid = 4096;
  split_fp32_to_bf16_hilo_kernel<<<grid, 256, 0, stream>>>((const float4*)src, (uint2*)hi, (uint2*)lo, n4);
  return (int)cudaGetLastError();
}
}
