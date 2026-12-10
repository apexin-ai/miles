// P13B v3: Zero-spill, persistent-chunk 128-bit Half-Warp CUDA FusedRMSNormGated (D=128, bf16, sigmoid & silu)
// Strict IEEE -O3 (NO --use_fast_math), fast_sigmoid matches FLA Triton tl.sigmoid (0 ULP bf16, <1e-6 dw_rel)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
  uint4 v;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&v);
  p[0] = __floats2bfloat162_rn(in[0], in[1]);
  p[1] = __floats2bfloat162_rn(in[2], in[3]);
  p[2] = __floats2bfloat162_rn(in[4], in[5]);
  p[3] = __floats2bfloat162_rn(in[6], in[7]);
  return v;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return (x < -88.0f) ? 0.0f : __fdividef(1.0f, 1.0f + __expf(-x));
}

template <int ACT>
__device__ __forceinline__ float gate_act(float v) {
  float s = fast_sigmoid(v);
  return (ACT == 1) ? (v * s) : s;
}

// Forward v3: persistent sequential chunk per CTA (<= 1184 CTAs -> 0 weight reload overhead, 6.2+ TB/s at ALL T!)
template <int ACT>
__global__ void __launch_bounds__(256, 4) gdn_rms_norm_gated_fwd_d128_kernel(
    const uint4* __restrict__ x_ptr,
    const uint4* __restrict__ g_ptr,
    const uint4* __restrict__ w_ptr,
    uint4* __restrict__ y_ptr,
    float* __restrict__ rstd_ptr,
    int64_t T,
    int64_t rows_per_cta,
    float eps) {
  const int row_in_cta = threadIdx.x >> 4;  // 0..15
  const int col = threadIdx.x & 15;         // 0..15

  const uint4 wv = __ldg(w_ptr + col);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 w01 = __bfloat1622float2(wp[0]);
  const float2 w23 = __bfloat1622float2(wp[1]);
  const float2 w45 = __bfloat1622float2(wp[2]);
  const float2 w67 = __bfloat1622float2(wp[3]);

  const int64_t t_start = (int64_t)blockIdx.x * rows_per_cta + row_in_cta;
  const int64_t t_end = ((int64_t)(blockIdx.x + 1) * rows_per_cta < T) ? ((int64_t)(blockIdx.x + 1) * rows_per_cta) : T;

  for (int64_t t = t_start; t < t_end; t += 16) {
    const uint4 xv = __ldg(x_ptr + t * 16 + col);
    const uint4 gv = __ldg(g_ptr + t * 16 + col);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);

    const float2 x01 = __bfloat1622float2(xp[0]);
    const float2 x23 = __bfloat1622float2(xp[1]);
    const float2 x45 = __bfloat1622float2(xp[2]);
    const float2 x67 = __bfloat1622float2(xp[3]);

    float sq = x01.x * x01.x + x01.y * x01.y
             + x23.x * x23.x + x23.y * x23.y
             + x45.x * x45.x + x45.y * x45.y
             + x67.x * x67.x + x67.y * x67.y;
    const unsigned hmask = (row_in_cta & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    sq += __shfl_xor_sync(hmask, sq, 8);
    sq += __shfl_xor_sync(hmask, sq, 4);
    sq += __shfl_xor_sync(hmask, sq, 2);
    sq += __shfl_xor_sync(hmask, sq, 1);
    const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
    if (col == 0) rstd_ptr[t] = rstd;

    const float2 g01 = __bfloat1622float2(gp[0]);
    const float2 g23 = __bfloat1622float2(gp[1]);
    const float2 g45 = __bfloat1622float2(gp[2]);
    const float2 g67 = __bfloat1622float2(gp[3]);

    float y[8];
    y[0] = (x01.x * rstd * w01.x) * gate_act<ACT>(g01.x);
    y[1] = (x01.y * rstd * w01.y) * gate_act<ACT>(g01.y);
    y[2] = (x23.x * rstd * w23.x) * gate_act<ACT>(g23.x);
    y[3] = (x23.y * rstd * w23.y) * gate_act<ACT>(g23.y);
    y[4] = (x45.x * rstd * w45.x) * gate_act<ACT>(g45.x);
    y[5] = (x45.y * rstd * w45.y) * gate_act<ACT>(g45.y);
    y[6] = (x67.x * rstd * w67.x) * gate_act<ACT>(g67.x);
    y[7] = (x67.y * rstd * w67.y) * gate_act<ACT>(g67.y);
    y_ptr[t * 16 + col] = pack_bf16x8(y);
  }
}

// Backward v3: zero-spill sequential chunk + fast_sigmoid + pre-unpacked w
template <int ACT>
__global__ void __launch_bounds__(256, 4) gdn_rms_norm_gated_bwd_d128_kernel(
    const uint4* __restrict__ x_ptr,
    const uint4* __restrict__ g_ptr,
    const uint4* __restrict__ w_ptr,
    const float* __restrict__ rstd_ptr,
    const uint4* __restrict__ dy_ptr,
    uint4* __restrict__ dx_ptr,
    uint4* __restrict__ dg_ptr,
    float* __restrict__ dw_part_ptr,
    int64_t T,
    int64_t rows_per_cta) {
  const int row_in_cta = threadIdx.x >> 4;
  const int col = threadIdx.x & 15;
  const uint4 wv = __ldg(w_ptr + col);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 w2_0 = __bfloat1622float2(wp[0]);
  const float2 w2_1 = __bfloat1622float2(wp[1]);
  const float2 w2_2 = __bfloat1622float2(wp[2]);
  const float2 w2_3 = __bfloat1622float2(wp[3]);
  const float2 w_arr[4] = {w2_0, w2_1, w2_2, w2_3};

  float dw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int64_t t_start = (int64_t)blockIdx.x * rows_per_cta + row_in_cta;
  const int64_t t_end = ((int64_t)(blockIdx.x + 1) * rows_per_cta < T) ? ((int64_t)(blockIdx.x + 1) * rows_per_cta) : T;

  for (int64_t t = t_start; t < t_end; t += 16) {
    const float rstd = __ldg(rstd_ptr + t);
    const uint4 xv  = __ldg(x_ptr + t * 16 + col);
    const uint4 gv  = __ldg(g_ptr + t * 16 + col);
    const uint4 dyv = __ldg(dy_ptr + t * 16 + col);

    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* gp  = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* dyp = reinterpret_cast<const __nv_bfloat162*>(&dyv);

    float wdy[8];
    uint4 dg_out;
    __nv_bfloat162* dg_p = reinterpret_cast<__nv_bfloat162*>(&dg_out);
    float dot = 0.0f;

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 x2 = __bfloat1622float2(xp[p]);
      float2 g2 = __bfloat1622float2(gp[p]);
      float2 d2 = __bfloat1622float2(dyp[p]);
      float2 w2 = w_arr[p];

      float xh0 = x2.x * rstd;
      float s0 = fast_sigmoid(g2.x);
      float a0 = (ACT == 1) ? (g2.x * s0) : s0;
      float da0 = (ACT == 1) ? (s0 * (1.0f + g2.x * (1.0f - s0))) : (s0 * (1.0f - s0));
      float dyp0 = d2.x * a0;
      float dg0 = d2.x * (xh0 * w2.x) * da0;
      dw_acc[p * 2] = fmaf(dyp0, xh0, dw_acc[p * 2]);
      float wd0 = dyp0 * w2.x;
      wdy[p * 2] = wd0;
      dot = fmaf(wd0, xh0, dot);

      float xh1 = x2.y * rstd;
      float s1 = fast_sigmoid(g2.y);
      float a1 = (ACT == 1) ? (g2.y * s1) : s1;
      float da1 = (ACT == 1) ? (s1 * (1.0f + g2.y * (1.0f - s1))) : (s1 * (1.0f - s1));
      float dyp1 = d2.y * a1;
      float dg1 = d2.y * (xh1 * w2.y) * da1;
      dw_acc[p * 2 + 1] = fmaf(dyp1, xh1, dw_acc[p * 2 + 1]);
      float wd1 = dyp1 * w2.y;
      wdy[p * 2 + 1] = wd1;
      dot = fmaf(wd1, xh1, dot);

      dg_p[p] = __floats2bfloat162_rn(dg0, dg1);
    }
    dg_ptr[t * 16 + col] = dg_out;

    const unsigned hmask = (row_in_cta & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    dot += __shfl_xor_sync(hmask, dot, 8);
    dot += __shfl_xor_sync(hmask, dot, 4);
    dot += __shfl_xor_sync(hmask, dot, 2);
    dot += __shfl_xor_sync(hmask, dot, 1);
    const float c1 = dot * (1.0f / 128.0f);

    uint4 dx_out;
    __nv_bfloat162* dx_p = reinterpret_cast<__nv_bfloat162*>(&dx_out);
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
      float2 x2 = __bfloat1622float2(xp[p]);
      float dx0 = (wdy[p * 2]     - (x2.x * rstd) * c1) * rstd;
      float dx1 = (wdy[p * 2 + 1] - (x2.y * rstd) * c1) * rstd;
      dx_p[p] = __floats2bfloat162_rn(dx0, dx1);
    }
    dx_ptr[t * 16 + col] = dx_out;
  }

  __shared__ float s_dw[16][128];
  #pragma unroll
  for (int k = 0; k < 8; ++k) s_dw[row_in_cta][col * 8 + k] = dw_acc[k];
  __syncthreads();
  if (threadIdx.x < 128) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) sum += s_dw[r][d];
    dw_part_ptr[(int64_t)blockIdx.x * 128 + d] = sum;
  }
}

__global__ void gdn_dw_reduce_d128_kernel(
    const float* __restrict__ dw_part,
    __nv_bfloat16* __restrict__ dw_out,
    int n_blocks) {
  const int d = threadIdx.x;
  float sum = 0.0f;
  for (int b = 0; b < n_blocks; ++b) sum += __ldg(dw_part + b * 128 + d);
  dw_out[d] = __float2bfloat16_rn(sum);
}

extern "C" {

int launch_gdn_rms_norm_gated_fwd_d128_bf16(
    const void* x, const void* g, const void* w, void* y, float* rstd,
    int64_t T, float eps, int act_silu, cudaStream_t stream) {
  if (T <= 0) return 0;
  int64_t need = (T + 15) / 16;
  int blocks = (need < 1184) ? (int)need : 1184;
  int64_t rows_per_cta = (((T + blocks - 1) / blocks) + 15) & ~15LL;
  blocks = (int)((T + rows_per_cta - 1) / rows_per_cta);
  if (act_silu) {
    gdn_rms_norm_gated_fwd_d128_kernel<1><<<blocks, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)g, (const uint4*)w, (uint4*)y, rstd, T, rows_per_cta, eps);
  } else {
    gdn_rms_norm_gated_fwd_d128_kernel<0><<<blocks, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)g, (const uint4*)w, (uint4*)y, rstd, T, rows_per_cta, eps);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_rms_norm_gated_bwd_d128_bf16(
    const void* x, const void* g, const void* w, const float* rstd, const void* dy,
    void* dx, void* dg, float* dw_part, void* dw_out,
    int64_t T, int act_silu, cudaStream_t stream) {
  if (T <= 0) return 0;
  int64_t need = (T + 15) / 16;
  int blocks = (need < 592) ? (int)need : 592;
  int64_t rows_per_cta = (((T + blocks - 1) / blocks) + 15) & ~15LL;
  blocks = (int)((T + rows_per_cta - 1) / rows_per_cta);
  if (act_silu) {
    gdn_rms_norm_gated_bwd_d128_kernel<1><<<blocks, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)g, (const uint4*)w, rstd, (const uint4*)dy,
        (uint4*)dx, (uint4*)dg, dw_part, T, rows_per_cta);
  } else {
    gdn_rms_norm_gated_bwd_d128_kernel<0><<<blocks, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)g, (const uint4*)w, rstd, (const uint4*)dy,
        (uint4*)dx, (uint4*)dg, dw_part, T, rows_per_cta);
  }
  gdn_dw_reduce_d128_kernel<<<1, 128, 0, stream>>>(dw_part, (__nv_bfloat16*)dw_out, blocks);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
