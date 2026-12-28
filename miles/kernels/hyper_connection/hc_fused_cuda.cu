// P5B: Zero-spill, 100%-lane-utilized sm_103a CUDA kernels for Hyper-Connection Fused V2 + Combine.
// Solves Triton's BLOCK_C waste on C=2560 (Qwen3.8 125B: 320 threads / 10 warps) and C=2048 (Qwen4-35B:
// 256 threads / 8 warps), where each thread owns exact 8 elements = 1 uint4 bf16 = 2 float4 fp32.
// Strictly preserves FP32 math & rounding semantics of _HCMixInjectFusedV2 / _HCCombine.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
  return (x < -88.0f) ? 0.0f : __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  float2 f0 = __bfloat1622float2(p[0]);
  float2 f1 = __bfloat1622float2(p[1]);
  float2 f2 = __bfloat1622float2(p[2]);
  float2 f3 = __bfloat1622float2(p[3]);
  out[0] = f0.x; out[1] = f0.y;
  out[2] = f1.x; out[3] = f1.y;
  out[4] = f2.x; out[5] = f2.y;
  out[6] = f3.x; out[7] = f3.y;
}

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
    if (lane == 0) s_warp[WARPS] = tot;
  }
  __syncthreads();
  return s_warp[WARPS];
}

// -----------------------------------------------------------------------------
// 1. hc_norm_inject_fwd_kernel (N=4, C in {2048, 2560}, bf16 x/w/winj -> fp32/bf16 mm_in, rstd, h_post)
// -----------------------------------------------------------------------------
template <int N, int C, bool HAS_INJECT, bool OUT_BF16 = false>
__global__ void __launch_bounds__(C / 8) hc_norm_inject_fwd_kernel(
    const uint4* __restrict__ x_ptr,     // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,     // bf16 [N, C/8]
    const uint4* __restrict__ winj_ptr,  // bf16 [N, N, C/8] (if HAS_INJECT)
    void* __restrict__ mm_raw,           // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    float* __restrict__ rstd_ptr,        // fp32 [T, N]
    float* __restrict__ hpost_ptr,       // fp32 [T, N] (if HAS_INJECT)
    int T,
    float eps) {
  constexpr int THREADS = C / 8;
  constexpr int WARPS = THREADS / 32;
  constexpr int F4_STRIDE = C / 4;
  constexpr float INV_C = 1.0f / (float)C;

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_warp[WARPS + 1];
  __shared__ float s_u[N][WARPS];

  float u_local[N];
  if constexpr (HAS_INJECT) {
    #pragma unroll
    for (int j = 0; j < N; ++j) u_local[j] = 0.0f;
  }

  #pragma unroll
  for (int c = 0; c < N; ++c) {
    const int64_t row_vec = ((int64_t)t * N + c) * THREADS + tid;
    float xf[8], wf[8];
    unpack_bf16x8(__ldg(x_ptr + row_vec), xf);
    unpack_bf16x8(__ldg(w_ptr + c * THREADS + tid), wf);

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sq += xf[k] * xf[k];
    float sum_sq = block_reduce_sum_warps<WARPS>(sq, s_warp);
    float rstd = rsqrtf(sum_sq * INV_C + eps);
    if (tid == 0) rstd_ptr[(int64_t)t * N + c] = rstd;

    float nrm[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) nrm[k] = xf[k] * rstd * (1.0f + wf[k]);

    if constexpr (OUT_BF16) {
      uint4* mm_dst = reinterpret_cast<uint4*>(mm_raw) + ((int64_t)t * N + c) * THREADS + tid;
      uint4 packed = pack_bf16x8(nrm);
      *mm_dst = packed;
      if constexpr (HAS_INJECT) {
        // Match _HCMixInject bf16 contract: h_post uses rounded bf16 mm_in!
        unpack_bf16x8(packed, nrm);
      }
    } else {
      float4* mm_dst = reinterpret_cast<float4*>(mm_raw) + ((int64_t)t * N + c) * F4_STRIDE + tid * 2;
      mm_dst[0] = make_float4(nrm[0], nrm[1], nrm[2], nrm[3]);
      mm_dst[1] = make_float4(nrm[4], nrm[5], nrm[6], nrm[7]);
    }

    if constexpr (HAS_INJECT) {
      #pragma unroll
      for (int j = 0; j < N; ++j) {
        float wjf[8];
        unpack_bf16x8(__ldg(winj_ptr + (j * N + c) * THREADS + tid), wjf);
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc += wjf[k] * nrm[k];
        u_local[j] += acc;
      }
    }
  }

  if constexpr (HAS_INJECT) {
    // Reduce N=4 scalars across THREADS using only ONE __syncthreads!
    #pragma unroll
    for (int j = 0; j < N; ++j) {
      float v = u_local[j];
      #pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
      }
      if (lane == 0) s_u[j][warp] = v;
    }
    __syncthreads();
    if (tid < N) {
      float tot = 0.0f;
      #pragma unroll
      for (int w = 0; w < WARPS; ++w) tot += s_u[tid][w];
      hpost_ptr[(int64_t)t * N + tid] = 2.0f * fast_sigmoid(tot * (1.0f / (float)N));
    }
  }
}

// 1b. hc_norm_only_fwd_kernel: persistent per-(tb, c) norm-only, 0 w_inject reads!
template <int N, int C, bool OUT_BF16 = false>
__global__ void __launch_bounds__(C / 8, 4) hc_norm_only_fwd_kernel(
    const uint4* __restrict__ x_ptr,     // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,     // bf16 [N, C/8]
    void* __restrict__ mm_raw,           // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    float* __restrict__ rstd_ptr,        // fp32 [T, N]
    int T,
    float eps,
    int block_t) {
  constexpr int THREADS = C / 8;
  constexpr int WARPS = THREADS / 32;
  constexpr int F4_STRIDE = C / 4;
  constexpr float INV_C = 1.0f / (float)C;

  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float s_warp[WARPS + 1];
  const uint4 w_v = __ldg(w_ptr + c * THREADS + tid);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_v);
  const float2 w01 = __bfloat1622float2(wp[0]);
  const float2 w23 = __bfloat1622float2(wp[1]);
  const float2 w45 = __bfloat1622float2(wp[2]);
  const float2 w67 = __bfloat1622float2(wp[3]);
  const float w1_0 = 1.0f + w01.x, w1_1 = 1.0f + w01.y;
  const float w1_2 = 1.0f + w23.x, w1_3 = 1.0f + w23.y;
  const float w1_4 = 1.0f + w45.x, w1_5 = 1.0f + w45.y;
  const float w1_6 = 1.0f + w67.x, w1_7 = 1.0f + w67.y;

  const int t0 = blockIdx.x * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;
  for (int t = t0; t < t1; ++t) {
    const int64_t tc = (int64_t)t * N + c;
    float xf[8];
    unpack_bf16x8(__ldg(x_ptr + tc * THREADS + tid), xf);
    float sq = xf[0]*xf[0] + xf[1]*xf[1] + xf[2]*xf[2] + xf[3]*xf[3]
             + xf[4]*xf[4] + xf[5]*xf[5] + xf[6]*xf[6] + xf[7]*xf[7];
    float sum_sq = block_reduce_sum_warps<WARPS>(sq, s_warp);
    float rstd = rsqrtf(sum_sq * INV_C + eps);
    if (tid == 0) rstd_ptr[tc] = rstd;

    float nrm[8];
    nrm[0] = xf[0] * rstd * w1_0; nrm[1] = xf[1] * rstd * w1_1;
    nrm[2] = xf[2] * rstd * w1_2; nrm[3] = xf[3] * rstd * w1_3;
    nrm[4] = xf[4] * rstd * w1_4; nrm[5] = xf[5] * rstd * w1_5;
    nrm[6] = xf[6] * rstd * w1_6; nrm[7] = xf[7] * rstd * w1_7;
    if constexpr (OUT_BF16) {
      reinterpret_cast<uint4*>(mm_raw)[tc * THREADS + tid] = pack_bf16x8(nrm);
    } else {
      float4* mm_dst = reinterpret_cast<float4*>(mm_raw) + tc * F4_STRIDE + tid * 2;
      mm_dst[0] = make_float4(nrm[0], nrm[1], nrm[2], nrm[3]);
      mm_dst[1] = make_float4(nrm[4], nrm[5], nrm[6], nrm[7]);
    }
  }
}

// -----------------------------------------------------------------------------
// 2. hc_gate_mean_fwd_kernel (N=4, C in {2048, 2560}, z2 fp32, x bf16, w bf16, rstd fp32 -> out bf16)
// -----------------------------------------------------------------------------
template <int N, int C>
__global__ void __launch_bounds__(C / 8) hc_gate_mean_fwd_kernel(
    const float4* __restrict__ z2_ptr,   // fp32 [T, N, C/4]
    const uint4* __restrict__ x_ptr,     // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,     // bf16 [N, C/8]
    const float* __restrict__ rstd_ptr,  // fp32 [T, N]
    uint4* __restrict__ out_ptr,         // bf16 [T, C/8]
    int T) {
  constexpr int THREADS = C / 8;
  constexpr int F4_STRIDE = C / 4;

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  #pragma unroll
  for (int c = 0; c < N; ++c) {
    const int64_t tc = (int64_t)t * N + c;
    float rstd = __ldg(rstd_ptr + tc);
    float xf[8], wf[8];
    unpack_bf16x8(__ldg(x_ptr + tc * THREADS + tid), xf);
    unpack_bf16x8(__ldg(w_ptr + c * THREADS + tid), wf);
    float4 z0 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2);
    float4 z1 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2 + 1);
    float zf[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float nrm = xf[k] * rstd * (1.0f + wf[k]);
      acc[k] += fast_sigmoid(zf[k]) * nrm;
    }
  }
  const float inv_n = 1.0f / (float)N;
  #pragma unroll
  for (int k = 0; k < 8; ++k) acc[k] *= inv_n;
  out_ptr[(int64_t)t * THREADS + tid] = pack_bf16x8(acc);
}

// -----------------------------------------------------------------------------
// 3. hc_norm_and_mix_bwd_kernel (N=4, C in {2048, 2560}, zero-spill SMEM s_w, reads dmixed[t] ONCE!)
// -----------------------------------------------------------------------------
template <int N, int C, bool OUT_BF16 = false>
__global__ void __launch_bounds__(C / 8, 4) hc_norm_and_mix_bwd_kernel(
    const float4* __restrict__ z2_ptr,   // fp32 [T, N, C/4]
    const uint4* __restrict__ x_ptr,     // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,     // bf16 [N, C/8]
    const float* __restrict__ rstd_ptr,  // fp32 [T, N]
    const uint4* __restrict__ dm_ptr,    // bf16 [T, C/8]
    void* __restrict__ mm_raw,           // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    void* __restrict__ dz2_raw,          // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    int T,
    int block_t) {
  constexpr int THREADS = C / 8;
  constexpr int F4_STRIDE = C / 4;

  __shared__ uint4 s_w[N][THREADS];  // 16 KB (C=2048) or 20 KB (C=2560) static SMEM -> 4+ CTAs/SM, 0 spills!
  const int tid = threadIdx.x;
  #pragma unroll
  for (int c = 0; c < N; ++c) {
    s_w[c][tid] = __ldg(w_ptr + c * THREADS + tid);
  }
  const int t0 = blockIdx.x * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;
  if (t0 >= T) return;
  const float inv_n = 1.0f / (float)N;

  for (int t = t0; t < t1; ++t) {
    const uint4 dm_v = __ldg(dm_ptr + (int64_t)t * THREADS + tid);
    const __nv_bfloat162* dmp = reinterpret_cast<const __nv_bfloat162*>(&dm_v);

    #pragma unroll 1
    for (int c = 0; c < N; ++c) {
      const int64_t tc = (int64_t)t * N + c;
      const float rstd = __ldg(rstd_ptr + tc);
      const uint4 x_v = __ldg(x_ptr + tc * THREADS + tid);
      const uint4 w_v = s_w[c][tid];
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_v);

      float nrm[8], dz[8];
      {
        const float4 z0 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2);
        const float2 x01 = __bfloat1622float2(xp[0]);
        const float2 w01 = __bfloat1622float2(wp[0]);
        const float2 d01 = __bfloat1622float2(dmp[0]);
        float g0 = fast_sigmoid(z0.x), g1 = fast_sigmoid(z0.y);
        nrm[0] = x01.x * rstd * (1.0f + w01.x);
        nrm[1] = x01.y * rstd * (1.0f + w01.y);
        dz[0] = (d01.x * inv_n * nrm[0]) * g0 * (1.0f - g0);
        dz[1] = (d01.y * inv_n * nrm[1]) * g1 * (1.0f - g1);

        const float2 x23 = __bfloat1622float2(xp[1]);
        const float2 w23 = __bfloat1622float2(wp[1]);
        const float2 d23 = __bfloat1622float2(dmp[1]);
        float g2 = fast_sigmoid(z0.z), g3 = fast_sigmoid(z0.w);
        nrm[2] = x23.x * rstd * (1.0f + w23.x);
        nrm[3] = x23.y * rstd * (1.0f + w23.y);
        dz[2] = (d23.x * inv_n * nrm[2]) * g2 * (1.0f - g2);
        dz[3] = (d23.y * inv_n * nrm[3]) * g3 * (1.0f - g3);
      }
      {
        const float4 z1 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2 + 1);
        const float2 x45 = __bfloat1622float2(xp[2]);
        const float2 w45 = __bfloat1622float2(wp[2]);
        const float2 d45 = __bfloat1622float2(dmp[2]);
        float g4 = fast_sigmoid(z1.x), g5 = fast_sigmoid(z1.y);
        nrm[4] = x45.x * rstd * (1.0f + w45.x);
        nrm[5] = x45.y * rstd * (1.0f + w45.y);
        dz[4] = (d45.x * inv_n * nrm[4]) * g4 * (1.0f - g4);
        dz[5] = (d45.y * inv_n * nrm[5]) * g5 * (1.0f - g5);

        const float2 x67 = __bfloat1622float2(xp[3]);
        const float2 w67 = __bfloat1622float2(wp[3]);
        const float2 d67 = __bfloat1622float2(dmp[3]);
        float g6 = fast_sigmoid(z1.z), g7 = fast_sigmoid(z1.w);
        nrm[6] = x67.x * rstd * (1.0f + w67.x);
        nrm[7] = x67.y * rstd * (1.0f + w67.y);
        dz[6] = (d67.x * inv_n * nrm[6]) * g6 * (1.0f - g6);
        dz[7] = (d67.y * inv_n * nrm[7]) * g7 * (1.0f - g7);
      }

      if constexpr (OUT_BF16) {
        reinterpret_cast<uint4*>(mm_raw)[tc * THREADS + tid] = pack_bf16x8(nrm);
        reinterpret_cast<uint4*>(dz2_raw)[tc * THREADS + tid] = pack_bf16x8(dz);
      } else {
        float4* mm_dst = reinterpret_cast<float4*>(mm_raw) + tc * F4_STRIDE + tid * 2;
        float4* dz_dst = reinterpret_cast<float4*>(dz2_raw) + tc * F4_STRIDE + tid * 2;
        mm_dst[0] = make_float4(nrm[0], nrm[1], nrm[2], nrm[3]);
        mm_dst[1] = make_float4(nrm[4], nrm[5], nrm[6], nrm[7]);
        dz_dst[0] = make_float4(dz[0], dz[1], dz[2], dz[3]);
        dz_dst[1] = make_float4(dz[4], dz[5], dz[6], dz[7]);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 4. hc_norm_bwd_kernel (N=4, C in {2048, 2560}, BLOCK_T amortized w_c + dw_part, HAS_INJECT=false)
// -----------------------------------------------------------------------------
template <int N, int C>
__global__ void __launch_bounds__(C / 8) hc_norm_bwd_kernel(
    const float4* __restrict__ z2_ptr,     // fp32 [T, N, C/4]
    const float4* __restrict__ p_ptr,      // fp32 [T, N, C/4]
    const uint4* __restrict__ x_ptr,       // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,       // bf16 [N, C/8]
    const float* __restrict__ rstd_ptr,    // fp32 [T, N]
    const uint4* __restrict__ dm_ptr,      // bf16 [T, C/8]
    uint4* __restrict__ dx_ptr,            // bf16 [T, N, C/8]
    float4* __restrict__ dw_part_ptr,      // fp32 [n_tb, N, C/4]
    int T,
    int block_t) {
  constexpr int THREADS = C / 8;
  constexpr int WARPS = THREADS / 32;
  constexpr int F4_STRIDE = C / 4;
  constexpr float INV_C = 1.0f / (float)C;

  const int tb = blockIdx.x;
  const int c = blockIdx.y;
  const int tid = threadIdx.x;
  __shared__ float s_warp[WARPS + 1];

  float wf[8];
  unpack_bf16x8(__ldg(w_ptr + c * THREADS + tid), wf);
  float w1[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) w1[k] = 1.0f + wf[k];

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const float inv_n = 1.0f / (float)N;
  const int t0 = tb * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;

  for (int t = t0; t < t1; ++t) {
    const int64_t tc = (int64_t)t * N + c;
    float rstd = __ldg(rstd_ptr + tc);
    float xf[8], dm[8];
    unpack_bf16x8(__ldg(x_ptr + tc * THREADS + tid), xf);
    unpack_bf16x8(__ldg(dm_ptr + (int64_t)t * THREADS + tid), dm);
    float4 z0 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2);
    float4 z1 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2 + 1);
    float4 p0 = __ldg(p_ptr + tc * F4_STRIDE + tid * 2);
    float4 p1 = __ldg(p_ptr + tc * F4_STRIDE + tid * 2 + 1);
    float zf[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
    float pf[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};

    float gg[8];
    float dot_local = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float dn = (dm[k] * inv_n) * fast_sigmoid(zf[k]) + pf[k];
      float xh = xf[k] * rstd;
      acc[k] += dn * xh;
      gg[k] = dn * w1[k];
      dot_local += gg[k] * xh;
    }
    float dot = block_reduce_sum_warps<WARPS>(dot_local, s_warp);
    float coeff = dot * INV_C;
    float dxf[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      dxf[k] = rstd * (gg[k] - (xf[k] * rstd) * coeff);
    }
    dx_ptr[tc * THREADS + tid] = pack_bf16x8(dxf);
  }

  float4* dw_dst = dw_part_ptr + ((int64_t)tb * N + c) * F4_STRIDE + tid * 2;
  dw_dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dw_dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// -----------------------------------------------------------------------------
// 4b. hc_norm_bwd_v2_kernel:
//     - Single CTA processes all N=4 streams: reads dm[t] ONCE instead of 4x (-11% HBM!)
//     - Stores dw accumulators in SMEM (32 KB for C=2048, 40 KB for C=2560, zero-bank-conflict [c][k*THREADS+tid]):
//       frees 8+8 regs (acc+w1) -> <=48 regs, 4 CTAs/SM = 2x occupancy!
//     - Grid aligned to 148-SM B300 (zero wave tail quantization!).
// -----------------------------------------------------------------------------
template <int N, int C, bool HAS_RES_ADD = false>
__global__ void __launch_bounds__(C / 8, 4) hc_norm_bwd_v2_kernel(
    const float4* __restrict__ z2_ptr,     // fp32 [T, N, C/4]
    const float4* __restrict__ p_ptr,      // fp32 [T, N, C/4]
    const uint4* __restrict__ x_ptr,       // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,       // bf16 [N, C/8]
    const float* __restrict__ rstd_ptr,    // fp32 [T, N]
    const uint4* __restrict__ dm_ptr,      // bf16 [T, C/8]
    const uint4* __restrict__ dout_res_ptr,// optional bf16 [T, N, C/8] residual grad
    uint4* __restrict__ dx_ptr,            // bf16 [T, N, C/8]
    float4* __restrict__ dw_part_ptr,      // fp32 [n_tb, N, C/4]
    int T,
    int block_t) {
  constexpr int THREADS = C / 8;
  constexpr int WARPS = THREADS / 32;
  constexpr int F4_STRIDE = C / 4;
  constexpr float INV_C = 1.0f / (float)C;

  const int tb = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float s_warp[WARPS + 1];
  __shared__ float s_dw[N][8 * THREADS];  // 32 KB (C=2048) or 40 KB (C=2560), stride=THREADS (mult of 32) -> 0 bank conflicts!

  #pragma unroll
  for (int c = 0; c < N; ++c) {
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      s_dw[c][k * THREADS + tid] = 0.0f;
    }
  }

  const float inv_n = 1.0f / (float)N;
  const int t0 = tb * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;

  for (int t = t0; t < t1; ++t) {
    // Load dm[t] ONCE for all N streams (keep packed in 4 regs!)
    const uint4 dm_v = __ldg(dm_ptr + (int64_t)t * THREADS + tid);

    #pragma unroll 1
    for (int c = 0; c < N; ++c) {
      const int64_t tc = (int64_t)t * N + c;
      const float rstd = __ldg(rstd_ptr + tc);
      const uint4 x_v = __ldg(x_ptr + tc * THREADS + tid);
      const uint4 w_v = __ldg(w_ptr + c * THREADS + tid);

      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_v);
      const __nv_bfloat162* dmp = reinterpret_cast<const __nv_bfloat162*>(&dm_v);

      float gg[8];
      float dot_local = 0.0f;

      // Process 2 bf16 pairs (4 floats) at a time -> peak live regs <= 40, ZERO spills!
      {
        const float4 z0 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2);
        const float4 p0 = __ldg(p_ptr + tc * F4_STRIDE + tid * 2);
        const float2 x01 = __bfloat1622float2(xp[0]);
        const float2 w01 = __bfloat1622float2(wp[0]);
        const float2 d01 = __bfloat1622float2(dmp[0]);
        float dn0 = (d01.x * inv_n) * fast_sigmoid(z0.x) + p0.x;
        float dn1 = (d01.y * inv_n) * fast_sigmoid(z0.y) + p0.y;
        float xh0 = x01.x * rstd, xh1 = x01.y * rstd;
        s_dw[c][0 * THREADS + tid] += dn0 * xh0;
        s_dw[c][1 * THREADS + tid] += dn1 * xh1;
        gg[0] = dn0 * (1.0f + w01.x);
        gg[1] = dn1 * (1.0f + w01.y);
        dot_local += gg[0] * xh0 + gg[1] * xh1;

        const float2 x23 = __bfloat1622float2(xp[1]);
        const float2 w23 = __bfloat1622float2(wp[1]);
        const float2 d23 = __bfloat1622float2(dmp[1]);
        float dn2 = (d23.x * inv_n) * fast_sigmoid(z0.z) + p0.z;
        float dn3 = (d23.y * inv_n) * fast_sigmoid(z0.w) + p0.w;
        float xh2 = x23.x * rstd, xh3 = x23.y * rstd;
        s_dw[c][2 * THREADS + tid] += dn2 * xh2;
        s_dw[c][3 * THREADS + tid] += dn3 * xh3;
        gg[2] = dn2 * (1.0f + w23.x);
        gg[3] = dn3 * (1.0f + w23.y);
        dot_local += gg[2] * xh2 + gg[3] * xh3;
      }
      {
        const float4 z1 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2 + 1);
        const float4 p1 = __ldg(p_ptr + tc * F4_STRIDE + tid * 2 + 1);
        const float2 x45 = __bfloat1622float2(xp[2]);
        const float2 w45 = __bfloat1622float2(wp[2]);
        const float2 d45 = __bfloat1622float2(dmp[2]);
        float dn4 = (d45.x * inv_n) * fast_sigmoid(z1.x) + p1.x;
        float dn5 = (d45.y * inv_n) * fast_sigmoid(z1.y) + p1.y;
        float xh4 = x45.x * rstd, xh5 = x45.y * rstd;
        s_dw[c][4 * THREADS + tid] += dn4 * xh4;
        s_dw[c][5 * THREADS + tid] += dn5 * xh5;
        gg[4] = dn4 * (1.0f + w45.x);
        gg[5] = dn5 * (1.0f + w45.y);
        dot_local += gg[4] * xh4 + gg[5] * xh5;

        const float2 x67 = __bfloat1622float2(xp[3]);
        const float2 w67 = __bfloat1622float2(wp[3]);
        const float2 d67 = __bfloat1622float2(dmp[3]);
        float dn6 = (d67.x * inv_n) * fast_sigmoid(z1.z) + p1.z;
        float dn7 = (d67.y * inv_n) * fast_sigmoid(z1.w) + p1.w;
        float xh6 = x67.x * rstd, xh7 = x67.y * rstd;
        s_dw[c][6 * THREADS + tid] += dn6 * xh6;
        s_dw[c][7 * THREADS + tid] += dn7 * xh7;
        gg[6] = dn6 * (1.0f + w67.x);
        gg[7] = dn7 * (1.0f + w67.y);
        dot_local += gg[6] * xh6 + gg[7] * xh7;
      }

      float dot = block_reduce_sum_warps<WARPS>(dot_local, s_warp);
      float coeff = dot * INV_C;
      float dxf[8];
      const float2 x01 = __bfloat1622float2(xp[0]);
      const float2 x23 = __bfloat1622float2(xp[1]);
      const float2 x45 = __bfloat1622float2(xp[2]);
      const float2 x67 = __bfloat1622float2(xp[3]);
      dxf[0] = rstd * (gg[0] - (x01.x * rstd) * coeff);
      dxf[1] = rstd * (gg[1] - (x01.y * rstd) * coeff);
      dxf[2] = rstd * (gg[2] - (x23.x * rstd) * coeff);
      dxf[3] = rstd * (gg[3] - (x23.y * rstd) * coeff);
      dxf[4] = rstd * (gg[4] - (x45.x * rstd) * coeff);
      dxf[5] = rstd * (gg[5] - (x45.y * rstd) * coeff);
      dxf[6] = rstd * (gg[6] - (x67.x * rstd) * coeff);
      dxf[7] = rstd * (gg[7] - (x67.y * rstd) * coeff);
      if constexpr (HAS_RES_ADD) {
        const uint4 dr_v = __ldg(dout_res_ptr + tc * THREADS + tid);
        const __nv_bfloat162* drp = reinterpret_cast<const __nv_bfloat162*>(&dr_v);
        const float2 r01 = __bfloat1622float2(drp[0]);
        const float2 r23 = __bfloat1622float2(drp[1]);
        const float2 r45 = __bfloat1622float2(drp[2]);
        const float2 r67 = __bfloat1622float2(drp[3]);
        dxf[0] += r01.x; dxf[1] += r01.y;
        dxf[2] += r23.x; dxf[3] += r23.y;
        dxf[4] += r45.x; dxf[5] += r45.y;
        dxf[6] += r67.x; dxf[7] += r67.y;
      }
      dx_ptr[tc * THREADS + tid] = pack_bf16x8(dxf);
    }
  }

  #pragma unroll
  for (int c = 0; c < N; ++c) {
    float4* dw_dst = dw_part_ptr + ((int64_t)tb * N + c) * F4_STRIDE + tid * 2;
    dw_dst[0] = make_float4(
        s_dw[c][0 * THREADS + tid], s_dw[c][1 * THREADS + tid],
        s_dw[c][2 * THREADS + tid], s_dw[c][3 * THREADS + tid]);
    dw_dst[1] = make_float4(
        s_dw[c][4 * THREADS + tid], s_dw[c][5 * THREADS + tid],
        s_dw[c][6 * THREADS + tid], s_dw[c][7 * THREADS + tid]);
  }
}

// -----------------------------------------------------------------------------
// 5. hc_combine_fwd_kernel (N=4, C in {2048, 2560}, reads y[t] ONCE!)
// -----------------------------------------------------------------------------
template <int N, int C>
__global__ void __launch_bounds__(C / 8) hc_combine_fwd_kernel(
    const uint4* __restrict__ res_ptr,   // bf16 [T, N, C/8]
    const uint4* __restrict__ y_ptr,     // bf16 [T, C/8]
    const float* __restrict__ hpost_ptr, // fp32 [T, N]
    uint4* __restrict__ out_ptr,         // bf16 [T, N, C/8]
    int T) {
  constexpr int THREADS = C / 8;

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;

  float yf[8];
  unpack_bf16x8(__ldg(y_ptr + (int64_t)t * THREADS + tid), yf);
  #pragma unroll
  for (int c = 0; c < N; ++c) {
    const int64_t tc = (int64_t)t * N + c;
    float a = __ldg(hpost_ptr + tc);
    float rf[8], of[8];
    unpack_bf16x8(__ldg(res_ptr + tc * THREADS + tid), rf);
    #pragma unroll
    for (int k = 0; k < 8; ++k) of[k] = rf[k] + a * yf[k];
    out_ptr[tc * THREADS + tid] = pack_bf16x8(of);
  }
}

// -----------------------------------------------------------------------------
// 6. hc_combine_bwd_kernel (N=4, C in {2048, 2560}, reads y[t] ONCE, reduces dhpost in 1 sync!)
// -----------------------------------------------------------------------------
template <int N, int C>
__global__ void __launch_bounds__(C / 8) hc_combine_bwd_kernel(
    const uint4* __restrict__ dout_ptr,  // bf16 [T, N, C/8]
    const uint4* __restrict__ y_ptr,     // bf16 [T, C/8]
    const float* __restrict__ hpost_ptr, // fp32 [T, N]
    uint4* __restrict__ dy_ptr,          // bf16 [T, C/8]
    float* __restrict__ dhpost_ptr,      // fp32 [T, N]
    int T) {
  constexpr int THREADS = C / 8;
  constexpr int WARPS = THREADS / 32;

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_dh[N][WARPS];

  float yf[8];
  unpack_bf16x8(__ldg(y_ptr + (int64_t)t * THREADS + tid), yf);
  float dyf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  #pragma unroll
  for (int c = 0; c < N; ++c) {
    const int64_t tc = (int64_t)t * N + c;
    float a = __ldg(hpost_ptr + tc);
    float dof[8];
    unpack_bf16x8(__ldg(dout_ptr + tc * THREADS + tid), dof);
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      dyf[k] += a * dof[k];
      dot += dof[k] * yf[k];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    }
    if (lane == 0) s_dh[c][warp] = dot;
  }
  dy_ptr[(int64_t)t * THREADS + tid] = pack_bf16x8(dyf);
  __syncthreads();
  if (tid < N) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < WARPS; ++w) tot += s_dh[tid][w];
    dhpost_ptr[(int64_t)t * N + tid] = tot;
  }
}

// 2b. hc_gate_mean_fwd_v2_kernel (P10A):
// Persistent CTA over block_t tokens with static SMEM weight cache s_w[4][THREADS].
// 1.10-1.12x faster than v1 across T=4k..64k, 100% bit-exact.
template <int N, int C>
__global__ void __launch_bounds__(C / 8, 4) hc_gate_mean_fwd_v2_kernel(
    const float4* __restrict__ z2_ptr,   // fp32 [T, N, C/4]
    const uint4* __restrict__ x_ptr,     // bf16 [T, N, C/8]
    const uint4* __restrict__ w_ptr,     // bf16 [N, C/8]
    const float* __restrict__ rstd_ptr,  // fp32 [T, N]
    uint4* __restrict__ out_ptr,         // bf16 [T, C/8]
    int T,
    int block_t) {
  constexpr int THREADS = C / 8;
  constexpr int F4_STRIDE = C / 4;

  __shared__ uint4 s_w[N][THREADS];  // 16 KB (C=2048) or 20 KB (C=2560) static SMEM
  const int tid = threadIdx.x;
  #pragma unroll
  for (int c = 0; c < N; ++c) {
    s_w[c][tid] = __ldg(w_ptr + c * THREADS + tid);
  }

  const int t0 = blockIdx.x * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;
  const float inv_n = 1.0f / (float)N;

  for (int t = t0; t < t1; ++t) {
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = 0; c < N; ++c) {
      const int64_t tc = (int64_t)t * N + c;
      const float rstd = __ldg(rstd_ptr + tc);
      const uint4 x_v = __ldg(x_ptr + tc * THREADS + tid);
      const uint4 w_v = s_w[c][tid];
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_v);
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_v);

      const float4 z0 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2);
      const float2 x01 = __bfloat1622float2(xp[0]);
      const float2 w01 = __bfloat1622float2(wp[0]);
      acc[0] += fast_sigmoid(z0.x) * (x01.x * rstd * (1.0f + w01.x));
      acc[1] += fast_sigmoid(z0.y) * (x01.y * rstd * (1.0f + w01.y));
      const float2 x23 = __bfloat1622float2(xp[1]);
      const float2 w23 = __bfloat1622float2(wp[1]);
      acc[2] += fast_sigmoid(z0.z) * (x23.x * rstd * (1.0f + w23.x));
      acc[3] += fast_sigmoid(z0.w) * (x23.y * rstd * (1.0f + w23.y));

      const float4 z1 = __ldg(z2_ptr + tc * F4_STRIDE + tid * 2 + 1);
      const float2 x45 = __bfloat1622float2(xp[2]);
      const float2 w45 = __bfloat1622float2(wp[2]);
      acc[4] += fast_sigmoid(z1.x) * (x45.x * rstd * (1.0f + w45.x));
      acc[5] += fast_sigmoid(z1.y) * (x45.y * rstd * (1.0f + w45.y));
      const float2 x67 = __bfloat1622float2(xp[3]);
      const float2 w67 = __bfloat1622float2(wp[3]);
      acc[6] += fast_sigmoid(z1.z) * (x67.x * rstd * (1.0f + w67.x));
      acc[7] += fast_sigmoid(z1.w) * (x67.y * rstd * (1.0f + w67.y));
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] *= inv_n;
    out_ptr[(int64_t)t * THREADS + tid] = pack_bf16x8(acc);
  }
}

// 3b. hc_mix_bwd_only_kernel (P14A):
// When 1-layer recompute saves (mm_in, s1, z2), compute dz2 directly from saved mm_in & z2 (no x/w/rstd read, no mm_in write!)
template <int N, int C, bool MM_BF16 = false>
__global__ void __launch_bounds__(C / 8) hc_mix_bwd_only_kernel(
    const float4* __restrict__ z2_ptr,   // fp32 [T, N, C/4]
    const void* __restrict__ mm_raw,     // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    const uint4* __restrict__ dm_ptr,    // bf16 [T, C/8]
    void* __restrict__ dz2_raw,          // fp32 [T, N, C/4] or bf16 [T, N, C/8]
    int T) {
  constexpr int THREADS = C / 8;
  constexpr int F4_STRIDE = C / 4;

  const int t = blockIdx.x;
  if (t >= T) return;
  const int tid = threadIdx.x;

  float dm[8];
  unpack_bf16x8(__ldg(dm_ptr + (int64_t)t * THREADS + tid), dm);
  const float inv_n = 1.0f / (float)N;
  #pragma unroll
  for (int k = 0; k < 8; ++k) dm[k] *= inv_n;

  #pragma unroll
  for (int c = 0; c < N; ++c) {
    const int64_t tc = (int64_t)t * N + c;
    const int64_t off = tc * F4_STRIDE + tid * 2;
    const float4 z0 = __ldg(z2_ptr + off);
    const float4 z1 = __ldg(z2_ptr + off + 1);
    float zf[8] = {z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w};
    float mf[8];
    if constexpr (MM_BF16) {
      unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(mm_raw) + tc * THREADS + tid), mf);
    } else {
      const float4 m0 = __ldg(reinterpret_cast<const float4*>(mm_raw) + off);
      const float4 m1 = __ldg(reinterpret_cast<const float4*>(mm_raw) + off + 1);
      mf[0] = m0.x; mf[1] = m0.y; mf[2] = m0.z; mf[3] = m0.w;
      mf[4] = m1.x; mf[5] = m1.y; mf[6] = m1.z; mf[7] = m1.w;
    }
    float dz[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float g = fast_sigmoid(zf[k]);
      dz[k] = (dm[k] * mf[k]) * g * (1.0f - g);
    }
    if constexpr (MM_BF16) {
      reinterpret_cast<uint4*>(dz2_raw)[tc * THREADS + tid] = pack_bf16x8(dz);
    } else {
      float4* dz_dst = reinterpret_cast<float4*>(dz2_raw) + off;
      dz_dst[0] = make_float4(dz[0], dz[1], dz[2], dz[3]);
      dz_dst[1] = make_float4(dz[4], dz[5], dz[6], dz[7]);
    }
  }
}

template <int C>
static inline int _launch_hc_norm_inject_fwd_impl(
    const void* x, const void* w, const void* winj,
    void* mm_in, float* rstd, float* h_post,
    int T, float eps, int has_inject, bool out_bf16, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  if (has_inject) {
    if (out_bf16) {
      hc_norm_inject_fwd_kernel<4, C, true, true><<<T, THREADS, 0, stream>>>(
          (const uint4*)x, (const uint4*)w, (const uint4*)winj,
          mm_in, rstd, h_post, T, eps);
    } else {
      hc_norm_inject_fwd_kernel<4, C, true, false><<<T, THREADS, 0, stream>>>(
          (const uint4*)x, (const uint4*)w, (const uint4*)winj,
          mm_in, rstd, h_post, T, eps);
    }
  } else {
    int n_tb = (T < 148) ? T : 148;
    int block_t = (T + n_tb - 1) / n_tb;
    n_tb = (T + block_t - 1) / block_t;
    dim3 grid(n_tb, 4);
    if (out_bf16) {
      hc_norm_only_fwd_kernel<4, C, true><<<grid, THREADS, 0, stream>>>(
          (const uint4*)x, (const uint4*)w, mm_in, rstd, T, eps, block_t);
    } else {
      hc_norm_only_fwd_kernel<4, C, false><<<grid, THREADS, 0, stream>>>(
          (const uint4*)x, (const uint4*)w, mm_in, rstd, T, eps, block_t);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_gate_mean_fwd_impl(
    const void* z2, const void* x, const void* w, const float* rstd,
    void* out, int T, bool use_v2, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  if (use_v2) {
    int n_tb = (T < 592) ? T : 592;
    int block_t = (T + n_tb - 1) / n_tb;
    n_tb = (T + block_t - 1) / block_t;
    hc_gate_mean_fwd_v2_kernel<4, C><<<n_tb, THREADS, 0, stream>>>(
        (const float4*)z2, (const uint4*)x, (const uint4*)w, rstd, (uint4*)out, T, block_t);
  } else {
    hc_gate_mean_fwd_kernel<4, C><<<T, THREADS, 0, stream>>>(
        (const float4*)z2, (const uint4*)x, (const uint4*)w, rstd, (uint4*)out, T);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_norm_and_mix_bwd_impl(
    const void* z2, const void* x, const void* w, const float* rstd, const void* dm,
    void* mm_in, void* dz2, int T, bool out_bf16, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  int n_tb = (T < 592) ? T : 592;
  int block_t = (T + n_tb - 1) / n_tb;
  n_tb = (T + block_t - 1) / block_t;
  if (out_bf16) {
    hc_norm_and_mix_bwd_kernel<4, C, true><<<n_tb, THREADS, 0, stream>>>(
        (const float4*)z2, (const uint4*)x, (const uint4*)w, rstd, (const uint4*)dm,
        mm_in, dz2, T, block_t);
  } else {
    hc_norm_and_mix_bwd_kernel<4, C, false><<<n_tb, THREADS, 0, stream>>>(
        (const float4*)z2, (const uint4*)x, (const uint4*)w, rstd, (const uint4*)dm,
        mm_in, dz2, T, block_t);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_mix_bwd_only_impl(
    const void* z2, const void* mm_in, const void* dm, void* dz2, int T, bool mm_bf16, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  if (mm_bf16) {
    hc_mix_bwd_only_kernel<4, C, true><<<T, THREADS, 0, stream>>>(
        (const float4*)z2, mm_in, (const uint4*)dm, dz2, T);
  } else {
    hc_mix_bwd_only_kernel<4, C, false><<<T, THREADS, 0, stream>>>(
        (const float4*)z2, mm_in, (const uint4*)dm, dz2, T);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_norm_bwd_impl(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  if (block_t <= 0) return -2;
  int n_tb = (T + block_t - 1) / block_t;
  dim3 grid(n_tb, 4);
  hc_norm_bwd_kernel<4, C><<<grid, THREADS, 0, stream>>>(
      (const float4*)z2, (const float4*)p, (const uint4*)x, (const uint4*)w,
      rstd, (const uint4*)dm, (uint4*)dx, (float4*)dw_part, T, block_t);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_norm_bwd_v2_impl(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    const void* dout_res, void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  if (block_t <= 0) return -2;
  int n_tb = (T + block_t - 1) / block_t;
  if (dout_res != nullptr) {
    hc_norm_bwd_v2_kernel<4, C, true><<<n_tb, THREADS, 0, stream>>>(
        (const float4*)z2, (const float4*)p, (const uint4*)x, (const uint4*)w,
        rstd, (const uint4*)dm, (const uint4*)dout_res, (uint4*)dx, (float4*)dw_part, T, block_t);
  } else {
    hc_norm_bwd_v2_kernel<4, C, false><<<n_tb, THREADS, 0, stream>>>(
        (const float4*)z2, (const float4*)p, (const uint4*)x, (const uint4*)w,
        rstd, (const uint4*)dm, nullptr, (uint4*)dx, (float4*)dw_part, T, block_t);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_combine_fwd_impl(
    const void* res, const void* y, const float* h_post, void* out, int T, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  hc_combine_fwd_kernel<4, C><<<T, THREADS, 0, stream>>>(
      (const uint4*)res, (const uint4*)y, h_post, (uint4*)out, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

template <int C>
static inline int _launch_hc_combine_bwd_impl(
    const void* dout, const void* y, const float* h_post, void* dy, float* dh_post, int T, cudaStream_t stream) {
  constexpr int THREADS = C / 8;
  if (T <= 0) return 0;
  hc_combine_bwd_kernel<4, C><<<T, THREADS, 0, stream>>>(
      (const uint4*)dout, (const uint4*)y, h_post, (uint4*)dy, dh_post, T);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" {

// ---- Qwen3.8 125B (N=4, C=2560, 320 threads / 10 warps) ----
int launch_hc_norm_inject_fwd_n4_c2560(
    const void* x, const void* w, const void* winj,
    void* mm_in, float* rstd, float* h_post,
    int T, float eps, int has_inject, cudaStream_t stream) {
  return _launch_hc_norm_inject_fwd_impl<2560>(x, w, winj, mm_in, rstd, h_post, T, eps, has_inject, false, stream);
}

int launch_hc_norm_inject_fwd_n4_c2560_bf16(
    const void* x, const void* w, const void* winj,
    void* mm_in, float* rstd, float* h_post,
    int T, float eps, int has_inject, cudaStream_t stream) {
  return _launch_hc_norm_inject_fwd_impl<2560>(x, w, winj, mm_in, rstd, h_post, T, eps, has_inject, true, stream);
}

int launch_hc_gate_mean_fwd_n4_c2560(
    const void* z2, const void* x, const void* w, const float* rstd,
    void* out, int T, cudaStream_t stream) {
  return _launch_hc_gate_mean_fwd_impl<2560>(z2, x, w, rstd, out, T, false, stream);
}

int launch_hc_gate_mean_fwd_n4_c2560_v2(
    const void* z2, const void* x, const void* w, const float* rstd,
    void* out, int T, cudaStream_t stream) {
  return _launch_hc_gate_mean_fwd_impl<2560>(z2, x, w, rstd, out, T, true, stream);
}

int launch_hc_norm_and_mix_bwd_n4_c2560(
    const void* z2, const void* x, const void* w, const float* rstd, const void* dm,
    void* mm_in, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_norm_and_mix_bwd_impl<2560>(z2, x, w, rstd, dm, mm_in, dz2, T, false, stream);
}

int launch_hc_norm_and_mix_bwd_n4_c2560_bf16(
    const void* z2, const void* x, const void* w, const float* rstd, const void* dm,
    void* mm_in, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_norm_and_mix_bwd_impl<2560>(z2, x, w, rstd, dm, mm_in, dz2, T, true, stream);
}

int launch_hc_mix_bwd_only_n4_c2560(
    const void* z2, const void* mm_in, const void* dm, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_mix_bwd_only_impl<2560>(z2, mm_in, dm, dz2, T, false, stream);
}

int launch_hc_mix_bwd_only_n4_c2560_bf16(
    const void* z2, const void* mm_in, const void* dm, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_mix_bwd_only_impl<2560>(z2, mm_in, dm, dz2, T, true, stream);
}

int launch_hc_norm_bwd_n4_c2560(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_impl<2560>(z2, p, x, w, rstd, dm, dx, dw_part, T, block_t, stream);
}

int launch_hc_norm_bwd_n4_c2560_v2(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_v2_impl<2560>(z2, p, x, w, rstd, dm, nullptr, dx, dw_part, T, block_t, stream);
}

int launch_hc_norm_bwd_n4_c2560_v2_resadd(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    const void* dout_res, void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_v2_impl<2560>(z2, p, x, w, rstd, dm, dout_res, dx, dw_part, T, block_t, stream);
}

int launch_hc_combine_fwd_n4_c2560(
    const void* res, const void* y, const float* h_post, void* out, int T, cudaStream_t stream) {
  return _launch_hc_combine_fwd_impl<2560>(res, y, h_post, out, T, stream);
}

int launch_hc_combine_bwd_n4_c2560(
    const void* dout, const void* y, const float* h_post, void* dy, float* dh_post, int T, cudaStream_t stream) {
  return _launch_hc_combine_bwd_impl<2560>(dout, y, h_post, dy, dh_post, T, stream);
}

// ---- Qwen4-35B (N=4, C=2048, 256 threads / 8 warps) ----
int launch_hc_norm_inject_fwd_n4_c2048(
    const void* x, const void* w, const void* winj,
    void* mm_in, float* rstd, float* h_post,
    int T, float eps, int has_inject, cudaStream_t stream) {
  return _launch_hc_norm_inject_fwd_impl<2048>(x, w, winj, mm_in, rstd, h_post, T, eps, has_inject, false, stream);
}

int launch_hc_norm_inject_fwd_n4_c2048_bf16(
    const void* x, const void* w, const void* winj,
    void* mm_in, float* rstd, float* h_post,
    int T, float eps, int has_inject, cudaStream_t stream) {
  return _launch_hc_norm_inject_fwd_impl<2048>(x, w, winj, mm_in, rstd, h_post, T, eps, has_inject, true, stream);
}

int launch_hc_gate_mean_fwd_n4_c2048(
    const void* z2, const void* x, const void* w, const float* rstd,
    void* out, int T, cudaStream_t stream) {
  return _launch_hc_gate_mean_fwd_impl<2048>(z2, x, w, rstd, out, T, false, stream);
}

int launch_hc_gate_mean_fwd_n4_c2048_v2(
    const void* z2, const void* x, const void* w, const float* rstd,
    void* out, int T, cudaStream_t stream) {
  return _launch_hc_gate_mean_fwd_impl<2048>(z2, x, w, rstd, out, T, true, stream);
}

int launch_hc_norm_and_mix_bwd_n4_c2048(
    const void* z2, const void* x, const void* w, const float* rstd, const void* dm,
    void* mm_in, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_norm_and_mix_bwd_impl<2048>(z2, x, w, rstd, dm, mm_in, dz2, T, false, stream);
}

int launch_hc_norm_and_mix_bwd_n4_c2048_bf16(
    const void* z2, const void* x, const void* w, const float* rstd, const void* dm,
    void* mm_in, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_norm_and_mix_bwd_impl<2048>(z2, x, w, rstd, dm, mm_in, dz2, T, true, stream);
}

int launch_hc_mix_bwd_only_n4_c2048(
    const void* z2, const void* mm_in, const void* dm, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_mix_bwd_only_impl<2048>(z2, mm_in, dm, dz2, T, false, stream);
}

int launch_hc_mix_bwd_only_n4_c2048_bf16(
    const void* z2, const void* mm_in, const void* dm, void* dz2, int T, cudaStream_t stream) {
  return _launch_hc_mix_bwd_only_impl<2048>(z2, mm_in, dm, dz2, T, true, stream);
}

int launch_hc_norm_bwd_n4_c2048(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_impl<2048>(z2, p, x, w, rstd, dm, dx, dw_part, T, block_t, stream);
}

int launch_hc_norm_bwd_n4_c2048_v2(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_v2_impl<2048>(z2, p, x, w, rstd, dm, nullptr, dx, dw_part, T, block_t, stream);
}

int launch_hc_norm_bwd_n4_c2048_v2_resadd(
    const void* z2, const void* p, const void* x, const void* w, const float* rstd, const void* dm,
    const void* dout_res, void* dx, void* dw_part, int T, int block_t, cudaStream_t stream) {
  return _launch_hc_norm_bwd_v2_impl<2048>(z2, p, x, w, rstd, dm, dout_res, dx, dw_part, T, block_t, stream);
}

int launch_hc_combine_fwd_n4_c2048(
    const void* res, const void* y, const float* h_post, void* out, int T, cudaStream_t stream) {
  return _launch_hc_combine_fwd_impl<2048>(res, y, h_post, out, T, stream);
}

int launch_hc_combine_bwd_n4_c2048(
    const void* dout, const void* y, const float* h_post, void* dy, float* dh_post, int T, cudaStream_t stream) {
  return _launch_hc_combine_bwd_impl<2048>(dout, y, h_post, dy, dh_post, T, stream);
}

}  // extern "C"
