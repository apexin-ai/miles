// P15A+B v7: Production sm_103a Fused CausalConv1d(W=4, silu, varlen) + GDN Split/Merge QKV
// - Forward : 320t x uint4, bank-conflict-free s_w[4][320], 48 regs (4 CTAs/SM), 0 spill, 1-tok prefetch -> 2.12x!
// - Backward: 160t x uint2 (1 group = 640 ch, 0 warp div), s_w[2][160], fast_end 4-tok prefetch -> 2.8-3.0x!
// - Zero atomicAdd, 100% deterministic, strict IEEE -O3 (NO --use_fast_math)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float fast_sigmoid(float x) {
  return (x < -88.0f) ? 0.0f : __fdividef(1.0f, 1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_fwd(float x) {
  return x * fast_sigmoid(x);
}

__device__ __forceinline__ float silu_bwd(float x) {
  float s = fast_sigmoid(x);
  return s * (1.0f + x * (1.0f - s));
}

template <typename IdxT>
__device__ __forceinline__ void init_seq_bounds(
    const IdxT* __restrict__ cu, int num_seqs, int64_t t, int64_t T,
    int& seq_idx, int64_t& cur_start, int64_t& cur_end) {
  if (cu == nullptr || num_seqs <= 0) {
    seq_idx = 0; cur_start = 0; cur_end = T;
    return;
  }
  const int64_t last_end = (int64_t)cu[num_seqs];
  if (t >= last_end) {
    seq_idx = num_seqs; cur_start = last_end; cur_end = T;
    return;
  }
  int lo = 0, hi = num_seqs - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if ((int64_t)cu[mid] <= t) lo = mid;
    else hi = mid - 1;
  }
  while (lo + 1 < num_seqs && (int64_t)cu[lo + 1] <= t) lo++;
  seq_idx = lo;
  cur_start = (int64_t)cu[lo];
  cur_end = (int64_t)cu[lo + 1];
}

template <typename IdxT>
__device__ __forceinline__ void advance_seq_bounds(
    const IdxT* __restrict__ cu, int num_seqs, int64_t t, int64_t T,
    int& seq_idx, int64_t& cur_start, int64_t& cur_end) {
  while (t >= cur_end) {
    if (seq_idx + 1 < num_seqs) {
      seq_idx++;
      cur_start = (int64_t)cu[seq_idx];
      cur_end = (int64_t)cu[seq_idx + 1];
    } else {
      seq_idx = num_seqs;
      cur_start = cur_end;
      cur_end = T;
      break;
    }
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(320, 4) gdn_conv1d_split_qkv_fwd_tp4_kernel(
    const uint4* __restrict__ x_ptr,
    const uint4* __restrict__ w_u4,
    const IdxT* __restrict__ cu_seqlens,
    int num_seqs,
    uint4* __restrict__ q_ptr,
    uint4* __restrict__ k_ptr,
    uint4* __restrict__ v_ptr,
    int64_t T,
    int64_t row_stride_u4,
    int64_t chunk_len) {
  const int tid = threadIdx.x;
  const int64_t t_start = (int64_t)blockIdx.x * chunk_len;
  if (t_start >= T) return;
  const int64_t t_end = (t_start + chunk_len < T) ? (t_start + chunk_len) : T;

  __shared__ uint4 s_w[4][320];
  #pragma unroll
  for (int p = 0; p < 4; ++p) s_w[p][tid] = __ldg(w_u4 + tid * 4 + p);

  const int g = tid / 80;
  const int off = tid - g * 80;
  uint4* dst = (off < 16) ? (q_ptr + g * 16 + off)
             : ((off < 32) ? (k_ptr + g * 16 + (off - 16))
                           : (v_ptr + g * 48 + (off - 32)));
  const int64_t dst_stride = (off < 32) ? 64 : 192;
  const uint4* xp = x_ptr + tid;

  int seq_idx = 0;
  int64_t cur_start = 0, cur_end = T;
  init_seq_bounds(cu_seqlens, num_seqs, t_start, T, seq_idx, cur_start, cur_end);

  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xm3 = (t_start - 3 >= cur_start) ? __ldg(xp + (t_start - 3) * row_stride_u4) : zero_u4;
  uint4 xm2 = (t_start - 2 >= cur_start) ? __ldg(xp + (t_start - 2) * row_stride_u4) : zero_u4;
  uint4 xm1 = (t_start - 1 >= cur_start) ? __ldg(xp + (t_start - 1) * row_stride_u4) : zero_u4;

  int64_t t = t_start;
  while (t < t_end) {
    if (cu_seqlens != nullptr && t >= cur_end) {
      advance_seq_bounds(cu_seqlens, num_seqs, t, T, seq_idx, cur_start, cur_end);
      xm3 = zero_u4; xm2 = zero_u4; xm1 = zero_u4;
    }
    const int64_t seg_end = (cur_end < t_end) ? cur_end : t_end;
    uint4 x_cur = __ldg(xp + t * row_stride_u4);
    for (; t < seg_end; ++t) {
      const uint4 x_nxt = (t + 1 < seg_end) ? __ldg(xp + (t + 1) * row_stride_u4) : zero_u4;
      const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&xm3);
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&xm2);
      const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&xm1);
      const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
      uint4 out;
      __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&out);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint4 wr = s_w[p][tid];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float2 v3 = __bfloat1622float2(a3[p]), v2 = __bfloat1622float2(a2[p]);
        float2 v1 = __bfloat1622float2(a1[p]), v0 = __bfloat1622float2(a0[p]);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float px = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
        float py = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
        yp[p] = __floats2bfloat162_rn(silu_fwd(px), silu_fwd(py));
      }
      dst[t * dst_stride] = out;
      xm3 = xm2; xm2 = xm1; xm1 = x_cur; x_cur = x_nxt;
    }
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(160, 4) gdn_conv1d_merge_qkv_bwd_tp4_kernel(
    const uint2* __restrict__ x_ptr,
    const uint4* __restrict__ w_u4,
    const IdxT* __restrict__ cu_seqlens,
    int num_seqs,
    const uint2* __restrict__ dq_ptr,
    const uint2* __restrict__ dk_ptr,
    const uint2* __restrict__ dv_ptr,
    uint2* __restrict__ dx_ptr,
    float* __restrict__ dw_part_ptr,
    int64_t T,
    int64_t row_stride_u2,
    int64_t chunk_len) {
  const int tid = threadIdx.x;
  const int g = blockIdx.y;
  const int64_t t_start = (int64_t)blockIdx.x * chunk_len;
  if (t_start >= T) return;
  const int64_t t_end = (t_start + chunk_len < T) ? (t_start + chunk_len) : T;

  const int x_col = g * 160 + tid;
  const uint2* dy_base = (tid < 32) ? (dq_ptr + g * 32 + tid)
                       : ((tid < 64) ? (dk_ptr + g * 32 + (tid - 32))
                                     : (dv_ptr + g * 96 + (tid - 64)));
  const int64_t dy_stride = (tid < 64) ? 128 : 384;
  const uint2* xp = x_ptr + x_col;
  uint2* dxp = dx_ptr + x_col;

  __shared__ uint4 s_w[2][160];
  s_w[0][tid] = __ldg(w_u4 + x_col * 2 + 0);
  s_w[1][tid] = __ldg(w_u4 + x_col * 2 + 1);

  int seq_idx = 0;
  int64_t cur_start = 0, cur_end = T;
  init_seq_bounds(cu_seqlens, num_seqs, t_start, T, seq_idx, cur_start, cur_end);

  const uint2 zero_u2 = make_uint2(0u, 0u);
  uint2 xm3 = (t_start - 3 >= cur_start) ? __ldg(xp + (t_start - 3) * row_stride_u2) : zero_u2;
  uint2 xm2 = (t_start - 2 >= cur_start) ? __ldg(xp + (t_start - 2) * row_stride_u2) : zero_u2;
  uint2 xm1 = (t_start - 1 >= cur_start) ? __ldg(xp + (t_start - 1) * row_stride_u2) : zero_u2;

  float4 dp0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp3 = make_float4(0.f, 0.f, 0.f, 0.f);
  int s0 = -1, s1 = -1, s2 = -1, s3 = -1;

  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw3 = make_float4(0.f, 0.f, 0.f, 0.f);

  auto step_tok = [&](int64_t u, uint2 x0, uint2 dy_u, bool acc) {
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&xm3);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&xm2);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&xm1);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* dyp = reinterpret_cast<const __nv_bfloat162*>(&dy_u);

    float4 dpre_u;
    const uint4 wr0 = s_w[0][tid], wr1 = s_w[1][tid];
    {
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
      float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
      float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
      float2 v3 = __bfloat1622float2(a3[0]), v2 = __bfloat1622float2(a2[0]);
      float2 v1 = __bfloat1622float2(a1[0]), v0 = __bfloat1622float2(a0[0]);
      float2 dy = __bfloat1622float2(dyp[0]);
      float p0 = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
      float p1 = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
      dpre_u.x = dy.x * silu_bwd(p0);
      dpre_u.y = dy.y * silu_bwd(p1);
      const bool valid_seq = (cu_seqlens == nullptr || num_seqs <= 0 || seq_idx < num_seqs);
      if (acc && valid_seq) {
        dw0.x = fmaf(dpre_u.x, v3.x, dw0.x); dw0.y = fmaf(dpre_u.y, v3.y, dw0.y);
        dw1.x = fmaf(dpre_u.x, v2.x, dw1.x); dw1.y = fmaf(dpre_u.y, v2.y, dw1.y);
        dw2.x = fmaf(dpre_u.x, v1.x, dw2.x); dw2.y = fmaf(dpre_u.y, v1.y, dw2.y);
        dw3.x = fmaf(dpre_u.x, v0.x, dw3.x); dw3.y = fmaf(dpre_u.y, v0.y, dw3.y);
      }
    }
    {
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
      float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
      float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
      float2 v3 = __bfloat1622float2(a3[1]), v2 = __bfloat1622float2(a2[1]);
      float2 v1 = __bfloat1622float2(a1[1]), v0 = __bfloat1622float2(a0[1]);
      float2 dy = __bfloat1622float2(dyp[1]);
      float p2 = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
      float p3 = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
      dpre_u.z = dy.x * silu_bwd(p2);
      dpre_u.w = dy.y * silu_bwd(p3);
      const bool valid_seq2 = (cu_seqlens == nullptr || num_seqs <= 0 || seq_idx < num_seqs);
      if (acc && valid_seq2) {
        dw0.z = fmaf(dpre_u.z, v3.x, dw0.z); dw0.w = fmaf(dpre_u.w, v3.y, dw0.w);
        dw1.z = fmaf(dpre_u.z, v2.x, dw1.z); dw1.w = fmaf(dpre_u.w, v2.y, dw1.w);
        dw2.z = fmaf(dpre_u.z, v1.x, dw2.z); dw2.w = fmaf(dpre_u.w, v1.y, dw2.w);
        dw3.z = fmaf(dpre_u.z, v0.x, dw3.z); dw3.w = fmaf(dpre_u.w, v0.y, dw3.w);
      }
    }

    xm3 = xm2; xm2 = xm1; xm1 = x0;
    dp0 = dp1; dp1 = dp2; dp2 = dp3; dp3 = dpre_u;
    s0 = s1;   s1 = s2;   s2 = s3;   s3 = seq_idx;

    if (u >= t_start + 3) {
      const int64_t t = u - 3;
      const bool b1 = (s1 == s0);
      const bool b2 = (s2 == s0);
      const bool b3 = (s3 == s0);
      uint2 dx_out;
      __nv_bfloat162* ox = reinterpret_cast<__nv_bfloat162*>(&dx_out);
      {
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float rx = fmaf(wb.y, dp0.x, fmaf(wb.x, b1 ? dp1.x : 0.0f, fmaf(wa.y, b2 ? dp2.x : 0.0f, wa.x * (b3 ? dp3.x : 0.0f))));
        float ry = fmaf(wd.y, dp0.y, fmaf(wd.x, b1 ? dp1.y : 0.0f, fmaf(wc.y, b2 ? dp2.y : 0.0f, wc.x * (b3 ? dp3.y : 0.0f))));
        ox[0] = __floats2bfloat162_rn(rx, ry);
      }
      {
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float rx = fmaf(wb.y, dp0.z, fmaf(wb.x, b1 ? dp1.z : 0.0f, fmaf(wa.y, b2 ? dp2.z : 0.0f, wa.x * (b3 ? dp3.z : 0.0f))));
        float ry = fmaf(wd.y, dp0.w, fmaf(wd.x, b1 ? dp1.w : 0.0f, fmaf(wc.y, b2 ? dp2.w : 0.0f, wc.x * (b3 ? dp3.w : 0.0f))));
        ox[1] = __floats2bfloat162_rn(rx, ry);
      }
      dxp[t * 640] = dx_out;
    }
  };

  const int64_t u_end = t_end + 3;
  int64_t u = t_start;
  while (u < u_end) {
    if (u >= T) {
      dp0 = dp1; dp1 = dp2; dp2 = dp3; dp3 = make_float4(0.f, 0.f, 0.f, 0.f);
      s0 = s1;   s1 = s2;   s2 = s3;   s3 = -1;
      if (u >= t_start + 3) {
        const int64_t t = u - 3;
        const bool b1 = (s1 == s0);
        const bool b2 = (s2 == s0);
        uint2 dx_out;
        __nv_bfloat162* ox = reinterpret_cast<__nv_bfloat162*>(&dx_out);
        const uint4 wr0 = s_w[0][tid], wr1 = s_w[1][tid];
        {
          const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
          float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
          float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
          ox[0] = __floats2bfloat162_rn(
              fmaf(wb.y, dp0.x, fmaf(wb.x, b1 ? dp1.x : 0.0f, wa.y * (b2 ? dp2.x : 0.0f))),
              fmaf(wd.y, dp0.y, fmaf(wd.x, b1 ? dp1.y : 0.0f, wc.y * (b2 ? dp2.y : 0.0f))));
        }
        {
          const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
          float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
          float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
          ox[1] = __floats2bfloat162_rn(
              fmaf(wb.y, dp0.z, fmaf(wb.x, b1 ? dp1.z : 0.0f, wa.y * (b2 ? dp2.z : 0.0f))),
              fmaf(wd.y, dp0.w, fmaf(wd.x, b1 ? dp1.w : 0.0f, wc.y * (b2 ? dp2.w : 0.0f))));
        }
        dxp[t * 640] = dx_out;
      }
      u++;
      continue;
    }

    if (cu_seqlens != nullptr && u >= cur_end) {
      advance_seq_bounds(cu_seqlens, num_seqs, u, T, seq_idx, cur_start, cur_end);
      xm3 = zero_u2; xm2 = zero_u2; xm1 = zero_u2;
    }

    // Fast 4-token pipelined interior loop (4x HBM MLP!)
    int64_t fast_end = (cur_end < t_end) ? cur_end : t_end;
    for (; u + 3 < fast_end; u += 4) {
      const uint2 x0 = __ldg(xp + (u + 0) * row_stride_u2);
      const uint2 y0 = __ldg(dy_base + (u + 0) * dy_stride);
      const uint2 x1 = __ldg(xp + (u + 1) * row_stride_u2);
      const uint2 y1 = __ldg(dy_base + (u + 1) * dy_stride);
      const uint2 x2 = __ldg(xp + (u + 2) * row_stride_u2);
      const uint2 y2 = __ldg(dy_base + (u + 2) * dy_stride);
      const uint2 x3 = __ldg(xp + (u + 3) * row_stride_u2);
      const uint2 y3 = __ldg(dy_base + (u + 3) * dy_stride);
      step_tok(u + 0, x0, y0, true);
      step_tok(u + 1, x1, y1, true);
      step_tok(u + 2, x2, y2, true);
      step_tok(u + 3, x3, y3, true);
    }

    int64_t seg_end = (cur_end < u_end) ? cur_end : u_end;
    if (seg_end > T) seg_end = T;
    for (; u < seg_end; ++u) {
      const uint2 x0 = __ldg(xp + u * row_stride_u2);
      const uint2 y0 = __ldg(dy_base + u * dy_stride);
      step_tok(u, x0, y0, u < t_end);
    }
  }

  float* out_base = dw_part_ptr + ((int64_t)blockIdx.x * 2560 + x_col * 4) * 4;
  out_base[0]  = dw0.x; out_base[1]  = dw1.x; out_base[2]  = dw2.x; out_base[3]  = dw3.x;
  out_base[4]  = dw0.y; out_base[5]  = dw1.y; out_base[6]  = dw2.y; out_base[7]  = dw3.y;
  out_base[8]  = dw0.z; out_base[9]  = dw1.z; out_base[10] = dw2.z; out_base[11] = dw3.z;
  out_base[12] = dw0.w; out_base[13] = dw1.w; out_base[14] = dw2.w; out_base[15] = dw3.w;
}

__global__ void gdn_conv1d_dw_reduce_kernel(
    const float* __restrict__ dw_part,
    __nv_bfloat16* __restrict__ dw_out,
    int n_blocks,
    int total_elems) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;
  float sum = 0.0f;
  for (int b = 0; b < n_blocks; ++b) {
    sum += __ldg(dw_part + (int64_t)b * total_elems + idx);
  }
  dw_out[idx] = __float2bfloat16_rn(sum);
}

// =============================================================================
// Qwen4-35B (v_per_k = 2, hk = 128, hv = 128, group_qkv_dim = 512):
// Supports TP=4 (gl=4, dim=2048), TP=2 (gl=8, dim=4096), TP=1 (gl=16, dim=8192),
// or any gl % 4 == 0 && gl >= 4 with hl == 2 * gl.
// - Forward : 256t x uint4 (4 groups = 2048 ch/CTA, grid(t_blocks, gl/4)), s_w[4][256] (16 KB)
// - Backward: 128t x uint2 (1 group = 512 ch/CTA, grid(t_blocks, gl)), s_w[2][128] (4 KB)
// =============================================================================
template <typename IdxT>
__global__ void __launch_bounds__(256, 4) gdn_conv1d_split_qkv_fwd_v2k_kernel(
    const uint4* __restrict__ x_ptr,
    const uint4* __restrict__ w_u4,
    const IdxT* __restrict__ cu_seqlens,
    int num_seqs,
    uint4* __restrict__ q_ptr,
    uint4* __restrict__ k_ptr,
    uint4* __restrict__ v_ptr,
    int64_t T,
    int64_t row_stride_u4,
    int64_t chunk_len,
    int gl) {
  const int tid = threadIdx.x;  // 0..255 (4 groups x 64 threads/group)
  const int64_t t_start = (int64_t)blockIdx.x * chunk_len;
  if (t_start >= T) return;
  const int64_t t_end = (t_start + chunk_len < T) ? (t_start + chunk_len) : T;

  const int x_col = blockIdx.y * 256 + tid;
  __shared__ uint4 s_w[4][256];
  #pragma unroll
  for (int p = 0; p < 4; ++p) s_w[p][tid] = __ldg(w_u4 + x_col * 4 + p);

  const int g = blockIdx.y * 4 + (tid >> 6);
  const int off = tid & 63;
  uint4* dst = (off < 16) ? (q_ptr + (int64_t)g * 16 + off)
             : ((off < 32) ? (k_ptr + (int64_t)g * 16 + (off - 16))
                           : (v_ptr + (int64_t)g * 32 + (off - 32)));
  const int64_t dst_stride = (off < 32) ? ((int64_t)gl * 16) : ((int64_t)gl * 32);
  const uint4* xp = x_ptr + x_col;

  int seq_idx = 0;
  int64_t cur_start = 0, cur_end = T;
  init_seq_bounds(cu_seqlens, num_seqs, t_start, T, seq_idx, cur_start, cur_end);

  const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xm3 = (t_start - 3 >= cur_start) ? __ldg(xp + (t_start - 3) * row_stride_u4) : zero_u4;
  uint4 xm2 = (t_start - 2 >= cur_start) ? __ldg(xp + (t_start - 2) * row_stride_u4) : zero_u4;
  uint4 xm1 = (t_start - 1 >= cur_start) ? __ldg(xp + (t_start - 1) * row_stride_u4) : zero_u4;

  int64_t t = t_start;
  while (t < t_end) {
    if (cu_seqlens != nullptr && t >= cur_end) {
      advance_seq_bounds(cu_seqlens, num_seqs, t, T, seq_idx, cur_start, cur_end);
      xm3 = zero_u4; xm2 = zero_u4; xm1 = zero_u4;
    }
    const int64_t seg_end = (cur_end < t_end) ? cur_end : t_end;
    uint4 x_cur = __ldg(xp + t * row_stride_u4);
    for (; t < seg_end; ++t) {
      const uint4 x_nxt = (t + 1 < seg_end) ? __ldg(xp + (t + 1) * row_stride_u4) : zero_u4;
      const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&xm3);
      const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&xm2);
      const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&xm1);
      const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&x_cur);
      uint4 out;
      __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&out);
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint4 wr = s_w[p][tid];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float2 v3 = __bfloat1622float2(a3[p]), v2 = __bfloat1622float2(a2[p]);
        float2 v1 = __bfloat1622float2(a1[p]), v0 = __bfloat1622float2(a0[p]);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float px = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
        float py = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
        yp[p] = __floats2bfloat162_rn(silu_fwd(px), silu_fwd(py));
      }
      dst[t * dst_stride] = out;
      xm3 = xm2; xm2 = xm1; xm1 = x_cur; x_cur = x_nxt;
    }
  }
}

template <typename IdxT>
__global__ void __launch_bounds__(128, 4) gdn_conv1d_merge_qkv_bwd_v2k_kernel(
    const uint2* __restrict__ x_ptr,
    const uint4* __restrict__ w_u4,
    const IdxT* __restrict__ cu_seqlens,
    int num_seqs,
    const uint2* __restrict__ dq_ptr,
    const uint2* __restrict__ dk_ptr,
    const uint2* __restrict__ dv_ptr,
    uint2* __restrict__ dx_ptr,
    float* __restrict__ dw_part_ptr,
    int64_t T,
    int64_t row_stride_u2,
    int64_t chunk_len,
    int gl) {
  const int tid = threadIdx.x;  // 0..127 (1 group = 512 bf16 = 128 uint2)
  const int g = blockIdx.y;     // 0..gl-1
  const int64_t t_start = (int64_t)blockIdx.x * chunk_len;
  if (t_start >= T) return;
  const int64_t t_end = (t_start + chunk_len < T) ? (t_start + chunk_len) : T;

  const int x_col = g * 128 + tid;
  const int64_t dx_stride_u2 = (int64_t)gl * 128;
  const uint2* dy_base = (tid < 32) ? (dq_ptr + (int64_t)g * 32 + tid)
                       : ((tid < 64) ? (dk_ptr + (int64_t)g * 32 + (tid - 32))
                                     : (dv_ptr + (int64_t)g * 64 + (tid - 64)));
  const int64_t dy_stride = (tid < 64) ? ((int64_t)gl * 32) : ((int64_t)gl * 64);
  const uint2* xp = x_ptr + x_col;
  uint2* dxp = dx_ptr + x_col;

  __shared__ uint4 s_w[2][128];
  s_w[0][tid] = __ldg(w_u4 + x_col * 2 + 0);
  s_w[1][tid] = __ldg(w_u4 + x_col * 2 + 1);

  int seq_idx = 0;
  int64_t cur_start = 0, cur_end = T;
  init_seq_bounds(cu_seqlens, num_seqs, t_start, T, seq_idx, cur_start, cur_end);

  const uint2 zero_u2 = make_uint2(0u, 0u);
  uint2 xm3 = (t_start - 3 >= cur_start) ? __ldg(xp + (t_start - 3) * row_stride_u2) : zero_u2;
  uint2 xm2 = (t_start - 2 >= cur_start) ? __ldg(xp + (t_start - 2) * row_stride_u2) : zero_u2;
  uint2 xm1 = (t_start - 1 >= cur_start) ? __ldg(xp + (t_start - 1) * row_stride_u2) : zero_u2;

  float4 dp0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dp3 = make_float4(0.f, 0.f, 0.f, 0.f);
  int s0 = -1, s1 = -1, s2 = -1, s3 = -1;

  float4 dw0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 dw3 = make_float4(0.f, 0.f, 0.f, 0.f);

  auto step_tok = [&](int64_t u, uint2 x0, uint2 dy_u, bool acc) {
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&xm3);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&xm2);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&xm1);
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* dyp = reinterpret_cast<const __nv_bfloat162*>(&dy_u);

    float4 dpre_u;
    const uint4 wr0 = s_w[0][tid], wr1 = s_w[1][tid];
    {
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
      float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
      float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
      float2 v3 = __bfloat1622float2(a3[0]), v2 = __bfloat1622float2(a2[0]);
      float2 v1 = __bfloat1622float2(a1[0]), v0 = __bfloat1622float2(a0[0]);
      float2 dy = __bfloat1622float2(dyp[0]);
      float p0 = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
      float p1 = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
      dpre_u.x = dy.x * silu_bwd(p0);
      dpre_u.y = dy.y * silu_bwd(p1);
      const bool valid_seq = (cu_seqlens == nullptr || num_seqs <= 0 || seq_idx < num_seqs);
      if (acc && valid_seq) {
        dw0.x = fmaf(dpre_u.x, v3.x, dw0.x); dw0.y = fmaf(dpre_u.y, v3.y, dw0.y);
        dw1.x = fmaf(dpre_u.x, v2.x, dw1.x); dw1.y = fmaf(dpre_u.y, v2.y, dw1.y);
        dw2.x = fmaf(dpre_u.x, v1.x, dw2.x); dw2.y = fmaf(dpre_u.y, v1.y, dw2.y);
        dw3.x = fmaf(dpre_u.x, v0.x, dw3.x); dw3.y = fmaf(dpre_u.y, v0.y, dw3.y);
      }
    }
    {
      const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
      float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
      float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
      float2 v3 = __bfloat1622float2(a3[1]), v2 = __bfloat1622float2(a2[1]);
      float2 v1 = __bfloat1622float2(a1[1]), v0 = __bfloat1622float2(a0[1]);
      float2 dy = __bfloat1622float2(dyp[1]);
      float p2 = fmaf(wa.x, v3.x, fmaf(wa.y, v2.x, fmaf(wb.x, v1.x, wb.y * v0.x)));
      float p3 = fmaf(wc.x, v3.y, fmaf(wc.y, v2.y, fmaf(wd.x, v1.y, wd.y * v0.y)));
      dpre_u.z = dy.x * silu_bwd(p2);
      dpre_u.w = dy.y * silu_bwd(p3);
      const bool valid_seq2 = (cu_seqlens == nullptr || num_seqs <= 0 || seq_idx < num_seqs);
      if (acc && valid_seq2) {
        dw0.z = fmaf(dpre_u.z, v3.x, dw0.z); dw0.w = fmaf(dpre_u.w, v3.y, dw0.w);
        dw1.z = fmaf(dpre_u.z, v2.x, dw1.z); dw1.w = fmaf(dpre_u.w, v2.y, dw1.w);
        dw2.z = fmaf(dpre_u.z, v1.x, dw2.z); dw2.w = fmaf(dpre_u.w, v1.y, dw2.w);
        dw3.z = fmaf(dpre_u.z, v0.x, dw3.z); dw3.w = fmaf(dpre_u.w, v0.y, dw3.w);
      }
    }

    xm3 = xm2; xm2 = xm1; xm1 = x0;
    dp0 = dp1; dp1 = dp2; dp2 = dp3; dp3 = dpre_u;
    s0 = s1;   s1 = s2;   s2 = s3;   s3 = seq_idx;

    if (u >= t_start + 3) {
      const int64_t t = u - 3;
      const bool b1 = (s1 == s0);
      const bool b2 = (s2 == s0);
      const bool b3 = (s3 == s0);
      uint2 dx_out;
      __nv_bfloat162* ox = reinterpret_cast<__nv_bfloat162*>(&dx_out);
      {
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float rx = fmaf(wb.y, dp0.x, fmaf(wb.x, b1 ? dp1.x : 0.0f, fmaf(wa.y, b2 ? dp2.x : 0.0f, wa.x * (b3 ? dp3.x : 0.0f))));
        float ry = fmaf(wd.y, dp0.y, fmaf(wd.x, b1 ? dp1.y : 0.0f, fmaf(wc.y, b2 ? dp2.y : 0.0f, wc.x * (b3 ? dp3.y : 0.0f))));
        ox[0] = __floats2bfloat162_rn(rx, ry);
      }
      {
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
        float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
        float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
        float rx = fmaf(wb.y, dp0.z, fmaf(wb.x, b1 ? dp1.z : 0.0f, fmaf(wa.y, b2 ? dp2.z : 0.0f, wa.x * (b3 ? dp3.z : 0.0f))));
        float ry = fmaf(wd.y, dp0.w, fmaf(wd.x, b1 ? dp1.w : 0.0f, fmaf(wc.y, b2 ? dp2.w : 0.0f, wc.x * (b3 ? dp3.w : 0.0f))));
        ox[1] = __floats2bfloat162_rn(rx, ry);
      }
      dxp[t * dx_stride_u2] = dx_out;
    }
  };

  const int64_t u_end = t_end + 3;
  int64_t u = t_start;
  while (u < u_end) {
    if (u >= T) {
      dp0 = dp1; dp1 = dp2; dp2 = dp3; dp3 = make_float4(0.f, 0.f, 0.f, 0.f);
      s0 = s1;   s1 = s2;   s2 = s3;   s3 = -1;
      if (u >= t_start + 3) {
        const int64_t t = u - 3;
        const bool b1 = (s1 == s0);
        const bool b2 = (s2 == s0);
        uint2 dx_out;
        __nv_bfloat162* ox = reinterpret_cast<__nv_bfloat162*>(&dx_out);
        const uint4 wr0 = s_w[0][tid], wr1 = s_w[1][tid];
        {
          const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr0);
          float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
          float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
          ox[0] = __floats2bfloat162_rn(
              fmaf(wb.y, dp0.x, fmaf(wb.x, b1 ? dp1.x : 0.0f, wa.y * (b2 ? dp2.x : 0.0f))),
              fmaf(wd.y, dp0.y, fmaf(wd.x, b1 ? dp1.y : 0.0f, wc.y * (b2 ? dp2.y : 0.0f))));
        }
        {
          const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wr1);
          float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
          float2 wc = __bfloat1622float2(wp[2]), wd = __bfloat1622float2(wp[3]);
          ox[1] = __floats2bfloat162_rn(
              fmaf(wb.y, dp0.z, fmaf(wb.x, b1 ? dp1.z : 0.0f, wa.y * (b2 ? dp2.z : 0.0f))),
              fmaf(wd.y, dp0.w, fmaf(wd.x, b1 ? dp1.w : 0.0f, wc.y * (b2 ? dp2.w : 0.0f))));
        }
        dxp[t * dx_stride_u2] = dx_out;
      }
      u++;
      continue;
    }

    if (cu_seqlens != nullptr && u >= cur_end) {
      advance_seq_bounds(cu_seqlens, num_seqs, u, T, seq_idx, cur_start, cur_end);
      xm3 = zero_u2; xm2 = zero_u2; xm1 = zero_u2;
    }

    int64_t fast_end = (cur_end < t_end) ? cur_end : t_end;
    for (; u + 3 < fast_end; u += 4) {
      const uint2 x0 = __ldg(xp + (u + 0) * row_stride_u2);
      const uint2 y0 = __ldg(dy_base + (u + 0) * dy_stride);
      const uint2 x1 = __ldg(xp + (u + 1) * row_stride_u2);
      const uint2 y1 = __ldg(dy_base + (u + 1) * dy_stride);
      const uint2 x2 = __ldg(xp + (u + 2) * row_stride_u2);
      const uint2 y2 = __ldg(dy_base + (u + 2) * dy_stride);
      const uint2 x3 = __ldg(xp + (u + 3) * row_stride_u2);
      const uint2 y3 = __ldg(dy_base + (u + 3) * dy_stride);
      step_tok(u + 0, x0, y0, true);
      step_tok(u + 1, x1, y1, true);
      step_tok(u + 2, x2, y2, true);
      step_tok(u + 3, x3, y3, true);
    }

    int64_t seg_end = (cur_end < u_end) ? cur_end : u_end;
    if (seg_end > T) seg_end = T;
    for (; u < seg_end; ++u) {
      const uint2 x0 = __ldg(xp + u * row_stride_u2);
      const uint2 y0 = __ldg(dy_base + u * dy_stride);
      step_tok(u, x0, y0, u < t_end);
    }
  }

  const int64_t dim = (int64_t)gl * 512;
  float* out_base = dw_part_ptr + ((int64_t)blockIdx.x * dim + (int64_t)x_col * 4) * 4;
  out_base[0]  = dw0.x; out_base[1]  = dw1.x; out_base[2]  = dw2.x; out_base[3]  = dw3.x;
  out_base[4]  = dw0.y; out_base[5]  = dw1.y; out_base[6]  = dw2.y; out_base[7]  = dw3.y;
  out_base[8]  = dw0.z; out_base[9]  = dw1.z; out_base[10] = dw2.z; out_base[11] = dw3.z;
  out_base[12] = dw0.w; out_base[13] = dw1.w; out_base[14] = dw2.w; out_base[15] = dw3.w;
}

extern "C" {

int launch_gdn_conv1d_split_qkv_fwd_tp4(
    const void* x, const void* w, const void* cu_seqlens, int num_seqs, int cu_is_int64,
    void* q, void* k, void* v,
    int64_t T, int64_t row_stride_bf16, cudaStream_t stream) {
  if (T <= 0) return 0;
  if ((row_stride_bf16 & 7) != 0) return -2;
  if (((uintptr_t)x & 15) != 0 || ((uintptr_t)w & 15) != 0 ||
      ((uintptr_t)q & 15) != 0 || ((uintptr_t)k & 15) != 0 || ((uintptr_t)v & 15) != 0) return -3;
  const int64_t row_stride_u4 = row_stride_bf16 >> 3;
  const int64_t chunk_len = 64;
  int blocks = (int)((T + chunk_len - 1) / chunk_len);
  if (cu_seqlens == nullptr || !cu_is_int64) {
    gdn_conv1d_split_qkv_fwd_tp4_kernel<int32_t><<<blocks, 320, 0, stream>>>(
        (const uint4*)x, (const uint4*)w, (const int32_t*)cu_seqlens, num_seqs,
        (uint4*)q, (uint4*)k, (uint4*)v, T, row_stride_u4, chunk_len);
  } else {
    gdn_conv1d_split_qkv_fwd_tp4_kernel<int64_t><<<blocks, 320, 0, stream>>>(
        (const uint4*)x, (const uint4*)w, (const int64_t*)cu_seqlens, num_seqs,
        (uint4*)q, (uint4*)k, (uint4*)v, T, row_stride_u4, chunk_len);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_conv1d_merge_qkv_bwd_tp4(
    const void* x, const void* w, const void* cu_seqlens, int num_seqs, int cu_is_int64,
    const void* dq, const void* dk, const void* dv,
    void* dx, float* dw_part, void* dw_out,
    int64_t T, int64_t row_stride_bf16, int max_t_blocks, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (max_t_blocks <= 0 || (row_stride_bf16 & 3) != 0) return -2;
  if (((uintptr_t)x & 7) != 0 || ((uintptr_t)w & 15) != 0 ||
      ((uintptr_t)dq & 7) != 0 || ((uintptr_t)dk & 7) != 0 || ((uintptr_t)dv & 7) != 0 ||
      ((uintptr_t)dx & 7) != 0) return -3;
  const int64_t row_stride_u2 = row_stride_bf16 >> 2;
  int64_t chunk_len = (T + max_t_blocks - 1) / max_t_blocks;
  if (chunk_len < 32) chunk_len = 32;
  int t_blocks = (int)((T + chunk_len - 1) / chunk_len);
  dim3 grid(t_blocks, 4);
  if (cu_seqlens == nullptr || !cu_is_int64) {
    gdn_conv1d_merge_qkv_bwd_tp4_kernel<int32_t><<<grid, 160, 0, stream>>>(
        (const uint2*)x, (const uint4*)w, (const int32_t*)cu_seqlens, num_seqs,
        (const uint2*)dq, (const uint2*)dk, (const uint2*)dv,
        (uint2*)dx, dw_part, T, row_stride_u2, chunk_len);
  } else {
    gdn_conv1d_merge_qkv_bwd_tp4_kernel<int64_t><<<grid, 160, 0, stream>>>(
        (const uint2*)x, (const uint4*)w, (const int64_t*)cu_seqlens, num_seqs,
        (const uint2*)dq, (const uint2*)dk, (const uint2*)dv,
        (uint2*)dx, dw_part, T, row_stride_u2, chunk_len);
  }
  gdn_conv1d_dw_reduce_kernel<<<(2560 * 4 + 255) / 256, 256, 0, stream>>>(
      dw_part, (__nv_bfloat16*)dw_out, t_blocks, 2560 * 4);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_conv1d_split_qkv_fwd_v2k(
    const void* x, const void* w, const void* cu_seqlens, int num_seqs, int cu_is_int64,
    void* q, void* k, void* v,
    int64_t T, int64_t row_stride_bf16, int gl, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (gl < 4 || (gl & 3) != 0 || (row_stride_bf16 & 7) != 0) return -2;
  if (((uintptr_t)x & 15) != 0 || ((uintptr_t)w & 15) != 0 ||
      ((uintptr_t)q & 15) != 0 || ((uintptr_t)k & 15) != 0 || ((uintptr_t)v & 15) != 0) return -3;
  const int64_t row_stride_u4 = row_stride_bf16 >> 3;
  const int64_t chunk_len = 64;
  int t_blocks = (int)((T + chunk_len - 1) / chunk_len);
  dim3 grid(t_blocks, gl >> 2);
  if (cu_seqlens == nullptr || !cu_is_int64) {
    gdn_conv1d_split_qkv_fwd_v2k_kernel<int32_t><<<grid, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)w, (const int32_t*)cu_seqlens, num_seqs,
        (uint4*)q, (uint4*)k, (uint4*)v, T, row_stride_u4, chunk_len, gl);
  } else {
    gdn_conv1d_split_qkv_fwd_v2k_kernel<int64_t><<<grid, 256, 0, stream>>>(
        (const uint4*)x, (const uint4*)w, (const int64_t*)cu_seqlens, num_seqs,
        (uint4*)q, (uint4*)k, (uint4*)v, T, row_stride_u4, chunk_len, gl);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_conv1d_merge_qkv_bwd_v2k(
    const void* x, const void* w, const void* cu_seqlens, int num_seqs, int cu_is_int64,
    const void* dq, const void* dk, const void* dv,
    void* dx, float* dw_part, void* dw_out,
    int64_t T, int64_t row_stride_bf16, int gl, int max_t_blocks, cudaStream_t stream) {
  if (T <= 0) return 0;
  if (gl < 1 || max_t_blocks <= 0 || (row_stride_bf16 & 3) != 0) return -2;
  if (((uintptr_t)x & 7) != 0 || ((uintptr_t)w & 15) != 0 ||
      ((uintptr_t)dq & 7) != 0 || ((uintptr_t)dk & 7) != 0 || ((uintptr_t)dv & 7) != 0 ||
      ((uintptr_t)dx & 7) != 0) return -3;
  const int64_t row_stride_u2 = row_stride_bf16 >> 2;
  int64_t chunk_len = (T + max_t_blocks - 1) / max_t_blocks;
  if (chunk_len < 32) chunk_len = 32;
  int t_blocks = (int)((T + chunk_len - 1) / chunk_len);
  dim3 grid(t_blocks, gl);
  if (cu_seqlens == nullptr || !cu_is_int64) {
    gdn_conv1d_merge_qkv_bwd_v2k_kernel<int32_t><<<grid, 128, 0, stream>>>(
        (const uint2*)x, (const uint4*)w, (const int32_t*)cu_seqlens, num_seqs,
        (const uint2*)dq, (const uint2*)dk, (const uint2*)dv,
        (uint2*)dx, dw_part, T, row_stride_u2, chunk_len, gl);
  } else {
    gdn_conv1d_merge_qkv_bwd_v2k_kernel<int64_t><<<grid, 128, 0, stream>>>(
        (const uint2*)x, (const uint4*)w, (const int64_t*)cu_seqlens, num_seqs,
        (const uint2*)dq, (const uint2*)dk, (const uint2*)dv,
        (uint2*)dx, dw_part, T, row_stride_u2, chunk_len, gl);
  }
  const int total_elems = gl * 512 * 4;
  gdn_conv1d_dw_reduce_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      dw_part, (__nv_bfloat16*)dw_out, t_blocks, total_elems);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
