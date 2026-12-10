// P8D: High-bandwidth 128-bit (uint4) sm_103a CUDA layout kernels for Head-Sharded GDN (MILES_GDN_LAYOUT_CUDA=1).
// Eliminates ~590 ms/step of slow PyTorch direct_copy_kernel / CatArrayBatchedCopy:
//   1. gdn_split_qkv_fwd_bf16 : mixed [T, Gl, hk+hk+gv] -> contiguous (q [T,Gl,hk], k [T,Gl,hk], v [T,Gl,gv])
//      (replaces v.reshape clone + q.contiguous + k.contiguous in ChunkGatedDeltaRuleFunction!)
//   2. gdn_merge_dqkv_bwd_bf16: contiguous (dq, dk, dv) -> contiguous dmixed [T, Gl, hk+hk+gv]
//   3. gdn_extract_gate_fwd_bf16: strided out [T, total_w] -> contiguous gate [T, gate_w]
//      (makes gate.reshape(-1, head_v_dim) a 0-cost view instead of direct_copy_kernel!)
//   4. gdn_pack_inproj_bwd_bf16: (dqkv, dgate, dbeta, ddecay, pad) -> contiguous dout [T, total_w]
//      (replaces 1.9 TB/s CatArrayBatchedCopy in SplitWithSizesBackward0 with 6.5 TB/s uint4 copy!)
// 100% bit-exact (pure bf16 byte copy), 64-bit indexing throughout.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// -----------------------------------------------------------------------------
// 1. Qwen3.8 TP4 specialized 10-warp zero-divergence QKV split / merge
//    Gl=4, hk=128 (16 uint4), gv=384 (48 uint4) => group_v=80, row_v=320 uint4
// -----------------------------------------------------------------------------
template <bool IS_SPLIT>
__global__ void __launch_bounds__(320) gdn_qkv_gl4_hk128_gv384_kernel(
    uint4* __restrict__ mixed,  // [T, 320]
    uint4* __restrict__ q,      // [T, 64]
    uint4* __restrict__ k,      // [T, 64]
    uint4* __restrict__ v,      // [T, 192]
    int64_t T) {
  const int tid = threadIdx.x;  // 0..319
  // Precompute per-thread offsets ONCE outside persistent token loop (0 div in loop!)
  int mixed_col;
  uint4* dst_base;
  int64_t dst_stride;
  int dst_col;

  if (tid < 64) {
    // Warps 0..1: Q (4 groups * 16 uint4)
    const int g = tid >> 4;
    const int c = tid & 15;
    mixed_col = g * 80 + c;
    dst_base = q;
    dst_stride = 64;
    dst_col = tid;
  } else if (tid < 128) {
    // Warps 2..3: K (4 groups * 16 uint4)
    const int idx = tid - 64;
    const int g = idx >> 4;
    const int c = idx & 15;
    mixed_col = g * 80 + 16 + c;
    dst_base = k;
    dst_stride = 64;
    dst_col = idx;
  } else {
    // Warps 4..9: V (4 groups * 48 uint4)
    const int idx = tid - 128;
    const int g = idx / 48;
    const int c = idx - g * 48;
    mixed_col = g * 80 + 32 + c;
    dst_base = v;
    dst_stride = 192;
    dst_col = idx;
  }

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    const int64_t m_idx = t * 320 + mixed_col;
    const int64_t d_idx = t * dst_stride + dst_col;
    if constexpr (IS_SPLIT) {
      dst_base[d_idx] = __ldg(mixed + m_idx);
    } else {
      mixed[m_idx] = __ldg(dst_base + d_idx);
    }
  }
}

// Generic uint4 path for any (Gl, hk_v, gv_v)
template <bool IS_SPLIT>
__global__ void __launch_bounds__(256) gdn_qkv_generic_kernel(
    uint4* __restrict__ mixed,
    uint4* __restrict__ q,
    uint4* __restrict__ k,
    uint4* __restrict__ v,
    int64_t T,
    int Gl,
    int hk_v,
    int gv_v) {
  const int group_v = 2 * hk_v + gv_v;
  const int row_v = Gl * group_v;
  const int qk_row_v = Gl * hk_v;
  const int v_row_v = Gl * gv_v;
  const int tid = threadIdx.x;

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    for (int col = tid; col < row_v; col += 256) {
      const int g = col / group_v;
      const int off = col - g * group_v;
      const int64_t m_idx = t * (int64_t)row_v + col;
      if (off < hk_v) {
        const int64_t q_idx = t * (int64_t)qk_row_v + g * hk_v + off;
        if constexpr (IS_SPLIT) q[q_idx] = __ldg(mixed + m_idx);
        else mixed[m_idx] = __ldg(q + q_idx);
      } else if (off < 2 * hk_v) {
        const int64_t k_idx = t * (int64_t)qk_row_v + g * hk_v + (off - hk_v);
        if constexpr (IS_SPLIT) k[k_idx] = __ldg(mixed + m_idx);
        else mixed[m_idx] = __ldg(k + k_idx);
      } else {
        const int64_t v_idx = t * (int64_t)v_row_v + g * gv_v + (off - 2 * hk_v);
        if constexpr (IS_SPLIT) v[v_idx] = __ldg(mixed + m_idx);
        else mixed[m_idx] = __ldg(v + v_idx);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// 2. Extract contiguous slice [T, slice_v] from strided [T, total_v] at col offset off_v
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(192) gdn_extract_slice_v192_kernel(
    const uint4* __restrict__ src,  // [T, total_v]
    uint4* __restrict__ dst,        // [T, 192]
    int64_t T,
    int total_v,
    int off_v) {
  const int tid = threadIdx.x;  // 0..191 (6 warps)
  const int src_col = off_v + tid;
  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    dst[t * 192 + tid] = __ldg(src + t * (int64_t)total_v + src_col);
  }
}

__global__ void __launch_bounds__(256) gdn_extract_slice_generic_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t T,
    int total_v,
    int off_v,
    int slice_v) {
  const int tid = threadIdx.x;
  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    const uint4* sp = src + t * (int64_t)total_v + off_v;
    uint4* dp = dst + t * (int64_t)slice_v;
    for (int i = tid; i < slice_v; i += 256) {
      dp[i] = __ldg(sp + i);
    }
  }
}

// -----------------------------------------------------------------------------
// 3. Pack in_proj backward grads: (dqkv, dgate, dbeta, ddecay, zero-pad) -> dout [T, total_w]
//    Specialized fast path for Qwen3.8 TP4: qkv_v=320, gate_v=192, beta_w=12, decay_w=12, pad=0
//    (exact 256 threads = 160 threads * 2 uint4 for dqkv + 96 threads * 2 uint4 for dgate!)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256) gdn_pack_inproj_bwd_tp4_kernel(
    const uint4* __restrict__ dqkv,       // [T, 320]
    const uint4* __restrict__ dgate,      // [T, 192]
    const uint16_t* __restrict__ dbeta,   // [T, 12]
    const uint16_t* __restrict__ ddecay,  // [T, 12]
    uint4* __restrict__ dout_v,           // [T, 515]
    int64_t T) {
  const int tid = threadIdx.x;  // 0..255
  uint16_t* dout_u16 = reinterpret_cast<uint16_t*>(dout_v);

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    uint4* out_row = dout_v + t * 515;
    if (tid < 160) {
      const uint4* sp = dqkv + t * 320;
      uint4 v0 = __ldg(sp + tid);
      uint4 v1 = __ldg(sp + tid + 160);
      out_row[tid] = v0;
      out_row[tid + 160] = v1;
    } else {
      const int g = tid - 160;  // 0..95
      const uint4* sp = dgate + t * 192;
      uint4 v0 = __ldg(sp + g);
      uint4 v1 = __ldg(sp + g + 96);
      out_row[320 + g] = v0;
      out_row[320 + g + 96] = v1;
    }
    if (tid < 24) {
      uint16_t* tail = dout_u16 + t * 4120 + 4096;
      if (tid < 12) {
        tail[tid] = __ldg(dbeta + t * 12 + tid);
      } else {
        tail[tid] = __ldg(ddecay + t * 12 + (tid - 12));
      }
    }
  }
}

__global__ void __launch_bounds__(256) gdn_pack_inproj_bwd_generic_kernel(
    const uint4* __restrict__ dqkv,
    const uint4* __restrict__ dgate,
    const uint16_t* __restrict__ dbeta,
    const uint16_t* __restrict__ ddecay,
    uint4* __restrict__ dout_v,
    int64_t T,
    int qkv_v,
    int gate_v,
    int beta_w,
    int decay_w,
    int pad_w,
    int total_v) {
  const int tid = threadIdx.x;
  const int total_w = total_v * 8;
  const int tail_off = (qkv_v + gate_v) * 8;
  uint16_t* dout_u16 = reinterpret_cast<uint16_t*>(dout_v);

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    uint4* out_row = dout_v + t * (int64_t)total_v;
    const uint4* qp = dqkv + t * (int64_t)qkv_v;
    for (int i = tid; i < qkv_v; i += 256) out_row[i] = __ldg(qp + i);
    const uint4* gp = dgate + t * (int64_t)gate_v;
    for (int i = tid; i < gate_v; i += 256) out_row[qkv_v + i] = __ldg(gp + i);

    uint16_t* tail = dout_u16 + t * (int64_t)total_w + tail_off;
    for (int i = tid; i < beta_w; i += 256) tail[i] = __ldg(dbeta + t * (int64_t)beta_w + i);
    for (int i = tid; i < decay_w; i += 256) tail[beta_w + i] = __ldg(ddecay + t * (int64_t)decay_w + i);
    for (int i = tid; i < pad_w; i += 256) tail[beta_w + decay_w + i] = 0;
  }
}

extern "C" {

int launch_gdn_split_qkv_bf16(
    const void* mixed, void* q, void* k, void* v,
    int64_t T, int Gl, int hk, int gv, cudaStream_t stream) {
  if (T <= 0) return 0;
  if ((hk & 7) != 0 || (gv & 7) != 0) return -2;
  int blocks = (T < 1184) ? (int)T : 1184;
  if (Gl == 4 && hk == 128 && gv == 384) {
    gdn_qkv_gl4_hk128_gv384_kernel<true><<<blocks, 320, 0, stream>>>(
        (uint4*)mixed, (uint4*)q, (uint4*)k, (uint4*)v, T);
  } else {
    gdn_qkv_generic_kernel<true><<<blocks, 256, 0, stream>>>(
        (uint4*)mixed, (uint4*)q, (uint4*)k, (uint4*)v, T, Gl, hk >> 3, gv >> 3);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_merge_dqkv_bf16(
    const void* dq, const void* dk, const void* dv, void* dmixed,
    int64_t T, int Gl, int hk, int gv, cudaStream_t stream) {
  if (T <= 0) return 0;
  if ((hk & 7) != 0 || (gv & 7) != 0) return -2;
  int blocks = (T < 1184) ? (int)T : 1184;
  if (Gl == 4 && hk == 128 && gv == 384) {
    gdn_qkv_gl4_hk128_gv384_kernel<false><<<blocks, 320, 0, stream>>>(
        (uint4*)dmixed, (uint4*)dq, (uint4*)dk, (uint4*)dv, T);
  } else {
    gdn_qkv_generic_kernel<false><<<blocks, 256, 0, stream>>>(
        (uint4*)dmixed, (uint4*)dq, (uint4*)dk, (uint4*)dv, T, Gl, hk >> 3, gv >> 3);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_extract_slice_bf16(
    const void* src, void* dst,
    int64_t T, int total_w, int off_w, int slice_w, cudaStream_t stream) {
  if (T <= 0) return 0;
  if ((total_w & 7) != 0 || (off_w & 7) != 0 || (slice_w & 7) != 0) return -2;
  int blocks = (T < 1184) ? (int)T : 1184;
  int total_v = total_w >> 3;
  int off_v = off_w >> 3;
  int slice_v = slice_w >> 3;
  if (slice_v == 192) {
    gdn_extract_slice_v192_kernel<<<blocks, 192, 0, stream>>>(
        (const uint4*)src, (uint4*)dst, T, total_v, off_v);
  } else {
    gdn_extract_slice_generic_kernel<<<blocks, 256, 0, stream>>>(
        (const uint4*)src, (uint4*)dst, T, total_v, off_v, slice_v);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gdn_pack_inproj_bwd_bf16(
    const void* dqkv, const void* dgate, const void* dbeta, const void* ddecay,
    void* dout,
    int64_t T, int qkv_w, int gate_w, int beta_w, int decay_w, int pad_w, cudaStream_t stream) {
  if (T <= 0) return 0;
  int total_w = qkv_w + gate_w + beta_w + decay_w + pad_w;
  if ((qkv_w & 7) != 0 || (gate_w & 7) != 0 || (total_w & 7) != 0) return -2;
  int blocks = (T < 1184) ? (int)T : 1184;
  if (qkv_w == 2560 && gate_w == 1536 && beta_w == 12 && decay_w == 12 && pad_w == 0) {
    gdn_pack_inproj_bwd_tp4_kernel<<<blocks, 256, 0, stream>>>(
        (const uint4*)dqkv, (const uint4*)dgate,
        (const uint16_t*)dbeta, (const uint16_t*)ddecay,
        (uint4*)dout, T);
  } else {
    gdn_pack_inproj_bwd_generic_kernel<<<blocks, 256, 0, stream>>>(
        (const uint4*)dqkv, (const uint4*)dgate,
        (const uint16_t*)dbeta, (const uint16_t*)ddecay,
        (uint4*)dout, T, qkv_w >> 3, gate_w >> 3, beta_w, decay_w, pad_w, total_w >> 3);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
