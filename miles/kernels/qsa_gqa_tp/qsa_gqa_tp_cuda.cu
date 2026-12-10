// P9B: 2-Rank GQA Subgroup Fused QKVG Unpack (Fwd) & Pack (Bwd) CUDA kernels (MILES_QSA_GQA_FAST_TP=1).
// Eliminates Megatron's 4-rank AllGather(13312) + 3x SliceBackward0 + aten::zeros + SplitWithSizesBackward0
// + tp_pack_rs_last on QSA layers where num_query_groups < TP (e.g. G=2, TP=4 -> sub_tp=2)!
// 100.000% BIT-EXACT to Megatron's get_query_key_value_tensors, 2x less NCCL, 2x less HBM, 64-bit indexing!

#include <cuda_runtime.h>
#include <stdint.h>

// -----------------------------------------------------------------------------
// Forward: gathered [sub_tp, T, d_local_v] -> contiguous (q, gate, k, v) for sub_rank!
// Logical row of length group_v = sub_tp * d_local_v:
//   [0 .. q_tot_v)                  : Q (sub_rank owns [sub_rank*q_my_v .. (sub_rank+1)*q_my_v))
//   [q_tot_v .. q_tot_v + g_tot_v)  : Gate (if has_gate: sub_rank owns [q_tot_v + sub_rank*q_my_v ..))
//   [kv_off_v .. kv_off_v + kv_v)   : K (all sub_ranks read)
//   [kv_off_v + kv_v .. group_v)    : V (all sub_ranks read)
// Specialized Qwen3.8 TP4/G2/HD256/Gate path:
//   sub_tp=2, d_local_v=416, q_my_v=192, kv_v=32 -> total out = 192+192+32+32 = 448 uint4 = 14 exact warps!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(448) gqa_unpack_qkvg_tp4g2_kernel(
    const uint4* __restrict__ gathered,  // [2, T, 416]
    uint4* __restrict__ q_out,           // [T, 192]
    uint4* __restrict__ g_out,           // [T, 192]
    uint4* __restrict__ k_out,           // [T, 32]
    uint4* __restrict__ v_out,           // [T, 32]
    int64_t T,
    int sub_rank) {                      // 0 or 1
  const int tid = threadIdx.x;           // 0..447 (14 warps)
  // Precompute logical source col & destination buffer ONCE outside token loop!
  int log_col;
  uint4* dst_base;
  int64_t dst_stride;
  int dst_col;

  if (tid < 192) {
    // Q: [sub_rank*192 .. sub_rank*192 + 192)
    log_col = sub_rank * 192 + tid;
    dst_base = q_out;
    dst_stride = 192;
    dst_col = tid;
  } else if (tid < 384) {
    // Gate: [384 + sub_rank*192 .. 384 + sub_rank*192 + 192)
    const int c = tid - 192;
    log_col = 384 + sub_rank * 192 + c;
    dst_base = g_out;
    dst_stride = 192;
    dst_col = c;
  } else if (tid < 416) {
    // K: [768 .. 800)
    const int c = tid - 384;
    log_col = 768 + c;
    dst_base = k_out;
    dst_stride = 32;
    dst_col = c;
  } else {
    // V: [800 .. 832)
    const int c = tid - 416;
    log_col = 800 + c;
    dst_base = v_out;
    dst_stride = 32;
    dst_col = c;
  }

  const int src_rank = (log_col >= 416) ? 1 : 0;
  const int src_col  = (log_col >= 416) ? (log_col - 416) : log_col;
  const uint4* src_rank_ptr = gathered + (int64_t)src_rank * T * 416 + src_col;

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    dst_base[t * dst_stride + dst_col] = __ldg(src_rank_ptr + t * 416);
  }
}

__global__ void __launch_bounds__(256) gqa_unpack_qkvg_generic_kernel(
    const uint4* __restrict__ gathered,
    uint4* __restrict__ q_out,
    uint4* __restrict__ g_out,
    uint4* __restrict__ k_out,
    uint4* __restrict__ v_out,
    int64_t T,
    int sub_tp,
    int sub_rank,
    int d_local_v,
    int q_my_v,
    int kv_v,
    int has_gate) {
  const int tid = threadIdx.x;
  const int q_tot_v = sub_tp * q_my_v;
  const int g_tot_v = has_gate ? q_tot_v : 0;
  const int kv_off_v = q_tot_v + g_tot_v;
  const int total_out_v = q_my_v + (has_gate ? q_my_v : 0) + 2 * kv_v;

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    for (int idx = tid; idx < total_out_v; idx += 256) {
      int log_col;
      uint4* dst;
      if (idx < q_my_v) {
        log_col = sub_rank * q_my_v + idx;
        dst = q_out + t * (int64_t)q_my_v + idx;
      } else if (has_gate && idx < 2 * q_my_v) {
        int c = idx - q_my_v;
        log_col = q_tot_v + sub_rank * q_my_v + c;
        dst = g_out + t * (int64_t)q_my_v + c;
      } else {
        int r = idx - (has_gate ? 2 * q_my_v : q_my_v);
        if (r < kv_v) {
          log_col = kv_off_v + r;
          dst = k_out + t * (int64_t)kv_v + r;
        } else {
          int c = r - kv_v;
          log_col = kv_off_v + kv_v + c;
          dst = v_out + t * (int64_t)kv_v + c;
        }
      }
      int src_r = log_col / d_local_v;
      int src_c = log_col - src_r * d_local_v;
      *dst = __ldg(gathered + ((int64_t)src_r * T + t) * (int64_t)d_local_v + src_c);
    }
  }
}

// -----------------------------------------------------------------------------
// Backward: contiguous (dq, dg, dk, dv) -> rs_buf [sub_tp, T, d_local_v] (zero-filling other rank's Q/Gate!)
// Specialized Qwen3.8 TP4/G2: 416 threads (13 exact warps), each thread writes 2 uint4s (rank 0 & rank 1)!
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(416) gqa_pack_dqkvg_tp4g2_kernel(
    const uint4* __restrict__ dq,
    const uint4* __restrict__ dg,
    const uint4* __restrict__ dk,
    const uint4* __restrict__ dv,
    uint4* __restrict__ rs_buf,   // [2, T, 416]
    int64_t T,
    int sub_rank) {               // 0 or 1
  const int tid = threadIdx.x;    // 0..415 (13 exact warps)
  // Thread tid handles:
  //   slot0: dst_rank=0, dst_col=tid -> log_col = tid        (0..415)
  //   slot1: dst_rank=1, dst_col=tid -> log_col = 416 + tid  (416..831)
  const int q_lo = sub_rank * 192;
  const int q_hi = q_lo + 192;
  const int g_lo = 384 + sub_rank * 192;
  const int g_hi = g_lo + 192;

  // Precompute source pointer + stride for slot0 (log0 = tid) and slot1 (log1 = 416 + tid) ONCE!
  const uint4* s0_base = nullptr;
  int64_t s0_stride = 0;
  int s0_col = 0;
  {
    const int log0 = tid;
    if (log0 >= q_lo && log0 < q_hi) {
      s0_base = dq; s0_stride = 192; s0_col = log0 - q_lo;
    } else if (log0 >= g_lo && log0 < g_hi) {
      s0_base = dg; s0_stride = 192; s0_col = log0 - g_lo;
    }
  }

  const uint4* s1_base = nullptr;
  int64_t s1_stride = 0;
  int s1_col = 0;
  {
    const int log1 = 416 + tid;
    if (log1 >= g_lo && log1 < g_hi) {
      s1_base = dg; s1_stride = 192; s1_col = log1 - g_lo;
    } else if (log1 >= 768 && log1 < 800) {
      s1_base = dk; s1_stride = 32; s1_col = log1 - 768;
    } else if (log1 >= 800 && log1 < 832) {
      s1_base = dv; s1_stride = 32; s1_col = log1 - 800;
    }
  }

  uint4* dst0_base = rs_buf + tid;
  uint4* dst1_base = rs_buf + T * 416 + tid;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    uint4 v0 = (s0_base != nullptr) ? __ldg(s0_base + t * s0_stride + s0_col) : z4;
    uint4 v1 = (s1_base != nullptr) ? __ldg(s1_base + t * s1_stride + s1_col) : z4;
    dst0_base[t * 416] = v0;
    dst1_base[t * 416] = v1;
  }
}

__global__ void __launch_bounds__(256) gqa_pack_dqkvg_generic_kernel(
    const uint4* __restrict__ dq,
    const uint4* __restrict__ dg,
    const uint4* __restrict__ dk,
    const uint4* __restrict__ dv,
    uint4* __restrict__ rs_buf,
    int64_t T,
    int sub_tp,
    int sub_rank,
    int d_local_v,
    int q_my_v,
    int kv_v,
    int has_gate) {
  const int tid = threadIdx.x;
  const int q_tot_v = sub_tp * q_my_v;
  const int g_tot_v = has_gate ? q_tot_v : 0;
  const int kv_off_v = q_tot_v + g_tot_v;
  const int group_v = sub_tp * d_local_v;
  const int q_lo = sub_rank * q_my_v;
  const int q_hi = q_lo + q_my_v;
  const int g_lo = q_tot_v + sub_rank * q_my_v;
  const int g_hi = g_lo + q_my_v;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

  for (int64_t t = (int64_t)blockIdx.x; t < T; t += (int64_t)gridDim.x) {
    for (int log_col = tid; log_col < group_v; log_col += 256) {
      uint4 val = z4;
      if (log_col >= q_lo && log_col < q_hi) {
        val = __ldg(dq + t * (int64_t)q_my_v + (log_col - q_lo));
      } else if (has_gate && log_col >= g_lo && log_col < g_hi) {
        val = __ldg(dg + t * (int64_t)q_my_v + (log_col - g_lo));
      } else if (log_col >= kv_off_v && log_col < kv_off_v + kv_v) {
        val = __ldg(dk + t * (int64_t)kv_v + (log_col - kv_off_v));
      } else if (log_col >= kv_off_v + kv_v && log_col < kv_off_v + 2 * kv_v) {
        val = __ldg(dv + t * (int64_t)kv_v + (log_col - kv_off_v - kv_v));
      }
      int dst_r = log_col / d_local_v;
      int dst_c = log_col - dst_r * d_local_v;
      rs_buf[((int64_t)dst_r * T + t) * (int64_t)d_local_v + dst_c] = val;
    }
  }
}

extern "C" {

int launch_gqa_unpack_qkvg_bf16(
    const void* gathered, void* q_out, void* g_out, void* k_out, void* v_out,
    int64_t T, int sub_tp, int sub_rank, int d_local, int q_my, int kv_dim, int has_gate,
    cudaStream_t stream) {
  if (T <= 0) return 0;
  if (sub_tp <= 0 || sub_rank < 0 || sub_rank >= sub_tp || d_local <= 0 || q_my <= 0 || kv_dim <= 0) return -2;
  if (has_gate && g_out == nullptr) return -2;
  if ((d_local & 7) != 0 || (q_my & 7) != 0 || (kv_dim & 7) != 0) return -2;
  if (((uintptr_t)gathered & 15) != 0 || ((uintptr_t)q_out & 15) != 0 ||
      (has_gate && ((uintptr_t)g_out & 15) != 0) ||
      ((uintptr_t)k_out & 15) != 0 || ((uintptr_t)v_out & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  if (sub_tp == 2 && d_local == 3328 && q_my == 1536 && kv_dim == 256 && has_gate == 1) {
    gqa_unpack_qkvg_tp4g2_kernel<<<blocks, 448, 0, stream>>>(
        (const uint4*)gathered, (uint4*)q_out, (uint4*)g_out, (uint4*)k_out, (uint4*)v_out, T, sub_rank);
  } else {
    gqa_unpack_qkvg_generic_kernel<<<blocks, 256, 0, stream>>>(
        (const uint4*)gathered, (uint4*)q_out, (uint4*)g_out, (uint4*)k_out, (uint4*)v_out,
        T, sub_tp, sub_rank, d_local >> 3, q_my >> 3, kv_dim >> 3, has_gate);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

int launch_gqa_pack_dqkvg_bf16(
    const void* dq, const void* dg, const void* dk, const void* dv, void* rs_buf,
    int64_t T, int sub_tp, int sub_rank, int d_local, int q_my, int kv_dim, int has_gate,
    cudaStream_t stream) {
  if (T <= 0) return 0;
  if (sub_tp <= 0 || sub_rank < 0 || sub_rank >= sub_tp || d_local <= 0 || q_my <= 0 || kv_dim <= 0) return -2;
  if (has_gate && dg == nullptr) return -2;
  if ((d_local & 7) != 0 || (q_my & 7) != 0 || (kv_dim & 7) != 0) return -2;
  if (((uintptr_t)dq & 15) != 0 || (has_gate && ((uintptr_t)dg & 15) != 0) ||
      ((uintptr_t)dk & 15) != 0 || ((uintptr_t)dv & 15) != 0 || ((uintptr_t)rs_buf & 15) != 0) return -3;
  int blocks = (T < 1184) ? (int)T : 1184;
  if (sub_tp == 2 && d_local == 3328 && q_my == 1536 && kv_dim == 256 && has_gate == 1) {
    gqa_pack_dqkvg_tp4g2_kernel<<<blocks, 416, 0, stream>>>(
        (const uint4*)dq, (const uint4*)dg, (const uint4*)dk, (const uint4*)dv, (uint4*)rs_buf, T, sub_rank);
  } else {
    gqa_pack_dqkvg_generic_kernel<<<blocks, 256, 0, stream>>>(
        (const uint4*)dq, (const uint4*)dg, (const uint4*)dk, (const uint4*)dv, (uint4*)rs_buf,
        T, sub_tp, sub_rank, d_local >> 3, q_my >> 3, kv_dim >> 3, has_gate);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
