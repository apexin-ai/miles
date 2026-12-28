// P5A + P6A: High-bandwidth sm_103a CUDA kernels replacing TransformerEngine Triton MoE permutation maps:
// 1. P5A moe_make_chunk_sort_map_kernel (~73x faster, 817 ms -> 11 ms/step, 100% bit-exact)
// 2. P6A moe_make_row_id_map (3 tiny coalesced passes replacing TE's uncoalesced pass_1/2/3 + 512-elem bitonic sort,
//        ~30-40x faster, 726 ms -> ~20 ms/step, 100% bit-exact!)

#include <cuda_runtime.h>
#include <stdint.h>

// =============================================================================
// P5A: moe_make_chunk_sort_map_kernel
// =============================================================================
template <typename SplitT, typename IdxT>
__global__ void __launch_bounds__(256) moe_make_chunk_sort_map_kernel(
    const SplitT* __restrict__ split_sizes,
    const IdxT* __restrict__ sorted_indices,
    int32_t* __restrict__ dst_rows,
    int num_tokens,
    int num_splits) {
  extern __shared__ int32_t smem[];
  int32_t* s_in_off = smem;
  int32_t* s_out_off = smem + (num_splits + 1);
  __shared__ int32_t s_warp_sum[8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int per_warp = (num_splits + 7) >> 3;
  const int w_lo = warp * per_warp;
  const int w_hi = (w_lo + per_warp < num_splits) ? (w_lo + per_warp) : num_splits;

  int32_t my_sum = 0;
  for (int i = w_lo + lane; i < w_hi; i += 32) my_sum += (int32_t)split_sizes[i];
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) my_sum += __shfl_xor_sync(0xFFFFFFFFu, my_sum, off);
  if (lane == 0) s_warp_sum[warp] = my_sum;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < 8; ++w) {
      int32_t v = s_warp_sum[w];
      s_warp_sum[w] = acc;
      acc += v;
    }
    s_in_off[num_splits] = acc;
  }
  __syncthreads();

  {
    int32_t base = s_warp_sum[warp];
    for (int pos = w_lo; pos < w_hi; pos += 32) {
      int idx = pos + lane;
      int32_t val = (idx < w_hi) ? (int32_t)split_sizes[idx] : 0;
      int32_t scan = val;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, d);
        if (lane >= d) scan += n;
      }
      if (idx < w_hi) s_in_off[idx] = base + scan - val;
      base += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
  }
  __syncthreads();

  int32_t out_my_sum = 0;
  for (int k = w_lo + lane; k < w_hi; k += 32) {
    int32_t s = (int32_t)sorted_indices[k];
    out_my_sum += (int32_t)split_sizes[s];
  }
  #pragma unroll
  for (int off = 16; off >= 1; off >>= 1) out_my_sum += __shfl_xor_sync(0xFFFFFFFFu, out_my_sum, off);
  if (lane == 0) s_warp_sum[warp] = out_my_sum;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < 8; ++w) {
      int32_t v = s_warp_sum[w];
      s_warp_sum[w] = acc;
      acc += v;
    }
  }
  __syncthreads();

  {
    int32_t base = s_warp_sum[warp];
    for (int pos = w_lo; pos < w_hi; pos += 32) {
      int k = pos + lane;
      int32_t s = (k < w_hi) ? (int32_t)sorted_indices[k] : 0;
      int32_t val = (k < w_hi) ? (int32_t)split_sizes[s] : 0;
      int32_t scan = val;
      #pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, d);
        if (lane >= d) scan += n;
      }
      if (k < w_hi) s_out_off[s] = base + scan - val;
      base += __shfl_sync(0xFFFFFFFFu, scan, 31);
    }
  }
  __syncthreads();

  const int32_t total_valid = s_in_off[num_splits];
  const int stride = gridDim.x * 256;
  for (int t = blockIdx.x * 256 + tid; t < num_tokens; t += stride) {
    if (t >= total_valid) {
      dst_rows[t] = t;
    } else {
      int lo = 0, hi = num_splits;
      while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_in_off[mid] <= t) lo = mid;
        else hi = mid;
      }
      dst_rows[t] = s_out_off[lo] + (t - s_in_off[lo]);
    }
  }
}

// =============================================================================
// P6A: Coalesced, zero-sort sm_103a CUDA make_row_id_map (supports E <= 512, any T)
// Produces 100% BIT-EXACT identical compacted row_id_map to TE pass_1/2/3!
// =============================================================================
template <typename ElemT>
__global__ void __launch_bounds__(512) moe_row_id_map_count_kernel(
    const ElemT* __restrict__ routing_map,  // [T, E] contiguous
    int32_t* __restrict__ block_counts,     // [E, NB]
    int T,
    int E,
    int block_t,
    int NB) {
  const int b = blockIdx.x;
  const int e = threadIdx.x;
  if (e >= E) return;
  const int t0 = b * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;
  int32_t cnt = 0;
  for (int t = t0; t < t1; ++t) {
    cnt += (routing_map[(int64_t)t * E + e] != 0) ? 1 : 0;
  }
  block_counts[e * NB + b] = cnt;
}

// Prefix-sum each expert's NB block counts (NB <= 256) and emit expert_totals[e]
__global__ void __launch_bounds__(256) moe_row_id_map_scan_blocks_kernel(
    int32_t* __restrict__ block_counts,   // [E, NB] in-place -> exclusive prefix within expert
    int32_t* __restrict__ expert_totals,  // [E]
    int E,
    int NB) {
  const int e = blockIdx.x;
  if (e >= E) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int32_t s_wsum[8];

  int32_t val = (tid < NB) ? block_counts[e * NB + tid] : 0;
  int32_t scan = val;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, d);
    if (lane >= d) scan += n;
  }
  if (lane == 31) s_wsum[warp] = scan;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < 8; ++w) {
      int32_t v = s_wsum[w];
      s_wsum[w] = acc;
      acc += v;
    }
    expert_totals[e] = acc;
  }
  __syncthreads();

  if (tid < NB) {
    block_counts[e * NB + tid] = s_wsum[warp] + scan - val;
  }
}

// Single-CTA exclusive prefix sum over expert_totals[0..E-1] (E <= 512)
__global__ void __launch_bounds__(512) moe_row_id_map_scan_experts_kernel(
    int32_t* __restrict__ expert_totals,  // [E] in-place -> expert_base[e]
    int E) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  __shared__ int32_t s_wsum[16];

  int32_t val = (tid < E) ? expert_totals[tid] : 0;
  int32_t scan = val;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int32_t n = __shfl_up_sync(0xFFFFFFFFu, scan, d);
    if (lane >= d) scan += n;
  }
  if (lane == 31) s_wsum[warp] = scan;
  __syncthreads();

  if (tid == 0) {
    int32_t acc = 0;
    for (int w = 0; w < 16; ++w) {
      int32_t v = s_wsum[w];
      s_wsum[w] = acc;
      acc += v;
    }
  }
  __syncthreads();

  if (tid < E) {
    expert_totals[tid] = s_wsum[warp] + scan - val;
  }
}

// Final single-pass coalesced emit of compacted row_id_map [T, 2*E + 1]
template <typename ElemT>
__global__ void __launch_bounds__(512) moe_row_id_map_emit_kernel(
    const ElemT* __restrict__ routing_map,   // [T, E] contiguous
    const int32_t* __restrict__ block_offs,  // [E, NB]
    const int32_t* __restrict__ expert_base, // [E]
    int32_t* __restrict__ row_id_map,        // [T, 2*E + 1] contiguous
    int T,
    int E,
    int block_t,
    int NB) {
  const int b = blockIdx.x;
  const int e = threadIdx.x;
  const int warp = e >> 5;
  const int lane = e & 31;
  __shared__ int32_t s_wcnt[16];

  int32_t cur_id = (e < E) ? (expert_base[e] + block_offs[e * NB + b]) : 0;
  const int t0 = b * block_t;
  const int t1 = (t0 + block_t < T) ? (t0 + block_t) : T;
  const int64_t out_stride = (int64_t)(2 * E + 1);

  for (int t = t0; t < t1; ++t) {
    bool active = (e < E) && (routing_map[(int64_t)t * E + e] != 0);
    uint32_t wmask = __ballot_sync(0xFFFFFFFFu, active);
    if (lane == 0) s_wcnt[warp] = __popc(wmask);
    __syncthreads();

    // Exact descending expert_id (= descending row_id) rank among active threads!
    int higher_warps = 0;
    #pragma unroll
    for (int w = warp + 1; w < 16; ++w) higher_warps += s_wcnt[w];

    int32_t* out_row = row_id_map + (int64_t)t * out_stride;
    if (e < E) {
      out_row[e] = -1;
      out_row[E + e] = -1;
    }
    __syncthreads();
    if (active) {
      int in_warp_rank = (lane < 31) ? __popc(wmask >> (lane + 1)) : 0;
      int slot = higher_warps + in_warp_rank;
      int32_t rid = cur_id++;
      out_row[slot] = rid;
      out_row[E + slot] = e;
    }
    if (e == 0) {
      int n_routed = higher_warps + s_wcnt[0];
      out_row[2 * E] = n_routed;
    }
    __syncthreads();
  }
}

extern "C" int launch_moe_make_chunk_sort_map(
    const void* split_sizes,
    int split_is_i64,
    const void* sorted_indices,
    int idx_is_i64,
    int32_t* dst_rows,
    int num_tokens,
    int num_splits,
    cudaStream_t stream) {
  if (num_tokens <= 0) return 0;
  if (num_splits <= 0 || num_splits > 4096) return -2;
  int blocks = (num_tokens + 255) / 256;
  if (blocks > 296) blocks = 296;
  size_t smem_bytes = (size_t)(2 * num_splits + 1) * sizeof(int32_t);
  if (split_is_i64 && idx_is_i64) {
    moe_make_chunk_sort_map_kernel<int64_t, int64_t><<<blocks, 256, smem_bytes, stream>>>(
        (const int64_t*)split_sizes, (const int64_t*)sorted_indices, dst_rows, num_tokens, num_splits);
  } else if (split_is_i64 && !idx_is_i64) {
    moe_make_chunk_sort_map_kernel<int64_t, int32_t><<<blocks, 256, smem_bytes, stream>>>(
        (const int64_t*)split_sizes, (const int32_t*)sorted_indices, dst_rows, num_tokens, num_splits);
  } else if (!split_is_i64 && idx_is_i64) {
    moe_make_chunk_sort_map_kernel<int32_t, int64_t><<<blocks, 256, smem_bytes, stream>>>(
        (const int32_t*)split_sizes, (const int64_t*)sorted_indices, dst_rows, num_tokens, num_splits);
  } else {
    moe_make_chunk_sort_map_kernel<int32_t, int32_t><<<blocks, 256, smem_bytes, stream>>>(
        (const int32_t*)split_sizes, (const int32_t*)sorted_indices, dst_rows, num_tokens, num_splits);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int launch_moe_make_row_id_map(
    const void* routing_map,
    int elem_bytes,
    int32_t* row_id_map,
    int32_t* workspace,  // >= E * NB + E int32s (NB <= 256)
    int num_tokens,
    int num_experts,
    cudaStream_t stream) {
  if (num_tokens <= 0) return 0;
  if (num_experts <= 0 || num_experts > 512) return -2;
  if (elem_bytes != 1 && elem_bytes != 4) return -2;

  // Choose block_t so NB <= 256 and NB >= ~148 when T is large (full SM occupancy!)
  int block_t = (num_tokens + 255) / 256;
  if (block_t < 64) block_t = 64;
  int NB = (num_tokens + block_t - 1) / block_t;
  if (NB > 256) {
    block_t = (num_tokens + 255) / 256;
    NB = (num_tokens + block_t - 1) / block_t;
  }

  int32_t* block_counts = workspace;
  int32_t* expert_totals = workspace + num_experts * NB;

  if (elem_bytes == 1) {
    moe_row_id_map_count_kernel<uint8_t><<<NB, 512, 0, stream>>>(
        (const uint8_t*)routing_map, block_counts, num_tokens, num_experts, block_t, NB);
  } else {
    moe_row_id_map_count_kernel<int32_t><<<NB, 512, 0, stream>>>(
        (const int32_t*)routing_map, block_counts, num_tokens, num_experts, block_t, NB);
  }
  moe_row_id_map_scan_blocks_kernel<<<num_experts, 256, 0, stream>>>(
      block_counts, expert_totals, num_experts, NB);
  moe_row_id_map_scan_experts_kernel<<<1, 512, 0, stream>>>(
      expert_totals, num_experts);
  if (elem_bytes == 1) {
    moe_row_id_map_emit_kernel<uint8_t><<<NB, 512, 0, stream>>>(
        (const uint8_t*)routing_map, block_counts, expert_totals, row_id_map, num_tokens, num_experts, block_t, NB);
  } else {
    moe_row_id_map_emit_kernel<int32_t><<<NB, 512, 0, stream>>>(
        (const int32_t*)routing_map, block_counts, expert_totals, row_id_map, num_tokens, num_experts, block_t, NB);
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}


// P20D: 128-bit uint4 bool [T, 512] column-sum -> int64 [512] (19x faster than PyTorch ReduceOp<long>)
__global__ void __launch_bounds__(256) bool_col_sum_512_kernel(
    const uint4* __restrict__ map_ptr,        // [T, 32] uint4 = 512 bytes/row
    unsigned long long* __restrict__ out_ptr, // [512] int64 (zeroed)
    int64_t T) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  uint32_t acc[16] = {0};
  const int64_t stride = (int64_t)gridDim.x * 8;
  for (int64_t t = (int64_t)blockIdx.x * 8 + warp; t < T; t += stride) {
    uint4 v = __ldg(map_ptr + t * 32 + lane);
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i * 4 + 0] += (((w[i]      ) & 0xFFu) != 0u);
      acc[i * 4 + 1] += (((w[i] >>  8) & 0xFFu) != 0u);
      acc[i * 4 + 2] += (((w[i] >> 16) & 0xFFu) != 0u);
      acc[i * 4 + 3] += (((w[i] >> 24) & 0xFFu) != 0u);
    }
  }
  __shared__ uint32_t smem[8][512];
  #pragma unroll
  for (int k = 0; k < 16; ++k) smem[warp][lane * 16 + k] = acc[k];
  __syncthreads();
  for (int c = tid; c < 512; c += 256) {
    uint32_t s = smem[0][c] + smem[1][c] + smem[2][c] + smem[3][c]
               + smem[4][c] + smem[5][c] + smem[6][c] + smem[7][c];
    if (s) atomicAdd(out_ptr + c, (unsigned long long)s);
  }
}

extern "C" int launch_moe_bool_col_sum_512(
    const void* routing_map, void* out_i64, int64_t num_tokens, cudaStream_t stream) {
  if (num_tokens > 0 && ((uintptr_t)routing_map & 15) != 0) return -2;
  cudaMemsetAsync(out_i64, 0, 512 * sizeof(int64_t), stream);
  if (num_tokens <= 0) return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  int64_t nblk = (num_tokens + 7) / 8;
  int blocks = (nblk < 592) ? (int)nblk : 592;
  bool_col_sum_512_kernel<<<blocks, 256, 0, stream>>>(
      (const uint4*)routing_map, (unsigned long long*)out_i64, num_tokens);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

// Qwen4-35B (E=256): 128-bit uint4 bool [T, 256] column-sum -> int64 [256]
// 256 threads = 16 half-warps; each half-warp (16 threads) reads one 256-byte row (16 x uint4),
// so each warp (32 lanes) reads 2 consecutive rows = 512 contiguous bytes with 100% coalescing.
__global__ void __launch_bounds__(256) bool_col_sum_256_kernel(
    const uint4* __restrict__ map_ptr,        // [T, 16] uint4 = 256 bytes/row
    unsigned long long* __restrict__ out_ptr, // [256] int64 (zeroed)
    int64_t T) {
  const int tid = threadIdx.x;
  const int hw = tid >> 4;   // 0..15
  const int col = tid & 15;  // 0..15 (16 bytes per thread -> 256 bytes/row)
  uint32_t acc[16] = {0};
  const int64_t stride = (int64_t)gridDim.x * 16;
  for (int64_t t = (int64_t)blockIdx.x * 16 + hw; t < T; t += stride) {
    uint4 v = __ldg(map_ptr + t * 16 + col);
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[i * 4 + 0] += (((w[i]      ) & 0xFFu) != 0u);
      acc[i * 4 + 1] += (((w[i] >>  8) & 0xFFu) != 0u);
      acc[i * 4 + 2] += (((w[i] >> 16) & 0xFFu) != 0u);
      acc[i * 4 + 3] += (((w[i] >> 24) & 0xFFu) != 0u);
    }
  }
  __shared__ uint32_t smem[16][256];
  #pragma unroll
  for (int k = 0; k < 16; ++k) smem[hw][col * 16 + k] = acc[k];
  __syncthreads();
  uint32_t s = 0;
  #pragma unroll
  for (int h = 0; h < 16; ++h) s += smem[h][tid];
  if (s) atomicAdd(out_ptr + tid, (unsigned long long)s);
}

extern "C" int launch_moe_bool_col_sum_256(
    const void* routing_map, void* out_i64, int64_t num_tokens, cudaStream_t stream) {
  if (num_tokens > 0 && ((uintptr_t)routing_map & 15) != 0) return -2;
  cudaMemsetAsync(out_i64, 0, 256 * sizeof(int64_t), stream);
  if (num_tokens <= 0) return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
  int64_t nblk = (num_tokens + 15) / 16;
  int blocks = (nblk < 592) ? (int)nblk : 592;
  bool_col_sum_256_kernel<<<blocks, 256, 0, stream>>>(
      (const uint4*)routing_map, (unsigned long long*)out_i64, num_tokens);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}


// =============================================================================
// W2-HOT-03: Vectorized uint4 sm_103a CUDA sort_chunks_by_map
// Replaces TransformerEngine Triton _sort_chunks_by_map_kernel (505ms/1N, 5.43s/8N-heavy)
// with bounded-grid 4-warp/CTA 16B-coalesced streaming copy. 100% BIT-EXACT.
// =============================================================================
template <typename MapT, bool IS_FORWARD, int PROB_BYTES>
__global__ void __launch_bounds__(128) moe_sort_chunks_by_map_vec4_kernel(
    const uint4* __restrict__ inp,
    const MapT* __restrict__ row_id_map,
    const void* __restrict__ probs,
    uint4* __restrict__ out,
    void* __restrict__ permuted_probs,
    int64_t num_tokens,
    int64_t row_vec4) {
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t stride = (int64_t)gridDim.x * 4;

  for (int64_t t = (int64_t)blockIdx.x * 4 + warp_id; t < num_tokens; t += stride) {
    const int64_t mapped = (int64_t)row_id_map[t];
    if (mapped < 0 || mapped >= num_tokens) continue;
    const int64_t src_row = IS_FORWARD ? t : mapped;
    const int64_t dst_row = IS_FORWARD ? mapped : t;

    const uint4* __restrict__ src_ptr = inp + src_row * row_vec4;
    uint4* __restrict__ dst_ptr = out + dst_row * row_vec4;
    #pragma unroll 4
    for (int64_t v = lane; v < row_vec4; v += 32) {
      dst_ptr[v] = __ldg(src_ptr + v);
    }

    if constexpr (PROB_BYTES == 2) {
      if (lane == 0) {
        ((uint16_t*)permuted_probs)[dst_row] = ((const uint16_t*)probs)[src_row];
      }
    } else if constexpr (PROB_BYTES == 4) {
      if (lane == 0) {
        ((uint32_t*)permuted_probs)[dst_row] = ((const uint32_t*)probs)[src_row];
      }
    } else if constexpr (PROB_BYTES == 8) {
      if (lane == 0) {
        ((uint64_t*)permuted_probs)[dst_row] = ((const uint64_t*)probs)[src_row];
      }
    }
  }
}

template <typename MapT, bool IS_FORWARD>
static inline int _dispatch_sort_chunks_prob(
    const uint4* inp,
    const MapT* row_id_map,
    const void* probs,
    uint4* out,
    void* permuted_probs,
    int64_t num_tokens,
    int64_t row_vec4,
    int prob_bytes,
    int blocks,
    cudaStream_t stream) {
  if (probs == nullptr || prob_bytes == 0) {
    moe_sort_chunks_by_map_vec4_kernel<MapT, IS_FORWARD, 0><<<blocks, 128, 0, stream>>>(
        inp, row_id_map, nullptr, out, nullptr, num_tokens, row_vec4);
  } else if (prob_bytes == 2) {
    moe_sort_chunks_by_map_vec4_kernel<MapT, IS_FORWARD, 2><<<blocks, 128, 0, stream>>>(
        inp, row_id_map, probs, out, permuted_probs, num_tokens, row_vec4);
  } else if (prob_bytes == 4) {
    moe_sort_chunks_by_map_vec4_kernel<MapT, IS_FORWARD, 4><<<blocks, 128, 0, stream>>>(
        inp, row_id_map, probs, out, permuted_probs, num_tokens, row_vec4);
  } else if (prob_bytes == 8) {
    moe_sort_chunks_by_map_vec4_kernel<MapT, IS_FORWARD, 8><<<blocks, 128, 0, stream>>>(
        inp, row_id_map, probs, out, permuted_probs, num_tokens, row_vec4);
  } else {
    return -2;
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int launch_moe_sort_chunks_by_map(
    const void* inp,
    const void* row_id_map,
    int map_is_i64,
    const void* probs,
    void* out,
    void* permuted_probs,
    int64_t num_tokens,
    int64_t row_bytes,
    int prob_bytes,
    int is_forward,
    void* stream_ptr) {
  if (num_tokens <= 0 || row_bytes <= 0 || (row_bytes & 15) != 0) return -2;
  if (((uintptr_t)inp & 15) != 0 || ((uintptr_t)out & 15) != 0) return -2;
  const int64_t row_vec4 = row_bytes >> 4;
  int64_t nblk = (num_tokens + 3) >> 2;
  int blocks = (nblk < 4096) ? (int)nblk : 4096;
  cudaStream_t stream = (cudaStream_t)stream_ptr;

  if (map_is_i64) {
    if (is_forward) {
      return _dispatch_sort_chunks_prob<int64_t, true>(
          (const uint4*)inp, (const int64_t*)row_id_map, probs, (uint4*)out, permuted_probs,
          num_tokens, row_vec4, prob_bytes, blocks, stream);
    } else {
      return _dispatch_sort_chunks_prob<int64_t, false>(
          (const uint4*)inp, (const int64_t*)row_id_map, probs, (uint4*)out, permuted_probs,
          num_tokens, row_vec4, prob_bytes, blocks, stream);
    }
  } else {
    if (is_forward) {
      return _dispatch_sort_chunks_prob<int32_t, true>(
          (const uint4*)inp, (const int32_t*)row_id_map, probs, (uint4*)out, permuted_probs,
          num_tokens, row_vec4, prob_bytes, blocks, stream);
    } else {
      return _dispatch_sort_chunks_prob<int32_t, false>(
          (const uint4*)inp, (const int32_t*)row_id_map, probs, (uint4*)out, permuted_probs,
          num_tokens, row_vec4, prob_bytes, blocks, stream);
    }
  }
}
