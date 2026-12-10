// Causal-aware, zero-host-sync, 100%-exact-set FP32 Top-K block selector for QSA Indexer
// Replaces PyTorch mbtopk (7+ kernels) + tied scan + bool(tied.any()) host sync + 2x sort + where.
// Exact tie rule: higher score, then lower block index (100% identical selected block set to select_topk_blocks).
// Skips all -inf causal upper triangle columns by scanning ONLY [max(0, row_lo[r]-col_lo), min(width, row_hi[r]-col_lo)).

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ uint32_t f32_to_ordered(float x) {
  // Canonicalize all NaNs (+NaN and -NaN) to highest key matching torch.topk semantics
  if (isnan(x)) return 0xFFFFFFFFu;
  uint32_t b = __float_as_uint(x);
  // Canonicalize -0.0f to +0.0f so ties between -0.0f and +0.0f match IEEE 754 / PyTorch
  if (b == 0x80000000u) b = 0u;
  uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return b ^ mask;
}

// 1 CTA (256 threads = 8 warps) per query row.
// Uses early-exit 3-pass (11 + 11 + 10 = 32 bit) radix-select over SMEM 2048-bin histogram (8 KB SMEM).
// Typical rows early-exit after pass 1 (22 bits) when rem == cnt (including cnt == 1).
__global__ void __launch_bounds__(256) qsa_select_topk_blocks_kernel(
    const float* __restrict__ logits,   // [rows, width] contiguous FP32
    const int64_t* __restrict__ row_lo, // [rows] contiguous int64 absolute block lo
    const int64_t* __restrict__ row_hi, // [rows] contiguous int64 absolute block hi
    int64_t col_lo,
    int rows,
    int width,
    int K,                              // block_topk (e.g. 512)
    int32_t* __restrict__ out_idx) {    // [rows, K] int32 absolute block ids (-1 where unused)
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;

  int64_t rlo = row_lo[r] - col_lo;
  int64_t rhi = row_hi[r] - col_lo;
  if (rlo < 0) rlo = 0;
  if (rlo > width) rlo = width;
  if (rhi < 0) rhi = 0;
  if (rhi > width) rhi = width;
  const int c_lo = (int)rlo;
  const int c_hi = (int)rhi;
  const int n_valid = (c_hi > c_lo) ? (c_hi - c_lo) : 0;

  int32_t* dst = out_idx + (size_t)r * (size_t)K;

  // Fast path 1: n_valid <= K -> every valid block is selected! Zero reads of logits!
  if (n_valid <= K) {
    for (int j = tid; j < K; j += 256) {
      dst[j] = (j < n_valid) ? (int32_t)(col_lo + c_lo + j) : -1;
    }
    return;
  }

  // Fast path 2: n_valid > K -> exact early-exit 3-stage (11+11+10 bit) radix select over [c_lo, c_hi)
  __shared__ uint32_t s_hist[2048];
  __shared__ uint32_t s_warp_tot[8];
  __shared__ uint32_t s_prefix_val;
  __shared__ uint32_t s_rem_k;
  __shared__ uint32_t s_out_cnt;
  __shared__ uint32_t s_eq_needed;
  __shared__ uint32_t s_eq_taken;
  __shared__ int s_done;
  __shared__ int s_use_ge;

  const float* row_ptr = logits + (size_t)r * (size_t)width;

  if (tid == 0) {
    s_prefix_val = 0u;
    s_rem_k = (uint32_t)K;
    s_out_cnt = 0u;
    s_eq_needed = 0u;
    s_eq_taken = 0u;
    s_done = 0;
    s_use_ge = 0;
  }
  __syncthreads();

  const int shifts[3] = {21, 10, 0};
  const int nbins[3]  = {2048, 2048, 1024};
  const uint32_t masks[3] = {0x00000000u, 0xFFE00000u, 0xFFFFFC00u};

  #pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    if (s_done) break;
    const int nb = nbins[pass];
    const int sh = shifts[pass];
    const uint32_t pmask = masks[pass];
    const uint32_t pval = s_prefix_val;
    const uint32_t bin_mask = (uint32_t)(nb - 1);

    for (int b = tid; b < nb; b += 256) s_hist[b] = 0u;
    __syncthreads();

    if (pass == 0) {
      // Pass 0: pmask == 0, every valid column contributes unconditionally
      for (int c = c_lo + tid; c < c_hi; c += 256) {
        uint32_t key = f32_to_ordered(row_ptr[c]);
        uint32_t bin = key >> 21;
        atomicAdd(&s_hist[bin], 1u);
      }
    } else {
      for (int c = c_lo + tid; c < c_hi; c += 256) {
        uint32_t key = f32_to_ordered(row_ptr[c]);
        if ((key & pmask) == pval) {
          uint32_t bin = (key >> sh) & bin_mask;
          atomicAdd(&s_hist[bin], 1u);
        }
      }
    }
    __syncthreads();

    // 8 warps each sum nb/8 bins from high to low
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bins_per_warp = nb >> 3;
    const int w_hi = nb - 1 - warp * bins_per_warp;
    const int w_lo = w_hi - bins_per_warp + 1;
    uint32_t local_sum = 0u;
    for (int b = w_hi - lane; b >= w_lo; b -= 32) {
      local_sum += s_hist[b];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }
    if (lane == 0) s_warp_tot[warp] = local_sum;
    __syncthreads();

    if (tid == 0) {
      uint32_t rem = s_rem_k;
      int target_w = 7;
      for (int w = 0; w < 8; ++w) {
        if (rem <= s_warp_tot[w]) {
          target_w = w;
          break;
        }
        rem -= s_warp_tot[w];
      }
      int hi_b = nb - 1 - target_w * bins_per_warp;
      int lo_b = hi_b - bins_per_warp + 1;
      int b_star = lo_b;
      uint32_t cnt_star = 0u;
      for (int b = hi_b; b >= lo_b; --b) {
        uint32_t cnt = s_hist[b];
        if (rem <= cnt) {
          b_star = b;
          cnt_star = cnt;
          break;
        }
        rem -= cnt;
      }
      uint32_t next_prefix = pval | ((uint32_t)b_star << sh);
      s_prefix_val = next_prefix;
      s_rem_k = rem;
      if (rem == cnt_star) {
        // Exact boundary: EVERY element in bucket b_star (key >= next_prefix) is selected, 0 ties!
        s_done = 1;
        s_use_ge = 1;
        s_eq_needed = 0u;
      } else if (pass == 2) {
        // Exact 32-bit tie at next_prefix: pick all > next_prefix + first `rem` == next_prefix
        s_done = 1;
        s_use_ge = 0;
        s_eq_needed = rem;
        s_eq_taken = 0u;
      }
    }
    __syncthreads();
  }

  const uint32_t kth_key = s_prefix_val;

  if (s_use_ge) {
    // Zero-tie fast collect pass: zero barriers!
    for (int c = c_lo + tid; c < c_hi; c += 256) {
      float v = row_ptr[c];
      if (f32_to_ordered(v) >= kth_key) {
        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
        if ((int)pos < K) dst[pos] = (v == -INFINITY) ? -1 : (int32_t)(col_lo + c);
      }
    }
    return;
  }

  // Exact tie-breaking collect pass:
  // 1) All elements with key > kth_key are guaranteed selected (unordered atomic emit).
  // 2) For elements with key == kth_key, pick the FIRST `eq_needed` indices in ascending column order.
  const uint32_t eq_needed = s_eq_needed;
  for (int base = c_lo; base < c_hi; base += 256) {
    int c = base + tid;
    bool in_rng = (c < c_hi);
    uint32_t key = in_rng ? f32_to_ordered(row_ptr[c]) : 0u;
    bool is_gt = in_rng && (key > kth_key);
    bool is_eq = in_rng && (key == kth_key);

    if (is_gt) {
      uint32_t pos = atomicAdd(&s_out_cnt, 1u);
      if ((int)pos < K) dst[pos] = (row_ptr[c] == -INFINITY) ? -1 : (int32_t)(col_lo + c);
    }

    if (s_eq_taken < eq_needed) {
      if (__syncthreads_or(is_eq)) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) s_warp_tot[warp] = (uint32_t)__popc(wmask);
        __syncthreads();
        uint32_t prev_warps = 0u;
        for (int w = 0; w < warp; ++w) prev_warps += s_warp_tot[w];
        uint32_t chunk_tot = prev_warps;
        for (int w = warp; w < 8; ++w) chunk_tot += s_warp_tot[w];
        uint32_t taken_before = s_eq_taken;
        if (is_eq) {
          uint32_t in_warp_rank = (uint32_t)__popc(wmask & ((1u << lane) - 1u));
          uint32_t my_eq_rank = taken_before + prev_warps + in_warp_rank;
          if (my_eq_rank < eq_needed) {
            uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if ((int)pos < K) dst[pos] = (row_ptr[c] == -INFINITY) ? -1 : (int32_t)(col_lo + c);
          }
        }
        __syncthreads();
        if (tid == 0) s_eq_taken = taken_before + chunk_tot;
        __syncthreads();
      }
    }
  }
}

extern "C" int launch_qsa_select_topk_blocks(
    const float* logits,
    const int64_t* row_lo,
    const int64_t* row_hi,
    int64_t col_lo,
    int rows,
    int width,
    int K,
    int32_t* out_idx,
    cudaStream_t stream) {
  if (rows <= 0 || K <= 0) return 0;
  qsa_select_topk_blocks_kernel<<<rows, 256, 0, stream>>>(
      logits, row_lo, row_hi, col_lo, rows, width, K, out_idx);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}
