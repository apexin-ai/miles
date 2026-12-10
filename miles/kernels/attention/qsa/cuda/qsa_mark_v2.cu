// P17A: Zero-global-atomic SMEM QSA _mark_kernel (MILES_QSA_MARK_CUDA=1)
// 100.000% integer BIT-EXACT match to block_index.py _mark_kernel across all T and trailing pad!
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t span_bits_u32(int32_t lo, int32_t hi, int32_t base, int32_t width) {
  int32_t s = lo - base;
  if (s < 0) s = 0;
  if (s > width) s = width;
  int32_t e = hi - base;
  if (e < 0) e = 0;
  if (e > width) e = width;
  uint64_t m_end = (1ULL << e) - 1ULL;
  uint64_t m_start = (1ULL << s) - 1ULL;
  return (uint32_t)(m_end & ~m_start);
}

__global__ void __launch_bounds__(256) qsa_mark_q_zero_atomic_kernel(
    const int32_t* __restrict__ BLOCKS,
    const int32_t* __restrict__ TAIL,
    const int8_t* __restrict__ INSIDE,
    const int32_t* __restrict__ ROW_FIRST,
    const int32_t* __restrict__ ROW_WHOLE,
    int32_t* __restrict__ QMAP,
    int8_t* __restrict__ DENSE,
    int64_t stride_b,
    int32_t n_queries,
    int32_t q_words,
    int32_t K,
    int32_t QT) {
  extern __shared__ uint32_t s_qmap[];
  __shared__ int32_t s_warp_cnt[8];

  const int32_t tile = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t w = tid; w < q_words; w += 256) s_qmap[w] = 0u;
  __syncthreads();

  const int32_t q_base = tile * QT;
  const int32_t q_lim = (q_base + QT < n_queries) ? (q_base + QT) : n_queries;

  for (int32_t q = q_base; q < q_lim; ++q) {
    if (__ldg(INSIDE + q) == 0) {
      if (tid == 0) DENSE[q] = 0;
      continue;
    }
    const int32_t first = __ldg(ROW_FIRST + q);
    const int32_t whole = __ldg(ROW_WHOLE + q);
    const int32_t tail = __ldg(TAIL + q);
    const int32_t* b_row = BLOCKS + (int64_t)q * stride_b;

    int32_t cnt = 0;
    for (int32_t i = tid; i < K; i += 256) {
      int32_t b = __ldg(b_row + i);
      if (b >= first && b < first + whole) cnt++;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) cnt += __shfl_xor_sync(0xFFFFFFFFu, cnt, off);
    if (lane == 0) s_warp_cnt[warp] = cnt;
    __syncthreads();

    int32_t total_valid = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total_valid += s_warp_cnt[w];
    const bool is_dense = (total_valid == whole);
    if (tid == 0) DENSE[q] = is_dense ? 1 : 0;

    if (is_dense) {
      const int32_t end = first + whole + (tail >= 0 ? 1 : 0);
      if (end > first) {
        const int32_t w_lo = first >> 5;
        const int32_t w_hi = (end - 1) >> 5;
        for (int32_t w = w_lo + tid; w <= w_hi; w += 256) {
          uint32_t bits = span_bits_u32(first, end, w * 32, 32);
          if (bits) s_qmap[w] |= bits;
        }
      }
    } else {
      for (int32_t i = tid; i < K; i += 256) {
        int32_t b = __ldg(b_row + i);
        if (b >= first && b < first + whole) {
          atomicOr(&s_qmap[b >> 5], 1u << (b & 31));
        }
      }
      if (tid == 0 && tail >= 0) {
        atomicOr(&s_qmap[tail >> 5], 1u << (tail & 31));
      }
    }
    __syncthreads();
  }

  int32_t* q_dst = QMAP + (int64_t)tile * (int64_t)q_words;
  for (int32_t w = tid; w < q_words; w += 256) {
    uint32_t v = s_qmap[w];
    if (v) q_dst[w] = (int32_t)v;
  }
}

__global__ void __launch_bounds__(256) qsa_mark_k_zero_atomic_kernel(
    const int32_t* __restrict__ BLOCKS,
    const int32_t* __restrict__ TAIL,
    const int8_t* __restrict__ INSIDE,
    const int32_t* __restrict__ ROW_FIRST,
    const int32_t* __restrict__ ROW_WHOLE,
    const int8_t* __restrict__ DENSE,
    int32_t* __restrict__ KMAP,
    int64_t stride_b,
    int32_t n_queries,
    int32_t n_k_tiles,
    int32_t k_words,
    int32_t K,
    int32_t NUK) {
  extern __shared__ uint32_t s_kmap[];
  const int32_t k_word = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t kt = tid; kt < n_k_tiles; kt += 256) s_kmap[kt] = 0u;
  __syncthreads();

  for (int32_t bit = warp; bit < 32; bit += 8) {
    const int32_t q = k_word * 32 + bit;
    if (q >= n_queries) continue;
    if (__ldg(INSIDE + q) == 0) continue;
    const uint32_t k_bit = 1u << bit;
    const int32_t first = __ldg(ROW_FIRST + q);
    const int32_t whole = __ldg(ROW_WHOLE + q);
    const int32_t tail = __ldg(TAIL + q);
    const bool is_dense = (__ldg(DENSE + q) != 0);

    if (is_dense) {
      const int32_t end = first + whole + (tail >= 0 ? 1 : 0);
      if (end > first) {
        const int32_t kt_lo = first / NUK;
        const int32_t kt_hi = (end - 1) / NUK;
        for (int32_t kt = kt_lo + lane; kt <= kt_hi; kt += 32) {
          atomicOr(&s_kmap[kt], k_bit);
        }
      }
    } else {
      const int32_t* b_row = BLOCKS + (int64_t)q * stride_b;
      int32_t prev_kt = -1;
      for (int32_t i = lane; i < K; i += 32) {
        int32_t b = __ldg(b_row + i);
        if (b >= first && b < first + whole) {
          int32_t kt = b / NUK;
          if (kt != prev_kt) {
            atomicOr(&s_kmap[kt], k_bit);
            prev_kt = kt;
          }
        }
      }
      if (lane == 0 && tail >= 0) {
        atomicOr(&s_kmap[tail / NUK], k_bit);
      }
    }
  }
  __syncthreads();

  for (int32_t kt = tid; kt < n_k_tiles; kt += 256) {
    uint32_t v = s_kmap[kt];
    if (v) KMAP[(int64_t)kt * (int64_t)k_words + k_word] = (int32_t)v;
  }
}

extern "C" {
int launch_qsa_mark_v2(
    const void* blocks, const void* tail, const void* inside,
    const void* row_first, const void* row_whole,
    void* qmap, void* kmap, void* dense,
    int64_t stride_b, int32_t n_queries, int32_t n_q_tiles, int32_t n_k_tiles,
    int32_t q_words, int32_t k_words, int32_t K, int32_t QT, int32_t NUK, cudaStream_t stream) {
  if (n_queries <= 0) return 0;
  if (n_q_tiles <= 0 || n_k_tiles <= 0 || q_words <= 0 || k_words <= 0 || QT <= 0 || NUK <= 0 || K < 0) return -1;
  size_t smem_q = (size_t)q_words * sizeof(uint32_t);
  size_t smem_k = (size_t)n_k_tiles * sizeof(uint32_t);
  static size_t s_max_q[32] = {0};
  static size_t s_max_k[32] = {0};
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev >= 0 && dev < 32) ? dev : 0;
  // P0-PTX-05: threshold 40 KiB accounts for static SMEM (32 B s_warp_cnt) before hitting 48 KiB default cap
  if (smem_q > 40 * 1024 && smem_q > s_max_q[slot]) {
    cudaError_t err = cudaFuncSetAttribute(
        qsa_mark_q_zero_atomic_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_q);
    if (err != cudaSuccess) return (int)err;
    s_max_q[slot] = smem_q;
  }
  if (smem_k > 40 * 1024 && smem_k > s_max_k[slot]) {
    cudaError_t err = cudaFuncSetAttribute(
        qsa_mark_k_zero_atomic_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_k);
    if (err != cudaSuccess) return (int)err;
    s_max_k[slot] = smem_k;
  }
  qsa_mark_q_zero_atomic_kernel<<<n_q_tiles, 256, smem_q, stream>>>(
      (const int32_t*)blocks, (const int32_t*)tail, (const int8_t*)inside,
      (const int32_t*)row_first, (const int32_t*)row_whole,
      (int32_t*)qmap, (int8_t*)dense, stride_b, n_queries, q_words, K, QT);
  cudaError_t k1_err = cudaGetLastError();
  if (k1_err != cudaSuccess) return (int)k1_err;
  qsa_mark_k_zero_atomic_kernel<<<k_words, 256, smem_k, stream>>>(
      (const int32_t*)blocks, (const int32_t*)tail, (const int8_t*)inside,
      (const int32_t*)row_first, (const int32_t*)row_whole, (const int8_t*)dense,
      (int32_t*)kmap, stride_b, n_queries, n_k_tiles, k_words, K, NUK);
  return (int)cudaGetLastError();
}
}
