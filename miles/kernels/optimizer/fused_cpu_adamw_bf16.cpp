// Single-Pass Fused AVX-512 / OpenMP CPU AdamW for HybridDeviceOptimizer (Wave 19A).
//
// Reads grad (BF16 or FP32) ONCE, updates FP32 master parameter `p`, first/second moments
// `m` & `v` (stored in either BF16 matching GPU `--exp-avg-dtype bf16` OR full FP32),
// and writes updated parameter directly into pinned output buffer `out` (BF16 or FP32)
// in ONE single streaming register pass — eliminating:
//   - Pre-hook BF16->FP32 scratch copy (68.3 GiB/rank DDR5)
//   - Post-hook FP32->BF16 staging copy (68.3 GiB/rank DDR5)
//   - FP32 m/v bloat when state_dtype=bf16 (-364 GiB/node Host RAM, 2.0x less DDR5 traffic!)
//
// Exact PyTorch torch.optim.AdamW math (decoupled weight decay):
//   p = p * (1 - lr * wd)
//   m = beta1 * m + (1 - beta1) * g
//   v = beta2 * v + (1 - beta2) * g * g
//   denom = sqrt(v) / sqrt(bc2) + eps   (where bc2 = 1 - beta2^step)
//   step_size = lr / bc1                (where bc1 = 1 - beta1^step)
//   p = p - step_size * (m / denom)
//   out = rne_bf16(p)  [or fp32]
//
// Safe multi-ISA support:
//   - AVX-512F + AVX-512BF16 (`_mm512_cvtne2ps_pbh` hardware RNE FP32->BF16!)
//   - AVX-512F without AVX-512BF16 (exact bit-level SIMD RNE FP32->BF16!)
//   - Scalar C++17 exact IEEE-754 RNE fallback (works on ANY x86/ARM CPU!)

#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 (matches PyTorch & x86 VCVTNEPS2BF16)
static inline uint16_t fp32_to_bf16_rne(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  // Preserve NaN payload (quiet NaN)
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

static inline float bf16_to_fp32(uint16_t h) {
  uint32_t u = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

#if defined(__AVX512F__)

// Load 16 BF16 values -> __m512 FP32
static inline __m512 load_bf16x16_to_fp32(const uint16_t* ptr) {
  __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
  return _mm512_castsi512_ps(u32);
}

// Store __m512 FP32 -> 16 BF16 values with exact IEEE-754 RNE
static inline void store_fp32_to_bf16x16(uint16_t* ptr, __m512 v) {
#if defined(__AVX512BF16__)
  __m256bh h = _mm512_cvtneps_pbh(v);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), reinterpret_cast<__m256i>(h));
#else
  __m512i u = _mm512_castps_si512(v);
  __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  __m512i bias = _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb);
  __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
  // NaN handling: if v != v (NaN), force quiet NaN 0x7FC0
  __mmask16 is_nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
  rounded = _mm512_mask_mov_epi32(rounded, is_nan, _mm512_set1_epi32(0x7FC0));
  __m256i h = _mm512_cvtepi32_epi16(rounded);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), h);
#endif
}

#endif  // __AVX512F__

template <bool GRAD_BF16, bool STATE_BF16, bool OUT_BF16>
static void fused_adamw_impl(
    float* __restrict__ p,
    const void* __restrict__ g_void,
    void* __restrict__ m_void,
    void* __restrict__ v_void,
    void* __restrict__ out_void,
    int64_t n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_sqrt_bc2,
    int num_threads) {
  if (n <= 0) return;

  const float decay_mul = 1.0f - lr * weight_decay;
  const float one_minus_b1 = 1.0f - beta1;
  const float one_minus_b2 = 1.0f - beta2;
  const float step_size = lr * inv_bc1;

  const uint16_t* g_bf16 = static_cast<const uint16_t*>(g_void);
  const float* g_fp32 = static_cast<const float*>(g_void);
  uint16_t* m_bf16 = static_cast<uint16_t*>(m_void);
  float* m_fp32 = static_cast<float*>(m_void);
  uint16_t* v_bf16 = static_cast<uint16_t*>(v_void);
  float* v_fp32 = static_cast<float*>(v_void);
  uint16_t* out_bf16 = static_cast<uint16_t*>(out_void);
  float* out_fp32 = static_cast<float*>(out_void);

  // Avoid OpenMP fork overhead on tiny 1D norm/bias tensors
  const int eff_threads = (n < 32768) ? 1 : (num_threads > 0 ? num_threads : omp_get_max_threads());

#pragma omp parallel num_threads(eff_threads) if (eff_threads > 1)
  {
    const int tid = omp_get_thread_num();
    const int nt = omp_get_num_threads();
    // Partition in multiples of 64 elements (256B = 4 cache lines) to prevent false sharing
    const int64_t chunk = (((n + nt - 1) / nt) + 63) & ~int64_t(63);
    const int64_t start = tid * chunk;
    const int64_t end = (start + chunk < n) ? (start + chunk) : n;

    int64_t i = start;
#if defined(__AVX512F__)
    const __m512 v_decay = _mm512_set1_ps(decay_mul);
    const __m512 v_b1 = _mm512_set1_ps(beta1);
    const __m512 v_1mb1 = _mm512_set1_ps(one_minus_b1);
    const __m512 v_b2 = _mm512_set1_ps(beta2);
    const __m512 v_1mb2 = _mm512_set1_ps(one_minus_b2);
    const __m512 v_inv_sbc2 = _mm512_set1_ps(inv_sqrt_bc2);
    const __m512 v_eps = _mm512_set1_ps(eps);
    const __m512 v_step = _mm512_set1_ps(step_size);

    for (; i + 16 <= end; i += 16) {
      __m512 pi = _mm512_loadu_ps(p + i);
      __m512 gi = GRAD_BF16 ? load_bf16x16_to_fp32(g_bf16 + i) : _mm512_loadu_ps(g_fp32 + i);
      __m512 mi = STATE_BF16 ? load_bf16x16_to_fp32(m_bf16 + i) : _mm512_loadu_ps(m_fp32 + i);
      __m512 vi = STATE_BF16 ? load_bf16x16_to_fp32(v_bf16 + i) : _mm512_loadu_ps(v_fp32 + i);

      // Decoupled weight decay
      pi = _mm512_mul_ps(pi, v_decay);
      // m = beta1 * m + (1 - beta1) * g
      mi = _mm512_fmadd_ps(v_1mb1, gi, _mm512_mul_ps(v_b1, mi));
      // v = beta2 * v + (1 - beta2) * g * g
      __m512 g2 = _mm512_mul_ps(gi, gi);
      vi = _mm512_fmadd_ps(v_1mb2, g2, _mm512_mul_ps(v_b2, vi));
      // denom = sqrt(v) * inv_sqrt_bc2 + eps
      __m512 denom = _mm512_fmadd_ps(_mm512_sqrt_ps(vi), v_inv_sbc2, v_eps);
      // p = p - step_size * (m / denom)
      pi = _mm512_fnmadd_ps(v_step, _mm512_div_ps(mi, denom), pi);

      _mm512_storeu_ps(p + i, pi);
      if (STATE_BF16) {
        store_fp32_to_bf16x16(m_bf16 + i, mi);
        store_fp32_to_bf16x16(v_bf16 + i, vi);
      } else {
        _mm512_storeu_ps(m_fp32 + i, mi);
        _mm512_storeu_ps(v_fp32 + i, vi);
      }
      if (out_void != nullptr) {
        if (OUT_BF16) {
          store_fp32_to_bf16x16(out_bf16 + i, pi);
        } else {
          _mm512_storeu_ps(out_fp32 + i, pi);
        }
      }
    }
#endif  // __AVX512F__

    // Scalar tail (exact same math)
    for (; i < end; ++i) {
      float pi = p[i];
      float gi = GRAD_BF16 ? bf16_to_fp32(g_bf16[i]) : g_fp32[i];
      float mi = STATE_BF16 ? bf16_to_fp32(m_bf16[i]) : m_fp32[i];
      float vi = STATE_BF16 ? bf16_to_fp32(v_bf16[i]) : v_fp32[i];

      pi *= decay_mul;
      mi = beta1 * mi + one_minus_b1 * gi;
      vi = beta2 * vi + one_minus_b2 * gi * gi;
      float denom = std::sqrt(vi) * inv_sqrt_bc2 + eps;
      pi -= step_size * (mi / denom);

      p[i] = pi;
      if (STATE_BF16) {
        m_bf16[i] = fp32_to_bf16_rne(mi);
        v_bf16[i] = fp32_to_bf16_rne(vi);
      } else {
        m_fp32[i] = mi;
        v_fp32[i] = vi;
      }
      if (out_void != nullptr) {
        if (OUT_BF16) {
          out_bf16[i] = fp32_to_bf16_rne(pi);
        } else {
          out_fp32[i] = pi;
        }
      }
    }
  }
}

}  // namespace

extern "C" {

// Return ISA capability bitmask compiled into this shared library:
//   bit 0: AVX-512F, bit 1: AVX-512BF16
int fused_cpu_adamw_isa_flags() {
  int flags = 0;
#if defined(__AVX512F__)
  flags |= 1;
#endif
#if defined(__AVX512BF16__)
  flags |= 2;
#endif
  return flags;
}

// Single-pass fused CPU AdamW step.
// grad_is_bf16: 1 if grad is uint16/bf16, 0 if fp32
// state_is_bf16: 1 if m & v are uint16/bf16, 0 if fp32
// out_is_bf16: 1 if out is uint16/bf16, 0 if fp32 (ignored if out_ptr == nullptr)
int fused_cpu_adamw_step(
    float* p_ptr,
    const void* g_ptr,
    void* m_ptr,
    void* v_ptr,
    void* out_ptr,
    int64_t n,
    int grad_is_bf16,
    int state_is_bf16,
    int out_is_bf16,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float weight_decay,
    float inv_bc1,
    float inv_sqrt_bc2,
    int num_threads) {
  if (n <= 0) return 0;
  if (!p_ptr || !g_ptr || !m_ptr || !v_ptr) return -1;

  const int key = ((grad_is_bf16 ? 1 : 0) << 2) | ((state_is_bf16 ? 1 : 0) << 1) | (out_is_bf16 ? 1 : 0);
  switch (key) {
    case 0: fused_adamw_impl<false, false, false>(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 1: fused_adamw_impl<false, false, true >(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 2: fused_adamw_impl<false, true,  false>(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 3: fused_adamw_impl<false, true,  true >(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 4: fused_adamw_impl<true,  false, false>(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 5: fused_adamw_impl<true,  false, true >(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 6: fused_adamw_impl<true,  true,  false>(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    case 7: fused_adamw_impl<true,  true,  true >(p_ptr, g_ptr, m_ptr, v_ptr, out_ptr, n, lr, beta1, beta2, eps, weight_decay, inv_bc1, inv_sqrt_bc2, num_threads); break;
    default: return -2;
  }
  return 0;
}

}  // extern "C"
