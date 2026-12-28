// QSA dK/dV backward — v3 (P31A: 6-Warp Parallel cp.async.cg Q/DO Loaders + Dedicated Meta Warp!)
// Root cause solved (measured via clock64 on sm_103a):
//   v2_18 single-thread TMA warp spent 2,629/3,130 cycles/iter issuing 80 tiny 768B 2D TMA calls
//   (issue_DO=1284c, issue_Q=797c, meta=613c), starving MMA warp (w_q=1458c) even when L2-resident!
// Architecture (512 threads = 16 warps, 0 spill, 208KB dynamic SMEM, 512 TMEM cols):
//   - Warps 0..7  (256t): Compute warps (unchanged, exact same tcgen05/exp2/bf16 packing -> 0.0 bit-exact!)
//   - Warp  8     ( 32t): MMA warp (unchanged back-to-back dv^T -> qk -> dk^T -> dp pipeline + async proxy fence)
//   - Warps 9..11 ( 96t): Dedicated 3-warp Q cp.async.cg.L2::256B loader (20 ops/thread, 100% coalesced, independent mb_dk_done)
//   - Warps 12..14( 96t): Dedicated 3-warp DO cp.async.cg.L2::256B loader (20 ops/thread, 100% coalesced, independent mb_dv_done)
//   - Warp  15    ( 32t): Dedicated Metadata + LSE/DELTA parallel prefetcher (prefetches before mbar_wait!)
//   - Drop-in identical C ABI to launch_dkdv; NO cuTensorMapEncodeTiled host overhead!

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;

constexpr int BN = 64;
constexpr int BM = 64;
constexpr int HD = 256;
constexpr int STAGES = 3;

constexpr uint64_t DESC_K_TEMPLATE    = 0x4000404000000000ULL;
constexpr uint64_t DESC_MN_8K         = 0x4000404002000000ULL;

constexpr uint32_t IDESC_TS_64x64     = 0x04100490u;
constexpr uint32_t IDESC_SS_128x64_TN = 0x08108490u;

constexpr uint32_t LANE16_OFF   = 16u << 16;
constexpr uint32_t TMEM_DV_LO   = 0u;
constexpr uint32_t TMEM_DV_HI   = 64u;
constexpr uint32_t TMEM_DK_LO   = 128u;
constexpr uint32_t TMEM_DK_HI   = 192u;
constexpr uint32_t TMEM_K_OFF   = 256u;
constexpr uint32_t TMEM_QK_OFF  = 384u;
constexpr uint32_t TMEM_V_OFF   = LANE16_OFF + 256u;
constexpr uint32_t TMEM_DP_OFF  = LANE16_OFF + 384u;

struct A5 {
  const bf16* Q; const bf16* DO; const bf16* K; const bf16* V;
  const int* K_OFFSETS; const int* K_QUERY; const int* K_BITS; const int* K_ORDER;
  const int* BLOCK_START; const int* BLOCK_LEN; const int* LAST_KEY;
  const float* LSE; const float* DELTA;
  bf16* DK; bf16* DV;
  int n_blocks, n_queries, n_keys;
  float qk_scale, sm_scale;
  int HQ, NUK;
  int64_t stride_ks, stride_kh;
  int64_t stride_vs, stride_vh;
  int64_t stride_dks, stride_dkh;
  int64_t stride_dvs, stride_dvh;
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return (uint32_t)__cvta_generic_to_shared(ptr);
}

__device__ __forceinline__ uint32_t sw128_vec_off(int r, int vec8) {
  return (uint32_t)(r * 8 + (vec8 ^ (r & 7)));
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_smem, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_smem), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_smem) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t mbar_smem, uint32_t parity) {
  asm volatile(
    "{\n\t"
    ".reg .pred done;\n\t"
    "WAIT_LOOP_%=:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1, 0x989680;\n\t"
    "@!done bra WAIT_LOOP_%=;\n\t"
    "}\n"
    :: "r"(mbar_smem), "r"(parity) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_dst, const void* gmem_src, int src_size) {
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
    :: "r"(smem_dst), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ bool elect_one() {
  uint32_t pred;
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "elect.sync _|p, 0xFFFFFFFF;\n\t"
    "selp.b32 %0, 1, 0, p;\n\t"
    "}\n"
    : "=r"(pred));
  return pred != 0;
}

__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  uint32_t res;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(a), "f"(b));
  return res;
}

__device__ __forceinline__ uint64_t make_desc_base(uint32_t smem_addr, uint64_t tmpl) {
  return tmpl | (uint64_t)((smem_addr >> 4) & 0x7FFFu);
}

__device__ __forceinline__ void umma_ts(
    uint32_t tmem_d, uint32_t tmem_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "setp.ne.b32 p, %4, 0;\n\t"
    "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t"
    "}\n"
    :: "r"(tmem_d), "r"(tmem_a), "l"(desc_b), "r"(idesc), "r"(scale_d) : "memory");
}

__device__ __forceinline__ void umma_ss(
    uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t scale_d) {
  asm volatile(
    "{\n\t"
    ".reg .pred p;\n\t"
    "setp.ne.b32 p, %4, 0;\n\t"
    "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t"
    "}\n"
    :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(scale_d) : "memory");
}

__device__ __forceinline__ void umma_commit(uint32_t mbar_smem) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
    :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void issue_ts_64x64x256(
    uint32_t tmem_d, uint32_t tmem_a, uint32_t smem_b, uint32_t mbar_smem) {
  const uint64_t db0 = make_desc_base(smem_b, DESC_K_TEMPLATE);
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint64_t cb = db0 + (uint64_t)(c * 512);
    const uint32_t ta_c = tmem_a + (uint32_t)(c * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      umma_ts(tmem_d, ta_c + (uint32_t)(k * 8), cb + (uint64_t)(k * 2),
              IDESC_TS_64x64, (c == 0 && k == 0) ? 0u : 1u);
    }
  }
  umma_commit(mbar_smem);
}

__device__ __forceinline__ void issue_ss_256x64x64_TN(
    uint32_t tmem_d_lo, uint32_t tmem_d_hi, uint32_t smem_a, uint32_t smem_b,
    uint32_t scale_d0, uint32_t mbar_smem) {
  const uint64_t da_lo = make_desc_base(smem_a,          DESC_MN_8K);
  const uint64_t da_hi = make_desc_base(smem_a + 16384u, DESC_MN_8K);
  const uint64_t db0   = make_desc_base(smem_b,          DESC_K_TEMPLATE);
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint32_t sd = (s == 0) ? scale_d0 : 1u;
    const uint64_t a_off = (uint64_t)(s * 128);
    const uint64_t b_off = (uint64_t)(s * 2);
    umma_ss(tmem_d_lo, da_lo + a_off, db0 + b_off, IDESC_SS_128x64_TN, sd);
    umma_ss(tmem_d_hi, da_hi + a_off, db0 + b_off, IDESC_SS_128x64_TN, sd);
  }
  umma_commit(mbar_smem);
}

__device__ __forceinline__ void tmem_ld_16x32bx2_x16(uint32_t addr, float (&r)[16]) {
  asm volatile(
    "tcgen05.ld.sync.aligned.16x32bx2.x16.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16], 16;"
    : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
      "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
      "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
      "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15])
    : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_st_16x32bx2_x32(uint32_t addr, const uint32_t (&p)[32]) {
  asm volatile(
    "tcgen05.st.sync.aligned.16x32bx2.x32.b32 [%0], 32, "
    "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
    :: "r"(addr),
       "r"(p[0]),  "r"(p[1]),  "r"(p[2]),  "r"(p[3]),
       "r"(p[4]),  "r"(p[5]),  "r"(p[6]),  "r"(p[7]),
       "r"(p[8]),  "r"(p[9]),  "r"(p[10]), "r"(p[11]),
       "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15]),
       "r"(p[16]), "r"(p[17]), "r"(p[18]), "r"(p[19]),
       "r"(p[20]), "r"(p[21]), "r"(p[22]), "r"(p[23]),
       "r"(p[24]), "r"(p[25]), "r"(p[26]), "r"(p[27]),
       "r"(p[28]), "r"(p[29]), "r"(p[30]), "r"(p[31])
    : "memory");
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_ld_32x32b_x32(uint32_t addr, float (&r)[32]) {
  asm volatile(
    "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
    : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
      "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
      "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
      "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
      "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
      "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
      "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
      "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31])
    : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template <int G_VAL, int TB_VAL>
__global__ void __launch_bounds__(512, 1) dkdv_v3_kernel(A5 p) {
  extern __shared__ __align__(1024) char smem[];
  const uint32_t smem_Q_base  = smem_u32(smem);
  const uint32_t smem_DO_base = smem_Q_base  + STAGES * 32768u;
  const uint32_t smem_P       = smem_DO_base + STAGES * 32768u;
  const uint32_t smem_DS      = smem_P       + 8192u;

  uint4* sP_u4  = reinterpret_cast<uint4*>(smem + 196608u);
  uint4* sDS_u4 = reinterpret_cast<uint4*>(smem + 204800u);

  __shared__ uint32_t s_ta;
  __shared__ __align__(8) uint64_t mb_q_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_do_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_meta_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_dv_done[STAGES];
  __shared__ __align__(8) uint64_t mb_dk_done[STAGES];
  __shared__ __align__(8) uint64_t mb_qk_done;
  __shared__ __align__(8) uint64_t mb_dp_done;
  __shared__ __align__(8) uint64_t mb_p_ready;
  __shared__ __align__(8) uint64_t mb_ds_ready;

  __shared__ int s_key[BN];
  __shared__ uint8_t s_key_ok[BN];
  __shared__ uint32_t s_bits[STAGES][TB_VAL];
  __shared__ int s_lastkey[STAGES][TB_VAL];
  __shared__ __align__(16) float s_lse[STAGES][BM];
  __shared__ __align__(16) float s_delta[STAGES][BM];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    #pragma unroll
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(smem_u32(&mb_q_ready[i]),    96); // warps 9..11 (cp.async)
      mbar_init(smem_u32(&mb_do_ready[i]),   96); // warps 12..14 (cp.async)
      mbar_init(smem_u32(&mb_meta_ready[i]), 1);  // warp 15 (LSE/DELTA/bits/lastkey)
      mbar_init(smem_u32(&mb_dv_done[i]),    1);  // MMA warp
      mbar_init(smem_u32(&mb_dk_done[i]),    1);  // MMA warp
    }
    mbar_init(smem_u32(&mb_qk_done),  1);
    mbar_init(smem_u32(&mb_dp_done),  1);
    mbar_init(smem_u32(&mb_p_ready),  256);
    mbar_init(smem_u32(&mb_ds_ready), 256);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
      :: "r"(smem_u32(&s_ta)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  const int key_tile = p.K_ORDER[blockIdx.x];
  const int kv_head  = blockIdx.y;
  const int lo = p.K_OFFSETS[key_tile];
  const int hi = p.K_OFFSETS[key_tile + 1];
  const int per = BN / p.NUK;

  if (tid < BN) {
    const int blk = key_tile * p.NUK + tid / per;
    const int in_blk = tid % per;
    const bool b_ok = (blk < p.n_blocks);
    const int k_id = b_ok ? (p.BLOCK_START[blk] + in_blk) : 0;
    const bool k_ok = b_ok && (in_blk < p.BLOCK_LEN[blk]) && (k_id < p.n_keys);
    s_key[tid] = k_id;
    s_key_ok[tid] = k_ok ? 1 : 0;
  }

  // Zero padding rows 60..63 in all Q and DO stages once
  if (warp >= 4 && warp < 8) {
    const uint32_t pad_off = (uint32_t)((lane >> 3) * 8192 + warp * 128 + (((lane & 7) ^ warp) * 16)) + 7u * 1024u;
    uint4 zero4 = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      *reinterpret_cast<uint4*>(smem + st * 32768u + pad_off) = zero4;
      *reinterpret_cast<uint4*>(smem + (STAGES + st) * 32768u + pad_off) = zero4;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (tid < BM) {
    #pragma unroll
    for (int st = 0; st < STAGES; ++st) {
      s_lse[st][tid] = 0.0f;
      s_delta[st][tid] = 0.0f;
    }
  }

  __syncthreads();
  const uint32_t ta = s_ta;

  if (lo >= hi) {
    if (tid < 256) {
      const int row = tid >> 2;
      const int col0 = (tid & 3) * 64;
      if (s_key_ok[row]) {
        const size_t dk_off = (size_t)s_key[row] * p.stride_dks + (size_t)kv_head * p.stride_dkh + (size_t)col0;
        const size_t dv_off = (size_t)s_key[row] * p.stride_dvs + (size_t)kv_head * p.stride_dvh + (size_t)col0;
        uint4 z = make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
          *reinterpret_cast<uint4*>(p.DK + dk_off + g * 8) = z;
          *reinterpret_cast<uint4*>(p.DV + dv_off + g * 8) = z;
        }
      }
    }
    __syncthreads();
    if (warp == 0) {
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(ta));
    }
    return;
  }

  if (warp < 8) {
    const int w_m = warp & 3, w_n = warp >> 2;
    const int l_m = lane & 15, l_n = lane >> 4;
    const int my_row = w_m * 16 + l_m;
    const bool my_key_ok = (s_key_ok[my_row] != 0);
    const int col0 = w_n * 128 + l_n * 64;
    const size_t k_goff = (size_t)s_key[my_row] * p.stride_ks + (size_t)kv_head * p.stride_kh + (size_t)col0;
    const size_t v_goff = (size_t)s_key[my_row] * p.stride_vs + (size_t)kv_head * p.stride_vh + (size_t)col0;

    const uint32_t tmem_lane_off = (uint32_t)((w_m * 32) << 16);
    const uint32_t tmem_K_st = ta + TMEM_K_OFF + tmem_lane_off + (uint32_t)(w_n * 64);
    const uint32_t tmem_V_st = ta + TMEM_V_OFF + tmem_lane_off + (uint32_t)(w_n * 64);

    uint32_t buf[32];
    if (my_key_ok) {
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        uint4 v = *reinterpret_cast<const uint4*>(p.K + k_goff + g * 8);
        buf[g * 4 + 0] = v.x; buf[g * 4 + 1] = v.y; buf[g * 4 + 2] = v.z; buf[g * 4 + 3] = v.w;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 32; ++i) buf[i] = 0u;
    }
    tmem_st_16x32bx2_x32(tmem_K_st, buf);

    if (my_key_ok) {
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        uint4 v = *reinterpret_cast<const uint4*>(p.V + v_goff + g * 8);
        buf[g * 4 + 0] = v.x; buf[g * 4 + 1] = v.y; buf[g * 4 + 2] = v.z; buf[g * 4 + 3] = v.w;
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 32; ++i) buf[i] = 0u;
    }
    tmem_st_16x32bx2_x32(tmem_V_st, buf);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  const int n_iters = (hi - lo + TB_VAL - 1) / TB_VAL;
  const int head_base = kv_head * G_VAL;
  const int HQ = p.HQ;

  // =========================================================================
  // ROLE 1: COMPUTE WARPS (warps 0..7, 256t) — identical math to v2_18
  // =========================================================================
  if (warp < 8) {
    const int w_m = warp & 3;
    const int w_n = warp >> 2;
    const int l_m = lane & 15;
    const int l_n = lane >> 4;

    const int my_row = w_m * 16 + l_m;
    const int my_key = s_key[my_row];
    const bool my_key_ok = (s_key_ok[my_row] != 0);
    const uint32_t my_block_bit = 1u << (my_row / per);
    const int col0 = w_n * 32 + l_n * 16;
    const int col_grp = (w_n << 1) | l_n;
    const int s_a = (col_grp == 0) ? 0 : (col_grp == 1) ? 1 : (col_grp == 2) ? 2 : 4;
    const int s_b = (col_grp == 0) ? 1 : (col_grp == 1) ? 2 : (col_grp == 2) ? 3 : 4;
    const int split = (col_grp == 0) ? 12 : (col_grp == 1) ? 8 : (col_grp == 2) ? 4 : 12;
    const bool has_b = (col_grp != 3);

    const uint32_t tmem_lane_off = (uint32_t)((w_m * 32) << 16);
    const uint32_t tmem_qk_ld = ta + TMEM_QK_OFF + tmem_lane_off + (uint32_t)(w_n * 32);
    const uint32_t tmem_dp_ld = ta + TMEM_DP_OFF + tmem_lane_off + (uint32_t)(w_n * 32);

    const uint32_t sp_off0 = sw128_vec_off(my_row, w_n * 4 + l_n * 2 + 0);
    const uint32_t sp_off1 = sw128_vec_off(my_row, w_n * 4 + l_n * 2 + 1);

    const float qk_scale = p.qk_scale;
    const float pos_inf = __int_as_float(0x7f800000);
    const float neg_inf = __int_as_float(0xff800000);
    int st = 0;
    uint32_t phase = 0u;

    for (int iter = 0; iter < n_iters; ++iter) {
      const uint32_t par = (uint32_t)(iter & 1);

      mbar_wait(smem_u32(&mb_meta_ready[st]), phase);
      const float4 lse0 = *reinterpret_cast<const float4*>(&s_lse[st][col0 + 0]);
      const float4 lse1 = *reinterpret_cast<const float4*>(&s_lse[st][col0 + 4]);
      const float4 lse2 = *reinterpret_cast<const float4*>(&s_lse[st][col0 + 8]);
      const float4 lse3 = *reinterpret_cast<const float4*>(&s_lse[st][col0 + 12]);
      float lse_eff[16];
      if constexpr (G_VAL == 12) {
        const bool ok_a = my_key_ok &&
                          ((s_bits[st][s_a] & my_block_bit) != 0u) && (my_key <= s_lastkey[st][s_a]);
        const bool ok_b = has_b && my_key_ok &&
                          ((s_bits[st][s_b] & my_block_bit) != 0u) && (my_key <= s_lastkey[st][s_b]);
        const float ma = ok_a ? neg_inf : pos_inf;
        const float mb = ok_b ? neg_inf : pos_inf;
        const float m1 = (split > 4) ? ma : mb;
        const float m2 = (split > 8) ? ma : mb;
        lse_eff[0]  = fmaxf(lse0.x, ma); lse_eff[1]  = fmaxf(lse0.y, ma); lse_eff[2]  = fmaxf(lse0.z, ma); lse_eff[3]  = fmaxf(lse0.w, ma);
        lse_eff[4]  = fmaxf(lse1.x, m1); lse_eff[5]  = fmaxf(lse1.y, m1); lse_eff[6]  = fmaxf(lse1.z, m1); lse_eff[7]  = fmaxf(lse1.w, m1);
        lse_eff[8]  = fmaxf(lse2.x, m2); lse_eff[9]  = fmaxf(lse2.y, m2); lse_eff[10] = fmaxf(lse2.z, m2); lse_eff[11] = fmaxf(lse2.w, m2);
        lse_eff[12] = fmaxf(lse3.x, mb); lse_eff[13] = fmaxf(lse3.y, mb); lse_eff[14] = fmaxf(lse3.z, mb); lse_eff[15] = fmaxf(lse3.w, mb);
      } else if constexpr (G_VAL == 8) {
        const int s0 = col0 >> 3;
        const int s1 = s0 + 1;
        const bool ok0 = my_key_ok &&
                         ((s_bits[st][s0] & my_block_bit) != 0u) && (my_key <= s_lastkey[st][s0]);
        const bool ok1 = my_key_ok &&
                         ((s_bits[st][s1] & my_block_bit) != 0u) && (my_key <= s_lastkey[st][s1]);
        const float m0 = ok0 ? neg_inf : pos_inf;
        const float m1 = ok1 ? neg_inf : pos_inf;
        lse_eff[0]  = fmaxf(lse0.x, m0); lse_eff[1]  = fmaxf(lse0.y, m0); lse_eff[2]  = fmaxf(lse0.z, m0); lse_eff[3]  = fmaxf(lse0.w, m0);
        lse_eff[4]  = fmaxf(lse1.x, m0); lse_eff[5]  = fmaxf(lse1.y, m0); lse_eff[6]  = fmaxf(lse1.z, m0); lse_eff[7]  = fmaxf(lse1.w, m0);
        lse_eff[8]  = fmaxf(lse2.x, m1); lse_eff[9]  = fmaxf(lse2.y, m1); lse_eff[10] = fmaxf(lse2.z, m1); lse_eff[11] = fmaxf(lse2.w, m1);
        lse_eff[12] = fmaxf(lse3.x, m1); lse_eff[13] = fmaxf(lse3.y, m1); lse_eff[14] = fmaxf(lse3.z, m1); lse_eff[15] = fmaxf(lse3.w, m1);
      } else {
        const int q0 = (col_grp == 0) ? 0 : (col_grp == 1) ? 2 : (col_grp == 2) ? 5 : 8;
        auto qmask = [&](int qi) -> float {
          const bool ok = (qi < TB_VAL) && my_key_ok &&
                          ((s_bits[st][qi] & my_block_bit) != 0u) && (my_key <= s_lastkey[st][qi]);
          return ok ? neg_inf : pos_inf;
        };
        const float m0 = qmask(q0 + 0);
        const float m1 = qmask(q0 + 1);
        const float m2 = (col_grp < 3) ? qmask(q0 + 2) : pos_inf;
        const float m3 = (col_grp == 1) ? qmask(5) : pos_inf;
        if (col_grp == 0) {
          lse_eff[0]=fmaxf(lse0.x,m0); lse_eff[1]=fmaxf(lse0.y,m0); lse_eff[2]=fmaxf(lse0.z,m0); lse_eff[3]=fmaxf(lse0.w,m0);
          lse_eff[4]=fmaxf(lse1.x,m0); lse_eff[5]=fmaxf(lse1.y,m0); lse_eff[6]=fmaxf(lse1.z,m1); lse_eff[7]=fmaxf(lse1.w,m1);
          lse_eff[8]=fmaxf(lse2.x,m1); lse_eff[9]=fmaxf(lse2.y,m1); lse_eff[10]=fmaxf(lse2.z,m1); lse_eff[11]=fmaxf(lse2.w,m1);
          lse_eff[12]=fmaxf(lse3.x,m2); lse_eff[13]=fmaxf(lse3.y,m2); lse_eff[14]=fmaxf(lse3.z,m2); lse_eff[15]=fmaxf(lse3.w,m2);
        } else if (col_grp == 1) {
          lse_eff[0]=fmaxf(lse0.x,m0); lse_eff[1]=fmaxf(lse0.y,m0); lse_eff[2]=fmaxf(lse0.z,m1); lse_eff[3]=fmaxf(lse0.w,m1);
          lse_eff[4]=fmaxf(lse1.x,m1); lse_eff[5]=fmaxf(lse1.y,m1); lse_eff[6]=fmaxf(lse1.z,m1); lse_eff[7]=fmaxf(lse1.w,m1);
          lse_eff[8]=fmaxf(lse2.x,m2); lse_eff[9]=fmaxf(lse2.y,m2); lse_eff[10]=fmaxf(lse2.z,m2); lse_eff[11]=fmaxf(lse2.w,m2);
          lse_eff[12]=fmaxf(lse3.x,m2); lse_eff[13]=fmaxf(lse3.y,m2); lse_eff[14]=fmaxf(lse3.z,m3); lse_eff[15]=fmaxf(lse3.w,m3);
        } else if (col_grp == 2) {
          lse_eff[0]=fmaxf(lse0.x,m0); lse_eff[1]=fmaxf(lse0.y,m0); lse_eff[2]=fmaxf(lse0.z,m0); lse_eff[3]=fmaxf(lse0.w,m0);
          lse_eff[4]=fmaxf(lse1.x,m1); lse_eff[5]=fmaxf(lse1.y,m1); lse_eff[6]=fmaxf(lse1.z,m1); lse_eff[7]=fmaxf(lse1.w,m1);
          lse_eff[8]=fmaxf(lse2.x,m1); lse_eff[9]=fmaxf(lse2.y,m1); lse_eff[10]=fmaxf(lse2.z,m2); lse_eff[11]=fmaxf(lse2.w,m2);
          lse_eff[12]=fmaxf(lse3.x,m2); lse_eff[13]=fmaxf(lse3.y,m2); lse_eff[14]=fmaxf(lse3.z,m2); lse_eff[15]=fmaxf(lse3.w,m2);
        } else {
          lse_eff[0]=fmaxf(lse0.x,m0); lse_eff[1]=fmaxf(lse0.y,m0); lse_eff[2]=fmaxf(lse0.z,m0); lse_eff[3]=fmaxf(lse0.w,m0);
          lse_eff[4]=fmaxf(lse1.x,m0); lse_eff[5]=fmaxf(lse1.y,m0); lse_eff[6]=fmaxf(lse1.z,m1); lse_eff[7]=fmaxf(lse1.w,m1);
          lse_eff[8]=fmaxf(lse2.x,m1); lse_eff[9]=fmaxf(lse2.y,m1); lse_eff[10]=fmaxf(lse2.z,m1); lse_eff[11]=fmaxf(lse2.w,m1);
          lse_eff[12]=pos_inf; lse_eff[13]=pos_inf; lse_eff[14]=pos_inf; lse_eff[15]=pos_inf;
        }
      }

      const float4 dl0 = *reinterpret_cast<const float4*>(&s_delta[st][col0 + 0]);
      const float4 dl1 = *reinterpret_cast<const float4*>(&s_delta[st][col0 + 4]);
      const float4 dl2 = *reinterpret_cast<const float4*>(&s_delta[st][col0 + 8]);
      const float4 dl3 = *reinterpret_cast<const float4*>(&s_delta[st][col0 + 12]);
      const float dl_v[16] = {
        dl0.x, dl0.y, dl0.z, dl0.w,
        dl1.x, dl1.y, dl1.z, dl1.w,
        dl2.x, dl2.y, dl2.z, dl2.w,
        dl3.x, dl3.y, dl3.z, dl3.w
      };

      mbar_wait(smem_u32(&mb_qk_done), par);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float qk_r[16];
      tmem_ld_16x32bx2_x16(tmem_qk_ld, qk_r);

      float p_r[16];
      #pragma unroll
      for (int u = 0; u < 16; ++u) {
        p_r[u] = isfinite(lse_eff[u]) ? fast_exp2(fmaf(qk_r[u], qk_scale, -lse_eff[u])) : 0.0f;
      }

      uint4 pv0, pv1;
      pv0.x = pack_bf16x2(p_r[0],  p_r[1]);  pv0.y = pack_bf16x2(p_r[2],  p_r[3]);
      pv0.z = pack_bf16x2(p_r[4],  p_r[5]);  pv0.w = pack_bf16x2(p_r[6],  p_r[7]);
      pv1.x = pack_bf16x2(p_r[8],  p_r[9]);  pv1.y = pack_bf16x2(p_r[10], p_r[11]);
      pv1.z = pack_bf16x2(p_r[12], p_r[13]); pv1.w = pack_bf16x2(p_r[14], p_r[15]);
      sP_u4[sp_off0] = pv0;
      sP_u4[sp_off1] = pv1;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(smem_u32(&mb_p_ready));

      mbar_wait(smem_u32(&mb_dp_done), par);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float dp_r[16];
      tmem_ld_16x32bx2_x16(tmem_dp_ld, dp_r);

      uint4 dv0, dv1;
      dv0.x = pack_bf16x2(p_r[0]*(dp_r[0]-dl_v[0]),   p_r[1]*(dp_r[1]-dl_v[1]));
      dv0.y = pack_bf16x2(p_r[2]*(dp_r[2]-dl_v[2]),   p_r[3]*(dp_r[3]-dl_v[3]));
      dv0.z = pack_bf16x2(p_r[4]*(dp_r[4]-dl_v[4]),   p_r[5]*(dp_r[5]-dl_v[5]));
      dv0.w = pack_bf16x2(p_r[6]*(dp_r[6]-dl_v[6]),   p_r[7]*(dp_r[7]-dl_v[7]));
      dv1.x = pack_bf16x2(p_r[8]*(dp_r[8]-dl_v[8]),   p_r[9]*(dp_r[9]-dl_v[9]));
      dv1.y = pack_bf16x2(p_r[10]*(dp_r[10]-dl_v[10]), p_r[11]*(dp_r[11]-dl_v[11]));
      dv1.z = pack_bf16x2(p_r[12]*(dp_r[12]-dl_v[12]), p_r[13]*(dp_r[13]-dl_v[13]));
      dv1.w = pack_bf16x2(p_r[14]*(dp_r[14]-dl_v[14]), p_r[15]*(dp_r[15]-dl_v[15]));
      sDS_u4[sp_off0] = dv0;
      sDS_u4[sp_off1] = dv1;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(smem_u32(&mb_ds_ready));

      if (++st == STAGES) { st = 0; phase ^= 1u; }
    }

    const int last_iter = n_iters - 1;
    const int last_st = last_iter % STAGES;
    const uint32_t last_par = (uint32_t)((last_iter / STAGES) & 1);
    mbar_wait(smem_u32(&mb_dv_done[last_st]), last_par);
    mbar_wait(smem_u32(&mb_dk_done[last_st]), last_par);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  }
  // =========================================================================
  // ROLE 2: MMA WARP (warp 8, 32t)
  // =========================================================================
  else if (warp == 8) {
    if (elect_one()) {
      mbar_wait(smem_u32(&mb_q_ready[0]), 0u);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue_ts_64x64x256(ta + TMEM_QK_OFF, ta + TMEM_K_OFF, smem_Q_base,  smem_u32(&mb_qk_done));

      mbar_wait(smem_u32(&mb_do_ready[0]), 0u);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue_ts_64x64x256(ta + TMEM_DP_OFF, ta + TMEM_V_OFF, smem_DO_base, smem_u32(&mb_dp_done));

      int st = 0;
      int nst = 1;
      uint32_t nphase = 0u;

      for (int iter = 0; iter < n_iters; ++iter) {
        const uint32_t par1 = (uint32_t)(iter & 1);
        const uint32_t cur_Q  = smem_Q_base  + (uint32_t)(st * 32768);
        const uint32_t cur_DO = smem_DO_base + (uint32_t)(st * 32768);
        const uint32_t sd0 = (iter == 0) ? 0u : 1u;

        mbar_wait(smem_u32(&mb_p_ready), par1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        issue_ss_256x64x64_TN(ta + TMEM_DV_LO, ta + TMEM_DV_HI, cur_DO, smem_P, sd0, smem_u32(&mb_dv_done[st]));

        if (iter + 1 < n_iters) {
          mbar_wait(smem_u32(&mb_q_ready[nst]), nphase);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue_ts_64x64x256(ta + TMEM_QK_OFF, ta + TMEM_K_OFF,
                             smem_Q_base + (uint32_t)(nst * 32768), smem_u32(&mb_qk_done));
        }

        mbar_wait(smem_u32(&mb_ds_ready), par1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        issue_ss_256x64x64_TN(ta + TMEM_DK_LO, ta + TMEM_DK_HI, cur_Q, smem_DS, sd0, smem_u32(&mb_dk_done[st]));

        if (iter + 1 < n_iters) {
          mbar_wait(smem_u32(&mb_do_ready[nst]), nphase);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue_ts_64x64x256(ta + TMEM_DP_OFF, ta + TMEM_V_OFF,
                             smem_DO_base + (uint32_t)(nst * 32768), smem_u32(&mb_dp_done));
        }

        st = nst;
        if (++nst == STAGES) { nst = 0; nphase ^= 1u; }
      }
    }
  }
  // =========================================================================
  // ROLE 3A: DEDICATED 3-WARP Q cp.async LOADER (warps 9..11, 96t)
  // =========================================================================
  else if (warp < 12) {
    const int tid_l = (warp - 9) * 32 + lane; // 0..95
    const int row_grp = tid_l >> 3;           // 0..11
    const int v8 = tid_l & 7;                 // 0..7
    int st = 0;
    uint32_t phase = 0u;

    for (int iter = 0; iter < n_iters; ++iter) {
      const int step_start = lo + iter * TB_VAL;
      const int ent = step_start + lane;
      const int qid_all = (lane < TB_VAL && ent < hi) ? p.K_QUERY[ent] : -1;

      if (iter >= STAGES) {
        mbar_wait(smem_u32(&mb_dk_done[st]), phase ^ 1u);
      }
      const uint32_t dst_Q = smem_Q_base + (uint32_t)(st * 32768);
      #pragma unroll
      for (int pass = 0; pass < 5; ++pass) {
        const int r = pass * 12 + row_grp; // 0..59
        const int s = r / G_VAL;
        const int h = r % G_VAL;
        const int qid = __shfl_sync(0xFFFFFFFFu, qid_all, s);
        const int src_sz = (qid >= 0) ? 16 : 0;
        const size_t gbase = (qid >= 0) ? (((size_t)qid * (size_t)HQ + (size_t)(head_base + h)) * (size_t)HD) : 0;
        const bf16* src = p.Q + gbase + (size_t)(v8 * 8);
        const uint32_t sw_b = sw128_vec_off(r, v8) * 16u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          cp_async_cg_16(dst_Q + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
        }
      }
      if constexpr (G_VAL == 8) {
        // Rows 60..63 belong uniformly to warp 9 (row_grp 0..3): zero warp divergence!
        if (row_grp < 4) {
          const int r = 60 + row_grp;
          const int s = 7;
          const int h = 4 + row_grp;
          const int qid = __shfl_sync(0xFFFFFFFFu, qid_all, s);
          const int src_sz = (qid >= 0) ? 16 : 0;
          const size_t gbase = (qid >= 0) ? (((size_t)qid * (size_t)HQ + (size_t)(head_base + h)) * (size_t)HD) : 0;
          const bf16* src = p.Q + gbase + (size_t)(v8 * 8);
          const uint32_t sw_b = sw128_vec_off(r, v8) * 16u;
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            cp_async_cg_16(dst_Q + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
          }
        }
      }
      cp_async_mbar_arrive(smem_u32(&mb_q_ready[st]));
      if (++st == STAGES) { st = 0; phase ^= 1u; }
    }
  }
  // =========================================================================
  // ROLE 3B: DEDICATED 3-WARP DO cp.async LOADER (warps 12..14, 96t)
  // =========================================================================
  else if (warp < 15) {
    const int tid_l = (warp - 12) * 32 + lane; // 0..95
    const int row_grp = tid_l >> 3;            // 0..11
    const int v8 = tid_l & 7;                  // 0..7
    int st = 0;
    uint32_t phase = 0u;

    for (int iter = 0; iter < n_iters; ++iter) {
      const int step_start = lo + iter * TB_VAL;
      const int ent = step_start + lane;
      const int qid_all = (lane < TB_VAL && ent < hi) ? p.K_QUERY[ent] : -1;

      if (iter >= STAGES) {
        mbar_wait(smem_u32(&mb_dv_done[st]), phase ^ 1u);
      }
      const uint32_t dst_DO = smem_DO_base + (uint32_t)(st * 32768);
      #pragma unroll
      for (int pass = 0; pass < 5; ++pass) {
        const int r = pass * 12 + row_grp; // 0..59
        const int s = r / G_VAL;
        const int h = r % G_VAL;
        const int qid = __shfl_sync(0xFFFFFFFFu, qid_all, s);
        const int src_sz = (qid >= 0) ? 16 : 0;
        const size_t gbase = (qid >= 0) ? (((size_t)qid * (size_t)HQ + (size_t)(head_base + h)) * (size_t)HD) : 0;
        const bf16* src = p.DO + gbase + (size_t)(v8 * 8);
        const uint32_t sw_b = sw128_vec_off(r, v8) * 16u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          cp_async_cg_16(dst_DO + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
        }
      }
      if constexpr (G_VAL == 8) {
        // Rows 60..63 belong uniformly to warp 12 (row_grp 0..3): zero warp divergence!
        if (row_grp < 4) {
          const int r = 60 + row_grp;
          const int s = 7;
          const int h = 4 + row_grp;
          const int qid = __shfl_sync(0xFFFFFFFFu, qid_all, s);
          const int src_sz = (qid >= 0) ? 16 : 0;
          const size_t gbase = (qid >= 0) ? (((size_t)qid * (size_t)HQ + (size_t)(head_base + h)) * (size_t)HD) : 0;
          const bf16* src = p.DO + gbase + (size_t)(v8 * 8);
          const uint32_t sw_b = sw128_vec_off(r, v8) * 16u;
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            cp_async_cg_16(dst_DO + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
          }
        }
      }
      cp_async_mbar_arrive(smem_u32(&mb_do_ready[st]));
      if (++st == STAGES) { st = 0; phase ^= 1u; }
    }
  }
  // =========================================================================
  // ROLE 4: DEDICATED METADATA + LSE/DELTA PREFETCHER WARP (warp 15, 32t)
  // =========================================================================
  else {
    int st = 0;
    uint32_t phase = 0u;
    for (int iter = 0; iter < n_iters; ++iter) {
      const int step_start = lo + iter * TB_VAL;
      int lkv_l = -1;
      uint32_t bts_l = 0u;
      if constexpr (G_VAL == 6) {
        float2 l0 = make_float2(0.0f, 0.0f), l1 = l0, l2 = l0;
        float2 d0 = l0, d1 = l0, d2 = l0;
        if (lane < 10) {
          const int ent = step_start + lane;
          if (ent < hi) {
            const int qid_l = p.K_QUERY[ent];
            bts_l = (uint32_t)p.K_BITS[ent];
            lkv_l = p.LAST_KEY[qid_l];
            const size_t loff = (size_t)qid_l * (size_t)HQ + (size_t)head_base;
            l0 = *reinterpret_cast<const float2*>(&p.LSE[loff + 0]);
            l1 = *reinterpret_cast<const float2*>(&p.LSE[loff + 2]);
            l2 = *reinterpret_cast<const float2*>(&p.LSE[loff + 4]);
            d0 = *reinterpret_cast<const float2*>(&p.DELTA[loff + 0]);
            d1 = *reinterpret_cast<const float2*>(&p.DELTA[loff + 2]);
            d2 = *reinterpret_cast<const float2*>(&p.DELTA[loff + 4]);
          }
        }
        if (iter >= STAGES) {
          mbar_wait(smem_u32(&mb_dv_done[st]), phase ^ 1u);
        }
        if (lane < 10) {
          s_bits[st][lane]    = bts_l;
          s_lastkey[st][lane] = lkv_l;
          *reinterpret_cast<float2*>(&s_lse[st][lane * 6 + 0])   = l0;
          *reinterpret_cast<float2*>(&s_lse[st][lane * 6 + 2])   = l1;
          *reinterpret_cast<float2*>(&s_lse[st][lane * 6 + 4])   = l2;
          *reinterpret_cast<float2*>(&s_delta[st][lane * 6 + 0]) = d0;
          *reinterpret_cast<float2*>(&s_delta[st][lane * 6 + 2]) = d1;
          *reinterpret_cast<float2*>(&s_delta[st][lane * 6 + 4]) = d2;
        }
      } else if constexpr (G_VAL == 8) {
        float4 l0 = make_float4(0,0,0,0), l1 = l0;
        float4 d0 = l0, d1 = l0;
        if (lane < 8) {
          const int ent = step_start + lane;
          if (ent < hi) {
            const int qid_l = p.K_QUERY[ent];
            bts_l = (uint32_t)p.K_BITS[ent];
            lkv_l = p.LAST_KEY[qid_l];
            const size_t loff = (size_t)qid_l * (size_t)HQ + (size_t)head_base;
            l0 = *reinterpret_cast<const float4*>(&p.LSE[loff + 0]);
            l1 = *reinterpret_cast<const float4*>(&p.LSE[loff + 4]);
            d0 = *reinterpret_cast<const float4*>(&p.DELTA[loff + 0]);
            d1 = *reinterpret_cast<const float4*>(&p.DELTA[loff + 4]);
          }
        }
        if (iter >= STAGES) {
          mbar_wait(smem_u32(&mb_dv_done[st]), phase ^ 1u);
        }
        if (lane < 8) {
          s_bits[st][lane]    = bts_l;
          s_lastkey[st][lane] = lkv_l;
          *reinterpret_cast<float4*>(&s_lse[st][lane * 8 + 0])   = l0;
          *reinterpret_cast<float4*>(&s_lse[st][lane * 8 + 4])   = l1;
          *reinterpret_cast<float4*>(&s_delta[st][lane * 8 + 0]) = d0;
          *reinterpret_cast<float4*>(&s_delta[st][lane * 8 + 4]) = d1;
        }
      } else {
        float4 l0 = make_float4(0,0,0,0), l1 = l0, l2 = l0;
        float4 d0 = l0, d1 = l0, d2 = l0;
        if (lane < 5) {
          const int ent = step_start + lane;
          if (ent < hi) {
            const int qid_l = p.K_QUERY[ent];
            bts_l = (uint32_t)p.K_BITS[ent];
            lkv_l = p.LAST_KEY[qid_l];
            const size_t loff = (size_t)qid_l * (size_t)HQ + (size_t)head_base;
            l0 = *reinterpret_cast<const float4*>(&p.LSE[loff + 0]);
            l1 = *reinterpret_cast<const float4*>(&p.LSE[loff + 4]);
            l2 = *reinterpret_cast<const float4*>(&p.LSE[loff + 8]);
            d0 = *reinterpret_cast<const float4*>(&p.DELTA[loff + 0]);
            d1 = *reinterpret_cast<const float4*>(&p.DELTA[loff + 4]);
            d2 = *reinterpret_cast<const float4*>(&p.DELTA[loff + 8]);
          }
        }
        if (iter >= STAGES) {
          mbar_wait(smem_u32(&mb_dv_done[st]), phase ^ 1u);
        }
        if (lane < 5) {
          s_bits[st][lane]    = bts_l;
          s_lastkey[st][lane] = lkv_l;
          *reinterpret_cast<float4*>(&s_lse[st][lane * 12 + 0])   = l0;
          *reinterpret_cast<float4*>(&s_lse[st][lane * 12 + 4])   = l1;
          *reinterpret_cast<float4*>(&s_lse[st][lane * 12 + 8])   = l2;
          *reinterpret_cast<float4*>(&s_delta[st][lane * 12 + 0]) = d0;
          *reinterpret_cast<float4*>(&s_delta[st][lane * 12 + 4]) = d1;
          *reinterpret_cast<float4*>(&s_delta[st][lane * 12 + 8]) = d2;
        }
      }
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(smem_u32(&mb_meta_ready[st]));
      }
      if (++st == STAGES) { st = 0; phase ^= 1u; }
    }
  }

  // =========================================================================
  // EPILOGUE (identical to v2_18)
  // =========================================================================
  __syncthreads();
  bf16* s_out = reinterpret_cast<bf16*>(smem);
  constexpr int EP_STRIDE = 264;

  if (warp < 8) {
    const int w_m = warp & 3;
    const int w_n = warp >> 2;
    const uint32_t lane_off = (uint32_t)((w_m * 32) << 16);
    const int hd_lo = w_m * 32 + lane;
    const int k0 = w_n * 32;
    float acc[32];
    tmem_ld_32x32b_x32(ta + TMEM_DV_LO + lane_off + (uint32_t)k0, acc);
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_out[(k0 + j) * EP_STRIDE + hd_lo] = __float2bfloat16_rn(acc[j]);
    tmem_ld_32x32b_x32(ta + TMEM_DV_HI + lane_off + (uint32_t)k0, acc);
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_out[(k0 + j) * EP_STRIDE + (hd_lo + 128)] = __float2bfloat16_rn(acc[j]);
  }
  __syncthreads();
  if (tid < 256) {
    const int row = tid >> 2;
    const int col0 = (tid & 3) * 64;
    if (s_key_ok[row]) {
      const size_t goff = (size_t)s_key[row] * p.stride_dvs + (size_t)kv_head * p.stride_dvh + (size_t)col0;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        *reinterpret_cast<uint4*>(p.DV + goff + g * 8) =
          *reinterpret_cast<const uint4*>(&s_out[row * EP_STRIDE + col0 + g * 8]);
      }
    }
  }
  __syncthreads();

  if (warp < 8) {
    const int w_m = warp & 3;
    const int w_n = warp >> 2;
    const uint32_t lane_off = (uint32_t)((w_m * 32) << 16);
    const int hd_lo = w_m * 32 + lane;
    const int k0 = w_n * 32;
    const float sc = p.sm_scale;
    float acc[32];
    tmem_ld_32x32b_x32(ta + TMEM_DK_LO + lane_off + (uint32_t)k0, acc);
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_out[(k0 + j) * EP_STRIDE + hd_lo] = __float2bfloat16_rn(acc[j] * sc);
    tmem_ld_32x32b_x32(ta + TMEM_DK_HI + lane_off + (uint32_t)k0, acc);
    #pragma unroll
    for (int j = 0; j < 32; ++j) s_out[(k0 + j) * EP_STRIDE + (hd_lo + 128)] = __float2bfloat16_rn(acc[j] * sc);
  }
  __syncthreads();
  if (tid < 256) {
    const int row = tid >> 2;
    const int col0 = (tid & 3) * 64;
    if (s_key_ok[row]) {
      const size_t goff = (size_t)s_key[row] * p.stride_dks + (size_t)kv_head * p.stride_dkh + (size_t)col0;
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        *reinterpret_cast<uint4*>(p.DK + goff + g * 8) =
          *reinterpret_cast<const uint4*>(&s_out[row * EP_STRIDE + col0 + g * 8]);
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(ta));
  }
}

template <int G_VAL, int TB_VAL>
static int launch_dkdv_v3_impl(const A5& p, int n_tiles, int kv_heads, cudaStream_t stream) {
  const size_t sm = 212992u;
  static uint32_t sm_set_mask = 0u;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!(sm_set_mask & (1u << (dev & 31)))) {
    cudaError_t e = cudaFuncSetAttribute(dkdv_v3_kernel<G_VAL, TB_VAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (e != cudaSuccess) { printf("[launcher] dkdv_v3<%d,%d> setAttr sm=%zu failed: %s\n", G_VAL, TB_VAL, sm, cudaGetErrorString(e)); return -1; }
    sm_set_mask |= (1u << (dev & 31));
  }
  dkdv_v3_kernel<G_VAL, TB_VAL><<<dim3(n_tiles, kv_heads), 512, sm, stream>>>(p);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int launch_dkdv_v3(
    const bf16* Q, const bf16* DO, const bf16* K, const bf16* V,
    const int* K_OFFSETS, const int* K_QUERY, const int* K_BITS, const int* K_ORDER,
    const int* BLOCK_START, const int* BLOCK_LEN, const int* LAST_KEY,
    const float* LSE, const float* DELTA, bf16* DK, bf16* DV,
    int64_t stride_ks, int64_t stride_kh,
    int64_t stride_vs, int64_t stride_vh,
    int64_t stride_dks, int64_t stride_dkh,
    int64_t stride_dvs, int64_t stride_dvh,
    int n_blocks, int n_queries, int n_keys,
    float qk_scale, float sm_scale, int HQ, int G,
    int n_tiles, int kv_heads, int NUK,
    cudaStream_t stream) {
  if (n_tiles <= 0 || kv_heads <= 0 || n_queries <= 0 || n_keys <= 0) return 0;
  if (G != 6 && G != 8 && G != 12) {
    printf("[launcher] dkdv_v3 unsupported G=%d\n", G);
    return -5;
  }
  A5 p{};
  p.Q = Q; p.DO = DO; p.K = K; p.V = V;
  p.K_OFFSETS = K_OFFSETS; p.K_QUERY = K_QUERY; p.K_BITS = K_BITS; p.K_ORDER = K_ORDER;
  p.BLOCK_START = BLOCK_START; p.BLOCK_LEN = BLOCK_LEN; p.LAST_KEY = LAST_KEY;
  p.LSE = LSE; p.DELTA = DELTA; p.DK = DK; p.DV = DV;
  p.n_blocks = n_blocks; p.n_queries = n_queries; p.n_keys = n_keys;
  p.qk_scale = qk_scale; p.sm_scale = sm_scale; p.HQ = HQ;
  p.NUK = NUK;
  p.stride_ks = stride_ks; p.stride_kh = stride_kh;
  p.stride_vs = stride_vs; p.stride_vh = stride_vh;
  p.stride_dks = stride_dks; p.stride_dkh = stride_dkh;
  p.stride_dvs = stride_dvs; p.stride_dvh = stride_dvh;

  if (G == 6)  return launch_dkdv_v3_impl<6, 10>(p, n_tiles, kv_heads, stream);
  if (G == 8)  return launch_dkdv_v3_impl<8, 8>(p, n_tiles, kv_heads, stream);
  return launch_dkdv_v3_impl<12, 5>(p, n_tiles, kv_heads, stream);
}
