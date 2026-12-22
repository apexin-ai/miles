// QSA Forward — v2_09a (H21a: v2_07 + 4-bit ap_mask, keeping 4x x64 Epilogue)
// Based on v2_07 (H19: Move mb_pv_done[p2_st] wait AFTER 64x MUFU.EX2 via 4-slot s_alpha[4]/mb_alpha_ready[4]
//                      + Double-buffered x64 Correction (2 wait::ld instead of 4, 0 spill in 184 regs!)
//                      + sm_103a tcgen05.ld.red.x64.max.f32 + fma/add.f32x2 (branchless, no warp_blk_mask!))
// Based on v2_05 (H17: 7-Warp K-First-Then-V Parallel cp.async Loader!
//                      ALL 7 warps (8..11 + 13..15) load K FIRST (max 10 cp16s/thr vs 16!),
//                      signal mb_k_ready (224), THEN all 7 warps load V -> mb_v_ready (224)!
//                      + Persistent 148-CTA + 16-warp setmaxnreg (160/184/104/64, 0 spill)
//                      + Loader Q L2 bulk prefetch + x64 Corr & Epi!)
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#ifndef TMA_L2_PROMO
#define TMA_L2_PROMO CU_TENSOR_MAP_L2_PROMOTION_NONE
#endif

using bf16 = __nv_bfloat16;

constexpr int BM     = 128;
constexpr int BN     = 64;
constexpr int HD     = 256;
constexpr int NU     = 16;
constexpr int RATIO  = 4;
constexpr int STAGES = 3;
constexpr int NUM_SMS = 148;

constexpr uint64_t DESC_K_TEMPLATE  = 0x4000404000000000ULL;
constexpr uint64_t DESC_MN_TEMPLATE = 0x4000404002000000ULL;
constexpr uint32_t IDESC_TS_128x64  = 0x08100490u;
constexpr uint32_t IDESC_TS_128x256 = 0x08410490u;

constexpr uint32_t TMEM_O_OFF  = 0u;
constexpr uint32_t TMEM_Q_OFF  = 256u;
constexpr uint32_t TMEM_QK_OFF = 384u;
constexpr uint32_t TMEM_P_OFF  = 448u;

struct FwdArgs {
  const bf16* Q;
  const bf16* K;
  const bf16* V;
  bf16* OUT;
  float* LSE;
  const int* Q_OFFSETS;
  const int* Q_KEY_START;
  const int* Q_BITS;
  const int* Q_ORDER;
  const int* LAST_KEY;
  int64_t stride_qs, stride_qh;
  int64_t stride_ks, stride_kh;
  int64_t stride_vs, stride_vh;
  int64_t stride_os, stride_oh;
  int n_queries, n_keys;
  float qk_scale;
  int HQ, KVH, G, T_q, n_tiles;
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return (uint32_t)__cvta_generic_to_shared(ptr);
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_alloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N));
}

template <int N>
__device__ __forceinline__ void warpgroup_reg_dealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N));
}

__device__ __forceinline__ void cp16(uint32_t dst_smem, const void* src_gmem, bool pred) {
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
    :: "r"(dst_smem), "l"(src_gmem), "r"(pred ? 16 : 0) : "memory");
}

__device__ __forceinline__ void prefetch_l2_bulk(const void* src_gmem, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
    :: "l"(src_gmem), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_init(uint32_t mbar_smem, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(mbar_smem), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t mbar_smem) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t mbar_smem, uint32_t tx_bytes) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;"
    :: "r"(mbar_smem), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  // Tier-1 synccheck fix: use .noinc so each loader thread performs exactly 1 deferred arrive (no double-arrive race)
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ void tma_3d(
    uint32_t dst_smem, const CUtensorMap* tmap, int c0, int c1, int c2, uint32_t mbar_smem) {
  asm volatile(
    "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
    :: "r"(dst_smem), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(mbar_smem) : "memory");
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

__device__ __forceinline__ void mul_f32x2(float& a, float& b, float s) {
  float2 out;
  float2 in = make_float2(a, b);
  float2 sc = make_float2(s, s);
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(*reinterpret_cast<uint64_t*>(&out))
      : "l"(*reinterpret_cast<const uint64_t*>(&in)), "l"(*reinterpret_cast<const uint64_t*>(&sc)));
  a = out.x;
  b = out.y;
}


__device__ __forceinline__ float2 fma_f32x2(float a0, float a1, float2 sc, float2 off) {
  float2 out;
  float2 in = make_float2(a0, a1);
  asm("fma.rn.f32x2 %0, %1, %2, %3;"
      : "=l"(*reinterpret_cast<uint64_t*>(&out))
      : "l"(*reinterpret_cast<const uint64_t*>(&in)),
        "l"(*reinterpret_cast<const uint64_t*>(&sc)),
        "l"(*reinterpret_cast<const uint64_t*>(&off)));
  return out;
}

__device__ __forceinline__ float2 add_f32x2(float2 a, float2 b) {
  float2 out;
  asm("add.rn.f32x2 %0, %1, %2;"
      : "=l"(*reinterpret_cast<uint64_t*>(&out))
      : "l"(*reinterpret_cast<const uint64_t*>(&a)),
        "l"(*reinterpret_cast<const uint64_t*>(&b)));
  return out;
}

__device__ __forceinline__ void tmem_ld_red_max_32x32b_x64(uint32_t addr, float (&r)[64], float& red_max) {
  asm volatile(
    "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, [%65];"
    : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]), "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31]), "=f"(r[32]), "=f"(r[33]), "=f"(r[34]), "=f"(r[35]), "=f"(r[36]), "=f"(r[37]), "=f"(r[38]), "=f"(r[39]), "=f"(r[40]), "=f"(r[41]), "=f"(r[42]), "=f"(r[43]), "=f"(r[44]), "=f"(r[45]), "=f"(r[46]), "=f"(r[47]), "=f"(r[48]), "=f"(r[49]), "=f"(r[50]), "=f"(r[51]), "=f"(r[52]), "=f"(r[53]), "=f"(r[54]), "=f"(r[55]), "=f"(r[56]), "=f"(r[57]), "=f"(r[58]), "=f"(r[59]), "=f"(r[60]), "=f"(r[61]), "=f"(r[62]), "=f"(r[63]), "=f"(red_max)
    : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_ld_32x32b_x64_nowait(uint32_t addr, float (&r)[64]) {
  asm volatile(
    "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];"
    : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]), "=f"(r[7]), "=f"(r[8]), "=f"(r[9]), "=f"(r[10]), "=f"(r[11]), "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]), "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]), "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]), "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]), "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31]), "=f"(r[32]), "=f"(r[33]), "=f"(r[34]), "=f"(r[35]), "=f"(r[36]), "=f"(r[37]), "=f"(r[38]), "=f"(r[39]), "=f"(r[40]), "=f"(r[41]), "=f"(r[42]), "=f"(r[43]), "=f"(r[44]), "=f"(r[45]), "=f"(r[46]), "=f"(r[47]), "=f"(r[48]), "=f"(r[49]), "=f"(r[50]), "=f"(r[51]), "=f"(r[52]), "=f"(r[53]), "=f"(r[54]), "=f"(r[55]), "=f"(r[56]), "=f"(r[57]), "=f"(r[58]), "=f"(r[59]), "=f"(r[60]), "=f"(r[61]), "=f"(r[62]), "=f"(r[63])
    : "r"(addr) : "memory");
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

__device__ __forceinline__ void umma_commit(uint32_t mbar_smem) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
    :: "r"(mbar_smem) : "memory");
}

__device__ __forceinline__ uint64_t make_desc_base(uint32_t smem_addr, uint64_t tmpl) {
  return tmpl | (uint64_t)((smem_addr >> 4) & 0x7FFFu);
}

__device__ __forceinline__ void issue_ts_128x64x256(
    uint32_t tmem_d, uint32_t tmem_a, uint32_t smem_b, uint32_t mbar_smem) {
  const uint64_t db0 = make_desc_base(smem_b, DESC_K_TEMPLATE);
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint64_t cb = db0 + (uint64_t)(c * 512);
    const uint32_t ta_c = tmem_a + (uint32_t)(c * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      umma_ts(tmem_d, ta_c + (uint32_t)(k * 8), cb + (uint64_t)(k * 2),
              IDESC_TS_128x64, (c == 0 && k == 0) ? 0u : 1u);
    }
  }
  umma_commit(mbar_smem);
}

__device__ __forceinline__ void issue_ts_128x256x64(
    uint32_t tmem_d, uint32_t tmem_a, uint32_t smem_b, uint32_t scale_d0, uint32_t mbar_smem) {
  const uint64_t db0 = make_desc_base(smem_b, DESC_MN_TEMPLATE);
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    umma_ts(tmem_d, tmem_a + (uint32_t)(s * 8), db0 + (uint64_t)(s * 128),
            IDESC_TS_128x256, (s == 0) ? scale_d0 : 1u);
  }
  umma_commit(mbar_smem);
}

__device__ __forceinline__ void tmem_ld_32x32b_x64(uint32_t addr, float (&r)[64]) {
  asm volatile(
    "tcgen05.ld.sync.aligned.32x32b.x64.b32 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, [%64];"
    : "=f"(r[0]),  "=f"(r[1]),  "=f"(r[2]),  "=f"(r[3]),
      "=f"(r[4]),  "=f"(r[5]),  "=f"(r[6]),  "=f"(r[7]),
      "=f"(r[8]),  "=f"(r[9]),  "=f"(r[10]), "=f"(r[11]),
      "=f"(r[12]), "=f"(r[13]), "=f"(r[14]), "=f"(r[15]),
      "=f"(r[16]), "=f"(r[17]), "=f"(r[18]), "=f"(r[19]),
      "=f"(r[20]), "=f"(r[21]), "=f"(r[22]), "=f"(r[23]),
      "=f"(r[24]), "=f"(r[25]), "=f"(r[26]), "=f"(r[27]),
      "=f"(r[28]), "=f"(r[29]), "=f"(r[30]), "=f"(r[31]),
      "=f"(r[32]), "=f"(r[33]), "=f"(r[34]), "=f"(r[35]),
      "=f"(r[36]), "=f"(r[37]), "=f"(r[38]), "=f"(r[39]),
      "=f"(r[40]), "=f"(r[41]), "=f"(r[42]), "=f"(r[43]),
      "=f"(r[44]), "=f"(r[45]), "=f"(r[46]), "=f"(r[47]),
      "=f"(r[48]), "=f"(r[49]), "=f"(r[50]), "=f"(r[51]),
      "=f"(r[52]), "=f"(r[53]), "=f"(r[54]), "=f"(r[55]),
      "=f"(r[56]), "=f"(r[57]), "=f"(r[58]), "=f"(r[59]),
      "=f"(r[60]), "=f"(r[61]), "=f"(r[62]), "=f"(r[63])
    : "r"(addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void tmem_st_32x32b_x32_u32_nowait(uint32_t addr, const uint32_t (&p)[32]) {
  asm volatile(
    "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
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
}

__device__ __forceinline__ void tmem_st_32x32b_x64_f32_nowait(uint32_t addr, const float (&p)[64]) {
  asm volatile(
    "tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], "
    "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
    "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,"
    "%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,"
    "%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64};"
    :: "r"(addr),
       "f"(p[0]),  "f"(p[1]),  "f"(p[2]),  "f"(p[3]),
       "f"(p[4]),  "f"(p[5]),  "f"(p[6]),  "f"(p[7]),
       "f"(p[8]),  "f"(p[9]),  "f"(p[10]), "f"(p[11]),
       "f"(p[12]), "f"(p[13]), "f"(p[14]), "f"(p[15]),
       "f"(p[16]), "f"(p[17]), "f"(p[18]), "f"(p[19]),
       "f"(p[20]), "f"(p[21]), "f"(p[22]), "f"(p[23]),
       "f"(p[24]), "f"(p[25]), "f"(p[26]), "f"(p[27]),
       "f"(p[28]), "f"(p[29]), "f"(p[30]), "f"(p[31]),
       "f"(p[32]), "f"(p[33]), "f"(p[34]), "f"(p[35]),
       "f"(p[36]), "f"(p[37]), "f"(p[38]), "f"(p[39]),
       "f"(p[40]), "f"(p[41]), "f"(p[42]), "f"(p[43]),
       "f"(p[44]), "f"(p[45]), "f"(p[46]), "f"(p[47]),
       "f"(p[48]), "f"(p[49]), "f"(p[50]), "f"(p[51]),
       "f"(p[52]), "f"(p[53]), "f"(p[54]), "f"(p[55]),
       "f"(p[56]), "f"(p[57]), "f"(p[58]), "f"(p[59]),
       "f"(p[60]), "f"(p[61]), "f"(p[62]), "f"(p[63])
    : "memory");
}

__global__ void __launch_bounds__(512, 1) qsa_fwd_kernel(
    FwdArgs p,
    const __grid_constant__ CUtensorMap tmap_K64,
    const __grid_constant__ CUtensorMap tmap_V64) {
  extern __shared__ __align__(1024) char smem[];
  const uint32_t smem_K_base = smem_u32(smem);
  const uint32_t smem_V_base = smem_K_base + STAGES * 32768u;

  __shared__ uint32_t s_ta;
  __shared__ __align__(8) uint64_t mb_q_ready;
  __shared__ __align__(8) uint64_t mb_k_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_v_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_pv_done[STAGES];
  __shared__ __align__(8) uint64_t mb_meta_ready[STAGES];
  __shared__ __align__(8) uint64_t mb_qk_done;
  __shared__ __align__(8) uint64_t mb_qk_consumed;
  __shared__ __align__(8) uint64_t mb_p_ready[2];
  __shared__ __align__(8) uint64_t mb_alpha_ready[4];
  __shared__ __align__(8) uint64_t mb_o_rescaled;
  __shared__ __align__(8) uint64_t mb_sm_final[2];
  __shared__ __align__(8) uint64_t mb_o_free[2];

  __shared__ uint32_t s_bits[STAGES][NU];
  __shared__ int      s_key_start[STAGES][NU];
  __shared__ uint32_t s_and_bits[STAGES];
  __shared__ int      s_max_key[STAGES];
  __shared__ float    s_alpha[4][BM];
  __shared__ float    s_l_final[2][BM];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    mbar_init(smem_u32(&mb_q_ready), 128);
    #pragma unroll
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(smem_u32(&mb_k_ready[i]), 224); // warps 8..11 (128) + warps 13..15 (96) = 224!
      mbar_init(smem_u32(&mb_v_ready[i]), 224); // warps 8..11 (128) + warps 13..15 (96) = 224!
      mbar_init(smem_u32(&mb_pv_done[i]), 1);
      mbar_init(smem_u32(&mb_meta_ready[i]), NU);
    }
    mbar_init(smem_u32(&mb_qk_done),        1);
    mbar_init(smem_u32(&mb_qk_consumed),  128);
    mbar_init(smem_u32(&mb_p_ready[0]),   128);
    mbar_init(smem_u32(&mb_p_ready[1]),   128);
    #pragma unroll
    for (int i = 0; i < 4; ++i) mbar_init(smem_u32(&mb_alpha_ready[i]), 128);
    mbar_init(smem_u32(&mb_o_rescaled),   128);
    mbar_init(smem_u32(&mb_sm_final[0]),  128);
    mbar_init(smem_u32(&mb_sm_final[1]),  128);
    mbar_init(smem_u32(&mb_o_free[0]),    128);
    mbar_init(smem_u32(&mb_o_free[1]),    128);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
      :: "r"(smem_u32(&s_ta)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  __syncthreads();
  const uint32_t ta = s_ta;
  const int total_tiles = p.n_tiles * p.KVH;
  const int grid_stride = gridDim.x;

  // =========================================================================
  // ROLE 1: WG0 — SOFTMAX WARPS (warps 0..3) -> 160 regs/thr
  // =========================================================================
  if (warp < 4) {
    warpgroup_reg_alloc<152>();
    const int w_m   = warp;
    const int row   = w_m * 32 + lane;
    const int slot  = row / p.G;
    const int head_in_kv = row % p.G;
    const bool slot_ok = (slot < p.T_q);
    const uint32_t tmem_lane_off = (uint32_t)((w_m * 32) << 16);
    const uint32_t tmem_q_base = ta + TMEM_Q_OFF  + tmem_lane_off;
    const uint32_t tmem_qk_ld  = ta + TMEM_QK_OFF + tmem_lane_off;
    const uint32_t tmem_p0_st  = ta + TMEM_P_OFF  + tmem_lane_off;
    const float qk_scale = p.qk_scale;

    int g_iter = 0;
    int st = 0, p2_st = 0;
    uint32_t st_par = 0u, p2_par = 0u;
    int t_idx = 0;

    for (int g_tile = blockIdx.x; g_tile < total_tiles; g_tile += grid_stride) {
      const int kv_head = g_tile / p.n_tiles;
      const int bx      = g_tile - kv_head * p.n_tiles;
      const int tile    = p.Q_ORDER[bx];
      const int lo      = p.Q_OFFSETS[tile];
      const int hi      = p.Q_OFFSETS[tile + 1];

      const int head   = kv_head * p.G + head_in_kv;
      const int query  = tile * p.T_q + slot;
      const bool row_ok = slot_ok && (query < p.n_queries);

      if (lo >= hi) {
        if (row_ok) {
          const int64_t o_off = (int64_t)query * p.stride_os + (int64_t)head * p.stride_oh;
          uint4 z = make_uint4(0, 0, 0, 0);
          #pragma unroll
          for (int g = 0; g < 16; ++g) *reinterpret_cast<uint4*>(p.OUT + o_off + g * 8) = z;
          p.LSE[(int64_t)query * p.HQ + head] = INFINITY;
        }
        continue;
      }

      const int n_iters = (hi - lo + NU - 1) / NU;

      {
        const int64_t q_row_off = (int64_t)query * p.stride_qs + (int64_t)head * p.stride_qh;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
          uint32_t buf[32];
          if (row_ok) {
            const int64_t goff = q_row_off + chunk * 64;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
              uint4 v = *reinterpret_cast<const uint4*>(p.Q + goff + g * 8);
              buf[g * 4 + 0] = v.x; buf[g * 4 + 1] = v.y; buf[g * 4 + 2] = v.z; buf[g * 4 + 3] = v.w;
            }
          } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) buf[i] = 0u;
          }
          tmem_st_32x32b_x32_u32_nowait(tmem_q_base + (uint32_t)(chunk * 32), buf);
        }
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(smem_u32(&mb_q_ready));
      }

      const uint32_t my_slot_bit = row_ok ? (1u << slot) : 0u;
      const int raw_last = row_ok ? p.LAST_KEY[query] : -1;
      const int eff_last = (raw_last < p.n_keys - 1) ? raw_last : (p.n_keys - 1);

      float m_i = -INFINITY;
      float l_i = 0.0f;

      for (int iter = 0; iter < n_iters; ++iter) {
        const int b = g_iter & 1;

        mbar_wait(smem_u32(&mb_qk_done), (uint32_t)(g_iter & 1));
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

        float qk[64];
        float qk_red_max;
        tmem_ld_red_max_32x32b_x64(tmem_qk_ld, qk, qk_red_max);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(smem_u32(&mb_qk_consumed));

        mbar_wait(smem_u32(&mb_k_ready[st]), st_par);
        mbar_wait(smem_u32(&mb_meta_ready[st]), st_par);

        const bool no_causal_lane = (!row_ok) || (s_max_key[st] <= eff_last);
        const bool all_valid_lane = (!row_ok) || (no_causal_lane && ((s_and_bits[st] & my_slot_bit) != 0u));

        float tile_max_raw;
        if (__all_sync(0xFFFFFFFFu, all_valid_lane)) {
          tile_max_raw = qk_red_max;
        } else if (__all_sync(0xFFFFFFFFu, no_causal_lane)) {
          float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
          #pragma unroll
          for (int u = 0; u < NU; ++u) {
            const bool blk_ok = ((s_bits[st][u] & my_slot_bit) != 0u);
            const float v0 = blk_ok ? qk[u * 4 + 0] : -INFINITY;
            const float v1 = blk_ok ? qk[u * 4 + 1] : -INFINITY;
            const float v2 = blk_ok ? qk[u * 4 + 2] : -INFINITY;
            const float v3 = blk_ok ? qk[u * 4 + 3] : -INFINITY;
            qk[u * 4 + 0] = v0; m0 = fmaxf(m0, v0);
            qk[u * 4 + 1] = v1; m1 = fmaxf(m1, v1);
            qk[u * 4 + 2] = v2; m2 = fmaxf(m2, v2);
            qk[u * 4 + 3] = v3; m3 = fmaxf(m3, v3);
          }
          tile_max_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        } else {
          float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
          #pragma unroll
          for (int u = 0; u < NU; ++u) {
            const bool blk_ok = ((s_bits[st][u] & my_slot_bit) != 0u);
            const int rem = eff_last - s_key_start[st][u];
            const float v0 = (blk_ok & (rem >= 0)) ? qk[u * 4 + 0] : -INFINITY;
            const float v1 = (blk_ok & (rem >= 1)) ? qk[u * 4 + 1] : -INFINITY;
            const float v2 = (blk_ok & (rem >= 2)) ? qk[u * 4 + 2] : -INFINITY;
            const float v3 = (blk_ok & (rem >= 3)) ? qk[u * 4 + 3] : -INFINITY;
            qk[u * 4 + 0] = v0; m0 = fmaxf(m0, v0);
            qk[u * 4 + 1] = v1; m1 = fmaxf(m1, v1);
            qk[u * 4 + 2] = v2; m2 = fmaxf(m2, v2);
            qk[u * 4 + 3] = v3; m3 = fmaxf(m3, v3);
          }
          tile_max_raw = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        }

        const float tile_max = (tile_max_raw == -INFINITY) ? -INFINITY : (tile_max_raw * qk_scale);
        const float m_new = fmaxf(m_i, tile_max);
        const float m_use = (m_new == -INFINITY) ? 0.0f : m_new;
        const float alpha = (m_i == -INFINITY) ? 0.0f : fast_exp2(m_i - m_use);

        // Publish alpha IMMEDIATELY (4-slot s_alpha[4] needs NO wait on mb_pv_done[g_iter-2]!)
        if (iter >= 1) {
          const int b4 = g_iter & 3;
          s_alpha[b4][row] = (!row_ok || m_i == -INFINITY) ? 1.0f : alpha;
          mbar_arrive(smem_u32(&mb_alpha_ready[b4]));
        }

        const float neg_m_use = -m_use;
        const float2 qk_scale_v = make_float2(qk_scale, qk_scale);
        const float2 neg_m_use_v = make_float2(neg_m_use, neg_m_use);
        float2 sum0 = make_float2(0.0f, 0.0f);
        float2 sum1 = make_float2(0.0f, 0.0f);
        uint32_t p_pk[32];
        #pragma unroll
        for (int u = 0; u < 16; ++u) {
          const float2 x01 = fma_f32x2(qk[u * 4 + 0], qk[u * 4 + 1], qk_scale_v, neg_m_use_v);
          const float2 x23 = fma_f32x2(qk[u * 4 + 2], qk[u * 4 + 3], qk_scale_v, neg_m_use_v);
          const float e0 = fast_exp2(x01.x);
          const float e1 = fast_exp2(x01.y);
          const float e2 = fast_exp2(x23.x);
          const float e3 = fast_exp2(x23.y);
          sum0 = add_f32x2(sum0, make_float2(e0, e1));
          sum1 = add_f32x2(sum1, make_float2(e2, e3));
          p_pk[u * 2 + 0] = pack_bf16x2(e0, e1);
          p_pk[u * 2 + 1] = pack_bf16x2(e2, e3);
        }

        l_i = l_i * alpha + ((sum0.x + sum0.y) + (sum1.x + sum1.y));
        m_i = m_new;

        // Wait for PV[g_iter-2] ONLY right before overwriting TMEM_P[b] -> 100% hidden behind 64x MUFU.EX2!
        if (g_iter >= 2) {
          mbar_wait(smem_u32(&mb_pv_done[p2_st]), p2_par);
          if (++p2_st == STAGES) { p2_st = 0; p2_par ^= 1u; }
        }
        tmem_st_32x32b_x32_u32_nowait(tmem_p0_st + (uint32_t)(b * 32), p_pk);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(smem_u32(&mb_p_ready[b]));

        ++g_iter;
        if (++st == STAGES) { st = 0; st_par ^= 1u; }
      }

      const bool no_key = (l_i == 0.0f);
      const float l_safe = no_key ? 1.0f : l_i;
      const float inv_l  = 1.0f / l_safe;
      const int tb = t_idx & 1;
      if (t_idx >= 2) {
        mbar_wait(smem_u32(&mb_o_free[tb]), (uint32_t)(((t_idx - 2) >> 1) & 1));
      }
      s_l_final[tb][row] = inv_l;
      mbar_arrive(smem_u32(&mb_sm_final[tb]));

      if (row_ok) {
        p.LSE[(int64_t)query * p.HQ + head] = no_key ? INFINITY : (m_i + log2f(l_safe));
      }
      ++t_idx;
    }
  }
  // =========================================================================
  // ROLE 2: WG1 — CORRECTION WARPS (warps 4..7) -> 184 regs/thr
  // =========================================================================
  else if (warp < 8) {
    warpgroup_reg_alloc<192>();
    const int w_m   = warp - 4;
    const int row   = w_m * 32 + lane;
    const int slot  = row / p.G;
    const int head_in_kv = row % p.G;
    const bool slot_ok = (slot < p.T_q);
    const uint32_t tmem_lane_off = (uint32_t)((w_m * 32) << 16);
    const uint32_t tmem_o_base = ta + TMEM_O_OFF + tmem_lane_off;

    int g_iter = 0;
    int prev_st = 0;
    uint32_t prev_par = 0u;
    uint32_t ap_mask = 0u;
    int t_idx = 0;

    for (int g_tile = blockIdx.x; g_tile < total_tiles; g_tile += grid_stride) {
      const int kv_head = g_tile / p.n_tiles;
      const int bx      = g_tile - kv_head * p.n_tiles;
      const int tile    = p.Q_ORDER[bx];
      const int lo      = p.Q_OFFSETS[tile];
      const int hi      = p.Q_OFFSETS[tile + 1];

      const int head   = kv_head * p.G + head_in_kv;
      const int query  = tile * p.T_q + slot;
      const bool row_ok = slot_ok && (query < p.n_queries);

      if (lo >= hi) {
        if (row_ok) {
          const int64_t o_off = (int64_t)query * p.stride_os + (int64_t)head * p.stride_oh + 128;
          uint4 z = make_uint4(0, 0, 0, 0);
          #pragma unroll
          for (int g = 0; g < 16; ++g) *reinterpret_cast<uint4*>(p.OUT + o_off + g * 8) = z;
        }
        continue;
      }

      const int n_iters = (hi - lo + NU - 1) / NU;
      ++g_iter;

      for (int iter = 1; iter < n_iters; ++iter) {
        const int b4 = g_iter & 3;
        mbar_wait(smem_u32(&mb_alpha_ready[b4]), (ap_mask >> b4) & 1u);
        ap_mask ^= (1u << b4);

        const float alpha = s_alpha[b4][row];
        const bool need_rescale = (__any_sync(0xFFFFFFFFu, alpha != 1.0f) != 0);

        mbar_wait(smem_u32(&mb_pv_done[prev_st]), prev_par);
        if (++prev_st == STAGES) { prev_st = 0; prev_par ^= 1u; }

        if (need_rescale) {
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          // Batched 2x (ld_x64 + ld_x64 -> SINGLE wait::ld -> mul + st_x64): halves wait::ld stalls (4->2), 0 spills!
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            float a0[64], a1[64];
            const uint32_t base_h = tmem_o_base + (uint32_t)(h * 128);
            tmem_ld_32x32b_x64_nowait(base_h, a0);
            tmem_ld_32x32b_x64_nowait(base_h + 64u, a1);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 64; i += 2) mul_f32x2(a0[i], a0[i + 1], alpha);
            tmem_st_32x32b_x64_f32_nowait(base_h, a0);
            #pragma unroll
            for (int i = 0; i < 64; i += 2) mul_f32x2(a1[i], a1[i + 1], alpha);
            tmem_st_32x32b_x64_f32_nowait(base_h + 64u, a1);
          }
          asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
          asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        }
        mbar_arrive(smem_u32(&mb_o_rescaled));
        ++g_iter;
      }

      mbar_wait(smem_u32(&mb_pv_done[prev_st]), prev_par);
      if (++prev_st == STAGES) { prev_st = 0; prev_par ^= 1u; }

      const int tb = t_idx & 1;
      mbar_wait(smem_u32(&mb_sm_final[tb]), (uint32_t)((t_idx >> 1) & 1));
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

      const float inv_l = s_l_final[tb][row];
      const int64_t o_off = (int64_t)query * p.stride_os + (int64_t)head * p.stride_oh;
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        float acc[64];
        tmem_ld_32x32b_x64(tmem_o_base + (uint32_t)(c * 64), acc);
        if (row_ok) {
          #pragma unroll
          for (int g = 0; g < 8; ++g) {
            uint4 v;
            v.x = pack_bf16x2(acc[g * 8 + 0] * inv_l, acc[g * 8 + 1] * inv_l);
            v.y = pack_bf16x2(acc[g * 8 + 2] * inv_l, acc[g * 8 + 3] * inv_l);
            v.z = pack_bf16x2(acc[g * 8 + 4] * inv_l, acc[g * 8 + 5] * inv_l);
            v.w = pack_bf16x2(acc[g * 8 + 6] * inv_l, acc[g * 8 + 7] * inv_l);
            *reinterpret_cast<uint4*>(p.OUT + o_off + c * 64 + g * 8) = v;
          }
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(smem_u32(&mb_o_free[tb]));
      ++t_idx;
    }
  }
  // =========================================================================
  // ROLE 3: WG2 — 4 LOADER-A WARPS (warps 8..11) -> 104 regs/thr
  //   - Fallback (!is_contig16): blocks j=0..9 of K (10 cp16s) -> mb_k_ready,
  //                              then blocks j=0..9 of V (10 cp16s) -> mb_v_ready!
  //   - (warps 13..15 load blocks j=10..15 of K FIRST, then j=10..15 of V!)
  // =========================================================================
  else if (warp < 12) {
    warpgroup_reg_dealloc<96>();
    const int lw   = warp - 8;
    const int ltid = tid - 256;
    const uint32_t sw_even = (uint32_t)((lane >> 3) * 8192 + lw * 128       + (((lane & 7) ^ lw) * 16));
    const uint32_t sw_odd  = (uint32_t)((lane >> 3) * 8192 + (lw + 4) * 128 + (((lane & 7) ^ (lw + 4)) * 16));
    const int64_t ks_stride = p.stride_ks;
    const int64_t vs_stride = p.stride_vs;
    const int n_keys = p.n_keys;
    const bool q_contig_heads = (p.stride_qh == HD);
    const uint32_t q_prefetch_bytes = (uint32_t)(p.G * HD * 2);

    int g_iter = 0;
    int st = 0;
    uint32_t phase = 0u;

    for (int g_tile = blockIdx.x; g_tile < total_tiles; g_tile += grid_stride) {
      const int kv_head = g_tile / p.n_tiles;
      const int bx      = g_tile - kv_head * p.n_tiles;
      const int tile    = p.Q_ORDER[bx];
      const int lo      = p.Q_OFFSETS[tile];
      const int hi      = p.Q_OFFSETS[tile + 1];
      if (lo >= hi) continue;

      if (q_contig_heads && lw == 0 && lane < p.T_q) {
        const int q_idx = tile * p.T_q + lane;
        if (q_idx < p.n_queries) {
          const bf16* q_ptr = p.Q + (int64_t)q_idx * p.stride_qs + (int64_t)(kv_head * p.G) * p.stride_qh;
          prefetch_l2_bulk(q_ptr, q_prefetch_bytes);
        }
      }

      const bf16* K_base = p.K + (int64_t)kv_head * p.stride_kh + (int64_t)(lane * 8);
      const bf16* V_base = p.V + (int64_t)kv_head * p.stride_vh + (int64_t)(lane * 8);
      const int n_iters = (hi - lo + NU - 1) / NU;

      for (int iter = 0; iter < n_iters; ++iter) {
        const int start = lo + iter * NU;
        const uint32_t dst_K = smem_K_base + (uint32_t)(st * 32768);
        const uint32_t dst_V = smem_V_base + (uint32_t)(st * 32768);
        const uint32_t mb_k  = smem_u32(&mb_k_ready[st]);
        const uint32_t mb_v  = smem_u32(&mb_v_ready[st]);

        if (g_iter >= STAGES) {
          mbar_wait(smem_u32(&mb_pv_done[st]), phase ^ 1u);
        }

        const int my_ent = start + (lane & 15);
        const bool my_eok = (my_ent < hi);
        const int my_ks = my_eok ? p.Q_KEY_START[my_ent] : -RATIO;
        uint32_t my_bt = 0u;
        if (lw == 0) {
          my_bt = my_eok ? (uint32_t)p.Q_BITS[my_ent] : 0u;
          if (lane < NU) {
            s_key_start[st][lane] = my_ks;
            s_bits[st][lane]      = my_bt;
          }
        }

        const int ks0 = __shfl_sync(0xFFFFFFFFu, my_ks, 0);
        const bool lane_contig = (start + NU <= hi) && (my_ks == ks0 + (lane & 15) * RATIO);
        const bool is_contig16 = (__all_sync(0xFFFFFFFFu, lane_contig) != 0);

        if (is_contig16) {
          if (lw == 0) {
            uint32_t ab = my_bt;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) ab &= __shfl_xor_sync(0xFFFFFFFFu, ab, off);
            if (lane == 0) {
              s_and_bits[st] = ab;
              s_max_key[st]  = ks0 + (NU * RATIO - 1);
              mbar_arrive(smem_u32(&mb_meta_ready[st]));
              mbar_expect_tx(mb_k, 32768u);
              #pragma unroll
              for (int c = 0; c < 4; ++c) {
                tma_3d(dst_K + (uint32_t)(c * 8192), &tmap_K64, c * 64, kv_head, ks0, mb_k);
              }
              mbar_expect_tx(mb_v, 32768u);
              #pragma unroll
              for (int c = 0; c < 4; ++c) {
                tma_3d(dst_V + (uint32_t)(c * 8192), &tmap_V64, c * 64, kv_head, ks0, mb_v);
              }
            } else {
              if (lane < NU) mbar_arrive(smem_u32(&mb_meta_ready[st]));
              mbar_arrive(mb_k);
              mbar_arrive(mb_v);
            }
          } else {
            mbar_arrive(mb_k);
            mbar_arrive(mb_v);
          }
        } else {
          // P1-PTX-07: compute true max key across valid lanes instead of assuming sorted Q_KEY_START
          int max_ks = (lane < NU && my_eok) ? my_ks : -RATIO;
          #pragma unroll
          for (int off = 8; off >= 1; off >>= 1) {
            int o = __shfl_xor_sync(0xFFFFFFFFu, max_ks, off);
            if (o > max_ks) max_ks = o;
          }
          if (ltid == 0) {
            s_and_bits[st] = 0u;
            s_max_key[st]  = max_ks + (RATIO - 1);
          }
          // P0-PTX-03: formal CTA release edge for generic st.shared metadata on non-contiguous cp.async path
          if (lw == 0 && lane < NU) {
            mbar_arrive(smem_u32(&mb_meta_ready[st]));
          }

          // K FIRST: blocks j=0..9 (10 cp16s/thr, blocks 10..15 loaded in parallel by warps 13..15!)
          #pragma unroll
          for (int j = 0; j < 10; j += 2) {
            const int ks_e = __shfl_sync(0xFFFFFFFFu, my_ks, j);
            const int ks_o = __shfl_sync(0xFFFFFFFFu, my_ks, j + 1);
            const int kid_e = ks_e + lw;
            const int kid_o = ks_o + lw;
            const bool ok_e = (ks_e >= 0) && (kid_e < n_keys);
            const bool ok_o = (ks_o >= 0) && (kid_o < n_keys);
            const uint32_t t8 = (uint32_t)((j >> 1) * 1024);
            cp16(dst_K + sw_even + t8, K_base + (int64_t)(ok_e ? kid_e : 0) * ks_stride, ok_e);
            cp16(dst_K + sw_odd  + t8, K_base + (int64_t)(ok_o ? kid_o : 0) * ks_stride, ok_o);
          }
          cp_async_mbar_arrive(mb_k);

          // V SECOND: blocks j=0..9 (10 cp16s/thr, blocks 10..15 loaded in parallel by warps 13..15!)
          #pragma unroll
          for (int j = 0; j < 10; j += 2) {
            const int ks_e = __shfl_sync(0xFFFFFFFFu, my_ks, j);
            const int ks_o = __shfl_sync(0xFFFFFFFFu, my_ks, j + 1);
            const int kid_e = ks_e + lw;
            const int kid_o = ks_o + lw;
            const bool ok_e = (ks_e >= 0) && (kid_e < n_keys);
            const bool ok_o = (ks_o >= 0) && (kid_o < n_keys);
            const uint32_t t8 = (uint32_t)((j >> 1) * 1024);
            cp16(dst_V + sw_even + t8, V_base + (int64_t)(ok_e ? kid_e : 0) * vs_stride, ok_e);
            cp16(dst_V + sw_odd  + t8, V_base + (int64_t)(ok_o ? kid_o : 0) * vs_stride, ok_o);
          }
          cp_async_mbar_arrive(mb_v);
        }

        ++g_iter;
        if (++st == STAGES) { st = 0; phase ^= 1u; }
      }
    }
  }
  // =========================================================================
  // ROLE 4: WG3 — MMA WARP (warp 12) + 3 LOADER-B WARPS (warps 13..15) -> 64 regs/thr!
  // =========================================================================
  else {
    warpgroup_reg_dealloc<72>();
    if (warp == 12) {
      if (elect_one()) {
        int g_iter = 0;
        int st = 0, nst = 1;
        uint32_t phase = 0u, nphase = 0u;
        uint32_t or_par = 0u;
        int t_idx = 0;

        for (int g_tile = blockIdx.x; g_tile < total_tiles; g_tile += grid_stride) {
          const int kv_head = g_tile / p.n_tiles;
          const int bx      = g_tile - kv_head * p.n_tiles;
          const int tile    = p.Q_ORDER[bx];
          const int lo      = p.Q_OFFSETS[tile];
          const int hi      = p.Q_OFFSETS[tile + 1];
          if (lo >= hi) continue;

          const int n_iters = (hi - lo + NU - 1) / NU;

          if (g_iter >= 1) {
            mbar_wait(smem_u32(&mb_qk_consumed), (uint32_t)((g_iter - 1) & 1));
          }
          mbar_wait(smem_u32(&mb_q_ready), (uint32_t)(t_idx & 1));
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

          mbar_wait(smem_u32(&mb_k_ready[st]), phase);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue_ts_128x64x256(ta + TMEM_QK_OFF, ta + TMEM_Q_OFF,
                              smem_K_base + (uint32_t)(st * 32768), smem_u32(&mb_qk_done));

          for (int iter = 0; iter < n_iters; ++iter) {
            const int b = g_iter & 1;
            const uint32_t par_b = (uint32_t)((g_iter >> 1) & 1);

            if (iter + 1 < n_iters) {
              mbar_wait(smem_u32(&mb_qk_consumed), (uint32_t)(g_iter & 1));
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              mbar_wait(smem_u32(&mb_k_ready[nst]), nphase);
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
              issue_ts_128x64x256(ta + TMEM_QK_OFF, ta + TMEM_Q_OFF,
                                  smem_K_base + (uint32_t)(nst * 32768), smem_u32(&mb_qk_done));
            }

            mbar_wait(smem_u32(&mb_p_ready[b]), par_b);
            if (iter == 0) {
              if (t_idx >= 1) {
                const int prev_t = t_idx - 1;
                mbar_wait(smem_u32(&mb_o_free[prev_t & 1]), (uint32_t)((prev_t >> 1) & 1));
              }
            } else {
              mbar_wait(smem_u32(&mb_o_rescaled), or_par);
              or_par ^= 1u;
            }
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            mbar_wait(smem_u32(&mb_v_ready[st]), phase);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue_ts_128x256x64(ta + TMEM_O_OFF, ta + TMEM_P_OFF + (uint32_t)(b * 32),
                                smem_V_base + (uint32_t)(st * 32768),
                                (iter == 0) ? 0u : 1u,
                                smem_u32(&mb_pv_done[st]));

            ++g_iter;
            st = nst; phase = nphase;
            if (++nst == STAGES) { nst = 0; nphase ^= 1u; }
          }
          ++t_idx;
        }
      }
    } else {
      // LOADER-B WARPS (warps 13, 14, 15): vw = 0, 1, 2 -> blocks j = 10+vw*2, 11+vw*2 (8 rows K FIRST, then 8 rows V!)
      const int vw = warp - 13;
      const int j_base = 10 + vw * 2;
      const uint32_t chunk_off = (uint32_t)((lane >> 3) * 8192);
      const uint32_t sw_e0 = chunk_off + 0u * 128u + (((lane & 7) ^ 0) * 16u);
      const uint32_t sw_e1 = chunk_off + 1u * 128u + (((lane & 7) ^ 1) * 16u);
      const uint32_t sw_e2 = chunk_off + 2u * 128u + (((lane & 7) ^ 2) * 16u);
      const uint32_t sw_e3 = chunk_off + 3u * 128u + (((lane & 7) ^ 3) * 16u);
      const uint32_t sw_o0 = chunk_off + 4u * 128u + (((lane & 7) ^ 4) * 16u);
      const uint32_t sw_o1 = chunk_off + 5u * 128u + (((lane & 7) ^ 5) * 16u);
      const uint32_t sw_o2 = chunk_off + 6u * 128u + (((lane & 7) ^ 6) * 16u);
      const uint32_t sw_o3 = chunk_off + 7u * 128u + (((lane & 7) ^ 7) * 16u);
      const uint32_t t8 = (uint32_t)((j_base >> 1) * 1024);
      const int64_t ks_stride = p.stride_ks;
      const int64_t vs_stride = p.stride_vs;
      const int n_keys = p.n_keys;

      int g_iter = 0;
      int st = 0;
      uint32_t phase = 0u;

      for (int g_tile = blockIdx.x; g_tile < total_tiles; g_tile += grid_stride) {
        const int kv_head = g_tile / p.n_tiles;
        const int bx      = g_tile - kv_head * p.n_tiles;
        const int tile    = p.Q_ORDER[bx];
        const int lo      = p.Q_OFFSETS[tile];
        const int hi      = p.Q_OFFSETS[tile + 1];
        if (lo >= hi) continue;

        const bf16* K_base = p.K + (int64_t)kv_head * p.stride_kh + (int64_t)(lane * 8);
        const bf16* V_base = p.V + (int64_t)kv_head * p.stride_vh + (int64_t)(lane * 8);
        const int n_iters = (hi - lo + NU - 1) / NU;

        for (int iter = 0; iter < n_iters; ++iter) {
          const int start = lo + iter * NU;
          const uint32_t dst_K = smem_K_base + (uint32_t)(st * 32768) + t8;
          const uint32_t dst_V = smem_V_base + (uint32_t)(st * 32768) + t8;
          const uint32_t mb_k  = smem_u32(&mb_k_ready[st]);
          const uint32_t mb_v  = smem_u32(&mb_v_ready[st]);

          if (g_iter >= STAGES) {
            mbar_wait(smem_u32(&mb_pv_done[st]), phase ^ 1u);
          }

          const int my_ent = start + (lane & 15);
          const bool my_eok = (my_ent < hi);
          const int my_ks = my_eok ? p.Q_KEY_START[my_ent] : -RATIO;
          const int ks0 = __shfl_sync(0xFFFFFFFFu, my_ks, 0);
          const bool lane_contig = (start + NU <= hi) && (my_ks == ks0 + (lane & 15) * RATIO);
          const bool is_contig16 = (__all_sync(0xFFFFFFFFu, lane_contig) != 0);

          if (is_contig16) {
            mbar_arrive(mb_k);
            mbar_arrive(mb_v);
          } else {
            const int k0 = __shfl_sync(0xFFFFFFFFu, my_ks, j_base + 0);
            const int k1 = __shfl_sync(0xFFFFFFFFu, my_ks, j_base + 1);
            const bool b0 = (k0 >= 0), b1 = (k1 >= 0);
            const bool o00 = b0 && (k0 + 0 < n_keys), o01 = b0 && (k0 + 1 < n_keys);
            const bool o02 = b0 && (k0 + 2 < n_keys), o03 = b0 && (k0 + 3 < n_keys);
            const bool o10 = b1 && (k1 + 0 < n_keys), o11 = b1 && (k1 + 1 < n_keys);
            const bool o12 = b1 && (k1 + 2 < n_keys), o13 = b1 && (k1 + 3 < n_keys);

            // K FIRST (8 cp16s) -> mb_k_ready immediately!
            cp16(dst_K + sw_e0, K_base + (int64_t)(o00 ? (k0 + 0) : 0) * ks_stride, o00);
            cp16(dst_K + sw_e1, K_base + (int64_t)(o01 ? (k0 + 1) : 0) * ks_stride, o01);
            cp16(dst_K + sw_e2, K_base + (int64_t)(o02 ? (k0 + 2) : 0) * ks_stride, o02);
            cp16(dst_K + sw_e3, K_base + (int64_t)(o03 ? (k0 + 3) : 0) * ks_stride, o03);
            cp16(dst_K + sw_o0, K_base + (int64_t)(o10 ? (k1 + 0) : 0) * ks_stride, o10);
            cp16(dst_K + sw_o1, K_base + (int64_t)(o11 ? (k1 + 1) : 0) * ks_stride, o11);
            cp16(dst_K + sw_o2, K_base + (int64_t)(o12 ? (k1 + 2) : 0) * ks_stride, o12);
            cp16(dst_K + sw_o3, K_base + (int64_t)(o13 ? (k1 + 3) : 0) * ks_stride, o13);
            cp_async_mbar_arrive(mb_k);

            // V SECOND (8 cp16s) -> mb_v_ready!
            cp16(dst_V + sw_e0, V_base + (int64_t)(o00 ? (k0 + 0) : 0) * vs_stride, o00);
            cp16(dst_V + sw_e1, V_base + (int64_t)(o01 ? (k0 + 1) : 0) * vs_stride, o01);
            cp16(dst_V + sw_e2, V_base + (int64_t)(o02 ? (k0 + 2) : 0) * vs_stride, o02);
            cp16(dst_V + sw_e3, V_base + (int64_t)(o03 ? (k0 + 3) : 0) * vs_stride, o03);
            cp16(dst_V + sw_o0, V_base + (int64_t)(o10 ? (k1 + 0) : 0) * vs_stride, o10);
            cp16(dst_V + sw_o1, V_base + (int64_t)(o11 ? (k1 + 1) : 0) * vs_stride, o11);
            cp16(dst_V + sw_o2, V_base + (int64_t)(o12 ? (k1 + 2) : 0) * vs_stride, o12);
            cp16(dst_V + sw_o3, V_base + (int64_t)(o13 ? (k1 + 3) : 0) * vs_stride, o13);
            cp_async_mbar_arrive(mb_v);
          }

          ++g_iter;
          if (++st == STAGES) { st = 0; phase ^= 1u; }
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(ta));
  }
}

using pfn_cuTensorMapEncodeTiled_t = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static pfn_cuTensorMapEncodeTiled_t get_tma_encode_fn() {
  static pfn_cuTensorMapEncodeTiled_t fn = nullptr;
  if (!fn) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult st{};
    cudaError_t err = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &st);
    if (err == cudaSuccess && st == cudaDriverEntryPointSuccess && ptr != nullptr) {
      fn = reinterpret_cast<pfn_cuTensorMapEncodeTiled_t>(ptr);
    }
  }
  return fn;
}

extern "C" int launch_fwd(
    const bf16* Q, const bf16* K, const bf16* V,
    bf16* OUT, float* LSE,
    const int* Q_OFFSETS, const int* Q_KEY_START, const int* Q_BITS,
    const int* Q_ORDER, const int* LAST_KEY,
    int64_t stride_qs, int64_t stride_qh,
    int64_t stride_ks, int64_t stride_kh,
    int64_t stride_vs, int64_t stride_vh,
    int64_t stride_os, int64_t stride_oh,
    int n_queries, int n_keys, float qk_scale,
    int HQ, int KVH, int G, int T_q, int n_tiles,
    cudaStream_t stream) {
  const int total_tiles = n_tiles * KVH;
  const int grid = (total_tiles < NUM_SMS) ? total_tiles : NUM_SMS;
  if (n_queries <= 0) return 0;
  if (grid <= 0 || n_keys <= 0) return -2;
  if (T_q <= 0 || T_q > 32 || (G != 6 && G != 8 && G != 12) || T_q * G > 128 || KVH <= 0 || KVH > 65535) return -6;
  if (((uintptr_t)Q & 15) != 0 || ((uintptr_t)K & 15) != 0 ||
      ((uintptr_t)V & 15) != 0 || ((uintptr_t)OUT & 15) != 0) return -7;
  if ((stride_qs & 7) != 0 || (stride_qh & 7) != 0 ||
      (stride_ks & 7) != 0 || (stride_kh & 7) != 0 ||
      (stride_vs & 7) != 0 || (stride_vh & 7) != 0 ||
      (stride_os & 7) != 0 || (stride_oh & 7) != 0) return -7;

  FwdArgs p{Q, K, V, OUT, LSE, Q_OFFSETS, Q_KEY_START, Q_BITS, Q_ORDER, LAST_KEY,
            stride_qs, stride_qh, stride_ks, stride_kh, stride_vs, stride_vh, stride_os, stride_oh,
            n_queries, n_keys, qk_scale, HQ, KVH, G, T_q, n_tiles};

  auto encode_fn = get_tma_encode_fn();
  if (!encode_fn) {
    printf("[launcher] fwd failed to resolve cuTensorMapEncodeTiled\n");
    return -4;
  }

  CUtensorMap tmap_K64, tmap_V64;
  uint64_t gdim[3]  = {(uint64_t)HD, (uint64_t)KVH, (uint64_t)n_keys};
  uint64_t gstrK[2] = {(uint64_t)stride_kh * 2u, (uint64_t)stride_ks * 2u};
  uint64_t gstrV[2] = {(uint64_t)stride_vh * 2u, (uint64_t)stride_vs * 2u};
  uint32_t bdim[3]  = {64u, 1u, (uint32_t)BN};
  uint32_t estr[3]  = {1u, 1u, 1u};

  CUresult r1 = encode_fn(&tmap_K64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)K,
      gdim, gstrK, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      TMA_L2_PROMO, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CUresult r2 = encode_fn(&tmap_V64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, (void*)V,
      gdim, gstrV, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      TMA_L2_PROMO, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r1 != CUDA_SUCCESS || r2 != CUDA_SUCCESS) {
    printf("[launcher] fwd cuTensorMapEncodeTiled failed: %d %d\n", (int)r1, (int)r2);
    return -3;
  }

  const size_t sm = 2u * STAGES * 32768u;
  static uint32_t sm_set_mask = 0u;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!(sm_set_mask & (1u << (dev & 31)))) {
    cudaError_t e = cudaFuncSetAttribute(qsa_fwd_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (e != cudaSuccess) { printf("[launcher] fwd setAttr sm=%zu failed: %s\n", sm, cudaGetErrorString(e)); return -1; }
    sm_set_mask |= (1u << (dev & 31));
  }
  qsa_fwd_kernel<<<grid, 512, sm, stream>>>(p, tmap_K64, tmap_V64);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
