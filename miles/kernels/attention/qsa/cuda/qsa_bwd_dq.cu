// QSA dQ backward — dq_v16 (D016: 4-Warp Branchless V-Loader + 3-Warp 3-Stage K-Loader on dq_v15!)
// 针对 dq_v15 clock64 (tot=2329: wk=64, wv=144, wds=104):
//   sK 升级 3-stage 后 wk 已跌至 64c, 而 2-stage V (3 warps: 6/5/5 不均衡+分支) 成为头号加载瓶颈 (wv=144c)!
//   将 3w V + 4w K 翻转为 4w V (warps 8..11, 每 warp 恰好 4 blks 无分支, 消除尾延迟) + 3w K (warps 12..14, 由 3-stage sK[3] 吸收)!

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

using bf16 = __nv_bfloat16;

constexpr int NU = 16;

constexpr uint64_t DESC_K_TEMPLATE  = 0x4000404000000000ULL;
constexpr uint64_t DESC_MN_8K       = 0x4000404002000000ULL;

constexpr uint32_t IDESC_128x64_NN  = 0x08100490u;
constexpr uint32_t IDESC_128x256_NT = 0x08410490u;

constexpr uint32_t TMEM_DQ = 0u;
constexpr uint32_t TMEM_Q  = 256u;
constexpr uint32_t TMEM_DP = 384u;
constexpr uint32_t TMEM_QK = 448u;
constexpr uint32_t TMEM_DS = 448u;

struct DQArgs {
  const bf16* Q; const bf16* K; const bf16* V; const bf16* DO;
  const float* LSE; const float* DELTA;
  bf16* DQ;
  const int* Q_OFFSETS; const int* Q_KEY_START; const int* Q_BITS; const int* Q_ORDER;
  const int* LAST_KEY;
  int64_t stride_qs, stride_qh;
  int64_t stride_ks, stride_kh;
  int64_t stride_vs, stride_vh;
  int64_t stride_dos, stride_doh;
  int64_t stride_dqs, stride_dqh;
  int n_queries, n_keys;
  float qk_scale, sm_scale;
  int HQ, T_q, kv_heads;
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
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
    :: "r"(smem_dst), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit_wait0() {
  asm volatile("cp.async.commit_group;\n\tcp.async.wait_group 0;\n\t" ::: "memory");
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

__device__ __forceinline__ void issue_dp_64_ss(
    uint32_t tmem_d, uint32_t smem_do, uint32_t smem_v, uint32_t mbar_vfree, uint32_t mbar_done) {
  const uint64_t da0 = make_desc_base(smem_do, DESC_K_TEMPLATE);
  const uint64_t db0 = make_desc_base(smem_v,  DESC_K_TEMPLATE);
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint64_t ca = da0 + (uint64_t)(c * 1024);
    const uint64_t cb = db0 + (uint64_t)(c * 512);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      umma_ss(tmem_d, ca + (uint64_t)(k * 2), cb + (uint64_t)(k * 2),
              IDESC_128x64_NN, (c == 0 && k == 0) ? 0u : 1u);
    }
  }
  umma_commit(mbar_vfree);
  umma_commit(mbar_done);
}

__device__ __forceinline__ void issue_qk_64_ts(
    uint32_t tmem_d, uint32_t tmem_q, uint32_t smem_k, uint32_t mbar_done) {
  const uint64_t db0 = make_desc_base(smem_k, DESC_K_TEMPLATE);
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint64_t cb = db0 + (uint64_t)(c * 512);
    const uint32_t ta = tmem_q + (uint32_t)(c * 32);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      umma_ts(tmem_d, ta + (uint32_t)(k * 8), cb + (uint64_t)(k * 2),
              IDESC_128x64_NN, (c == 0 && k == 0) ? 0u : 1u);
    }
  }
  umma_commit(mbar_done);
}

__device__ __forceinline__ void issue_dq_64_ts(
    uint32_t tmem_d, uint32_t tmem_ds, uint32_t smem_k, uint32_t scale_d0, uint32_t mbar_kfree) {
  const uint64_t db0 = make_desc_base(smem_k, DESC_MN_8K);
  #pragma unroll
  for (int s = 0; s < 4; ++s) {
    umma_ts(tmem_d, tmem_ds + (uint32_t)(s * 8), db0 + (uint64_t)(s * 128),
            IDESC_128x256_NT, (s == 0) ? scale_d0 : 1u);
  }
  umma_commit(mbar_kfree);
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

__device__ __forceinline__ void tmem_st_32x32b_x16(uint32_t addr, const uint32_t (&p)[16]) {
  asm volatile(
    "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
    "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
    :: "r"(addr),
       "r"(p[0]),  "r"(p[1]),  "r"(p[2]),  "r"(p[3]),
       "r"(p[4]),  "r"(p[5]),  "r"(p[6]),  "r"(p[7]),
       "r"(p[8]),  "r"(p[9]),  "r"(p[10]), "r"(p[11]),
       "r"(p[12]), "r"(p[13]), "r"(p[14]), "r"(p[15])
    : "memory");
}

__device__ __forceinline__ void tmem_st_32x32b_x32(uint32_t addr, const uint32_t (&p)[32]) {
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

__device__ __forceinline__ uint32_t build_mask32(
    const uint32_t* bits_row, const int* kstart_row,
    int blk_base, uint32_t slot_bit, int lim_key_p1) {
  uint32_t allow = 0u;
  #pragma unroll
  for (int g = 0; g < 8; ++g) {
    const uint32_t bts = bits_row[blk_base + g];
    const int ks = kstart_row[blk_base + g];
    const int d = lim_key_p1 - ks;
    const int rem = d < 0 ? 0 : (d > 4 ? 4 : d);
    const uint32_t m = ((bts & slot_bit) != 0u && ks >= 0) ? ((1u << rem) - 1u) : 0u;
    allow |= (m << (g * 4));
  }
  return allow;
}

template <int G_VAL>
__global__ void __launch_bounds__(512, 1) dq_kernel(DQArgs p) {
  extern __shared__ __align__(1024) char smem[];
  const uint32_t smem_DO = smem_u32(smem);
  const uint32_t smem_K0 = smem_DO + 65536u;
  const uint32_t smem_V0 = smem_K0 + 98304u;

  __shared__ uint32_t s_ta;
  __shared__ __align__(8) uint64_t mb_q_in_tmem;
  __shared__ __align__(8) uint64_t mb_v_ready[2];
  __shared__ __align__(8) uint64_t mb_v_free[2];
  __shared__ __align__(8) uint64_t mb_k_ready[3];
  __shared__ __align__(8) uint64_t mb_k_free[3];
  __shared__ __align__(8) uint64_t mb_dp_done;
  __shared__ __align__(8) uint64_t mb_dp_read;
  __shared__ __align__(8) uint64_t mb_qk_done;
  __shared__ __align__(8) uint64_t mb_ds_ready;
  __shared__ __align__(8) uint64_t mb_dq_all_done;
  __shared__ __align__(8) uint64_t mb_meta_ready[4];

  __shared__ uint32_t s_bits[4][NU];
  __shared__ int s_kstart[4][NU];

  const int tid  = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (tid == 0) {
    mbar_init(smem_u32(&mb_q_in_tmem),   256);
    mbar_init(smem_u32(&mb_v_ready[0]),  128); // 4 V-loader warps (branchless 4 blks/warp!)
    mbar_init(smem_u32(&mb_v_ready[1]),  128);
    mbar_init(smem_u32(&mb_v_free[0]),   1);
    mbar_init(smem_u32(&mb_v_free[1]),   1);
    mbar_init(smem_u32(&mb_k_ready[0]),  96);  // 3 K-loader warps (backed by 3-stage sK[3]!)
    mbar_init(smem_u32(&mb_k_ready[1]),  96);
    mbar_init(smem_u32(&mb_k_ready[2]),  96);
    mbar_init(smem_u32(&mb_k_free[0]),   1);
    mbar_init(smem_u32(&mb_k_free[1]),   1);
    mbar_init(smem_u32(&mb_k_free[2]),   1);
    mbar_init(smem_u32(&mb_dp_done),     1);
    mbar_init(smem_u32(&mb_dp_read),     256);
    mbar_init(smem_u32(&mb_qk_done),     1);
    mbar_init(smem_u32(&mb_ds_ready),    256);
    mbar_init(smem_u32(&mb_dq_all_done), 1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) mbar_init(smem_u32(&mb_meta_ready[i]), 16);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  if (warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;"
      :: "r"(smem_u32(&s_ta)) : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  }

  const int tile    = p.Q_ORDER[blockIdx.x];
  const int kv_head = blockIdx.y;
  const int lo = p.Q_OFFSETS[tile];
  const int hi = p.Q_OFFSETS[tile + 1];

  if (lo >= hi) {
    __syncthreads();
    const uint32_t ta = s_ta;
    const int r0 = warp * 4 + (lane >> 3);
    const int v8 = lane & 7;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int r = r0 + pass * 64;
      const int slot = r / G_VAL;
      const int head = kv_head * G_VAL + (r % G_VAL);
      const int query = tile * p.T_q + slot;
      if (slot < p.T_q && query < p.n_queries) {
        const size_t base = (size_t)query * p.stride_dqs + (size_t)head * p.stride_dqh + (size_t)(v8 * 8);
        #pragma unroll
        for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(p.DQ + base + (size_t)(c * 64)) = zero4;
      }
    }
    __syncthreads();
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(ta));
    return;
  }

  {
    const int r0 = warp * 4 + (lane >> 3);
    const int v8 = lane & 7;
    const uint32_t smem_Q_tmp = smem_K0 + 32768u;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int r = r0 + pass * 64;
      const int slot  = r / G_VAL;
      const int head  = kv_head * G_VAL + (r % G_VAL);
      const int query = tile * p.T_q + slot;
      const int src_sz = (slot < p.T_q && query < p.n_queries) ? 16 : 0;
      const size_t q_base  = src_sz ? ((size_t)query * p.stride_qs  + (size_t)head * p.stride_qh)  : 0;
      const size_t do_base = src_sz ? ((size_t)query * p.stride_dos + (size_t)head * p.stride_doh) : 0;
      const uint32_t sw_b = sw128_vec_off(r, v8) * 16u;
      const bf16* q_ptr  = p.Q  + q_base  + (size_t)(v8 * 8);
      const bf16* do_ptr = p.DO + do_base + (size_t)(v8 * 8);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        cp_async_cg_16(smem_Q_tmp + (uint32_t)(c * 16384) + sw_b, q_ptr  + (size_t)(c * 64), src_sz);
        cp_async_cg_16(smem_DO    + (uint32_t)(c * 16384) + sw_b, do_ptr + (size_t)(c * 64), src_sz);
      }
    }
    cp_async_commit_wait0();
  }
  __syncthreads();
  const uint32_t ta = s_ta;
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");

  const int n_iters = (hi - lo + NU - 1) / NU;

  // ROLE 1: COMPUTE WARPS (warps 0..7, 256t)
  if (warp < 8) {
    const int w_m = warp & 3;
    const int w_n = warp >> 2;
    const int q_row = w_m * 32 + lane;
    const int slot  = q_row / G_VAL;
    const int head  = kv_head * G_VAL + (q_row % G_VAL);
    const int query = tile * p.T_q + slot;
    const bool row_ok = (slot < p.T_q) && (query < p.n_queries);
    const uint32_t lane_off = (uint32_t)((w_m * 32) << 16);

    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int c = w_n * 2 + ch;
      const uint4* src = reinterpret_cast<const uint4*>(smem + 98304u + (size_t)(c * 16384));
      uint32_t buf[32];
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        uint4 v = src[sw128_vec_off(q_row, g)];
        buf[g * 4 + 0] = v.x; buf[g * 4 + 1] = v.y; buf[g * 4 + 2] = v.z; buf[g * 4 + 3] = v.w;
      }
      tmem_st_32x32b_x32(ta + TMEM_Q + lane_off + (uint32_t)(w_n * 64 + ch * 32), buf);
    }
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive(smem_u32(&mb_q_in_tmem));

    const float neg_lse = row_ok ? -p.LSE[(size_t)query * p.HQ + head] : __int_as_float(0xff800000);
    const float dl_val  = row_ok ? p.DELTA[(size_t)query * p.HQ + head] : 0.0f;
    const int lkey      = row_ok ? p.LAST_KEY[query] : -1;
    const int lim_key_p1 = ((lkey < (p.n_keys - 1)) ? lkey : (p.n_keys - 1)) + 1;
    const uint32_t slot_bit = row_ok ? (1u << slot) : 0u;

    const uint32_t tmem_dp_ld = ta + TMEM_DP + lane_off + (uint32_t)(w_n * 32);
    const uint32_t tmem_qk_ld = ta + TMEM_QK + lane_off + (uint32_t)(w_n * 32);
    const uint32_t tmem_ds_st = ta + TMEM_DS + lane_off + (uint32_t)(w_n * 16);

    const float qk_scale = p.qk_scale;
    const float neg_inf  = __int_as_float(0xff800000);
    const int blk_base   = w_n * 8;

    mbar_wait(smem_u32(&mb_dp_done), 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    float dp_r[32];
    tmem_ld_32x32b_x32(tmem_dp_ld, dp_r);
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive(smem_u32(&mb_dp_read));

    #pragma unroll
    for (int j = 0; j < 32; ++j) dp_r[j] -= dl_val;
    mbar_wait(smem_u32(&mb_meta_ready[0]), 0u);
    uint32_t allow = build_mask32(s_bits[0], s_kstart[0], blk_base, slot_bit, lim_key_p1);

    for (int iter = 0; iter < n_iters; ++iter) {
      const uint32_t par = (uint32_t)(iter & 1);

      mbar_wait(smem_u32(&mb_qk_done), par);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float qk_r[32];
      tmem_ld_32x32b_x32(tmem_qk_ld, qk_r);

      uint32_t ds_p[16];
      #pragma unroll
      for (int p_idx = 0; p_idx < 16; ++p_idx) {
        const int j = p_idx * 2;
        const float p0 = (allow & (1u << (j+0))) ? fast_exp2(fmaf(qk_r[j+0], qk_scale, neg_lse)) : 0.0f;
        const float p1 = (allow & (1u << (j+1))) ? fast_exp2(fmaf(qk_r[j+1], qk_scale, neg_lse)) : 0.0f;
        ds_p[p_idx] = pack_bf16x2(p0 * dp_r[j+0], p1 * dp_r[j+1]);
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      asm volatile("bar.sync 1, 256;" ::: "memory");
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      tmem_st_32x32b_x16(tmem_ds_st, ds_p);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(smem_u32(&mb_ds_ready));

      if (iter + 1 < n_iters) {
        const uint32_t next_par = par ^ 1u;
        const int next_ms = (iter + 1) & 3;
        mbar_wait(smem_u32(&mb_dp_done), next_par);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tmem_ld_32x32b_x32(tmem_dp_ld, dp_r);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(smem_u32(&mb_dp_read));
        #pragma unroll
        for (int j = 0; j < 32; ++j) dp_r[j] -= dl_val;
        mbar_wait(smem_u32(&mb_meta_ready[next_ms]), (uint32_t)(((iter + 1) >> 2) & 1));
        allow = build_mask32(s_bits[next_ms], s_kstart[next_ms], blk_base, slot_bit, lim_key_p1);
      }
    }

    mbar_wait(smem_u32(&mb_dq_all_done), 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const float sc = p.sm_scale;
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const int c = w_n * 2 + ch;
      uint4* dst = reinterpret_cast<uint4*>(smem + (size_t)(c * 16384));
      float acc[32];
      tmem_ld_32x32b_x32(ta + TMEM_DQ + lane_off + (uint32_t)(w_n * 128 + ch * 64), acc);
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint4 v;
        v.x = pack_bf16x2(acc[g * 8 + 0] * sc, acc[g * 8 + 1] * sc);
        v.y = pack_bf16x2(acc[g * 8 + 2] * sc, acc[g * 8 + 3] * sc);
        v.z = pack_bf16x2(acc[g * 8 + 4] * sc, acc[g * 8 + 5] * sc);
        v.w = pack_bf16x2(acc[g * 8 + 6] * sc, acc[g * 8 + 7] * sc);
        dst[sw128_vec_off(q_row, g)] = v;
      }
      tmem_ld_32x32b_x32(ta + TMEM_DQ + lane_off + (uint32_t)(w_n * 128 + ch * 64 + 32), acc);
      #pragma unroll
      for (int g = 0; g < 4; ++g) {
        uint4 v;
        v.x = pack_bf16x2(acc[g * 8 + 0] * sc, acc[g * 8 + 1] * sc);
        v.y = pack_bf16x2(acc[g * 8 + 2] * sc, acc[g * 8 + 3] * sc);
        v.z = pack_bf16x2(acc[g * 8 + 4] * sc, acc[g * 8 + 5] * sc);
        v.w = pack_bf16x2(acc[g * 8 + 6] * sc, acc[g * 8 + 7] * sc);
        dst[sw128_vec_off(q_row, 4 + g)] = v;
      }
    }
  }
  // ROLE 2A: DEDICATED 4-WARP BRANCHLESS V-LOADER + METADATA PUBLISHER (warps 8..11, 128t — 4 blks/warp!)
  else if (warp < 12) {
    const int vw    = warp - 8; // 0..3
    const int k_sub = lane >> 3;
    const int v8    = lane & 7;
    const int b0    = vw * 4;

    uint32_t pv_f_mask = 0u;
    for (int iter = 0; iter < n_iters; ++iter) {
      const int st = iter & 1;
      const int ms = iter & 3;
      const uint32_t sm_v = smem_V0 + (uint32_t)(st * 32768);

      if (iter >= 2) {
        mbar_wait(smem_u32(&mb_v_free[st]), (pv_f_mask >> st) & 1u);
        pv_f_mask ^= (1u << st);
      }
      const int ent = lo + iter * NU + b0 + (lane & 3);
      const bool ok_l = (lane < 4) && (ent < hi);
      const int ks_l = ok_l ? p.Q_KEY_START[ent] : -4;
      // Each of the 4 V-loader warps publishes its own 4 metadata entries in parallel!
      if (lane < 4) {
        s_kstart[ms][b0 + lane] = ks_l;
        s_bits[ms][b0 + lane]   = ok_l ? (uint32_t)p.Q_BITS[ent] : 0u;
        mbar_arrive(smem_u32(&mb_meta_ready[ms]));
      }
      __syncwarp();
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int b = b0 + j;
        const int ks = __shfl_sync(0xFFFFFFFFu, ks_l, j);
        const int key = ks + k_sub;
        const int src_sz = (ks >= 0 && key < p.n_keys) ? 16 : 0;
        const size_t gbase = src_sz ? ((size_t)key * p.stride_vs + (size_t)kv_head * p.stride_vh) : 0;
        const bf16* src = p.V + gbase + (size_t)(v8 * 8);
        const uint32_t sw_b = sw128_vec_off(b * 4 + k_sub, v8) * 16u;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          cp_async_cg_16(sm_v + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
        }
      }
      cp_async_mbar_arrive(smem_u32(&mb_v_ready[st]));
    }
  }
  // ROLE 2B: DEDICATED 3-WARP K-LOADER — 3-STAGE sK[0..2] + ZERO-WAIT K[0]! (warps 12..14, 96t)
  else if (warp < 15) {
    const int kw    = warp - 12; // 0..2
    const int k_sub = lane >> 3;
    const int v8    = lane & 7;
    const int n_blks = (kw == 0) ? 6 : 5;

    uint32_t pk_f_mask = 0u;
    int st_k = 0;
    for (int iter = 0; iter < n_iters; ++iter) {
      if (iter == 1) {
        mbar_wait(smem_u32(&mb_q_in_tmem), 0u);
      } else if (iter >= 3) {
        mbar_wait(smem_u32(&mb_k_free[st_k]), (pk_f_mask >> st_k) & 1u);
        pk_f_mask ^= (1u << st_k);
      }
      const uint32_t sm_k = smem_K0 + (uint32_t)(st_k * 32768);
      const int ent_all = lo + iter * NU + lane;
      const int ks_all = (lane < NU && ent_all < hi) ? p.Q_KEY_START[ent_all] : -4;
      #pragma unroll
      for (int j = 0; j < 6; ++j) {
        if (j < n_blks) {
          const int b = kw + j * 3;
          const int ks = __shfl_sync(0xFFFFFFFFu, ks_all, b);
          const int key = ks + k_sub;
          const int src_sz = (ks >= 0 && key < p.n_keys) ? 16 : 0;
          const size_t gbase = src_sz ? ((size_t)key * p.stride_ks + (size_t)kv_head * p.stride_kh) : 0;
          const bf16* src = p.K + gbase + (size_t)(v8 * 8);
          const uint32_t sw_b = sw128_vec_off(b * 4 + k_sub, v8) * 16u;
          #pragma unroll
          for (int c = 0; c < 4; ++c) {
            cp_async_cg_16(sm_k + (uint32_t)(c * 8192) + sw_b, src + (size_t)(c * 64), src_sz);
          }
        }
      }
      cp_async_mbar_arrive(smem_u32(&mb_k_ready[st_k]));
      st_k = (st_k == 2) ? 0 : (st_k + 1);
    }
  }
  // ROLE 3: MMA WARP (warp 15)
  else {
    if (elect_one()) {
      uint32_t pv_r_mask = 0u;
      uint32_t pk_r_mask = 0u;
      uint32_t pk_f_mma  = 0u;

      mbar_wait(smem_u32(&mb_v_ready[0]), 0u); pv_r_mask ^= 1u;
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue_dp_64_ss(ta + TMEM_DP, smem_DO, smem_V0, smem_u32(&mb_v_free[0]), smem_u32(&mb_dp_done));

      mbar_wait(smem_u32(&mb_q_in_tmem), 0u);
      mbar_wait(smem_u32(&mb_k_ready[0]), 0u); pk_r_mask ^= 1u;
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      issue_qk_64_ts(ta + TMEM_QK, ta + TMEM_Q, smem_K0, smem_u32(&mb_qk_done));

      int st_k = 0;
      for (int iter = 0; iter < n_iters; ++iter) {
        const int st_v  = iter & 1;
        const int nst_v = st_v ^ 1;
        const int nst_k = (st_k == 2) ? 0 : (st_k + 1);
        const uint32_t par = (uint32_t)(iter & 1);

        if (iter + 1 < n_iters) {
          mbar_wait(smem_u32(&mb_dp_read), par);
          mbar_wait(smem_u32(&mb_v_ready[nst_v]), (pv_r_mask >> nst_v) & 1u);
          pv_r_mask ^= (1u << nst_v);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue_dp_64_ss(ta + TMEM_DP, smem_DO, smem_V0 + (uint32_t)(nst_v * 32768),
                         smem_u32(&mb_v_free[nst_v]), smem_u32(&mb_dp_done));
        }

        mbar_wait(smem_u32(&mb_ds_ready), par);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        issue_dq_64_ts(ta + TMEM_DQ, ta + TMEM_DS, smem_K0 + (uint32_t)(st_k * 32768),
                       (iter == 0) ? 0u : 1u, smem_u32(&mb_k_free[st_k]));

        if (iter + 1 < n_iters) {
          // P0-PTX-02: wait for DQ[iter] (128x256) to finish reading TMEM_DS before QK[iter+1] (128x64) writes aliased TMEM_QK
          mbar_wait(smem_u32(&mb_k_free[st_k]), (pk_f_mma >> st_k) & 1u);
          pk_f_mma ^= (1u << st_k);
          mbar_wait(smem_u32(&mb_k_ready[nst_k]), (pk_r_mask >> nst_k) & 1u);
          pk_r_mask ^= (1u << nst_k);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          issue_qk_64_ts(ta + TMEM_QK, ta + TMEM_Q, smem_K0 + (uint32_t)(nst_k * 32768), smem_u32(&mb_qk_done));
        }
        st_k = nst_k;
      }
      umma_commit(smem_u32(&mb_dq_all_done));
    }
  }

  __syncthreads();
  {
    const int r0 = warp * 4 + (lane >> 3);
    const int v8 = lane & 7;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int r = r0 + pass * 64;
      const int slot  = r / G_VAL;
      const int head  = kv_head * G_VAL + (r % G_VAL);
      const int query = tile * p.T_q + slot;
      if (slot < p.T_q && query < p.n_queries) {
        const size_t dq_base = (size_t)query * p.stride_dqs + (size_t)head * p.stride_dqh + (size_t)(v8 * 8);
        const uint32_t sw_v = sw128_vec_off(r, v8);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4* src = reinterpret_cast<const uint4*>(smem + (size_t)(c * 16384));
          *reinterpret_cast<uint4*>(p.DQ + dq_base + (size_t)(c * 64)) = src[sw_v];
        }
      }
    }
  }

  __syncthreads();
  if (warp == 0) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(ta));
  }
}

template <int G_VAL>
static int launch_dq_impl(const DQArgs& p, int n_q_tiles, int kv_heads, cudaStream_t stream) {
  const size_t sm = 229376u; // 224 KB
  static uint32_t sm_set_mask = 0u;
  int dev = 0;
  cudaGetDevice(&dev);
  if (!(sm_set_mask & (1u << (dev & 31)))) {
    cudaError_t e = cudaFuncSetAttribute(dq_kernel<G_VAL>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (e != cudaSuccess) { printf("[launcher] dq<%d> setAttr sm=%zu failed: %s\n", G_VAL, sm, cudaGetErrorString(e)); return -1; }
    sm_set_mask |= (1u << (dev & 31));
  }
  dq_kernel<G_VAL><<<dim3(n_q_tiles, kv_heads), 512, sm, stream>>>(p);
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int launch_dq(
    const bf16* Q, const bf16* K, const bf16* V, const bf16* DO,
    const float* LSE, const float* DELTA, bf16* DQ,
    const int* Q_OFFSETS, const int* Q_KEY_START, const int* Q_BITS, const int* Q_ORDER,
    const int* LAST_KEY,
    int64_t stride_qs, int64_t stride_qh,
    int64_t stride_ks, int64_t stride_kh,
    int64_t stride_vs, int64_t stride_vh,
    int64_t stride_dos, int64_t stride_doh,
    int64_t stride_dqs, int64_t stride_dqh,
    int n_queries, int n_keys,
    float qk_scale, float sm_scale,
    int HQ, int G, int T_q, int n_q_tiles, int kv_heads,
    cudaStream_t stream) {
  if (n_q_tiles <= 0 || kv_heads <= 0 || n_queries <= 0) return 0;
  if (T_q <= 0 || T_q > 32 || (G != 6 && G != 8 && G != 12) || T_q * G > 128 || kv_heads > 65535) return -6;
  if (((uintptr_t)Q & 15) != 0 || ((uintptr_t)K & 15) != 0 || ((uintptr_t)V & 15) != 0 ||
      ((uintptr_t)DO & 15) != 0 || ((uintptr_t)DQ & 15) != 0) return -7;
  if ((stride_qs & 7) != 0 || (stride_qh & 7) != 0 ||
      (stride_ks & 7) != 0 || (stride_kh & 7) != 0 ||
      (stride_vs & 7) != 0 || (stride_vh & 7) != 0 ||
      (stride_dos & 7) != 0 || (stride_doh & 7) != 0 ||
      (stride_dqs & 7) != 0 || (stride_dqh & 7) != 0) return -7;
  DQArgs p{};
  p.Q = Q; p.K = K; p.V = V; p.DO = DO;
  p.LSE = LSE; p.DELTA = DELTA; p.DQ = DQ;
  p.Q_OFFSETS = Q_OFFSETS; p.Q_KEY_START = Q_KEY_START; p.Q_BITS = Q_BITS; p.Q_ORDER = Q_ORDER;
  p.LAST_KEY = LAST_KEY;
  p.stride_qs = stride_qs; p.stride_qh = stride_qh;
  p.stride_ks = stride_ks; p.stride_kh = stride_kh;
  p.stride_vs = stride_vs; p.stride_vh = stride_vh;
  p.stride_dos = stride_dos; p.stride_doh = stride_doh;
  p.stride_dqs = stride_dqs; p.stride_dqh = stride_dqh;
  p.n_queries = n_queries; p.n_keys = n_keys;
  p.qk_scale = qk_scale; p.sm_scale = sm_scale;
  p.HQ = HQ; p.T_q = T_q; p.kv_heads = kv_heads;

  if (G == 6)  return launch_dq_impl<6>(p, n_q_tiles, kv_heads, stream);
  if (G == 8)  return launch_dq_impl<8>(p, n_q_tiles, kv_heads, stream);
  if (G == 12) return launch_dq_impl<12>(p, n_q_tiles, kv_heads, stream);
  printf("[launcher] dq unsupported G=%d\n", G);
  return -5;
}
