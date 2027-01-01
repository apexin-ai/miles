// Native uint4 + TF32 Tensor Core (mma.sync.m16n8k8) CUDA kernels for DSv4.1 mHC Proj + RMS Norm (FWD + BWD).
// Wave 19-C1 (dual-arch sm_90a Hopper + sm_103a Blackwell):
//   - FWD: 100% coalesced uint4 streaming loads of BF16 x [T, D] + L2-hot float4 loads of W [M<=32, D]
//          + on-the-fly FP32 sum(x^2) + TF32 mma.sync.m16n8k8 (zero SMEM transpose, zero spills).
//   - BWD: Single-pass split-T streaming BF16 x [T, D] -> TF32 mma.sync.m16n8k8 for BOTH dW and dx
//          + fused c[t]*x residual + 100% coalesced uint4 BF16 stores of dx (zero FP32 [T, D] HBM).
//
// Exact math matched to Megatron-Core HyperConnectionModule._projection_and_get_norm:
//   proj[t, m] = sum_d float(x[t, d]) * W[m, d]
//   rms[t]     = sqrt(sum_d float(x[t, d])^2) / sqrt(D)
//   r[t]       = 1.0f / (rms[t] + eps)
//   c[t]       = -dr[t] * r[t]^2 / (D * rms[t])   (computed on caller; 0 if rms[t] == 0)
//   dx[t, d]   = bf16(sum_m dproj[t, m] * W[m, d] + c[t] * float(x[t, d]))
//   dW[m, d]   = sum_t dproj[t, m] * float(x[t, d])

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t f32_to_tf32(float v) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(v));
  return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_cs_uint4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_uint4(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ float4 ld_ca_float4(const float4* ptr) {
  float4 v;
  asm volatile("ld.global.ca.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr));
  return v;
}

// ---------------------------------------------------------------------------
// FWD Kernel: 4 warps (128 threads) per CTA, 64 rows per CTA, D_TILE = 64, M <= 32
// ---------------------------------------------------------------------------

template <int N_TILES, bool D_ALIGNED8>
__global__ void __launch_bounds__(128, 4) mhc_proj_rms_fwd_uint4_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,  // [T, D] bf16
    const float* __restrict__ w_ptr,          // [M, D] fp32
    float* __restrict__ proj_ptr,             // [T, M] fp32
    float* __restrict__ r_ptr,                // [T] fp32
    float* __restrict__ rms_ptr,              // [T] fp32
    int T,
    int D,
    int M,
    float eps,
    float inv_sqrt_D) {
  constexpr int BLOCK_T = 64;
  constexpr int BLOCK_D = 64;
  constexpr int X_STRIDE = 72;  // 144B -> 16B aligned & bank-conflict free
  constexpr int W_STRIDE = 68;  // 272B -> 16B aligned & bank-conflict free

  __shared__ __nv_bfloat16 s_X[BLOCK_T][X_STRIDE];
  __shared__ float s_W[32][W_STRIDE];
  __shared__ float s_sum_sq[BLOCK_T];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int lid = lane & 3;
  const int t_cta = blockIdx.x * BLOCK_T;
  const int t_warp = warp_id * 16;

  if (tid < BLOCK_T) {
    s_sum_sq[tid] = 0.0f;
  }

  float acc[N_TILES][4];
  #pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    acc[nt][0] = 0.0f;
    acc[nt][1] = 0.0f;
    acc[nt][2] = 0.0f;
    acc[nt][3] = 0.0f;
  }

  // Track partial sum_sq for the 4 rows this thread loads in each D_TILE (128 threads x 4 uint4 = 512 uint4 = 64x64)
  // Thread layout for loading s_X[64][64]:
  //   c_chunk = tid & 7  (0..7 -> cols c_chunk*8 .. +7)
  //   r_base  = tid >> 3 (0..15 -> loads rows r_base + 0, 16, 32, 48)
  const int c_chunk = tid & 7;
  const int r_base = tid >> 3;
  float row_sq[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int d0 = 0; d0 < D; d0 += BLOCK_D) {
    // 1. Cooperatively load x[t_cta..t_cta+63][d0..d0+63] into s_X with uint4 streaming loads + accumulate sum_sq
    const int col = d0 + (c_chunk << 3);
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int lr = r_base + (ri << 4);
      const int gr = t_cta + lr;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < T) {
        if constexpr (D_ALIGNED8) {
          if (col + 8 <= D) {
            v = ld_cs_uint4(reinterpret_cast<const uint4*>(x_ptr + (size_t)gr * D + col));
          }
        } else {
          __nv_bfloat16 tmp[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            tmp[j] = (col + j < D) ? x_ptr[(size_t)gr * D + col + j] : __float2bfloat16(0.0f);
          }
          memcpy(&v, tmp, sizeof(v));
        }
      }
      *reinterpret_cast<uint4*>(&s_X[lr][c_chunk << 3]) = v;

      // Accumulate FP32 sum(x^2) directly from registers (zero extra SMEM traffic)
      __nv_bfloat162 b0, b1, b2, b3;
      memcpy(&b0, &v.x, sizeof(b0));
      memcpy(&b1, &v.y, sizeof(b1));
      memcpy(&b2, &v.z, sizeof(b2));
      memcpy(&b3, &v.w, sizeof(b3));
      const float2 f0 = __bfloat1622float2(b0);
      const float2 f1 = __bfloat1622float2(b1);
      const float2 f2 = __bfloat1622float2(b2);
      const float2 f3 = __bfloat1622float2(b3);
      row_sq[ri] = fmaf(f0.x, f0.x, row_sq[ri]);
      row_sq[ri] = fmaf(f0.y, f0.y, row_sq[ri]);
      row_sq[ri] = fmaf(f1.x, f1.x, row_sq[ri]);
      row_sq[ri] = fmaf(f1.y, f1.y, row_sq[ri]);
      row_sq[ri] = fmaf(f2.x, f2.x, row_sq[ri]);
      row_sq[ri] = fmaf(f2.y, f2.y, row_sq[ri]);
      row_sq[ri] = fmaf(f3.x, f3.x, row_sq[ri]);
      row_sq[ri] = fmaf(f3.y, f3.y, row_sq[ri]);
    }

    // 2. Cooperatively load W[0..N_TILES*8-1][d0..d0+63] via L2-cached float4 (16 float4 per row)
    // 128 threads -> 8 rows per pass, 16 threads per row (c4 = tid & 15, r_step = tid >> 4)
    const int wc4 = tid & 15;
    const int wr_base = tid >> 4;
    const int wcol = d0 + (wc4 << 2);
    const int m_lim = N_TILES * 8;
    #pragma unroll
    for (int wr = wr_base; wr < m_lim; wr += 8) {
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (wr < M) {
        if constexpr (D_ALIGNED8) {
          if (wcol + 4 <= D) {
            wv = ld_ca_float4(reinterpret_cast<const float4*>(w_ptr + (size_t)wr * D + wcol));
          }
        } else {
          wv.x = (wcol + 0 < D) ? w_ptr[(size_t)wr * D + wcol + 0] : 0.0f;
          wv.y = (wcol + 1 < D) ? w_ptr[(size_t)wr * D + wcol + 1] : 0.0f;
          wv.z = (wcol + 2 < D) ? w_ptr[(size_t)wr * D + wcol + 2] : 0.0f;
          wv.w = (wcol + 3 < D) ? w_ptr[(size_t)wr * D + wcol + 3] : 0.0f;
        }
      }
      *reinterpret_cast<float4*>(&s_W[wr][wc4 << 2]) = wv;
    }

    __syncthreads();

    // 3. TF32 Tensor Core MMA: 8 k-steps of m16n8k8 x N_TILES
    #pragma unroll
    for (int k0 = 0; k0 < BLOCK_D; k0 += 8) {
      const uint32_t a0 = f32_to_tf32(__bfloat162float(s_X[t_warp + gid][k0 + lid]));
      const uint32_t a1 = f32_to_tf32(__bfloat162float(s_X[t_warp + gid + 8][k0 + lid]));
      const uint32_t a2 = f32_to_tf32(__bfloat162float(s_X[t_warp + gid][k0 + lid + 4]));
      const uint32_t a3 = f32_to_tf32(__bfloat162float(s_X[t_warp + gid + 8][k0 + lid + 4]));

      #pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int n_row = nt * 8 + gid;
        const uint32_t b0 = f32_to_tf32(s_W[n_row][k0 + lid]);
        const uint32_t b1 = f32_to_tf32(s_W[n_row][k0 + lid + 4]);
        mma_m16n8k8_tf32(
            acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
            a0, a1, a2, a3, b0, b1);
      }
    }

    __syncthreads();
  }

  // Reduce row_sq across the 8 threads (c_chunk = 0..7) sharing each row (all within same warp!)
  #pragma unroll
  for (int ri = 0; ri < 4; ++ri) {
    float s = row_sq[ri];
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    if (c_chunk == 0) {
      s_sum_sq[r_base + (ri << 4)] = s;
    }
  }
  __syncthreads();

  // Write r and rms (64 threads write 64 rows)
  if (tid < BLOCK_T) {
    const int gr = t_cta + tid;
    if (gr < T) {
      const float rms = sqrtf(s_sum_sq[tid]) * inv_sqrt_D;
      rms_ptr[gr] = rms;
      r_ptr[gr] = 1.0f / (rms + eps);
    }
  }

  // Write proj[t, 0..M-1] directly from MMA accumulators
  const int r0 = t_cta + t_warp + gid;
  const int r1 = r0 + 8;
  #pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int m0 = nt * 8 + lid * 2;
    const int m1 = m0 + 1;
    if (r0 < T) {
      if (m0 < M) proj_ptr[(size_t)r0 * M + m0] = acc[nt][0];
      if (m1 < M) proj_ptr[(size_t)r0 * M + m1] = acc[nt][1];
    }
    if (r1 < T) {
      if (m0 < M) proj_ptr[(size_t)r1 * M + m0] = acc[nt][2];
      if (m1 < M) proj_ptr[(size_t)r1 * M + m1] = acc[nt][3];
    }
  }
}

// ---------------------------------------------------------------------------
// BWD Kernel: Single-pass fused dx (BF16 uint4 store) + split-T dw_part (FP32)
// 4 warps (128 threads) per CTA, D_TILE = 64, T_TILE = 64, M <= 32
// Grid: (cdiv(D, 64), split_t) — pid_d inner so dproj stays L2-resident
// ---------------------------------------------------------------------------

template <int M_TILES, bool NEED_DX, bool NEED_DW, bool D_ALIGNED8>
__global__ void __launch_bounds__(128, 3) mhc_proj_rms_bwd_uint4_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,     // [T, D] bf16
    const float* __restrict__ w_ptr,             // [M, D] fp32
    const float* __restrict__ dproj_ptr,         // [T, M] fp32
    const float* __restrict__ c_ptr,             // [T] fp32
    __nv_bfloat16* __restrict__ dx_ptr,          // [T, D] bf16
    float* __restrict__ dw_part_ptr,             // [split_t, M, D] fp32
    int T,
    int D,
    int M,
    int rows_per_split) {
  constexpr int BLOCK_T = 64;
  constexpr int BLOCK_D = 64;
  constexpr int X_STRIDE = 72;
  constexpr int W_STRIDE = 68;
  constexpr int DP_STRIDE = 36;

  __shared__ __nv_bfloat16 s_X[BLOCK_T][X_STRIDE];
  __shared__ float s_W[32][W_STRIDE];
  __shared__ float s_dproj[BLOCK_T][DP_STRIDE];
  __shared__ float s_c[BLOCK_T];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int lid = lane & 3;

  const int d0 = blockIdx.x * BLOCK_D;
  const int sid = blockIdx.y;
  const int t_start = sid * rows_per_split;
  const int t_end = min(t_start + rows_per_split, T);

  // Load W[0..M-1][d0..d0+63] ONCE per CTA into s_W
  if constexpr (NEED_DX) {
    const int wc4 = tid & 15;
    const int wr_base = tid >> 4;
    const int wcol = d0 + (wc4 << 2);
    #pragma unroll
    for (int wr = wr_base; wr < 32; wr += 8) {
      float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (wr < M) {
        if constexpr (D_ALIGNED8) {
          if (wcol + 4 <= D) {
            wv = ld_ca_float4(reinterpret_cast<const float4*>(w_ptr + (size_t)wr * D + wcol));
          }
        } else {
          wv.x = (wcol + 0 < D) ? w_ptr[(size_t)wr * D + wcol + 0] : 0.0f;
          wv.y = (wcol + 1 < D) ? w_ptr[(size_t)wr * D + wcol + 1] : 0.0f;
          wv.z = (wcol + 2 < D) ? w_ptr[(size_t)wr * D + wcol + 2] : 0.0f;
          wv.w = (wcol + 3 < D) ? w_ptr[(size_t)wr * D + wcol + 3] : 0.0f;
        }
      }
      *reinterpret_cast<float4*>(&s_W[wr][wc4 << 2]) = wv;
    }
  }

  // dW accumulators: each of the 4 warps owns 16 columns (2 n=8 tiles) x M_TILES (m=16 tiles)
  float dw_acc[M_TILES][2][4];
  if constexpr (NEED_DW) {
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        dw_acc[mt][nt][0] = 0.0f;
        dw_acc[mt][nt][1] = 0.0f;
        dw_acc[mt][nt][2] = 0.0f;
        dw_acc[mt][nt][3] = 0.0f;
      }
    }
  }

  const int c_chunk = tid & 7;
  const int r_base = tid >> 3;
  const int x_col = d0 + (c_chunk << 3);

  for (int t0 = t_start; t0 < t_end; t0 += BLOCK_T) {
    // 1. Load x[t0..t0+63][d0..d0+63] into s_X (100% coalesced uint4 streaming)
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int lr = r_base + (ri << 4);
      const int gr = t0 + lr;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (gr < t_end) {
        if constexpr (D_ALIGNED8) {
          if (x_col + 8 <= D) {
            v = ld_cs_uint4(reinterpret_cast<const uint4*>(x_ptr + (size_t)gr * D + x_col));
          }
        } else {
          __nv_bfloat16 tmp[8];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            tmp[j] = (x_col + j < D) ? x_ptr[(size_t)gr * D + x_col + j] : __float2bfloat16(0.0f);
          }
          memcpy(&v, tmp, sizeof(v));
        }
      }
      *reinterpret_cast<uint4*>(&s_X[lr][c_chunk << 3]) = v;
    }

    // 2. Load dproj[t0..t0+63][0..31] into s_dproj (128 threads: 16 elems per thread = 64*32)
    // Layout: row_idx = tid >> 2 (0..31 -> loads rows +0 and +32), m_chunk = tid & 3 (0..3 -> 8 floats)
    const int dp_r = tid >> 2;
    const int dp_m0 = (tid & 3) << 3;
    #pragma unroll
    for (int rp = 0; rp < 2; ++rp) {
      const int lr = dp_r + (rp << 5);
      const int gr = t0 + lr;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int mc = dp_m0 + j;
        s_dproj[lr][mc] = (gr < t_end && mc < M) ? dproj_ptr[(size_t)gr * M + mc] : 0.0f;
      }
    }

    if constexpr (NEED_DX) {
      if (tid < BLOCK_T) {
        const int gr = t0 + tid;
        s_c[tid] = (gr < t_end) ? c_ptr[gr] : 0.0f;
      }
    }

    __syncthreads();

    // 3. Accumulate dW += dproj^T @ X (using s_X before dx overwrites s_X!)
    if constexpr (NEED_DW) {
      const int d_warp = warp_id * 16;
      #pragma unroll
      for (int k0 = 0; k0 < BLOCK_T; k0 += 8) {
        // Load B = X[k0..k0+7][d_warp..d_warp+15] (2 n=8 tiles)
        const uint32_t b0_0 = f32_to_tf32(__bfloat162float(s_X[k0 + lid][d_warp + gid]));
        const uint32_t b1_0 = f32_to_tf32(__bfloat162float(s_X[k0 + lid + 4][d_warp + gid]));
        const uint32_t b0_1 = f32_to_tf32(__bfloat162float(s_X[k0 + lid][d_warp + 8 + gid]));
        const uint32_t b1_1 = f32_to_tf32(__bfloat162float(s_X[k0 + lid + 4][d_warp + 8 + gid]));

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m0 = mt * 16;
          const uint32_t a0 = f32_to_tf32(s_dproj[k0 + lid][m0 + gid]);
          const uint32_t a1 = f32_to_tf32(s_dproj[k0 + lid][m0 + gid + 8]);
          const uint32_t a2 = f32_to_tf32(s_dproj[k0 + lid + 4][m0 + gid]);
          const uint32_t a3 = f32_to_tf32(s_dproj[k0 + lid + 4][m0 + gid + 8]);

          mma_m16n8k8_tf32(
              dw_acc[mt][0][0], dw_acc[mt][0][1], dw_acc[mt][0][2], dw_acc[mt][0][3],
              a0, a1, a2, a3, b0_0, b1_0);
          mma_m16n8k8_tf32(
              dw_acc[mt][1][0], dw_acc[mt][1][1], dw_acc[mt][1][2], dw_acc[mt][1][3],
              a0, a1, a2, a3, b0_1, b1_1);
        }
      }
      if constexpr (NEED_DX) {
        __syncthreads();  // Wait until all warps finish reading s_X before dx overwrites it
      }
    }

    // 4. Compute dx = dproj @ W + c * x, write into s_X, then 100% coalesced uint4 store to dx_ptr
    if constexpr (NEED_DX) {
      const int t_warp = warp_id * 16;
      const int k_m_lim = M_TILES * 16;  // 16 or 32 (2 or 4 k=8 steps)
      const float c0 = s_c[t_warp + gid];
      const float c1 = s_c[t_warp + gid + 8];

      // Process 64 columns in 2 halves of 32 columns (4 n=8 tiles per half -> only 16 acc regs!)
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int col_base = half * 32;
        float dx_acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          dx_acc[nt][0] = 0.0f;
          dx_acc[nt][1] = 0.0f;
          dx_acc[nt][2] = 0.0f;
          dx_acc[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int k0 = 0; k0 < k_m_lim; k0 += 8) {
          if (k0 < M) {
            const uint32_t a0 = f32_to_tf32(s_dproj[t_warp + gid][k0 + lid]);
            const uint32_t a1 = f32_to_tf32(s_dproj[t_warp + gid + 8][k0 + lid]);
            const uint32_t a2 = f32_to_tf32(s_dproj[t_warp + gid][k0 + lid + 4]);
            const uint32_t a3 = f32_to_tf32(s_dproj[t_warp + gid + 8][k0 + lid + 4]);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
              const int n_col = col_base + nt * 8 + gid;
              const uint32_t b0 = f32_to_tf32(s_W[k0 + lid][n_col]);
              const uint32_t b1 = f32_to_tf32(s_W[k0 + lid + 4][n_col]);
              mma_m16n8k8_tf32(
                  dx_acc[nt][0], dx_acc[nt][1], dx_acc[nt][2], dx_acc[nt][3],
                  a0, a1, a2, a3, b0, b1);
            }
          }
        }

        // Fuse + c[t] * x[t, d] and write bf16 back into s_X (disjoint rows per warp -> no intra-warp race)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int c_l0 = col_base + nt * 8 + lid * 2;
          const int c_l1 = c_l0 + 1;
          const int lr0 = t_warp + gid;
          const int lr1 = lr0 + 8;
          const float x00 = __bfloat162float(s_X[lr0][c_l0]);
          const float x01 = __bfloat162float(s_X[lr0][c_l1]);
          const float x10 = __bfloat162float(s_X[lr1][c_l0]);
          const float x11 = __bfloat162float(s_X[lr1][c_l1]);
          s_X[lr0][c_l0] = __float2bfloat16_rn(fmaf(c0, x00, dx_acc[nt][0]));
          s_X[lr0][c_l1] = __float2bfloat16_rn(fmaf(c0, x01, dx_acc[nt][1]));
          s_X[lr1][c_l0] = __float2bfloat16_rn(fmaf(c1, x10, dx_acc[nt][2]));
          s_X[lr1][c_l1] = __float2bfloat16_rn(fmaf(c1, x11, dx_acc[nt][3]));
        }
      }

      __syncthreads();

      // 100% coalesced uint4 streaming store from s_X to dx_ptr
      #pragma unroll
      for (int ri = 0; ri < 4; ++ri) {
        const int lr = r_base + (ri << 4);
        const int gr = t0 + lr;
        if (gr < t_end) {
          const uint4 v = *reinterpret_cast<const uint4*>(&s_X[lr][c_chunk << 3]);
          if constexpr (D_ALIGNED8) {
            if (x_col + 8 <= D) {
              st_cs_uint4(reinterpret_cast<uint4*>(dx_ptr + (size_t)gr * D + x_col), v);
            }
          } else {
            __nv_bfloat16 tmp[8];
            memcpy(tmp, &v, sizeof(v));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (x_col + j < D) {
                dx_ptr[(size_t)gr * D + x_col + j] = tmp[j];
              }
            }
          }
        }
      }
    }

    __syncthreads();
  }

  // Write partial dW[sid, 0..M-1, d0..d0+63]
  if constexpr (NEED_DW) {
    const int d_warp = d0 + warp_id * 16;
    const size_t part_off = (size_t)sid * (size_t)M * (size_t)D;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      const int m0 = mt * 16 + gid;
      const int m1 = m0 + 8;
      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int dc0 = d_warp + nt * 8 + lid * 2;
        const int dc1 = dc0 + 1;
        if (m0 < M) {
          if (dc0 < D) dw_part_ptr[part_off + (size_t)m0 * D + dc0] = dw_acc[mt][nt][0];
          if (dc1 < D) dw_part_ptr[part_off + (size_t)m0 * D + dc1] = dw_acc[mt][nt][1];
        }
        if (m1 < M) {
          if (dc0 < D) dw_part_ptr[part_off + (size_t)m1 * D + dc0] = dw_acc[mt][nt][2];
          if (dc1 < D) dw_part_ptr[part_off + (size_t)m1 * D + dc1] = dw_acc[mt][nt][3];
        }
      }
    }
  }
}

extern "C" int launch_mhc_proj_rms_fwd_uint4(
    const void* x_ptr,
    const float* w_ptr,
    float* proj_ptr,
    float* r_ptr,
    float* rms_ptr,
    int T,
    int D,
    int M,
    float eps,
    cudaStream_t stream) {
  if (T <= 0 || D <= 0 || M <= 0 || M > 32) return (T <= 0) ? 0 : -1;
  const int grid = (T + 63) / 64;
  const float inv_sqrt_D = 1.0f / sqrtf((float)D);
  const bool aligned8 = ((D & 7) == 0) && (((uintptr_t)x_ptr & 15) == 0) && (((uintptr_t)w_ptr & 15) == 0);
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr);

  if (M <= 24) {
    if (aligned8) {
      mhc_proj_rms_fwd_uint4_kernel<3, true><<<grid, 128, 0, stream>>>(
          xb, w_ptr, proj_ptr, r_ptr, rms_ptr, T, D, M, eps, inv_sqrt_D);
    } else {
      mhc_proj_rms_fwd_uint4_kernel<3, false><<<grid, 128, 0, stream>>>(
          xb, w_ptr, proj_ptr, r_ptr, rms_ptr, T, D, M, eps, inv_sqrt_D);
    }
  } else {
    if (aligned8) {
      mhc_proj_rms_fwd_uint4_kernel<4, true><<<grid, 128, 0, stream>>>(
          xb, w_ptr, proj_ptr, r_ptr, rms_ptr, T, D, M, eps, inv_sqrt_D);
    } else {
      mhc_proj_rms_fwd_uint4_kernel<4, false><<<grid, 128, 0, stream>>>(
          xb, w_ptr, proj_ptr, r_ptr, rms_ptr, T, D, M, eps, inv_sqrt_D);
    }
  }
  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

extern "C" int launch_mhc_proj_rms_bwd_uint4(
    const void* x_ptr,
    const float* w_ptr,
    const float* dproj_ptr,
    const float* c_ptr,
    void* dx_ptr,
    float* dw_part_ptr,
    int T,
    int D,
    int M,
    int split_t,
    int rows_per_split,
    int need_dx,
    int need_dw,
    cudaStream_t stream) {
  if (T <= 0 || D <= 0 || M <= 0 || M > 32 || split_t <= 0) return (T <= 0) ? 0 : -1;
  if (!need_dx && !need_dw) return 0;

  const dim3 grid((D + 63) / 64, split_t, 1);
  const bool aligned8 = ((D & 7) == 0)
      && (((uintptr_t)x_ptr & 15) == 0)
      && (((uintptr_t)w_ptr & 15) == 0)
      && (!need_dx || (((uintptr_t)dx_ptr & 15) == 0));
  const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
  auto* dxb = reinterpret_cast<__nv_bfloat16*>(dx_ptr);

#define LAUNCH_BWD(MT, DX, DW, AL)                                                                 \
  mhc_proj_rms_bwd_uint4_kernel<MT, DX, DW, AL><<<grid, 128, 0, stream>>>(                         \
      xb, w_ptr, dproj_ptr, c_ptr, dxb, dw_part_ptr, T, D, M, rows_per_split)

  if (M <= 16) {
    if (need_dx && need_dw) {
      if (aligned8) LAUNCH_BWD(1, true, true, true);
      else LAUNCH_BWD(1, true, true, false);
    } else if (need_dx) {
      if (aligned8) LAUNCH_BWD(1, true, false, true);
      else LAUNCH_BWD(1, true, false, false);
    } else {
      if (aligned8) LAUNCH_BWD(1, false, true, true);
      else LAUNCH_BWD(1, false, true, false);
    }
  } else {
    if (need_dx && need_dw) {
      if (aligned8) LAUNCH_BWD(2, true, true, true);
      else LAUNCH_BWD(2, true, true, false);
    } else if (need_dx) {
      if (aligned8) LAUNCH_BWD(2, true, false, true);
      else LAUNCH_BWD(2, true, false, false);
    } else {
      if (aligned8) LAUNCH_BWD(2, false, true, true);
      else LAUNCH_BWD(2, false, true, false);
    }
  }
#undef LAUNCH_BWD

  return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}
