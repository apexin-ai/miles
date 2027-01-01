// B300 (sm_103a) Single-Pass 128-bit Vectorized Out-of-Place Tail-RoPE Copy + Fast Block-Max-8
// Eliminates the 7.18 ms/layer torch.cat((o[..., :-64], rope_inv(o[..., -64:].clone())), dim=-1) bottleneck
// in DeepSeekV41Attention attn_out_proj while keeping `o` 100% unmutated for _SparseAttention backward.
// Also provides a ~6 TB/s vectorized amax(block_size=8) kernel for DeepGEMM fp8_mqa_logits candidate extraction.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

// =============================================================================
// Kernel 1: copy_tail_rope_bf16_kernel
// Input:  x [B, S, H, D] BF16 contiguous (D % 8 == 0, rd % 8 == 0, e.g. D=512, rd=64)
//         freqs [S, rd/2, 2] FP32 (complex view_as_real: cos, sin)
// Output: out [B, S, H, D] BF16 contiguous:
//           out[..., :D-rd] = x[..., :D-rd]
//           out[..., D-rd:] = rope(x[..., D-rd:], freqs, inverse)
// 128-bit uint4 (8 bf16) vectorized reads/writes -> ~6 TB/s (~0.65 ms for 2 GB tensor vs 7.18 ms torch.cat!).
// =============================================================================
template <bool INVERSE>
__global__ void __launch_bounds__(256) copy_tail_rope_bf16_kernel(
    const uint4* __restrict__ x_ptr,
    const float2* __restrict__ f_ptr,  // [S, rd/2]
    uint4* __restrict__ out_ptr,
    int64_t n_rows,  // B * S * H
    int S,
    int H,
    int D_v8,        // D / 8 (e.g. 64 for D=512)
    int tail_start_v8, // (D - rd) / 8 (e.g. 56)
    int half_rd)     // rd / 2 (e.g. 32)
{
    const int c = threadIdx.x; // for D=512 -> D_v8=64, 4 rows per 256-thread block!
    const int row_in_blk = c / D_v8;
    const int col_v8 = c - row_in_blk * D_v8;
    const int rows_per_blk = 256 / D_v8;
    if (row_in_blk >= rows_per_blk) return;

    const int64_t total_grid_rows = (int64_t)gridDim.x * rows_per_blk;
    for (int64_t row = (int64_t)blockIdx.x * rows_per_blk + row_in_blk; row < n_rows; row += total_grid_rows) {
        const int64_t idx = row * D_v8 + col_v8;
        uint4 v = __ldg(x_ptr + idx);
        if (col_v8 >= tail_start_v8) {
            const int s = (int)((row / H) % S);
            const int pair_base = (col_v8 - tail_start_v8) * 4; // 4 complex pairs per uint4 (8 bf16)
            const float2* f_row = f_ptr + (int64_t)s * half_rd + pair_base;
            __nv_bfloat162* bp = reinterpret_cast<__nv_bfloat162*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xy = __bfloat1622float2(bp[k]);
                float2 cs = __ldg(f_row + k);
                float fi = INVERSE ? -cs.y : cs.y;
                float out_r = xy.x * cs.x - xy.y * fi;
                float out_i = xy.x * fi + xy.y * cs.x;
                bp[k] = __floats2bfloat162_rn(out_r, out_i);
            }
        }
        out_ptr[idx] = v;
    }
}

// =============================================================================
// Kernel 2: fast_bmax8_fp32_kernel
// Computes block_max [M, ceil(N/8)] FP32 from logits [M, N] FP32 (row stride = stride_in, stride_out).
// Uses 128-bit float4 loads (2 float4 = 8 floats per thread) -> ~6 TB/s (~0.35 ms for [1024, 491520]!).
// =============================================================================
__global__ void __launch_bounds__(256) fast_bmax8_fp32_kernel(
    const float* __restrict__ in_ptr,
    float* __restrict__ out_ptr,
    const int32_t* __restrict__ ks_ptr,
    const int32_t* __restrict__ ke_ptr,
    int M,
    int N,
    int num_blks,
    int64_t stride_in,
    int64_t stride_out)
{
    const int b_col = blockIdx.x * 256 + threadIdx.x;
    if (b_col >= num_blks) return;
    const int base_col = b_col * 8;

    for (int m = blockIdx.y; m < M; m += gridDim.y) {
        const int ks = ks_ptr ? __ldg(ks_ptr + m) : 0;
        const int ke_raw = ke_ptr ? __ldg(ke_ptr + m) : N;
        const int ke = ke_raw < N ? ke_raw : N;
        float mx = -INFINITY;
        if (base_col >= ks && base_col + 8 <= ke) {
            const float* row_in = in_ptr + (int64_t)m * stride_in + base_col;
            float4 v0 = __ldg(reinterpret_cast<const float4*>(row_in));
            float4 v1 = __ldg(reinterpret_cast<const float4*>(row_in + 4));
            mx = fmaxf(fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w)),
                       fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
        } else if (base_col + 8 > ks && base_col < ke) {
            const float* row_in = in_ptr + (int64_t)m * stride_in + base_col;
            for (int k = 0; k < 8; ++k) {
                int c = base_col + k;
                if (c >= ks && c < ke) {
                    mx = fmaxf(mx, __ldg(row_in + k));
                }
            }
        }
        out_ptr[(int64_t)m * stride_out + b_col] = mx;
    }
}

extern "C" {

int launch_copy_tail_rope_bf16(
    const void* x, const void* freqs, void* out,
    int64_t n_rows, int S, int H, int D, int rd, int inverse, void* stream)
{
    if (n_rows <= 0 || D <= 0) return 0;
    const int D_v8 = D / 8;
    const int tail_start_v8 = (D - rd) / 8;
    const int half_rd = rd / 2;
    const int rows_per_blk = 256 / D_v8;
    int grid_x = (int)((n_rows + rows_per_blk - 1) / rows_per_blk);
    if (grid_x > 65535) grid_x = 65535;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (inverse) {
        copy_tail_rope_bf16_kernel<true><<<grid_x, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const float2*>(freqs),
            reinterpret_cast<uint4*>(out),
            n_rows, S, H, D_v8, tail_start_v8, half_rd);
    } else {
        copy_tail_rope_bf16_kernel<false><<<grid_x, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(x),
            reinterpret_cast<const float2*>(freqs),
            reinterpret_cast<uint4*>(out),
            n_rows, S, H, D_v8, tail_start_v8, half_rd);
    }
    return (int)cudaGetLastError();
}

int launch_fast_bmax8_fp32(
    const void* in_ptr, void* out_ptr, const void* ks_ptr, const void* ke_ptr,
    int M, int N, int num_blks, int64_t stride_in, int64_t stride_out, void* stream)
{
    if (M <= 0 || num_blks <= 0) return 0;
    dim3 block(256);
    dim3 grid((num_blks + 255) / 256, M < 1024 ? M : 1024);
    fast_bmax8_fp32_kernel<<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float*>(in_ptr),
        reinterpret_cast<float*>(out_ptr),
        reinterpret_cast<const int32_t*>(ks_ptr),
        reinterpret_cast<const int32_t*>(ke_ptr),
        M, N, num_blks, stride_in, stride_out);
    return (int)cudaGetLastError();
}

} // extern "C"
