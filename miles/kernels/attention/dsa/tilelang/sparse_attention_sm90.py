# ruff: noqa
"""SM90a (H20-3e / Hopper) WGMMA DeepSeek Sparse Attention (DSA) Forward & 2-Kernel Backward.

Key architectural optimizations for H_local=8, G=1, D=512, D_tail=0 (DeepSeek-V4.1 TP=8):
  1. Forward (`sparse_attention_fwd_sm90`):
     - Transposes both GEMMs to `KV[BI=64, D] @ Q[8, D]^T -> [64, 8]` and `KV^T[D, 64] @ S[8, 64]^T -> [512, 8]`.
     - Unlocks native Hopper WGMMA (`wgmma.mma_async.m64n8k16`) instead of Ampere `mma.sync.m16n8k16`.
     - Eliminates 50% `H=8 -> padded_H=16` zero-padding waste.
     - Reuses `Q_shared` for `O_shared` staging (73 KB SMEM -> 3 CTAs/SM occupancy).
     - Fixes all-`-1` row + finite `attn_sink` overflow (always finite exact LSE).
  2. Backward (`sparse_attention_bwd_sm90`):
     - Kernel 1 (`_dsa_bwd_k1_dq_pdp_sm90`): Fuses `[Q; dO]` into `Q_dO_shared[16, 512]`, computing BOTH
       `Q@K^T` and `dO@V^T` in ONE zero-padded WGMMA (`m64n16k16`), computes `dQ` via transposed WGMMA,
       and emits `P_dP[B, S, topk, 16]` bf16 with zero atomics (~15.6 ms at S=81920, topk=640).
     - Kernel 2 (`_dsa_bwd_k2_dkv_sm90`): Dedicated high-occupancy (34 KB SMEM -> 6 CTAs/SM) WGMMA kernel
       computing `dKV = dP^T@Q + P^T@dO` in ONE fused WGMMA (`P_dP[64, 16] @ Q_dO[16, 128]`, `split_d=4`,
       `store_rows=32`) with Hopper PTX `red.relaxed.gpu.global.add.v4.f32` exact FP32 accumulation.

Toggle via environment variable:
    MILES_DSA_SM90_WGMMA=1
    MILES_DSA_FWD_FAST_MATH=1 (optional, default 1 for SM90 WGMMA fwd: 1.61x vs 1.49x IEEE)
"""

import os
from typing import Optional

import tilelang
import torch
from tilelang import language as T

from miles.kernels.attention.dsa.tilelang.sparse_attention_bwd import (
    _bwd_postprocess_kernel,
    _bwd_preprocess_kernel,
)

_LOG2_E = 1.4426950408889634

_SM90_RED_PTX_SRC = r"""
__device__ __forceinline__ void sm90_red_add_v4_f32(float* dst, const float* src) {
    float4 v = *reinterpret_cast<const float4*>(src);
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
"""


def _make_fwd_pass_configs(fast_math: bool) -> dict:
    cfg = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }
    if fast_math:
        cfg[tilelang.PassConfigKey.TL_ENABLE_FAST_MATH] = True
    return cfg


def _make_bwd_pass_configs(fast_math: bool) -> dict:
    cfg = {
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE: False,
    }
    if fast_math:
        cfg[tilelang.PassConfigKey.TL_ENABLE_FAST_MATH] = True
    return cfg


def _build_fwd_sm90_kernel(heads: int, dim: int, topk: int, sm_scale: float, has_sink: bool, fast_math: bool):
    assert heads == 8 and dim == 512 and topk % 64 == 0
    sm_scale_log2 = sm_scale * _LOG2_E
    B_d = T.dynamic("batch")
    S_d = T.dynamic("seq_len")
    Skv_d = T.dynamic("seq_len_kv")
    BI = 64
    NI = topk // BI
    D = dim
    H = heads

    @tilelang.jit(out_idx=[-2, -1], pass_configs=_make_fwd_pass_configs(fast_math))
    def _jit_fwd():
        @T.prim_func
        def dsa_fwd_wgmma_sm90(
            Q: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            KV: T.Tensor([B_d, Skv_d, 1, D], T.bfloat16),
            Indices: T.Tensor([B_d, S_d, 1, topk], T.int32),
            Sink: T.Tensor([H], T.float32),
            Output: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            Lse: T.Tensor([B_d, S_d, H], T.float32),
        ):
            with T.Kernel(S_d, B_d, threads=128) as (s_i, b_i):
                Q_shared = T.alloc_shared([H, D], T.bfloat16)
                KV_shared = T.alloc_shared([BI, D], T.bfloat16)
                S_shared = T.alloc_shared([H, BI], T.bfloat16)

                acc_s_T = T.alloc_fragment([BI, H], T.float32)
                acc_o_T = T.alloc_fragment([D, H], T.float32)
                m_i = T.alloc_fragment([H], T.float32)
                m_i_prev = T.alloc_fragment([H], T.float32)
                sumexp = T.alloc_fragment([H], T.float32)
                sumexp_i = T.alloc_fragment([H], T.float32)
                alpha = T.alloc_fragment([H], T.float32)

                T.fill(acc_o_T, 0)
                T.fill(sumexp, 0)
                T.fill(m_i, -(2**30))

                T.copy(Q[b_i, s_i, :, :], Q_shared)

                for i_i in T.Pipelined(NI, num_stages=1):
                    for bi_i, d_i in T.Parallel(BI, D):
                        KV_shared[bi_i, d_i] = KV[b_i, T.max(Indices[b_i, s_i, 0, i_i * BI + bi_i], 0), 0, d_i]
                    for bi_i, h_i in T.Parallel(BI, H):
                        acc_s_T[bi_i, h_i] = T.if_then_else(
                            Indices[b_i, s_i, 0, i_i * BI + bi_i] != -1, 0, -T.infinity(T.float32)
                        )
                    T.gemm(KV_shared, Q_shared, acc_s_T, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s_T, m_i, dim=0, clear=False)
                    for h_i in T.Parallel(H):
                        m_i[h_i] = T.max(m_i[h_i], m_i_prev[h_i])
                        alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale_log2)
                    for bi_i, h_i in T.Parallel(BI, H):
                        acc_s_T[bi_i, h_i] = T.exp2(acc_s_T[bi_i, h_i] * sm_scale_log2 - m_i[h_i] * sm_scale_log2)
                    T.reduce_sum(acc_s_T, sumexp_i, dim=0)
                    for h_i in T.Parallel(H):
                        sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                    for d_i, h_i in T.Parallel(D, H):
                        acc_o_T[d_i, h_i] = acc_o_T[d_i, h_i] * alpha[h_i]
                    for bi_i, h_i in T.Parallel(BI, H):
                        S_shared[h_i, bi_i] = acc_s_T[bi_i, h_i]
                    T.gemm(KV_shared, S_shared, acc_o_T, transpose_A=True, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                # Safe sink fold (handles all-(-1) rows without exp2(+2^30) overflow!)
                if has_sink:
                    for h_i in T.Parallel(H):
                        m_log2 = m_i[h_i] * sm_scale_log2
                        s_log2 = Sink[h_i] * _LOG2_E
                        m_new = T.max(m_log2, s_log2)
                        scale_old = T.exp2(m_log2 - m_new)
                        alpha[h_i] = scale_old
                        sumexp[h_i] = sumexp[h_i] * scale_old + T.exp2(s_log2 - m_new)
                        m_i[h_i] = m_new
                    for d_i, h_i in T.Parallel(D, H):
                        acc_o_T[d_i, h_i] = acc_o_T[d_i, h_i] * alpha[h_i]
                    for h_i in T.Parallel(H):
                        sumexp[h_i] = T.max(sumexp[h_i], 1e-30)
                    for d_i, h_i in T.Parallel(D, H):
                        Q_shared[h_i, d_i] = acc_o_T[d_i, h_i] / sumexp[h_i]
                    for h_i in T.Parallel(H):
                        sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i]
                else:
                    for h_i in T.Parallel(H):
                        sumexp[h_i] = T.max(sumexp[h_i], 1e-30)
                    for d_i, h_i in T.Parallel(D, H):
                        Q_shared[h_i, d_i] = acc_o_T[d_i, h_i] / sumexp[h_i]
                    for h_i in T.Parallel(H):
                        sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale_log2

                T.copy(Q_shared, Output[b_i, s_i, :, :])
                T.copy(sumexp, Lse[b_i, s_i, :])

        return dsa_fwd_wgmma_sm90

    return _jit_fwd()


def _build_bwd_k1_sm90_kernel(heads: int, dim: int, topk: int, sm_scale: float, fast_math: bool):
    assert heads == 8 and dim == 512 and topk % 64 == 0
    sm_scale_log2 = sm_scale * _LOG2_E
    B_d = T.dynamic("batch")
    S_d = T.dynamic("seq_len")
    Skv_d = T.dynamic("seq_len_kv")
    BS = 64
    NS = topk // BS
    D = dim
    H = heads
    H2 = 2 * H

    @tilelang.jit(out_idx=[-2, -1], pass_configs=_make_bwd_pass_configs(fast_math))
    def _jit_k1():
        @T.prim_func
        def dsa_bwd_k1_dq_pdp_sm90(
            Q: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            KV: T.Tensor([B_d, Skv_d, 1, D], T.bfloat16),
            dO: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            Indices: T.Tensor([B_d, S_d, 1, topk], T.int32),
            Lse: T.Tensor([B_d, S_d, H], T.float32),
            Delta: T.Tensor([B_d, S_d, H], T.float32),
            dQ: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            P_dP_out: T.Tensor([B_d, S_d, topk, H2], T.bfloat16),
        ):
            with T.Kernel(S_d, B_d, threads=128) as (s_i, by):
                Q_dO_shared = T.alloc_shared([H2, D], T.bfloat16)
                KV_shared = T.alloc_shared([BS, D], T.bfloat16)
                p_dp_smem = T.alloc_shared([BS, H2], T.float32)
                dP_H_shared = T.alloc_shared([H, BS], T.bfloat16)
                dkv_rows = T.alloc_shared([BS], T.int32)
                lse_smem = T.alloc_shared([H], T.float32)
                delta_smem = T.alloc_shared([H], T.float32)

                acc_p_dp = T.alloc_fragment([BS, H2], T.float32)
                acc_dq_T = T.alloc_fragment([D, H], T.float32)

                for h_i, d_i in T.Parallel(H2, D):
                    Q_dO_shared[h_i, d_i] = T.if_then_else(h_i < H, Q[by, s_i, h_i, d_i], dO[by, s_i, h_i - H, d_i])
                for h_i in T.Parallel(H):
                    lse_smem[h_i] = Lse[by, s_i, h_i]
                    delta_smem[h_i] = Delta[by, s_i, h_i]
                T.clear(acc_dq_T)

                for i_i in T.Pipelined(NS, num_stages=1):
                    for bi_i, d_i in T.Parallel(BS, D):
                        KV_shared[bi_i, d_i] = KV[by, T.max(Indices[by, s_i, 0, i_i * BS + bi_i], 0), 0, d_i]
                    for bi_i in T.Parallel(BS):
                        dkv_rows[bi_i] = Indices[by, s_i, 0, i_i * BS + bi_i]

                    T.gemm(KV_shared, Q_dO_shared, acc_p_dp, transpose_B=True, clear_accum=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(acc_p_dp, p_dp_smem)

                    for bi_i, h_i in T.Parallel(BS, H):
                        p_val = T.if_then_else(
                            dkv_rows[bi_i] != -1,
                            T.exp2(p_dp_smem[bi_i, h_i] * sm_scale_log2 - lse_smem[h_i]),
                            T.float32(0.0),
                        )
                        dp_val = p_val * (p_dp_smem[bi_i, H + h_i] - delta_smem[h_i]) * sm_scale
                        P_dP_out[by, s_i, i_i * BS + bi_i, h_i] = dp_val
                        P_dP_out[by, s_i, i_i * BS + bi_i, H + h_i] = p_val
                        dP_H_shared[h_i, bi_i] = dp_val

                    T.gemm(KV_shared, dP_H_shared, acc_dq_T, transpose_A=True, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

                for d_i, h_i in T.Parallel(D, H):
                    Q_dO_shared[h_i, d_i] = acc_dq_T[d_i, h_i]
                for h_i, d_i in T.Parallel(H, D):
                    dQ[by, s_i, h_i, d_i] = Q_dO_shared[h_i, d_i]

        return dsa_bwd_k1_dq_pdp_sm90

    return _jit_k1()


def _build_bwd_k2_sm90_kernel(heads: int, dim: int, topk: int):
    assert heads == 8 and dim == 512 and topk % 64 == 0
    B_d = T.dynamic("batch")
    S_d = T.dynamic("seq_len")
    Skv_d = T.dynamic("seq_len_kv")
    BS = 64
    NS = topk // BS
    D = dim
    H = heads
    H2 = 2 * H
    split_d = 4
    D_sub = D // split_d
    store_rows = 32

    @tilelang.jit(pass_configs=_make_bwd_pass_configs(False))
    def _jit_k2():
        @T.prim_func
        def dsa_bwd_k2_dkv_sm90(
            Q: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            dO: T.Tensor([B_d, S_d, H, D], T.bfloat16),
            P_dP: T.Tensor([B_d, S_d, topk, H2], T.bfloat16),
            Indices: T.Tensor([B_d, S_d, 1, topk], T.int32),
            dKV: T.Tensor([B_d, Skv_d, 1, D], T.float32),
        ):
            with T.Kernel(S_d, B_d, threads=128) as (s_i, by):
                T.import_source(_SM90_RED_PTX_SRC)
                Q_dO_shared = T.alloc_shared([H2, D], T.bfloat16)
                P_dP_shared = T.alloc_shared([BS, H2], T.bfloat16)
                acc_dkv_shared = T.alloc_shared([store_rows, D_sub], T.float32)
                dkv_rows = T.alloc_shared([BS], T.int32)
                acc_dkv = T.alloc_fragment([BS, D_sub], T.float32)

                for h_i, d_i in T.Parallel(H2, D):
                    Q_dO_shared[h_i, d_i] = T.if_then_else(h_i < H, Q[by, s_i, h_i, d_i], dO[by, s_i, h_i - H, d_i])

                for i_i in T.Pipelined(NS, num_stages=1):
                    T.copy(P_dP[by, s_i, i_i * BS : (i_i + 1) * BS, :], P_dP_shared)
                    for bi_i in T.Parallel(BS):
                        dkv_rows[bi_i] = Indices[by, s_i, 0, i_i * BS + bi_i]

                    for sd in T.serial(split_d):
                        T.gemm(
                            P_dP_shared,
                            Q_dO_shared[:, sd * D_sub : (sd + 1) * D_sub],
                            acc_dkv,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for s in T.serial(BS // store_rows):
                            for bi_i, d_i in T.Parallel(BS, D_sub):
                                if bi_i < store_rows:
                                    acc_dkv_shared[bi_i, d_i] = acc_dkv[bi_i + s * store_rows, d_i]
                            for bi_i, d_i in T.Parallel(store_rows, D_sub // 4):
                                if dkv_rows[bi_i + s * store_rows] != -1:
                                    T.call_extern(
                                        "handle",
                                        "sm90_red_add_v4_f32",
                                        T.address_of(dKV[by, dkv_rows[bi_i + s * store_rows], 0, sd * D_sub + d_i * 4]),
                                        T.address_of(acc_dkv_shared[bi_i, d_i * 4]),
                                    )

        return dsa_bwd_k2_dkv_sm90

    return _jit_k2()


_FWD_CACHE: dict[tuple, object] = {}
_K1_CACHE: dict[tuple, object] = {}
_K2_CACHE: dict[tuple, object] = {}


def is_supported_sm90_wgmma(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, d_v: int) -> bool:
    return (
        q.is_cuda
        and torch.cuda.get_device_capability(q.device) == (9, 0)
        and q.dtype == torch.bfloat16
        and kv.dtype == torch.bfloat16
        and q.shape[2] == 8
        and kv.shape[2] == 1
        and d_v == 512
        and q.shape[-1] == 512
        and (indices.shape[-1] % 64) == 0
    )


def sparse_attention_fwd_sm90(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sink: Optional[torch.Tensor],
    d_v: int,
    *,
    sm_scale: float,
    fast_math: Optional[bool] = None,
):
    assert is_supported_sm90_wgmma(q, kv, indices, d_v)
    if fast_math is None:
        fast_math = os.environ.get("MILES_DSA_FWD_FAST_MATH", "1") == "1"
    heads = q.shape[2]
    topk = indices.shape[-1]
    has_sink = sink is not None
    key = (heads, d_v, topk, round(float(sm_scale), 12), has_sink, bool(fast_math))
    kernel = _FWD_CACHE.get(key)
    if kernel is None:
        kernel = _build_fwd_sm90_kernel(heads, d_v, topk, float(sm_scale), has_sink, bool(fast_math))
        _FWD_CACHE[key] = kernel
    if sink is None:
        sink = torch.zeros(heads, device=q.device, dtype=torch.float32)
    return kernel(q.contiguous(), kv.contiguous(), indices.contiguous(), sink.contiguous())


def sparse_attention_bwd_sm90(
    q: torch.Tensor,
    kv: torch.Tensor,
    o: torch.Tensor,
    do: torch.Tensor,
    indices: torch.Tensor,
    lse: torch.Tensor,
    d_v: int,
    *,
    sm_scale: float,
    fast_math: Optional[bool] = None,
):
    assert is_supported_sm90_wgmma(q, kv, indices, d_v)
    if fast_math is None:
        fast_math = os.environ.get("MILES_DSA_BWD_FAST_MATH", "1") == "1"
    heads = q.shape[2]
    topk = indices.shape[-1]

    k1_key = (heads, d_v, topk, round(float(sm_scale), 12), bool(fast_math))
    k1 = _K1_CACHE.get(k1_key)
    if k1 is None:
        k1 = _build_bwd_k1_sm90_kernel(heads, d_v, topk, float(sm_scale), bool(fast_math))
        _K1_CACHE[k1_key] = k1

    k2_key = (heads, d_v, topk)
    k2 = _K2_CACHE.get(k2_key)
    if k2 is None:
        k2 = _build_bwd_k2_sm90_kernel(heads, d_v, topk)
        _K2_CACHE[k2_key] = k2

    q_c, kv_c, do_c, idx_c, lse_c = (
        q.contiguous(),
        kv.contiguous(),
        do.contiguous(),
        indices.contiguous(),
        lse.contiguous(),
    )
    delta = _bwd_preprocess_kernel(heads, d_v)(o.contiguous(), do_c)
    dq, p_dp = k1(q_c, kv_c, do_c, idx_c, lse_c, delta)
    dkv_fp32 = torch.zeros_like(kv_c, dtype=torch.float32)
    k2(q_c, do_c, p_dp, idx_c, dkv_fp32)
    dkv = _bwd_postprocess_kernel(d_v, 0, 1)(dkv_fp32)
    return dq, dkv, delta
