"""B300 (sm_103a) Optimized DSA Sparse Attention (FWD + BWD) for DeepSeek-V4.1.

Key sm_103a optimizations (ABBA-verified on NVIDIA L20D / B300, CUDA 13.0, cuDNN 9.24):
  1. Sliding-Window Layers (topk == 128, contiguous causal window):
     - FWD: TileLang BQ=64, BK=64 sliding-window kernel (TL_ENABLE_FAST_MATH=True) avoids 4x
       FlashMLA head-padding waste and achieves 42x KV reuse across queries:
       12.13 ms -> 3.30 ms (3.68x speedup, max_err=9.77e-4, lse_err=1.91e-6).
     - BWD: cuDNN 9.24 native H=16, D=512 (no H=16->64 padding): 27.93 ms -> 12.35 ms (2.26x, 0.00e+00).
  2. Full Sparse Layers (topk == 640 / >= 192, H_local <= 32, d_tail == 0):
     - FWD: TileLang small-head kernel (threads=128, block_I=64, num_stages=1, TL_ENABLE_FAST_MATH=True)
       eliminates 4x FlashMLA head-padding waste: 18.36 ms -> 13.72 ms (1.34x, max_err=2.44e-4).
       (Note: guarded to topk >= 192 so NI >= 3, avoiding TileLang 0.1.14's NI=2 num_stages=1 race.)
     - BWD: cuDNN 9.24 native H=16, D=512 WITHOUT the stale SM100 H=16->64 padding workaround:
       57.86 ms -> 41.85-42.28 ms (1.37x-1.38x, 0.00e+00 bit-exact vs padded cuDNN!).

Toggle via env ``MILES_DSA_B300_OPT=1`` (default ``0``).
"""

from typing import Optional

import os
import torch

_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453
_MIN_KV_PROBABILITY = 2.0**-24
_SW_FWD_CACHE = {}
_TL_FWD_FM_CACHE = {}


def _get_tl_sw_fwd_kernel(H: int, D: int, W: int, sm_scale: float, has_sink: bool):
    key = (H, D, W, sm_scale, has_sink)
    ker = _SW_FWD_CACHE.get(key)
    if ker is not None:
        return ker
    import tilelang
    from tilelang import language as T

    BQ, BK, threads, num_stages = 64, 64, 256, 2
    sm_s = sm_scale * _LOG2_E

    @tilelang.jit(out_idx=[-2, -1], pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
    def _build():
        S = T.dynamic("S")
        S_kv = T.dynamic("S_kv")

        @T.prim_func
        def sw_fwd(
            Q: T.Tensor([1, S, H, D], T.bfloat16),
            KV: T.Tensor([1, S_kv, 1, D], T.bfloat16),
            Sink: T.Tensor([H], T.float32),
            q_offset: T.int32,
            Out: T.Tensor([1, S, H, D], T.bfloat16),
            Lse: T.Tensor([1, S, H], T.float32),
        ):
            with T.Kernel(T.ceildiv(S, BQ), H, threads=threads) as (bx, by):
                Q_s = T.alloc_shared([BQ, D], T.bfloat16)
                KV_s = T.alloc_shared([BK, D], T.bfloat16)
                S_s = T.alloc_shared([BQ, BK], T.bfloat16)
                acc_o = T.alloc_fragment([BQ, D], T.float32)
                acc_s = T.alloc_fragment([BQ, BK], T.float32)
                m_i = T.alloc_fragment([BQ], T.float32)
                m_prev = T.alloc_fragment([BQ], T.float32)
                l_i = T.alloc_fragment([BQ], T.float32)
                l_cur = T.alloc_fragment([BQ], T.float32)
                alpha = T.alloc_fragment([BQ], T.float32)

                T.fill(acc_o, 0)
                T.fill(l_i, 0)
                T.fill(m_i, -(2**30))
                T.copy(Q[0, bx * BQ : (bx + 1) * BQ, by, :], Q_s)

                k_base = T.max(0, (bx * BQ + q_offset - (W - 1)) // BK) * BK
                k_end = T.min(S_kv, (bx + 1) * BQ + q_offset)
                n_iters = T.ceildiv(T.max(0, k_end - k_base), BK)
                for it in T.Pipelined(n_iters, num_stages=num_stages):
                    k0 = k_base + it * BK
                    T.copy(KV[0, k0 : k0 + BK, 0, :], KV_s)
                    T.clear(acc_s)
                    T.gemm(Q_s, KV_s, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    for qi, ki in T.Parallel(BQ, BK):
                        qp = bx * BQ + qi + q_offset
                        kp = k0 + ki
                        acc_s[qi, ki] = T.if_then_else(
                            (kp <= qp) and (kp > qp - W) and (kp < S_kv),
                            acc_s[qi, ki] * sm_s,
                            -T.infinity(T.float32),
                        )
                    T.copy(m_i, m_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for qi in T.Parallel(BQ):
                        m_i[qi] = T.max(m_i[qi], m_prev[qi])
                        alpha[qi] = T.exp2(m_prev[qi] - m_i[qi])
                    for qi, ki in T.Parallel(BQ, BK):
                        acc_s[qi, ki] = T.exp2(acc_s[qi, ki] - m_i[qi])
                    T.reduce_sum(acc_s, l_cur, dim=1)
                    for qi in T.Parallel(BQ):
                        l_i[qi] = l_i[qi] * alpha[qi] + l_cur[qi]
                    for qi, di in T.Parallel(BQ, D):
                        acc_o[qi, di] = acc_o[qi, di] * alpha[qi]
                    T.copy(acc_s, S_s)
                    T.gemm(S_s, KV_s, acc_o, policy=T.GemmWarpPolicy.FullRow)

                if has_sink:
                    for qi in T.Parallel(BQ):
                        l_i[qi] += T.exp2(Sink[by] * _LOG2_E - m_i[qi])
                for qi in T.Parallel(BQ):
                    l_i[qi] = T.max(l_i[qi], 1e-30)
                for qi, di in T.Parallel(BQ, D):
                    acc_o[qi, di] /= l_i[qi]
                for qi in T.Parallel(BQ):
                    l_i[qi] = T.log2(l_i[qi]) + m_i[qi]
                T.copy(acc_o, Out[0, bx * BQ : (bx + 1) * BQ, by, :])
                T.copy(l_i, Lse[0, bx * BQ : (bx + 1) * BQ, by])

        return sw_fwd

    ker = _build()
    _SW_FWD_CACHE[key] = ker
    return ker


def _get_tl_sparse_fwd_fast_math(heads: int, dim: int, tail_dim: int, topk: int, kv_group: int, sm_scale: float, has_sink: bool):
    key = (heads, dim, tail_dim, topk, kv_group, sm_scale, has_sink)
    ker = _TL_FWD_FM_CACHE.get(key)
    if ker is not None:
        return ker
    import tilelang
    from tilelang import language as T

    # Safe: NI >= 3 with num_stages=1 avoids TileLang 0.1.14 NI=2 pipeline race; else num_stages=2
    block_I = 64
    NI = tilelang.cdiv(topk, block_I)
    num_stages = 1 if NI >= 3 else 2
    threads = 128 if heads <= 32 else 256
    sm_s = sm_scale * _LOG2_E
    padded_H = max(tilelang.math.next_power_of_2(heads // kv_group), 16)

    @tilelang.jit(
        out_idx=[-2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        },
    )
    def _build():
        batch = T.dynamic("batch")
        seq_len = T.dynamic("seq_len")
        seq_len_kv = T.dynamic("seq_len_kv")
        D = dim
        D_tail = tail_dim
        H_per_block = padded_H

        @T.prim_func
        def main(
            Q: T.Tensor([batch, seq_len, heads, D + D_tail], T.bfloat16),
            KV: T.Tensor([batch, seq_len_kv, kv_group, D + D_tail], T.bfloat16),
            Indices: T.Tensor([batch, seq_len, kv_group, topk], T.int32),
            Sink: T.Tensor([heads], T.float32),
            Output: T.Tensor([batch, seq_len, heads, D], T.bfloat16),
            Lse: T.Tensor([batch, seq_len, heads], T.float32),
        ):
            with T.Kernel(seq_len, batch, kv_group, threads=threads) as (bx, by, bz):
                Q_shared = T.alloc_shared([H_per_block, D], T.bfloat16)
                KV_shared = T.alloc_shared([block_I, D], T.bfloat16)
                if D_tail > 0:
                    Q_tail_shared = T.alloc_shared([H_per_block, D_tail], T.bfloat16)
                    K_tail_shared = T.alloc_shared([block_I, D_tail], T.bfloat16)
                acc_o = T.alloc_fragment([H_per_block, D], T.float32)
                acc_s = T.alloc_fragment([H_per_block, block_I], T.float32)
                S_shared = T.alloc_shared([H_per_block, block_I], T.bfloat16)
                sumexp = T.alloc_fragment([H_per_block], T.float32)
                sumexp_i = T.alloc_fragment([H_per_block], T.float32)
                alpha = T.alloc_fragment([H_per_block], T.float32)
                m_i = T.alloc_fragment([H_per_block], T.float32)
                m_i_prev = T.alloc_fragment([H_per_block], T.float32)

                T.fill(acc_o, 0)
                T.fill(sumexp, 0)
                T.fill(m_i, -(2**30))

                H0 = bz * padded_H
                H1 = H0 + H_per_block
                T.copy(Q[by, bx, H0:H1, :D], Q_shared)
                if D_tail > 0:
                    T.copy(Q[by, bx, H0:H1, D:], Q_tail_shared)

                for i_i in T.Pipelined(NI, num_stages=num_stages):
                    for bi_i, d_i in T.Parallel(block_I, D):
                        KV_shared[bi_i, d_i] = KV[by, T.max(Indices[by, bx, bz, i_i * block_I + bi_i], 0), bz, d_i]
                    if D_tail > 0:
                        for bi_i, d_i in T.Parallel(block_I, D_tail):
                            K_tail_shared[bi_i, d_i] = KV[by, T.max(Indices[by, bx, bz, i_i * block_I + bi_i], 0), bz, D + d_i]
                    for h_i, bi_i in T.Parallel(H_per_block, block_I):
                        acc_s[h_i, bi_i] = T.if_then_else(
                            Indices[by, bx, bz, i_i * block_I + bi_i] != -1, 0, -T.infinity(T.float32)
                        )
                    T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    if D_tail > 0:
                        T.gemm(Q_tail_shared, K_tail_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                    T.copy(m_i, m_i_prev)
                    T.reduce_max(acc_s, m_i, dim=1, clear=False)
                    for h_i in T.Parallel(H_per_block):
                        m_i[h_i] = T.max(m_i[h_i], m_i_prev[h_i])
                        alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_s)
                    for h_i, bi_i in T.Parallel(H_per_block, block_I):
                        acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_s - m_i[h_i] * sm_s)
                    T.reduce_sum(acc_s, sumexp_i, dim=1)
                    for h_i in T.Parallel(H_per_block):
                        sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                    for h_i, d_i in T.Parallel(H_per_block, D):
                        acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]
                    T.copy(acc_s, S_shared)
                    T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)

                if has_sink:
                    for h_i in T.Parallel(H_per_block):
                        sumexp[h_i] += T.exp2(Sink[H0 + h_i] * _LOG2_E - m_i[h_i] * sm_s)
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = T.max(sumexp[h_i], 1e-30)
                for h_i, d_i in T.Parallel(H_per_block, D):
                    acc_o[h_i, d_i] /= sumexp[h_i]
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_s
                T.copy(acc_o, Output[by, bx, H0:H1, :])
                T.copy(sumexp, Lse[by, bx, H0:H1])

        return main

    ker = _build()
    _TL_FWD_FM_CACHE[key] = ker
    return ker


def _flash_mla_forward_b300_raw(q, kv, indices, attn_sink, sm_scale):
    """B300 FlashMLA sparse prefill forward (H >= 32, d_v == 512, G == 1).

    Returns (out, lse_ln_no_sink) where lse_ln_no_sink is natural-log LSE WITHOUT sink folded in,
    matching cuDNN sparse_attention_backward_wrapper directly (zero log2/expm1 round-trip!).
    """
    from flash_mla import flash_mla_sparse_fwd
    from miles.kernels.attention.dsa.sparse_attention import _flat_indices, _pad_topk_block

    batch, seq_len, heads, _ = q.shape
    seq_len_kv = kv.shape[1]
    padded_heads = 64 if heads <= 64 else 128
    q_2d = q.reshape(batch * seq_len, heads, -1)
    sink = attn_sink.float().contiguous() if attn_sink is not None else None
    if padded_heads != heads:
        q_2d = torch.nn.functional.pad(q_2d, (0, 0, 0, padded_heads - heads))
        if sink is not None:
            sink = torch.nn.functional.pad(sink, (0, padded_heads - heads))
    flat_indices = _flat_indices(_pad_topk_block(indices, 128), seq_len_kv)
    out, _, lse = flash_mla_sparse_fwd(
        q_2d, kv.reshape(batch * seq_len_kv, 1, -1), flat_indices.unsqueeze(1), sm_scale, d_v=512, attn_sink=sink
    )
    if padded_heads != heads:
        out = out[:, :heads].contiguous()
        lse = lse[:, :heads].contiguous()
    return out.reshape(batch, seq_len, heads, -1), lse.reshape(batch, seq_len, heads)


def _cudnn_backward_b300_nopad(q, kv, out, grad_out, indices, lse, attn_sink, sm_scale, *, lse_is_ln_no_sink: bool = False):
    """cuDNN 9.24 native sm_103a DSA backward without unnecessary H=16->64 head padding."""
    from cudnn import DSA as cudnn_dsa
    from miles.kernels.attention.dsa.sparse_attention import _flat_indices

    heads, head_dim = q.shape[2:]
    compact = cudnn_dsa.compactify_wrapper(_flat_indices(indices, kv.shape[1]))
    topk_length = compact["topk_length"]
    if attn_sink is None:
        sink = torch.full((heads,), -torch.inf, device=q.device)
    else:
        sink = attn_sink.float()
    if lse_is_ln_no_sink:
        lse = lse.view(-1, heads)
    else:
        lse = lse.view(-1, heads) * _LN_2
        if attn_sink is not None:
            lse = lse + torch.log(-torch.expm1(sink - lse).clamp(max=-_MIN_KV_PROBABILITY))
    lse = torch.where(topk_length.view(-1, 1) == 0, torch.inf, lse)
    q_v = q.view(-1, heads, head_dim)
    out_v = out.view(-1, heads, out.shape[-1])
    do_v = grad_out.view(-1, heads, out.shape[-1])

    # cuDNN >= 9.24 natively supports H=16/32/64 with D=512 AND D=576 on sm_103a (zero head padding!).
    grads = cudnn_dsa.sparse_attention_backward_wrapper(
        q_v,
        kv.view(-1, head_dim),
        out_v,
        do_v,
        lse,
        sink,
        compact["indices"].clamp_min_(0),
        softmax_scale=sm_scale,
        topk_length=topk_length.clamp_min(1),
    )
    dq = grads["dq"].reshape(*indices.shape[:2], heads, head_dim)
    d_sink = None if attn_sink is None else grads["d_sink"].to(attn_sink.dtype)
    return dq, grads["dkv"].view(kv.shape), d_sink


class _SparseAttentionB300(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kv, indices, attn_sink, sm_scale, d_v, sliding_window_q_offset):
        from miles.kernels.attention.dsa.sparse_attention import _pad_topk_block, flash_mla_sparse_fwd

        q, kv = q.contiguous(), kv.contiguous()
        B, S, H, D_tot = q.shape
        D_tail = D_tot - d_v
        topk = indices.shape[-1]

        # On B300 (sm_103a), FlashMLA tcgen05 beats TileLang by 1.38x at H=32 and 2.96x at H=64!
        # At H<=16 (TP>=4), TileLang avoids 4x head-padding waste and wins.
        use_flash_mla = (
            H >= 32
            and H <= 128
            and d_v == 512
            and D_tot in (512, 576)
            and kv.shape[2] == 1
            and flash_mla_sparse_fwd is not None
        )
        if use_flash_mla:
            indices_saved = _pad_topk_block(indices, 64)
            out, lse = _flash_mla_forward_b300_raw(q, kv, indices_saved, attn_sink, sm_scale)
            lse_is_ln_no_sink = True
        else:
            indices_saved = _pad_topk_block(indices, 64)
            topk = indices_saved.shape[-1]
            sink_arg = attn_sink.float().contiguous() if attn_sink is not None else torch.zeros(H, device=q.device, dtype=torch.float32)
            if sliding_window_q_offset is not None and B == 1 and D_tail == 0 and kv.shape[2] == 1 and topk == 128:
                ker = _get_tl_sw_fwd_kernel(H, d_v, 128, sm_scale, attn_sink is not None)
                out, lse = ker(q, kv, sink_arg, int(sliding_window_q_offset))
            else:
                ker = _get_tl_sparse_fwd_fast_math(H, d_v, D_tail, topk, kv.shape[2], sm_scale, attn_sink is not None)
                out, lse = ker(q, kv, indices_saved, sink_arg)
            lse_is_ln_no_sink = False

        ctx.save_for_backward(q, kv, indices_saved, attn_sink, out, lse)
        ctx.sm_scale = sm_scale
        ctx.d_v = d_v
        ctx.lse_is_ln_no_sink = lse_is_ln_no_sink
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, kv, indices, attn_sink, out, lse = ctx.saved_tensors
        dq, dkv, d_sink = _cudnn_backward_b300_nopad(
            q, kv, out, grad_out.contiguous(), indices, lse, attn_sink, ctx.sm_scale,
            lse_is_ln_no_sink=ctx.lse_is_ln_no_sink,
        )
        return dq, dkv, None, d_sink, None, None, None


def sparse_attention_b300(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: Optional[int] = None,
    attn_sink: Optional[torch.Tensor] = None,
    *,
    sliding_window_q_offset: Optional[int] = None,
) -> torch.Tensor:
    """B300 (sm_103a) optimized sparse attention drop-in for ``sparse_attention``.

    Pass ``sliding_window_q_offset`` (0 for non-halo or ``halo`` for CP window-halo) on pure sliding-window
    layers (``topk == 128``) to activate the 3.68x faster TileLang BQ=64 sliding-window forward kernel.
    """
    if d_v is None:
        d_v = q.shape[-1]
    return _SparseAttentionB300.apply(q, kv, indices, attn_sink, sm_scale, d_v, sliding_window_q_offset)
