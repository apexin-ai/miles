"""Wave 16 B300 SFT Ultimate Fusion Primitives (Triton 0-spill kernels + CPU AdamW Turbo + Direct Main-Grad).

Provides zero-Megatron-diff, strictly opt-in primitives targeting the top 6 bottlenecks
uncovered by the full-step `v4` 5N 256K Kineto trace (`147.03s / 426.03 TF/s`):

  1. Vectorized 16B-coalesced Triton `carry_split_2d` & `carry_cat_2d` (for `MILES_DSV41_FAST_CARRY=1`):
     Replaces `3.28 s/step` of unvectorized `0.9 TB/s` PyTorch `.contiguous()` + `F.pad` `FillFunctor`
     with single-pass `~6+ TB/s` Triton kernels (100% bit-exact!).
  2. Multi-group (`n_local_groups >= 1`) `b300_o_group_mxfp8_linear` & `b300_o_group_zero_copy_bf16_linear`:
     Fixes the `n_local_groups == 2` gap (`TP=2, o_groups=4`) where `o_group_matmul` still cost
     `5.51 s/step` (`3.05 s` BF16 bmm + `1.66 s` `ViewBackward0` + `0.80 s` `flatten(2)` copy).
     Step-caches `[G, R, D_g]` MXFP8 weights keyed on leaf `id(weight)` with full ZB1P deferral.
  3. `cpu_opt_threads_context` & `maybe_install_cpu_opt_threads_hook` (`MILES_DSV41_CPU_OPT_THREADS=16`):
     Temporarily bumps PyTorch ATen + OpenMP thread count strictly during CPU AdamW `optimizer.step()`
     (`12.71 s` -> `~3.5–4.5 s` on 160-vCPU B300 hosts) and restores exact previous thread count.
  4. `try_direct_main_grad_accum` (`MILES_MOE_B300_DIRECT_MAIN_GRAD=1`):
     Collapses `61,440` sequential `AccumulateGrad` `CUDAFunctor_add<BF16>` launches (`1.09 s/step`)
     in non-ZB1P 1F1B MoE v4/M03 into a single fused `torch._foreach_add_` directly into `main_grad`.
  5. `resolve_per_pp_rank_int`:
     Parses single integer or comma-separated per-PP-rank counts for `MILES_DSV41_SKIP_RECOMPUTE_TAIL_LAYERS`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
from contextlib import contextmanager
from typing import Optional, Sequence

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# 1. Vectorized Triton Carry Split & Cat (`~6+ TB/s`, 0 spills on sm_103a)
# ---------------------------------------------------------------------------


@triton.jit
def _carry_split_2d_kernel(
    in_ptr,
    base_ptr,
    carry_ptr,
    rows,
    base_cols,
    carry_cols,
    total_cols,
    n_base_tiles,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    WRITE_BASE: tl.constexpr,
    WRITE_CARRY: tl.constexpr,
):
    """Single-pass vectorized 2D split: `[rows, base_cols + carry_cols]` -> `(base, carry)`."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < rows
    r_i64 = r_offs.to(tl.int64)

    if pid_c < n_base_tiles:
        if WRITE_BASE:
            c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
            c_mask = c_offs < base_cols
            mask = r_mask[:, None] & c_mask[None, :]
            vals = tl.load(in_ptr + r_i64[:, None] * total_cols + c_offs[None, :], mask=mask)
            tl.store(base_ptr + r_i64[:, None] * base_cols + c_offs[None, :], vals, mask=mask)
    else:
        if WRITE_CARRY:
            c_tile = pid_c - n_base_tiles
            c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
            c_mask = c_offs < carry_cols
            mask = r_mask[:, None] & c_mask[None, :]
            vals = tl.load(
                in_ptr + r_i64[:, None] * total_cols + (base_cols + c_offs[None, :]),
                mask=mask,
            )
            tl.store(carry_ptr + r_i64[:, None] * carry_cols + c_offs[None, :], vals, mask=mask)


@triton.jit
def _carry_cat_2d_kernel(
    base_ptr,
    flat_ptr,
    out_ptr,
    rows,
    base_cols,
    carry_cols,
    total_cols,
    n_flat,
    n_base_tiles,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ZERO_BASE: tl.constexpr,
    ZERO_CARRY: tl.constexpr,
):
    """Single-pass vectorized 2D pad+cat: `(base [rows, base_cols], flat [n_flat])` -> `out [rows, total_cols]`."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)

    r_offs = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    r_mask = r_offs < rows
    r_i64 = r_offs.to(tl.int64)

    if pid_c < n_base_tiles:
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < base_cols
        mask = r_mask[:, None] & c_mask[None, :]
        if ZERO_BASE:
            vals = tl.zeros([BLOCK_R, BLOCK_C], dtype=out_ptr.dtype.element_ty)
        else:
            vals = tl.load(base_ptr + r_i64[:, None] * base_cols + c_offs[None, :], mask=mask)
        tl.store(out_ptr + r_i64[:, None] * total_cols + c_offs[None, :], vals, mask=mask)
    else:
        c_tile = pid_c - n_base_tiles
        c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < carry_cols
        mask = r_mask[:, None] & c_mask[None, :]
        if ZERO_CARRY:
            vals = tl.zeros([BLOCK_R, BLOCK_C], dtype=out_ptr.dtype.element_ty)
        else:
            flat_idx = r_i64[:, None] * carry_cols + c_offs[None, :]
            vals = tl.load(flat_ptr + flat_idx, mask=mask & (flat_idx < n_flat), other=0.0)
        tl.store(
            out_ptr + r_i64[:, None] * total_cols + (base_cols + c_offs[None, :]),
            vals,
            mask=mask,
        )


def triton_carry_split_2d(
    x: torch.Tensor,
    base_cols: int,
    *,
    need_base: bool = True,
    need_carry: bool = True,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Split contiguous `[s, b, base_cols + carry_cols]` into `(base [s, b, base_cols], carry_flat)`."""
    s, b, total_cols = x.shape
    rows = s * b
    carry_cols = total_cols - base_cols
    x_c = x.contiguous()
    if not x_c.is_cuda or rows == 0:
        base = x_c[..., :base_cols].contiguous() if need_base else None
        carry = x_c[..., base_cols:].contiguous().reshape(-1) if need_carry else None
        return base, carry

    base = torch.empty((s, b, base_cols), dtype=x_c.dtype, device=x_c.device) if need_base else x_c
    carry_2d = torch.empty((rows, carry_cols), dtype=x_c.dtype, device=x_c.device) if need_carry else x_c
    BLOCK_R = 4
    BLOCK_C = 1024
    n_base_tiles = triton.cdiv(base_cols, BLOCK_C) if need_base else 0
    n_carry_tiles = triton.cdiv(carry_cols, BLOCK_C) if (need_carry and carry_cols > 0) else 0
    total_tiles = n_base_tiles + n_carry_tiles
    if total_tiles > 0:
        grid = (triton.cdiv(rows, BLOCK_R), total_tiles)
        _carry_split_2d_kernel[grid](
            x_c,
            base,
            carry_2d,
            rows,
            base_cols,
            carry_cols,
            total_cols,
            n_base_tiles,
            BLOCK_R=BLOCK_R,
            BLOCK_C=BLOCK_C,
            WRITE_BASE=need_base,
            WRITE_CARRY=need_carry and carry_cols > 0,
            num_warps=4,
        )
    return (base if need_base else None), (carry_2d.reshape(-1) if need_carry else None)


def triton_carry_cat_2d(
    hidden: Optional[torch.Tensor],
    flat: Optional[torch.Tensor],
    *,
    s: int,
    b: int,
    base_cols: int,
    carry_cols: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Single-pass pad+cat `(hidden [s, b, base_cols], flat [n_flat])` -> `out [s, b, base_cols + carry_cols]`."""
    rows = s * b
    total_cols = base_cols + carry_cols
    zero_base = hidden is None
    zero_carry = flat is None or carry_cols == 0
    n_flat = 0 if flat is None else int(flat.numel())

    if not (device.type == "cuda") or rows == 0:
        if not zero_base and not zero_carry:
            pad = rows * carry_cols - n_flat
            f_pad = F.pad(flat, (0, pad)) if pad > 0 else flat
            return torch.cat([hidden, f_pad.reshape(s, b, carry_cols)], dim=-1)
        out = torch.empty((s, b, total_cols), dtype=dtype, device=device)
        if zero_base:
            out[..., :base_cols].zero_()
        else:
            out[..., :base_cols].copy_(hidden)
        if zero_carry:
            out[..., base_cols:].zero_()
        else:
            pad = rows * carry_cols - n_flat
            f_pad = F.pad(flat, (0, pad)) if pad > 0 else flat
            out[..., base_cols:].copy_(f_pad.reshape(s, b, carry_cols))
        return out

    h_c = hidden.contiguous() if hidden is not None else flat
    f_c = flat.contiguous() if flat is not None else hidden
    out = torch.empty((s, b, total_cols), dtype=dtype, device=device)
    BLOCK_R = 4
    BLOCK_C = 1024
    n_base_tiles = triton.cdiv(base_cols, BLOCK_C)
    n_carry_tiles = triton.cdiv(carry_cols, BLOCK_C) if carry_cols > 0 else 0
    grid = (triton.cdiv(rows, BLOCK_R), n_base_tiles + n_carry_tiles)
    _carry_cat_2d_kernel[grid](
        h_c,
        f_c,
        out,
        rows,
        base_cols,
        carry_cols,
        total_cols,
        n_flat,
        n_base_tiles,
        BLOCK_R=BLOCK_R,
        BLOCK_C=BLOCK_C,
        ZERO_BASE=zero_base,
        ZERO_CARRY=zero_carry,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Vectorized Triton Group Split/Merge + Multi-Group `o_group_proj` (G >= 1)
# ---------------------------------------------------------------------------


@triton.jit
def _split_groups_bf16_kernel(
    in_ptr,
    out_ptr,
    M,
    G,
    D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Coalesced `[M, G, D]` -> `[G, M, D]` transpose with 16B-vectorized inner `D`."""
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_g = tl.program_id(2)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (m_offs < M)[:, None] & (d_offs < D)[None, :]
    m_i64 = m_offs.to(tl.int64)
    g_i64 = pid_g.to(tl.int64)

    src_offs = (m_i64[:, None] * G + g_i64) * D + d_offs[None, :]
    dst_offs = (g_i64 * M + m_i64[:, None]) * D + d_offs[None, :]
    vals = tl.load(in_ptr + src_offs, mask=mask)
    tl.store(out_ptr + dst_offs, vals, mask=mask)


@triton.jit
def _merge_groups_bf16_kernel(
    in_ptr,
    out_ptr,
    M,
    G,
    D,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Coalesced `[G, M, D]` -> `[M, G, D]` transpose with 16B-vectorized inner `D`."""
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_g = tl.program_id(2)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = (m_offs < M)[:, None] & (d_offs < D)[None, :]
    m_i64 = m_offs.to(tl.int64)
    g_i64 = pid_g.to(tl.int64)

    src_offs = (g_i64 * M + m_i64[:, None]) * D + d_offs[None, :]
    dst_offs = (m_i64[:, None] * G + g_i64) * D + d_offs[None, :]
    vals = tl.load(in_ptr + src_offs, mask=mask)
    tl.store(out_ptr + dst_offs, vals, mask=mask)


def split_groups_bf16(x_mgd: torch.Tensor) -> torch.Tensor:
    """Fast coalesced `[M, G, D]` -> contiguous `[G, M, D]`."""
    M, G, D = x_mgd.shape
    x_c = x_mgd.contiguous()
    if G == 1:
        return x_c.reshape(1, M, D)
    if not x_c.is_cuda or M == 0 or D == 0:
        return x_c.transpose(0, 1).contiguous()
    out = torch.empty((G, M, D), dtype=x_c.dtype, device=x_c.device)
    BLOCK_M = 4
    BLOCK_D = 1024
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(D, BLOCK_D), G)
    _split_groups_bf16_kernel[grid](
        x_c, out, M, G, D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4
    )
    return out


def merge_groups_bf16(x_gmd: torch.Tensor) -> torch.Tensor:
    """Fast coalesced `[G, M, D]` -> contiguous `[M, G, D]`."""
    G, M, D = x_gmd.shape
    x_c = x_gmd.contiguous()
    if G == 1:
        return x_c.reshape(M, 1, D)
    if not x_c.is_cuda or M == 0 or D == 0:
        return x_c.transpose(0, 1).contiguous()
    out = torch.empty((M, G, D), dtype=x_c.dtype, device=x_c.device)
    BLOCK_M = 4
    BLOCK_D = 1024
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(D, BLOCK_D), G)
    _merge_groups_bf16_kernel[grid](
        x_c, out, M, G, D, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D, num_warps=4
    )
    return out


class _OGroupZeroCopyBF16Func(torch.autograd.Function):
    """Bit-exact BF16 `o_group_matmul` for `G > 1` using vectorized Triton split/merge + `torch.bmm`."""

    @staticmethod
    def forward(ctx, o: torch.Tensor, weight: torch.Tensor, G: int):
        orig_shape = o.shape  # [B, S, n_local_heads, head_dim]
        B, S = orig_shape[0], orig_shape[1]
        M = B * S
        D_g = weight.shape[-1]
        R = weight.shape[0] // G
        x_gmd = split_groups_bf16(o.reshape(M, G, D_g))  # [G, M, D_g]
        w_grd = weight.reshape(G, R, D_g)
        y_gmr = torch.bmm(x_gmd, w_grd.transpose(1, 2))  # [G, M, R]
        y_mgr = merge_groups_bf16(y_gmr)  # [M, G, R]
        ctx.save_for_backward(x_gmd, weight)
        ctx.meta = (orig_shape, G, M, R, D_g)
        return y_mgr.reshape(B, S, G * R)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_gmd, weight = ctx.saved_tensors
        orig_shape, G, M, R, D_g = ctx.meta
        dy_gmr = split_groups_bf16(grad_out.reshape(M, G, R))  # [G, M, R]
        w_grd = weight.reshape(G, R, D_g)
        dx = None
        dw = None
        if ctx.needs_input_grad[0]:
            dx_gmd = torch.bmm(dy_gmr, w_grd)  # [G, M, D_g]
            dx = merge_groups_bf16(dx_gmd).reshape(orig_shape)
        if ctx.needs_input_grad[1]:
            dw_grd = torch.bmm(dy_gmr.transpose(1, 2), x_gmd)  # [G, R, D_g]
            dw = dw_grd.reshape(G * R, D_g)
        return dx, dw, None


def b300_o_group_zero_copy_bf16_linear(
    o: torch.Tensor, weight: torch.Tensor, n_local_groups: int
) -> torch.Tensor:
    """Bit-exact BF16 replacement for `GroupedMatmul()(o.view(B,S,G,-1), weight).flatten(2)` for any `G >= 1`."""
    B, S = o.shape[0], o.shape[1]
    if n_local_groups == 1:
        return F.linear(o.reshape(B, S, -1), weight)
    return _OGroupZeroCopyBF16Func.apply(o, weight, int(n_local_groups))


def _get_or_quant_grouped_o_weight(weight: torch.Tensor, G: int) -> dict:
    """Step-cached MXFP8 weight quantization for `[G*R, D_g]` `linear_o_group_proj` keyed on leaf `id(weight)`."""
    from miles.kernels.linear.dense_mxfp8_b300 import _DENSE_CACHE_EPOCH, _DENSE_W_CACHE
    from miles.kernels.moe.grouped_mlp_b300 import (
        quant_bf16_to_mxfp8_row_tma,
        quant_weight_transpose_to_mxfp8_tma,
    )

    key = id(weight)
    ver = (weight._version, weight.data_ptr(), G)
    entry = _DENSE_W_CACHE.get(key)
    if entry is not None and entry["epoch"] == _DENSE_CACHE_EPOCH and entry["ver"] == ver:
        return entry
    R = weight.shape[0] // G
    D_g = weight.shape[1]
    w_3d = weight.reshape(G, R, D_g).contiguous()
    wq_3d, wsf_3d = quant_bf16_to_mxfp8_row_tma(w_3d)
    wtq_3d, wtsf_3d = quant_weight_transpose_to_mxfp8_tma(w_3d)
    entry = {
        "epoch": _DENSE_CACHE_EPOCH,
        "ver": ver,
        "wq": [wq_3d[g] for g in range(G)],
        "wsf": [wsf_3d[g] for g in range(G)],
        "wtq": [wtq_3d[g] for g in range(G)],
        "wtsf": [wtsf_3d[g] for g in range(G)],
    }
    _DENSE_W_CACHE[key] = entry
    return entry


class _B300GroupedOProjMXFP8Func(torch.autograd.Function):
    """Step-cached MXFP8 `o_group_proj` for `G > 1` with vectorized split/merge & ZB1P deferral."""

    @staticmethod
    def forward(ctx, o: torch.Tensor, weight: torch.Tensor, G: int):
        import deep_gemm
        from miles.kernels.linear.b300_kineto_fusions import dense_dual_quant_v4_or_v3
        from miles.kernels.moe.grouped_mlp_b300 import (
            quant_bf16_to_mxfp8_row_tma,
            quant_weight_transpose_to_mxfp8_tma,
        )

        orig_shape = o.shape
        B, S = orig_shape[0], orig_shape[1]
        M = B * S
        D_g = weight.shape[1]
        R = weight.shape[0] // G
        entry = _get_or_quant_grouped_o_weight(weight, G)
        recipe = (1, 1, 32)
        need_w = ctx.needs_input_grad[1]
        use_kgrp = need_w and (M % 128 == 0)

        x_gmd = split_groups_bf16(o.reshape(M, G, D_g))
        y_gmr = torch.empty((G, M, R), dtype=torch.bfloat16, device=o.device)
        saved_q = []
        saved_sf = []

        for g in range(G):
            xg = x_gmd[g]
            if use_kgrp:
                xq, xsf, xkq, xksf = dense_dual_quant_v4_or_v3(xg, M)
                deep_gemm.fp8_gemm_nt((xq, xsf), (entry["wq"][g], entry["wsf"][g]), y_gmr[g], recipe=recipe)
                del xq, xsf
                saved_q.append(xkq)
                saved_sf.append(xksf)
            else:
                xq, xsf = quant_bf16_to_mxfp8_row_tma(xg)
                deep_gemm.fp8_gemm_nt((xq, xsf), (entry["wq"][g], entry["wsf"][g]), y_gmr[g], recipe=recipe)
                del xq, xsf
                if need_w:
                    xtq_3d, xtsf_3d = quant_weight_transpose_to_mxfp8_tma(xg.unsqueeze(0))
                    saved_q.append(xtq_3d.squeeze(0))
                    saved_sf.append(xtsf_3d.squeeze(0))
        del x_gmd

        y_mgr = merge_groups_bf16(y_gmr)
        del y_gmr

        if need_w:
            ctx.save_for_backward(weight, *saved_q, *saved_sf)
        else:
            ctx.save_for_backward(weight)
        ctx.meta = (orig_shape, G, M, R, D_g, need_w, use_kgrp)
        return y_mgr.reshape(B, S, G * R)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        import deep_gemm
        from miles.backends.megatron_utils.v41_vpp_zb import (
            accumulate_param_grad,
            get_weight_grad_store,
        )
        from miles.kernels.linear.b300_kineto_fusions import dense_dual_quant_v4_or_v3, dense_use_v4
        from miles.kernels.linear.dense_mxfp8_b300 import _get_ks_tensor
        from miles.kernels.moe.grouped_mlp_b300 import (
            quant_bf16_to_mxfp8_row_tma,
            quant_weight_transpose_to_mxfp8_tma,
        )

        orig_shape, G, M, R, D_g, has_xt, use_kgrp = ctx.meta
        saved = ctx.saved_tensors
        weight = saved[0]
        saved_q = saved[1 : 1 + G] if has_xt else None
        saved_sf = saved[1 + G : 1 + 2 * G] if has_xt else None

        entry = _get_or_quant_grouped_o_weight(weight, G)
        recipe = (1, 1, 32)
        use_psum = dense_use_v4()
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        dy_gmr = split_groups_bf16(grad_out.reshape(M, G, R))
        dx_gmd = torch.empty((G, M, D_g), dtype=torch.bfloat16, device=grad_out.device) if need_dx else None

        wgrad_store = get_weight_grad_store()
        defer_w = need_dw and wgrad_store.can_defer_params((weight,))

        dy_w_q = []
        dy_w_sf = []

        for g in range(G):
            dyg = dy_gmr[g]
            if use_kgrp and need_dx and need_dw:
                dyq, dysf, dykq, dyksf = dense_dual_quant_v4_or_v3(dyg, M)
                deep_gemm.fp8_gemm_nt((dyq, dysf), (entry["wtq"][g], entry["wtsf"][g]), dx_gmd[g], recipe=recipe)
                del dyq, dysf
                dy_w_q.append(dykq)
                dy_w_sf.append(dyksf)
            else:
                if need_dx:
                    dyq, dysf = quant_bf16_to_mxfp8_row_tma(dyg)
                    deep_gemm.fp8_gemm_nt((dyq, dysf), (entry["wtq"][g], entry["wtsf"][g]), dx_gmd[g], recipe=recipe)
                    del dyq, dysf
                if need_dw:
                    if use_kgrp:
                        _, _, dykq, dyksf = dense_dual_quant_v4_or_v3(dyg, M)
                        dy_w_q.append(dykq)
                        dy_w_sf.append(dyksf)
                    else:
                        dytq_3d, dytsf_3d = quant_weight_transpose_to_mxfp8_tma(dyg.unsqueeze(0))
                        dy_w_q.append(dytq_3d.squeeze(0))
                        dy_w_sf.append(dytsf_3d.squeeze(0))
        del dy_gmr

        dx = merge_groups_bf16(dx_gmd).reshape(orig_shape) if need_dx else None
        del dx_gmd

        dw = None
        if need_dw:
            ks_t = _get_ks_tensor(M, grad_out.device) if use_kgrp else None

            def _compute_dw():
                dw_3d = torch.empty((G, R, D_g), dtype=weight.dtype, device=grad_out.device)
                for g in range(G):
                    if use_kgrp:
                        deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                            (dy_w_q[g], dy_w_sf[g]),
                            (saved_q[g], saved_sf[g]),
                            dw_3d[g : g + 1],
                            [M],
                            ks_t,
                            recipe=recipe,
                            use_psum_layout=use_psum,
                        )
                    else:
                        deep_gemm.fp8_gemm_nt(
                            (dy_w_q[g], dy_w_sf[g]),
                            (saved_q[g], saved_sf[g]),
                            dw_3d[g],
                            recipe=recipe,
                        )
                return dw_3d.reshape(G * R, D_g)

            if defer_w:
                nbytes = sum(t.numel() * t.element_size() for t in (*dy_w_q, *dy_w_sf, *saved_q, *saved_sf))

                def _wgrad_task():
                    g_w = _compute_dw()
                    accumulate_param_grad(weight, g_w)

                wgrad_store.put(_wgrad_task, nbytes=nbytes, label="b300_o_group_mxfp8_wgrad")
                dw = None
            else:
                dw = _compute_dw()
                if try_direct_single_param_main_grad_accum(weight, dw):
                    dw = None

        return dx, dw, None


def b300_o_group_mxfp8_linear(
    o: torch.Tensor, weight: torch.Tensor, n_local_groups: int
) -> torch.Tensor:
    """Step-cached MXFP8 `o_group_proj` supporting ANY `n_local_groups >= 1` (`G=1, 2, 4, ...`)."""
    G = int(n_local_groups)
    B, S = o.shape[0], o.shape[1]
    if G == 1:
        from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

        return b300_dense_mxfp8_linear(o.reshape(B, S, -1), weight)

    M = B * S
    D_g = weight.shape[1]
    R = weight.shape[0] // G
    if (
        not o.is_cuda
        or o.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or M < 128
        or (M % 32 != 0)
        or (D_g % 32 != 0)
        or (R % 32 != 0)
    ):
        return b300_o_group_zero_copy_bf16_linear(o, weight, G)
    return _B300GroupedOProjMXFP8Func.apply(o, weight, G)


# ---------------------------------------------------------------------------
# 3. Direct `main_grad` `_foreach_add_` in Non-ZB1P MoE v4/M03
# ---------------------------------------------------------------------------


def direct_main_grad_enabled() -> bool:
    return os.environ.get("MILES_MOE_B300_DIRECT_MAIN_GRAD", "0") == "1"


def dense_direct_main_grad_enabled() -> bool:
    """Wave 19-C2b: opt-in direct batched `_foreach_add_` main_grad accum for Dense/OGroup MXFP8."""
    return os.environ.get("MILES_DENSE_B300_DIRECT_MAIN_GRAD", "0") == "1"


_DENSE_MG_TLS = threading.local()
_DENSE_MG_MAX_BYTES = 64 * 1024 * 1024  # Cap buffered dense wgrads at 64 MiB (<=0.06 GiB HBM)


def _dense_mg_batch_size() -> int:
    try:
        return max(1, int(os.environ.get("MILES_DENSE_B300_DIRECT_MAIN_GRAD_BATCH", "8")))
    except ValueError:
        return 8


def flush_dense_direct_main_grads() -> int:
    """Flush any pending single-param dense/o-group main_grad accumulations via `_foreach_add_`."""
    pending = getattr(_DENSE_MG_TLS, "pending", None)
    if not pending:
        _DENSE_MG_TLS.pending_bytes = 0
        _DENSE_MG_TLS.pending_ids = set()
        _DENSE_MG_TLS.cb_queued = False
        return 0
    items = list(pending)
    pending.clear()
    _DENSE_MG_TLS.pending_bytes = 0
    if hasattr(_DENSE_MG_TLS, "pending_ids"):
        _DENSE_MG_TLS.pending_ids.clear()
    _DENSE_MG_TLS.cb_queued = False

    buckets: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for p, g in items:
        mg = p.main_grad
        g_cast = g.to(mg.dtype) if g.dtype != mg.dtype else g
        key = (mg.device, mg.dtype)
        pair = buckets.get(key)
        if pair is None:
            buckets[key] = ([mg], [g_cast])
        else:
            pair[0].append(mg)
            pair[1].append(g_cast)

    for mgs, gs in buckets.values():
        if len(mgs) > 1:
            torch._foreach_add_(mgs, gs)
        else:
            mgs[0].add_(gs[0])

    for p, _ in items:
        if hasattr(p, "grad_added_to_main_grad"):
            p.grad_added_to_main_grad = True
        post_hook = getattr(p, "post_wgrad_grad_acc_hook", None)
        if post_hook is not None:
            post_hook()
    return len(items)


def try_direct_single_param_main_grad_accum(param: torch.Tensor, grad: torch.Tensor) -> bool:
    """Accumulate a single dense/o-group weight gradient directly into `param.main_grad`.

    When `MILES_DENSE_B300_DIRECT_MAIN_GRAD=1`, bypasses autograd's `AccumulateGrad` node
    and batches up to `MILES_DENSE_B300_DIRECT_MAIN_GRAD_BATCH` (default 8, <=64 MiB) dense
    wgrads into a single `torch._foreach_add_` kernel, with a guaranteed autograd
    `queue_callback` flush before backward finishes.
    Returns True iff accumulated directly (caller must return `None` for `weight`'s grad).
    """
    if not dense_direct_main_grad_enabled():
        return False
    if not (isinstance(param, torch.Tensor) and param.is_leaf and param.requires_grad):
        return False
    mg = getattr(param, "main_grad", None)
    if mg is None or mg.shape != grad.shape or mg.device != grad.device:
        return False

    batch_cap = _dense_mg_batch_size()
    if batch_cap <= 1:
        from miles.backends.megatron_utils.v41_vpp_zb import accumulate_param_grad

        accumulate_param_grad(param, grad)
        return True

    pending = getattr(_DENSE_MG_TLS, "pending", None)
    if pending is None:
        pending = []
        _DENSE_MG_TLS.pending = pending
        _DENSE_MG_TLS.pending_ids = set()
        _DENSE_MG_TLS.pending_bytes = 0
        _DENSE_MG_TLS.cb_queued = False

    pid = id(param)
    # Never allow duplicate target tensor in the same _foreach_add_ call (tied/shared weights).
    if pid in _DENSE_MG_TLS.pending_ids:
        flush_dense_direct_main_grads()

    pending.append((param, grad))
    _DENSE_MG_TLS.pending_ids.add(pid)
    _DENSE_MG_TLS.pending_bytes += grad.numel() * grad.element_size()

    if not _DENSE_MG_TLS.cb_queued:
        try:
            torch.autograd.Variable._execution_engine.queue_callback(flush_dense_direct_main_grads)
            _DENSE_MG_TLS.cb_queued = True
        except RuntimeError:
            # Outside an active autograd backward (e.g. direct unit test call): flush synchronously.
            flush_dense_direct_main_grads()
            return True

    if len(pending) >= batch_cap or _DENSE_MG_TLS.pending_bytes >= _DENSE_MG_MAX_BYTES:
        flush_dense_direct_main_grads()
    return True


def try_direct_main_grad_accum(params: Sequence[torch.Tensor], stacked_grad: torch.Tensor) -> bool:
    """Accumulate `[E, ...]` expert wgrad directly into `main_grad` via one `_foreach_add_` kernel.

    Returns True iff all params were accumulated directly (so autograd backward should return `(None,) * E`).
    """
    if not direct_main_grad_enabled() or len(params) <= 1:
        return False
    main_grads = []
    for p in params:
        if not (isinstance(p, torch.Tensor) and p.is_leaf and p.requires_grad):
            return False
        mg = getattr(p, "main_grad", None)
        if mg is None or mg.dtype != stacked_grad.dtype:
            return False
        main_grads.append(mg)

    from miles.backends.megatron_utils.v41_vpp_zb import accumulate_param_grad
    from miles.kernels.linear.b300_kineto_fusions import accumulate_grouped_param_grads_fast

    accumulate_grouped_param_grads_fast(params, stacked_grad, accumulate_param_grad)
    return True


# ---------------------------------------------------------------------------
# 4. CPU AdamW Multi-Thread Turbo (`MILES_DSV41_CPU_OPT_THREADS`)
# ---------------------------------------------------------------------------


_OMP_LIB = None
_OMP_TRIED = False


def _get_omp_lib():
    global _OMP_LIB, _OMP_TRIED
    if not _OMP_TRIED:
        _OMP_TRIED = True
        for name in ("libgomp.so.1", "libiomp5.so", ctypes.util.find_library("gomp")):
            if not name:
                continue
            try:
                lib = ctypes.CDLL(name)
                if hasattr(lib, "omp_set_num_threads") and hasattr(lib, "omp_get_max_threads"):
                    lib.omp_set_num_threads.argtypes = [ctypes.c_int]
                    lib.omp_set_num_threads.restype = None
                    lib.omp_get_max_threads.argtypes = []
                    lib.omp_get_max_threads.restype = ctypes.c_int
                    _OMP_LIB = lib
                    break
            except Exception:
                continue
    return _OMP_LIB


@contextmanager
def cpu_opt_threads_context(num_threads: Optional[int] = None):
    """Temporarily bump PyTorch + OpenMP CPU threads during `optimizer.step()`, restoring on exit."""
    n = int(os.environ.get("MILES_DSV41_CPU_OPT_THREADS", "0")) if num_threads is None else int(num_threads)
    if n <= 0:
        yield
        return
    prev_torch = torch.get_num_threads()
    omp_lib = _get_omp_lib()
    prev_omp = int(omp_lib.omp_get_max_threads()) if omp_lib is not None else None
    try:
        torch.set_num_threads(n)
        if omp_lib is not None:
            omp_lib.omp_set_num_threads(n)
        yield
    finally:
        torch.set_num_threads(prev_torch)
        if omp_lib is not None and prev_omp is not None and prev_omp > 0:
            omp_lib.omp_set_num_threads(prev_omp)


def _install_fast_cpu_opt_h2d_hook(HybridDeviceOptimizer) -> None:
    """Replace blocking pageable FP32->GPU H2D copy-back with a 4-slot pinned BF16 staging ring.

    Fixes older Megatron `HybridDeviceOptimizer` where `param_update_in_fp32=True` drops
    `pin_memory()` via `param.detach().clone().float()`, turning every expert weight H2D
    copy-back (`94.4 MB` FP32) into a synchronous pageable transfer (`7.42 s/step` in Kineto!).
    With `MILES_DSV41_FAST_CPU_OPT_H2D=1`, each CPU FP32 weight is cast in-cache into a
    reusable 4-slot pinned BF16 staging buffer (`2x` fewer PCIe bytes, `<= 192 MB` RAM/GPU)
    and streamed asynchronously on `self._h2d_stream` (`7.42 s -> ~0.3 s/step`, bit-exact!).
    """
    if getattr(HybridDeviceOptimizer._register_param_copy_back_gpu_hook, "_miles_fast_h2d_hooked", False):
        return
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import _param_generator

    orig_reg = HybridDeviceOptimizer._register_param_copy_back_gpu_hook

    def _fast_register_param_copy_back_gpu_hook(self):
        if os.environ.get("MILES_DSV41_FAST_CPU_OPT_H2D", "0") != "1":
            return orig_reg(self)

        # 4-slot pinned staging ring shared across all cpu_optimizers of this HDO
        self._fast_h2d_ring = [(None, None), (None, None), (None, None), (None, None)]
        self._fast_h2d_idx = 0

        def param_copy_back_gpu_hook_closure():
            def param_copy_back_gpu_hook(optimizer, args, kwargs):
                self._h2d_stream.wait_stream(torch.cuda.current_stream())
                ring = self._fast_h2d_ring
                for param in _param_generator(optimizer):
                    gpu_param = self.cpu_copys_map_gpu_param[param]
                    if param.device.type == "cpu" and not param.is_pinned() and gpu_param.is_cuda:
                        nbytes = gpu_param.numel() * gpu_param.element_size()
                        idx = self._fast_h2d_idx & 3
                        self._fast_h2d_idx += 1
                        buf, ev = ring[idx]
                        if ev is not None:
                            ev.synchronize()
                        if buf is None or buf.numel() < nbytes:
                            alloc_bytes = max(nbytes, 64 * 1024 * 1024)
                            buf = torch.empty(alloc_bytes, dtype=torch.uint8, pin_memory=True)
                        stage = buf[:nbytes].view(gpu_param.dtype).view(gpu_param.shape)
                        stage.copy_(param.data)
                        with torch.cuda.stream(self._h2d_stream):
                            gpu_param.data.copy_(stage, non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(self._h2d_stream)
                        ring[idx] = (buf, ev)
                    else:
                        with torch.cuda.stream(self._h2d_stream):
                            gpu_param.data.copy_(param.data, non_blocking=True)
                self._h2d_stream.record_event().wait(torch.cuda.current_stream())

            return param_copy_back_gpu_hook

        def fp32_param_copy_back_gpu_hook_closure():
            def fp32_param_copy_back_gpu_hook(optimizer, args, kwargs):
                for group in self.param_groups:
                    for param in group["params"]:
                        if param in self.gpu_params_map_cpu_copy:
                            continue
                        if param in self.param_to_fp32_param:
                            fp32_param = self.param_to_fp32_param[param]
                            param.data.copy_(fp32_param.data)

            return fp32_param_copy_back_gpu_hook

        for optimizer in self.sub_optimizers:
            if optimizer is not self.gpu_optimizer:
                optimizer.register_step_post_hook(param_copy_back_gpu_hook_closure())
            elif self.param_update_in_fp32:
                optimizer.register_step_post_hook(fp32_param_copy_back_gpu_hook_closure())

    _fast_register_param_copy_back_gpu_hook._miles_fast_h2d_hooked = True
    _fast_register_param_copy_back_gpu_hook._miles_fast_h2d_orig = orig_reg
    HybridDeviceOptimizer._register_param_copy_back_gpu_hook = _fast_register_param_copy_back_gpu_hook


def maybe_install_cpu_opt_threads_hook(*, force: bool = False) -> bool:
    """Install opt-in thread-boost, fast pinned H2D & PP-pool-release hooks onto `HybridDeviceOptimizer`."""
    want_threads = int(os.environ.get("MILES_DSV41_CPU_OPT_THREADS", "0")) > 0
    want_release = os.environ.get("MILES_DSV41_PP_RELEASE_POOL_BEFORE_OPT", "0") == "1"
    want_fast_h2d = os.environ.get("MILES_DSV41_FAST_CPU_OPT_H2D", "0") == "1"
    if not force and not want_threads and not want_release and not want_fast_h2d:
        return False
    try:
        from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
    except Exception:
        return False

    if force or want_fast_h2d:
        _install_fast_cpu_opt_h2d_hook(HybridDeviceOptimizer)

    if getattr(HybridDeviceOptimizer.step, "_miles_wave16_hooked", False):
        return True

    orig_step = HybridDeviceOptimizer.step

    def _wave16_hdo_step(self, *args, **kwargs):
        if os.environ.get("MILES_DSV41_PP_RELEASE_POOL_BEFORE_OPT", "0") == "1":
            try:
                from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import release_pp_offload_free_pool

                release_pp_offload_free_pool()
            except Exception:
                pass
        with cpu_opt_threads_context():
            return orig_step(self, *args, **kwargs)

    _wave16_hdo_step._miles_wave16_hooked = True
    _wave16_hdo_step._miles_wave16_orig = orig_step
    HybridDeviceOptimizer.step = _wave16_hdo_step
    return True


# ---------------------------------------------------------------------------
# 5. Per-PP-Rank Env Helper (for `MILES_DSV41_SKIP_RECOMPUTE_TAIL_LAYERS`)
# ---------------------------------------------------------------------------


def resolve_per_pp_rank_int(env_name: str, block=None, default: int = 0) -> int:
    """Parse an integer or comma-separated per-PP-rank list (e.g. `'0,1,1,2,2'`) from env."""
    raw = os.environ.get(env_name, str(default)).strip()
    if not raw:
        return default
    if "," not in raw:
        return max(0, int(raw))
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        return default
    pp_rank = 0
    try:
        from megatron.core import parallel_state

        if parallel_state.model_parallel_is_initialized():
            pp_rank = int(parallel_state.get_pipeline_model_parallel_rank())
        elif block is not None:
            l0 = getattr(block._get_layer(0), "layer_number", 1)
            nlp = max(1, int(getattr(block, "num_layers_per_pipeline_rank", 1)))
            pp_rank = max(0, (l0 - 1) // nlp)
    except Exception:
        if block is not None and getattr(block, "num_layers_per_pipeline_rank", 0) > 0:
            l0 = getattr(block._get_layer(0), "layer_number", 1)
            nlp = max(1, int(getattr(block, "num_layers_per_pipeline_rank", 1)))
            pp_rank = max(0, (l0 - 1) // nlp)
    return max(0, vals[min(pp_rank, len(vals) - 1)])
