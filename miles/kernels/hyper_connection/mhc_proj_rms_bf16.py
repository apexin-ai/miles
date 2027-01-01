"""Fused BF16-input FP32-accum mHC Projection + RMS Norm (`MILES_DSV41_FUSED_MHC_PROJ=1`).

Eliminates the 2.64 GB `[T=32320, D=20480]` BF16->FP32 activation cast and separate
`torch.matmul` + `x.norm` + `Memcpy DtoD` overhead in `V41HyperConnection._projection_and_get_norm`
(Kineto 5N 256K: `57.9 ms` = `4.68%` GPU, `~8.3 ms/layer`, `2.64 GB` transient HBM).

Exact formula matched to Megatron-Core `HyperConnectionModule._projection_and_get_norm` /
`native_proj_rms` (`megatron/core/transformer/hyper_connection.py`):
  - Forward (FP32 accumulation):
      proj[t, m] = sum_d float(x[t, d]) * float(W[m, d])
      rms[t]     = sqrt(sum_d float(x[t, d])^2) / sqrt(D)
      r[t]       = 1.0 / (rms[t] + eps)
  - Backward (single-pass fused `dx + dW` reading BF16 `x` ONCE, writing BF16 `dx` directly):
      c[t]       = -dr[t] * r[t]^2 / (D * rms[t])   (0 if rms[t] == 0)
      dx[t, d]   = bfloat16(sum_m dproj[t, m] * W[m, d] + c[t] * float(x[t, d]))
      dW[m, d]   = sum_t dproj[t, m] * float(x[t, d])

Memory & roofline at `T=32320, D=20480, M=24` on B300 (`6.48 TB/s`, 148 SMs, 96 MB L2):
  - `W` (`[24, 20480]` FP32 = `1.97 MB`) and `dproj` (`[32320, 24]` FP32 = `3.10 MB`) stay 100% L2-resident.
  - FWD streams BF16 `x` (`1.32 GB`) ONCE -> `~0.24 ms` (SOL `0.205 ms`).
  - BWD streams BF16 `x` (`1.32 GB`) ONCE, writes BF16 `dx` (`1.32 GB`) + `dw_partial` (`63 MB`) -> `~0.48 ms` (SOL `0.42 ms`).
  - Saves BF16 `x` (already retained by `BroadcastTensorFused`) -> **0 bytes extra activation HBM** (`-2.64 GB` peak).
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _mhc_proj_rms_fwd_kernel(
    x_ptr,
    w_ptr,
    proj_ptr,
    r_ptr,
    rms_ptr,
    T,
    D,
    M,
    eps,
    inv_sqrt_D,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Single-pass FWD: streams BF16 `x [T, D]` once, computes FP32 `proj [T, M]`, `r [T]`, `rms [T]`."""
    pid_t = tl.program_id(0)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    acc = tl.zeros([BLOCK_T, BLOCK_M], dtype=tl.float32)
    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)

    t_base = t_offs.to(tl.int64)[:, None] * D
    m_base = m_offs.to(tl.int64)[:, None] * D

    for d0 in range(0, D, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        x_tile = tl.load(
            x_ptr + t_base + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_sq += tl.sum(x_tile * x_tile, axis=1)

        # Load W [BLOCK_M, BLOCK_D] 100% coalesced along D, then transpose in-register for dot
        w_tile = tl.load(
            w_ptr + m_base + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc, input_precision=DOT_PREC)

    rms = tl.sqrt(sum_sq) * inv_sqrt_D
    r = 1.0 / (rms + eps)

    tl.store(
        proj_ptr + t_offs.to(tl.int64)[:, None] * M + m_offs[None, :],
        acc,
        mask=t_mask[:, None] & m_mask[None, :],
    )
    tl.store(r_ptr + t_offs, r, mask=t_mask)
    tl.store(rms_ptr + t_offs, rms, mask=t_mask)


@triton.jit
def _mhc_proj_rms_bwd_fused_kernel(
    x_ptr,
    w_ptr,
    dproj_ptr,
    c_ptr,
    dx_ptr,
    dw_part_ptr,
    T,
    D,
    M,
    rows_per_split,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    DOT_PREC: tl.constexpr,
):
    """Single-pass fused BWD: reads BF16 `x` ONCE per `(split_t, d_tile)` to compute both BF16 `dx` and partial FP32 `dW`."""
    sid = tl.program_id(0)
    pid_d = tl.program_id(1)

    t_start = sid * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, T)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    if NEED_DX:
        # Load W [BLOCK_M, BLOCK_D] ONCE per CTA (reused across all BLOCK_T iterations)
        w_tile = tl.load(
            w_ptr + m_offs.to(tl.int64)[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

    if NEED_DW:
        dw_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        t_offs = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offs < t_end
        t_xbase = t_offs.to(tl.int64)[:, None] * D + d_offs[None, :]

        x_tile = tl.load(
            x_ptr + t_xbase,
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        dproj_tile = tl.load(
            dproj_ptr + t_offs.to(tl.int64)[:, None] * M + m_offs[None, :],
            mask=t_mask[:, None] & m_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        if NEED_DX:
            c_vec = tl.load(c_ptr + t_offs, mask=t_mask, other=0.0)
            dx_tile = tl.dot(dproj_tile, w_tile, input_precision=DOT_PREC) + c_vec[:, None] * x_tile
            tl.store(
                dx_ptr + t_xbase,
                dx_tile.to(dx_ptr.dtype.element_ty),
                mask=t_mask[:, None] & d_mask[None, :],
            )

        if NEED_DW:
            dw_acc = tl.dot(tl.trans(dproj_tile), x_tile, dw_acc, input_precision=DOT_PREC)

    if NEED_DW:
        part_base = sid.to(tl.int64) * M * D + m_offs.to(tl.int64)[:, None] * D + d_offs[None, :]
        tl.store(dw_part_ptr + part_base, dw_acc, mask=m_mask[:, None] & d_mask[None, :])


@triton.jit
def _mhc_proj_rms_fwd_v2_kernel(
    x_ptr,
    w_ptr,
    proj_ptr,
    r_ptr,
    rms_ptr,
    T,
    D,
    M,
    eps,
    inv_sqrt_D,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_PREC: tl.constexpr,
    D_DIV8: tl.constexpr,
):
    """Wave 17 v2 FWD: `BLOCK_T=32, BLOCK_D=128, nw=4` (4 CTAs/SM, 16B cp.async, `evict_first` streaming `x`)."""
    pid_t = tl.program_id(0)
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    if D_DIV8:
        tl.assume(D % 8 == 0)

    acc = tl.zeros([BLOCK_T, BLOCK_M], dtype=tl.float32)
    sum_sq = tl.zeros([BLOCK_T], dtype=tl.float32)

    t_base = t_offs.to(tl.int64)[:, None] * D
    m_base = m_offs.to(tl.int64)[:, None] * D

    for d0 in range(0, D, BLOCK_D):
        d_offs = d0 + tl.arange(0, BLOCK_D)
        if D_DIV8:
            d_offs = tl.max_contiguous(tl.multiple_of(d_offs, 8), BLOCK_D)
        d_mask = d_offs < D

        x_tile = tl.load(
            x_ptr + t_base + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        sum_sq += tl.sum(x_tile * x_tile, axis=1)

        w_tile = tl.load(
            w_ptr + m_base + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc, input_precision=DOT_PREC)

    rms = tl.sqrt(sum_sq) * inv_sqrt_D
    r = 1.0 / (rms + eps)

    tl.store(
        proj_ptr + t_offs.to(tl.int64)[:, None] * M + m_offs[None, :],
        acc,
        mask=t_mask[:, None] & m_mask[None, :],
    )
    tl.store(r_ptr + t_offs, r, mask=t_mask)
    tl.store(rms_ptr + t_offs, rms, mask=t_mask)


@triton.jit
def _mhc_proj_rms_bwd_v2_kernel(
    x_ptr,
    w_ptr,
    dproj_ptr,
    c_ptr,
    dx_ptr,
    dw_part_ptr,
    T,
    D,
    M,
    rows_per_split,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    DOT_PREC: tl.constexpr,
    D_DIV8: tl.constexpr,
):
    """Wave 17 v2 BWD: `pid_d`-first L2-hot `dproj`, `BLOCK_T=32, BLOCK_D=128, nw=4` (3 CTAs/SM, 16B vec, `evict_first`)."""
    pid_d = tl.program_id(0)
    sid = tl.program_id(1)
    if D_DIV8:
        tl.assume(D % 8 == 0)

    t_start = sid * rows_per_split
    t_end = tl.minimum(t_start + rows_per_split, T)

    d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    if D_DIV8:
        d_offs = tl.max_contiguous(tl.multiple_of(d_offs, 8), BLOCK_D)
    d_mask = d_offs < D
    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < M

    if NEED_DX:
        w_tile = tl.load(
            w_ptr + m_offs.to(tl.int64)[:, None] * D + d_offs[None, :],
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)

    if NEED_DW:
        dw_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for t0 in range(t_start, t_end, BLOCK_T):
        t_offs = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offs < t_end
        t_xbase = t_offs.to(tl.int64)[:, None] * D + d_offs[None, :]

        x_tile = tl.load(
            x_ptr + t_xbase,
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)

        dproj_tile = tl.load(
            dproj_ptr + t_offs.to(tl.int64)[:, None] * M + m_offs[None, :],
            mask=t_mask[:, None] & m_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)

        if NEED_DX:
            c_vec = tl.load(c_ptr + t_offs, mask=t_mask, other=0.0, eviction_policy="evict_last")
            dx_tile = tl.dot(dproj_tile, w_tile, input_precision=DOT_PREC) + c_vec[:, None] * x_tile
            tl.store(
                dx_ptr + t_xbase,
                dx_tile.to(dx_ptr.dtype.element_ty),
                mask=t_mask[:, None] & d_mask[None, :],
                eviction_policy="evict_first",
            )

        if NEED_DW:
            dw_acc = tl.dot(tl.trans(dproj_tile), x_tile, dw_acc, input_precision=DOT_PREC)

    if NEED_DW:
        part_base = sid.to(tl.int64) * M * D + m_offs.to(tl.int64)[:, None] * D + d_offs[None, :]
        tl.store(dw_part_ptr + part_base, dw_acc, mask=m_mask[:, None] & d_mask[None, :])


def mhc_proj_v2_enabled() -> bool:
    return os.environ.get("MILES_DSV41_FUSED_MHC_PROJ_V2", "0") == "1"


def _select_dot_precision() -> str:
    """Choose Triton `tl.dot` precision: `tf32` (matches `allow_tf32=True` cuBLASLt, 0 spills) by default.

    Env override `MILES_DSV41_FUSED_MHC_PROJ_PREC` accepts `tf32` (default), `tf32x3`, or `ieee`.
    """
    override = os.environ.get("MILES_DSV41_FUSED_MHC_PROJ_PREC", "").strip().lower()
    if override in ("tf32", "tf32x3", "ieee"):
        return override
    if not torch.backends.cuda.matmul.allow_tf32:
        return "ieee"
    return "tf32"


def mhc_proj_rms_ref(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference matching `HyperConnectionModule._projection_and_get_norm`."""
    orig_shape = x.shape
    D = orig_shape[-1]
    M = weight.shape[0]
    x_f32 = x.reshape(-1, D).to(torch.float32)
    w_f32 = weight.to(torch.float32)
    proj = torch.matmul(x_f32, w_f32.t())
    norm = x_f32.norm(dim=-1, keepdim=True)
    v = norm / math.sqrt(D) + eps
    r = 1.0 / v
    return proj.view(*orig_shape[:-1], M), r.view(*orig_shape[:-1], 1)


def _mhc_proj_rms_analytic_fwd_cpu(
    x_2d: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch forward matching the exact kernel algebra (used for CPU execution & testing)."""
    D = x_2d.shape[1]
    x_f32 = x_2d.to(torch.float32)
    w_f32 = weight.to(torch.float32)
    proj = torch.matmul(x_f32, w_f32.t())
    sum_sq = (x_f32 * x_f32).sum(dim=-1)
    rms = torch.sqrt(sum_sq) * (1.0 / math.sqrt(D))
    r = 1.0 / (rms + eps)
    return proj, r, rms


def _mhc_proj_rms_analytic_bwd_cpu(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    r: torch.Tensor,
    rms: torch.Tensor,
    grad_proj: Optional[torch.Tensor],
    grad_r: Optional[torch.Tensor],
    need_dx: bool,
    need_dw: bool,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Pure-PyTorch analytical backward matching `_mhc_proj_rms_bwd_fused_kernel` exactly."""
    T, D = x_2d.shape
    x_f32 = x_2d.to(torch.float32)
    w_f32 = weight.to(torch.float32)
    dx = None
    dw = None
    if grad_r is not None:
        dr = grad_r.reshape(T).to(torch.float32)
        denom = float(D) * rms
        c = torch.where(rms > 0.0, -dr * (r * r) / denom.clamp_min(1e-30), torch.zeros_like(r))
    else:
        c = torch.zeros((T,), dtype=torch.float32, device=x_2d.device)

    if need_dx:
        if grad_proj is not None:
            dx_f32 = torch.matmul(grad_proj.to(torch.float32), w_f32) + c.unsqueeze(-1) * x_f32
        else:
            dx_f32 = c.unsqueeze(-1) * x_f32
        dx = dx_f32.to(x_2d.dtype)

    if need_dw:
        if grad_proj is not None:
            dw = torch.matmul(grad_proj.to(torch.float32).t(), x_f32).to(weight.dtype)
        else:
            dw = torch.zeros_like(weight)

    return dx, dw


def _mhc_proj_rms_triton_bwd(
    x_2d: torch.Tensor,
    w_c: torch.Tensor,
    r: torch.Tensor,
    rms: torch.Tensor,
    orig_shape: tuple[int, ...],
    T: int,
    D: int,
    M: int,
    need_dx: bool,
    need_dw: bool,
    grad_proj: Optional[torch.Tensor],
    grad_r: Optional[torch.Tensor],
    *,
    force_v2: bool = False,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Shared Triton BWD implementation (also reused by Wave 19-C1 Hybrid CUDA-FWD + Triton-v2-BWD)."""
    if T == 0 or (not need_dx and not need_dw):
        dx = torch.zeros(orig_shape, dtype=x_2d.dtype, device=x_2d.device) if need_dx else None
        dw = torch.zeros_like(w_c) if need_dw else None
        return dx, dw

    if grad_proj is None or not x_2d.is_cuda or M > 64:
        gp_2d = grad_proj.reshape(T, M) if grad_proj is not None else None
        dx_2d, dw = _mhc_proj_rms_analytic_bwd_cpu(
            x_2d, w_c, r, rms, gp_2d, grad_r, need_dx=need_dx, need_dw=need_dw
        )
        dx = dx_2d.view(orig_shape) if dx_2d is not None else None
        return dx, dw

    gp_2d = grad_proj.reshape(T, M).to(torch.float32).contiguous()
    if grad_r is not None:
        dr = grad_r.reshape(T).to(torch.float32)
        denom = float(D) * rms
        c = torch.where(rms > 0.0, -dr * (r * r) / denom.clamp_min(1e-30), torch.zeros_like(r)).contiguous()
    else:
        c = torch.zeros((T,), dtype=torch.float32, device=x_2d.device)

    block_m = max(16, triton.next_power_of_2(M))
    dot_prec = _select_dot_precision()
    use_v2 = force_v2 or mhc_proj_v2_enabled()
    if use_v2:
        block_t = 32
        block_d = 128
        split_t = min(16, max(1, triton.cdiv(T, block_t)))
    else:
        block_t = 64
        block_d = 64
        split_t = min(32, max(1, triton.cdiv(T, block_t)))
    rows_per_split = triton.cdiv(T, split_t)

    dx_2d = torch.empty_like(x_2d) if need_dx else x_2d
    dw_part = (
        torch.empty((split_t, M, D), dtype=torch.float32, device=x_2d.device)
        if need_dw
        else w_c
    )

    if use_v2:
        grid = (triton.cdiv(D, block_d), split_t)
        _mhc_proj_rms_bwd_v2_kernel[grid](
            x_2d,
            w_c,
            gp_2d,
            c,
            dx_2d,
            dw_part,
            T,
            D,
            M,
            rows_per_split,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            DOT_PREC=dot_prec,
            D_DIV8=(D % 8 == 0),
            num_warps=4,
            num_stages=3,
        )
    else:
        grid = (split_t, triton.cdiv(D, block_d))
        _mhc_proj_rms_bwd_fused_kernel[grid](
            x_2d,
            w_c,
            gp_2d,
            c,
            dx_2d,
            dw_part,
            T,
            D,
            M,
            rows_per_split,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            BLOCK_M=block_m,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            DOT_PREC=dot_prec,
            num_warps=8,
            num_stages=2,
        )

    dx = dx_2d.view(orig_shape) if need_dx else None
    if need_dw:
        dw_f32 = dw_part.squeeze(0) if split_t == 1 else dw_part.sum(dim=0)
        dw = dw_f32.to(w_c.dtype) if dw_f32.dtype != w_c.dtype else dw_f32
    else:
        dw = None
    return dx, dw


class _MHCProjRMSBF16Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        orig_shape = x.shape
        D = orig_shape[-1]
        T = x.numel() // D if D > 0 else 0
        M = weight.shape[0]
        x_2d = x.reshape(T, D).contiguous()
        w_c = weight.contiguous()

        if T == 0:
            proj = torch.empty((0, M), dtype=torch.float32, device=x.device)
            r = torch.empty((0,), dtype=torch.float32, device=x.device)
            rms = torch.empty((0,), dtype=torch.float32, device=x.device)
        elif x_2d.is_cuda and M <= 64 and D > 0:
            proj = torch.empty((T, M), dtype=torch.float32, device=x.device)
            r = torch.empty((T,), dtype=torch.float32, device=x.device)
            rms = torch.empty((T,), dtype=torch.float32, device=x.device)
            block_m = max(16, triton.next_power_of_2(M))
            dot_prec = _select_dot_precision()
            if mhc_proj_v2_enabled():
                block_t = 64
                block_d = 64
                grid = (triton.cdiv(T, block_t),)
                _mhc_proj_rms_fwd_v2_kernel[grid](
                    x_2d,
                    w_c,
                    proj,
                    r,
                    rms,
                    T,
                    D,
                    M,
                    float(eps),
                    1.0 / math.sqrt(D),
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                    BLOCK_M=block_m,
                    DOT_PREC=dot_prec,
                    D_DIV8=(D % 8 == 0),
                    num_warps=8,
                    num_stages=3,
                )
            else:
                block_t = 64
                block_d = 64
                grid = (triton.cdiv(T, block_t),)
                _mhc_proj_rms_fwd_kernel[grid](
                    x_2d,
                    w_c,
                    proj,
                    r,
                    rms,
                    T,
                    D,
                    M,
                    float(eps),
                    1.0 / math.sqrt(D),
                    BLOCK_T=block_t,
                    BLOCK_D=block_d,
                    BLOCK_M=block_m,
                    DOT_PREC=dot_prec,
                    num_warps=8,
                    num_stages=2,
                )
        else:
            proj, r, rms = _mhc_proj_rms_analytic_fwd_cpu(x_2d, w_c, float(eps))

        ctx.save_for_backward(x_2d, w_c, r, rms)
        ctx.orig_shape = orig_shape
        ctx.T = T
        ctx.D = D
        ctx.M = M
        return proj.view(*orig_shape[:-1], M), r.view(*orig_shape[:-1], 1)

    @staticmethod
    def backward(ctx, grad_proj: Optional[torch.Tensor], grad_r: Optional[torch.Tensor]):
        x_2d, w_c, r, rms = ctx.saved_tensors
        dx, dw = _mhc_proj_rms_triton_bwd(
            x_2d,
            w_c,
            r,
            rms,
            ctx.orig_shape,
            ctx.T,
            ctx.D,
            ctx.M,
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[1],
            grad_proj,
            grad_r,
            force_v2=False,
        )
        return dx, dw, None


def mhc_proj_rms_bf16(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused BF16-input FP32-accum mHC projection + RMS norm with single-pass fused `dx+dW` backward."""
    if weight.shape[0] > 64 or x.shape[-1] == 0:
        return mhc_proj_rms_ref(x, weight, eps)
    cuda_mode_raw = os.environ.get("MILES_DSV41_FUSED_MHC_PROJ_CUDA", "0").strip().lower()
    if (
        cuda_mode_raw not in ("", "0", "off", "false", "no")
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and weight.shape[0] <= 32
        and _select_dot_precision() == "tf32"
    ):
        from miles.kernels.hyper_connection.mhc_proj_rms_cuda import (
            _MHCProjRMSCUDAFunc,
            _load_mhc_cuda_lib,
            mhc_proj_cuda_mode,
        )

        mode = mhc_proj_cuda_mode()
        if mode != "off" and _load_mhc_cuda_lib() is not None:
            return _MHCProjRMSCUDAFunc.apply(x, weight, float(eps), mode != "full")
    return _MHCProjRMSBF16Func.apply(x, weight, float(eps))
