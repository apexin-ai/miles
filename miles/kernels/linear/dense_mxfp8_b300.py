"""B300 (sm_103a) Step-Cached Dense Linear MXFP8 (DeepGEMM tcgen05, recipe=(1, 1, 32)).

Implements DeepSeek-V3 §3.3.3 style FP8/MXFP8 dense linear layers with step-level
weight caching (quantize & transpose weights once per optimizer step, invalidated on
zero_grad_buffer / version change) and compact FP8 activation saving for Wgrad.

Gated behind env MILES_DSV41_B300_DENSE_MXFP8=1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from miles.backends.megatron_utils.v41_vpp_zb import (
    enqueue_b300_dense_mxfp8_wgrad,
    get_weight_grad_store,
)
from miles.kernels.linear.b300_kineto_fusions import (
    dense_dual_quant_v4_or_v3 as _dense_dual_quant,
    dense_use_v4 as _dense_use_v4,
)
from miles.kernels.linear.b300_wave16_fusions import (
    try_direct_single_param_main_grad_accum as _try_direct_dense_main_grad,
)
from miles.kernels.moe.grouped_mlp_b300 import (
    quant_bf16_to_mxfp8_row_tma,
    quant_weight_transpose_to_mxfp8_tma,
)

_DENSE_W_CACHE: dict[int, dict] = {}
_DENSE_CACHE_EPOCH: int = 0
_KS_TENSOR_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _get_ks_tensor(M: int, device: torch.device) -> torch.Tensor:
    key = (M, device.index if device.index is not None else 0)
    t = _KS_TENSOR_CACHE.get(key)
    if t is None:
        t = torch.tensor([M], dtype=torch.int32, device=device)
        _KS_TENSOR_CACHE[key] = t
    return t


def clear_b300_dense_mxfp8_cache() -> None:
    """Invalidate & free all cached step-level MXFP8 dense weights."""
    global _DENSE_CACHE_EPOCH
    _DENSE_CACHE_EPOCH += 1
    _DENSE_W_CACHE.clear()


def _get_or_quant_dense_weight(w: torch.Tensor) -> dict:
    key = id(w)
    ver = (w._version, w.data_ptr())
    entry = _DENSE_W_CACHE.get(key)
    if entry is not None and entry["epoch"] == _DENSE_CACHE_EPOCH and entry["ver"] == ver:
        return entry
    wq, wsf = quant_bf16_to_mxfp8_row_tma(w)
    wtq_3d, wtsf_3d = quant_weight_transpose_to_mxfp8_tma(w.unsqueeze(0))
    entry = {
        "epoch": _DENSE_CACHE_EPOCH,
        "ver": ver,
        "wq": wq,
        "wsf": wsf,
        "wtq": wtq_3d.squeeze(0),
        "wtsf": wtsf_3d.squeeze(0),
    }
    _DENSE_W_CACHE[key] = entry
    return entry


class _B300DenseMXFP8Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        import deep_gemm

        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        N = weight.shape[0]
        x2d = x.reshape(M, K).contiguous()
        entry = _get_or_quant_dense_weight(weight)
        recipe = (1, 1, 32)

        use_kgrp = ctx.needs_input_grad[1] and (M % 128 == 0)
        if use_kgrp:
            # Single-pass dual quant reads x2d ONCE -> (xq, xsf) for FWD + (xkq, xksf) saved for WGRAD!
            xq, xsf, xkq, xksf = _dense_dual_quant(x2d, M)
            y2d = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            deep_gemm.fp8_gemm_nt((xq, xsf), (entry["wq"], entry["wsf"]), y2d, recipe=recipe)
            del xq, xsf
            ctx.save_for_backward(xkq, xksf, weight)
        else:
            xq, xsf = quant_bf16_to_mxfp8_row_tma(x2d)
            y2d = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
            deep_gemm.fp8_gemm_nt((xq, xsf), (entry["wq"], entry["wsf"]), y2d, recipe=recipe)
            del xq, xsf
            if ctx.needs_input_grad[1]:
                xtq_3d, xtsf_3d = quant_weight_transpose_to_mxfp8_tma(x2d.unsqueeze(0))
                ctx.save_for_backward(xtq_3d.squeeze(0), xtsf_3d.squeeze(0), weight)
            else:
                ctx.save_for_backward(weight)
        ctx.orig_shape = orig_shape
        ctx.has_xt = ctx.needs_input_grad[1]
        ctx.use_kgrp = use_kgrp
        return y2d.reshape(*orig_shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        import deep_gemm

        orig_shape = ctx.orig_shape
        K = orig_shape[-1]
        M = grad_out.numel() // grad_out.shape[-1]
        N = grad_out.shape[-1]
        dy2d = grad_out.reshape(M, N).contiguous()
        recipe = (1, 1, 32)

        if ctx.has_xt:
            saved_xq, saved_xsf, weight = ctx.saved_tensors
        else:
            (weight,) = ctx.saved_tensors
            saved_xq = saved_xsf = None

        entry = _get_or_quant_dense_weight(weight)

        wgrad_store = get_weight_grad_store()
        defer_w = ctx.needs_input_grad[1] and wgrad_store.can_defer_params((weight,))

        dx = None
        dw = None
        use_psum = _dense_use_v4()
        if ctx.use_kgrp and ctx.needs_input_grad[0] and ctx.needs_input_grad[1]:
            # Single-pass dual quant reads dy2d ONCE -> (dyq, dysf) for DGRAD + (dykq, dyksf) for WGRAD!
            dyq, dysf, dykq, dyksf = _dense_dual_quant(dy2d, M)
            dx2d = torch.empty((M, K), dtype=torch.bfloat16, device=grad_out.device)
            deep_gemm.fp8_gemm_nt((dyq, dysf), (entry["wtq"], entry["wtsf"]), dx2d, recipe=recipe)
            del dyq, dysf
            dx = dx2d.reshape(orig_shape)

            if defer_w:
                enqueue_b300_dense_mxfp8_wgrad(
                    weight=weight,
                    dy_q=dykq,
                    dy_sf=dyksf,
                    x_q=saved_xq,
                    x_sf=saved_xsf,
                    M=M,
                    N=N,
                    K=K,
                    use_kgrp=True,
                    ks_tensor=_get_ks_tensor(M, grad_out.device),
                    use_psum_layout=use_psum,
                    store=wgrad_store,
                )
                return dx, None
            dw_3d = torch.empty((1, N, K), dtype=weight.dtype, device=grad_out.device)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dykq, dyksf), (saved_xq, saved_xsf), dw_3d, [M], _get_ks_tensor(M, grad_out.device),
                recipe=recipe, use_psum_layout=use_psum,
            )
            del dykq, dyksf
            dw = dw_3d.squeeze(0)
            if _try_direct_dense_main_grad(weight, dw):
                dw = None
            return dx, dw

        if ctx.needs_input_grad[0]:
            dyq, dysf = quant_bf16_to_mxfp8_row_tma(dy2d)
            dx2d = torch.empty((M, K), dtype=torch.bfloat16, device=grad_out.device)
            deep_gemm.fp8_gemm_nt((dyq, dysf), (entry["wtq"], entry["wtsf"]), dx2d, recipe=recipe)
            del dyq, dysf
            dx = dx2d.reshape(orig_shape)

        if ctx.needs_input_grad[1]:
            if ctx.use_kgrp:
                _, _, dykq, dyksf = _dense_dual_quant(dy2d, M)
                if defer_w:
                    enqueue_b300_dense_mxfp8_wgrad(
                        weight=weight, dy_q=dykq, dy_sf=dyksf, x_q=saved_xq, x_sf=saved_xsf,
                        M=M, N=N, K=K, use_kgrp=True, ks_tensor=_get_ks_tensor(M, grad_out.device),
                        use_psum_layout=use_psum, store=wgrad_store,
                    )
                else:
                    dw_3d = torch.empty((1, N, K), dtype=weight.dtype, device=grad_out.device)
                    deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                        (dykq, dyksf), (saved_xq, saved_xsf), dw_3d, [M], _get_ks_tensor(M, grad_out.device),
                        recipe=recipe, use_psum_layout=use_psum,
                    )
                    del dykq, dyksf
                    dw = dw_3d.squeeze(0)
                    if _try_direct_dense_main_grad(weight, dw):
                        dw = None
            else:
                dytq_3d, dytsf_3d = quant_weight_transpose_to_mxfp8_tma(dy2d.unsqueeze(0))
                if defer_w:
                    enqueue_b300_dense_mxfp8_wgrad(
                        weight=weight, dy_q=dytq_3d.squeeze(0), dy_sf=dytsf_3d.squeeze(0),
                        x_q=saved_xq, x_sf=saved_xsf, M=M, N=N, K=K, use_kgrp=False, store=wgrad_store,
                    )
                else:
                    dw = torch.empty((N, K), dtype=weight.dtype, device=grad_out.device)
                    deep_gemm.fp8_gemm_nt((dytq_3d.squeeze(0), dytsf_3d.squeeze(0)), (saved_xq, saved_xsf), dw, recipe=recipe)
                    del dytq_3d, dytsf_3d
                    if _try_direct_dense_main_grad(weight, dw):
                        dw = None

        return dx, dw


def b300_dense_mxfp8_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Drop-in BF16->MXFP8->BF16 linear with step-level weight cache on B300 sm_103a."""
    K = x.shape[-1]
    N = weight.shape[0]
    M = x.numel() // K if K > 0 else 0
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or M < 128
        or (M % 32 != 0)
        or (K % 32 != 0)
        or (N % 32 != 0)
    ):
        return F.linear(x, weight)
    return _B300DenseMXFP8Func.apply(x, weight)
