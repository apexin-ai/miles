"""P9A: Single-pass 100%-lane CUDA Weighted & Unweighted SwiGLU for Megatron MoE (MILES_MOE_SWIGLU_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so, resolve_kernel_so

_LIB = None
_LIB_TRIED = False
_INSTALLED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_moe_weighted_swiglu.so"
_LOCAL_CU = Path(__file__).resolve().parent / "moe_weighted_swiglu_cuda.cu"
_REQ_SYMS = (
    "launch_weighted_swiglu_fwd_bf16",
    "launch_weighted_swiglu_bwd_bf16",
    "launch_swiglu_fwd_bf16_d640",
    "launch_swiglu_bwd_bf16_d640",
    "launch_swiglu_fwd_bf16",
    "launch_swiglu_bwd_bf16",
)


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_MOE_SWIGLU_CUDA", "1") == "1" and resolve_kernel_so(_LOCAL_SO) is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(_LOCAL_SO, cu_source_path=_LOCAL_CU, required_symbols=_REQ_SYMS, tag="MOE-SWIGLU-CUDA")
        if lib is not None:
            lib.launch_weighted_swiglu_fwd_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_weighted_swiglu_fwd_bf16.restype = ctypes.c_int
            lib.launch_weighted_swiglu_bwd_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_weighted_swiglu_bwd_bf16.restype = ctypes.c_int
            lib.launch_swiglu_fwd_bf16_d640.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_swiglu_fwd_bf16_d640.restype = ctypes.c_int
            lib.launch_swiglu_bwd_bf16_d640.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_swiglu_bwd_bf16_d640.restype = ctypes.c_int
            lib.launch_swiglu_fwd_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_swiglu_fwd_bf16.restype = ctypes.c_int
            lib.launch_swiglu_bwd_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_swiglu_bwd_bf16.restype = ctypes.c_int
            _LIB = lib
    return _LIB


@torch.compiler.disable
def fast_weighted_swiglu_fwd(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor | None:
    lib = _get_lib()
    if (
        lib is None
        or not y.is_cuda
        or not weights.is_cuda
        or y.dim() != 2
        or y.dtype != torch.bfloat16
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or y.shape[-1] <= 0
        or (y.shape[-1] % 8) != 0
        or weights.numel() != y.shape[0]
        or (torch.is_grad_enabled() and (y.requires_grad or weights.requires_grad))
    ):
        return None
    y_c = y.contiguous()
    w_c = weights.contiguous()
    if (y_c.data_ptr() & 7) != 0:
        return None
    M = y_c.shape[0]
    d_ff = y_c.shape[-1] // 2
    out = torch.empty((M, d_ff), dtype=torch.bfloat16, device=y_c.device)
    if M > 0:
        if (out.data_ptr() & 7) != 0:
            return None
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = lib.launch_weighted_swiglu_fwd_bf16(
            y_c.data_ptr(), w_c.data_ptr(), out.data_ptr(),
            int(M), int(d_ff), 1 if w_c.dtype == torch.float32 else 0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            return None
    return out


@torch.compiler.disable
def fast_weighted_swiglu_bwd(
    g: torch.Tensor, y: torch.Tensor, weights: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    # P0-02: strict 2D shape, CUDA device, non-broadcast weights.numel()==M, and 8B alignment checks
    lib = _get_lib()
    if (
        lib is None
        or not y.is_cuda
        or not g.is_cuda
        or not weights.is_cuda
        or y.dim() != 2
        or g.dim() != 2
        or y.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or y.shape[-1] <= 0
        or (y.shape[-1] % 8) != 0
        or g.shape != (y.shape[0], y.shape[-1] // 2)
        or weights.numel() != y.shape[0]
        or (torch.is_grad_enabled() and (g.requires_grad or y.requires_grad or weights.requires_grad))
    ):
        return None
    g_c = g.contiguous()
    y_c = y.contiguous()
    w_c = weights.contiguous()
    if (y_c.data_ptr() & 7) != 0 or (g_c.data_ptr() & 7) != 0:
        return None
    M = y_c.shape[0]
    d_ff = y_c.shape[-1] // 2
    dy = torch.empty_like(y_c)
    dw = torch.empty_like(w_c)
    if M > 0:
        if (dy.data_ptr() & 7) != 0:
            return None
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = lib.launch_weighted_swiglu_bwd_bf16(
            g_c.data_ptr(), y_c.data_ptr(), w_c.data_ptr(), dy.data_ptr(), dw.data_ptr(),
            int(M), int(d_ff), 1 if w_c.dtype == torch.float32 else 0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            return None
    return dy, dw


@torch.compiler.disable
def fast_swiglu_fwd(y: torch.Tensor) -> torch.Tensor | None:
    lib = _get_lib()
    if (
        lib is None
        or not y.is_cuda
        or y.dim() < 2
        or y.dtype != torch.bfloat16
        or y.shape[-1] <= 0
        or (y.shape[-1] % 8) != 0
        or (torch.is_grad_enabled() and y.requires_grad)
    ):
        return None
    y_c = y.contiguous()
    if (y_c.data_ptr() & 7) != 0:
        return None
    d_ff = y_c.shape[-1] // 2
    out_shape = (*y_c.shape[:-1], d_ff)
    M = y_c.numel() // y_c.shape[-1]
    out = torch.empty(out_shape, dtype=torch.bfloat16, device=y_c.device)
    if M > 0:
        if (out.data_ptr() & 7) != 0:
            return None
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = lib.launch_swiglu_fwd_bf16(
            y_c.data_ptr(), out.data_ptr(), int(M), int(d_ff), ctypes.c_void_p(stream)
        )
        if rc != 0:
            return None
    return out


@torch.compiler.disable
def fast_swiglu_bwd(g: torch.Tensor, y: torch.Tensor) -> torch.Tensor | None:
    lib = _get_lib()
    if (
        lib is None
        or not y.is_cuda
        or not g.is_cuda
        or y.dim() < 2
        or g.dim() != y.dim()
        or y.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or y.shape[-1] <= 0
        or (y.shape[-1] % 8) != 0
        or g.shape != (*y.shape[:-1], y.shape[-1] // 2)
        or (torch.is_grad_enabled() and (g.requires_grad or y.requires_grad))
    ):
        return None
    g_c = g.contiguous()
    y_c = y.contiguous()
    if (y_c.data_ptr() & 7) != 0 or (g_c.data_ptr() & 7) != 0:
        return None
    d_ff = y_c.shape[-1] // 2
    M = y_c.numel() // y_c.shape[-1]
    dy = torch.empty_like(y_c)
    if M > 0:
        if (dy.data_ptr() & 7) != 0:
            return None
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = lib.launch_swiglu_bwd_bf16(
            g_c.data_ptr(), y_c.data_ptr(), dy.data_ptr(), int(M), int(d_ff), ctypes.c_void_p(stream)
        )
        if rc != 0:
            return None
    return dy


# Backward-compat aliases
fast_swiglu_fwd_d640 = fast_swiglu_fwd
fast_swiglu_bwd_d640 = fast_swiglu_bwd


def maybe_install() -> bool:
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        import megatron.core.fusions.fused_bias_swiglu as fbs
    except Exception:
        return False
    if _get_lib() is None:
        return False

    orig_w_fwd = fbs.weighted_swiglu
    orig_w_bwd = fbs.weighted_swiglu_back
    orig_fwd = fbs.swiglu
    orig_bwd = fbs.swiglu_back

    def _patched_weighted_swiglu(y, weights):
        res = fast_weighted_swiglu_fwd(y, weights)
        return res if res is not None else orig_w_fwd(y, weights)

    def _patched_weighted_swiglu_back(g, y, weights):
        res = fast_weighted_swiglu_bwd(g, y, weights)
        return res if res is not None else orig_w_bwd(g, y, weights)

    def _patched_swiglu(y):
        res = fast_swiglu_fwd(y)
        return res if res is not None else orig_fwd(y)

    def _patched_swiglu_back(g, y):
        res = fast_swiglu_bwd(g, y)
        return res if res is not None else orig_bwd(g, y)

    # Hook BOTH forward and backward so dynamic-shape THD batches avoid TorchDynamo guard
    # lookup stalls (~196ms GPU idle/step) on SharedExpert (3D [T,1,320]) & MoE SwiGLU.
    fbs.weighted_swiglu = _patched_weighted_swiglu
    fbs.weighted_swiglu_back = _patched_weighted_swiglu_back
    fbs.swiglu = _patched_swiglu
    fbs.swiglu_back = _patched_swiglu_back
    _INSTALLED = True
    print(f"[MOE-SWIGLU-CUDA] Installed sm_103a single-pass CUDA SwiGLU fwd+bwd (zero-Dynamo) (pid={os.getpid()})", flush=True)
    return True
