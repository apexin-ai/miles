from miles.kernels._arch import find_kernel_so, is_sm103a
"""P9A: Single-pass 100%-lane CUDA Weighted & Unweighted SwiGLU for Megatron MoE (MILES_MOE_SWIGLU_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

_LIB = None
_INSTALLED = False
_SO_PATH = find_kernel_so(Path(__file__).resolve().parent / "lib_moe_weighted_swiglu.so")


def is_enabled() -> bool:
    return is_sm103a() and (os.environ.get("MILES_MOE_SWIGLU_CUDA", "1") == "1" and _SO_PATH.is_file())


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_SO_PATH))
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
        _LIB = lib
    return _LIB


@torch.compiler.disable
def fast_weighted_swiglu_fwd(y: torch.Tensor, weights: torch.Tensor) -> torch.Tensor | None:
    if (
        not y.is_cuda
        or y.dtype != torch.bfloat16
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or (y.shape[-1] % 8) != 0
    ):
        return None
    y_c = y.contiguous()
    w_c = weights.contiguous()
    M = y_c.shape[0]
    d_ff = y_c.shape[-1] // 2
    out = torch.empty((M, d_ff), dtype=torch.bfloat16, device=y_c.device)
    if M > 0:
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = _get_lib().launch_weighted_swiglu_fwd_bf16(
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
    if (
        not y.is_cuda
        or y.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or weights.dtype not in (torch.float32, torch.bfloat16)
        or (y.shape[-1] % 8) != 0
    ):
        return None
    g_c = g.contiguous()
    y_c = y.contiguous()
    w_c = weights.contiguous()
    M = y_c.shape[0]
    d_ff = y_c.shape[-1] // 2
    dy = torch.empty_like(y_c)
    dw = torch.empty_like(w_c)
    if M > 0:
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = _get_lib().launch_weighted_swiglu_bwd_bf16(
            g_c.data_ptr(), y_c.data_ptr(), w_c.data_ptr(), dy.data_ptr(), dw.data_ptr(),
            int(M), int(d_ff), 1 if w_c.dtype == torch.float32 else 0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            return None
    return dy, dw


@torch.compiler.disable
def fast_swiglu_fwd_d640(y: torch.Tensor) -> torch.Tensor | None:
    if not y.is_cuda or y.dim() != 2 or y.dtype != torch.bfloat16 or y.shape[-1] != 1280 or (y.data_ptr() & 7) != 0:
        return None
    y_c = y.contiguous()
    M = y_c.shape[0]
    out = torch.empty((M, 640), dtype=torch.bfloat16, device=y_c.device)
    if M > 0:
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = _get_lib().launch_swiglu_fwd_bf16_d640(
            y_c.data_ptr(), out.data_ptr(), int(M), ctypes.c_void_p(stream)
        )
        if rc != 0:
            return None
    return out


@torch.compiler.disable
def fast_swiglu_bwd_d640(g: torch.Tensor, y: torch.Tensor) -> torch.Tensor | None:
    if not y.is_cuda or not g.is_cuda or y.dim() != 2 or g.dim() != 2 or y.dtype != torch.bfloat16 or g.dtype != torch.bfloat16 or y.shape[-1] != 1280 or g.shape != (y.shape[0], 640) or (y.data_ptr() & 7) != 0 or (g.data_ptr() & 7) != 0:
        return None
    g_c = g.contiguous()
    y_c = y.contiguous()
    M = y_c.shape[0]
    dy = torch.empty_like(y_c)
    if M > 0:
        stream = torch.cuda.current_stream(y_c.device).cuda_stream
        rc = _get_lib().launch_swiglu_bwd_bf16_d640(
            g_c.data_ptr(), y_c.data_ptr(), dy.data_ptr(), int(M), ctypes.c_void_p(stream)
        )
        if rc != 0:
            return None
    return dy


def maybe_install() -> bool:
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        import megatron.core.fusions.fused_bias_swiglu as fbs
    except Exception:
        return False
    _get_lib()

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
        res = fast_swiglu_fwd_d640(y)
        return res if res is not None else orig_fwd(y)

    def _patched_swiglu_back(g, y):
        res = fast_swiglu_bwd_d640(g, y)
        return res if res is not None else orig_bwd(g, y)

    # Note: torch.compile jit_fuser forward already hits 6.5 TB/s (0.114ms vs 0.125ms).
    # Hook ONLY backward where our single-pass 5-warp CUDA kernel fuses dy+dw (2.58x weighted, 2.06x shared)!
    fbs.weighted_swiglu_back = _patched_weighted_swiglu_back
    fbs.swiglu_back = _patched_swiglu_back
    _INSTALLED = True
    print(f"[MOE-SWIGLU-CUDA] Installed sm_103a single-pass CUDA SwiGLU backward (2.58x weighted / 2.06x shared) ({_SO_PATH}) (pid={os.getpid()})", flush=True)
    return True
