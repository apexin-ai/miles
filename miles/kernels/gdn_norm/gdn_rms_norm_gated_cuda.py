"""P13B: Zero-spill 128-bit Half-Warp CUDA FusedRMSNormGated (D=128, bf16, sigmoid/silu, strict IEEE).

Hooks both FusedRMSNormGated.forward and rms_norm_gated() (including miles_plugins.models.linear_attn.rms_norm_gated)
when MILES_GDN_NORM_CUDA=1 (default OFF per P1-10).
"""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_INSTALLED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_gdn_rms_norm_gated.so"
_LOCAL_CU = Path(__file__).resolve().parent / "gdn_rms_norm_gated_cuda.cu"


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_GDN_NORM_CUDA", "0") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(
            _LOCAL_SO,
            cu_source_path=_LOCAL_CU,
            required_symbols=("launch_gdn_rms_norm_gated_fwd_d128_bf16", "launch_gdn_rms_norm_gated_bwd_d128_bf16"),
            tag="GDN-NORM-CUDA",
        )
        if lib is not None:
            lib.launch_gdn_rms_norm_gated_fwd_d128_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_gdn_rms_norm_gated_fwd_d128_bf16.restype = ctypes.c_int
            lib.launch_gdn_rms_norm_gated_bwd_d128_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_gdn_rms_norm_gated_bwd_d128_bf16.restype = ctypes.c_int
            _LIB = lib
    return _LIB


class _FusedGDNRMSNormGatedD128(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float, act_silu: int):
        orig_shape = x.shape
        x_c = x.contiguous()
        g_c = g.contiguous()
        w_c = w.contiguous()
        T = x_c.numel() // 128
        y = torch.empty_like(x_c)
        rstd = torch.empty(T, dtype=torch.float32, device=x_c.device)
        if T > 0:
            stream = torch.cuda.current_stream(x_c.device).cuda_stream
            rc = _get_lib().launch_gdn_rms_norm_gated_fwd_d128_bf16(
                x_c.data_ptr(), g_c.data_ptr(), w_c.data_ptr(), y.data_ptr(), rstd.data_ptr(),
                int(T), float(eps), int(act_silu), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_rms_norm_gated_fwd_d128_bf16 failed rc={rc}")
        ctx.save_for_backward(x_c, g_c, w_c, rstd)
        ctx.act_silu = int(act_silu)
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c, w_c, rstd = ctx.saved_tensors
        orig_shape = dy.shape
        dy_c = dy.contiguous()
        T = dy_c.numel() // 128
        dx = torch.empty_like(x_c)
        dg = torch.empty_like(g_c)
        dw = torch.zeros_like(w_c)
        if T > 0:
            dw_part = torch.empty((592, 128), dtype=torch.float32, device=x_c.device)
            stream = torch.cuda.current_stream(x_c.device).cuda_stream
            rc = _get_lib().launch_gdn_rms_norm_gated_bwd_d128_bf16(
                x_c.data_ptr(), g_c.data_ptr(), w_c.data_ptr(), rstd.data_ptr(), dy_c.data_ptr(),
                dx.data_ptr(), dg.data_ptr(), dw_part.data_ptr(), dw.data_ptr(),
                int(T), int(ctx.act_silu), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_rms_norm_gated_bwd_d128_bf16 failed rc={rc}")
        return dx.view(orig_shape), dg.view(orig_shape), dw, None, None


@torch.compiler.disable
def _apply_gdn_norm_d128(x: torch.Tensor, g: torch.Tensor, w: torch.Tensor, eps: float, act_silu: int):
    return _FusedGDNRMSNormGatedD128.apply(x, g, w, eps, act_silu)


def _can_use_fast(x, g, weight, bias, activation, residual, prenorm, norm_before_gate):
    return (
        residual is None
        and not prenorm
        and norm_before_gate
        and weight is not None
        and bias is None
        and x.is_cuda
        and g.is_cuda
        and x.dtype == torch.bfloat16
        and g.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape == g.shape
        and x.shape[-1] == 128
        and weight.numel() == 128
        and activation in ("sigmoid", "silu", "swish")
    )


def maybe_install() -> bool:
    """Hook rms_norm_gated in fla and miles_plugins.models.linear_attn + FusedRMSNormGated.forward."""
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        import fla.modules.fused_norm_gate as fng
        from fla.modules.fused_norm_gate import FusedRMSNormGated
    except Exception as exc:
        print(f"[GDN-NORM-CUDA] Install failed: {exc!r}", flush=True)
        return False
    if _get_lib() is None:
        return False

    orig_fn = fng.rms_norm_gated
    orig_mod_fwd = FusedRMSNormGated.forward

    def _fast_rms_norm_gated(
        x, g, weight, bias, activation="swish", residual=None, eps=1e-6,
        prenorm=False, residual_in_fp32=False, norm_before_gate=True,
    ):
        if _can_use_fast(x, g, weight, bias, activation, residual, prenorm, norm_before_gate):
            act_silu = 0 if activation == "sigmoid" else 1
            return _apply_gdn_norm_d128(x, g, weight, float(eps), act_silu)
        return orig_fn(
            x, g, weight, bias, activation=activation, residual=residual, eps=eps,
            prenorm=prenorm, residual_in_fp32=residual_in_fp32,
        )

    def _fast_mod_forward(self, x, g, residual=None, prenorm=False, residual_in_fp32=False):
        if _can_use_fast(x, g, self.weight, self.bias, self.activation, residual, prenorm, True):
            act_silu = 0 if self.activation == "sigmoid" else 1
            return _apply_gdn_norm_d128(x, g, self.weight, float(self.eps), act_silu)
        return orig_mod_fwd(self, x, g, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32)

    fng.rms_norm_gated = _fast_rms_norm_gated
    FusedRMSNormGated.forward = _fast_mod_forward
    try:
        import miles_plugins.models.linear_attn as la_mod
        la_mod.rms_norm_gated = _fast_rms_norm_gated
    except Exception as exc:
        print(f"[GDN-NORM-CUDA] Note: linear_attn rebind skipped: {exc!r}", flush=True)

    _INSTALLED = True
    print(f"[GDN-NORM-CUDA] Installed sm_103a zero-spill 128-bit GDN RMSNormGated (fn+mod+linear_attn) (pid={os.getpid()})", flush=True)
    return True
