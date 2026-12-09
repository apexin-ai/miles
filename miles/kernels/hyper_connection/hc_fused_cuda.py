from miles.kernels._arch import find_kernel_so, is_sm103a
"""P5B: Zero-spill sm_103a CUDA kernels wrapper for Hyper-Connection Fused V2 + Combine (MILES_HC_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

_LIB = None
_LOGGED = False
_SO_PATH = find_kernel_so(Path(__file__).resolve().parent / "lib_hc_fused_cuda.so")


def is_enabled() -> bool:
    return is_sm103a() and (os.environ.get("MILES_HC_CUDA", "1") == "1" and _SO_PATH.is_file())


def _get_lib():
    global _LIB, _LOGGED
    if _LIB is None:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.launch_hc_norm_inject_fwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_norm_inject_fwd_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_gate_mean_fwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_gate_mean_fwd_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_gate_mean_fwd_n4_c2560_v2.argtypes = lib.launch_hc_gate_mean_fwd_n4_c2560.argtypes
        lib.launch_hc_gate_mean_fwd_n4_c2560_v2.restype = ctypes.c_int

        lib.launch_hc_norm_and_mix_bwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_norm_and_mix_bwd_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_mix_bwd_only_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_mix_bwd_only_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_norm_bwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_norm_bwd_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_norm_bwd_n4_c2560_v2.argtypes = lib.launch_hc_norm_bwd_n4_c2560.argtypes
        lib.launch_hc_norm_bwd_n4_c2560_v2.restype = ctypes.c_int

        lib.launch_hc_norm_bwd_n4_c2560_v2_resadd.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_norm_bwd_n4_c2560_v2_resadd.restype = ctypes.c_int

        lib.launch_hc_combine_fwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_combine_fwd_n4_c2560.restype = ctypes.c_int

        lib.launch_hc_combine_bwd_n4_c2560.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_hc_combine_bwd_n4_c2560.restype = ctypes.c_int

        _LIB = lib
        if not _LOGGED:
            _LOGGED = True
            print(f"[HC-FUSED-CUDA] Loaded sm_103a zero-spill CUDA HC kernels ({_SO_PATH}) (pid={os.getpid()})", flush=True)
    return _LIB


def can_use_n4_c2560(x: torch.Tensor, n: int, c: int, bf16_mm: bool) -> bool:
    return (
        is_enabled()
        and n == 4
        and c == 2560
        and not bf16_mm
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
    )


@torch.compiler.disable
def norm_inject_fwd(x2d, weight, w_inject, mm_in, rstd, h_post, T, eps, has_inject):
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    rc = _get_lib().launch_hc_norm_inject_fwd_n4_c2560(
        x2d.data_ptr(),
        weight.data_ptr(),
        w_inject.data_ptr() if has_inject else 0,
        mm_in.data_ptr(),
        rstd.data_ptr(),
        h_post.data_ptr() if has_inject else 0,
        int(T),
        float(eps),
        1 if has_inject else 0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_norm_inject_fwd_n4_c2560 failed rc={rc}")


@torch.compiler.disable
def gate_mean_fwd(z2, x2d, weight, rstd, out, T):
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    use_v2 = os.environ.get("MILES_HC_GATE_MEAN_V2", "1") != "0"
    fn = _get_lib().launch_hc_gate_mean_fwd_n4_c2560_v2 if use_v2 else _get_lib().launch_hc_gate_mean_fwd_n4_c2560
    rc = fn(
        z2.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(),
        out.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_gate_mean_fwd_n4_c2560(v2={use_v2}) failed rc={rc}")


@torch.compiler.disable
def norm_and_mix_bwd(z2, x2d, weight, rstd, dmixed, mm_in, dz2, T):
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    rc = _get_lib().launch_hc_norm_and_mix_bwd_n4_c2560(
        z2.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
        mm_in.data_ptr(), dz2.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_norm_and_mix_bwd_n4_c2560 failed rc={rc}")


@torch.compiler.disable
def mix_bwd_only(z2, mm_in, dmixed, dz2, T):
    stream = torch.cuda.current_stream(z2.device).cuda_stream
    rc = _get_lib().launch_hc_mix_bwd_only_n4_c2560(
        z2.data_ptr(), mm_in.data_ptr(), dmixed.data_ptr(), dz2.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_mix_bwd_only_n4_c2560 failed rc={rc}")


def norm_bwd_v2_block_t(T: int) -> int:
    n_tb = min(T, 592) if T > 0 else 1
    return max(1, (T + n_tb - 1) // n_tb)


@torch.compiler.disable
def norm_bwd(z2, p, x2d, weight, rstd, dmixed, dx, dw_part, T, block_t, use_v2: bool = False, dout_res=None):
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    if use_v2 and dout_res is not None:
        rc = _get_lib().launch_hc_norm_bwd_n4_c2560_v2_resadd(
            z2.data_ptr(), p.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
            dout_res.data_ptr(), dx.data_ptr(), dw_part.data_ptr(), int(T), int(block_t), ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"launch_hc_norm_bwd_n4_c2560_v2_resadd failed rc={rc}")
        return
    fn = _get_lib().launch_hc_norm_bwd_n4_c2560_v2 if use_v2 else _get_lib().launch_hc_norm_bwd_n4_c2560
    rc = fn(
        z2.data_ptr(), p.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
        dx.data_ptr(), dw_part.data_ptr(), int(T), int(block_t), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_norm_bwd_n4_c2560(v2={use_v2}) failed rc={rc}")


@torch.compiler.disable
def combine_fwd(res, y, h_post, out, T):
    stream = torch.cuda.current_stream(res.device).cuda_stream
    rc = _get_lib().launch_hc_combine_fwd_n4_c2560(
        res.data_ptr(), y.data_ptr(), h_post.data_ptr(), out.data_ptr(),
        int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_combine_fwd_n4_c2560 failed rc={rc}")


@torch.compiler.disable
def combine_bwd(dout, y, h_post, dy, dh_post, T):
    stream = torch.cuda.current_stream(dout.device).cuda_stream
    rc = _get_lib().launch_hc_combine_bwd_n4_c2560(
        dout.data_ptr(), y.data_ptr(), h_post.data_ptr(), dy.data_ptr(), dh_post.data_ptr(),
        int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_hc_combine_bwd_n4_c2560 failed rc={rc}")
