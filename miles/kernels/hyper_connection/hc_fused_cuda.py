"""P5B: Zero-spill sm_103a CUDA kernels wrapper for Hyper-Connection Fused V2 + Combine (MILES_HC_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_hc_fused_cuda.so"
_LOCAL_CU = Path(__file__).resolve().parent / "hc_fused_cuda.cu"
SUPPORTED_C = (2048, 2560)

_SYM_SPECS = (
    (
        "launch_hc_norm_inject_fwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_inject_fwd_n4_c{c}_bf16",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_gate_mean_fwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_gate_mean_fwd_n4_c{c}_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_and_mix_bwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_and_mix_bwd_n4_c{c}_bf16",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_mix_bwd_only_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_mix_bwd_only_n4_c{c}_bf16",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_bwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_bwd_n4_c{c}_v2",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_norm_bwd_n4_c{c}_v2_resadd",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_combine_fwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ],
    ),
    (
        "launch_hc_combine_bwd_n4_c{c}",
        [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_void_p,
        ],
    ),
)

_REQ_SYMS = tuple(tmpl.format(c=c) for c in SUPPORTED_C for tmpl, _ in _SYM_SPECS)


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_HC_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(_LOCAL_SO, cu_source_path=_LOCAL_CU, required_symbols=_REQ_SYMS, tag="HC-FUSED-CUDA")
        if lib is None:
            return None
        for c in SUPPORTED_C:
            for tmpl, argtypes in _SYM_SPECS:
                fn = getattr(lib, tmpl.format(c=c))
                fn.argtypes = argtypes
                fn.restype = ctypes.c_int
        _LIB = lib
    return _LIB


def _infer_c_n4(tensor: torch.Tensor) -> int:
    w = int(tensor.shape[-1])
    c = w // 4
    if w != c * 4 or c not in SUPPORTED_C:
        raise ValueError(f"Unsupported HC CUDA width W={w} (expected 4*C for C in {SUPPORTED_C})")
    return c


def can_use_n4(x: torch.Tensor, n: int, c: int, bf16_mm: bool) -> bool:
    return (
        is_enabled()
        and n == 4
        and c in SUPPORTED_C
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and (x.data_ptr() & 15) == 0
    )


def can_use_n4_c2560(x: torch.Tensor, n: int, c: int, bf16_mm: bool) -> bool:
    return c == 2560 and can_use_n4(x, n, c, bf16_mm)


@torch.compiler.disable
def norm_inject_fwd(x2d, weight, w_inject, mm_in, rstd, h_post, T, eps, has_inject):
    c = _infer_c_n4(x2d)
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    sym = f"launch_hc_norm_inject_fwd_n4_c{c}_bf16" if mm_in.dtype == torch.bfloat16 else f"launch_hc_norm_inject_fwd_n4_c{c}"
    rc = getattr(_get_lib(), sym)(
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
        raise RuntimeError(f"{sym} failed rc={rc}")


@torch.compiler.disable
def gate_mean_fwd(z2, x2d, weight, rstd, out, T):
    c = _infer_c_n4(x2d)
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    use_v2 = os.environ.get("MILES_HC_GATE_MEAN_V2", "1") != "0"
    sym = f"launch_hc_gate_mean_fwd_n4_c{c}_v2" if use_v2 else f"launch_hc_gate_mean_fwd_n4_c{c}"
    rc = getattr(_get_lib(), sym)(
        z2.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(),
        out.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym}(v2={use_v2}) failed rc={rc}")


@torch.compiler.disable
def norm_and_mix_bwd(z2, x2d, weight, rstd, dmixed, mm_in, dz2, T):
    assert dz2.dtype == mm_in.dtype, f"dz2.dtype={dz2.dtype} != mm_in.dtype={mm_in.dtype}"
    c = _infer_c_n4(x2d)
    if T > 0 and mm_in.dtype == torch.bfloat16:
        assert (mm_in.data_ptr() & 15) == 0 and (dz2.data_ptr() & 15) == 0 and (z2.data_ptr() & 15) == 0
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    sym = (
        f"launch_hc_norm_and_mix_bwd_n4_c{c}_bf16"
        if mm_in.dtype == torch.bfloat16
        else f"launch_hc_norm_and_mix_bwd_n4_c{c}"
    )
    rc = getattr(_get_lib(), sym)(
        z2.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
        mm_in.data_ptr(), dz2.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym} failed rc={rc}")


@torch.compiler.disable
def mix_bwd_only(z2, mm_in, dmixed, dz2, T):
    assert dz2.dtype == mm_in.dtype, f"dz2.dtype={dz2.dtype} != mm_in.dtype={mm_in.dtype}"
    c = _infer_c_n4(z2)
    if T > 0 and mm_in.dtype == torch.bfloat16:
        assert (mm_in.data_ptr() & 15) == 0 and (dz2.data_ptr() & 15) == 0 and (z2.data_ptr() & 15) == 0
    stream = torch.cuda.current_stream(z2.device).cuda_stream
    sym = (
        f"launch_hc_mix_bwd_only_n4_c{c}_bf16"
        if mm_in.dtype == torch.bfloat16
        else f"launch_hc_mix_bwd_only_n4_c{c}"
    )
    rc = getattr(_get_lib(), sym)(
        z2.data_ptr(), mm_in.data_ptr(), dmixed.data_ptr(), dz2.data_ptr(), int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym} failed rc={rc}")


def norm_bwd_v2_block_t(T: int) -> int:
    n_tb = min(T, 592) if T > 0 else 1
    return max(1, (T + n_tb - 1) // n_tb)


@torch.compiler.disable
def norm_bwd(z2, p, x2d, weight, rstd, dmixed, dx, dw_part, T, block_t, use_v2: bool = False, dout_res=None):
    c = _infer_c_n4(x2d)
    stream = torch.cuda.current_stream(x2d.device).cuda_stream
    if use_v2 and dout_res is not None:
        sym = f"launch_hc_norm_bwd_n4_c{c}_v2_resadd"
        rc = getattr(_get_lib(), sym)(
            z2.data_ptr(), p.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
            dout_res.data_ptr(), dx.data_ptr(), dw_part.data_ptr(), int(T), int(block_t), ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"{sym} failed rc={rc}")
        return
    sym = f"launch_hc_norm_bwd_n4_c{c}_v2" if use_v2 else f"launch_hc_norm_bwd_n4_c{c}"
    rc = getattr(_get_lib(), sym)(
        z2.data_ptr(), p.data_ptr(), x2d.data_ptr(), weight.data_ptr(), rstd.data_ptr(), dmixed.data_ptr(),
        dx.data_ptr(), dw_part.data_ptr(), int(T), int(block_t), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym}(v2={use_v2}) failed rc={rc}")


@torch.compiler.disable
def combine_fwd(res, y, h_post, out, T):
    c = _infer_c_n4(res)
    stream = torch.cuda.current_stream(res.device).cuda_stream
    sym = f"launch_hc_combine_fwd_n4_c{c}"
    rc = getattr(_get_lib(), sym)(
        res.data_ptr(), y.data_ptr(), h_post.data_ptr(), out.data_ptr(),
        int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym} failed rc={rc}")


@torch.compiler.disable
def combine_bwd(dout, y, h_post, dy, dh_post, T):
    c = _infer_c_n4(dout)
    stream = torch.cuda.current_stream(dout.device).cuda_stream
    sym = f"launch_hc_combine_bwd_n4_c{c}"
    rc = getattr(_get_lib(), sym)(
        dout.data_ptr(), y.data_ptr(), h_post.data_ptr(), dy.data_ptr(), dh_post.data_ptr(),
        int(T), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"{sym} failed rc={rc}")
