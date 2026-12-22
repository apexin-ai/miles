"""P15A+B: Fused sm_103a CUDA CausalConv1d(W=4, silu, varlen) + GDN QKV Split/Merge (MILES_GDN_CONV1D_CUDA=1).

Replaces DaoAILab causal_conv1d_cuda (1.08-1.77 TB/s effective, atomicAdd dweight) + fast_split_qkv
with a single zero-spill, zero-atomicAdd, 100% deterministic sm_103a CUDA pass (no intermediate mixed/dmixed!).
"""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_gdn_conv1d_split_qkv.so"
_LOCAL_CU = Path(__file__).resolve().parent / "gdn_conv1d_split_qkv_cuda.cu"
_MAX_BWD_T_BLOCKS = 296  # 296 * 2 = 592 CTAs (4 CTAs/SM on 148-SM B300); dw_part = 12.1 MB


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_GDN_CONV1D_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(
            _LOCAL_SO,
            cu_source_path=_LOCAL_CU,
            required_symbols=(
                "launch_gdn_conv1d_split_qkv_fwd_tp4",
                "launch_gdn_conv1d_merge_qkv_bwd_tp4",
                "launch_gdn_conv1d_split_qkv_fwd_v2k",
                "launch_gdn_conv1d_merge_qkv_bwd_v2k",
            ),
            tag="GDN-CONV1D-CUDA",
        )
        if lib is not None:
            lib.launch_gdn_conv1d_split_qkv_fwd_tp4.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_gdn_conv1d_split_qkv_fwd_tp4.restype = ctypes.c_int
            lib.launch_gdn_conv1d_merge_qkv_bwd_tp4.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_gdn_conv1d_merge_qkv_bwd_tp4.restype = ctypes.c_int
            lib.launch_gdn_conv1d_split_qkv_fwd_v2k.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_gdn_conv1d_split_qkv_fwd_v2k.restype = ctypes.c_int
            lib.launch_gdn_conv1d_merge_qkv_bwd_v2k.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_gdn_conv1d_merge_qkv_bwd_v2k.restype = ctypes.c_int
            _LIB = lib
    return _LIB


def _ensure_aligned_contig(t: torch.Tensor, align_bytes: int) -> torch.Tensor:
    c = t.contiguous()
    if (c.data_ptr() & (align_bytes - 1)) != 0:
        c = c.clone()
    return c


class _FusedGDNConv1dSplitQKVTP4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor | None):
        batch, seq_len, dim = qkv.shape
        T = seq_len
        w_c = _ensure_aligned_contig(weight, 16)
        q = torch.empty((batch, seq_len, 4, 128), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((batch, seq_len, 4, 128), dtype=qkv.dtype, device=qkv.device)
        v = torch.empty((batch, seq_len, 12, 128), dtype=qkv.dtype, device=qkv.device)

        cu_ptr = 0
        num_seqs = 1
        cu_is_i64 = 0
        cu_c = None
        if cu_seqlens is not None:
            cu_c = cu_seqlens.contiguous()
            cu_ptr = cu_c.data_ptr()
            num_seqs = int(cu_c.numel()) - 1
            cu_is_i64 = 1 if cu_c.dtype == torch.int64 else 0

        if T > 0:
            stream = torch.cuda.current_stream(qkv.device).cuda_stream
            rc = _get_lib().launch_gdn_conv1d_split_qkv_fwd_tp4(
                qkv.data_ptr(), w_c.data_ptr(), ctypes.c_void_p(cu_ptr), num_seqs, cu_is_i64,
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                int(T), int(qkv.stride(1)), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_conv1d_split_qkv_fwd_tp4 failed rc={rc}")

        if cu_c is not None:
            ctx.save_for_backward(qkv, w_c, cu_c)
            ctx.has_cu = True
        else:
            ctx.save_for_backward(qkv, w_c)
            ctx.has_cu = False
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        if ctx.has_cu:
            qkv, w_c, cu_c = ctx.saved_tensors
            cu_ptr = cu_c.data_ptr()
            num_seqs = int(cu_c.numel()) - 1
            cu_is_i64 = 1 if cu_c.dtype == torch.int64 else 0
        else:
            qkv, w_c = ctx.saved_tensors
            cu_ptr = 0
            num_seqs = 1
            cu_is_i64 = 0

        batch, seq_len, dim = qkv.shape
        T = seq_len
        dev, dt = qkv.device, qkv.dtype
        dq_c = torch.zeros((batch, seq_len, 4, 128), dtype=dt, device=dev) if dq is None else _ensure_aligned_contig(dq, 8)
        dk_c = torch.zeros((batch, seq_len, 4, 128), dtype=dt, device=dev) if dk is None else _ensure_aligned_contig(dk, 8)
        dv_c = torch.zeros((batch, seq_len, 12, 128), dtype=dt, device=dev) if dv is None else _ensure_aligned_contig(dv, 8)

        dx = torch.empty((batch, seq_len, dim), dtype=dt, device=dev)
        dw = torch.zeros_like(w_c)

        if T > 0:
            chunk_len = max(32, (T + _MAX_BWD_T_BLOCKS - 1) // _MAX_BWD_T_BLOCKS)
            t_blocks = (T + chunk_len - 1) // chunk_len
            dw_part = torch.empty((t_blocks, dim, 4), dtype=torch.float32, device=dev)
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = _get_lib().launch_gdn_conv1d_merge_qkv_bwd_tp4(
                qkv.data_ptr(), w_c.data_ptr(), ctypes.c_void_p(cu_ptr), num_seqs, cu_is_i64,
                dq_c.data_ptr(), dk_c.data_ptr(), dv_c.data_ptr(),
                dx.data_ptr(), dw_part.data_ptr(), dw.data_ptr(),
                int(T), int(qkv.stride(1)), int(_MAX_BWD_T_BLOCKS), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_conv1d_merge_qkv_bwd_tp4 failed rc={rc}")
        return dx, dw, None


class _FusedGDNConv1dSplitQKVV2K(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor | None, gl: int):
        batch, seq_len, _dim = qkv.shape
        T = seq_len
        w_c = _ensure_aligned_contig(weight, 16)
        q = torch.empty((batch, seq_len, gl, 128), dtype=qkv.dtype, device=qkv.device)
        k = torch.empty((batch, seq_len, gl, 128), dtype=qkv.dtype, device=qkv.device)
        v = torch.empty((batch, seq_len, 2 * gl, 128), dtype=qkv.dtype, device=qkv.device)

        cu_ptr = 0
        num_seqs = 1
        cu_is_i64 = 0
        cu_c = None
        if cu_seqlens is not None:
            cu_c = cu_seqlens.contiguous()
            cu_ptr = cu_c.data_ptr()
            num_seqs = int(cu_c.numel()) - 1
            cu_is_i64 = 1 if cu_c.dtype == torch.int64 else 0

        if T > 0:
            stream = torch.cuda.current_stream(qkv.device).cuda_stream
            rc = _get_lib().launch_gdn_conv1d_split_qkv_fwd_v2k(
                qkv.data_ptr(), w_c.data_ptr(), ctypes.c_void_p(cu_ptr), num_seqs, cu_is_i64,
                q.data_ptr(), k.data_ptr(), v.data_ptr(),
                int(T), int(qkv.stride(1)), int(gl), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_conv1d_split_qkv_fwd_v2k failed rc={rc}")

        ctx.gl = int(gl)
        if cu_c is not None:
            ctx.save_for_backward(qkv, w_c, cu_c)
            ctx.has_cu = True
        else:
            ctx.save_for_backward(qkv, w_c)
            ctx.has_cu = False
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        if ctx.has_cu:
            qkv, w_c, cu_c = ctx.saved_tensors
            cu_ptr = cu_c.data_ptr()
            num_seqs = int(cu_c.numel()) - 1
            cu_is_i64 = 1 if cu_c.dtype == torch.int64 else 0
        else:
            qkv, w_c = ctx.saved_tensors
            cu_ptr = 0
            num_seqs = 1
            cu_is_i64 = 0

        gl = ctx.gl
        batch, seq_len, dim = qkv.shape
        T = seq_len
        dev, dt = qkv.device, qkv.dtype
        dq_c = torch.zeros((batch, seq_len, gl, 128), dtype=dt, device=dev) if dq is None else _ensure_aligned_contig(dq, 8)
        dk_c = torch.zeros((batch, seq_len, gl, 128), dtype=dt, device=dev) if dk is None else _ensure_aligned_contig(dk, 8)
        dv_c = torch.zeros((batch, seq_len, 2 * gl, 128), dtype=dt, device=dev) if dv is None else _ensure_aligned_contig(dv, 8)

        dx = torch.empty((batch, seq_len, dim), dtype=dt, device=dev)
        dw = torch.zeros_like(w_c)

        if T > 0:
            chunk_len = max(32, (T + _MAX_BWD_T_BLOCKS - 1) // _MAX_BWD_T_BLOCKS)
            t_blocks = (T + chunk_len - 1) // chunk_len
            dw_part = torch.empty((t_blocks, dim, 4), dtype=torch.float32, device=dev)
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = _get_lib().launch_gdn_conv1d_merge_qkv_bwd_v2k(
                qkv.data_ptr(), w_c.data_ptr(), ctypes.c_void_p(cu_ptr), num_seqs, cu_is_i64,
                dq_c.data_ptr(), dk_c.data_ptr(), dv_c.data_ptr(),
                dx.data_ptr(), dw_part.data_ptr(), dw.data_ptr(),
                int(T), int(qkv.stride(1)), int(gl), int(_MAX_BWD_T_BLOCKS), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_conv1d_merge_qkv_bwd_v2k failed rc={rc}")
        return dx, dw, None, None


@torch.compiler.disable
def _apply_conv1d_split_qkv(qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor | None):
    return _FusedGDNConv1dSplitQKVTP4.apply(qkv, weight, cu_seqlens)


@torch.compiler.disable
def _apply_conv1d_split_qkv_v2k(qkv: torch.Tensor, weight: torch.Tensor, cu_seqlens: torch.Tensor | None, gl: int):
    return _FusedGDNConv1dSplitQKVV2K.apply(qkv, weight, cu_seqlens, gl)


def fast_conv1d_split_qkv(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cp_context,
    gl: int,
    hk: int,
    hl: int,
    hv: int,
):
    if not (
        is_enabled()
        and cp_context is None
        and activation in ("silu", "swish")
        and hk == 128
        and hv == 128
        and qkv.is_cuda
        and weight.is_cuda
        and qkv.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and qkv.ndim == 3
        and qkv.shape[0] == 1
        and qkv.stride(2) == 1
        and (qkv.stride(1) % 8) == 0
        and (qkv.data_ptr() % 16) == 0
        and (cu_seqlens is None or (cu_seqlens.is_cuda and cu_seqlens.dtype in (torch.int32, torch.int64)))
    ):
        return None
    if gl == 4 and hl == 12 and qkv.shape[2] == 2560 and weight.shape == (2560, 4):
        return _apply_conv1d_split_qkv(qkv, weight, cu_seqlens)
    if gl >= 4 and (gl % 4) == 0 and hl == 2 * gl:
        expected_dim = gl * 512
        if qkv.shape[2] == expected_dim and weight.shape == (expected_dim, 4):
            return _apply_conv1d_split_qkv_v2k(qkv, weight, cu_seqlens, gl)
    return None
