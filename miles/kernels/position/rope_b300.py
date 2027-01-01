"""B300 (sm_103a) Single-Pass Out-of-Place Tail-RoPE Copy + Fast Block-Max-8 for DSv4.1."""

from __future__ import annotations

import ctypes
from pathlib import Path

import torch

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_rope_b300.so"


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        if _LOCAL_SO.exists():
            lib = ctypes.CDLL(str(_LOCAL_SO))
            lib.launch_copy_tail_rope_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_copy_tail_rope_bf16.restype = ctypes.c_int

            lib.launch_fast_bmax8_fp32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_fast_bmax8_fp32.restype = ctypes.c_int
            _LIB = lib
    return _LIB


def _copy_tail_rope_bf16_raw(x: torch.Tensor, freqs_cis: torch.Tensor, rd: int, inverse: bool) -> torch.Tensor:
    lib = _get_lib()
    assert lib is not None, f"Missing compiled kernel {_LOCAL_SO}"
    xc = x.contiguous()
    assert xc.dtype == torch.bfloat16 and xc.dim() == 4
    B, S, H, D = xc.shape
    assert D % 8 == 0 and rd % 8 == 0 and 0 < rd <= D and (256 % (D // 8) == 0 or D <= 2048)
    f = torch.view_as_real(freqs_cis.contiguous()).contiguous()
    assert f.dtype == torch.float32 and f.shape == (S, rd // 2, 2)
    out = torch.empty_like(xc)
    stream = torch.cuda.current_stream(xc.device).cuda_stream
    rc = lib.launch_copy_tail_rope_bf16(
        xc.data_ptr(), f.data_ptr(), out.data_ptr(),
        B * S * H, S, H, D, rd, 1 if inverse else 0, ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_copy_tail_rope_bf16 failed rc={rc}"
    return out


class _CopyTailRopeBF16(torch.autograd.Function):
    """Out-of-place single-pass tail RoPE copy: preserves input `x` untouched for upstream autograd (e.g. SparseAttention)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, freqs_cis: torch.Tensor, rd: int, inverse: bool) -> torch.Tensor:
        ctx.save_for_backward(freqs_cis)
        ctx.rd = rd
        ctx.inverse = inverse
        return _copy_tail_rope_bf16_raw(x, freqs_cis, rd, inverse)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (freqs_cis,) = ctx.saved_tensors
        # Backward of copy+rotate is copy+inverse_rotate (zero in-place mutation of grad_out)
        return _copy_tail_rope_bf16_raw(grad_out, freqs_cis, ctx.rd, not ctx.inverse), None, None, None


def apply_rotary_emb_tail_copy_b300(
    x: torch.Tensor, freqs_cis: torch.Tensor, rd: int, inverse: bool = False
) -> torch.Tensor:
    """128-bit single-pass replacement for `torch.cat((x[..., :-rd], apply_rotary_emb(x[..., -rd:].clone(), freqs_cis, inverse)), dim=-1)`."""
    return _CopyTailRopeBF16.apply(x, freqs_cis, rd, inverse)


def fast_bmax8_fp32(
    logits: torch.Tensor,
    out: torch.Tensor | None = None,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized ~6 TB/s block-max (block_size=8) over last dim of 2D FP32 logits [M, N] with optional [ks, ke) mask."""
    lib = _get_lib()
    assert lib is not None
    assert logits.dim() == 2 and logits.dtype == torch.float32 and logits.stride(1) == 1
    M, N = logits.shape
    num_blks = (N + 7) // 8
    if out is None:
        out = torch.empty((M, num_blks), dtype=torch.float32, device=logits.device)
    assert out.shape == (M, num_blks) and out.dtype == torch.float32 and out.stride(1) == 1
    ks_ptr = 0 if cu_seqlen_ks is None else cu_seqlen_ks.contiguous().data_ptr()
    ke_ptr = 0 if cu_seqlen_ke is None else cu_seqlen_ke.contiguous().data_ptr()
    stream = torch.cuda.current_stream(logits.device).cuda_stream
    rc = lib.launch_fast_bmax8_fp32(
        logits.data_ptr(), out.data_ptr(), ks_ptr, ke_ptr,
        M, N, num_blks, logits.stride(0), out.stride(0), ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_fast_bmax8_fp32 failed rc={rc}"
    return out
