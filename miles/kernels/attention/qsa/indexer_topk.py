"""Causal-aware, zero-host-sync CUDA Top-K block selector for QSA Indexer (MILES_QSA_INDEXER_TOPK_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch
from torch import Tensor

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "cuda" / "lib_qsa_indexer_topk.so"
_LOCAL_CU = Path(__file__).resolve().parent / "cuda" / "qsa_indexer_topk.cu"


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_QSA_INDEXER_TOPK_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(
            _LOCAL_SO,
            cu_source_path=_LOCAL_CU,
            required_symbols=("launch_qsa_select_topk_blocks",),
            tag="QSA-INDEXER-TOPK",
        )
        if lib is not None:
            lib.launch_qsa_select_topk_blocks.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.launch_qsa_select_topk_blocks.restype = ctypes.c_int
            _LIB = lib
    return _LIB


@torch.compiler.disable
def select_topk_blocks_cuda(
    logits: Tensor | None,
    row_lo_i64: Tensor,
    row_hi_i64: Tensor,
    col_lo: int,
    k: int,
    width_override: int | None = None,
) -> Tensor:
    """Return ``[rows, k]`` int32 absolute block ids (-1 unused), exact set matching ``select_topk_blocks``."""
    if logits is None:
        assert width_override is not None and width_override <= k
        rows = row_lo_i64.shape[0]
        width = int(width_override)
        dev = row_lo_i64.device
        logits_ptr = 0
    else:
        if not logits.is_cuda:
            raise ValueError("select_topk_blocks_cuda requires CUDA logits")
        rows, width = logits.shape
        dev = logits.device
        if logits.dtype != torch.float32:
            logits = logits.float()
        if not logits.is_contiguous():
            logits = logits.contiguous()
        logits_ptr = logits.data_ptr()
    out = torch.empty((rows, k), dtype=torch.int32, device=dev)
    if rows == 0 or k == 0:
        return out
    if row_lo_i64.dtype != torch.int64 or not row_lo_i64.is_contiguous():
        row_lo_i64 = row_lo_i64.to(torch.int64).contiguous()
    if row_hi_i64.dtype != torch.int64 or not row_hi_i64.is_contiguous():
        row_hi_i64 = row_hi_i64.to(torch.int64).contiguous()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = _get_lib().launch_qsa_select_topk_blocks(
        logits_ptr,
        row_lo_i64.data_ptr(),
        row_hi_i64.data_ptr(),
        int(col_lo),
        int(rows),
        int(width),
        int(k),
        out.data_ptr(),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_qsa_select_topk_blocks failed with rc={rc}")
    return out
