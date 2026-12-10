"""P17A: Zero-global-atomic SMEM CUDA _mark_kernel for QSA block_index (MILES_QSA_MARK_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "cuda" / "lib_qsa_mark_v2.so"
_LOCAL_CU = Path(__file__).resolve().parent / "cuda" / "qsa_mark_v2.cu"
_MAX_SMEM_WORDS = 48000  # 192 KB <= 228 KB sm_103a SMEM


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_QSA_MARK_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(
            _LOCAL_SO,
            cu_source_path=_LOCAL_CU,
            required_symbols=("launch_qsa_mark_v2",),
            tag="QSA-MARK-CUDA",
        )
        if lib is not None:
            lib.launch_qsa_mark_v2.argtypes = (
                [ctypes.c_void_p] * 8
                + [ctypes.c_int64]
                + [ctypes.c_int32] * 8
                + [ctypes.c_void_p]
            )
            lib.launch_qsa_mark_v2.restype = ctypes.c_int
            _LIB = lib
    return _LIB


@torch.compiler.disable
def qsa_mark_cuda_v2(
    blocks: torch.Tensor,
    tail: torch.Tensor,
    inside: torch.Tensor,
    row_first: torch.Tensor,
    row_whole: torch.Tensor,
    qmap: torch.Tensor,
    kmap: torch.Tensor,
    dense: torch.Tensor,
    n_q_tiles: int,
    n_k_tiles: int,
    q_words: int,
    k_words: int,
    qt: int,
    nuk: int,
) -> bool:
    n_queries, width = blocks.shape
    if (
        not blocks.is_cuda
        or n_queries < 32768
        or q_words > _MAX_SMEM_WORDS
        or n_k_tiles > _MAX_SMEM_WORDS
        or blocks.stride(1) != 1
    ):
        return False
    stream = torch.cuda.current_stream(blocks.device).cuda_stream
    rc = _get_lib().launch_qsa_mark_v2(
        blocks.data_ptr(),
        tail.data_ptr(),
        inside.data_ptr(),
        row_first.data_ptr(),
        row_whole.data_ptr(),
        qmap.data_ptr(),
        kmap.data_ptr(),
        dense.data_ptr(),
        int(blocks.stride(0)),
        int(n_queries),
        int(n_q_tiles),
        int(n_k_tiles),
        int(q_words),
        int(k_words),
        int(width),
        int(qt),
        int(nuk),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_qsa_mark_v2 failed rc={rc}")
    return True
