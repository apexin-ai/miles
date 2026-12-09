from miles.kernels._arch import find_kernel_so, is_sm103a
"""P17A: Zero-global-atomic SMEM CUDA _mark_kernel for QSA block_index (MILES_QSA_MARK_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

_LIB = None
_LOGGED = False
_SO_PATH = find_kernel_so(Path(__file__).resolve().parent / "cuda" / "lib_qsa_mark_v2.so")
_MAX_SMEM_WORDS = 48000  # 192 KB <= 228 KB sm_103a SMEM


def is_enabled() -> bool:
    return is_sm103a() and (os.environ.get("MILES_QSA_MARK_CUDA", "1") == "1" and _SO_PATH.is_file())


def _get_lib():
    global _LIB, _LOGGED
    if _LIB is None:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.launch_qsa_mark_v2.argtypes = (
            [ctypes.c_void_p] * 8
            + [ctypes.c_int64]
            + [ctypes.c_int32] * 8
            + [ctypes.c_void_p]
        )
        lib.launch_qsa_mark_v2.restype = ctypes.c_int
        _LIB = lib
        if not _LOGGED:
            _LOGGED = True
            print(f"[QSA-MARK-CUDA] Loaded zero-atomic SMEM sm_103a mark kernel ({_SO_PATH}) (pid={os.getpid()})", flush=True)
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
