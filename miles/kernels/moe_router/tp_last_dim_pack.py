from miles.kernels._arch import find_kernel_so, is_sm103a
"""P6B: High-bandwidth 128-bit CUDA pack/unpack for Megatron TP last-dim AllGather & ReduceScatter (MILES_TP_PACK_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

_LIB = None
_INSTALLED = False
_ORIG_GATHER_LAST = None
_ORIG_RS_LAST = None
_SO_PATH = find_kernel_so(Path(__file__).resolve().parent / "lib_tp_last_dim_pack.so")


def is_enabled() -> bool:
    return is_sm103a() and (os.environ.get("MILES_TP_PACK_CUDA", "1") == "1" and _SO_PATH.is_file())


def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.launch_tp_pack_unpack_vec16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_tp_pack_unpack_vec16.restype = ctypes.c_int
        _LIB = lib
    return _LIB


@torch.compiler.disable
def tp_unpack_gather_last(gathered: torch.Tensor, world_size: int, out_shape: list[int]) -> torch.Tensor:
    """[W*M, ..., D_local] -> [M, ..., W*D_local] via 128-bit CUDA copy (bit-exact to cat(chunk(W,0), -1))."""
    d_local = gathered.shape[-1]
    d_bytes = d_local * gathered.element_size()
    if (
        not gathered.is_cuda
        or not gathered.is_contiguous()
        or (d_bytes % 16) != 0
        or (gathered.data_ptr() % 16) != 0
    ):
        return torch.cat(gathered.chunk(world_size, dim=0), dim=-1).contiguous()
    M = gathered.numel() // (world_size * d_local)
    out = torch.empty(out_shape, dtype=gathered.dtype, device=gathered.device)
    if (out.data_ptr() % 16) != 0:
        return torch.cat(gathered.chunk(world_size, dim=0), dim=-1).contiguous()
    stream = torch.cuda.current_stream(gathered.device).cuda_stream
    rc = _get_lib().launch_tp_pack_unpack_vec16(
        gathered.data_ptr(),
        out.data_ptr(),
        int(M),
        int(world_size),
        int(d_bytes // 16),
        1,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return torch.cat(gathered.chunk(world_size, dim=0), dim=-1).contiguous()
    return out


@torch.compiler.disable
def tp_pack_rs_last(inp: torch.Tensor, world_size: int) -> torch.Tensor:
    """[M, W*D_local] -> [W*M, D_local] via 128-bit CUDA copy (bit-exact to cat(split(inp, D_local, 1), 0))."""
    M = inp.shape[0]
    d_local = inp.shape[1] // world_size
    d_bytes = d_local * inp.element_size()
    if (
        not inp.is_cuda
        or not inp.is_contiguous()
        or (d_bytes % 16) != 0
        or (inp.data_ptr() % 16) != 0
    ):
        return torch.cat(torch.split(inp, split_size_or_sections=d_local, dim=1), dim=0)
    out = torch.empty((world_size * M, d_local), dtype=inp.dtype, device=inp.device)
    if (out.data_ptr() % 16) != 0:
        return torch.cat(torch.split(inp, split_size_or_sections=d_local, dim=1), dim=0)
    stream = torch.cuda.current_stream(inp.device).cuda_stream
    rc = _get_lib().launch_tp_pack_unpack_vec16(
        inp.data_ptr(),
        out.data_ptr(),
        int(M),
        int(world_size),
        int(d_bytes // 16),
        0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return torch.cat(torch.split(inp, split_size_or_sections=d_local, dim=1), dim=0)
    return out


def maybe_install() -> bool:
    """Install fast 128-bit CUDA TP pack/unpack on megatron.core.tensor_parallel.mappings."""
    global _INSTALLED, _ORIG_GATHER_LAST, _ORIG_RS_LAST
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        import megatron.core.tensor_parallel.mappings as m_map
    except Exception:
        return False
    _get_lib()
    _ORIG_GATHER_LAST = m_map._gather_along_last_dim
    _ORIG_RS_LAST = m_map._reduce_scatter_along_last_dim

    def _fast_gather_along_last_dim(input_, group):
        world_size = group.size()
        if world_size == 1:
            return input_
        in_shape = list(input_.size())
        g_shape = list(in_shape)
        g_shape[0] = g_shape[0] * world_size
        gathered = torch.empty(g_shape, dtype=input_.dtype, device=input_.device)
        m_map.dist_all_gather_func(gathered, input_.contiguous(), group=group)
        # PyTorch CatArrayBatchedCopy hits 6.3 TB/s on smaller tensors, but falls back to 1.8 TB/s
        # direct_copy_kernel on large tensors (>= ~268M elems, e.g. vocab/long-seq TP gather).
        if gathered.numel() < (1 << 28):
            return torch.cat(gathered.chunk(world_size, dim=0), dim=-1).contiguous()
        out_shape = list(in_shape)
        out_shape[-1] = out_shape[-1] * world_size
        return tp_unpack_gather_last(gathered, world_size, out_shape)

    def _fast_reduce_scatter_along_last_dim(input_, group):
        world_size = group.size()
        if world_size == 1:
            return input_
        target_shape = list(input_.size())
        target_shape[-1] = target_shape[-1] // world_size
        inp2d = input_.reshape(-1, input_.shape[-1]).contiguous()
        concat_tensor = tp_pack_rs_last(inp2d, world_size)
        return m_map._reduce_scatter_along_first_dim(concat_tensor, group=group).reshape(target_shape)

    m_map._gather_along_last_dim = _fast_gather_along_last_dim
    m_map._reduce_scatter_along_last_dim = _fast_reduce_scatter_along_last_dim
    _INSTALLED = True
    print(f"[TP-PACK-CUDA] Installed sm_103a 128-bit CUDA TP last-dim pack/unpack ({_SO_PATH}) (pid={os.getpid()})", flush=True)
    return True
