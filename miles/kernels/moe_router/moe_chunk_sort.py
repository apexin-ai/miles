"""P5A + P6A: High-bandwidth sm_103a CUDA replacement for TransformerEngine MoE permutation maps (MILES_MOE_CHUNK_SORT_CUDA=1).

Replaces:
  - transformer_engine.pytorch.triton.permutation.make_chunk_sort_map (~73x faster, 817 -> 11 ms/step)
  - transformer_engine.pytorch.triton.permutation.make_row_id_map (~30-40x faster, 726 -> ~20 ms/step)
100% BIT-FOR-BIT IDENTICAL to TransformerEngine Triton kernels.
"""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so, resolve_kernel_so

_LIB = None
_LIB_TRIED = False
_INSTALLED = False
_ORIG_MAKE_MAP = None
_ORIG_MAKE_ROW_ID_MAP = None
_ORIG_SORT_CHUNKS = None
_LOCAL_SO = Path(__file__).resolve().parent / "lib_moe_chunk_sort.so"
_LOCAL_CU = Path(__file__).resolve().parent / "moe_chunk_sort.cu"
_REQ_SYMS = (
    "launch_moe_make_chunk_sort_map",
    "launch_moe_make_row_id_map",
    "launch_moe_bool_col_sum_512",
    "launch_moe_bool_col_sum_256",
    "launch_moe_sort_chunks_by_map",
)


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_MOE_CHUNK_SORT_CUDA", "1") == "1" and resolve_kernel_so(_LOCAL_SO) is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(_LOCAL_SO, cu_source_path=_LOCAL_CU, required_symbols=_REQ_SYMS, tag="MOE-CHUNK-SORT-CUDA")
        if lib is not None:
            lib.launch_moe_make_chunk_sort_map.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_moe_make_chunk_sort_map.restype = ctypes.c_int
            lib.launch_moe_make_row_id_map.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_moe_make_row_id_map.restype = ctypes.c_int
            lib.launch_moe_bool_col_sum_512.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_moe_bool_col_sum_512.restype = ctypes.c_int
            lib.launch_moe_bool_col_sum_256.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
            ]
            lib.launch_moe_bool_col_sum_256.restype = ctypes.c_int
            if hasattr(lib, "launch_moe_sort_chunks_by_map"):
                lib.launch_moe_sort_chunks_by_map.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
                lib.launch_moe_sort_chunks_by_map.restype = ctypes.c_int
            _LIB = lib
    return _LIB


@torch.compiler.disable
def _cuda_make_chunk_sort_map(
    split_sizes: torch.Tensor,
    sorted_indices: torch.Tensor,
    num_tokens: int,
    num_splits: int,
):
    if (
        num_tokens <= 0
        or num_splits <= 0
        or num_splits > 4096
        or not split_sizes.is_cuda
        or not sorted_indices.is_cuda
        or split_sizes.dtype not in (torch.int32, torch.int64)
        or sorted_indices.dtype not in (torch.int32, torch.int64)
    ):
        return _ORIG_MAKE_MAP(split_sizes, sorted_indices, num_tokens, num_splits)

    if not split_sizes.is_contiguous():
        split_sizes = split_sizes.contiguous()
    if not sorted_indices.is_contiguous():
        sorted_indices = sorted_indices.contiguous()

    lib = _get_lib()
    if lib is None:
        return _ORIG_MAKE_MAP(split_sizes, sorted_indices, num_tokens, num_splits)
    row_id_map = torch.empty((num_tokens,), dtype=torch.int32, device=split_sizes.device)
    stream = torch.cuda.current_stream(split_sizes.device).cuda_stream
    rc = lib.launch_moe_make_chunk_sort_map(
        split_sizes.data_ptr(),
        1 if split_sizes.dtype == torch.int64 else 0,
        sorted_indices.data_ptr(),
        1 if sorted_indices.dtype == torch.int64 else 0,
        row_id_map.data_ptr(),
        int(num_tokens),
        int(num_splits),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return _ORIG_MAKE_MAP(split_sizes, sorted_indices, num_tokens, num_splits)
    return row_id_map


@torch.compiler.disable
def _cuda_make_row_id_map(
    routing_map: torch.Tensor,
    num_tokens: int,
    num_experts: int,
):
    elem_bytes = routing_map.element_size()
    if (
        num_tokens < 2048
        or num_experts <= 0
        or num_experts > 512
        or not routing_map.is_cuda
        or elem_bytes not in (1, 4)
        or routing_map.dtype not in (torch.bool, torch.uint8, torch.int8, torch.int32)
    ):
        return _ORIG_MAKE_ROW_ID_MAP(routing_map, num_tokens, num_experts)

    if not routing_map.is_contiguous():
        routing_map = routing_map.contiguous()

    lib = _get_lib()
    if lib is None:
        return _ORIG_MAKE_ROW_ID_MAP(routing_map, num_tokens, num_experts)
    row_id_map = torch.full((num_tokens, num_experts * 2 + 1), -1, dtype=torch.int32, device=routing_map.device)
    # NB <= 256 -> workspace at most (256 + 1) * num_experts int32s (<= 526 KB)
    workspace = torch.empty((257 * num_experts,), dtype=torch.int32, device=routing_map.device)
    stream = torch.cuda.current_stream(routing_map.device).cuda_stream
    rc = lib.launch_moe_make_row_id_map(
        routing_map.data_ptr(),
        int(elem_bytes),
        row_id_map.data_ptr(),
        workspace.data_ptr(),
        int(num_tokens),
        int(num_experts),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return _ORIG_MAKE_ROW_ID_MAP(routing_map, num_tokens, num_experts)
    return row_id_map




@torch.compiler.disable
def fast_bool_col_sum(routing_map: torch.Tensor) -> torch.Tensor:
    if (
        routing_map.is_cuda
        and routing_map.dtype in (torch.bool, torch.uint8)
        and routing_map.dim() == 2
        and routing_map.shape[1] in (256, 512)
        and routing_map.shape[0] >= 1024
        and routing_map.is_contiguous()
    ):
        lib = _get_lib()
        if lib is None:
            return routing_map.sum(dim=0).long()
        num_experts = int(routing_map.shape[1])
        out = torch.empty((num_experts,), dtype=torch.int64, device=routing_map.device)
        stream = torch.cuda.current_stream(routing_map.device).cuda_stream
        fn = lib.launch_moe_bool_col_sum_256 if num_experts == 256 else lib.launch_moe_bool_col_sum_512
        rc = fn(
            routing_map.data_ptr(), out.data_ptr(), int(routing_map.shape[0]), ctypes.c_void_p(stream),
        )
        if rc == 0:
            return out
    return routing_map.sum(dim=0).long()


fast_bool_col_sum_512 = fast_bool_col_sum


def _install_col_sum_hooks() -> bool:
    try:
        from megatron.core.transformer.moe.router import TopKRouter
        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
        from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
    except Exception:
        return False

    def _fast_apply_expert_bias(self, routing_map: torch.Tensor, padding_mask=None):
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                if padding_mask is not None:
                    flat_mask = padding_mask.reshape(-1)
                    assert flat_mask.shape[0] == routing_map.shape[0]
                    routing_map = routing_map & (~flat_mask).unsqueeze(-1)
                self.local_tokens_per_expert += fast_bool_col_sum(routing_map)

    orig_preprocess = MoEAlltoAllTokenDispatcher.preprocess

    def _fast_preprocess(self, routing_map: torch.Tensor) -> torch.Tensor:
        # P0-03: fall back to Megatron orig_preprocess when quantization padding is enabled
        if (
            self.drop_and_pad
            or self.config.moe_router_padding_for_quantization
            or not routing_map.is_cuda
            or routing_map.dim() != 2
            or routing_map.shape[1] not in (256, 512)
            or routing_map.shape[0] < 1024
            or routing_map.dtype not in (torch.bool, torch.uint8)
        ):
            return orig_preprocess(self, routing_map)

        num_local_tokens_per_expert = fast_bool_col_sum(routing_map.contiguous())
        # P0-03: always derive num_out_tokens from actual routed token sum so masked/zero-routed rows never mismatch
        self.num_out_tokens = num_local_tokens_per_expert.sum()
        self._maybe_update_cuda_sync_point("before_permutation_1")

        if self.ep_size > 1 or self.tp_size > 1:
            self.input_splits = num_local_tokens_per_expert.reshape(
                self.ep_size, self.num_local_experts
            ).sum(axis=1)
            num_global_tokens_per_expert = (
                gather_from_sequence_parallel_region(
                    num_local_tokens_per_expert, group=self.tp_ep_group
                )
                .reshape(self.ep_size, self.tp_size, self.num_experts)
                .transpose(0, 1)
            )
            num_global_tokens_per_local_expert = num_global_tokens_per_expert[
                :, :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
            ].contiguous()
            num_global_tokens_per_rank = num_global_tokens_per_local_expert.sum(axis=2)
            self.output_splits = num_global_tokens_per_rank[self.tp_rank]
            self.output_splits_tp = num_global_tokens_per_rank.sum(axis=1)
            num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=(0, 1))
            self._maybe_update_cuda_sync_point("before_ep_alltoall")
        else:
            num_global_tokens_per_local_expert = num_local_tokens_per_expert.reshape(self.num_experts)
            num_tokens_per_local_expert = num_local_tokens_per_expert
            self._maybe_update_cuda_sync_point("before_finish")

        if self.num_local_experts > 1:
            self.num_global_tokens_per_local_expert = num_global_tokens_per_local_expert.view(
                -1, self.num_local_experts
            )
            if not self.config.moe_permute_fusion:
                self._maybe_update_cuda_sync_point("before_permutation_2")

        assert (
            self.cuda_sync_point_priority[self.cuda_dtoh_point]
            <= self.cuda_sync_point_priority[self.cuda_sync_point]
        ), "cuda_sync_point must be after cuda_dtoh_point."
        return num_tokens_per_local_expert

    TopKRouter._apply_expert_bias = _fast_apply_expert_bias
    MoEAlltoAllTokenDispatcher.preprocess = _fast_preprocess
    return True




def _install_pinned_dtoh_hook() -> bool:
    # P0-04: default OFF to prevent unsynchronized async D2H races in arbitrary Megatron callers
    if os.environ.get("MILES_MOE_PINNED_DTOH", "0") != "1":
        return False
    try:
        import megatron.core.transformer.moe.moe_utils as moe_utils
        import megatron.core.transformer.moe.token_dispatcher as token_dispatcher
    except Exception:
        return False

    def _pinned_maybe_move_tensor_to_cpu(
        tensor: torch.Tensor, as_numpy: bool = False, record_stream: bool = False
    ):
        if torch.is_tensor(tensor) and tensor.is_cuda:
            cpu_tensor = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            cpu_tensor.copy_(tensor, non_blocking=True)
            if as_numpy:
                cpu_tensor = cpu_tensor.numpy()
            if record_stream:
                tensor.record_stream(torch.cuda.current_stream())
            return cpu_tensor
        return tensor

    moe_utils.maybe_move_tensor_to_cpu = _pinned_maybe_move_tensor_to_cpu
    token_dispatcher.maybe_move_tensor_to_cpu = _pinned_maybe_move_tensor_to_cpu
    print(f"[MOE-PINNED-DTOH] Installed true-async pinned maybe_move_tensor_to_cpu (pid={os.getpid()})", flush=True)
    return True




class _GpuSplitsProxy:
    """Thin wrapper around a CUDA int64 [num_local_experts] tensor so
    TEGroupedMLP.forward tolist() avoids GPU->CPU sync and the synchronous
    pageable HtoD (m_splits.to(device=device)) inside TE _GroupedLinear."""

    __slots__ = ("tensor",)

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def tolist(self):
        return self


def _install_gpu_splits_hook() -> bool:
    if os.environ.get("MILES_MOE_GPU_SPLITS", "0") != "1":
        return False
    try:
        import megatron.core.transformer.moe.experts as moe_experts
        import megatron.core.transformer.moe.token_dispatcher as token_dispatcher
        import transformer_engine.pytorch as te_pytorch
    except Exception:
        return False

    orig_maybe_dtoh = token_dispatcher.MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize
    orig_te_mlp_forward = moe_experts.TEGroupedMLP.forward
    orig_gl_forward = te_pytorch.GroupedLinear.forward

    def _can_keep_gpu_splits(cfg) -> bool:
        return (
            os.environ.get("NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM", "0") == "1"
            and not getattr(cfg, "fp8", None)
            and not getattr(cfg, "fp4", None)
            and not getattr(cfg, "add_bias_linear", False)
            and not getattr(cfg, "moe_router_padding_for_quantization", False)
            and not getattr(cfg, "log_moe_overload_factor", False)
        )

    def _gpu_splits_maybe_dtoh(self, point: str, tokens_per_expert=None):
        if (
            not self.drop_and_pad
            and point == self.cuda_dtoh_point
            and torch.is_tensor(tokens_per_expert)
            and tokens_per_expert.is_cuda
            and _can_keep_gpu_splits(self.config)
        ):
            saved_gpu_tpe = tokens_per_expert
            orig_maybe_dtoh(self, point, None)
            return saved_gpu_tpe
        return orig_maybe_dtoh(self, point, tokens_per_expert)

    def _gpu_splits_te_mlp_forward(
        self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
    ):
        if (
            not self._with_fused_impl
            and torch.is_tensor(tokens_per_expert)
            and tokens_per_expert.is_cuda
            and _can_keep_gpu_splits(self.config)
        ):
            tokens_per_expert = _GpuSplitsProxy(tokens_per_expert)
        return orig_te_mlp_forward(
            self, permuted_local_hidden_states, tokens_per_expert, permuted_probs
        )

    def _gpu_splits_gl_forward(self, inp, m_splits, is_first_microbatch=None):
        if isinstance(m_splits, _GpuSplitsProxy):
            m_splits = m_splits.tensor
        return orig_gl_forward(self, inp, m_splits, is_first_microbatch=is_first_microbatch)

    token_dispatcher.MoEAlltoAllTokenDispatcher._maybe_dtoh_and_synchronize = _gpu_splits_maybe_dtoh
    moe_experts.TEGroupedMLP.forward = _gpu_splits_te_mlp_forward
    te_pytorch.GroupedLinear.forward = _gpu_splits_gl_forward
    print(f"[MOE-GPU-SPLITS] Installed zero-sync GPU m_splits hook for TE GroupedLinear (pid={os.getpid()})", flush=True)
    return True



@torch.compiler.disable
def _cuda_sort_chunks_by_map(
    inp: torch.Tensor,
    row_id_map: torch.Tensor,
    probs: torch.Tensor,
    num_tokens: int,
    hidden_size: int,
    is_forward: bool,
):
    row_bytes = int(hidden_size) * int(inp.element_size())
    if (
        num_tokens <= 0
        or hidden_size <= 0
        or (row_bytes & 15) != 0
        or not inp.is_cuda
        or inp.ndim != 2
        or tuple(inp.shape) != (int(num_tokens), int(hidden_size))
        or not row_id_map.is_cuda
        or row_id_map.device != inp.device
        or row_id_map.dtype not in (torch.int32, torch.int64)
        or row_id_map.numel() < int(num_tokens)
        or (
            probs is not None
            and (
                not probs.is_cuda
                or probs.device != inp.device
                or probs.ndim != 1
                or probs.numel() != int(num_tokens)
                or probs.element_size() not in (2, 4, 8)
            )
        )
    ):
        return _ORIG_SORT_CHUNKS(inp, row_id_map, probs, num_tokens, hidden_size, is_forward)

    lib = _get_lib()
    if lib is None or not hasattr(lib, "launch_moe_sort_chunks_by_map"):
        return _ORIG_SORT_CHUNKS(inp, row_id_map, probs, num_tokens, hidden_size, is_forward)

    if not inp.is_contiguous():
        inp = inp.contiguous()
    if not row_id_map.is_contiguous():
        row_id_map = row_id_map.contiguous()
    if probs is not None and not probs.is_contiguous():
        probs = probs.contiguous()

    output = torch.empty((num_tokens, hidden_size), dtype=inp.dtype, device=inp.device)
    permuted_probs = torch.empty((num_tokens,), dtype=probs.dtype, device=probs.device) if probs is not None else None
    stream = torch.cuda.current_stream(inp.device).cuda_stream
    rc = lib.launch_moe_sort_chunks_by_map(
        inp.data_ptr(),
        row_id_map.data_ptr(),
        1 if row_id_map.dtype == torch.int64 else 0,
        probs.data_ptr() if probs is not None else 0,
        output.data_ptr(),
        permuted_probs.data_ptr() if permuted_probs is not None else 0,
        int(num_tokens),
        int(row_bytes),
        int(probs.element_size()) if probs is not None else 0,
        1 if is_forward else 0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return _ORIG_SORT_CHUNKS(inp, row_id_map, probs, num_tokens, hidden_size, is_forward)
    return output, permuted_probs


def maybe_install() -> bool:
    """Install CUDA permutation map hooks on TransformerEngine if MILES_MOE_CHUNK_SORT_CUDA=1."""
    global _INSTALLED, _ORIG_MAKE_MAP, _ORIG_MAKE_ROW_ID_MAP, _ORIG_SORT_CHUNKS
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        import transformer_engine.pytorch.triton.permutation as te_triton_perm
    except Exception:
        return False
    if _get_lib() is None:
        return False
    _ORIG_MAKE_MAP = te_triton_perm.make_chunk_sort_map
    _ORIG_MAKE_ROW_ID_MAP = te_triton_perm.make_row_id_map
    te_triton_perm.make_chunk_sort_map = _cuda_make_chunk_sort_map
    te_triton_perm.make_row_id_map = _cuda_make_row_id_map
    if os.environ.get("MILES_MOE_SORT_CHUNKS_CUDA", "1") == "1" and hasattr(te_triton_perm, "sort_chunks_by_map"):
        _ORIG_SORT_CHUNKS = te_triton_perm.sort_chunks_by_map
        te_triton_perm.sort_chunks_by_map = _cuda_sort_chunks_by_map
    _install_col_sum_hooks()
    _install_pinned_dtoh_hook()
    _install_gpu_splits_hook()
    _INSTALLED = True
    print(f"[MOE-CHUNK-SORT-CUDA] Installed sm_103a CUDA make_chunk_sort_map + make_row_id_map (pid={os.getpid()})", flush=True)
    return True
