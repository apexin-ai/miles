"""Opt-in zero-Megatron-diff M03 Fused Permute+MoE+Unpermute dispatcher hook (`MILES_MOE_B300_M03=1`).

Wires ``b300_fused_permute_grouped_mlp_cached_v4`` (from ``miles.kernels.moe.grouped_mlp_b300_v4``)
directly into Megatron-Core's ``MoELayer.routed_experts_compute`` without modifying ``/root/Megatron-LM``:

  - **MoEFlexTokenDispatcher (`_DeepepManager` / `_DeepepV2Manager`)**:
      Eliminates ``indices_to_multihot``, ``te_moe::_row_id_map_pass_*``, ``te_moe::_permute_kernel``,
      ``v4::unpad128``, and ``te_moe::_unpermute_kernel`` in BOTH forward and backward by fusing
      permute-gather directly into ``dual_quant_pad128_v43`` and unpad+unpermute directly into
      ``fused_unpad128_unpermute_reduce`` (zero atomics, FP32 accumulation).
  - **MoEAlltoAllTokenDispatcher (`ep_size * tp_size > 1`, `num_local_experts > 1`)**:
      Eliminates BOTH Permutation 2 and Unpermutation 2 ``sort_chunks_by_idxs`` copies in FWD and BWD
      by fusing the 1-to-1 `(R, E_local) <-> (E_local, R)` chunk bijection into M03.
  - **Composability**:
      * Works seamlessly with ``MILES_MOE_EPLB=1`` (EPLB permutes in ``MoELayer.route`` upstream).
      * Works seamlessly with ``MILES_DSV41_ZB1P=1`` (``_B300MXFP8FusedPermMoEV4Func`` enqueues deferred
        FC1/FC2 MXFP8 WGRADs with ``offs_al`` + ``use_psum_layout=True`` into ``WeightGradStore``).
      * Shares ``cache_key=id(self.experts)`` with drop-in v4 (zero duplicate weight VRAM).
      * Auto-falls back cleanly to standard ``dispatch_postprocess -> experts -> combine_preprocess``
        whenever ``MILES_MOE_EXPERT_CHUNK_TOKENS > 0`` triggers chunking, or on unsupported configs
        (bias, ``moe_combine_in_fp32``, ``moe_apply_probs_on_input``, ``moe_router_padding_for_quantization``,
        ``topk > 32``, ``MILES_DSV41_MOE_CKPT_EXPERTS=1``, inference CUDA graph mode, etc.).

Strictly opt-in via env ``MILES_MOE_B300_M03=1`` (default ``0``).
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F


_M03_MAX_TOPK: int = 32  # Matches `__shared__ int32_t s_slots[32]` in mxfp8_moe_b300_v4_cuda.cu


class _GatherProbsPermFunc(torch.autograd.Function):
    """Autograd-preserving gather `probs_flat[valid_order]` with deterministic collision-free scatter backward."""

    @staticmethod
    def forward(ctx, probs_flat: torch.Tensor, valid_order: torch.Tensor):
        ctx.save_for_backward(valid_order)
        ctx.orig_len = probs_flat.numel()
        ctx.orig_dtype = probs_flat.dtype
        if valid_order.numel() == 0:
            return probs_flat[:0].clone()
        return probs_flat.index_select(0, valid_order)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (valid_order,) = ctx.saved_tensors
        grad_in = torch.zeros((ctx.orig_len,), dtype=ctx.orig_dtype, device=grad_out.device)
        if valid_order.numel() > 0:
            g = grad_out.to(ctx.orig_dtype) if grad_out.dtype != ctx.orig_dtype else grad_out
            grad_in.scatter_(0, valid_order, g)
        return grad_in, None


def gather_probs_perm(probs_flat: torch.Tensor, valid_order: torch.Tensor) -> torch.Tensor:
    """Gather permuted routing weights from flattened `[S * K]` probs while preserving exact backward."""
    return _GatherProbsPermFunc.apply(probs_flat, valid_order)


def build_m03_perm_from_deepep(
    dispatched_indices: torch.Tensor,
    dispatched_probs: torch.Tensor,
    num_local_experts: int,
    counts_list: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(perm_idx, unperm_to_unpad, probs_perm)` from DeepEP `(dispatched_indices, dispatched_probs)`.

    Zero CPU synchronization (uses host `counts_list` already returned by DeepEP `fused_dispatch`).

    Args:
      dispatched_indices: `[S, K]` int64/int32 local expert ids in `[0, E_local)` or `-1` (inactive/dropped).
      dispatched_probs: `[S, K]` FP32/BF16 routing weights (may require grad).
      num_local_experts: Number of local experts `E_local`.
      counts_list: Host list of length `E_local` with exact token counts per local expert.

    Returns:
      perm_idx: `[M]` int32 mapping permuted slot `u` -> source token row `s in [0, S)`.
      unperm_to_unpad: `[S, K]` int32 mapping `(s, k)` -> permuted slot `u in [0, M)` or `-1`.
      probs_perm: `[M]` routing weights aligned with `perm_idx`, autograd-linked to `dispatched_probs`.
    """
    S, K = dispatched_indices.shape
    device = dispatched_indices.device
    M = int(sum(counts_list))

    probs_flat = dispatched_probs.reshape(-1)
    if M == 0 or S == 0:
        perm_idx = torch.empty((0,), dtype=torch.int32, device=device)
        unperm_to_unpad = torch.full((S, K), -1, dtype=torch.int32, device=device)
        empty_order = torch.empty((0,), dtype=torch.int64, device=device)
        probs_perm = gather_probs_perm(probs_flat, empty_order)
        return perm_idx, unperm_to_unpad, probs_perm

    flat_idx = dispatched_indices.reshape(-1)
    # Replace -1 (inactive) with sentinel E_local so radix sort places all M valid entries in [0, M)
    keys = torch.where(flat_idx >= 0, flat_idx, num_local_experts).to(torch.int32)
    order = torch.argsort(keys, stable=True)
    valid_order = order[:M]

    perm_idx = torch.div(valid_order, K, rounding_mode="floor").to(torch.int32)

    unperm_flat = torch.full((S * K,), -1, dtype=torch.int32, device=device)
    slots = torch.arange(M, dtype=torch.int32, device=device)
    unperm_flat.scatter_(0, valid_order, slots)
    unperm_to_unpad = unperm_flat.view(S, K)

    probs_perm = gather_probs_perm(probs_flat, valid_order)
    return perm_idx, unperm_to_unpad, probs_perm


def build_m03_perm_from_alltoall_chunks(
    num_global_tokens_per_local_expert: torch.Tensor,
    global_probs: torch.Tensor,
    counts_list: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 1-to-1 `(perm_idx, unperm_to_unpad, probs_perm)` for `MoEAlltoAllTokenDispatcher` Permute-2.

    Incoming `global_input_tokens [M, H]` is laid out in `(R, E_local)` chunk order (where `R = tp * ep`);
    expert-grouped order is `(E_local, R)`. Both Permutation 2 and Unpermutation 2 are fused into M03
    with `topk = 1` (exact bijection on `[0, M)`).
    """
    device = global_probs.device
    M = int(sum(counts_list))
    probs_flat = global_probs.reshape(-1)

    if M == 0:
        perm_idx = torch.empty((0,), dtype=torch.int32, device=device)
        unperm_to_unpad = torch.empty((0, 1), dtype=torch.int32, device=device)
        empty_order = torch.empty((0,), dtype=torch.int64, device=device)
        probs_perm = gather_probs_perm(probs_flat, empty_order)
        return perm_idx, unperm_to_unpad, probs_perm

    # Small [R, E_local] chunk-length matrix (e.g. 8 * 48 = 384 ints)
    lens_re = num_global_tokens_per_local_expert.to(device=device, dtype=torch.int64)
    if lens_re.dim() == 1:
        lens_re = lens_re.view(-1, len(counts_list))
    R, E_local = lens_re.shape
    num_chunks = R * E_local

    # Exclusive prefix sums in source (R, E_local) order
    flat_re = lens_re.reshape(-1)
    src_ends_re = torch.cumsum(flat_re, dim=0)
    src_starts_re = (src_ends_re - flat_re).view(R, E_local)

    # Transpose to destination (E_local, R) expert-major chunk order
    dst_lens_er = lens_re.transpose(0, 1).contiguous().reshape(-1)
    src_starts_er = src_starts_re.transpose(0, 1).contiguous().reshape(-1)
    dst_ends_er = torch.cumsum(dst_lens_er, dim=0)
    dst_starts_er = dst_ends_er - dst_lens_er

    chunk_arange = torch.arange(num_chunks, device=device, dtype=torch.int64)
    # Passing output_size=M avoids any GPU->CPU sync inside repeat_interleave!
    chunk_ids = torch.repeat_interleave(chunk_arange, dst_lens_er, output_size=M)
    u = torch.arange(M, device=device, dtype=torch.int64)
    perm_idx_i64 = src_starts_er[chunk_ids] + (u - dst_starts_er[chunk_ids])
    perm_idx = perm_idx_i64.to(torch.int32)

    inv_perm = torch.empty((M,), dtype=torch.int32, device=device)
    inv_perm.scatter_(0, perm_idx_i64, u.to(torch.int32))
    unperm_to_unpad = inv_perm.unsqueeze(1)  # [M, 1]

    probs_perm = gather_probs_perm(probs_flat, perm_idx_i64)
    return perm_idx, unperm_to_unpad, probs_perm


def build_m03_perm_from_routing_map(
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    counts_list: Sequence[int],
    topk_max: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `(perm_idx, unperm_to_unpad, probs_perm)` from a 2D boolean multihot `routing_map [S, E]`."""
    S, E = routing_map.shape
    device = routing_map.device
    M = int(sum(counts_list))

    if topk_max is None:
        if S == 0 or M == 0:
            topk_max = 1
        else:
            topk_max = max(1, int(routing_map.sum(dim=1).max().item()))

    if M == 0 or S == 0:
        perm_idx = torch.empty((0,), dtype=torch.int32, device=device)
        unperm_to_unpad = torch.full((S, topk_max), -1, dtype=torch.int32, device=device)
        empty_order = torch.empty((0,), dtype=torch.int64, device=device)
        probs_perm = gather_probs_perm(probs.reshape(-1), empty_order)
        return perm_idx, unperm_to_unpad, probs_perm

    # Expert-major nonzero positions: (e, s) sorted by expert e then token s
    nz_es = torch.nonzero(routing_map.transpose(0, 1).contiguous(), as_tuple=False)  # [M, 2] -> (e, s)
    e_idx = nz_es[:, 0]
    s_idx = nz_es[:, 1]
    perm_idx = s_idx.to(torch.int32)

    # Flatten indices into [S, E] row-major probs
    flat_se = s_idx * E + e_idx
    probs_perm = gather_probs_perm(probs.reshape(-1), flat_se)

    # Assign per-token slot k in [0, topk_max) for each (s, e)
    # Rank within each token row via cumulative sum over routing_map along expert dim
    slot_k_2d = torch.cumsum(routing_map.to(torch.int32), dim=1) - 1  # [S, E]
    k_for_u = slot_k_2d[s_idx, e_idx].to(torch.int64)
    unperm_flat = torch.full((S * topk_max,), -1, dtype=torch.int32, device=device)
    unperm_flat.scatter_(0, s_idx * topk_max + k_for_u, torch.arange(M, dtype=torch.int32, device=device))
    unperm_to_unpad = unperm_flat.view(S, topk_max)
    return perm_idx, unperm_to_unpad, probs_perm


def reference_fused_permute_grouped_mlp(
    h_unperm: torch.Tensor,
    perm_idx: torch.Tensor,
    unperm_to_unpad: torch.Tensor,
    probs_perm: torch.Tensor,
    w1_list: Sequence[torch.Tensor],
    w2_list: Sequence[torch.Tensor],
    tokens_per_expert: torch.Tensor,
    *,
    cache_key: int = 0,
    cache_trans: bool = True,
    clamp_val: float = 10.0,
    counts_list: Optional[list[int]] = None,
) -> torch.Tensor:
    """Exact pure-PyTorch reference matching `b300_fused_permute_grouped_mlp_cached_v4` (CPU/GPU testable).

    Supports ZB1P `WeightGradStore` deferral via `bw_split_grouped_mlp` when active!
    """
    from miles.backends.megatron_utils.v41_vpp_zb import bw_split_grouped_mlp

    _ = (cache_key, cache_trans)
    S, H = h_unperm.shape
    M = perm_idx.shape[0]
    if counts_list is None:
        counts_list = tokens_per_expert.tolist()
    if M == 0:
        # Preserve autograd connectivity to inputs/weights with zero gradients
        zero_out = h_unperm.sum() * 0.0 + probs_perm.sum() * 0.0
        for w in w1_list:
            zero_out = zero_out + w.sum() * 0.0
        for w in w2_list:
            zero_out = zero_out + w.sum() * 0.0
        return h_unperm.new_zeros((S, H)) + zero_out

    x_perm = h_unperm.index_select(0, perm_idx.to(torch.int64))
    y_perm = bw_split_grouped_mlp(
        x_perm, w1_list, w2_list, probs_perm, counts_list, clamp_val=clamp_val
    )
    # Zero-atomic gather-reduce matching fused_unpad128_unpermute_reduce_kernel (FP32 accum -> input dtype)
    valid = unperm_to_unpad >= 0
    safe_slots = unperm_to_unpad.clamp_min(0).to(torch.int64)
    gathered = y_perm[safe_slots]  # [S, topk, H]
    out_fp32 = (gathered.float() * valid.unsqueeze(-1).float()).sum(dim=1)
    return out_fp32.to(h_unperm.dtype)


def _is_moe_ckpt_experts_active() -> bool:
    if os.environ.get("MILES_DSV41_MOE_CKPT_EXPERTS", "0") != "1":
        return False
    try:
        from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import _V41_SKIP_MLP_CTX

        return bool(_V41_SKIP_MLP_CTX[0]) and torch.is_grad_enabled()
    except Exception:
        return False


def _extract_expert_weights(experts) -> Optional[tuple[list[torch.Tensor], list[torch.Tensor]]]:
    E = getattr(experts, "num_local_experts", 0)
    if E <= 0 or getattr(experts, "_with_fused_impl", False):
        return None
    fc1 = getattr(experts, "linear_fc1", None)
    fc2 = getattr(experts, "linear_fc2", None)
    if fc1 is None or fc2 is None or not hasattr(fc1, "weight0") or not hasattr(fc2, "weight0"):
        return None
    w1_list = [getattr(fc1, f"weight{e}") for e in range(E)]
    w2_list = [getattr(fc2, f"weight{e}") for e in range(E)]
    return w1_list, w2_list


def _can_use_m03_common(moe_layer, hidden_states: torch.Tensor, *, allow_cpu: bool = False) -> bool:
    cfg = moe_layer.config
    if os.environ.get("MILES_MOE_B300_M03", "0") != "1":
        return False
    if os.environ.get("MILES_MOE_B300_BACKEND", "off").strip().lower() != "mxfp8":
        return False
    if not getattr(cfg, "gated_linear_unit", False):
        return False
    if getattr(cfg, "add_bias_linear", False):
        return False
    if getattr(cfg, "moe_apply_probs_on_input", False):
        return False
    if getattr(cfg, "moe_combine_in_fp32", False):
        return False
    if getattr(cfg, "moe_router_padding_for_quantization", False):
        return False
    if getattr(cfg, "log_moe_overload_factor", False) and moe_layer.training:
        return False
    if _is_moe_ckpt_experts_active():
        return False
    if hidden_states.dim() != 2 or hidden_states.shape[1] % 8 != 0:
        return False
    if not allow_cpu:
        if not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
            return False
    else:
        if hidden_states.dtype not in (torch.bfloat16, torch.float32):
            return False
    try:
        from megatron.core.inference.utils import InferenceMode

        if hasattr(moe_layer, "_inference_token_dispatcher") and InferenceMode.is_active():
            return False
    except Exception:
        pass
    return True


def _get_m03_kernel_fn(override_fn: Optional[Callable] = None) -> Callable:
    if override_fn is not None:
        return override_fn
    from miles.kernels.moe.grouped_mlp_b300_v4 import b300_fused_permute_grouped_mlp_cached_v4

    return b300_fused_permute_grouped_mlp_cached_v4


def run_m03_routed_experts_compute(
    moe_layer,
    hidden_states: torch.Tensor,
    probs: torch.Tensor,
    orig_fn: Callable,
    *,
    kernel_fn: Optional[Callable] = None,
    allow_cpu: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Execute M03 fused permute+MoE+unpermute inside `MoELayer.routed_experts_compute`, or fall back cleanly."""
    if not _can_use_m03_common(moe_layer, hidden_states, allow_cpu=allow_cpu):
        return orig_fn(moe_layer, hidden_states, probs)

    weights = _extract_expert_weights(moe_layer.experts)
    if weights is None:
        return orig_fn(moe_layer, hidden_states, probs)
    w1_list, w2_list = weights
    E = len(w1_list)

    td = moe_layer.token_dispatcher
    chunk_tokens = int(os.environ.get("MILES_MOE_EXPERT_CHUNK_TOKENS", "0"))
    wcache_mode = os.environ.get("MILES_MOE_WEIGHT_CACHE", "0").strip().lower()
    cache_trans = wcache_mode in ("1", "both", "true")
    clamp_val = float(getattr(moe_layer.config, "activation_func_clamp_value", None) or 10.0)
    fused_fn = _get_m03_kernel_fn(kernel_fn)

    # ------------------------------------------------------------------
    # Path 1: MoEFlexTokenDispatcher with _DeepepManager / _DeepepV2Manager
    # ------------------------------------------------------------------
    comm_mgr = getattr(td, "_comm_manager", None)
    if (
        comm_mgr is not None
        and hasattr(comm_mgr, "dispatched_indices")
        and hasattr(comm_mgr, "tokens_per_expert")
        and getattr(comm_mgr, "dispatched_indices", None) is not None
        and getattr(comm_mgr, "tokens_per_expert", None) is not None
        and probs is not None
        and probs.dtype in (torch.float32, torch.bfloat16)
    ):
        indices = comm_mgr.dispatched_indices
        if indices.dim() == 2 and indices.shape[0] == hidden_states.shape[0] and 1 <= indices.shape[1] <= _M03_MAX_TOPK:
            tokens_per_expert = comm_mgr.tokens_per_expert
            counts_list = tokens_per_expert.tolist()
            if len(counts_list) == E:
                M_total = int(sum(counts_list))
                if chunk_tokens > 0 and M_total > chunk_tokens:
                    return orig_fn(moe_layer, hidden_states, probs)

                if getattr(moe_layer.config, "overlap_dispatch_backward_with_experts_wgrad", False):
                    from megatron.core.transformer.moe.moe_layer import _RecordExpertDgradCompletion

                    hidden_states = _RecordExpertDgradCompletion.apply(
                        moe_layer._delayed_wgrad_event, hidden_states
                    )

                perm_idx, unperm_to_unpad, probs_perm = build_m03_perm_from_deepep(
                    indices, probs, E, counts_list
                )
                output = fused_fn(
                    hidden_states,
                    perm_idx,
                    unperm_to_unpad,
                    probs_perm,
                    w1_list,
                    w2_list,
                    tokens_per_expert,
                    cache_key=id(moe_layer.experts),
                    cache_trans=cache_trans,
                    clamp_val=clamp_val,
                    counts_list=counts_list,
                )
                return output, None

    # ------------------------------------------------------------------
    # Path 2: MoEAlltoAllTokenDispatcher (fuses Permute-2 + MoE + Unpermute-2)
    # ------------------------------------------------------------------
    if (
        hasattr(td, "num_global_tokens_per_local_expert")
        and hasattr(td, "_local_expert_chunk_sort_is_identity")
        and not getattr(td, "drop_and_pad", False)
        and getattr(td, "num_local_experts", 0) == E
        and E > 1
        and not td._local_expert_chunk_sort_is_identity()
        and getattr(td, "tokens_per_expert", None) is not None
        and getattr(td, "num_global_tokens_per_local_expert", None) is not None
        and probs is not None
        and probs.dtype in (torch.float32, torch.bfloat16)
    ):
        tpe_raw = td.tokens_per_expert
        # Check chunk budget before mutating dispatcher state; sync if not yet on host
        if getattr(td, "cuda_sync_point", "no_sync") == "before_permutation_2" and hasattr(td, "_maybe_dtoh_and_synchronize"):
            tpe_raw = td._maybe_dtoh_and_synchronize("before_permutation_2", tpe_raw)
            td.tokens_per_expert = tpe_raw
        counts_list = tpe_raw.tolist()
        M_total = int(sum(counts_list))
        if chunk_tokens > 0 and M_total > chunk_tokens:
            return orig_fn(moe_layer, hidden_states, probs)

        if getattr(moe_layer.config, "overlap_dispatch_backward_with_experts_wgrad", False):
            from megatron.core.transformer.moe.moe_layer import _RecordExpertDgradCompletion

            hidden_states = _RecordExpertDgradCompletion.apply(
                moe_layer._delayed_wgrad_event, hidden_states
            )

        # Mirror MoEAlltoAllTokenDispatcher.dispatch_postprocess TP AllGather (if ETP > 1)
        tp_size = getattr(td, "tp_size", 1)
        if tp_size > 1:
            from megatron.core.tensor_parallel import (
                gather_from_sequence_parallel_region,
                reduce_scatter_to_sequence_parallel_region,
            )

            output_split_sizes = None if td.output_splits_tp is None else td.output_splits_tp.tolist()
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, group=td.tp_group, output_split_sizes=output_split_sizes
            )
            probs = gather_from_sequence_parallel_region(
                probs, group=td.tp_group, output_split_sizes=output_split_sizes
            )

        if hasattr(td, "_maybe_dtoh_and_synchronize"):
            tpe_raw = td._maybe_dtoh_and_synchronize("before_permutation_2", tpe_raw)
            tokens_per_expert = td._maybe_dtoh_and_synchronize("before_finish", tpe_raw)
        else:
            tokens_per_expert = tpe_raw
        td.tokens_per_expert = None

        perm_idx, unperm_to_unpad, probs_perm = build_m03_perm_from_alltoall_chunks(
            td.num_global_tokens_per_local_expert, probs, counts_list
        )
        output = fused_fn(
            hidden_states,
            perm_idx,
            unperm_to_unpad,
            probs_perm,
            w1_list,
            w2_list,
            tokens_per_expert,
            cache_key=id(moe_layer.experts),
            cache_trans=cache_trans,
            clamp_val=clamp_val,
            counts_list=counts_list,
        )

        # Mirror MoEAlltoAllTokenDispatcher.combine_preprocess TP ReduceScatter (if ETP > 1)
        if tp_size > 1:
            input_split_sizes = None if td.output_splits_tp is None else td.output_splits_tp.tolist()
            probs_dtype = td.probs.dtype if getattr(td, "probs", None) is not None else probs.dtype
            output = reduce_scatter_to_sequence_parallel_region(
                output.to(probs_dtype),
                group=td.tp_group,
                input_split_sizes=input_split_sizes,
            ).to(output.dtype)

        return output, None

    return orig_fn(moe_layer, hidden_states, probs)


def maybe_install_b300_m03_hook(*, force: bool = False) -> bool:
    """Install opt-in `MILES_MOE_B300_M03=1` hook onto `MoELayer.routed_experts_compute`.

    Idempotent and zero-Megatron-diff. Returns True if installed (or already installed).
    """
    if not force and os.environ.get("MILES_MOE_B300_M03", "0") != "1":
        return False

    from megatron.core.transformer.moe.moe_layer import MoELayer

    if getattr(MoELayer.routed_experts_compute, "_miles_b300_m03_wrapped", False):
        return True

    orig_fn = MoELayer.routed_experts_compute

    def _m03_routed_experts_compute(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        return run_m03_routed_experts_compute(self, hidden_states, probs, orig_fn)

    _m03_routed_experts_compute._miles_b300_m03_wrapped = True
    _m03_routed_experts_compute._miles_b300_m03_orig = orig_fn
    MoELayer.routed_experts_compute = _m03_routed_experts_compute
    return True
