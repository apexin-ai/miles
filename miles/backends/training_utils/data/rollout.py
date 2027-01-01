import os
import logging
import threading
from argparse import Namespace
from collections.abc import Callable, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from miles.backends.training_utils.data.context_parallel import slice_log_prob_with_cp, slice_with_cp
from miles.backends.training_utils.data.multimodal import expand_multimodal_rollout_data_in_place
from miles.backends.training_utils.data.selective_cp import (
    SelectiveCPConfig,
    compute_dynamic_bshd_seqlen,
    is_dynamic_bshd_seqlen_enabled,
    is_selective_cp_enabled,
    is_varlen_sort_mb_enabled,
    plan_selective_cp_step,
)
from miles.backends.training_utils.parallel import get_parallel_state
from miles.platforms import current_platform
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.data import get_minimum_num_micro_batch_size, process_rollout_data
from miles.utils.dp_schedule import (
    TrainParallelConfig,
    _first_fit_decreasing_pack_with_image_cap,
    resolve_short_step_pack_cap_from_total,
)
from miles.utils.ft_utils.process_group_utils import GeneralPGUtil
from miles.utils.object_store import ObjectStoreGetResult
from miles.utils.ray_utils import Box
from miles.utils.seqlen_balancing import expand_bins_by_splitting, get_seqlen_balanced_partitions
from miles.utils.types import RolloutBatch

logger = logging.getLogger(__name__)


def _rollout_logprob_dtype(args: Namespace) -> torch.dtype:
    if args.true_on_policy_mode:
        if args.backend.bf16:
            return torch.bfloat16
        if args.backend.fp16:
            return torch.float16
    return torch.float32


def get_rollout_data(
    args: Namespace,
    rollout_data_ref: Box,
    witness_info: WitnessInfo | None = None,
    *,
    train_parallel_config: TrainParallelConfig,
    output_store_read: Callable | None = None,
) -> tuple[RolloutBatch, ObjectStoreGetResult]:
    parallel_state = get_parallel_state()
    # Fetch data through ray on CPU, not sure if this will be performance bottleneck.
    # Both first pp stage and the last pp stage will receive the data.
    rollout_data, store_get_result = process_rollout_data(
        args,
        rollout_data_ref,
        dp_rank=parallel_state.effective_dp.rank,
        train_parallel_config=train_parallel_config,
        witness_info=witness_info,
        output_store_read=output_store_read,
    )
    # move tokens to the device in advance
    if os.environ.get("MILES_DSV41_FAST_ROLLOUT_H2D", "0") == "1":
        from miles.backends.training_utils.data.async_prefetch import fast_move_list_to_device

        _dev = current_platform.current_device()
        rollout_data["tokens"] = fast_move_list_to_device(rollout_data["tokens"], dtype=torch.long, device=_dev)
        rollout_data["loss_masks"] = fast_move_list_to_device(rollout_data["loss_masks"], dtype=torch.int, device=_dev)
    else:
        rollout_data["tokens"] = [
            torch.tensor(t, dtype=torch.long, device=current_platform.current_device()) for t in rollout_data["tokens"]
        ]
        rollout_data["loss_masks"] = [
            torch.tensor(t, dtype=torch.int, device=current_platform.current_device()) for t in rollout_data["loss_masks"]
        ]
    if "rollout_mask_sums" in rollout_data:
        rollout_data["rollout_mask_sums"] = torch.tensor(
            rollout_data["rollout_mask_sums"], dtype=torch.float32, device=current_platform.current_device()
        )
    if args.enable_witness:
        seq_witness_ids = rollout_data.pop("seq_witness_ids")
        rollout_data["witness_ids"] = [
            torch.full((len(t),), fill_value=sid, dtype=torch.long, device=current_platform.current_device())
            for t, sid in zip(rollout_data["tokens"], seq_witness_ids, strict=True)
        ]

    if "multimodal_train_inputs" in rollout_data:
        # Move multimodal training tensors to the device in advance
        rollout_data["multimodal_train_inputs"] = [
            (
                {key: tensor.to(device=current_platform.current_device()) for key, tensor in mm_dict.items()}
                if mm_dict is not None
                else None
            )
            for mm_dict in rollout_data["multimodal_train_inputs"]
        ]

    if args.qkv_format == "bshd":
        from miles.backends.training_utils.data.dsv41_doc_packing import is_doc_packing_enabled

        max_compress_ratio = max(args.backend.compress_ratios) if args.backend.compress_ratios else 0
        rollout_data["max_compress_ratio"] = max_compress_ratio

        # When per-sample dynamic BSHD seqlen is enabled with micro_batch_size=1 (no multi-doc packing
        # and no dynamic multi-sample microbatching), compute per-sample `max_seq_lens[i]` upfront so
        # `rollout_log_probs` / `advantages` CP slicing matches `get_batch` and `fill_replay_data`
        # bit-for-bit under `CP > 1`.
        per_sample_dyn_bshd = (
            is_dynamic_bshd_seqlen_enabled()
            and not is_doc_packing_enabled()
            and not getattr(args, "use_dynamic_batch_size", False)
            and getattr(args, "micro_batch_size", 1) == 1
        )
        if per_sample_dyn_bshd:
            dyn_lens = [
                compute_dynamic_bshd_seqlen(
                    int(tl),
                    cp_size=parallel_state.cp.size,
                    tp_size=parallel_state.tp.size,
                    pad_multiplier=args.data_pad_size_multiplier,
                    max_compress_ratio=max_compress_ratio,
                    allgather_cp=args.allgather_cp,
                )
                for tl in rollout_data["total_lengths"]
            ]
            # If rollout-side DP scheduling packed >1 short samples into a microbatch,
            # align each sample's max_seq_len to its microbatch max so rollout_log_probs
            # CP slicing matches get_batch() bit-for-bit under CP > 1.
            if "micro_batch_indices" in rollout_data:
                for mb in rollout_data["micro_batch_indices"]:
                    if len(mb) > 1:
                        mb_max = max(dyn_lens[idx] for idx in mb)
                        for idx in mb:
                            dyn_lens[idx] = mb_max
            rollout_data["max_seq_lens"] = dyn_lens
        else:
            # TODO: micro-batch wise dynamic, possibly move to @data.py:get_data_iterator
            max_seq_len = max(rollout_data["total_lengths"])

            # pad to reduce memory fragmentation and maybe make the computation faster
            pad_size = parallel_state.tp.size * args.data_pad_size_multiplier
            if max_compress_ratio:
                local_seqlen_multiple = max_compress_ratio * (2 if parallel_state.cp.size > 1 else 1)
                pad_size = max(pad_size, local_seqlen_multiple * parallel_state.cp.size)
            max_seq_len = (max_seq_len + pad_size - 1) // pad_size * pad_size

            rollout_data["max_seq_lens"] = [max_seq_len] * len(rollout_data["tokens"])

    # Full-response SGLang OPD fields share rollout CP slicing but retain float32 precision.
    _fast_h2d = os.environ.get("MILES_DSV41_FAST_ROLLOUT_H2D", "0") == "1"
    for key in ("rollout_log_probs", "teacher_log_probs", "opd_reverse_kl"):
        if key in rollout_data:
            dtype = _rollout_logprob_dtype(args) if key == "rollout_log_probs" else torch.float32
            sliced_vals = [
                slice_log_prob_with_cp(
                    value,
                    total_length,
                    response_length,
                    args.qkv_format,
                    rollout_data["max_seq_lens"][i] if args.qkv_format == "bshd" else None,
                )
                for i, (value, total_length, response_length) in enumerate(
                    zip(
                        rollout_data[key],
                        rollout_data["total_lengths"],
                        rollout_data["response_lengths"],
                        strict=False,
                    )
                )
            ]
            if _fast_h2d and dtype == torch.float32:
                from miles.backends.training_utils.data.async_prefetch import fast_move_list_to_device

                rollout_data[key] = fast_move_list_to_device(
                    sliced_vals, dtype=dtype, device=current_platform.current_device()
                )
            else:
                rollout_data[key] = [
                    torch.as_tensor(v, device=current_platform.current_device(), dtype=dtype)
                    for v in sliced_vals
                ]
    if "rollout_routed_experts" in rollout_data:
        rollout_data["rollout_routed_experts"] = [torch.from_numpy(r) for r in rollout_data["rollout_routed_experts"]]
    if "rollout_indexer_topk" in rollout_data:
        rollout_data["rollout_indexer_topk"] = [torch.from_numpy(r) for r in rollout_data["rollout_indexer_topk"]]
    return rollout_data, store_get_result


def _prepare_loss_masks(
    loss_masks: Sequence[torch.Tensor],
    total_lengths: Sequence[int],
    response_lengths: Sequence[int],
    *,
    qkv_format: str,
    max_seqlen: int,
    pad: int,
    allgather_cp: bool,
) -> torch.Tensor:
    """Expand response masks to input-token alignment, then pack/slice them like ``tokens``.

    Contract: ``mask[i]`` is 1 iff ``tokens[i]`` is a supervised response token.
    Whoever derives labels owns the prediction shift. Megatron does so when
    ``labels=None``: it rolls ``input_ids`` and this mask together to build the
    MTP labels, and it does not read the mask at all when MTP is off. The
    alignment is fixed before CP slicing because a local roll in Miles would
    have no halo exchange across shard or packed-sequence boundaries.
    """
    parallel_state = get_parallel_state()
    cp_size = parallel_state.cp.size
    cp_rank = parallel_state.cp.rank
    aligned_masks = []
    for loss_mask, total_length, response_length in zip(loss_masks, total_lengths, response_lengths, strict=True):
        prompt_length = total_length - response_length
        loss_mask = F.pad(loss_mask, (prompt_length, 0), value=0)
        if not allgather_cp:
            loss_mask = slice_with_cp(loss_mask, 0, qkv_format, max_seqlen)
        aligned_masks.append(loss_mask)

    if qkv_format == "bshd":
        if allgather_cp:
            local_len = max_seqlen // cp_size
            start = cp_rank * local_len
            aligned_masks = [
                F.pad(mask, (0, max_seqlen - mask.size(0)), value=0)[start : start + local_len]
                for mask in aligned_masks
            ]
        return torch.stack(aligned_masks)

    loss_mask = F.pad(torch.cat(aligned_masks), (0, pad), value=0)
    if allgather_cp:
        loss_mask = loss_mask.chunk(cp_size, dim=0)[cp_rank]
    return loss_mask.unsqueeze(0)


def _to_device_non_blocking(host_tensor, device):
    """A small host tensor on ``device`` without waiting for the device (pinned buffer, kept alive by the
    caching host allocator until the copy has run); the same values as torch.tensor(..., device=device)."""
    device = torch.device(device)
    if device.type != "cuda":
        return host_tensor.to(device)
    return host_tensor.pin_memory().to(device, non_blocking=True)


def get_batch(
    data_iterator: "DataIterator",
    keys: Sequence[str],
    pad_multiplier: int = 128,
    qkv_format: str = "thd",
    get_position_ids: bool = False,
    allgather_cp: bool = False,
) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
    """
    Generate a CP-ready micro-batch with packed sequence parameters.

    Steps:
    - Fetch raw fields via iterator.
    - Save original token tensors under "unconcat_tokens".
    - Slice tokens into two batches for Context Parallelism (CP), concatenate, and pad to a configurable multiple.
    - Build cu_seqlens and `PackedSeqParams` with T-H-D layout (T: sequence length, H: attention heads, D: head dimension).

    Args:
        data_iterator: Iterator providing micro-batch data.
        keys: List of keys to fetch from the iterator.
        pad_multiplier: Multiplier for padding size calculation (default: 128).

    Returns a dict including:
    - "tokens": torch.LongTensor of shape [1, T_padded] on the current CUDA device
    - "unconcat_tokens": list[torch.LongTensor] for the micro-batch before CP slicing/concat
    - "packed_seq_params": PackedSeqParams with T-H-D settings (cu_seqlens on CUDA, dtype=int)
    - "input_loss_masks": same shape as "tokens"; 1 where the token is a supervised response token.
      Consumers that derive labels (Megatron with labels=None) shift it themselves.
    Plus any other requested keys forwarded from the iterator.
    """

    parallel_state = get_parallel_state()

    assert "tokens" in keys
    # get_batch consumes adapter_slots itself (per-adapter token counts below);
    # fetch it here so callers don't have to know. None for non-multi-LoRA runs.
    if "adapter_slots" not in keys:
        keys = [*keys, "adapter_slots"]

    selective_mbs = data_iterator.rollout_data.get("selective_cp_microbatches")
    sel_mb = selective_mbs[data_iterator.offset] if selective_mbs is not None else None
    max_compress_ratio = int(data_iterator.rollout_data.get("max_compress_ratio", 2) or 0)

    if sel_mb is not None and sel_mb.is_padding:
        # Advance iterator past empty padding slot and synthesize a minimal valid zero-loss dummy microbatch
        # so EP/PP/DDP stay in lockstep while contributing exactly 0 loss, 0 grad, and 0 tokens.
        data_iterator.offset += 1
        cp_size = parallel_state.cp.size
        dev = current_platform.current_device()
        dummy_global_len = compute_dynamic_bshd_seqlen(
            128 * cp_size,
            cp_size=cp_size,
            tp_size=parallel_state.tp.size,
            pad_multiplier=pad_multiplier,
            max_compress_ratio=max_compress_ratio,
            allgather_cp=allgather_cp,
        )
        local_len = dummy_global_len // cp_size
        dummy_full = torch.ones((dummy_global_len,), dtype=torch.long, device=dev)
        dummy_local = torch.ones((1, local_len), dtype=torch.long, device=dev)
        dummy_batch: dict[str, object] = {k: None for k in keys}
        dummy_batch["tokens"] = dummy_local
        dummy_batch["unconcat_tokens"] = [dummy_full]
        dummy_batch["total_lengths"] = [dummy_global_len]
        dummy_batch["response_lengths"] = [1]
        dummy_batch["loss_masks"] = [torch.zeros((1,), dtype=torch.int, device=dev)]
        dummy_batch["input_loss_masks"] = torch.zeros((1, local_len), dtype=torch.int, device=dev)
        dummy_batch["max_seq_lens"] = [dummy_global_len]
        dummy_batch["multimodal_train_inputs"] = None
        dummy_batch["selective_cp_microbatch"] = sel_mb
        dummy_batch["selective_cp_base_cp_size"] = data_iterator.rollout_data.get(
            "selective_cp_base_cp_size", cp_size
        )
        if qkv_format == "thd":
            cu_host = (0, dummy_global_len)
            dummy_batch["sample_count"] = 1
            dummy_batch["cu_seqlens"] = torch.tensor(cu_host, dtype=torch.int, device=dev)
            dummy_batch["cu_seqlens_host"] = cu_host
            dummy_batch["max_seqlen"] = dummy_global_len
        if "dynamic_global_batch_size" in data_iterator.rollout_data:
            dummy_batch["dynamic_global_batch_size"] = data_iterator.rollout_data["dynamic_global_batch_size"]
        return dummy_batch

    batch = data_iterator.get_next(keys)
    if sel_mb is not None:
        batch["selective_cp_microbatch"] = sel_mb
        batch["selective_cp_base_cp_size"] = data_iterator.rollout_data.get(
            "selective_cp_base_cp_size", parallel_state.cp.size
        )

    if "dynamic_global_batch_size" in data_iterator.rollout_data:
        batch["dynamic_global_batch_size"] = data_iterator.rollout_data["dynamic_global_batch_size"]

    for unit_key in ("loss_fn", "loss_fn_config"):
        if unit_key in data_iterator.rollout_data:
            batch[unit_key] = data_iterator.rollout_data[unit_key]

    # No-op safety net if batches reach get_batch without rollout-level preprocessing.
    expand_multimodal_rollout_data_in_place(batch, qkv_format=qkv_format)

    tokens = batch["tokens"]
    # use 0 as the pad token id should be fine?
    pad_token_id = 0
    pad_size = parallel_state.tp.size * pad_multiplier
    pad = 0

    # for cp, we need all tokens to calculate logprob
    batch["unconcat_tokens"] = tokens

    cp_size = parallel_state.cp.size

    if qkv_format == "bshd":
        from miles.backends.training_utils.data.dsv41_doc_packing import (
            PACKED_BSHD_PER_TOKEN_RL_KEYS,
            build_packed_sample_inv_denominators,
            build_packed_sample_mean_weights,
            finalize_packed_bshd_rl_batch,
            get_doc_packing_align,
            is_doc_packing_enabled,
            pack_bshd_batch_documents,
        )

        doc_pack_enabled = is_doc_packing_enabled()
        orig_total_lengths = list(batch["total_lengths"]) if batch.get("total_lengths") is not None else None
        orig_response_lengths = list(batch["response_lengths"]) if batch.get("response_lengths") is not None else None
        orig_max_seq_lens = list(batch["max_seq_lens"]) if batch.get("max_seq_lens") is not None else None
        was_doc_packed = False
        cu_list: list[int] | None = None

        if len(tokens) > 1 and doc_pack_enabled:
            # Tier-2A Leakage-Free Multi-Document Packing into ONE B=1 BSHD sequence:
            # Each doc is right-padded to `doc_align` (multiple of `compress_ratio=2` and
            # `candidate_block_size=8` by default) so Compressor pairs and Indexer blocks never
            # straddle doc boundaries, and `loss_masks` zeroes boundary/pad targets so standard
            # `sft_loss` / `policy_loss` / `chunked_lm_head` / CP slicing are 100% bit-exact!
            doc_align = get_doc_packing_align(max(2, max_compress_ratio))
            orig_loss_masks = batch["loss_masks"]
            orig_rollout_mask_sums = batch.get("rollout_mask_sums", None)
            packed_toks, packed_resp_mask, cu_list, _real_lens = pack_bshd_batch_documents(
                tokens,
                orig_loss_masks,
                orig_total_lengths,
                orig_response_lengths,
                doc_align=doc_align,
                pad_token_id=pad_token_id,
            )
            packed_sample_weights = build_packed_sample_mean_weights(
                orig_loss_masks,
                orig_total_lengths,
                orig_response_lengths,
                cu_list,
                _real_lens,
                int(packed_toks.size(0)),
                denominators=orig_rollout_mask_sums,
            )
            packed_doc_inv_denominators = build_packed_sample_inv_denominators(
                orig_loss_masks,
                orig_total_lengths,
                orig_response_lengths,
                cu_list,
                _real_lens,
                int(packed_toks.size(0)),
                denominators=orig_rollout_mask_sums,
            )
            tokens = [packed_toks]
            batch["unconcat_tokens"] = [packed_toks]
            batch["total_lengths"] = [int(packed_toks.size(0))]
            batch["response_lengths"] = [int(packed_resp_mask.size(0))]
            batch["loss_masks"] = [packed_resp_mask]
            batch["packed_sample_weights"] = [packed_sample_weights]
            batch["packed_doc_inv_denominators"] = [packed_doc_inv_denominators]
            batch["packed_doc_cu_seqlens"] = tuple(cu_list)
            # Per-document rollout denominators are already baked into `packed_sample_weights`
            # and `packed_doc_inv_denominators`; clear the length-D list so downstream reducers
            # never mismatch against the packed length-1 tensor list.
            if orig_rollout_mask_sums is not None:
                batch["rollout_mask_sums"] = None
            batch["cu_seqlens"] = _to_device_non_blocking(
                torch.tensor(cu_list, dtype=torch.int32), packed_toks.device
            )
            batch["cu_seqlens_host"] = tuple(cu_list)
            batch["max_seqlen"] = max(
                e - s for s, e in zip(cu_list[:-1], cu_list[1:], strict=True)
            )
            batch["sample_count"] = len(cu_list) - 1
            was_doc_packed = True

        if is_dynamic_bshd_seqlen_enabled() or sel_mb is not None or batch.get("cu_seqlens") is not None:
            raw_max = max(t.size(0) for t in tokens)
            max_seqlen = compute_dynamic_bshd_seqlen(
                raw_max,
                cp_size=cp_size,
                tp_size=parallel_state.tp.size,
                pad_multiplier=pad_multiplier,
                max_compress_ratio=max_compress_ratio,
                allgather_cp=allgather_cp,
            )
            batch["max_seq_lens"] = [max_seqlen] * len(tokens)
        else:
            max_seqlen = batch["max_seq_lens"][0]
        assert max([t.size(0) for t in tokens]) <= max_seqlen

        if doc_pack_enabled and orig_total_lengths is not None and orig_response_lengths is not None:
            solo_msl_changed = (
                not was_doc_packed
                and len(orig_total_lengths) == 1
                and cp_size > 1
                and orig_max_seq_lens is not None
                and int(orig_max_seq_lens[0]) != int(max_seqlen)
            )
            if was_doc_packed or solo_msl_changed:
                repack_meta = {
                    "was_doc_packed": was_doc_packed,
                    "orig_total_lengths": orig_total_lengths,
                    "orig_response_lengths": orig_response_lengths,
                    "orig_max_seq_lens": orig_max_seq_lens,
                    "cu_seqlens": tuple(cu_list) if cu_list is not None else (0, int(orig_total_lengths[0])),
                    "packed_total_length": int(batch["total_lengths"][0]),
                    "packed_response_length": int(batch["response_lengths"][0]),
                    "packed_max_seqlen": int(max_seqlen),
                    "qkv_format": qkv_format,
                }
                batch["packed_doc_meta"] = repack_meta
                has_rl_per_token = any(
                    batch.get(k) is not None and len(batch[k]) > 0 for k in PACKED_BSHD_PER_TOKEN_RL_KEYS
                )
                if has_rl_per_token:
                    batch["_pending_packed_rl_repack"] = repack_meta
                    # Never run NCCL collectives from the async prefetch background thread;
                    # `loss_function` executes `finalize_packed_bshd_rl_batch` on the main thread.
                    if cp_size == 1 or threading.current_thread() is threading.main_thread():
                        finalize_packed_bshd_rl_batch(batch)

        if allgather_cp:
            assert batch.get("adapter_slots") is None, "allgather CP is currently not supported with multi-LoRA: "
            assert max_seqlen % cp_size == 0, f"max_seqlen {max_seqlen} not divisible by cp_size {cp_size}"
            local_len = max_seqlen // cp_size
            start = parallel_state.cp.rank * local_len
            tokens = [
                F.pad(t, (0, max_seqlen - t.size(0)), value=pad_token_id)[start : start + local_len] for t in tokens
            ]
        else:
            tokens = [slice_with_cp(t, pad_token_id, qkv_format, max_seqlen) for t in tokens]
        sample_token_lengths = [t.size(0) for t in tokens]
        tokens = torch.stack(tokens)

    elif qkv_format == "thd":
        cp_rank = parallel_state.cp.rank
        # cu_seqlens below may end with a pad segment; consumers that need the rows count them from here
        batch["sample_count"] = len(tokens)

        if allgather_cp:
            assert batch.get("adapter_slots") is None, "allgather CP is currently not supported with multi-LoRA: "
            # DSA mode: concatenate all sequences first, then slice once with CP.
            # We also pad the *global* concatenated stream to make per-rank batches equal.
            cu_seqlens_list: list[int] = [0]
            for t in tokens:
                cu_seqlens_list.append(cu_seqlens_list[-1] + t.size(0))

            tokens = torch.cat(tokens, dim=0)

            # Pad global stream so (1) divisible by cp_size (equal batches),
            # (2) divisible by pad_size (reduce fragmentation).
            global_pad_size = cp_size * pad_size
            pad = (global_pad_size - tokens.size(0) % global_pad_size) % global_pad_size
            if pad != 0:
                tokens = F.pad(tokens, (0, pad), value=pad_token_id)
                cu_seqlens_list.append(cu_seqlens_list[-1] + pad)

            cu_seqlens_host = tuple(cu_seqlens_list)
            cu_seqlens = torch.tensor(cu_seqlens_list, dtype=torch.int, device=current_platform.current_device())
            tokens = tokens.chunk(cp_size, dim=0)[cp_rank]
        else:
            tokens = [slice_with_cp(t, pad_token_id, qkv_format) for t in tokens]
            sample_token_lengths = [t.size(0) for t in tokens]

            cu_seqlens = [0]
            for t in tokens:
                cu_seqlens.append(cu_seqlens[-1] + t.size(0))

            tokens = torch.cat(tokens)

            # Always pad to reduce memory fragmentation and maybe make the computation faster
            pad = (pad_size - tokens.size(0) % pad_size) % pad_size
            if pad != 0:
                tokens = F.pad(tokens, (0, pad), value=pad_token_id)
                cu_seqlens.append(cu_seqlens[-1] + pad)

            # thd requires the cu_seqlens to be of the origin length
            cu_seqlens_host = tuple(boundary * cp_size for boundary in cu_seqlens)
            # pinned + non-blocking: a pageable copy would wait for the previous microbatch's backward
            cu_seqlens = (
                _to_device_non_blocking(torch.tensor(cu_seqlens, dtype=torch.int), current_platform.current_device())
                * cp_size
            )

        # from the host copy: reading the device tensor back would wait for the previous microbatch's backward
        max_seqlen = max(end - start for start, end in zip(cu_seqlens_host[:-1], cu_seqlens_host[1:], strict=True))

        tokens = tokens.unsqueeze(0)

        batch["cu_seqlens"] = cu_seqlens
        # the same boundaries on the host, for consumers that must not sync the device to read them
        batch["cu_seqlens_host"] = cu_seqlens_host
        batch["max_seqlen"] = max_seqlen
    else:
        raise ValueError(f"Unsupported qkv_format: {qkv_format}")

    # Final fail-closed padded sequence-length guard before Megatron Actor forward/backward.
    max_train_seq_len = data_iterator.rollout_data.get("max_train_seq_len")
    if max_train_seq_len is not None:
        padded_global_len = int(tokens.size(-1)) * cp_size
        if padded_global_len > int(max_train_seq_len):
            raise ValueError(
                f"Final padded microbatch sequence length ({padded_global_len}) exceeds "
                f"--max-train-seq-len={int(max_train_seq_len)} (local={int(tokens.size(-1))}, cp={cp_size})"
            )

    # Multi-LoRA: compute per-adapter token counts from post-CP per-sample lengths.
    # NOTE: allgather CP is currently not supported
    adapter_slots = batch.get("adapter_slots")
    if adapter_slots is not None:
        assert all(
            adapter_slots[i] <= adapter_slots[i + 1] for i in range(len(adapter_slots) - 1)
        ), f"adapter_slots not sorted in micro-batch: {adapter_slots}"
        n_adapters = data_iterator.rollout_data["n_adapters"]
        total_tokens = tokens.numel()
        counts = torch.zeros(n_adapters, dtype=torch.int32, device=current_platform.current_device())
        for slot, length in zip(adapter_slots, sample_token_lengths, strict=True):
            counts[slot] += length
        counts[adapter_slots[-1]] += total_tokens - counts.sum().item()
        batch["adapter_token_counts"] = counts

    batch["tokens"] = tokens

    def _compute_transform_like_token_ids(ids_list: list):
        assert not allgather_cp, "allgather CP is not supported for FSDP"
        if qkv_format == "bshd":
            ids = [slice_with_cp(p, 0, qkv_format, max_seqlen) for p in ids_list]
            ids = torch.stack(ids)
        elif qkv_format == "thd":
            ids = [slice_with_cp(p, 0, qkv_format) for p in ids_list]
            ids = torch.cat(ids)
            if pad != 0:
                ids = F.pad(ids, (0, pad), value=0)
            ids = ids.unsqueeze(0)
        else:
            raise NotImplementedError
        return ids

    if get_position_ids:
        position_ids_list = []
        for t in batch["unconcat_tokens"]:
            seq_len = t.size(0)
            pos_ids = torch.arange(seq_len, device=t.device, dtype=torch.long)
            position_ids_list.append(pos_ids)

        batch["position_ids"] = _compute_transform_like_token_ids(position_ids_list)

    if (witness_ids := batch.get("witness_ids")) is not None:
        batch["witness_ids"] = _compute_transform_like_token_ids(witness_ids)

    input_loss_masks = _prepare_loss_masks(
        batch["loss_masks"],
        batch["total_lengths"],
        batch["response_lengths"],
        qkv_format=qkv_format,
        max_seqlen=max_seqlen,
        pad=pad,
        allgather_cp=allgather_cp,
    )
    assert (
        input_loss_masks.shape == tokens.shape
    ), f"input_loss_masks.shape: {input_loss_masks.shape}, tokens.shape: {tokens.shape}"
    batch["input_loss_masks"] = input_loss_masks

    # Process multimodal training tensors if present
    multimodal_train_inputs = batch.get("multimodal_train_inputs", None)
    if multimodal_train_inputs is not None:
        sample_offsets = [0]
        for t in batch["unconcat_tokens"]:
            sample_offsets.append(sample_offsets[-1] + t.size(0))
        multimodal_data = {}  # key -> concatenated tensor
        multimodal_num_items = {}  # key -> list of item counts per sequence
        for i, mm_input_dict in enumerate(multimodal_train_inputs):
            if mm_input_dict is not None:
                for key, mm_tensor in mm_input_dict.items():
                    if key.endswith("_positions"):
                        mm_tensor = mm_tensor + sample_offsets[i]
                    if key not in multimodal_data:
                        multimodal_data[key] = mm_tensor
                        multimodal_num_items[key] = [mm_tensor.size(0)]
                    else:
                        multimodal_data[key] = torch.cat([multimodal_data[key], mm_tensor], dim=0)
                        multimodal_num_items[key].append(mm_tensor.size(0))
        batch["multimodal_train_inputs"] = multimodal_data
        batch["multimodal_num_items"] = multimodal_num_items

    return batch


class DataIterator:
    """Micro-batch iterator over rollout dicts.

    Supports either fixed contiguous micro-batches or an explicit per-step
    index schedule (for dynamic batch sizing / sequence-length balancing).
    """

    def __init__(
        self,
        rollout_data: RolloutBatch,
        micro_batch_size: int | None = None,
        micro_batch_indices: list[list[int]] | None = None,
    ) -> None:
        """Initialize an iterator over `rollout_data`.

        Args:
            rollout_data: Dict of per-sample fields for the local step.
            micro_batch_size: Fixed contiguous slice size when not using dynamic scheduling.
            micro_batch_indices: Explicit indices per micro-batch when using dynamic balancing.
                Must be mutually exclusive with `micro_batch_size`.
        """
        self.rollout_data = rollout_data
        self.micro_batch_size = micro_batch_size
        self.micro_batch_indices = micro_batch_indices
        assert micro_batch_size is None or micro_batch_indices is None
        self.offset = 0

    def get_next(self, keys: Sequence[str]) -> dict[str, list[object] | None]:
        """Return the next micro-batch for the requested keys.

        - If `micro_batch_indices` is provided, selects rows according to the current
          index list for each requested key.
        - Otherwise, slices a contiguous adapter batch of size `micro_batch_size` starting
          at the current offset.

        Returns a dict mapping each key to a list subset (or None if absent).
        """
        batch = {}
        for key in keys:
            vals = self.rollout_data.get(key, None)
            if vals is None:
                batch[key] = None
            else:
                if self.micro_batch_indices is not None:
                    indices = self.micro_batch_indices[self.offset]
                    batch[key] = [vals[i] for i in indices]
                else:
                    assert self.offset + self.micro_batch_size <= len(
                        vals
                    ), f"offset: {self.offset}, micro_batch_size: {self.micro_batch_size}, len(vals): {len(vals)}"
                    batch[key] = vals[self.offset : self.offset + self.micro_batch_size]

        if self.micro_batch_indices is not None:
            self.offset += 1
        else:
            self.offset += self.micro_batch_size
        return batch

    def __iter__(self) -> "DataIterator":
        return self

    def __next__(self) -> dict[str, list[object] | None]:
        # [dsf] FullCudaGraphWrapper prefetches with next(iterator); miles only had get_next(keys),
        # which needs the caller to know the keys. Reuse the keys of the first call.
        if self.micro_batch_indices is not None:
            if self.offset >= len(self.micro_batch_indices):
                raise StopIteration
        else:
            step = self.micro_batch_size or 1
            if self.offset + step > self._cg_sample_len():
                raise StopIteration
        # key validity depends on this microbatch's sample indices, so it is recomputed per call
        return self._cg_next_full()

    def _cg_sample_len(self) -> int:
        lens = [len(v) for v in self.rollout_data.values() if isinstance(v, (list, tuple))]
        return max(lens) if lens else 0

    def _cg_len(self) -> int:
        if self.micro_batch_indices is not None:
            return len(self.micro_batch_indices)
        size = self.micro_batch_size or 1
        return self._cg_sample_len() // size

    def _cg_next_full(self) -> dict[str, list[object] | None]:
        # only per-sample fields: rollout_data also holds scalars/schedules (num_rollouts,
        # dynamic_global_batch_size) that cannot be indexed with a sample index
        idx = None
        if self.micro_batch_indices is not None and self.offset < len(self.micro_batch_indices):
            idx = self.micro_batch_indices[self.offset]
        hi = (max(idx) + 1) if idx else None
        keys = [
            k
            for k, v in self.rollout_data.items()
            if isinstance(v, list) and (hi is None or len(v) >= hi)
        ]
        self._cg_keys = keys
        return self.get_next(keys)

    def reset(self) -> "DataIterator":
        """Reset internal offset to the start and return self."""
        self.offset = 0
        return self


def get_num_rollouts(args: Namespace, rollout_data: RolloutBatch, num_steps: int) -> list[int]:
    """Per-step rollout counts (total across DP); one entry per training step."""
    if "num_rollouts" in rollout_data:
        return rollout_data["num_rollouts"]
    return [rollout_data.get("dynamic_global_batch_size", args.backend.global_batch_size)] * num_steps


def _extract_multimodal_image_counts(rollout_data: RolloutBatch, num_samples: int) -> list[int]:
    """Extract per-sample visual item counts from ``multimodal_train_inputs`` for W2-PACK-01 image-capped packing."""
    mm = rollout_data.get("multimodal_train_inputs")
    if not isinstance(mm, (list, tuple)) or len(mm) != num_samples:
        return [0] * num_samples

    def _grid_count(val) -> int:
        if val is None:
            return 0
        if hasattr(val, "shape") and len(val.shape) >= 1:
            return int(val.shape[0])
        if isinstance(val, (list, tuple)):
            return len(val)
        return 1

    counts: list[int] = []
    for item in mm:
        if not isinstance(item, dict):
            counts.append(0)
            continue
        cnt = (
            _grid_count(item.get("image_grid_thw"))
            + _grid_count(item.get("video_grid_thw"))
            + _grid_count(item.get("grid_thws"))
        )
        if cnt == 0 and item.get("pixel_values") is not None:
            cnt = 1
        counts.append(cnt)
    return counts


def get_data_iterator(
    args: Namespace,
    model: torch.nn.Module | Sequence[torch.nn.Module],
    rollout_data: RolloutBatch,
) -> tuple[list[DataIterator], list[int]]:
    """
    Create iterators and a micro-batch schedule for a rollout step.

    - If `use_dynamic_batch_size` is False, splits into fixed-size contiguous
      micro-batches of `micro_batch_size`.
    - If True, computes the number of micro-batches per local step based on
      `max_tokens_per_gpu` and per-sample lengths, all-reduces to a DP-wide
      maximum, optionally enforces divisibility for Virtual Pipeline Parallelism (VPP), and builds a balanced
      index schedule to equalize token counts across micro-batches.

    Returns `(data_iterators, num_microbatches)` where:
    - `data_iterators`: list of `DataIterator`, one per VPP stage (size 1 if VPP disabled)
    - `num_microbatches`: list[int], one per local step in the rollout (length = steps)
    """
    expand_multimodal_rollout_data_in_place(rollout_data, qkv_format=args.qkv_format)

    parallel_state = get_parallel_state()

    if (
        "micro_batch_indices" in rollout_data
        and not is_selective_cp_enabled()
    ):
        assert args.use_dynamic_global_batch_size == ("dynamic_global_batch_size" in rollout_data)
        micro_batch_indices = rollout_data["micro_batch_indices"]
        num_microbatches = rollout_data["num_microbatches"]
        if (
            is_varlen_sort_mb_enabled()
            or os.environ.get("MILES_DSV41_WAVE_ORDER", "").strip() != ""
        ) and "adapter_slots" not in rollout_data:
            # Reorder microbatches *within* each precomputed step slice so
            # len(num_microbatches) stays aligned with rollout_data["num_rollouts"]
            # even when multi-turn splitting produces num_local_samples > global_batch_size.
            from miles.backends.training_utils.data.varlen_wave20 import get_wave_order_mode, reorder_waves

            total_lengths = rollout_data["total_lengths"]
            wave_mode = get_wave_order_mode()
            pp_size = getattr(getattr(args, "backend", None), "pipeline_model_parallel_size", None)
            reordered: list[list[int]] = []
            offset = 0
            for step_mbs in num_microbatches:
                step_slice = micro_batch_indices[offset : offset + step_mbs]
                offset += step_mbs
                if wave_mode != "none":
                    step_ordered = reorder_waves(
                        step_slice,
                        key=lambda mb: sum(total_lengths[idx] for idx in mb),
                        mode=wave_mode,
                        pp_size=pp_size,
                    )
                else:
                    step_ordered = sorted(
                        step_slice,
                        key=lambda mb: (-sum(total_lengths[idx] for idx in mb), mb[0] if mb else 0),
                    )
                reordered.extend(step_ordered)
            micro_batch_indices = reordered
        data_iterator = [
            DataIterator(rollout_data, micro_batch_indices=micro_batch_indices) for _ in range(parallel_state.vpp_size)
        ]
        return data_iterator, num_microbatches

    dp_size = parallel_state.effective_dp.size
    dp_group = parallel_state.effective_dp.group
    vpp_size = parallel_state.vpp_size
    microbatch_group_size_per_vp_stage = parallel_state.microbatch_group_size_per_vp_stage

    cp_size = parallel_state.cp.size

    num_local_samples = len(rollout_data["total_lengths"])
    assert args.use_dynamic_global_batch_size == ("dynamic_global_batch_size" in rollout_data)
    global_batch_size = rollout_data.get("dynamic_global_batch_size", args.backend.global_batch_size)
    assert (
        global_batch_size % dp_size == 0
    ), f"global_batch_size ({global_batch_size}) must be divisible by dp_size ({dp_size}) for the training-side schedule"
    num_local_gbs = global_batch_size // dp_size
    num_steps_per_rollout = num_local_samples // num_local_gbs

    if global_batch_size != args.backend.global_batch_size:
        logger.info(
            f"Using dynamic global_batch_size={global_batch_size} (original={args.backend.global_batch_size}), "
            f"num_local_samples={num_local_samples}, num_steps_per_rollout={num_steps_per_rollout}"
        )

    def _generate_data_iterator(rollout_data, micro_batch_size, micro_batch_indices=None):
        data_iterator = []
        for _ in range(vpp_size):
            data_iterator.append(DataIterator(rollout_data, micro_batch_size, micro_batch_indices))
        return data_iterator

    if not args.use_dynamic_batch_size:
        if "adapter_slots" in rollout_data and num_local_gbs % args.backend.micro_batch_size != 0:
            raise ValueError(
                "A multi-LoRA local batch must be divisible by --micro-batch-size; "
                f"got local_batch_size={num_local_gbs}, micro_batch_size={args.backend.micro_batch_size}. "
                "Use --use-dynamic-batch-size or choose compatible adapter batch shapes."
            )
        if (
            is_selective_cp_enabled()
            and cp_size > 1
            and getattr(args, "loss_type", None) == "sft_loss"
            and "adapter_slots" not in rollout_data
        ):
            max_tok_gpu = int(
                getattr(args, "max_tokens_per_gpu", None) or (args.backend.seq_length // cp_size)
            )
            scp_cfg = SelectiveCPConfig.from_env(
                base_cp_size=cp_size,
                max_tokens_per_gpu=max_tok_gpu,
                pad_multiple=parallel_state.tp.size * args.data_pad_size_multiplier,
                qkv_format=args.qkv_format,
            )
            vpp_wave_mult = (
                int(microbatch_group_size_per_vp_stage or parallel_state.pp.size)
                if (vpp_size is not None and vpp_size > 1)
                else 1
            )
            micro_batch_indices = []
            selective_mbs = []
            schedules_by_offset = {}
            num_microbatches = []
            for step_i in range(num_steps_per_rollout):
                start, end = step_i * num_local_gbs, (step_i + 1) * num_local_gbs
                step_lens = rollout_data["total_lengths"][start:end]
                sched = plan_selective_cp_step(
                    step_lens,
                    scp_cfg,
                    base_cp_rank=parallel_state.cp.rank,
                    dp_group=dp_group,
                    device=current_platform.current_device(),
                    min_waves_multiple=vpp_wave_mult,
                )
                schedules_by_offset[len(micro_batch_indices)] = sched
                num_microbatches.append(sched.num_microbatches)
                for mb in sched.local_microbatches:
                    micro_batch_indices.append([start + idx for idx in mb.sample_indices])
                    selective_mbs.append(mb)
                if parallel_state.is_metrics_rank and step_i == 0:
                    logger.info(f"[SELECTIVE-CP] step 0 schedule: {sched.summary()}")

            rollout_data["selective_cp_schedules_by_offset"] = schedules_by_offset
            rollout_data["selective_cp_microbatches"] = selective_mbs
            rollout_data["selective_cp_base_cp_size"] = cp_size
            rollout_data["selective_cp_required_sizes"] = scp_cfg.required_cp_sizes()
            data_iterator = _generate_data_iterator(rollout_data, None, micro_batch_indices)
        elif (
            (is_varlen_sort_mb_enabled() or os.environ.get("MILES_DSV41_WAVE_ORDER", "").strip() != "")
            and args.backend.micro_batch_size == 1
            and "adapter_slots" not in rollout_data
        ):
            # Group or reorder microbatches for PP>1 1F1B:
            # - `MILES_DSV41_WAVE_ORDER=anti_cluster` (Wave 30): shortest at both ends + max-min spacing of heavy waves
            # - `MILES_DSV41_WAVE_ORDER=pyramid` / `MILES_DSV41_PYRAMID_WAVE_ORDER=1` (Wave 20-B): shortest at both ends
            # - Default (`is_varlen_sort_mb_enabled`): descending length sort
            from miles.backends.training_utils.data.varlen_wave20 import get_wave_order_mode, reorder_waves

            wave_mode = get_wave_order_mode()
            pp_size = getattr(getattr(args, "backend", None), "pipeline_model_parallel_size", None)
            micro_batch_indices = []
            num_microbatches = []
            for step_i in range(num_steps_per_rollout):
                start, end = step_i * num_local_gbs, (step_i + 1) * num_local_gbs
                step_lens = rollout_data["total_lengths"][start:end]
                if wave_mode != "none":
                    ordered = reorder_waves(
                        range(start, end),
                        key=lambda idx: step_lens[idx - start],
                        mode=wave_mode,
                        pp_size=pp_size,
                    )
                else:
                    ordered = sorted(range(start, end), key=lambda idx: (-step_lens[idx - start], idx))
                micro_batch_indices.extend([[idx] for idx in ordered])
                num_microbatches.append(len(ordered))
            data_iterator = _generate_data_iterator(rollout_data, None, micro_batch_indices)
        else:
            num_microbatches = [num_local_gbs // args.backend.micro_batch_size for _ in range(num_steps_per_rollout)]
            data_iterator = _generate_data_iterator(rollout_data, args.backend.micro_batch_size)
    else:
        assert args.max_tokens_per_gpu is not None
        # calculate the number of mirobatches for each step
        samples = rollout_data["total_lengths"]
        assert len(samples) == num_local_samples
        base_cap = int(args.max_tokens_per_gpu)
        opt_in_short_cap = int(os.environ.get("MILES_SHORT_STEP_PACK_CAP", "0") or "0")
        max_imgs_per_bin = int(os.environ.get("MILES_SHORT_STEP_MAX_IMAGES_PER_BIN", "128") or "0")

        # R3 W2-PACK-01 (opt-in; default 0 = exact legacy behavior with zero extra collective).
        step_caps = [base_cap] * num_steps_per_rollout
        image_counts: list[int] | None = None
        if opt_in_short_cap > base_cap and num_steps_per_rollout > 0:
            step_toks = torch.tensor(
                [
                    sum(samples[i * num_local_gbs : (i + 1) * num_local_gbs])
                    for i in range(num_steps_per_rollout)
                ],
                dtype=torch.int64,
                device=current_platform.current_device(),
            )
            GeneralPGUtil.create(dp_group).all_reduce(step_toks, dp_group, op=dist.ReduceOp.SUM)
            step_caps = [
                resolve_short_step_pack_cap_from_total(base_cap, int(step_toks[i].item()), dp_size)
                for i in range(num_steps_per_rollout)
            ]
            if any(c > base_cap for c in step_caps):
                image_counts = _extract_multimodal_image_counts(rollout_data, num_local_samples)

        from miles.backends.training_utils.data.dsv41_doc_packing import (
            align_up,
            get_doc_packing_align,
            get_doc_packing_max_tokens,
            is_doc_packing_enabled,
        )
        from miles.utils.seqlen_balancing import first_fit_decreasing_pack, rebalance_packable_bins

        doc_pack_bshd = args.qkv_format == "bshd" and is_doc_packing_enabled()
        max_compress_ratio = int(rollout_data.get("max_compress_ratio", 2) or 0)
        doc_align = get_doc_packing_align(max(2, max_compress_ratio)) if doc_pack_bshd else 1
        doc_pack_cap = get_doc_packing_max_tokens() if doc_pack_bshd else 0

        num_microbatches = []
        cached_capped_bins: list[list[list[int]] | None] = [None] * num_steps_per_rollout
        for i in range(num_steps_per_rollout):
            start, end = i * num_local_gbs, (i + 1) * num_local_gbs
            step_lens = samples[start:end]
            pack_lens = [align_up(l, doc_align) for l in step_lens] if doc_pack_bshd else step_lens
            eff_cap = step_caps[i] * cp_size
            if doc_pack_bshd and 0 < doc_pack_cap < eff_cap:
                eff_cap = doc_pack_cap
            if step_caps[i] > base_cap and image_counts is not None:
                step_imgs = image_counts[start:end]
                bins = _first_fit_decreasing_pack_with_image_cap(
                    pack_lens, eff_cap, step_imgs, max_imgs_per_bin
                )
                cached_capped_bins[i] = bins
                num_microbatches.append(len(bins))
            elif doc_pack_bshd:
                bins = first_fit_decreasing_pack(pack_lens, eff_cap)
                cached_capped_bins[i] = bins
                num_microbatches.append(len(bins))
            else:
                num_microbatches.append(get_minimum_num_micro_batch_size(step_lens, base_cap * cp_size))

        num_microbatches = torch.tensor(num_microbatches, dtype=torch.int, device=current_platform.current_device())
        GeneralPGUtil.create(dp_group).all_reduce(num_microbatches, dp_group, op=dist.ReduceOp.MAX)

        if vpp_size > 1:
            # vpp requies the number of microbatches to be divisible by vpp_size
            num_microbatches = torch.clamp(
                num_microbatches // microbatch_group_size_per_vp_stage * microbatch_group_size_per_vp_stage,
                min=1,
            )

        num_microbatches = num_microbatches.tolist()

        # balance the each micro batch
        samples = rollout_data["total_lengths"]
        # balance the number of mirobatches across steps
        micro_batch_indices = []
        for i, num_mbs in enumerate(num_microbatches):
            start, end = i * num_local_gbs, (i + 1) * num_local_gbs
            step_lens = rollout_data["total_lengths"][start:end]
            pack_lens = [align_up(l, doc_align) for l in step_lens] if doc_pack_bshd else step_lens
            eff_cap = step_caps[i] * cp_size
            if doc_pack_bshd and 0 < doc_pack_cap < eff_cap:
                eff_cap = doc_pack_cap
            capped_bins = cached_capped_bins[i]
            if capped_bins is not None and len(capped_bins) <= num_mbs:
                partitions = [list(b) for b in capped_bins]
                if len(partitions) < num_mbs:
                    # Splitting preserves both <= eff_cap AND <= max_imgs_per_bin monotonically.
                    expand_bins_by_splitting(partitions, num_mbs, pack_lens)
                if doc_pack_bshd and image_counts is None and os.environ.get("MILES_BALANCED_FFD_PACK", "1") == "1":
                    partitions = rebalance_packable_bins(partitions, pack_lens, eff_cap)
                if len(partitions) != num_mbs:
                    partitions = get_seqlen_balanced_partitions(pack_lens, num_mbs, equal_size=False)
            else:
                partitions = get_seqlen_balanced_partitions(pack_lens, num_mbs, equal_size=False)
            for j in range(num_mbs):
                for k in range(len(partitions[j])):
                    partitions[j][k] += start
                # Multi-LoRA: microbatches must be contiguous-by-slot for the
                # grouped GEMM's per-adapter token-count math.
                if "adapter_slots" in rollout_data:
                    partitions[j].sort(key=lambda index: rollout_data["adapter_slots"][index])
            micro_batch_indices.extend(partitions)

        assert len(set(sum(micro_batch_indices, []))) == num_local_samples

        data_iterator = _generate_data_iterator(rollout_data, None, micro_batch_indices)

    return (
        data_iterator,
        num_microbatches,
    )
