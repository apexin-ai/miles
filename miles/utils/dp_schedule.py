"""Per-rollout DP/microbatch scheduling (pack first, distribute second), computed on the rollout side."""

from __future__ import annotations

import functools
import logging
from typing import NamedTuple

from miles.utils.args.runtime import RolloutConfig, TrainerConfig
from miles.utils.flops_utils import ModelFlops, loop_config_from_trainer_args, model_flops_from_hf_config
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.pydantic_utils import FrozenStrictBaseModel
from miles.utils.seqlen_balancing import (
    expand_bins_by_splitting,
    first_fit_decreasing_pack,
    get_lockstep_balanced_partitions,
    get_seqlen_balanced_partitions,
    rebalance_packable_bins,
)

logger = logging.getLogger(__name__)


class TrainParallelConfig(FrozenStrictBaseModel):
    dp_size: int
    cp_size: int
    vpp_size: int | None
    microbatch_group_size_per_vp_stage: int | None
    independent_dp: bool
    supports_precomputed_schedule: bool


class DPSchedule(NamedTuple):
    partitions: list[list[int]]  # (num_ranks, num_local_samples): global sample indices
    # (num_ranks, num_local_microbatches, num_samples_in_microbatch): indices into partitions[rank]
    micro_batch_indices: list[list[list[int]]]
    num_microbatches: list[int]  # (num_steps,): shared micro-batch counts for every rank
    num_rollouts: list[int]  # (num_steps,): distinct rollout counts


@functools.cache
def _model_flops(hf_checkpoint: str, loop_spec: tuple[int, int, int, int, int, int] | None = None) -> ModelFlops | None:
    hf_config = load_hf_config(hf_checkpoint)
    loop_cfg = None
    if loop_spec is not None:
        prelude, core, coda, num_iters, max_iters, rank = loop_spec
        loop_cfg = loop_config_from_trainer_args(
            type(
                "_LoopSpec",
                (),
                {
                    "loop_prelude_layers": prelude,
                    "loop_core_layers": core,
                    "loop_coda_layers": coda,
                    "loop_num_iters": num_iters,
                    "loop_max_iters": max_iters,
                    "loop_adapter_rank": rank,
                },
            )(),
            hf_config,
        )
    try:
        return model_flops_from_hf_config(hf_config, loop_config=loop_cfg)
    except Exception as e:
        logger.warning(f"--balance-by-flops balances by token count, the HF config could not be sized: {e!r}")
        return None


def _calculate_workloads(step_lengths: list[int], args: TrainerConfig | RolloutConfig) -> list[float]:
    prelude = int(getattr(args, "loop_prelude_layers", 0) or 0)
    core = int(getattr(args, "loop_core_layers", 0) or 0)
    coda = int(getattr(args, "loop_coda_layers", 0) or 0)
    loop_spec = (
        (
            prelude,
            core,
            coda,
            int(getattr(args, "loop_num_iters", 1) or 1),
            int(getattr(args, "loop_max_iters", 1) or 1),
            int(getattr(args, "loop_adapter_rank", 320) or 320),
        )
        if (prelude > 0 and core > 0 and coda > 0)
        else None
    )
    model_flops = _model_flops(args.hf_checkpoint, loop_spec)
    if model_flops is None:
        return list(step_lengths)
    return [model_flops.fwd_flops([sl]) for sl in step_lengths]



def resolve_short_step_pack_cap_from_total(base_cap: int, total_tokens: int, dp_size: int) -> int:
    """W2-PACK-01: Opt-in dynamic packing cap lift on short/medium steps (P1-W2-06 + R3 rollout.py shared).

    Env knobs:
      - ``MILES_SHORT_STEP_PACK_CAP`` (default 0 = disabled / opt-in; set e.g. 32768 to enable).
      - ``MILES_SHORT_STEP_MAX_STEP_TOKENS`` (default 0; if > 0, scale-invariant global step token ceiling).
      - ``MILES_SHORT_STEP_AVG_TOKENS_THRESHOLD`` (default 1000000 tokens/DP-rank when MAX_STEP_TOKENS == 0).
      - ``MILES_SHORT_STEP_MAX_IMAGES_PER_BIN`` (default 128; explicit per-bin ViT image count ceiling).
    """
    import os as _os

    short_cap = int(_os.environ.get("MILES_SHORT_STEP_PACK_CAP", "0") or "0")
    if short_cap <= base_cap:
        return base_cap
    max_step_tokens = int(_os.environ.get("MILES_SHORT_STEP_MAX_STEP_TOKENS", "0") or "0")
    if max_step_tokens > 0:
        if total_tokens > max_step_tokens:
            return base_cap
        return short_cap
    thresh = int(_os.environ.get("MILES_SHORT_STEP_AVG_TOKENS_THRESHOLD", "1000000") or "0")
    if thresh > 0:
        avg_per_dp = total_tokens / max(1, dp_size)
        if avg_per_dp > thresh:
            return base_cap
    return short_cap


def _resolve_step_pack_cap(base_cap: int, step_lengths: list[int], dp_size: int) -> int:
    return resolve_short_step_pack_cap_from_total(base_cap, sum(step_lengths), dp_size)


def _first_fit_decreasing_pack_with_image_cap(
    total_lengths: list[int],
    max_tokens_per_bin: int,
    image_counts: list[int],
    max_images_per_bin: int,
) -> list[list[int]]:
    """FFD bin packing enforcing BOTH token cap and per-bin image count cap (P1-W2-06)."""
    order = sorted(range(len(total_lengths)), key=lambda i: (-total_lengths[i], -image_counts[i]))
    bins: list[list[int]] = []
    tok_sums: list[int] = []
    img_sums: list[int] = []
    for idx in order:
        length = total_lengths[idx]
        imgs = image_counts[idx]
        for j in range(len(bins)):
            if tok_sums[j] + length <= max_tokens_per_bin and (
                max_images_per_bin <= 0 or img_sums[j] + imgs <= max_images_per_bin
            ):
                bins[j].append(idx)
                tok_sums[j] += length
                img_sums[j] += imgs
                break
        else:
            bins.append([idx])
            tok_sums.append(length)
            img_sums.append(imgs)
    return bins


def build_dp_schedule(
    args: TrainerConfig | RolloutConfig,
    train_parallel_config: TrainParallelConfig,
    total_lengths: list[int],
    *,
    global_batch_size: int,
    rollout_indices: list[int],
    image_counts: list[int] | None = None,
) -> DPSchedule:
    """Compute ``DPSchedule``;
    ``global_batch_size`` counts rollouts, not training samples."""
    dp_size = train_parallel_config.dp_size
    cp_size = train_parallel_config.cp_size
    vpp_size = train_parallel_config.vpp_size or 1
    mb_group = train_parallel_config.microbatch_group_size_per_vp_stage

    # micro-batch size per step must divide evenly across dp and vpp
    align_to = dp_size * (mb_group if vpp_size > 1 else 1)

    max_per_bin = None
    if args.use_dynamic_batch_size:
        assert args.max_tokens_per_gpu is not None
        max_per_bin = args.max_tokens_per_gpu * cp_size

    # Rollout can include multiple samples (compaction, subagent, fork, etc.)
    # Samples in the same rollout should be trained in the same step, or dropped together.
    rollout_id_to_sample_index: dict[int, list[int]] = {}
    for sample_pos, rid in enumerate(rollout_indices):
        rollout_id_to_sample_index.setdefault(rid, []).append(sample_pos)
    rollout_ids = list(rollout_id_to_sample_index.keys())

    # Plan the rollout count of each training step: full steps of global_batch_size,
    # plus (under --allow-partial-train-step) one smaller final step for the trailing
    # rollouts that would otherwise be dropped.
    num_full_steps = len(rollout_ids) // global_batch_size
    assert num_full_steps >= 1, (
        f"total rollouts ({len(rollout_ids)}) < global_batch_size ({global_batch_size}); "
        f"need at least one rollout per step."
    )
    num_rollouts = [global_batch_size] * num_full_steps
    leftover = len(rollout_ids) - num_full_steps * global_batch_size
    if leftover and args.allow_partial_train_step and args.use_dynamic_batch_size:
        leftover_samples = sum(len(rollout_id_to_sample_index[rid]) for rid in rollout_ids[-leftover:])
        if leftover_samples >= dp_size:
            num_rollouts.append(leftover)
        else:
            logger.info(f"partial step skipped: {leftover_samples} samples < dp_size {dp_size}")

    partitions: list[list[int]] = [[] for _ in range(dp_size)]
    micro_batch_indices: list[list[list[int]]] = [[] for _ in range(dp_size)]
    num_microbatches: list[int] = []

    step_start = 0
    for step_i, step_num_rollouts in enumerate(num_rollouts):
        picked_rollouts = rollout_ids[step_start : step_start + step_num_rollouts]
        step_start += step_num_rollouts
        sample_indices = [pos for rid in picked_rollouts for pos in rollout_id_to_sample_index[rid]]
        step_lengths = [total_lengths[i] for i in sample_indices]
        assert len(sample_indices) >= dp_size, (
            f"step of {step_num_rollouts} rollouts has {len(sample_indices)} samples < dp_size {dp_size}; "
            f"each step needs at least one sample per rank."
        )

        balance_by_flops = args.balance_by_flops
        # Shared by FLOPs-balanced packing and FLOPs-balanced distribution below.
        workloads = _calculate_workloads(step_lengths, args) if balance_by_flops else None
        if args.use_dynamic_batch_size:
            # Pack under the token budget: first-fit, or FLOPs-balanced partitions under
            # --balance-by-flops (which does not enforce the token cap per micro-batch).
            if balance_by_flops:
                total_tokens = sum(step_lengths)
                micro_batch_count = max(1, (total_tokens + max_per_bin - 1) // max_per_bin)
                if micro_batch_count >= len(step_lengths):
                    step_micro_batches = [[i] for i in range(len(step_lengths))]
                else:
                    step_micro_batches = get_seqlen_balanced_partitions(workloads, micro_batch_count, equal_size=False)
            else:
                step_max_per_bin = _resolve_step_pack_cap(max_per_bin, step_lengths, dp_size)
                max_imgs_per_bin = int(__import__("os").environ.get("MILES_SHORT_STEP_MAX_IMAGES_PER_BIN", "128") or "0")
                if image_counts is not None and max_imgs_per_bin > 0:
                    step_image_counts = [image_counts[i] for i in sample_indices]
                    step_micro_batches = _first_fit_decreasing_pack_with_image_cap(
                        step_lengths, step_max_per_bin, step_image_counts, max_imgs_per_bin
                    )
                else:
                    step_micro_batches = first_fit_decreasing_pack(step_lengths, step_max_per_bin)
            # Grow the micro-batch count to a multiple of align_to by splitting multi-sample micro-batches.
            target = max((len(step_micro_batches) + align_to - 1) // align_to * align_to, align_to)
            if target != len(step_micro_batches):
                expand_bins_by_splitting(step_micro_batches, target, step_lengths)
                assert len(step_micro_batches) == target, (
                    f"dynamic path: could only produce {len(step_micro_batches)} micro-batches after maximal "
                    f"splitting; need {target}. step {step_i} has {len(sample_indices)} samples, below the "
                    f"alignment threshold ({align_to})."
                )
            if (
                not balance_by_flops
                and (image_counts is None or max_imgs_per_bin <= 0)
                and __import__("os").environ.get("MILES_BALANCED_FFD_PACK", "1") == "1"
            ):
                step_micro_batches = rebalance_packable_bins(step_micro_batches, step_lengths, step_max_per_bin)
        else:
            # Fixed-size chunks of micro_batch_size samples.
            assert args.micro_batch_size is not None
            n = len(step_lengths)
            step_micro_batches = [
                list(range(i, min(i + args.micro_batch_size, n))) for i in range(0, n, args.micro_batch_size)
            ]
            if len(step_micro_batches) % align_to != 0:
                raise AssertionError(
                    f"static path: micro-batch count ({len(step_micro_batches)}) is not a multiple of "
                    f"dp_size * mb_group ({align_to}); got "
                    f"step_size={len(sample_indices)}, micro_batch_size={args.micro_batch_size}, "
                    f"dp_size={dp_size}, mb_group={mb_group if vpp_size > 1 else 1}. "
                    f"Splitting static micro-batches would break the fixed-size invariant; adjust the config "
                    f"so step_size % (dp_size * micro_batch_size * mb_group) == 0."
                )

        num_microbatches.append(len(step_micro_batches) // dp_size)

        # Distribute the micro-batches across DP ranks, len(step_micro_batches) / dp_size each: strided
        # round-robin, or Karmarkar-Karp on micro-batch weights (tokens under --balance-data,
        # FLOPs under --balance-by-flops); --balance-data-lockstep-group > 1 balances groups of DP
        # ranks whose micro-batches run in lockstep instead (see get_lockstep_balanced_partitions).
        if args.balance_data or balance_by_flops:
            if balance_by_flops:
                weights = [sum(workloads[i] for i in micro_batch) for micro_batch in step_micro_batches]
            else:
                weights = [sum(step_lengths[i] for i in micro_batch) for micro_batch in step_micro_batches]
            if args.balance_data_lockstep_group > 1:
                rank_micro_batch_ids = get_lockstep_balanced_partitions(
                    weights, dp_size, args.balance_data_lockstep_group
                )
            else:
                rank_micro_batch_ids = get_seqlen_balanced_partitions(weights, dp_size, equal_size=True)
        else:
            rank_micro_batch_ids = [list(range(rank, len(step_micro_batches), dp_size)) for rank in range(dp_size)]

        for rank, micro_batch_ids in enumerate(rank_micro_batch_ids):
            for k in micro_batch_ids:
                micro_batch = step_micro_batches[k]
                local_start = len(partitions[rank])
                partitions[rank].extend(sample_indices[i] for i in micro_batch)
                micro_batch_indices[rank].append(list(range(local_start, local_start + len(micro_batch))))

    return DPSchedule(
        partitions=partitions,
        micro_batch_indices=micro_batch_indices,
        num_microbatches=num_microbatches,
        num_rollouts=num_rollouts,
    )
