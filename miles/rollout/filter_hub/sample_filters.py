"""Per-sample filters for --rollout-sample-filter-path.

A sample filter is called as ``fn(args, data)`` with ``data: list[list[Sample]]`` and marks
samples to leave out of the loss by setting ``sample.remove_sample = True``. Removed samples
still count toward their group's reward normalization.
"""

import logging
import math
from argparse import Namespace
from dataclasses import dataclass
from typing import Any

from miles.rollout.filter_hub.base_types import iter_samples
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# ``metadata["exit_status"]`` values agent environments use for a trajectory that was cut off
# rather than finished (Harbor's names for the wall-clock and context limits).
CUT_OFF_EXIT_STATUSES = frozenset({"TimeLimitExceeded", "SequenceLengthLimitExceeded"})

INFRA_VERDICT_CLASSES = frozenset(
    {
        "infra_error",
        "infra_failure",
        "timeout_infra",
        "cancelled",
        "canceled",
        "transport_error",
        "api_error",
        "sandbox_error",
    }
)

VALID_COMPLETED_STATUSES = frozenset({"completed", "finished", "ok", "success", "done"})
VALID_TRUNCATED_STATUSES = frozenset({"truncated", "max_turns", "length_limit", "overlong"})
INFRA_OR_INVALID_STATUSES = frozenset(
    {
        "aborted",
        "failed",
        "failed_infra",
        "infra_error",
        "infra_failure",
        "timeout",
        "timeout_infra",
        "cancelled",
        "canceled",
        "error",
        "pending",
        "running",
    }
)

_warned_dict_reward = False


@dataclass(frozen=True)
class PreGroupFilterStats:
    total_samples: int
    kept_samples: int
    dropped_infra: int
    dropped_no_verdict: int
    dropped_invalid_status: int
    dropped_invalid_reward: int
    dropped_missing_mask: int
    dropped_undersized_groups: int
    masked_truncated_zero: int


def _normalize_status_tokens(raw_status: Any) -> set[str]:
    if raw_status is None:
        return set()
    tokens: set[str] = set()
    enum_name = getattr(raw_status, "name", None)
    enum_val = getattr(raw_status, "value", None)
    if isinstance(enum_name, str) and enum_name.strip():
        tokens.add(enum_name.strip().lower())
    if isinstance(enum_val, str) and enum_val.strip():
        tokens.add(enum_val.strip().lower())
    if isinstance(raw_status, str) and raw_status.strip():
        s = raw_status.strip().lower()
        tokens.add(s)
        if "." in s:
            tokens.add(s.rsplit(".", 1)[-1])
    return tokens


def _extract_meta(sample: Any, key: str, default: Any = None) -> Any:
    if isinstance(sample, dict):
        if key in sample:
            return sample[key]
        meta = sample.get("metadata")
        if isinstance(meta, dict) and key in meta:
            return meta[key]
        return default
    if hasattr(sample, key):
        val = getattr(sample, key)
        if val is not None:
            return val
    meta = getattr(sample, "metadata", None)
    if isinstance(meta, dict) and key in meta:
        return meta[key]
    return default


def _has_nested_infra_failure(sample: Any) -> bool:
    for traj_key in ("trajectory", "trajectory_turns", "turns", "steps"):
        turns = _extract_meta(sample, traj_key, None)
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict) and not hasattr(turn, "__dict__"):
                continue
            if _extract_meta(turn, "infra_api_error", False) is True:
                return True
            t_vc = str(_extract_meta(turn, "verdict_class", "") or "").strip().lower()
            if t_vc in INFRA_VERDICT_CLASSES:
                return True
            if _normalize_status_tokens(_extract_meta(turn, "status", None)) & INFRA_OR_INVALID_STATUSES:
                return True
    return False


def _extract_scalar_reward(args: Namespace | None, sample: Any) -> Any:
    if isinstance(sample, dict):
        rew = sample.get("reward", None)
        if isinstance(rew, dict):
            rk = getattr(args, "reward_key", None) if args is not None else None
            return rew.get(rk) if rk else None
        return rew
    if getattr(sample, "reward", None) is None:
        return None
    if hasattr(sample, "get_reward_value") and args is not None:
        if not getattr(args, "reward_key", None) and isinstance(sample.reward, dict):
            return None
        return sample.get_reward_value(args)
    return getattr(sample, "reward", None)


def _is_valid_scalar_reward(value: Any, *, min_reward: float, max_reward: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    fval = float(value)
    return math.isfinite(fval) and (min_reward <= fval <= max_reward)


def _zero_loss_mask_on_truncated(sample: Any) -> bool:
    """Zero loss_mask and set remove_sample=True on a truncated zero-reward sample.

    Returns False (triggering fail-closed drop) if an explicit empty loss_mask is present
    or no valid mask/response length exists.
    """
    if isinstance(sample, dict):
        mask = sample.get("loss_mask")
        if not isinstance(mask, list) or len(mask) == 0:
            return False
        sample["loss_mask"] = [0] * len(mask)
        sample["remove_sample"] = True
        return True

    mask = getattr(sample, "loss_mask", None)
    resp_len = int(getattr(sample, "response_length", 0) or 0)
    if mask is not None:
        if not isinstance(mask, list) or len(mask) == 0:
            return False
        sample.loss_mask = [0] * len(mask)
    elif resp_len > 0:
        sample.loss_mask = [0] * resp_len
    else:
        return False
    sample.remove_sample = True
    return True


def _is_sample_leaf(item: Any) -> bool:
    return not isinstance(item, list)


def _iter_leaf_samples(item: Any):
    if isinstance(item, list):
        for child in item:
            yield from _iter_leaf_samples(child)
    else:
        yield item


def _prompt_group_key(sample: Any, top_idx: int) -> tuple[str, Any]:
    gi = _extract_meta(sample, "group_index", None)
    if gi is not None:
        return ("gi", gi)
    for k in ("group_routing_key", "prompt_id"):
        val = _extract_meta(sample, k, None)
        if val is not None:
            return (k, val)
    return ("top", top_idx)


def _distinct_rollout_key(sample: Any) -> tuple[str, Any]:
    rid = _extract_meta(sample, "rollout_id", None)
    if rid is not None:
        return ("rid", rid)
    idx = _extract_meta(sample, "index", None)
    if idx is not None:
        return ("idx", idx)
    return ("id", id(sample))


def _prune_dropped_groups(item: Any, dropped_group_keys: set[tuple[str, Any]], top_idx: int) -> Any | None:
    if not isinstance(item, list):
        return None if _prompt_group_key(item, top_idx) in dropped_group_keys else item
    kept = []
    for child in item:
        res = _prune_dropped_groups(child, dropped_group_keys, top_idx)
        if res is not None:
            kept.append(res)
    return kept if kept else None


def is_cut_off(sample: Sample) -> bool:
    status_tokens = _normalize_status_tokens(getattr(sample, "status", None))
    meta = getattr(sample, "metadata", None) or {}
    return bool(
        getattr(sample, "status", None) == Sample.Status.TRUNCATED
        or (status_tokens & VALID_TRUNCATED_STATUSES)
        or meta.get("exit_status") in CUT_OFF_EXIT_STATUSES
        or _extract_meta(sample, "truncated", False) is True
    )


def _evaluate_sample(
    args: Namespace | None,
    sample: Any,
    *,
    min_reward: float,
    max_reward: float,
    counters: dict[str, int],
) -> bool:
    """Return True if *sample* is valid for group reward normalization; False to strip."""
    counters["total_samples"] += 1

    if _extract_meta(sample, "infra_api_error", False) is True or _has_nested_infra_failure(sample):
        counters["dropped_infra"] += 1
        return False

    verdict_class = str(_extract_meta(sample, "verdict_class", "") or "").strip().lower()
    if verdict_class in INFRA_VERDICT_CLASSES:
        counters["dropped_infra"] += 1
        return False

    # Fail-closed verdict check: require explicit has_verdict is True.
    if _extract_meta(sample, "has_verdict", None) is not True:
        counters["dropped_no_verdict"] += 1
        return False

    status_tokens = _normalize_status_tokens(_extract_meta(sample, "status", None))
    if not status_tokens:
        counters["dropped_invalid_status"] += 1
        return False
    if status_tokens & INFRA_OR_INVALID_STATUSES:
        counters["dropped_infra"] += 1
        return False

    is_truncated = bool(_extract_meta(sample, "truncated", False) is True) or bool(
        status_tokens & VALID_TRUNCATED_STATUSES
    ) or bool(_extract_meta(sample, "exit_status", None) in CUT_OFF_EXIT_STATUSES)
    is_completed = bool(status_tokens & VALID_COMPLETED_STATUSES)
    if not (is_completed or is_truncated):
        counters["dropped_invalid_status"] += 1
        return False

    reward = _extract_scalar_reward(args, sample)
    if not _is_valid_scalar_reward(reward, min_reward=min_reward, max_reward=max_reward):
        counters["dropped_invalid_reward"] += 1
        return False

    if is_truncated and float(reward) <= 0.0:
        if not _zero_loss_mask_on_truncated(sample):
            counters["dropped_missing_mask"] += 1
            return False
        counters["masked_truncated_zero"] += 1

    counters["kept_samples"] += 1
    return True


def _filter_branch_or_sample(
    args: Namespace | None,
    item: Any,
    *,
    min_reward: float,
    max_reward: float,
    counters: dict[str, int],
) -> Any | None:
    """Filter a single rollout item (either a leaf Sample or a nested Session v2 branch list)."""
    if _is_sample_leaf(item):
        return item if _evaluate_sample(args, item, min_reward=min_reward, max_reward=max_reward, counters=counters) else None

    kept_branch = []
    for child in item:
        filtered = _filter_branch_or_sample(
            args, child, min_reward=min_reward, max_reward=max_reward, counters=counters
        )
        if filtered is not None:
            kept_branch.append(filtered)
    return kept_branch if kept_branch else None


def filter_infra_and_truncated_groups(args: Namespace | None, data: list[Any]) -> PreGroupFilterStats:
    """Pre-group rollout sample filter for ``--rollout-sample-filter-path``.

    Mutates ``data`` in place BEFORE group reward normalization so that infra/API/timeout
    failures, missing verdicts, and invalid rewards are physically removed rather than
    polluting GRPO/GSPO group mean and standard deviation (unlike setting ``remove_sample``
    alone, which still enters group normalization).

    Handles all three Miles rollout layouts transparently:
      1. Flat ``list[Sample]``
      2. Standard grouped ``list[list[Sample]]`` (``fully_async_rollout.py:908-942``)
      3. Session Server v2 branch-nested ``list[list[Sample | list[Sample]]]``

    Groups whose remaining valid rollout entries fall below ``min_valid_group_size``
    (default 2 when ``n_samples_per_prompt > 1`` else 1) are dropped completely.
    Valid truncated zero-reward samples stay in the group for Overlong Masking baseline
    accounting with ``remove_sample = True`` and zeroed ``loss_mask``.
    """
    min_reward = float(getattr(args, "min_valid_reward", 0.0)) if args is not None else 0.0
    max_reward = float(getattr(args, "max_valid_reward", 1.0)) if args is not None else 1.0
    n_per_prompt = int(getattr(args, "n_samples_per_prompt", 1) or 1) if args is not None else 1
    default_min_group = 2 if n_per_prompt > 1 else 1
    min_group_size = int(getattr(args, "min_valid_group_size", default_min_group)) if args is not None else 1

    counters = {
        "total_samples": 0,
        "kept_samples": 0,
        "dropped_infra": 0,
        "dropped_no_verdict": 0,
        "dropped_invalid_status": 0,
        "dropped_invalid_reward": 0,
        "dropped_missing_mask": 0,
        "dropped_undersized_groups": 0,
        "masked_truncated_zero": 0,
    }

    if not data:
        return PreGroupFilterStats(**counters)

    # Flat layout: list[Sample]
    if all(_is_sample_leaf(x) for x in data):
        kept_flat = [
            x
            for x in data
            if _evaluate_sample(args, x, min_reward=min_reward, max_reward=max_reward, counters=counters)
        ]
        data[:] = kept_flat
    else:
        # Grouped / branch-nested layout: supports [[Sample, ...]], [[[Sample], ...]],
        # and G=8 single-sample-branch layouts [[[s0]], ..., [[s7]]] sharing group_index.
        # Pass 1: recursively filter invalid/infra samples while preserving structure.
        pass1_items: list[tuple[int, Any]] = []
        for top_idx, item in enumerate(data):
            res = _filter_branch_or_sample(
                args, item, min_reward=min_reward, max_reward=max_reward, counters=counters
            )
            if res is not None:
                pass1_items.append((top_idx, res))

        # Pass 2: count distinct valid rollouts per prompt group across all branches,
        # so single-sample branches [[[s0]], ..., [[s7]]] aggregate under their prompt group
        # instead of being dropped individually as size-1 branches!
        rollouts_by_group: dict[tuple[str, Any], set[tuple[str, Any]]] = {}
        leaves_by_group: dict[tuple[str, Any], int] = {}
        for top_idx, item in pass1_items:
            for leaf in _iter_leaf_samples(item):
                gkey = _prompt_group_key(leaf, top_idx)
                rollouts_by_group.setdefault(gkey, set()).add(_distinct_rollout_key(leaf))
                leaves_by_group[gkey] = leaves_by_group.get(gkey, 0) + 1

        dropped_group_keys = {gkey for gkey, rset in rollouts_by_group.items() if len(rset) < min_group_size}
        if dropped_group_keys:
            counters["dropped_undersized_groups"] += len(dropped_group_keys)
            for gkey in dropped_group_keys:
                counters["kept_samples"] -= leaves_by_group.get(gkey, 0)

        kept_groups: list[Any] = []
        for top_idx, item in pass1_items:
            pruned = _prune_dropped_groups(item, dropped_group_keys, top_idx) if dropped_group_keys else item
            if pruned is not None:
                kept_groups.append(pruned)

        data[:] = kept_groups

    stats = PreGroupFilterStats(**counters)
    if stats.dropped_infra or stats.dropped_no_verdict or stats.dropped_invalid_reward or stats.dropped_undersized_groups:
        logger.info(
            "filter_infra_and_truncated_groups: kept=%d/%d dropped_infra=%d dropped_no_verdict=%d "
            "dropped_invalid_status=%d dropped_invalid_reward=%d dropped_missing_mask=%d "
            "dropped_undersized_groups=%d masked_truncated_zero=%d",
            stats.kept_samples,
            stats.total_samples,
            stats.dropped_infra,
            stats.dropped_no_verdict,
            stats.dropped_invalid_status,
            stats.dropped_invalid_reward,
            stats.dropped_missing_mask,
            stats.dropped_undersized_groups,
            stats.masked_truncated_zero,
        )
    return stats


def mask_truncated_zero_reward(args: Namespace, data: list[list[Sample]]) -> None:
    """Leave cut-off trajectories that earned no reward out of the loss.

    A trajectory stopped by a length or time limit did not get to finish, so a reward of 0
    says little about the actions it took; training on it penalizes long exploration itself
    (DeepSWE's "compact filtering"). Cut-off trajectories with a positive reward stay: the
    grader may still pass a patch the agent wrote before the limit hit.
    """
    global _warned_dict_reward
    total = masked = 0
    # ``data`` is a list of groups. With session server v2, a group entry is itself a list of
    # samples (one per session branch), so open each group with ``iter_samples``.
    for group in data:
        for sample in iter_samples(group):
            total += 1
            if not args.reward_key and isinstance(sample.reward, dict):
                # No scalar to compare without --reward-key; leave the sample in the loss.
                if not _warned_dict_reward:
                    logger.warning(
                        "mask_truncated_zero_reward: rewards are dicts and --reward-key is not set, "
                        "so those samples are never masked"
                    )
                    _warned_dict_reward = True
                continue
            reward = sample.get_reward_value(args) if sample.reward is not None else None
            if is_cut_off(sample) and (reward is None or reward <= 0):
                sample.remove_sample = True
                masked += 1
    if masked:
        logger.info(f"mask_truncated_zero_reward: left {masked}/{total} cut-off zero-reward samples out of the loss")
