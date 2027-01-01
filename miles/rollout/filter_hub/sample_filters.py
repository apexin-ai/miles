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
        # Grouped / branch-nested layout: list[Group] where Group = list[Sample | list[Sample]]
        kept_groups: list[Any] = []
        for group in data:
            if not isinstance(group, list):
                if _evaluate_sample(args, group, min_reward=min_reward, max_reward=max_reward, counters=counters):
                    kept_groups.append(group)
                continue

            filtered_entries = []
            for entry in group:
                res = _filter_branch_or_sample(
                    args, entry, min_reward=min_reward, max_reward=max_reward, counters=counters
                )
                if res is not None:
                    filtered_entries.append(res)

            if len(filtered_entries) < min_group_size:
                if filtered_entries:
                    counters["dropped_undersized_groups"] += 1
                    # Deduct samples that belonged to the dropped under-sized group
                    dropped_leaves = sum(1 for _ in iter_samples(filtered_entries))
                    counters["kept_samples"] -= dropped_leaves
                continue

            group[:] = filtered_entries
            kept_groups.append(group)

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
