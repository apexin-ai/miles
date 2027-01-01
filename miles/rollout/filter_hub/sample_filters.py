"""Per-sample filters for --rollout-sample-filter-path.

A sample filter is called as ``fn(args, data)`` with ``data: list[list[Sample]]`` and marks
samples to leave out of the loss by setting ``sample.remove_sample = True``. Removed samples
still count toward their group's reward normalization.
"""

import logging
import math
import os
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


def is_truncated_sample(sample: Any) -> bool:
    """Authoritative side-effect-free truncation predicate shared between ``sample_filters.py``,
    ``common_filters.py``, and ``fully_async_rollout.py``.

    Covers explicit ``truncated=True``, truncated ``status`` tokens, AND Harbor/agent cutoff
    ``metadata["exit_status"]`` values (``TimeLimitExceeded``, ``SequenceLengthLimitExceeded``).
    """
    if _extract_meta(sample, "truncated", False) is True:
        return True
    status_tokens = _normalize_status_tokens(_extract_meta(sample, "status", None))
    if status_tokens & VALID_TRUNCATED_STATUSES:
        return True
    if _extract_meta(sample, "exit_status", None) in CUT_OFF_EXIT_STATUSES:
        return True
    return False


def can_zero_loss_mask_on_truncated(sample: Any) -> bool:
    """Side-effect-free predicate determining whether a truncated zero-reward sample
    can safely have its ``loss_mask`` zeroed (matches ``_zero_loss_mask_on_truncated``).
    """
    if isinstance(sample, dict):
        mask = sample.get("loss_mask")
        return isinstance(mask, list) and len(mask) > 0
    mask = getattr(sample, "loss_mask", None)
    if mask is not None:
        return isinstance(mask, list) and len(mask) > 0
    resp_len = int(getattr(sample, "response_length", 0) or 0)
    return resp_len > 0


def _zero_loss_mask_on_truncated(sample: Any) -> bool:
    """Zero loss_mask and set remove_sample=True on a truncated zero-reward sample.

    Uses the shared side-effect-free ``can_zero_loss_mask_on_truncated`` predicate so
    pre-dispatch partial-group gating and post-rollout sample filtering share the EXACT
    same maskability boundary (without pulling in ``torch``).
    """
    if not can_zero_loss_mask_on_truncated(sample):
        return False
    if isinstance(sample, dict):
        sample["loss_mask"] = [0] * len(sample["loss_mask"])
        sample["remove_sample"] = True
        return True

    mask = getattr(sample, "loss_mask", None)
    resp_len = int(getattr(sample, "response_length", 0) or 0)
    if mask is not None:
        sample.loss_mask = [0] * len(mask)
    else:
        sample.loss_mask = [0] * resp_len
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


_CANONICAL_TRAJ_ID_KEYS = ("session_id", "campaign_id", "rollout_id", "index")


def _distinct_rollout_key(sample: Any) -> tuple[str, Any] | None:
    """Return verifiable distinct trajectory identity aligned with ENV (`session_id` ->
    `campaign_id` -> `rollout_id` -> `index`). Returns ``None`` when no verifiable ID exists;
    NEVER fabricates distinctness via ``id(sample)`` or leaf slot position.
    """
    for key in _CANONICAL_TRAJ_ID_KEYS:
        val = _extract_meta(sample, key, None)
        if val is not None and str(val).strip() != "":
            return (key, val)
    return None


def _mark_sample_excluded_in_place(sample: Any, *, reason: str) -> None:
    """Exclude *sample* from both group reward normalization AND policy loss while preserving its batch slot.

    Used in fixed ``global_batch_size`` mode so dropping 1 infra sample out of 128 does NOT shrink
    the batch to 127 and crash fixed-GBS divisibility, while guaranteeing:
      - ``metadata["exclude_from_group_norm"] = True`` (skipped by ``_normalize_rewards_by_rollout``)
      - ``remove_sample = True`` + zeroed ``loss_mask`` (zero policy gradient & zero loss tokens)
      - safe finite scalar ``reward = 0.0`` (prevents ``None``/``NaN`` crashes in downstream readers)
    """
    if isinstance(sample, dict):
        meta = sample.setdefault("metadata", {})
        if isinstance(meta, dict):
            meta["exclude_from_group_norm"] = True
            meta["filter_exclude_reason"] = reason
        sample["remove_sample"] = True
        sample["reward"] = 0.0
        mask = sample.get("loss_mask")
        if isinstance(mask, list) and mask:
            sample["loss_mask"] = [0] * len(mask)
        else:
            resp_len = int(sample.get("response_length", 1) or 1)
            sample["loss_mask"] = [0] * max(1, resp_len)
        return

    if sample.metadata is None:
        sample.metadata = {}
    sample.metadata["exclude_from_group_norm"] = True
    sample.metadata["filter_exclude_reason"] = reason
    sample.remove_sample = True
    sample.reward = 0.0
    if not getattr(sample, "tokens", None):
        sample.tokens = [0, 0]
        sample.response_length = 1
    resp_len = int(getattr(sample, "response_length", 0) or 0)
    if resp_len <= 0:
        resp_len = 1
        sample.response_length = 1
    sample.loss_mask = [0] * resp_len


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


_VALID_RUN_CLASSES = frozenset({"formal_training", "isolated_verification"})


def _isolated_verification_samples_allowed(args: Namespace | None) -> bool:
    raw_rc = os.environ.get("Q38_RL_RUN_CLASS", "").strip()
    if raw_rc:
        if raw_rc not in _VALID_RUN_CLASSES:
            raise ValueError(
                f"Invalid Q38_RL_RUN_CLASS={raw_rc!r}; allowed values: {sorted(_VALID_RUN_CLASSES)}"
            )
        if raw_rc != "isolated_verification":
            return False
    return bool(args is not None and getattr(args, "allow_isolated_verification_samples", False) is True)


def _has_verified_partial_baseline(sample: Any) -> bool:
    meta = sample.get("metadata") if isinstance(sample, dict) else getattr(sample, "metadata", None)
    if not isinstance(meta, dict):
        return False
    if meta.get("partial_group_baseline_verified") is not True:
        return False
    bval = meta.get("partial_group_baseline")
    return isinstance(bval, (int, float)) and not isinstance(bval, bool) and math.isfinite(float(bval))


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

    # Fail-closed isolated verification separation aligned with common_filters.py:
    # formal_training (default) strictly rejects isolated_verification_only=True / formal_training_eligible=False.
    if not _isolated_verification_samples_allowed(args):
        meta = sample.get("metadata") if isinstance(sample, dict) else getattr(sample, "metadata", None)
        meta = meta if isinstance(meta, dict) else {}
        if _extract_meta(sample, "isolated_verification_only", False) is True:
            counters["dropped_invalid_status"] += 1
            return False
        if "formal_training_eligible" in meta and meta.get("formal_training_eligible") is not True:
            counters["dropped_invalid_status"] += 1
            return False
        if isinstance(sample, dict) and "formal_training_eligible" in sample and sample.get("formal_training_eligible") is not True:
            counters["dropped_invalid_status"] += 1
            return False

    status_tokens = _normalize_status_tokens(_extract_meta(sample, "status", None))
    if not status_tokens:
        counters["dropped_invalid_status"] += 1
        return False
    if status_tokens & INFRA_OR_INVALID_STATUSES:
        counters["dropped_infra"] += 1
        return False

    is_truncated = is_truncated_sample(sample)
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
    env_min_k = int(os.environ.get("MILES_ASYNC_PARTIAL_GROUP_MIN_K", "0") or "0")
    effective_env_k = env_min_k if (0 < env_min_k <= n_per_prompt) else 0
    default_min_group = max(2 if n_per_prompt > 1 else 1, effective_env_k)
    explicit_min_g = getattr(args, "min_valid_group_size", None) if args is not None else None
    if explicit_min_g is not None:
        min_group_size = max(int(explicit_min_g), effective_env_k)
    elif args is not None:
        min_group_size = default_min_group
    else:
        min_group_size = max(1, effective_env_k)
    # In fixed global_batch_size mode (use_dynamic_global_batch_size=False and global_batch_size set),
    # preserve batch slots via exclude_from_group_norm + remove_sample + zero loss_mask so dropping
    # 1 infra sample out of 128 does NOT shrink the batch to 127 and crash fixed-GBS divisibility!
    preserve_fixed_slots = bool(
        args is not None
        and not getattr(args, "use_dynamic_global_batch_size", False)
        and getattr(args, "global_batch_size", None) is not None
    )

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

    if preserve_fixed_slots:
        # Fixed-GBS mode: evaluate every leaf in place, mark invalid leaves excluded from both
        # group normalization and loss without shrinking `len(data)`. If any sibling sharing the
        # same rollout_id fails validation, exclude the entire rollout so no half-corrupt rollout survives.
        failed_rollout_keys: set[tuple[tuple[str, Any], tuple[str, Any]]] = set()
        valid_rollouts_by_group: dict[tuple[str, Any], set[tuple[str, Any]]] = {}
        valid_leaves_by_group: dict[tuple[str, Any], list[Any]] = {}
        for top_idx, item in enumerate(data):
            for leaf in _iter_leaf_samples(item):
                gkey = _prompt_group_key(leaf, top_idx)
                rkey = _distinct_rollout_key(leaf)
                if rkey is None and min_group_size > 1:
                    counters["total_samples"] += 1
                    counters["dropped_invalid_status"] += 1
                    _mark_sample_excluded_in_place(leaf, reason="missing_rollout_identity")
                    continue
                eff_rkey = rkey if rkey is not None else ("anon", gkey)
                if _evaluate_sample(args, leaf, min_reward=min_reward, max_reward=max_reward, counters=counters):
                    valid_rollouts_by_group.setdefault(gkey, set()).add(eff_rkey)
                    valid_leaves_by_group.setdefault(gkey, []).append(leaf)
                else:
                    if rkey is not None:
                        failed_rollout_keys.add((gkey, eff_rkey))
                    _mark_sample_excluded_in_place(leaf, reason="invalid_or_infra")

        # Propagate rollout-level failure to sibling segments sharing the same verified (gkey, rkey)
        if failed_rollout_keys:
            for gkey, leaves in list(valid_leaves_by_group.items()):
                surviving = []
                for leaf in leaves:
                    rkey = _distinct_rollout_key(leaf)
                    eff_rkey = rkey if rkey is not None else ("anon", gkey)
                    if rkey is not None and (gkey, eff_rkey) in failed_rollout_keys:
                        counters["kept_samples"] -= 1
                        valid_rollouts_by_group.get(gkey, set()).discard(eff_rkey)
                        _mark_sample_excluded_in_place(leaf, reason="sibling_branch_failed")
                    else:
                        surviving.append(leaf)
                valid_leaves_by_group[gkey] = surviving

        for gkey, valid_leaves in valid_leaves_by_group.items():
            # Verified partial-group tail samples (signed strictly after >= k eligible distinct trajectories)
            # may arrive in a later step with fewer than min_group_size leaves; unverified small groups are dropped!
            all_verified_tails = bool(valid_leaves) and all(_has_verified_partial_baseline(l) for l in valid_leaves)
            if len(valid_rollouts_by_group.get(gkey, ())) < min_group_size and not all_verified_tails:
                if valid_leaves:
                    counters["dropped_undersized_groups"] += 1
                    counters["kept_samples"] -= len(valid_leaves)
                    for leaf in valid_leaves:
                        _mark_sample_excluded_in_place(leaf, reason="undersized_group")
    else:
        # Dynamic / physical-drop mode: handles flat [Sample], grouped [[Sample]],
        # and branch-nested [[[s0]], ..., [[s7]]] uniformly with prompt-group min_group_size
        # and rollout-level sibling consistency.
        failed_rollout_keys = set()
        pass1_items: list[tuple[int, Any]] = []
        for top_idx, item in enumerate(data):
            for leaf in _iter_leaf_samples(item):
                # Track rollout keys before recursive pruning so bad sibling invalidates whole rollout
                pass
            res = _filter_branch_or_sample(
                args, item, min_reward=min_reward, max_reward=max_reward, counters=counters
            )
            # Identify any verified rollout_id that had a leaf fail in this top_idx
            kept_ids = {id(l) for l in (_iter_leaf_samples(res) if res is not None else ())}
            for leaf in _iter_leaf_samples(item):
                if id(leaf) not in kept_ids:
                    rkey = _distinct_rollout_key(leaf)
                    if rkey is not None:
                        failed_rollout_keys.add((_prompt_group_key(leaf, top_idx), rkey))
            if res is not None:
                pass1_items.append((top_idx, res))

        # Remove surviving sibling segments of any partially-failed verified rollout
        def _strip_failed_rollouts(node: Any, top_idx: int) -> Any | None:
            if not isinstance(node, list):
                rkey = _distinct_rollout_key(node)
                if rkey is not None and (_prompt_group_key(node, top_idx), rkey) in failed_rollout_keys:
                    counters["kept_samples"] -= 1
                    return None
                return node
            kept_n = []
            for ch in node:
                r = _strip_failed_rollouts(ch, top_idx)
                if r is not None:
                    kept_n.append(r)
            return kept_n if kept_n else None

        if failed_rollout_keys:
            cleaned_pass1: list[tuple[int, Any]] = []
            for top_idx, item in pass1_items:
                cleaned = _strip_failed_rollouts(item, top_idx)
                if cleaned is not None:
                    cleaned_pass1.append((top_idx, cleaned))
            pass1_items = cleaned_pass1

        # Strip unidentifiable anonymous leaves when min_group_size > 1 so copies cannot pad group size!
        if min_group_size > 1:
            def _strip_anonymous(node: Any) -> Any | None:
                if not isinstance(node, list):
                    if _distinct_rollout_key(node) is None:
                        counters["kept_samples"] -= 1
                        counters["dropped_invalid_status"] += 1
                        return None
                    return node
                kept_n = []
                for ch in node:
                    r = _strip_anonymous(ch)
                    if r is not None:
                        kept_n.append(r)
                return kept_n if kept_n else None

            ident_pass1: list[tuple[int, Any]] = []
            for top_idx, item in pass1_items:
                cleaned = _strip_anonymous(item)
                if cleaned is not None:
                    ident_pass1.append((top_idx, cleaned))
            pass1_items = ident_pass1

        # Pass 2: count distinct verified rollouts per prompt group across all branches (also applies to flat lists!).
        rollouts_by_group: dict[tuple[str, Any], set[tuple[str, Any]]] = {}
        leaves_by_group: dict[tuple[str, Any], int] = {}
        verified_tails_by_group: dict[tuple[str, Any], bool] = {}
        for top_idx, item in pass1_items:
            for leaf in _iter_leaf_samples(item):
                gkey = _prompt_group_key(leaf, top_idx)
                rkey = _distinct_rollout_key(leaf)
                eff_rkey = rkey if rkey is not None else ("anon", gkey)
                rollouts_by_group.setdefault(gkey, set()).add(eff_rkey)
                leaves_by_group[gkey] = leaves_by_group.get(gkey, 0) + 1
                prev_vt = verified_tails_by_group.get(gkey, True)
                verified_tails_by_group[gkey] = prev_vt and _has_verified_partial_baseline(leaf)

        dropped_group_keys = {
            gkey
            for gkey, rset in rollouts_by_group.items()
            if len(rset) < min_group_size and not verified_tails_by_group.get(gkey, False)
        }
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
