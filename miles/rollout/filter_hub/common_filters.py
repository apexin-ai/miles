from argparse import Namespace
from dataclasses import dataclass
import math
import os
from typing import Any

import torch

from miles.rollout.filter_hub.base_types import FilterOutput, call_dynamic_filter, iter_samples
from miles.utils.types import Sample

Group = list[Sample | list[Sample]]

_INFRA_VERDICT_CLASSES = frozenset(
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
_INFRA_STATUS_TOKENS = frozenset(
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
    }
)


def _sample_meta_field(sample: Any, key: str, default: Any = None) -> Any:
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


def _status_tokens(raw_status: Any) -> set[str]:
    if raw_status is None:
        return set()
    tokens: set[str] = set()
    for attr in ("name", "value"):
        val = getattr(raw_status, attr, None)
        if isinstance(val, str) and val.strip():
            tokens.add(val.strip().lower())
    if isinstance(raw_status, str) and raw_status.strip():
        s = raw_status.strip().lower()
        tokens.add(s)
        if "." in s:
            tokens.add(s.rsplit(".", 1)[-1])
    return tokens


def _has_nested_infra_error(sample: Any) -> bool:
    for traj_key in ("trajectory", "trajectory_turns", "turns", "steps"):
        turns = _sample_meta_field(sample, traj_key, None)
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, dict) and not hasattr(turn, "__dict__"):
                continue
            if _sample_meta_field(turn, "infra_api_error", False) is True:
                return True
            t_vc = str(_sample_meta_field(turn, "verdict_class", "") or "").strip().lower()
            if t_vc in _INFRA_VERDICT_CLASSES:
                return True
            if _status_tokens(_sample_meta_field(turn, "status", None)) & _INFRA_STATUS_TOKENS:
                return True
    return False


def _is_infra_or_aborted_sample(sample: Any) -> bool:
    if getattr(sample, "status", None) == Sample.Status.ABORTED:
        return True
    if _sample_meta_field(sample, "infra_api_error", False) is True:
        return True
    if _has_nested_infra_error(sample):
        return True
    vc = str(_sample_meta_field(sample, "verdict_class", "") or "").strip().lower()
    if vc in _INFRA_VERDICT_CLASSES:
        return True
    if _status_tokens(_sample_meta_field(sample, "status", None)) & _INFRA_STATUS_TOKENS:
        return True
    return False


_VALID_RUN_CLASSES = frozenset({"formal_training", "isolated_verification"})


def isolated_verification_samples_allowed(args: Any) -> bool:
    """Return True ONLY when isolated verification samples are explicitly authorized via
    ``--allow-isolated-verification-samples`` AND ``Q38_RL_RUN_CLASS`` is not ``formal_training``.

    Default (formal_training / flag False) ALWAYS returns False so isolated verification samples
    can NEVER silently enter formal training. Invalid ``Q38_RL_RUN_CLASS`` values fail closed.
    """
    raw_rc = os.environ.get("Q38_RL_RUN_CLASS", "").strip()
    if raw_rc:
        if raw_rc not in _VALID_RUN_CLASSES:
            raise ValueError(
                f"Invalid Q38_RL_RUN_CLASS={raw_rc!r}; allowed values: {sorted(_VALID_RUN_CLASSES)}"
            )
        if raw_rc != "isolated_verification":
            return False
    return bool(getattr(args, "allow_isolated_verification_samples", False) is True)


_VALID_COMPLETED_OR_TRUNC_STATUSES = frozenset(
    {"completed", "finished", "ok", "success", "done", "truncated", "max_turns", "length_limit", "overlong"}
)
_TRUNCATED_STATUS_TOKENS = frozenset({"truncated", "max_turns", "length_limit", "overlong"})
_CUT_OFF_EXIT_STATUSES = frozenset(
    {"TimeLimitExceeded", "SequenceLengthLimitExceeded", "max_turns", "max_length", "context_length_exceeded", "token_limit"}
)


def is_truncated_sample(sample: Any) -> bool:
    """Side-effect-free predicate delegating to ``sample_filters.is_truncated_sample`` (covering
    ``TimeLimitExceeded`` & ``SequenceLengthLimitExceeded``), with identical fallback for AST tests.
    """
    try:
        from miles.rollout.filter_hub.sample_filters import is_truncated_sample as _sf_is_trunc

        if _sf_is_trunc(sample):
            return True
    except ImportError:
        pass
    if _sample_meta_field(sample, "truncated", False) is True:
        return True
    st_tokens = _status_tokens(_sample_meta_field(sample, "status", None))
    if st_tokens & _TRUNCATED_STATUS_TOKENS:
        return True
    if _sample_meta_field(sample, "exit_status", None) in _CUT_OFF_EXIT_STATUSES:
        return True
    return False


def can_zero_loss_mask_on_truncated(sample: Any) -> bool:
    """Side-effect-free check delegating to pure-stdlib ``sample_filters.can_zero_loss_mask_on_truncated``
    (with identical inline fallback for isolated AST/snippet tests).
    """
    try:
        from miles.rollout.filter_hub.sample_filters import can_zero_loss_mask_on_truncated as _sf_can_zero

        return bool(_sf_can_zero(sample))
    except ImportError:
        if isinstance(sample, dict):
            mask = sample.get("loss_mask")
            return isinstance(mask, list) and len(mask) > 0
        mask = getattr(sample, "loss_mask", None)
        if mask is not None:
            return isinstance(mask, list) and len(mask) > 0
        resp_len = int(getattr(sample, "response_length", 0) or 0)
        return resp_len > 0


def is_sample_eligible_for_group_filter(
    args: Any,
    sample: Any,
    *,
    require_verdict: bool = False,
    min_reward: float | None = None,
    max_reward: float | None = None,
    require_maskable_truncated: bool = False,
) -> tuple[bool, float | None, str]:
    """Unified pre-zero-var sample eligibility check aligned with ``sample_filters.py``
    and ``envs.curriculum_pool.DynamicCurriculumPool``.

    Rejects infra/aborted samples, explicit ``has_verdict is False`` (and missing ``has_verdict``
    when ``require_verdict=True``), invalid statuses when ``require_verdict=True``, explicit
    ``formal_training_eligible is False`` / ``isolated_verification_only is True`` (unless
    explicitly running in controlled ``isolated_verification`` mode via
    ``--allow-isolated-verification-samples``), ``exclude_from_group_norm is True``,
    unmaskable zero-reward truncated samples when ``require_maskable_truncated=True``, and
    missing/non-finite/out-of-range rewards.
    """
    if _is_infra_or_aborted_sample(sample):
        return False, None, "infra_or_aborted"
    meta = sample.get("metadata") if isinstance(sample, dict) else getattr(sample, "metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    if meta.get("exclude_from_group_norm") is True:
        return False, None, "excluded_from_group_norm"
    has_verdict_val = _sample_meta_field(sample, "has_verdict", None)
    if require_verdict:
        if has_verdict_val is not True:
            return False, None, "missing_verdict"
        st_tokens = _status_tokens(_sample_meta_field(sample, "status", None))
        if not st_tokens or not (st_tokens & _VALID_COMPLETED_OR_TRUNC_STATUSES):
            return False, None, "invalid_status"
    elif "has_verdict" in meta and meta.get("has_verdict") is not True:
        return False, None, "missing_verdict"
    allow_isolated = isolated_verification_samples_allowed(args)
    if not allow_isolated:
        if meta.get("isolated_verification_only") is True:
            return False, None, "isolated_verification_only"
        if "formal_training_eligible" in meta and meta.get("formal_training_eligible") is not True:
            return False, None, "not_formal_training_eligible"

    raw_reward = (
        sample.get("reward")
        if isinstance(sample, dict)
        else (sample.get_reward_value(args) if hasattr(sample, "get_reward_value") else getattr(sample, "reward", None))
    )
    if isinstance(raw_reward, bool) or not isinstance(raw_reward, (int, float)):
        return False, None, "invalid_reward"
    fval = float(raw_reward)
    if not math.isfinite(fval):
        return False, None, "non_finite_reward"
    if min_reward is not None and fval < min_reward:
        return False, None, "reward_below_min"
    if max_reward is not None and fval > max_reward:
        return False, None, "reward_above_max"
    if require_maskable_truncated and is_truncated_sample(sample) and fval <= 0.0:
        if not can_zero_loss_mask_on_truncated(sample):
            return False, None, "unmaskable_truncated"
    return True, fval, "eligible"


_CANONICAL_TRAJ_ID_KEYS = ("session_id", "campaign_id", "rollout_id", "index")


def _distinct_trajectory_key(sample: Any) -> str | None:
    """Return verifiable distinct trajectory identity (`session_id` -> `campaign_id` ->
    `rollout_id` -> `index`). Returns ``None`` when missing; NEVER fabricates identity via ``id(sample)``.
    """
    for key in _CANONICAL_TRAJ_ID_KEYS:
        val = _sample_meta_field(sample, key, None)
        if val is not None and str(val).strip() != "":
            return f"{key}:{val}"
    return None


@dataclass(frozen=True)
class GroupWeightVersionStats:
    sample_count: int
    versioned_sample_count: int
    versioned_token_count: int
    token_version_sum: int
    oldest_version: int | None
    newest_version: int | None

    def oldest_lag(self, current_version: int | None) -> int | None:
        if self.oldest_version is None or current_version is None:
            return None
        return current_version - self.oldest_version

    def newest_lag(self, current_version: int | None) -> int | None:
        if self.newest_version is None or current_version is None:
            return None
        return current_version - self.newest_version

    def token_weighted_lag(self, current_version: int | None) -> float | None:
        if current_version is None or self.versioned_token_count == 0:
            return None
        return current_version - self.token_version_sum / self.versioned_token_count


def group_weight_version_stats(group: Group) -> GroupWeightVersionStats:
    sample_count = 0
    versioned_sample_count = 0
    versioned_token_count = 0
    token_version_sum = 0
    oldest_version = None
    newest_version = None

    for sample in iter_samples(group):
        sample_count += 1
        sample_has_version = False
        for span in sample.all_weight_version_spans:
            if not str(span.version).isdigit():
                continue
            version = int(span.version)
            token_count = span.abs_end - span.abs_start
            versioned_token_count += token_count
            token_version_sum += version * token_count
            oldest_version = version if oldest_version is None else min(oldest_version, version)
            newest_version = version if newest_version is None else max(newest_version, version)
            sample_has_version = True
        versioned_sample_count += int(sample_has_version)

    return GroupWeightVersionStats(
        sample_count=sample_count,
        versioned_sample_count=versioned_sample_count,
        versioned_token_count=versioned_token_count,
        token_version_sum=token_version_sum,
        oldest_version=oldest_version,
        newest_version=newest_version,
    )


def apply_preput_filters(args: Namespace, dynamic_filter, samples: Group, **kwargs) -> FilterOutput:
    output = apply_aborted_filter(args, samples, **kwargs)
    if not output.keep:
        return output

    output = apply_missing_reward_filter(args, samples, **kwargs)
    if not output.keep:
        return output

    return call_dynamic_filter(dynamic_filter, args, samples, **kwargs)


def apply_aborted_filter(args: Namespace, samples: Group, **kwargs) -> FilterOutput:
    """Reject entire group if any sample was aborted or suffered an infra/sandbox failure."""
    if any(_is_infra_or_aborted_sample(sample) for sample in iter_samples(samples)):
        return FilterOutput(keep=False, reason="group_has_aborted")
    return FilterOutput(keep=True)


def apply_missing_reward_filter(args: Namespace, samples: Group, **kwargs) -> FilterOutput:
    allow_isolated = isolated_verification_samples_allowed(args)
    for sample in iter_samples(samples):
        meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        if "has_verdict" in meta and meta.get("has_verdict") is not True:
            return FilterOutput(keep=False, reason="group_has_missing_verdict")
        if not allow_isolated:
            if meta.get("isolated_verification_only") is True:
                return FilterOutput(keep=False, reason="group_has_isolated_only_sample")
            if "formal_training_eligible" in meta and meta.get("formal_training_eligible") is not True:
                return FilterOutput(keep=False, reason="group_has_ineligible_sample")
        rew = sample.get_reward_value(args) if sample.reward is not None else None
        if rew is None or isinstance(rew, bool) or not isinstance(rew, (int, float)) or not math.isfinite(float(rew)):
            return FilterOutput(keep=False, reason="group_has_missing_reward")
    return FilterOutput(keep=True)


def apply_reward_nonzero_std_filter(args, samples: list[Sample | list[Sample]], **kwargs):
    flat = list(iter_samples(samples))
    if not flat:
        return FilterOutput(keep=False, reason="zero_std_empty")

    # Unified eligibility & distinct-trajectory deduplication aligned with curriculum_zero_var_pool
    # so infra/ineligible leaves or repeated branches of one rollout cannot distort zero-var filtering.
    eligible_samples: list[Any] = []
    rewards_by_traj: dict[str, list[float]] = {}
    baselines_by_traj: dict[str, float | None] = {}
    for sample in flat:
        ok, fval, _reason = is_sample_eligible_for_group_filter(args, sample)
        if not ok or fval is None:
            continue
        tkey = _distinct_trajectory_key(sample)
        if tkey is None:
            # Unidentifiable anonymous leaves MUST NOT fabricate distinct trajectories via id()/slot.
            continue
        eligible_samples.append(sample)
        rewards_by_traj.setdefault(tkey, []).append(fval)
        meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        if tkey not in baselines_by_traj:
            # Only trust partial_group_baseline when verified after >= k eligible distinct trajectories!
            b_val = meta.get("partial_group_baseline")
            b_ok = meta.get("partial_group_baseline_verified") is True
            baselines_by_traj[tkey] = float(b_val) if (b_ok and b_val is not None and math.isfinite(float(b_val))) else None

    if not rewards_by_traj:
        return FilterOutput(keep=False, reason="zero_std_ineligible")

    traj_keys = list(rewards_by_traj.keys())
    rewards = [sum(rewards_by_traj[k]) / len(rewards_by_traj[k]) for k in traj_keys]
    baselines = [baselines_by_traj[k] for k in traj_keys]

    # Partial-group tail samples (trajectories k+1..N dispatched after early k/N group)
    # carry their group's cached CPU scalar baseline in metadata["partial_group_baseline"].
    # They arrive as single-episode groups (len==1), where torch.std() is NaN; check |r - b|.
    if all(b is not None for b in baselines):
        keep = any(abs(float(r) - float(b)) > 1e-8 for r, b in zip(rewards, baselines))
        return FilterOutput(
            keep=keep,
            reason=None if keep else f"zero_adv_partial_{round(float(rewards[0]), 1)}",
        )
    if len(rewards) < 2:
        return FilterOutput(keep=False, reason=f"zero_std_single_{round(float(rewards[0]), 1)}")
    keep = bool((max(rewards) - min(rewards)) > 1e-8 and torch.tensor(rewards, dtype=torch.float64).std() > 1e-8)
    return FilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(float(rewards[0]), 1)}",
    )


def group_staleness(group: Group, current_version: int | None) -> int | None:
    return group_weight_version_stats(group).oldest_lag(current_version)
