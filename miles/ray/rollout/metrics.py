import json
import logging
import math
import os
import re
from collections.abc import Callable
from numbers import Number
from pathlib import Path
from typing import Any

import numpy as np

from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.function_registry import load_function
from miles.utils.iter_utils import group_by
from miles.utils.metric_utils import (
    compute_pass_rate,
    compute_rollout_step,
    compute_statistics,
    dict_add_prefix,
    has_repetition,
    namespace_metrics,
)
from miles.utils.tracking_utils import tracking
from miles.utils.types import Sample, WeightVersionSpan, compute_numeric_versions_of_spans

logger = logging.getLogger(__name__)


def log_eval_rollout_data(rollout_id, args, data, extra_metrics: dict[str, Any] | None = None):
    if (x := args.custom_eval_rollout_log_function_path) is not None:
        custom_log_func = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        if custom_log_func(rollout_id, fn_args, data, extra_metrics):
            return

    log_dict = extra_metrics or {}
    for key in data.keys():
        rewards = data[key]["rewards"]
        num_none = sum(1 for r in rewards if r is None)
        log_dict[f"eval/{key}-none_reward_ratio"] = num_none / len(rewards) if len(rewards) > 0 else 0.0
        if num_none:
            logger.warning(
                f"eval/{key}: {num_none}/{len(rewards)} samples have reward=None (likely errored/aborted trials); treating as 0.0 for metrics."
            )
            rewards = [0.0 if r is None else r for r in rewards]
        log_dict[f"eval/{key}"] = sum(rewards) / len(rewards) if len(rewards) > 0 else 0.0
        if (samples := data[key].get("samples")) is not None:
            log_dict |= dict_add_prefix(_compute_metrics_from_samples(args, samples), f"eval/{key}/")
        if "truncated" in data[key]:
            truncated = data[key]["truncated"]
            log_dict[f"eval/{key}-truncated_ratio"] = sum(truncated) / len(truncated)
        if args.log_passrate:
            log_dict |= dict_add_prefix(
                compute_pass_rate(
                    flat_rewards=rewards,
                    group_size=args.n_samples_per_eval_prompt,
                ),
                f"eval/{key}-",
            )

    logger.info(f"eval {rollout_id}: {log_dict}")

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    tracking.log(args, log_dict, step_key="eval/step")

    return log_dict


def log_eval_skip(rollout_id, args, reason: str):
    """Log a skipped eval point at ``rollout_id`` so curve gaps are attributable."""
    log_dict = {
        f"eval/skipped_{reason}": 1,
        "eval/step": compute_rollout_step(args, rollout_id),
    }
    logger.warning(f"eval {rollout_id} skipped: {reason}")
    tracking.log(args, log_dict, step_key="eval/step")


def log_rollout_data(
    rollout_id, args, samples, rollout_extra_metrics, rollout_time, trainer_model_id: str | None = None
):
    if (x := args.custom_rollout_log_function_path) is not None:
        custom_log_func = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        if custom_log_func(rollout_id, fn_args, samples, rollout_extra_metrics, rollout_time):
            return

    if args.load_debug_rollout_data:
        return

    log_dict = {**(rollout_extra_metrics or {})}
    log_dict |= dict_add_prefix(_compute_metrics_from_samples(args, samples), "rollout/")
    log_dict |= dict_add_prefix(_compute_tc03_observability_metrics(args, samples, rollout_extra_metrics), "rollout/")
    log_dict |= dict_add_prefix(_compute_perf_metrics_from_samples(args, samples, rollout_time), "perf/")
    if args.log_passrate:
        log_dict |= dict_add_prefix(
            _compute_passrate_from_samples(args, samples),
            "passrate/",
        )
    logger.info(f"perf {rollout_id}: {log_dict}")
    step = compute_rollout_step(args, rollout_id)
    log_dict, step_key = namespace_metrics(
        log_dict,
        trainer_model_id=trainer_model_id,
        step_name="rollout/step",
        step=step,
    )
    tracking.log(args, log_dict, step_key=step_key)
    append_metrics_jsonl(args, {"event": "rollout", "rollout_id": rollout_id, "step": step, **log_dict})


def append_metrics_jsonl(args: Any, record: dict[str, Any]) -> None:
    """Append a structured JSONL telemetry line when ``MILES_METRICS_JSONL_PATH`` is configured."""
    raw_path = os.environ.get("MILES_METRICS_JSONL_PATH") or getattr(args, "metrics_jsonl_path", None)
    if not raw_path:
        return
    try:
        target = Path(raw_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    except OSError as exc:
        logger.warning("Failed to append metrics JSONL to %s: %s", raw_path, exc)


def _sanitize_bench_key(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip())
    return cleaned.strip("_") or "unknown"


def _extract_benchmark_name(sample: Sample) -> str | None:
    meta = sample.metadata if isinstance(sample.metadata, dict) else {}
    for key in ("benchmark", "bench", "benchmark_name", "source", "dataset"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return _sanitize_bench_key(val)
    return None


def _is_post_filter_sample(sample: Sample) -> bool:
    if getattr(sample, "remove_sample", False) is True:
        return False
    meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    if meta.get("exclude_from_group_norm") is True:
        return False
    if meta.get("infra_api_error") is True:
        return False
    if "has_verdict" in meta and meta.get("has_verdict") is not True:
        return False
    return True


def _pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n < k or k <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _compute_tc03_observability_metrics(
    args: Any,
    samples: list[Sample],
    rollout_extra_metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute TC-03 Day-1 observability metrics:
    - split raw vs post-filter ``raw_mean_reward`` / ``post_filter_mean_reward`` / ``mean_reward``
    - split ``raw_per_bench_reward/<bench>`` / ``post_filter_per_bench_reward/<bench>`` / ``per_bench_reward/<bench>``
    - ``raw_sample_count`` / ``post_filter_sample_count`` / ``filtered_sample_ratio``
    - ``zero_var_drop_rate``
    - rollout-deduplicated ``pass@1`` and ``pass@8`` (or ``pass@G``)
    - ``off_policy_lag`` / ``off_policy_lag_max`` (NEVER fabricated as 0 when weight_version is missing!)
    """
    metrics: dict[str, float] = {}
    if not samples:
        return metrics

    raw_rewards_by_rollout: dict[tuple[str, int | None, int], list[float]] = {}
    post_rewards_by_rollout: dict[tuple[str, int | None, int], list[float]] = {}
    raw_leaf_rewards: list[float] = []
    bench_by_rollout: dict[tuple[str, int | None, int], str] = {}
    group_by_rollout: dict[tuple[str, int | None, int], Any] = {}
    lags: list[float] = []
    has_numeric_weight_version = False
    post_sample_count = 0

    use_metadata_reward = bool(samples[0].metadata and "raw_reward" in samples[0].metadata)
    for position, sample in enumerate(samples):
        rkey = _get_rollout_key(sample, position)
        group_by_rollout.setdefault(rkey, getattr(sample, "group_index", None))
        raw_reward = sample.metadata["raw_reward"] if use_metadata_reward else sample.get_reward_value(args)
        is_post = _is_post_filter_sample(sample)
        if is_post:
            post_sample_count += 1
        if isinstance(raw_reward, Number) and not isinstance(raw_reward, bool):
            fval = float(raw_reward)
            if math.isfinite(fval):
                raw_leaf_rewards.append(fval)
                raw_rewards_by_rollout.setdefault(rkey, []).append(fval)
                if is_post:
                    post_rewards_by_rollout.setdefault(rkey, []).append(fval)
        bench = _extract_benchmark_name(sample)
        if bench is not None and rkey not in bench_by_rollout:
            bench_by_rollout[rkey] = bench

        meta = sample.metadata if isinstance(sample.metadata, dict) else {}
        if isinstance(meta.get("off_policy_lag"), Number) and not isinstance(meta.get("off_policy_lag"), bool):
            lags.append(float(meta["off_policy_lag"]))
            has_numeric_weight_version = True
        else:
            for call in getattr(sample, "weight_versions", ()) or ():
                if (plag := getattr(call, "prefill_lag", None)) is not None:
                    lags.append(float(plag))
                    has_numeric_weight_version = True
        if not has_numeric_weight_version:
            spans = getattr(sample, "all_weight_version_spans", None) or ()
            if compute_numeric_versions_of_spans(spans):
                has_numeric_weight_version = True

    extra = rollout_extra_metrics or {}
    raw_means = {rkey: sum(vals) / len(vals) for rkey, vals in raw_rewards_by_rollout.items() if vals}
    post_means = {rkey: sum(vals) / len(vals) for rkey, vals in post_rewards_by_rollout.items() if vals}

    metrics["raw_sample_count"] = float(len(samples))
    metrics["post_filter_sample_count"] = float(post_sample_count)
    metrics["consumed_sample_count"] = float(post_sample_count)
    pre_dyn_cnt = extra.get("rollout/pre_dynamic_filter_sample_count")
    post_dyn_cnt = extra.get("rollout/post_dynamic_filter_sample_count")
    if isinstance(pre_dyn_cnt, Number) and not isinstance(pre_dyn_cnt, bool) and float(pre_dyn_cnt) > 0.0:
        pre_cnt_f = float(pre_dyn_cnt)
        metrics["pre_dynamic_filter_sample_count"] = pre_cnt_f
        if isinstance(post_dyn_cnt, Number) and not isinstance(post_dyn_cnt, bool) and float(post_dyn_cnt) >= 0.0:
            # Exact same-window dynamic filter ratio — strictly decoupled from async buffer backlog!
            post_dyn_f = float(post_dyn_cnt)
            metrics["post_dynamic_filter_sample_count"] = post_dyn_f
            metrics["filtered_sample_ratio"] = max(0.0, pre_cnt_f - post_dyn_f) / pre_cnt_f
        else:
            post_rollout_cnt = float(len(post_means)) if post_means else float(post_sample_count)
            metrics["filtered_sample_ratio"] = max(0.0, pre_cnt_f - post_rollout_cnt) / pre_cnt_f
    else:
        metrics["filtered_sample_ratio"] = float(len(samples) - post_sample_count) / float(len(samples))

    if raw_leaf_rewards:
        metrics["raw_leaf_mean_reward"] = sum(raw_leaf_rewards) / len(raw_leaf_rewards)
    if isinstance(extra.get("rollout/raw_leaf_reward_unfiltered"), Number):
        metrics["raw_leaf_mean_reward"] = float(extra["rollout/raw_leaf_reward_unfiltered"])

    # Unified rollout-deduplicated raw denominator (identical to raw_per_bench_reward/*!)
    if raw_means:
        metrics["raw_mean_reward"] = sum(raw_means.values()) / len(raw_means)
    if isinstance(extra.get("rollout/raw_reward_unfiltered"), Number):
        metrics["raw_mean_reward"] = float(extra["rollout/raw_reward_unfiltered"])

    if post_means:
        metrics["post_filter_mean_reward"] = sum(post_means.values()) / len(post_means)
        metrics["mean_reward"] = metrics["post_filter_mean_reward"]
    elif "raw_mean_reward" in metrics:
        metrics["mean_reward"] = metrics["raw_mean_reward"]

    # Same pre-filter window per-bench raw means when MetricGatherer populated them; fallback to in-batch raw means.
    raw_per_bench_prefix = "rollout/raw_per_bench_reward_unfiltered/"
    unfiltered_benches = {
        k[len(raw_per_bench_prefix) :]: float(v)
        for k, v in extra.items()
        if k.startswith(raw_per_bench_prefix) and isinstance(v, Number) and not isinstance(v, bool)
    }
    raw_per_bench: dict[str, list[float]] = {}
    for rkey, rval in raw_means.items():
        if rkey in bench_by_rollout:
            raw_per_bench.setdefault(bench_by_rollout[rkey], []).append(rval)
    if unfiltered_benches:
        for bench, val in sorted(unfiltered_benches.items()):
            metrics[f"raw_per_bench_reward/{bench}"] = val
    else:
        for bench, vals in sorted(raw_per_bench.items()):
            metrics[f"raw_per_bench_reward/{bench}"] = sum(vals) / len(vals)

    post_per_bench: dict[str, list[float]] = {}
    for rkey, rval in post_means.items():
        if rkey in bench_by_rollout:
            post_per_bench.setdefault(bench_by_rollout[rkey], []).append(rval)
    for bench, vals in sorted(post_per_bench.items()):
        val = sum(vals) / len(vals)
        metrics[f"post_filter_per_bench_reward/{bench}"] = val
        metrics[f"per_bench_reward/{bench}"] = val
    for bench, vals in sorted(raw_per_bench.items()):
        if f"per_bench_reward/{bench}" not in metrics:
            metrics[f"per_bench_reward/{bench}"] = sum(vals) / len(vals)

    # Explicitly named post-filter complete-group pass@1 and pass@G (e.g. post_filter_complete_group_pass@8)
    # so it is NEVER confused with raw unfiltered 3-pack benchmark pass rate.
    group_rollouts: dict[Any, list[float]] = {}
    for rkey, rval in post_means.items():
        gidx = group_by_rollout.get(rkey)
        if gidx is not None:
            group_rollouts.setdefault(gidx, []).append(rval)
    if group_rollouts:
        pass1_vals = [
            _pass_at_k_unbiased(len(rvals), sum(1 for r in rvals if r >= 1.0 - 1e-9), 1)
            for rvals in group_rollouts.values()
            if len(rvals) >= 1
        ]
        if pass1_vals:
            metrics["post_filter_pass@1"] = sum(pass1_vals) / len(pass1_vals)
        n_per_prompt = int(getattr(args, "n_samples_per_prompt", 8) or 8)
        if n_per_prompt > 1:
            pass_g_vals = [
                _pass_at_k_unbiased(len(rvals), sum(1 for r in rvals if r >= 1.0 - 1e-9), n_per_prompt)
                for rvals in group_rollouts.values()
                if len(rvals) >= n_per_prompt
            ]
            if pass_g_vals:
                metrics[f"post_filter_complete_group_pass@{n_per_prompt}"] = sum(pass_g_vals) / len(pass_g_vals)

    # Prefer dynamic-filter zero-std drop ratio when available; otherwise fall back to in-batch zero_std fraction.
    drop_zero_std = 0.0
    for k, v in extra.items():
        if isinstance(v, Number) and ("zero_std" in k or "all_one" in k or "all_zero" in k) and "drop" in k:
            drop_zero_std += float(v)
    kept_groups = len(group_by(samples, lambda s: s.group_index))
    if drop_zero_std > 0.0 and (kept_groups + drop_zero_std) > 0:
        metrics["zero_var_drop_rate"] = drop_zero_std / (kept_groups + drop_zero_std)
    else:
        zero_std_info = _compute_zero_std_metrics(args, samples)
        metrics["zero_var_drop_rate"] = float(zero_std_info.get("zero_std/percentage", 0.0))

    # Do NOT fabricate 0.0 for missing weight_version / off_policy_lag!
    metrics["weight_version_observed"] = 1.0 if has_numeric_weight_version else 0.0
    if lags:
        metrics["off_policy_lag"] = sum(lags) / len(lags)
        metrics["off_policy_lag_max"] = max(lags)
        metrics["off_policy_lag_observed"] = 1.0
    elif isinstance(extra.get("off_policy_lag"), Number):
        metrics["off_policy_lag"] = float(extra["off_policy_lag"])
        metrics["off_policy_lag_max"] = float(extra.get("off_policy_lag_max", extra["off_policy_lag"]))
        metrics["off_policy_lag_observed"] = 1.0
    else:
        metrics["off_policy_lag_observed"] = 0.0

    return metrics


def build_step_wall_time_metrics(
    *,
    rollout_secs: float,
    train_secs: float,
    sync_secs: float,
    save_secs: float = 0.0,
    release_secs: float = 0.0,
    eval_secs: float = 0.0,
    total_wall_secs: float | None = None,
) -> dict[str, float]:
    """Build TC-03 per-step wall-clock breakdown metrics (rollout / train / release / sync / save / eval / overhead / total)."""
    r_s = max(0.0, float(rollout_secs))
    t_s = max(0.0, float(train_secs))
    rel_s = max(0.0, float(release_secs))
    s_s = max(0.0, float(sync_secs))
    sv_s = max(0.0, float(save_secs))
    ev_s = max(0.0, float(eval_secs))
    parts_sum = r_s + t_s + rel_s + s_s + sv_s + ev_s
    wall = max(parts_sum, float(total_wall_secs)) if total_wall_secs is not None else parts_sum
    return {
        "perf/step_wall_time": wall,
        "perf/step_rollout_time": r_s,
        "perf/step_train_time": t_s,
        "perf/step_release_time": rel_s,
        "perf/step_sync_time": s_s,
        "perf/step_save_time": sv_s,
        "perf/step_eval_time": ev_s,
        "perf/step_overhead_time": max(0.0, wall - parts_sum),
    }


def _compute_metrics_from_samples(args, samples):
    response_lengths = [sample.effective_response_length for sample in samples]

    log_dict = {}
    log_dict |= _compute_training_sample_metrics(args, samples)
    log_dict |= _compute_episode_response_length_metrics(samples)
    log_dict |= dict_add_prefix(compute_statistics(response_lengths), "response_len/")
    log_dict |= _compute_zero_std_metrics(args, samples)
    log_dict |= _compute_spec_metrics(args, samples)
    log_dict |= _compute_prefix_cache_metrics(args, samples)
    log_dict |= _compute_reward_cat_metrics(args, samples)
    log_dict["repetition_frac"] = np.mean([int(has_repetition(s.response)) for s in samples]).item()
    log_dict["truncated_ratio"] = np.mean([int(s.status == Sample.Status.TRUNCATED) for s in samples]).item()

    log_dict |= _compute_weight_version_span_metrics(
        samples,
        spans_of_sample=lambda sample: sample.all_weight_version_spans,
        prefix="weight_version/",
    )
    log_dict |= _compute_weight_version_span_metrics(
        samples,
        spans_of_sample=lambda sample: sample.all_prefill_weight_version_spans,
        prefix="weight_version/prefill_",
    )
    log_dict |= _compute_prefill_lag_metrics(samples)
    if args.ci_test and args.ci_assert_prefill_lag_max is not None:
        _assert_prefill_lag_metrics(metrics=log_dict, bound=args.ci_assert_prefill_lag_max)

    tito_vals = [s.metadata.get("tito_session_mismatch") for s in samples]
    tito_vals = [v for v in tito_vals if v is not None]
    if tito_vals:
        session_server_version = "v1" if args.use_session_server is True else args.use_session_server
        assert session_server_version in ("v1", "v2"), "TITO metrics require session server v1 or v2"
        metric_prefix = f"tito_session_mismatch_rate/{session_server_version}"
        log_dict[metric_prefix] = np.mean([len(v) > 0 for v in tito_vals]).item()
        for mtype in ("special_token_count", "special_token_type", "non_assistant_text", "assistant_text"):
            log_dict[f"{metric_prefix}/{mtype}"] = np.mean(
                [any(m.get("type") == mtype for m in v) for v in tito_vals]
            ).item()
        if args.ci_test:
            strict_thresholds = {
                "special_token_count": args.ci_tito_special_token_count_threshold,
                "special_token_type": 0,
                "non_assistant_text": 0,
            }
            for strict_type, threshold in strict_thresholds.items():
                rate = log_dict.get(f"{metric_prefix}/{strict_type}", 0)
                assert (
                    rate <= threshold
                ), f"{metric_prefix}/{strict_type}={rate:.4f} exceeds {threshold} — this indicates a bug in the TITO algorithm or chat template. Please check your tito model and chat template."
            # assistant_text mismatch is non-critical: assistant tokens are inherited
            # from the pretokenized prefix and may differ from canonical tokenization.

    return log_dict


def _get_rollout_key(sample: Sample, position: int) -> tuple[str, int | None, int]:
    if sample.rollout_id is not None:
        return ("rollout", sample.group_index, sample.rollout_id)
    if sample.index is not None:
        return ("sample", sample.group_index, sample.index)
    return ("position", sample.group_index, position)


def _compute_episode_response_length_metrics(samples: list[Sample]) -> dict[str, float]:
    """Aggregate trainable and total response tokens per original rollout.

    Session compaction can split one rollout into several training samples.
    Sibling samples share a rollout ID, so their lengths are summed before
    computing batch-level statistics. Effective lengths count only trainable
    tokens; total lengths count both masked and unmasked tokens in every sample.
    """
    effective_lengths_by_rollout: dict[tuple[str, int | None, int], int] = {}
    total_lengths_by_rollout: dict[tuple[str, int | None, int], int] = {}
    for position, sample in enumerate(samples):
        rollout_key = _get_rollout_key(sample, position)
        effective_response_length = 0 if sample.remove_sample else sample.effective_response_length
        effective_lengths_by_rollout[rollout_key] = (
            effective_lengths_by_rollout.get(rollout_key, 0) + effective_response_length
        )
        total_lengths_by_rollout[rollout_key] = total_lengths_by_rollout.get(rollout_key, 0) + sample.response_length

    if not effective_lengths_by_rollout:
        return {}

    log_dict = dict_add_prefix(
        compute_statistics(list(effective_lengths_by_rollout.values())),
        "episode_response_length/",
    )
    log_dict["episode_total_response_length/mean"] = np.mean(list(total_lengths_by_rollout.values())).item()
    return log_dict


def _compute_weight_version_span_metrics(
    samples: list[Sample],
    *,
    spans_of_sample: Callable[[Sample], list[WeightVersionSpan]],
    prefix: str,
) -> dict[str, float]:
    spans_by_sample = [spans_of_sample(sample) for sample in samples]
    oldest_versions = [
        version
        for spans in spans_by_sample
        if (version := min(compute_numeric_versions_of_spans(spans), default=None)) is not None
    ]
    if not oldest_versions:
        return {}

    log_dict = dict_add_prefix(compute_statistics(oldest_versions), prefix)
    mixed = sum(1 for spans in spans_by_sample if len({span.version for span in spans}) > 1)
    log_dict[f"{prefix}mixed_version_ratio"] = mixed / len(samples)
    return log_dict


def _compute_prefill_lag_metrics(samples: list[Sample]) -> dict[str, float]:
    comparable = [
        (call, lag) for sample in samples for call in sample.weight_versions if (lag := call.prefill_lag) is not None
    ]
    if not comparable:
        return {}

    prompt_tokens = sum(
        prefill_span.abs_end - prefill_span.abs_start for call, _ in comparable for prefill_span in call.prefill_spans
    )
    stale_tokens = sum(
        prefill_span.abs_end - prefill_span.abs_start
        for call, _ in comparable
        for prefill_span in call.prefill_spans
        if int(prefill_span.version) < call.max_decode_version
    )
    return {
        "weight_version/prefill_stale_token_ratio": stale_tokens / prompt_tokens,
        "weight_version/prefill_lag_max": max(lag for _, lag in comparable),
    }


def _assert_prefill_lag_metrics(*, metrics: dict[str, float], bound: int) -> None:
    lag = metrics.get("weight_version/prefill_lag_max")
    stale_ratio = metrics.get("weight_version/prefill_stale_token_ratio")
    assert lag is not None and stale_ratio is not None, f"CI requires prompt KV lag and stale-token metrics: {metrics}"
    assert 0 <= lag <= bound, f"prompt KV lag metric {lag} exceeds the expected range [0, {bound}]"
    assert 0 <= stale_ratio <= 1, f"prompt KV stale-token ratio {stale_ratio} is outside [0, 1]"
    assert lag != 0 or stale_ratio == 0, f"zero prompt KV lag must have zero stale-token ratio, got {stale_ratio}"


def _compute_training_sample_metrics(args: Any, samples: list[Sample]) -> dict[str, float | int]:
    """Count training rows and average raw reward with equal weight per rollout.

    Session compaction can turn one rollout into several training samples. The
    sample count includes every resulting row, while the reward first averages
    sibling rows that share a rollout ID so long rollouts do not receive more
    metric weight merely because they produced more samples.
    """
    rewards_by_rollout: dict[tuple[str, int | None, int], list[float]] = {}
    use_metadata_reward = bool(samples and samples[0].metadata and "raw_reward" in samples[0].metadata)
    for position, sample in enumerate(samples):
        rollout_key = _get_rollout_key(sample, position)

        raw_reward = sample.metadata["raw_reward"] if use_metadata_reward else sample.get_reward_value(args)
        if isinstance(raw_reward, Number):
            rewards_by_rollout.setdefault(rollout_key, []).append(raw_reward)

    rollout_rewards = [sum(rewards) / len(rewards) for rewards in rewards_by_rollout.values()]
    return {
        "num_training_samples": len(samples),
        "episode_raw_reward": sum(rollout_rewards) / len(rollout_rewards) if rollout_rewards else 0.0,
    }


def _compute_perf_metrics_from_samples(args, samples, rollout_time):
    non_generation_time = [sample.non_generation_time for sample in samples]

    log_dict = {}
    log_dict["rollout_time"] = rollout_time
    if max(non_generation_time) > 0:
        log_dict |= dict_add_prefix(compute_statistics(non_generation_time), "non_generation_time/")

    def token_perf(response_lengths, non_generation_time, key=""):
        if not response_lengths or rollout_time <= 0:
            return
        max_response_length = max(response_lengths)
        total_tokens = sum(response_lengths)
        log_dict[f"{key}tokens_per_sec"] = total_tokens / rollout_time
        gpu_count = getattr(getattr(args, "inference_runtime_mut_state", None), "gpu_count", 0)
        if gpu_count:
            log_dict[f"{key}tokens_per_gpu_per_sec"] = total_tokens / rollout_time / gpu_count
        log_dict[f"longest_{key}sample_tokens_per_sec"] = max_response_length / rollout_time

        if max(non_generation_time) == 0:
            return

        non_generation_time = [
            t for t, length in zip(non_generation_time, response_lengths, strict=True) if length == max_response_length
        ]
        mean_non_generation_time = sum(non_generation_time) / len(non_generation_time)

        log_dict[f"longest_{key}sample_non_generation_time"] = mean_non_generation_time
        if rollout_time > mean_non_generation_time:
            log_dict[f"longest_{key}sample_tokens_per_sec_without_non_generation"] = max_response_length / (
                rollout_time - mean_non_generation_time
            )

    token_perf([sample.response_length for sample in samples], non_generation_time, key="")
    token_perf([sample.effective_response_length for sample in samples], non_generation_time, key="effective_")

    return log_dict


def _compute_zero_std_metrics(args, all_samples: list[Sample]):
    # only compute in GRPO-like algorithms where one prompt has multiple responses
    if args.advantage_estimator == "ppo":
        return {}

    def _is_zero_std(samples: list[Sample]):
        rewards = [sample.get_reward_value(args) for sample in samples]
        return len(rewards) == 0 or all(rewards[0] == r for r in rewards)

    all_sample_groups = group_by(all_samples, lambda s: s.group_index)
    interesting_sample_groups = [g for g in all_sample_groups.values() if _is_zero_std(g)]

    uniform_rewards = [g[0].get_reward_value(args) for g in interesting_sample_groups]
    interesting_rewards = [str(round(reward, 1)) for reward in uniform_rewards]

    counts = {reward: len(items) for reward, items in group_by(interesting_rewards).items()}
    log_dict = {f"zero_std/count_{reward}": count for reward, count in counts.items()}

    # Percentages over total groups, so "too hard" (all-0) and "too easy"
    # (all-1) rates are comparable across runs without needing to know the
    # rollout batch size.
    total_groups = len(all_sample_groups)
    if total_groups > 0:
        log_dict["zero_std/all_zero_percentage"] = sum(1 for reward in uniform_rewards if reward == 0) / total_groups
        log_dict["zero_std/all_one_percentage"] = sum(1 for reward in uniform_rewards if reward == 1) / total_groups
        log_dict["zero_std/percentage"] = len(uniform_rewards) / total_groups

    return log_dict


def _compute_spec_metrics(args, all_samples: list[Sample]):
    if args.sglang.common_value("speculative_algorithm") is None:
        return {}
    carriers = {}
    spec_infos = []
    for sample in all_samples:
        carrier = sample.metadata.get(SESSION_ROLLOUT_METRICS_KEY)
        if carrier is None:
            spec_infos.append(sample.spec_info)
        else:
            carriers[carrier["session_id"]] = carrier
    spec_infos.extend(Sample.SpecInfo.from_dict(carrier["metrics"]["spec_info"]) for carrier in carriers.values())
    num_correct_drafts = sum(info.spec_num_correct_drafts for info in spec_infos)
    num_proposed_drafts = sum(info.spec_num_proposed_drafts for info in spec_infos)
    spec_verify_ct = sum(info.spec_verify_ct for info in spec_infos)
    completion_tokens = sum(info.completion_tokens for info in spec_infos)
    return {
        "spec_accept_rate": num_correct_drafts / num_proposed_drafts if num_proposed_drafts > 0 else 0.0,
        "spec_accept_length": completion_tokens / spec_verify_ct if spec_verify_ct > 0 else 0.0,
    }


def _compute_prefix_cache_metrics(args, all_samples: list[Sample]):
    num_samples = len(all_samples)
    metrics = {}
    total_cached_tokens = sum(sample.prefix_cache_info.cached_tokens for sample in all_samples)
    total_prompt_tokens = sum(sample.prefix_cache_info.total_prompt_tokens for sample in all_samples)

    metrics["prefix_cache_hit_rate"] = total_cached_tokens / total_prompt_tokens if total_prompt_tokens > 0 else 0.0
    metrics["avg_cached_tokens_per_sample"] = total_cached_tokens / num_samples
    return metrics


def _compute_reward_cat_metrics(args, all_samples: list[Sample]):
    reward_cat_key = args.log_reward_category
    if reward_cat_key is None:
        return {}

    samples_of_reward_cat = group_by(all_samples, lambda s: s.reward[reward_cat_key])

    return {f"error_cat/{reward_cat}": len(s) / len(all_samples) for reward_cat, s in samples_of_reward_cat.items()}


def _compute_passrate_from_samples(args, all_samples: list[Sample]) -> dict[str, float]:
    """Compute pass@k metrics from samples using group_index for correct grouping.

    Unlike the trainer-side log_passrate (which assumed a flat reward array with
    contiguous groups of n_samples_per_prompt), this groups samples by their
    group_index field and computes pass@k over complete groups only. This is
    robust to filtering that may remove individual samples from a group —
    incomplete groups are excluded from the estimate rather than skewing it
    or crashing the reshape.

    Called on the rollout side (before convert_samples_to_train_data), so
    normally all samples are present and every group is complete.
    """
    group_size = args.n_samples_per_prompt
    if group_size <= 1:
        return {}

    groups = group_by(all_samples, lambda s: s.group_index)
    completed_groups = [g for g in groups.values() if len(g) == group_size]
    if len(completed_groups) < len(groups):
        logger.warning(
            f"pass@k: excluding {len(groups) - len(completed_groups)}/{len(groups)} incomplete groups (fewer than n_samples_per_prompt={group_size} samples)."
        )
    if not completed_groups:
        return {}

    flat_rewards = [sample.get_reward_value(args) for group in completed_groups for sample in group]

    return compute_pass_rate(
        flat_rewards=flat_rewards,
        group_size=group_size,
    )
