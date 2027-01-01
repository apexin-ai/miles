import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

from miles.utils.types import Sample


@dataclass
class FilterOutput:
    keep: bool
    reason: str | None = None


DynamicFilterOutput = FilterOutput


def iter_samples(group: list[Sample | list[Sample]]) -> Iterator[Sample]:
    for sample in group:
        if isinstance(sample, list):
            yield from sample
        else:
            yield sample


def call_dynamic_filter(fn, args, samples: list[Sample | list[Sample]], **kwargs):
    if fn is None:
        return FilterOutput(keep=True)

    output = fn(args, samples, **kwargs)

    # compatibility for legacy version
    if not isinstance(output, FilterOutput):
        output = FilterOutput(keep=output)

    return output


class MetricGatherer:
    def __init__(self):
        self._dynamic_filter_drop_reason_count = defaultdict(lambda: 0)
        self._unfiltered_rollout_reward_sum = 0.0
        self._unfiltered_rollout_reward_count = 0
        self._post_dynamic_filter_rollout_count = 0
        self._pending_group_rollout_count = 0
        self._unfiltered_leaf_reward_sum = 0.0
        self._unfiltered_leaf_reward_count = 0
        self._unfiltered_bench_reward_sum = defaultdict(float)
        self._unfiltered_bench_reward_count = defaultdict(int)

    @staticmethod
    def _rollout_key(sample: Sample, position: int) -> tuple[str, int | None, int | str]:
        meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        for k in ("session_id", "campaign_id"):
            val = meta.get(k)
            if val is not None and str(val).strip():
                return (k, getattr(sample, "group_index", None), str(val))
        if getattr(sample, "rollout_id", None) is not None:
            return ("rollout", getattr(sample, "group_index", None), sample.rollout_id)
        if getattr(sample, "index", None) is not None:
            return ("sample", getattr(sample, "group_index", None), sample.index)
        return ("position", getattr(sample, "group_index", None), position)

    @staticmethod
    def _bench_key(sample: Sample) -> str | None:
        import re as _re

        meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
        for key in ("benchmark", "bench", "benchmark_name", "source", "dataset"):
            val = meta.get(key)
            if isinstance(val, str) and val.strip():
                cleaned = _re.sub(r"[^A-Za-z0-9._-]+", "_", val.strip()).strip("_")
                return cleaned or "unknown"
        return None

    def _flush_pending_group_as_kept(self) -> None:
        if self._pending_group_rollout_count > 0:
            self._post_dynamic_filter_rollout_count += self._pending_group_rollout_count
            self._pending_group_rollout_count = 0

    def on_group_before_dynamic_filter(self, args: argparse.Namespace, group: list) -> None:
        self._flush_pending_group_as_kept()
        by_rollout: dict[tuple[str, int | None, int | str], list[float]] = {}
        bench_by_rollout: dict[tuple[str, int | None, int | str], str] = {}
        for position, sample in enumerate(_iter_group_samples(group)):
            if sample.reward is None:
                continue
            if not args.reward_key and isinstance(sample.reward, dict):
                continue
            if (value := sample.get_reward_value(args)) is None:
                continue
            fval = float(value)
            self._unfiltered_leaf_reward_sum += fval
            self._unfiltered_leaf_reward_count += 1
            rkey = self._rollout_key(sample, position)
            by_rollout.setdefault(rkey, []).append(fval)
            bkey = self._bench_key(sample)
            if bkey is not None and rkey not in bench_by_rollout:
                bench_by_rollout[rkey] = bkey
        for rkey, vals in by_rollout.items():
            rmean = sum(vals) / len(vals)
            self._unfiltered_rollout_reward_sum += rmean
            self._unfiltered_rollout_reward_count += 1
            if rkey in bench_by_rollout:
                bkey = bench_by_rollout[rkey]
                self._unfiltered_bench_reward_sum[bkey] += rmean
                self._unfiltered_bench_reward_count[bkey] += 1
        self._pending_group_rollout_count = len(by_rollout)

    def on_group_after_dynamic_filter(self, kept: bool) -> None:
        if kept:
            self._flush_pending_group_as_kept()
        else:
            self._pending_group_rollout_count = 0

    def on_dynamic_filter_drop(self, reason: str | None):
        if self._pending_group_rollout_count > 0:
            self._pending_group_rollout_count = 0
        if not reason:
            return
        self._dynamic_filter_drop_reason_count[reason] += 1

    def collect(self):
        self._flush_pending_group_as_kept()
        metrics = {
            f"rollout/dynamic_filter/drop_{reason}": count
            for reason, count in self._dynamic_filter_drop_reason_count.items()
        }
        if self._unfiltered_rollout_reward_count:
            metrics["rollout/raw_reward_unfiltered"] = (
                self._unfiltered_rollout_reward_sum / self._unfiltered_rollout_reward_count
            )
            metrics["rollout/pre_dynamic_filter_sample_count"] = float(self._unfiltered_rollout_reward_count)
            metrics["rollout/post_dynamic_filter_sample_count"] = float(self._post_dynamic_filter_rollout_count)
        if self._unfiltered_leaf_reward_count:
            metrics["rollout/raw_leaf_reward_unfiltered"] = (
                self._unfiltered_leaf_reward_sum / self._unfiltered_leaf_reward_count
            )
            metrics["rollout/pre_dynamic_filter_leaf_count"] = float(self._unfiltered_leaf_reward_count)
        for bkey, cnt in sorted(self._unfiltered_bench_reward_count.items()):
            if cnt > 0:
                metrics[f"rollout/raw_per_bench_reward_unfiltered/{bkey}"] = (
                    self._unfiltered_bench_reward_sum[bkey] / cnt
                )
        return metrics


def _iter_group_samples(group: list) -> Iterator[Sample]:
    for item in group:
        if isinstance(item, list):
            yield from item
        else:
            yield item
