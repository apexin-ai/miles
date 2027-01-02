"""Unit tests for FullyAsyncRolloutFn LPT dual-pool strict ultra-long slot cap."""

from __future__ import annotations

import asyncio
from collections import deque
from types import SimpleNamespace

import pytest

from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn
from miles.utils.types import Sample


class _FakeDataSource:
    def __init__(self, groups: list[list[Sample]]):
        self.dataset = groups
        self._cursor = 0

    def get_samples(self, n: int) -> list[list[Sample]]:
        out = []
        for _ in range(n):
            grp = self.dataset[self._cursor % len(self.dataset)]
            self._cursor += 1
            out.append([Sample(index=s.index, prompt=s.prompt, label=s.label, metadata=dict(s.metadata)) for s in grp])
        return out


def _make_group(idx: int, task_id: str, hours: float, bench: str = "terminal_bench_40", n: int = 8) -> list[Sample]:
    return [
        Sample(
            index=idx * 100 + k,
            prompt=f"prompt-{task_id}",
            label=task_id,
            metadata={
                "instance_id": task_id,
                "benchmark": bench,
                "expert_time_estimate_hours": hours,
                "verifier_timeout_sec": 300.0,
            },
        )
        for k in range(n)
    ]


def _build_lpt_rollout_fn(
    groups: list[list[Sample]],
    *,
    budget_groups: int = 30,
    long_frac: float = 0.35,
    long_slot_frac: float = 0.33,
    short_order: str = "spt",
) -> FullyAsyncRolloutFn:
    fn = object.__new__(FullyAsyncRolloutFn)
    fn.args = SimpleNamespace(
        async_max_concurrent_samples=budget_groups * 8,
        n_samples_per_prompt=8,
        rollout_batch_size=budget_groups,
    )
    fn.data_source = _FakeDataSource(groups)
    fn._retry_buffer = deque()
    fn._lpt_enabled = True
    fn._lpt_long_frac = long_frac
    fn._lpt_long_slot_frac = long_slot_frac
    fn._lpt_short_order = short_order
    fn._lpt_dedup_inflight = True
    fn._lpt_ema_alpha = 0.3
    fn._lpt_long_queue = deque()
    fn._lpt_short_queue = deque()
    fn._lpt_long_task_ids = set()
    fn._lpt_in_flight_tasks = set()
    fn._lpt_task_meta = {}
    fn._lpt_ema_sec = {}
    fn._lpt_prior_sec = {}
    fn._lpt_completed_count = 0
    fn._retire_all_one_enabled = False
    fn._retired_all_one_tasks = set()
    fn._curriculum_controller = None
    fn._curriculum_controller_loader = None
    fn._curriculum_exhausted_reason = None
    return fn


def test_lpt_strict_ultra_long_cap_and_fast_first_short_lane():
    """Initial 30-group wave must cap ultra-long tasks at <= floor(30 * 0.33) = 9 and run fast tasks in the remaining 21 slots."""
    # Realistic 133-task distribution mirroring tb4_tbsci_cpu133.jsonl (0.75h..600h).
    hours_list = (
        [0.75, 0.75, 1.0, 1.5, 1.5, 2.0] * 5  # 30 fast tasks (<=2h)
        + [3.0, 4.0, 5.0, 6.0] * 14  # 56 medium tasks (3-6h)
        + [8.0, 12.0, 16.0, 24.0, 32.0, 40.0, 60.0, 80.0, 600.0] * 5  # 45 long/ultra-long tasks
        + [10.0, 20.0]
    )
    assert len(hours_list) == 133
    groups = [_make_group(i, f"task-{i:03d}", h) for i, h in enumerate(hours_list)]

    fn = _build_lpt_rollout_fn(groups, budget_groups=30, long_frac=0.35, long_slot_frac=0.33, short_order="spt")

    picked_lanes = []
    picked_short_hours = []
    picked_long_hours = []

    for step in range(30):
        grp, lane = fn._lpt_pick_next_group()
        tid = fn._group_task_id(grp)
        fake_task = object()
        fn._lpt_in_flight_tasks.add(tid)
        fn._lpt_task_meta[fake_task] = (tid, lane, float(step))
        picked_lanes.append(lane)
        hrs = grp[0].metadata["expert_time_estimate_hours"]
        if lane == "long":
            picked_long_hours.append(hrs)
        else:
            picked_short_hours.append(hrs)

    # Strict cap: floor(30 * 0.33) == 9 long groups (30%), 21 fast/medium groups (70%).
    assert picked_lanes.count("long") == 9
    assert picked_lanes.count("short") == 21
    assert picked_lanes.count("long") / 30 <= 0.33
    # Long lane runs the longest tasks (LPT: 600h, 80h, ...).
    assert min(picked_long_hours) >= 60.0
    # Short lane runs the FASTEST tasks first (SPT: 0.75h..2.0h), never starved behind 6-8h tasks!
    assert max(picked_short_hours) <= 2.0


def test_lpt_cap_not_breached_by_retry_or_small_short_pool():
    """Neither long tasks in retry_buffer nor a saturated short pool may push long_in_flight over long_quota."""
    # 4 long tasks (50h-100h) and 4 short tasks (1h-2h), budget=10, long_slot_frac=0.30 -> quota=3.
    groups = [
        _make_group(0, "long-0", 100.0),
        _make_group(1, "long-1", 80.0),
        _make_group(2, "long-2", 60.0),
        _make_group(3, "long-3", 50.0),
        _make_group(4, "short-0", 1.0),
        _make_group(5, "short-1", 1.5),
        _make_group(6, "short-2", 2.0),
        _make_group(7, "short-3", 2.5),
    ]
    fn = _build_lpt_rollout_fn(groups, budget_groups=10, long_frac=0.5, long_slot_frac=0.30, short_order="spt")
    fn._lpt_refill_queues()
    # Put an extra long task in retry_buffer to verify it cannot bypass long_quota.
    fn._retry_buffer.append(_make_group(99, "long-3", 50.0))

    for step in range(10):
        grp, lane = fn._lpt_pick_next_group()
        tid = fn._group_task_id(grp)
        fn._lpt_in_flight_tasks.add(tid)
        fn._lpt_task_meta[object()] = (tid, lane, float(step))

    long_in_flight = sum(1 for _, lane, _ in fn._lpt_task_meta.values() if lane == "long")
    assert long_in_flight == 3
    assert long_in_flight <= int(10 * 0.30)


def test_lpt_zero_long_slot_frac_allows_zero_long_tasks():
    groups = [_make_group(0, "long-0", 100.0), _make_group(1, "short-0", 1.0), _make_group(2, "short-1", 2.0)]
    fn = _build_lpt_rollout_fn(groups, budget_groups=2, long_frac=0.33, long_slot_frac=0.0, short_order="spt")
    for step in range(2):
        grp, lane = fn._lpt_pick_next_group()
        tid = fn._group_task_id(grp)
        fn._lpt_in_flight_tasks.add(tid)
        fn._lpt_task_meta[object()] = (tid, lane, float(step))
    assert all(lane == "short" for _, lane, _ in fn._lpt_task_meta.values())


def _make_calibrated_group(
    idx: int,
    task_id: str,
    hours: float,
    calibration: dict | None = None,
    *,
    bench: str = "deepswe_11_cc",
    n: int = 8,
) -> list[Sample]:
    meta = {
        "instance_id": task_id,
        "benchmark": bench,
        "expert_time_estimate_hours": hours,
        "verifier_timeout_sec": 300.0,
    }
    if calibration is not None:
        meta["calibration"] = dict(calibration)
    return [
        Sample(index=idx * 100 + k, prompt=f"prompt-{task_id}", label=task_id, metadata=dict(meta))
        for k in range(n)
    ]


def test_lpt_calibrated_golden_tasks_strictly_precede_uncalibrated_under_spt():
    """Pre-calibrated golden mixed tasks (offline tier OR live bonus_live_pass_rate) must
    strictly precede shorter uncalibrated tasks under short_order='spt', while preserving
    the strict long_slot_frac cap and putting dormant/retired tasks last.
    """
    groups = [
        # Ultra-long lane candidates (top 2 of 8 with long_frac=0.25)
        _make_calibrated_group(0, "long-uncal", 80.0, None),
        _make_calibrated_group(
            1, "long-golden", 60.0, {"tier": "golden_core_3_5", "pass_rate": 0.5, "valid_n": 8}
        ),
        # Short/medium lane candidates (bottom 6): uncalibrated tasks are MUCH shorter (0.05h)
        # than proven golden tasks (1.5h..2.0h) — old SPT let uncalibrated easy tasks cut ahead!
        _make_calibrated_group(2, "short-uncal-fast-1", 0.05, {"tier": "incomplete_infra", "valid_n": 0}),
        _make_calibrated_group(3, "short-uncal-fast-2", 0.06, None),
        _make_calibrated_group(
            4, "short-dormant", 0.04, {"tier": "dormant_all_zero", "pass_rate": 0.0, "valid_n": 8}
        ),
        _make_calibrated_group(
            5, "short-edge-1-7", 1.0, {"tier": "edge_mixed_1_7", "pass_rate": 0.125, "valid_n": 8}
        ),
        _make_calibrated_group(
            6, "short-golden-outer", 1.5, {"tier": "golden_outer_2_6", "pass_rate": 0.75, "valid_n": 8}
        ),
        _make_calibrated_group(
            7,
            "short-live-golden-core",
            2.0,
            {"tier": "incomplete_infra", "valid_n": 0, "bonus_live_pass_rate": 0.5, "bonus_live_valid_n": 8},
        ),
    ]
    fn = _build_lpt_rollout_fn(groups, budget_groups=8, long_frac=0.25, long_slot_frac=0.25, short_order="spt")
    fn._lpt_prioritize_calibrated = True
    fn._lpt_refill_queues()

    long_ids = [fn._group_task_id(g) for g in fn._lpt_long_queue]
    short_ids = [fn._group_task_id(g) for g in fn._lpt_short_queue]

    # Long lane preserves capacity partition (only the 2 ultra-long tasks), golden first!
    assert long_ids == ["deepswe_11_cc:long-golden", "deepswe_11_cc:long-uncal"]
    # Short lane: golden_core (live 4/8) -> golden_outer (6/8) -> edge_mixed (1/8) -> uncalibrated (SPT) -> dormant!
    assert short_ids == [
        "deepswe_11_cc:short-live-golden-core",
        "deepswe_11_cc:short-golden-outer",
        "deepswe_11_cc:short-edge-1-7",
        "deepswe_11_cc:short-uncal-fast-1",
        "deepswe_11_cc:short-uncal-fast-2",
        "deepswe_11_cc:short-dormant",
    ]


def test_lpt_prioritize_calibrated_disabled_restores_pure_spt():
    groups = [
        _make_calibrated_group(0, "long-0", 80.0, None),
        _make_calibrated_group(1, "short-uncal-fast", 0.05, None),
        _make_calibrated_group(
            2, "short-golden-slow", 2.0, {"tier": "golden_core_3_5", "pass_rate": 0.5, "valid_n": 8}
        ),
    ]
    fn = _build_lpt_rollout_fn(groups, budget_groups=3, long_frac=0.33, long_slot_frac=0.33, short_order="spt")
    fn._lpt_prioritize_calibrated = False
    fn._lpt_refill_queues()
    short_ids = [fn._group_task_id(g) for g in fn._lpt_short_queue]
    assert short_ids == ["deepswe_11_cc:short-uncal-fast", "deepswe_11_cc:short-golden-slow"]
