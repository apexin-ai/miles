import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from miles.ray.rollout.train_data_conversion import _normalize_rewards_by_rollout
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput, DefaultDataBuffer
from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn
from miles.rollout.session.core import SessionCore
from miles.utils.types import Sample


def _make_sample(idx: int, group_idx: int, reward: float | None = None) -> Sample:
    return Sample(
        index=idx,
        group_index=group_idx,
        rollout_id=idx,
        prompt=f"p-{group_idx}",
        tokens=[1, 2, 3, 4],
        response="ok",
        response_length=2,
        loss_mask=[1, 1],
        reward=reward,
        status=Sample.Status.COMPLETED if reward is not None else Sample.Status.PENDING,
        metadata={},
    )


def _make_args(**overrides):
    base = dict(
        n_samples_per_prompt=8,
        rollout_batch_size=1,
        async_data_buffer_capacity_factor=4.0,
        dynamic_sampling_filter_path=None,
        max_weight_staleness=None,
        advantage_estimator="gspo",
        grpo_std_normalization=False,
        reward_key=None,
        group_rm=False,
        rollout_seed=42,
        buffer_filter_path=None,
        async_unused_samples_handler="drop",
        rollout_sample_filter_path=None,
        async_max_concurrent_samples=16,
        rollout_global_dataset=True,
        custom_async_data_buffer_path=None,
        debug_rollout_only=True,
        debug_skip_weight_update=True,
        raw_megatron=SimpleNamespace(is_multi_policy=False),
        sglang=SimpleNamespace(common_value=lambda _k: False),
        use_kl_loss=False,
        eval_function_path=None,
        rollout_submission_granularity="sample",
        sglang_router_ip=None,
        sglang_router_port=None,
        sglang_router_policy="tiered_priority",
        router=SimpleNamespace(policy="tiered_priority", router_args={}),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_least_loaded_sticky_dp_rank_balances_and_sticks(monkeypatch):
    monkeypatch.setenv("MILES_SESSION_DP_SIZE", "8")
    monkeypatch.setenv("MILES_SESSION_DP_BALANCE", "least_loaded")
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "0")
    monkeypatch.setenv("MILES_SESSION_TIERED_DECODE", "0")

    core = SessionCore(backend=None, registry=None, config=SimpleNamespace(routing_key_header="X-SMG-Routing-Key"))
    assigned = {}
    for i in range(80):
        sid = f"sess-{i}"
        rank = core._allocate_sticky_dp_rank(sid)
        assigned[sid] = rank
        # Subsequent lookups stay 100% sticky
        assert core._sticky_dp_rank(sid) == rank

    # Exact even distribution across all 8 DP ranks
    assert core._dp_rank_counts == [10] * 8

    # Release 5 sessions from rank 3 -> new 5 sessions must refill rank 3
    rank3_sids = [sid for sid, r in assigned.items() if r == 3][:5]
    for sid in rank3_sids:
        core._release_sticky_dp_rank(sid)
    assert core._dp_rank_counts[3] == 5

    for j in range(5):
        r = core._allocate_sticky_dp_rank(f"refill-{j}")
        assert r == 3
    assert core._dp_rank_counts == [10] * 8


def test_normalize_rewards_partial_group_rloo_baseline():
    args = _make_args(grpo_std_normalization=False)

    # Chunk 1: 6 trajectories depart at step t with rewards [1, 0, 1, 0, 0, 0] -> mean = 1/3
    chunk1 = [_make_sample(i, group_idx=7, reward=r) for i, r in enumerate([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])]
    adv1 = _normalize_rewards_by_rollout(args, chunk1, [s.reward for s in chunk1], prompt_group_sizes=None)
    assert pytest.approx(adv1, abs=1e-5) == [2 / 3, -1 / 3, 2 / 3, -1 / 3, -1 / 3, -1 / 3]

    # Step t+1: ONLY the 2 late stragglers arrive (first 6 NEVER re-enter GPU!),
    # carrying the cached 4-byte CPU scalar baseline = 1/3.
    late7 = _make_sample(6, group_idx=7, reward=1.0)
    late7.metadata["partial_group_baseline"] = 1.0 / 3.0
    late8 = _make_sample(7, group_idx=7, reward=0.0)
    late8.metadata["partial_group_baseline"] = 1.0 / 3.0

    adv7 = _normalize_rewards_by_rollout(args, [late7], [1.0], prompt_group_sizes=None)
    adv8 = _normalize_rewards_by_rollout(args, [late8], [0.0], prompt_group_sizes=None)
    assert pytest.approx(adv7, abs=1e-5) == [2 / 3]
    assert pytest.approx(adv8, abs=1e-5) == [-1 / 3]


def test_partial_group_async_early_dispatch_and_zero_recompute(monkeypatch):
    monkeypatch.setenv("MILES_ASYNC_PARTIAL_GROUP_MIN_K", "6")
    monkeypatch.setenv("MILES_ASYNC_PARTIAL_GROUP_WAIT_DEGEN", "1")
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "0")

    args = _make_args(n_samples_per_prompt=8, rollout_batch_size=1)
    buf = DefaultDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=lambda *_a, **_kw: None))

    # Build minimal FullyAsyncRolloutFn without heavy GenerateState init
    fn = object.__new__(FullyAsyncRolloutFn)
    fn.args = args
    fn.state = SimpleNamespace(args=args, aborted=False, sampling_params={})
    fn._scheduler = SimpleNamespace(sample_done_callback=None)
    fn._output = buf
    fn._partial_min_k = 6
    fn._partial_wait_degen = True
    fn._partial_enabled = True

    straggler_gate = asyncio.Event()
    rewards = [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    async def fake_generate_and_rm(_state, sample, _params, evaluation=False):
        idx = sample.index
        if idx >= 6:
            await straggler_gate.wait()
        return _make_sample(idx, group_idx=0, reward=rewards[idx])

    async def _run():
        prompt_group = [_make_sample(i, group_idx=0, reward=None) for i in range(8)]
        with (
            patch("miles.rollout.inference_rollout.inference_rollout_common.generate_and_rm", fake_generate_and_rm),
            patch("miles.rollout.inference_rollout.inference_rollout_common.router_routes_by_key", return_value=False),
        ):
            task = asyncio.create_task(fn._generate_group(prompt_group))
            # Wait until first 6 finish and Chunk 1 is dispatched while stragglers 6 & 7 are STILL BLOCKED!
            for _ in range(50):
                if len(buf._buffer) >= 1:
                    break
                await asyncio.sleep(0.01)
            assert not task.done(), "Group task should still be waiting for slow stragglers 6 & 7"
            assert len(buf._buffer) == 1
            assert len(buf._buffer[0].group) == 6
            assert buf._buffered_samples() == 6

            # Release the 2 slow stragglers
            straggler_gate.set()
            res = await task
            assert res is None, "Worker loop must not double-put already-dispatched partial group"

            # Total buffered entries: Chunk 1 (6) + straggler 6 (1) + straggler 7 (1) = 8 unique samples!
            assert buf._buffered_samples() == 8
            entries = await buf.get(num_groups=1)
            flat = [s for e in entries for s in e.group]
            assert len(flat) == 8
            assert sorted(s.index for s in flat) == list(range(8))

            # Verify ONLY stragglers 6 & 7 carry cached baseline = 2/6 = 1/3
            by_idx = {s.index: s for s in flat}
            for i in range(6):
                assert "partial_group_baseline" not in by_idx[i].metadata
            for i in (6, 7):
                assert pytest.approx(by_idx[i].metadata["partial_group_baseline"], abs=1e-6) == 2.0 / 6.0

    asyncio.run(_run())


def test_partial_group_async_waits_when_first_k_degenerate(monkeypatch):
    monkeypatch.setenv("MILES_ASYNC_PARTIAL_GROUP_MIN_K", "6")
    monkeypatch.setenv("MILES_ASYNC_PARTIAL_GROUP_WAIT_DEGEN", "1")
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "0")

    args = _make_args(n_samples_per_prompt=8, rollout_batch_size=1)
    buf = DefaultDataBuffer(DataBufferConstructorInput(args=args, unused_handler_fn=lambda *_a, **_kw: None))

    fn = object.__new__(FullyAsyncRolloutFn)
    fn.args = args
    fn.state = SimpleNamespace(args=args, aborted=False, sampling_params={})
    fn._scheduler = SimpleNamespace(sample_done_callback=None)
    fn._output = buf
    fn._partial_min_k = 6
    fn._partial_wait_degen = True
    fn._partial_enabled = True

    gate7 = asyncio.Event()
    gate8 = asyncio.Event()
    # First 6 are all 0.0 (degenerate); sample 6 breaks degeneracy with 1.0!
    rewards = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

    async def fake_generate_and_rm(_state, sample, _params, evaluation=False):
        idx = sample.index
        if idx == 6:
            await gate7.wait()
        elif idx == 7:
            await gate8.wait()
        return _make_sample(idx, group_idx=1, reward=rewards[idx])

    async def _run():
        prompt_group = [_make_sample(i, group_idx=1, reward=None) for i in range(8)]
        with (
            patch("miles.rollout.inference_rollout.inference_rollout_common.generate_and_rm", fake_generate_and_rm),
            patch("miles.rollout.inference_rollout.inference_rollout_common.router_routes_by_key", return_value=False),
        ):
            task = asyncio.create_task(fn._generate_group(prompt_group))
            await asyncio.sleep(0.05)
            # Degenerate all-0 first 6 must WAIT (not dispatched yet!)
            assert len(buf._buffer) == 0

            # Sample 6 finishes with reward=1.0 -> non-degenerate 7-sample chunk dispatches immediately!
            gate7.set()
            for _ in range(50):
                if len(buf._buffer) >= 1:
                    break
                await asyncio.sleep(0.01)
            assert not task.done()
            assert len(buf._buffer) == 1
            assert len(buf._buffer[0].group) == 7

            # Release sample 7 -> arrives with cached baseline = 1/7
            gate8.set()
            res = await task
            assert res is None
            assert len(buf._buffer) == 2
            assert len(buf._buffer[1].group) == 1
            assert pytest.approx(buf._buffer[1].group[0].metadata["partial_group_baseline"], abs=1e-6) == 1.0 / 7.0

    asyncio.run(_run())
