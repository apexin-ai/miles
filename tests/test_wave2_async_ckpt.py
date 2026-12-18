"""0-GPU unit tests for Wave 2 Fork-Free Host-RAM Threaded Async Checkpointing."""

from __future__ import annotations

import io
import os
import queue
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed.checkpoint as dist_cp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex

from miles.backends.megatron_utils import async_ckpt

import torch.distributed as dist


@pytest.fixture(scope="module", autouse=True)
def _init_gloo_pg():
    if not dist.is_initialized():
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield
    if dist.is_initialized():
        dist.destroy_process_group()



def _run_dcp_save_via_forkfree(ckpt_dir: Path, state_dict: dict, *, mutate_after_schedule=None, extra_env=None):
    """Run Megatron's FileSystemWriterAsync + ForkFreeAsyncCallsQueue end-to-end on CPU with os.fork forbidden."""
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from megatron.core.dist_checkpointing.strategies.filesystem_async import FileSystemWriterAsync
    from megatron.core.dist_checkpointing.strategies.state_dict_saver import (
        save_state_dict_async_finalize,
        save_state_dict_async_plan,
    )
    import megatron.training.async_utils as mt_async

    env = {"MILES_FORKFREE_ASYNC_SAVE": "1", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "0"}
    if extra_env:
        env.update(extra_env)

    with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
        os, "fork", side_effect=AssertionError("os.fork() MUST NEVER BE CALLED in fork-free async ckpt!")
    ):
        assert async_ckpt.install_forkfree_async_ckpt(force=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        writer = FileSystemWriterAsync(str(ckpt_dir), thread_count=2)
        planner = DefaultSavePlanner(flatten_state_dict=False)

        # Single-rank non-distributed planning using _DistWrapper(None, use_dist=False)
        from torch.distributed.checkpoint.utils import _DistWrapper

        dist_wrapper = _DistWrapper(None, False, 0)
        planner.set_up_planner(state_dict, is_coordinator=True)
        writer.set_up_storage_writer(is_coordinator=True)
        local_plan = writer.prepare_local_plan(planner.create_local_plan())
        all_plans, global_md = planner.create_global_plan([local_plan])
        central_plan = planner.finish_plan(writer.prepare_global_plan(all_plans)[0])
        writer.prepare_write_data(central_plan, planner)
        save_fn, preload_fn, save_args = writer.get_save_function_and_args()

        finalized_events = []

        def _finalize_dcp():
            with mock.patch.object(torch.cuda, "current_device", return_value="cpu"):
                save_state_dict_async_finalize(writer, global_md, dist_wrapper)
            finalized_events.append("dcp_metadata")

        req = AsyncRequest(save_fn, tuple(save_args), [_finalize_dcp], preload_fn=preload_fn)
        q = mt_async._async_calls_queue
        assert isinstance(q, async_ckpt.ForkFreeAsyncCallsQueue)
        q.schedule_async_request(req)
        attached = async_ckpt.register_post_save_finalize_fn(lambda: finalized_events.append("post_save"))
        assert attached is True

        # Mutate live HDO CPU tensors IMMEDIATELY after scheduling (before background I/O finishes)!
        if mutate_after_schedule is not None:
            mutate_after_schedule(state_dict)

        # Finalize (blocking=True, no_dist=True for single-process 0-GPU test)
        done = q.maybe_finalize_async_calls(blocking=True, no_dist=True)
        assert len(done) == 1
        assert finalized_events == ["dcp_metadata", "post_save"]
        return q


def test_forkfree_async_save_zero_hdo_race_and_bitwise_roundtrip(tmp_path: Path):
    """Mutating HDO CPU tensors immediately after schedule_async_request must NOT corrupt the checkpoint."""
    torch.manual_seed(1234)
    hdo_fp32_master = torch.randn(256, 128, dtype=torch.float32)
    hdo_exp_avg = torch.randn(256, 128, dtype=torch.float32)
    hdo_exp_avg_sq = torch.rand(256, 128, dtype=torch.float32)
    model_bf16 = torch.randn(128, 128, dtype=torch.bfloat16)

    expected = {
        "optim.fp32": hdo_fp32_master.clone(),
        "optim.m": hdo_exp_avg.clone(),
        "optim.v": hdo_exp_avg_sq.clone(),
        "model.w": model_bf16.clone(),
    }
    live_sd = {
        "optim.fp32": hdo_fp32_master,
        "optim.m": hdo_exp_avg,
        "optim.v": hdo_exp_avg_sq,
        "model.w": model_bf16,
    }

    def _simulate_next_step_hdo_mutation(sd):
        # Immediately clobber EVERY live tensor in place, just like HDO cpu_optimizer.step()!
        for t in sd.values():
            t.fill_(999.0)

    ckpt_dir = tmp_path / "iter_0000095"
    _run_dcp_save_via_forkfree(ckpt_dir, live_sd, mutate_after_schedule=_simulate_next_step_hdo_mutation)

    assert (ckpt_dir / ".metadata").is_file()
    distcp_files = sorted(ckpt_dir.glob("*.distcp"))
    assert len(distcp_files) >= 1

    # Load back with PyTorch DCP FileSystemReader and verify BIT-FOR-BIT match with pre-mutation snapshot!
    loaded = {k: torch.empty_like(v) for k, v in expected.items()}
    dist_cp.load(loaded, storage_reader=FileSystemReader(str(ckpt_dir)), planner=DefaultLoadPlanner(flatten_state_dict=False), no_dist=True)
    for k, exp in expected.items():
        assert torch.equal(loaded[k].view(torch.uint8), exp.view(torch.uint8)), f"Mismatch on {k} (HDO data race!)"


def test_forkfree_async_save_ram_guard_sync_fallback(tmp_path: Path):
    """When available Host RAM is below min_free_gib, caller falls back to sync write cleanly without OOM."""
    torch.manual_seed(42)
    t1 = torch.randn(64, 64, dtype=torch.float32)
    expected = t1.clone()
    ckpt_dir = tmp_path / "iter_0000096"

    with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=1 << 30):
        _run_dcp_save_via_forkfree(
            ckpt_dir,
            {"w": t1},
            extra_env={"MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"},
        )

    loaded = {"w": torch.empty_like(expected)}
    dist_cp.load(loaded, storage_reader=FileSystemReader(str(ckpt_dir)), planner=DefaultLoadPlanner(flatten_state_dict=False), no_dist=True)
    assert torch.equal(loaded["w"], expected)


def test_forkfree_async_writer_propagates_errors(tmp_path: Path):
    """An I/O failure inside a background bucket thread must be captured and surfaced via results_queue."""
    q: queue.Queue = queue.Queue(maxsize=1)
    bad_path = str(tmp_path / "nonexistent_dir_xyz" / "shard.distcp")
    # Minimal dummy bucket with a valid tensor item
    from torch.distributed.checkpoint.planner import WriteItem, WriteItemType

    wi = WriteItem(index=MetadataIndex("t"), type=WriteItemType.TENSOR)
    buckets = [(bad_path, "shard.distcp", ([], [(wi, torch.zeros(4))]))]
    async_ckpt.write_preloaded_data_threaded([], False, 0, buckets, q, use_fsync=False)
    res = q.get_nowait()
    assert isinstance(res, Exception)


def test_post_save_runs_after_blocking_false_completion():
    """ForkFreeAsyncCallsQueue polls non-blockingly and fires post_save ONLY once background thread completes."""
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest

    gate = threading.Event()
    order = []

    def _bg_io(rank, buckets, rq):
        gate.wait(timeout=5.0)
        order.append("bg_io_done")

    with mock.patch.dict(os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "0"}, clear=False):
        q = async_ckpt.ForkFreeAsyncCallsQueue()
        req = AsyncRequest(_bg_io, (0, [], None), [lambda: order.append("megatron_finalize")])
        q.schedule_async_request(req)
    assert q.register_post_finalize_fn(lambda: order.append("q38_post_save")) is True

    # While bg thread is blocked, non-blocking poll returns [] and does NOT fire finalize or post_save
    assert q.maybe_finalize_async_calls(blocking=False, no_dist=True) == []
    assert order == []

    # Release bg thread and poll until finalized
    gate.set()
    deadline = time.monotonic() + 5.0
    finalized = []
    while time.monotonic() < deadline and not finalized:
        finalized = q.maybe_finalize_async_calls(blocking=False, no_dist=True)
        time.sleep(0.01)

    assert len(finalized) == 1
    assert order == ["bg_io_done", "megatron_finalize", "q38_post_save"]
    assert q.get_num_unfinalized_calls() == 0


def test_actor_save_model_defers_post_save_and_handles_force_sync():
    """actor.py save_model defers post_save when async_save=True and runs collective finalize on force_sync=True."""
    from types import SimpleNamespace
    import miles.backends.megatron_utils.actor as actor_mod

    events = []
    deferred = []

    fake_actor = SimpleNamespace(
        args=SimpleNamespace(
            debug_rollout_only=False,
            backend=SimpleNamespace(async_save=True, save="/tmp/ckpt"),
            save_hf=None,
            custom_megatron_post_save_hook_path="fake.post_save",
        ),
        role="actor",
        model=None,
        optimizer=None,
        opt_param_scheduler=None,
        snapshot_publisher=None,
        _heartbeat=SimpleNamespace(bump=lambda: events.append("heartbeat")),
        _finalize_pending_async_save=lambda: (
            events.append("finalize_collective"),
            [fn() for fn in list(deferred)],
            deferred.clear(),
        ),
    )

    def _fake_register(fn):
        deferred.append(fn)
        return True

    def _fake_post_save(fn_args, rollout_id, ckpt_dir, hf_dir):
        events.append(("post_save", rollout_id, ckpt_dir))

    with mock.patch.object(actor_mod, "save", side_effect=lambda *a, **kw: events.append("save")), mock.patch.object(
        actor_mod, "compute_custom_function_config", return_value=SimpleNamespace()
    ), mock.patch(
        "miles.backends.megatron_utils.async_ckpt.register_post_save_finalize_fn", side_effect=_fake_register
    ), mock.patch(
        "miles.utils.function_registry.load_function", return_value=_fake_post_save
    ), mock.patch(
        "megatron.training.checkpointing.get_checkpoint_name", return_value="/tmp/ckpt/iter_0000095"
    ), mock.patch(
        "torch.distributed.get_rank", return_value=0
    ):
        # Case 1: force_sync=False -> post_save MUST NOT run inline during save_model; stays deferred!
        actor_mod.MegatronTrainRayActor.save_model(fake_actor, 95, force_sync=False)
        assert ("post_save", 95, "/tmp/ckpt/iter_0000095") not in events
        assert len(deferred) == 1

        # Simulate later poll finalizing the async save:
        fake_actor._finalize_pending_async_save()
        assert ("post_save", 95, "/tmp/ckpt/iter_0000095") in events

        # Case 2: force_sync=True -> collective finalize runs and triggers post_save immediately!
        events.clear()
        actor_mod.MegatronTrainRayActor.save_model(fake_actor, 96, force_sync=True)
        assert events.count("finalize_collective") == 2  # once pre-save drain, once force_sync
        assert ("post_save", 96, "/tmp/ckpt/iter_0000095") in events


def test_node_ram_guard_accounts_for_8_local_ranks_and_d2h_staging():
    """P0-W2-01 + R3: _should_fallback_to_sync accounts for ALL 8 local ranks AND GPU D2H staging overhead."""
    # Real 8N per-rank HDO checkpoint breakdown: ~5.25 GiB GPU weights + ~23.25 GiB CPU HDO = 28.5 GiB/rank.
    single_rank_gpu = int(5.25 * (1 << 30))
    single_rank_cpu = int(23.25 * (1 << 30))
    avail_180_gib = 180 << 30
    avail_355_gib = 355 << 30
    avail_400_gib = 400 << 30

    with mock.patch.object(
        async_ckpt, "estimate_write_buckets_breakdown", return_value=(single_rank_gpu, single_rank_cpu, 0)
    ):
        # 1 local rank: 28.5*1.25 + 5.25*0.25 + 64 = 100.9 GiB <= 180 GiB -> async allowed
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_180_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "1", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb1, _ = async_ckpt._should_fallback_to_sync([])
            assert fb1 is False

        # 8 local ranks: node_snapshot=228 GiB, node_gpu=42 GiB, d2h_staging=10.5 GiB
        # needed = 228*1.25 + 10.5 + 64 = 359.5 GiB > 180 GiB -> MUST fall back to sync!
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_180_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "8", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb8, reason8 = async_ckpt._should_fallback_to_sync([])
            assert fb8 is True
            assert "node_snapshot=228.0GiB" in reason8
            assert "node_gpu=42.0GiB" in reason8
            assert "d2h_staging=10.5GiB" in reason8

        # Borderline 355 GiB: would pass 228*1.25+64=349 GiB WITHOUT d2h_staging, but MUST fallback WITH 10.5 GiB staging!
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_355_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "8", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb8_border, reason_border = async_ckpt._should_fallback_to_sync([])
            assert fb8_border is True
            assert "d2h_staging=10.5GiB" in reason_border

        # 8 local ranks with 400 GiB free >= 359.5 GiB -> async allowed!
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_400_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "8", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb8_ok, reason_ok = async_ckpt._should_fallback_to_sync([])
            assert fb8_ok is False
            assert "d2h_staging=10.5GiB" in reason_ok


class _SimulatedCudaTensor(torch.Tensor):
    """0-GPU CPU-backed Tensor subclass whose ``is_cuda`` reports True to exercise streaming D2H deterministically."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:  # type: ignore[override]
        return True

    def detach(self):  # type: ignore[override]
        return _SimulatedCudaTensor(torch.Tensor.detach(self))


def test_sync_fallback_streaming_per_tensor_d2h_o1_peak_and_strict_guard(tmp_path: Path):
    """R3: sync_fallback streams GPU tensors 1-by-1 (strict O(1 tensor) peak Host RAM), bit-exact roundtrip,
    skips preload_fn, and allow_streaming_d2h=False strictly rejects CUDA tensors."""
    import functools
    import weakref
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from torch.distributed.checkpoint.filesystem import FileSystemWriter
    from torch.distributed.checkpoint.planner import WriteItem, WriteItemType

    torch.manual_seed(2026)
    tensors = [torch.randn(64, 64, dtype=torch.float32) for _ in range(6)]
    cuda_proxies = [_SimulatedCudaTensor(t) for t in tensors]

    transforms = [FileSystemWriter(str(tmp_path)).transforms]
    # 2 concurrent buckets x 3 CUDA tensors each -> WITHOUT d2h_lock streaming, 2..6 tensors would live simultaneously!
    buckets = [
        (
            str(tmp_path / f"b{b}.distcp"),
            f"b{b}.distcp",
            (
                [],
                [
                    (WriteItem(index=MetadataIndex(f"t{b}_{k}"), type=WriteItemType.TENSOR), cuda_proxies[b * 3 + k])
                    for k in range(3)
                ],
            ),
        )
        for b in range(2)
    ]

    # 1. Verify allow_streaming_d2h=False strictly rejects CUDA tensors!
    rq_strict: queue.Queue = queue.Queue(maxsize=1)
    strict_buckets = [
        (
            str(tmp_path / "strict.distcp"),
            "strict.distcp",
            ([], [(WriteItem(index=MetadataIndex("bad"), type=WriteItemType.TENSOR), cuda_proxies[0])]),
        )
    ]
    async_ckpt.write_preloaded_data_threaded(transforms, False, 0, strict_buckets, rq_strict, use_fsync=False)
    err = rq_strict.get_nowait()
    assert isinstance(err, AssertionError) and "Expected CPU tensor" in str(err)

    # 2. Verify sync_fallback streams one tensor at a time with max_simultaneous_d2h == 1!
    stats_lock = threading.Lock()
    stats = {"live": 0, "max_live": 0, "calls": 0}
    orig_copy = async_ckpt._copy_gpu_tensor_pageable

    def _tracked_copy(t: torch.Tensor) -> torch.Tensor:
        # Copy underlying CPU data into a fresh plain CPU torch.Tensor
        plain = torch.empty(t.shape, dtype=t.dtype, device="cpu")
        plain.copy_(torch.Tensor.as_subclass(t, torch.Tensor))
        with stats_lock:
            stats["live"] += 1
            stats["calls"] += 1
            if stats["live"] > stats["max_live"]:
                stats["max_live"] = stats["live"]

        def _on_free():
            with stats_lock:
                stats["live"] -= 1

        weakref.finalize(plain, _on_free)
        return plain

    preload_calls = {"n": 0}

    def _forbid_preload():
        preload_calls["n"] += 1
        return async_ckpt.snapshot_write_buckets_to_host_ram(buckets)

    rq: queue.Queue = queue.Queue(maxsize=1)
    save_fn = functools.partial(async_ckpt.write_preloaded_data_threaded, transforms, False, use_fsync=False)
    req = AsyncRequest(save_fn, (0, buckets, rq), [], preload_fn=_forbid_preload)
    caller = async_ckpt.ThreadedAsyncCaller()

    with mock.patch.object(async_ckpt, "_copy_gpu_tensor_pageable", side_effect=_tracked_copy), mock.patch.object(
        async_ckpt, "get_available_host_ram_bytes", return_value=1 << 20
    ), mock.patch.dict(os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False):
        caller.schedule_async_call(req)

    assert caller.last_mode == "sync_fallback"
    assert preload_calls["n"] == 0, "sync_fallback must NOT call preload_fn (which stages all tensors at once)!"
    res = rq.get_nowait()
    assert not isinstance(res, Exception), f"Streaming fallback failed: {res}"
    assert stats["calls"] == 6
    assert stats["max_live"] == 1, f"Expected O(1 tensor) peak D2H, observed max_live={stats['max_live']}"
    assert stats["live"] == 0
    # Verify both .distcp files were actually written and non-empty
    assert (tmp_path / "b0.distcp").stat().st_size > 0
    assert (tmp_path / "b1.distcp").stat().st_size > 0
    # Original caller's buckets list was NOT mutated because schedule_async_call passed list(raw_buckets)
    assert len(buckets) == 2

    # 3. Full DCP end-to-end streaming sync_fallback save + dist_cp.load BITWISE roundtrip (mixed GPU + CPU HDO)!
    dcp_dir = tmp_path / "dcp_streaming_roundtrip"
    exp_gpu0 = tensors[0].clone()
    exp_gpu1 = tensors[1].clone()
    exp_hdo = torch.randn(64, 64, dtype=torch.float32)
    mixed_sd = {
        "gpu.w0": _SimulatedCudaTensor(exp_gpu0.clone()),
        "gpu.w1": _SimulatedCudaTensor(exp_gpu1.clone()),
        "hdo.fp32": exp_hdo.clone(),
    }
    stats["live"] = stats["max_live"] = stats["calls"] = 0
    with mock.patch.object(async_ckpt, "_copy_gpu_tensor_pageable", side_effect=_tracked_copy), mock.patch.object(
        async_ckpt, "get_available_host_ram_bytes", return_value=1 << 20
    ):
        _run_dcp_save_via_forkfree(dcp_dir, mixed_sd, extra_env={"MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"})
    assert stats["calls"] == 2 and stats["max_live"] == 1 and stats["live"] == 0
    loaded = {
        "gpu.w0": torch.empty_like(exp_gpu0),
        "gpu.w1": torch.empty_like(exp_gpu1),
        "hdo.fp32": torch.empty_like(exp_hdo),
    }
    dist_cp.load(
        loaded,
        storage_reader=FileSystemReader(str(dcp_dir)),
        planner=DefaultLoadPlanner(flatten_state_dict=False),
        no_dist=True,
    )
    assert torch.equal(loaded["gpu.w0"].view(torch.uint8), exp_gpu0.view(torch.uint8))
    assert torch.equal(loaded["gpu.w1"].view(torch.uint8), exp_gpu1.view(torch.uint8))
    assert torch.equal(loaded["hdo.fp32"].view(torch.uint8), exp_hdo.view(torch.uint8))


def test_schedule_decision_log_flushed_to_stdout(capsys, tmp_path: Path):
    """R3: schedule_decision telemetry is always printed with flush=True in both async_thread and sync_fallback modes."""
    import functools
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from torch.distributed.checkpoint.filesystem import FileSystemWriter
    from torch.distributed.checkpoint.planner import WriteItem, WriteItemType

    transforms = [FileSystemWriter(str(tmp_path)).transforms]
    flushed_lines = []
    real_print = print

    def _spy_print(*args, **kwargs):
        if args and "[WAVE2-ASYNC-CKPT] schedule_decision" in str(args[0]):
            flushed_lines.append((str(args[0]), bool(kwargs.get("flush", False))))
        return real_print(*args, **kwargs)

    # Case 1: async_thread
    rq1: queue.Queue = queue.Queue(maxsize=1)
    b1 = [(str(tmp_path / "m1.distcp"), "m1.distcp", ([], [(WriteItem(index=MetadataIndex("t"), type=WriteItemType.TENSOR), torch.ones(8))]))]
    req1 = AsyncRequest(
        functools.partial(async_ckpt.write_preloaded_data_threaded, transforms, False, use_fsync=False),
        (0, b1, rq1),
        [],
        preload_fn=lambda: async_ckpt.snapshot_write_buckets_to_host_ram(b1),
    )
    caller1 = async_ckpt.ThreadedAsyncCaller()
    with mock.patch("builtins.print", side_effect=_spy_print), mock.patch.dict(
        os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "0"}, clear=False
    ):
        caller1.schedule_async_call(req1)
        assert caller1.is_current_async_call_done(blocking=True, no_dist=True)

    # Case 2: sync_fallback
    rq2: queue.Queue = queue.Queue(maxsize=1)
    b2 = [(str(tmp_path / "m2.distcp"), "m2.distcp", ([], [(WriteItem(index=MetadataIndex("t"), type=WriteItemType.TENSOR), torch.ones(8))]))]
    req2 = AsyncRequest(
        functools.partial(async_ckpt.write_preloaded_data_threaded, transforms, False, use_fsync=False),
        (0, b2, rq2),
        [],
        preload_fn=lambda: async_ckpt.snapshot_write_buckets_to_host_ram(b2),
    )
    caller2 = async_ckpt.ThreadedAsyncCaller()
    with mock.patch("builtins.print", side_effect=_spy_print), mock.patch.object(
        async_ckpt, "get_available_host_ram_bytes", return_value=1 << 20
    ), mock.patch.dict(os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False):
        caller2.schedule_async_call(req2)

    out = capsys.readouterr().out
    assert "mode=async_thread" in out
    assert "mode=sync_fallback" in out
    assert len(flushed_lines) == 2
    assert all(is_flushed for _, is_flushed in flushed_lines), f"Expected flush=True on all decision logs: {flushed_lines}"


def test_write_preloaded_data_threaded_releases_buckets_in_place(tmp_path: Path):
    """P1-W2-01: write_preloaded_data_threaded mutates write_buckets in-place so tensor RAM frees right after fsync."""
    import gc
    import weakref
    from torch.distributed.checkpoint.planner import WriteItem, WriteItemType

    t0 = torch.randn(128, 128, dtype=torch.float32)
    t1 = torch.randn(128, 128, dtype=torch.float32)
    ref0 = weakref.ref(t0)
    ref1 = weakref.ref(t1)
    buckets = [
        (str(tmp_path / "b0.distcp"), "b0.distcp", ([], [(WriteItem(index=MetadataIndex("t0"), type=WriteItemType.TENSOR), t0)])),
        (str(tmp_path / "b1.distcp"), "b1.distcp", ([], [(WriteItem(index=MetadataIndex("t1"), type=WriteItemType.TENSOR), t1)])),
    ]
    del t0, t1
    rq: queue.Queue = queue.Queue(maxsize=1)
    async_ckpt.write_preloaded_data_threaded([__import__('torch.distributed.checkpoint.filesystem', fromlist=['FileSystemWriter']).FileSystemWriter('/tmp').transforms], False, 0, buckets, rq, use_fsync=False)
    res = rq.get_nowait()
    assert not isinstance(res, Exception)
    # Original caller list MUST be emptied in-place and tensor weakrefs released!
    assert len(buckets) == 0
    gc.collect()
    assert ref0() is None and ref1() is None


def _gloo_two_rank_worker(rank: int, world_size: int, store_file: str, out_dir: str):
    import json
    import torch.distributed as dist
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from torch.distributed.checkpoint.planner import WriteItem, WriteItemType

    dist.init_process_group(backend="gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        # Scenario A (P0-W2-02): rank 0 has work, rank 1 has async_fn=None -> MUST NOT DEADLOCK!
        caller_a = async_ckpt.ThreadedAsyncCaller()
        out_path = os.path.join(out_dir, f"r{rank}_a.distcp")
        with mock.patch.dict(os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "0"}, clear=False):
            if rank == 0:
                rq: queue.Queue = queue.Queue(maxsize=1)
                wi = WriteItem(index=MetadataIndex("a"), type=WriteItemType.TENSOR)
                buckets = [(out_path, f"r{rank}_a.distcp", ([], [(wi, torch.zeros(1024, dtype=torch.float32))]))]
                req = AsyncRequest(
                    lambda r, b, q: async_ckpt.write_preloaded_data_threaded([__import__('torch.distributed.checkpoint.filesystem', fromlist=['FileSystemWriter']).FileSystemWriter('/tmp').transforms], False, r, b, q, use_fsync=False),
                    (rank, buckets, rq),
                    [],
                    preload_fn=lambda: async_ckpt.snapshot_write_buckets_to_host_ram(buckets),
                )
            else:
                req = AsyncRequest(None, (), [])
            caller_a.schedule_async_call(req)
            assert caller_a.is_current_async_call_done(blocking=True) is True
            if rank == 0:
                assert not isinstance(rq.get_nowait(), Exception)
        mode_a = caller_a.last_mode

        # Scenario B (P0-W2-01): BOTH ranks on same host hold 16 MiB each (node_est = 32 MiB).
        # avail_ram = 35 MiB: single-rank 16*1.25=20 MiB <= 35 MiB, but 2-rank node 32*1.25=40 MiB > 35 MiB!
        # BOTH ranks MUST unanimously choose sync_fallback!
        caller_b = async_ckpt.ThreadedAsyncCaller()
        rq_b: queue.Queue = queue.Queue(maxsize=1)
        out_path_b = os.path.join(out_dir, f"r{rank}_b.distcp")
        wi_b = WriteItem(index=MetadataIndex("b"), type=WriteItemType.TENSOR)
        big_t = torch.zeros(4 * 1024 * 1024, dtype=torch.float32)  # 16 MiB per rank
        buckets_b = [(out_path_b, f"r{rank}_b.distcp", ([], [(wi_b, big_t)]))]
        req_b = AsyncRequest(
            lambda r, b, q: async_ckpt.write_preloaded_data_threaded([__import__('torch.distributed.checkpoint.filesystem', fromlist=['FileSystemWriter']).FileSystemWriter('/tmp').transforms], False, r, b, q, use_fsync=False),
            (rank, buckets_b, rq_b),
            [],
            preload_fn=lambda: async_ckpt.snapshot_write_buckets_to_host_ram(buckets_b),
        )
        with mock.patch.dict(os.environ, {"MILES_ASYNC_SAVE_MIN_FREE_GIB": "0"}, clear=False), mock.patch.object(
            async_ckpt, "get_available_host_ram_bytes", return_value=35 * (1 << 20)
        ):
            caller_b.schedule_async_call(req_b)
            assert caller_b.is_current_async_call_done(blocking=True) is True
            assert not isinstance(rq_b.get_nowait(), Exception)
        mode_b = caller_b.last_mode

        Path(out_dir, f"result_rank{rank}.json").write_text(json.dumps({"mode_a": mode_a, "mode_b": mode_b}))
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_empty_bucket_no_deadlock_and_node_ram_sum(tmp_path: Path):
    """P0-W2-01 & P0-W2-02 (REAL 2-process Gloo): empty-bucket rank never deadlocks & node-sum RAM guard triggers."""
    import json
    import torch.multiprocessing as mp

    store_file = str(tmp_path / "gloo_store")
    out_dir = str(tmp_path / "out")
    os.makedirs(out_dir, exist_ok=True)
    mp.spawn(_gloo_two_rank_worker, args=(2, store_file, out_dir), nprocs=2, join=True)

    r0 = json.loads(Path(out_dir, "result_rank0.json").read_text())
    r1 = json.loads(Path(out_dir, "result_rank1.json").read_text())
    assert r0["mode_a"] == "async_thread"
    assert r1["mode_a"] == "noop"
    # Node-level sum (16 + 16 = 32 MiB * 1.25 = 40 MiB > 35 MiB) forced BOTH ranks to sync_fallback!
    assert r0["mode_b"] == "sync_fallback"
    assert r1["mode_b"] == "sync_fallback"


# ==============================================================================
# V19 Stage 1: Fork-free async_save preservation across Megatron validate_args,
# fail-closed worker guard, background thread error propagation, & exit drain.
# ==============================================================================


def test_v19_should_preserve_async_save_only_when_forkfree_explicit(monkeypatch):
    """V19-ASYNC-01: preserve --async-save without --use-persistent-ckpt-worker ONLY when MILES_FORKFREE_ASYNC_SAVE=1."""
    from types import SimpleNamespace
    from miles.backends.megatron_utils import async_ckpt

    args = SimpleNamespace(use_dist_ckpt=True, async_save=True, use_persistent_ckpt_worker=False)

    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "1")
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(args) is True

    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "0")
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(args) is False

    monkeypatch.delenv("MILES_FORKFREE_ASYNC_SAVE", raising=False)
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(args) is False

    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "1")
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(
        SimpleNamespace(use_dist_ckpt=True, async_save=True, use_persistent_ckpt_worker=True)
    ) is False
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(
        SimpleNamespace(use_dist_ckpt=False, async_save=True, use_persistent_ckpt_worker=False)
    ) is False
    assert async_ckpt.should_preserve_async_save_without_persistent_worker(
        SimpleNamespace(use_dist_ckpt=True, async_save=False, use_persistent_ckpt_worker=False)
    ) is False


def test_v19_arguments_preserves_async_save_across_megatron_validate_args(monkeypatch):
    """V19-ASYNC-02: miles/utils/arguments.py preserves args.async_save=True under MILES_FORKFREE_ASYNC_SAVE=1
    while keeping non-forkfree disabling AND still enforcing downstream Megatron async_save assertions."""
    from types import SimpleNamespace
    from miles.backends.megatron_utils import async_ckpt

    def fake_megatron_validate_args(a):
        if a.use_dist_ckpt and a.async_save:
            if not a.use_persistent_ckpt_worker:
                a.async_save = False
        if getattr(a, "chunked_offload_conflict", False) and a.async_save:
            raise AssertionError("chunked optimizer state offload does not support --async-save")

    def run_wrapper(a):
        preserve = async_ckpt.should_preserve_async_save_without_persistent_worker(a)
        if preserve:
            a.use_persistent_ckpt_worker = True
        try:
            fake_megatron_validate_args(a)
        finally:
            if preserve:
                a.use_persistent_ckpt_worker = False

    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "1")
    a_ok = SimpleNamespace(use_dist_ckpt=True, async_save=True, use_persistent_ckpt_worker=False)
    run_wrapper(a_ok)
    assert a_ok.async_save is True
    assert a_ok.use_persistent_ckpt_worker is False

    a_bad = SimpleNamespace(
        use_dist_ckpt=True, async_save=True, use_persistent_ckpt_worker=False, chunked_offload_conflict=True
    )
    with pytest.raises(AssertionError, match="does not support --async-save"):
        run_wrapper(a_bad)
    assert a_bad.use_persistent_ckpt_worker is False

    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "0")
    a_off = SimpleNamespace(use_dist_ckpt=True, async_save=True, use_persistent_ckpt_worker=False)
    run_wrapper(a_off)
    assert a_off.async_save is False
    assert a_off.use_persistent_ckpt_worker is False

    args_src = (Path(__file__).resolve().parent.parent / "miles" / "utils" / "arguments.py").read_text()
    assert "should_preserve_async_save_without_persistent_worker(args)" in args_src
    assert "args.use_persistent_ckpt_worker = True" in args_src
    assert "args.use_persistent_ckpt_worker = False" in args_src


def test_v19_background_thread_exception_aborts_finalize_and_post_save():
    """V19-ASYNC-03: background writer thread failure raises on finalize and NEVER runs finalize_fns or post_save."""
    from collections import namedtuple
    from types import SimpleNamespace
    from miles.backends.megatron_utils import async_ckpt

    _Active = namedtuple("_ActiveAsyncRequest", ["idx", "async_caller", "async_request"])

    class _FakeAsyncReq(SimpleNamespace):
        _fields = ("async_fn", "async_fn_args", "async_fn_kwargs", "finalize_fns", "preload_fn", "call_idx")

        def _asdict(self):
            return {k: getattr(self, k) for k in self._fields}

        def freeze(self):
            return self

        def _replace(self, **kw):
            d = self._asdict()
            d.update(kw)
            return _FakeAsyncReq(**d)

    q = async_ckpt.ForkFreeAsyncCallsQueue()
    events = []

    def failing_writer(*args, **kwargs):
        time.sleep(0.03)
        raise OSError("simulated CPFS ENOSPC")

    req = _FakeAsyncReq(
        async_fn=failing_writer,
        async_fn_args=([],),
        async_fn_kwargs={},
        finalize_fns=[lambda: events.append("finalize_fn_ran")],
        preload_fn=None,
        call_idx=0,
    )
    with mock.patch(
        "megatron.core.dist_checkpointing.strategies.async_utils.AsyncRequest",
        _FakeAsyncReq,
        create=True,
    ), mock.patch(
        "megatron.core.dist_checkpointing.strategies.async_utils._ActiveAsyncRequest",
        _Active,
        create=True,
    ):
        q.schedule_async_request(req)
        assert q.register_post_finalize_fn(lambda: events.append("post_save_ran")) is True
        with pytest.raises(OSError, match="simulated CPFS ENOSPC"):
            q.maybe_finalize_async_calls(blocking=True, no_dist=True)

    assert events == []
    assert q.get_num_unfinalized_calls() == 0
    assert q._post_finalize_fns == {}


def _gloo_peer_error_worker(rank: int, world_size: int, store_file: str, out_dir: str):
    import json
    import sys
    import types
    from collections import namedtuple
    from types import SimpleNamespace
    import torch.distributed as dist
    from miles.backends.megatron_utils import async_ckpt

    _Active = namedtuple("_ActiveAsyncRequest", ["idx", "async_caller", "async_request"])

    class _FakeAsyncReq(SimpleNamespace):
        _fields = ("async_fn", "async_fn_args", "async_fn_kwargs", "finalize_fns", "preload_fn", "call_idx")

        def _asdict(self):
            return {k: getattr(self, k) for k in self._fields}

        def freeze(self):
            return self

        def _replace(self, **kw):
            d = self._asdict()
            d.update(kw)
            return _FakeAsyncReq(**d)

    # Pure 0-GPU stub for megatron.core.dist_checkpointing.strategies.async_utils (no libcuda.so.1 required)
    for mod_name in (
        "megatron",
        "megatron.core",
        "megatron.core.dist_checkpointing",
        "megatron.core.dist_checkpointing.strategies",
        "megatron.core.dist_checkpointing.strategies.async_utils",
    ):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    au_mod = sys.modules["megatron.core.dist_checkpointing.strategies.async_utils"]
    au_mod.AsyncRequest = _FakeAsyncReq
    au_mod._ActiveAsyncRequest = _Active

    store = dist.FileStore(store_file, world_size)
    dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)
    try:
        q = async_ckpt.ForkFreeAsyncCallsQueue()
        events = []

        def writer(*args, **kwargs):
            time.sleep(0.05)
            if rank == 1:
                raise OSError("rank1_disk_full")

        req = _FakeAsyncReq(
            async_fn=writer,
            async_fn_args=(rank, []),
            async_fn_kwargs={},
            finalize_fns=[lambda: events.append("finalize")],
            preload_fn=None,
            call_idx=0,
        )
        q.schedule_async_request(req)
        q.register_post_finalize_fn(lambda: events.append("post_save"))
        err_type = None
        err_msg = None
        try:
            q.maybe_finalize_async_calls(blocking=True, no_dist=False)
        except BaseException as exc:
            err_type = type(exc).__name__
            err_msg = str(exc)

        Path(out_dir, f"rank_{rank}.json").write_text(
            json.dumps({
                "rank": rank,
                "err_type": err_type,
                "err_msg": err_msg,
                "events": events,
                "remaining": q.get_num_unfinalized_calls(),
            })
        )
    finally:
        dist.destroy_process_group()


def test_v19_two_rank_gloo_peer_thread_error_aborts_both_ranks(tmp_path: Path):
    """V19-ASYNC-04 (REAL 2-process Gloo): rank 1 write failure aborts rank 0 too; neither runs finalize/post_save."""
    import json
    import torch.multiprocessing as mp

    store_file = str(tmp_path / "gloo_err_store")
    out_dir = str(tmp_path / "err_out")
    os.makedirs(out_dir, exist_ok=True)
    mp.spawn(_gloo_peer_error_worker, args=(2, store_file, out_dir), nprocs=2, join=True)

    r0 = json.loads(Path(out_dir, "rank_0.json").read_text())
    r1 = json.loads(Path(out_dir, "rank_1.json").read_text())
    assert r1["err_type"] == "OSError" and "rank1_disk_full" in r1["err_msg"]
    assert r0["err_type"] == "RuntimeError" and "peer rank" in r0["err_msg"]
    assert r0["events"] == [] and r1["events"] == []
    assert r0["remaining"] == 0 and r1["remaining"] == 0


def test_v19_trainer_controller_dispose_and_finalize_lifecycle():
    """V19-ASYNC-05: TrainerController.dispose() drains pending async saves on alive cells before teardown."""
    import asyncio
    from types import SimpleNamespace
    from miles.ray.train.group import TrainerController

    calls = []

    class _FakeCell:
        def __init__(self, idx: int, alive: bool):
            self.cell_index = idx
            self.is_alive = alive

        async def execute(self, fn_name: str, **kwargs):
            calls.append((fn_name, kwargs))
            return [None]

    async def _run():
        g = TrainerController.__new__(TrainerController)
        g.args = SimpleNamespace(backend=SimpleNamespace(async_save=True))
        g._cells_by_id = {"c0": _FakeCell(0, alive=True), "c1": _FakeCell(1, alive=False)}
        watcher_stopped = []

        async def _stop_watcher():
            watcher_stopped.append(len(calls))

        g._watcher_disposer = _stop_watcher
        await g.dispose()
        assert calls == [("finalize_pending_async_save", {"terminate": True})]
        assert watcher_stopped == [1]

        # Explicit finalize_pending_async_save propagates cell error loudly
        class _FailingCell:
            cell_index = 0
            is_alive = True

            async def execute(self, fn_name: str, **kwargs):
                raise RuntimeError("async_io_boom")

        g_err = TrainerController.__new__(TrainerController)
        g_err.args = SimpleNamespace(backend=SimpleNamespace(async_save=True))
        g_err._cells_by_id = {"c0": _FailingCell()}
        with pytest.raises(RuntimeError, match="async_io_boom"):
            await g_err.finalize_pending_async_save(terminate=True)

        # When async_save=False, dispose() does not issue finalize RPC
        calls.clear()
        g2 = TrainerController.__new__(TrainerController)
        g2.args = SimpleNamespace(backend=SimpleNamespace(async_save=False))
        g2._cells_by_id = {"c0": _FakeCell(0, alive=True)}
        g2._watcher_disposer = None
        await g2.dispose()
        assert calls == []

    asyncio.run(_run())


def test_v19_atexit_drain_joins_local_writer_thread_and_train_py_wiring():
    """V19-ASYNC-06: atexit drain joins active local writer thread; train.py drains & forces sync on debug_exit."""
    from types import SimpleNamespace
    from miles.backends.megatron_utils import async_ckpt

    done = threading.Event()
    caller = async_ckpt.ThreadedAsyncCaller()
    t = threading.Thread(target=lambda: (time.sleep(0.05), done.set()), daemon=False)
    t.start()
    caller._thread = t
    fake_q = SimpleNamespace(async_calls=[SimpleNamespace(async_caller=caller)])

    with mock.patch("megatron.training.async_utils._async_calls_queue", fake_q, create=True):
        async_ckpt._drain_local_async_threads_on_exit()
    assert done.is_set()
    assert caller._thread is None

    train_src = (Path(__file__).resolve().parent.parent / "train.py").read_text()
    assert "is_debug_exit_step" in train_src
    assert "await actor_model.finalize_pending_async_save(terminate=True)" in train_src

    actor_src = (Path(__file__).resolve().parent.parent / "miles" / "backends" / "megatron_utils" / "actor.py").read_text()
    assert "def finalize_pending_async_save(" in actor_src
    assert "disabling async_save (fail-closed)" in actor_src


def test_v19_actor_init_fail_closed_with_real_megatron_args_namespace(monkeypatch):
    """P0-V19-MILES-01: real immutable MegatronArgsNamespace safely disables async_save on both fail-closed paths."""
    from types import SimpleNamespace
    from miles.backends.megatron_utils import async_ckpt
    from miles.backends.megatron_utils.actor import MegatronTrainRayActor
    from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace

    def _make_actor(*, async_save: bool = True, persistent: bool = False):
        backend = MegatronArgsNamespace(async_save=async_save, use_persistent_ckpt_worker=persistent)
        # Prove backend is genuinely immutable before our helper runs
        with pytest.raises(AttributeError, match="immutable"):
            backend.async_save = not async_save
        actor = MegatronTrainRayActor.__new__(MegatronTrainRayActor)
        actor.args = SimpleNamespace(backend=backend)
        return actor

    # Branch 1: forkfree enabled, install_forkfree_async_ckpt() returns False -> fail-closed disables async_save
    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "1")
    a1 = _make_actor(async_save=True, persistent=False)
    with mock.patch.object(async_ckpt, "install_forkfree_async_ckpt", return_value=False):
        a1._init_forkfree_async_ckpt(async_ckpt)
    assert a1.args.backend.async_save is False

    # Branch 2: forkfree explicitly disabled without persistent worker -> fail-closed disables async_save
    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "0")
    a2 = _make_actor(async_save=True, persistent=False)
    a2._init_forkfree_async_ckpt(async_ckpt)
    assert a2.args.backend.async_save is False

    # Control: persistent worker explicitly enabled with forkfree disabled -> preserves async_save=True
    a3 = _make_actor(async_save=True, persistent=True)
    a3._init_forkfree_async_ckpt(async_ckpt)
    assert a3.args.backend.async_save is True


def test_v19_actor_sleep_drains_async_save_before_destroying_process_groups():
    """P1-V19-MILES-02: MegatronTrainRayActor.sleep() drains pending async saves BEFORE destroy_process_groups()."""
    from types import SimpleNamespace
    from miles.backends.megatron_utils import actor as actor_mod

    order = []
    actor = actor_mod.MegatronTrainRayActor.__new__(actor_mod.MegatronTrainRayActor)
    actor.args = SimpleNamespace(
        offload_train=True,
        rematerialize_param_from_master_weight=False,
        lora_rank=0,
        lora_adapter_path=None,
        backend=SimpleNamespace(async_save=True),
    )
    actor.role = "actor"
    actor._asleep = False
    actor._last_rollout_id = None
    actor._finalize_pending_async_save = lambda *a, **kw: order.append("finalize_async_save")
    actor._clear_quantized_weight_workspaces = lambda: order.append("clear_quant_ws")

    # Call the unwrapped sleep method directly (bypassing @with_logs/@timer wrappers if present)
    sleep_fn = actor_mod.MegatronTrainRayActor.sleep
    while hasattr(sleep_fn, "__wrapped__"):
        sleep_fn = sleep_fn.__wrapped__

    fake_tms = SimpleNamespace(pause=lambda *a, **kw: order.append("tms_pause"))
    with mock.patch.object(actor_mod, "clear_memory", side_effect=lambda *a, **kw: order.append("clear_memory")), \
         mock.patch.object(actor_mod, "print_memory", side_effect=lambda *a, **kw: None), \
         mock.patch.object(actor_mod, "is_first_replica_megatron_main_rank", return_value=False), \
         mock.patch.object(actor_mod, "destroy_process_groups", side_effect=lambda: order.append("destroy_pg")), \
         mock.patch.object(actor_mod, "lora_rollout_enabled", return_value=False), \
         mock.patch.object(actor_mod, "torch_memory_saver", fake_tms):
        sleep_fn(actor)

    assert "finalize_async_save" in order
    assert "destroy_pg" in order
    assert "tms_pause" in order
    assert order.index("finalize_async_save") < order.index("clear_quant_ws")
    assert order.index("finalize_async_save") < order.index("destroy_pg")
    assert order.index("finalize_async_save") < order.index("tms_pause")


def test_v19_train_async_debug_exit_force_sync_and_explicit_drain(monkeypatch):
    """P1-V19-MILES-03: train_async.py sets force_sync on debug_exit_after_rollout and explicitly drains on loop exit."""
    import asyncio
    import train_async as train_async_driver
    from tests.fast.test_train_async import _install_driver_fakes, _make_args, _startup_info
    from miles.utils.async_utils import with_disposer

    events: list[str] = []
    args = _make_args(num_rollout=5, save_interval=1, debug_exit_after_rollout=1)
    components = _install_driver_fakes(monkeypatch, args, events)

    save_calls = []
    orig_save = components.actor_model.save_model

    async def _recording_save(rollout_id: int, force_sync: bool = False) -> None:
        save_calls.append((rollout_id, force_sync))
        await orig_save(rollout_id, force_sync=force_sync)

    components.actor_model.save_model = _recording_save

    asyncio.run(with_disposer(train_async_driver.train, _startup_info(args)))

    assert save_calls == [(0, True)]
    assert getattr(components.actor_model, "finalized_async_saves", []) == [True]


def test_v19_trainer_controller_dispose_enforces_bounded_timeout(monkeypatch):
    """P2-V19-MILES-04: TrainerController.dispose() bounds finalize wait via MILES_ASYNC_SAVE_DISPOSE_TIMEOUT_SEC."""
    import asyncio
    from types import SimpleNamespace
    from miles.ray.train.group import TrainerController

    monkeypatch.setenv("MILES_ASYNC_SAVE_DISPOSE_TIMEOUT_SEC", "0.05")

    class _HungCell:
        cell_index = 0
        is_alive = True

        async def execute(self, fn_name: str, **kwargs):
            await asyncio.sleep(5.0)
            return [None]

    async def _run():
        g = TrainerController.__new__(TrainerController)
        g.args = SimpleNamespace(backend=SimpleNamespace(async_save=True))
        g._cells_by_id = {"c0": _HungCell()}
        watcher_stopped = []

        async def _stop_watcher():
            watcher_stopped.append(True)

        g._watcher_disposer = _stop_watcher
        t0 = time.perf_counter()
        await g.dispose()
        elapsed = time.perf_counter() - t0
        assert elapsed < 1.0, f"dispose() hung for {elapsed:.2f}s instead of timing out!"
        assert watcher_stopped == [True]

    asyncio.run(_run())
