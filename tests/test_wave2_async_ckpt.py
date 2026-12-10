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


def test_node_ram_guard_accounts_for_8_local_ranks():
    """P0-W2-01: _should_fallback_to_sync accounts for ALL 8 local ranks sharing host/cgroup RAM."""
    single_rank_bytes = int(28.5 * (1 << 30))  # 8N real HDO checkpoint size per rank
    avail_180_gib = 180 << 30
    avail_400_gib = 400 << 30

    with mock.patch.object(async_ckpt, "estimate_write_buckets_bytes", return_value=single_rank_bytes):
        # 1 local rank: 28.5*1.25 + 64 = 99.6 GiB <= 180 GiB -> async allowed
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_180_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "1", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb1, _ = async_ckpt._should_fallback_to_sync([])
            assert fb1 is False

        # 8 local ranks: 8*28.5=228 GiB -> 228*1.25 + 64 = 349 GiB > 180 GiB -> MUST fall back to sync!
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_180_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "8", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb8, reason8 = async_ckpt._should_fallback_to_sync([])
            assert fb8 is True
            assert "node_snapshot=228.0GiB" in reason8

        # 8 local ranks with 400 GiB free >= 349 GiB -> async allowed!
        with mock.patch.object(async_ckpt, "get_available_host_ram_bytes", return_value=avail_400_gib), mock.patch.dict(
            os.environ, {"LOCAL_WORLD_SIZE": "8", "MILES_ASYNC_SAVE_MIN_FREE_GIB": "64.0"}, clear=False
        ):
            fb8_ok, _ = async_ckpt._should_fallback_to_sync([])
            assert fb8_ok is False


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
