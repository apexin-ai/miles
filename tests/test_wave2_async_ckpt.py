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
