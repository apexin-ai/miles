import asyncio
import logging
import os
import signal
import threading
import time

from miles.ray.placement_group import (
    bind_training_models_to_rollout,
    create_rollout_components,
    create_trainer_handles,
    create_training_models,
    init_training_models_core,
    maybe_start_api_server,
    update_weights,
)
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.specs.train import compute_trainer_configs
from miles.utils.arguments import validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task, with_disposer
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.misc import should_run_periodic_action, should_save
from miles.utils.orchestration_utils import (
    OrchestratorStartupInfo,
    init_orchestration_script,
    parse_orchestrator_startup_info,
)

logger = logging.getLogger(__name__)


def _find_pending_weight_cells(statuses: dict) -> list[str]:
    from miles.utils.ft_utils.api_server.models import TriState

    pending: list[str] = []
    for cid, st in statuses.items():
        conds = {c.type: c.status for c in st.conditions}
        if (
            st.phase == "Running"
            and conds.get("Allocated") == TriState.TRUE
            and conds.get("Serving") == TriState.FALSE
            and conds.get("Healthy") != TriState.FALSE
        ):
            pending.append(cid)
    return pending


async def run_with_peer_resync_while_actor_busy(coro, *, args, inference_controller):
    """Run an Actor-busy coroutine while polling for restarted external inference engines
    and syncing them directly from healthy serving peers over NCCL P2P."""
    if not (args.rollout_external and not args.colocate):
        return await coro
    enabled = os.environ.get("MILES_EXTERNAL_ENGINE_P2P_RESYNC", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if not enabled:
        return await coro
    poll_secs = float(os.environ.get("MILES_EXTERNAL_ENGINE_P2P_POLL_SECS", "10.0") or "10.0")
    if poll_secs <= 0:
        return await coro

    stop_event = asyncio.Event()

    async def _watcher():
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_secs)
                break
            except asyncio.TimeoutError:
                pass
            if stop_event.is_set():
                break
            try:
                statuses = await inference_controller.get_cell_statuses()
                pending = _find_pending_weight_cells(statuses)
                if pending:
                    logger.info(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Detected restarted external engine(s) pending weights "
                        "while Actor is busy: %s; syncing from healthy serving peer",
                        pending,
                    )
                    await inference_controller.sync_pending_cells_from_peer()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.warning(
                    "[EXTERNAL-ENGINE-P2P-RESYNC] Pending-engine peer resync check failed",
                    exc_info=True,
                )

    watcher_task = asyncio.create_task(_watcher())
    try:
        return await coro
    finally:
        stop_event.set()
        try:
            await watcher_task
        except asyncio.CancelledError:
            watcher_task.cancel()
            try:
                await watcher_task
            except asyncio.CancelledError:
                pass
            raise


def start_hard_wall_deadline_watchdog(
    deadline_epoch: float | None,
    *,
    poll_secs: float = 5.0,
    grace_secs: float = 30.0,
    lead_secs: float | None = None,
    clock_fn=time.time,
    kill_fn=os.kill,
    pid_fn=os.getpid,
) -> tuple[threading.Event, threading.Thread | None]:
    """Independent OS-thread hard-wall-deadline watchdog for remote Ray drivers.

    Started at the VERY TOP of ``train()`` (before model init, first weight sync, or warmup)
    and fires SIGTERM at ``deadline_epoch - lead_secs`` (default ``MILES_WATCHDOG_LEAD_SECS=60s``)
    followed by SIGKILL after ``grace_secs`` (30s), guaranteeing termination completes strictly
    BEFORE ``HARD_WALL_DEADLINE`` even if model init / NCCL / asyncio is blocked.
    """
    stop_event = threading.Event()
    if deadline_epoch is None:
        return stop_event, None

    if lead_secs is None:
        raw_lead = os.environ.get("MILES_WATCHDOG_LEAD_SECS", "60.0").strip()
        effective_lead = float(raw_lead) if raw_lead else 60.0
    else:
        effective_lead = float(lead_secs)
    if effective_lead < 0.0:
        effective_lead = 0.0
    trigger_epoch = float(deadline_epoch) - effective_lead

    def _watch() -> None:
        while not stop_event.wait(timeout=max(0.05, float(poll_secs))):
            if float(clock_fn()) >= trigger_epoch:
                pid = int(pid_fn())
                logger.critical(
                    "[HARD-WALL-WATCHDOG] Trigger epoch=%.1f reached (deadline=%.1f, lead=%.1fs); sending SIGTERM to pid=%d",
                    trigger_epoch,
                    deadline_epoch,
                    effective_lead,
                    pid,
                )
                try:
                    kill_fn(pid, signal.SIGTERM)
                except OSError:
                    return
                if stop_event.wait(timeout=max(0.05, float(grace_secs))):
                    return
                logger.critical(
                    "[HARD-WALL-WATCHDOG] Process pid=%d still alive after %.1fs grace; sending SIGKILL",
                    pid,
                    grace_secs,
                )
                try:
                    kill_fn(pid, signal.SIGKILL)
                except OSError:
                    pass
                return

    thread = threading.Thread(target=_watch, name="miles-hard-wall-watchdog", daemon=True)
    thread.start()
    return stop_event, thread


# The framework supports other asynchronous approaches such as fully async (see miles/rollout/fully_async_rollout.py).
async def train(startup_info: OrchestratorStartupInfo, *, disposer: Disposer):
    args = startup_info.args
    assert not args.colocate or args.fully_async, "Colocation is only supported for async training with --fully-async."
    validate_async_off_policy_correction(args)

    # Start independent OS-thread wall-deadline watchdog BEFORE model init, weight sync, or warmup!
    _raw_hard_deadline = os.environ.get("MILES_HARD_WALL_DEADLINE_EPOCH", "").strip()
    _hard_wall_deadline_epoch = float(_raw_hard_deadline) if _raw_hard_deadline else None
    _watchdog_stop, _watchdog_thread = start_hard_wall_deadline_watchdog(_hard_wall_deadline_epoch)
    disposer.add(_watchdog_stop.set)

    capability = init_orchestration_script(startup_info, disposer=disposer)
    trainer_handles = create_trainer_handles(
        args, trainer_configs=compute_trainer_configs(args), capability=capability
    )

    # In disaggregated mode (`not args.colocate`), initialize SGLang rollout engines and Megatron trainers
    # in parallel on their disjoint GPUs to eliminate ~3 min of serial startup latency.
    parallel_init = (not args.colocate) and os.environ.get("MILES_ASYNC_PARALLEL_INIT", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if parallel_init:
        logger.info("[ASYNC-INIT] Initializing rollout components and training models in parallel (colocate=False).")
        rollout_components, (actor_info, critic_info) = await asyncio.gather(
            create_rollout_components(args, capability=capability, trainer_handles=trainer_handles),
            init_training_models_core(args, handles=trainer_handles),
        )
        inference_controller, rollout_executor, num_rollout_per_epoch = rollout_components
        await bind_training_models_to_rollout(args, actor_info, rollout_executor)
        actor_model = actor_info.handle
        critic_model = critic_info.handle if critic_info is not None else None
        disposer.add(inference_controller, rollout_executor)
        disposer.add(critic_model, actor_model)
    else:
        # create the rollout manager, with sglang engines inside.
        # need to initialize rollout manager first to calculate num_rollout
        inference_controller, rollout_executor, num_rollout_per_epoch = await create_rollout_components(
            args, capability=capability, trainer_handles=trainer_handles
        )
        disposer.add(inference_controller, rollout_executor)

        # create the actor and critic models
        actor_model, critic_model = await create_training_models(args, rollout_executor, handles=trainer_handles)
        disposer.add(critic_model, actor_model)

    disposer.add(
        maybe_start_api_server(
            args,
            trainer_models={"actor": actor_model},
            inference_controller=inference_controller,
            capability=capability,
        )
    )
    disposer.add(rollout_executor)
    maybe_start_mini_ft_controller(args)

    if args.fully_async and args.update_weights_interval == 1:
        logger.info(
            "[ASYNC-SNAPSHOT] Skipping per-rollout output snapshot deepcopy "
            "(fully_async + update_weights_interval=1 trains every fetched rollout before save)"
        )
        await rollout_executor.skip_output_snapshot_copies()

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)

    if args.check_weight_update_equal:
        await inference_controller.check_weights(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    eval_dispatcher = EvalDispatcher(args, actor_model, rollout_executor)
    disposer.add(eval_dispatcher.drain)

    if args.eval_interval is not None and args.start_rollout_id == 0 and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)

    async def save_training_model(model, rollout_id, force_sync):
        if args.use_critic and args.offload_train:
            await model.onload()
        await model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic and args.offload_train:
            await model.offload()

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        await inference_controller.prepare_rollout(rollout_id)
        return await rollout_executor.get(rollout_id)

    # async train loop.
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))

    async def _run_with_peer_resync_while_actor_busy(coro):
        return await run_with_peer_resync_while_actor_busy(
            coro, args=args, inference_controller=inference_controller
        )

    # Overlap Megatron Step-0 JIT/CUDA kernel compilation with the initial rollout wait window
    # without stepping the optimizer or modifying any weights / Adam state.
    if (not args.colocate) and os.environ.get("MILES_ASYNC_WARMUP_TRAIN", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        logger.info("[ASYNC-WARMUP] Triggering no-step training warmup while initial rollout runs...")
        await _run_with_peer_resync_while_actor_busy(actor_model.warmup_no_step())
        logger.info("[ASYNC-WARMUP] No-step training warmup finished; resuming wait for initial rollout batch.")

    async def _await_rollout_with_pending_resync(fut: asyncio.Task):
        """Await the next rollout batch; when external engines are used and Actor is idle,
        immediately resync & re-admit any restarted inference engine sitting in StatePendingWeights."""
        if not (args.rollout_external and not args.colocate):
            return await fut
        poll_secs = float(os.environ.get("MILES_EXTERNAL_ENGINE_RESYNC_POLL_SECS", "10.0") or "10.0")
        if poll_secs <= 0:
            return await fut

        while not fut.done():
            done, _ = await asyncio.wait({fut}, timeout=poll_secs)
            if done:
                break
            try:
                statuses = await inference_controller.get_cell_statuses()
                pending = _find_pending_weight_cells(statuses)
                if pending:
                    logger.info(
                        "[EXTERNAL-ENGINE-RESYNC] Detected restarted external engine(s) pending weights: %s; "
                        "reconnecting NCCL & syncing latest weights while Actor is idle",
                        pending,
                    )
                    await update_weights(args, actor_model, rollout_executor, inference_controller)
            except Exception:
                logger.warning("[EXTERNAL-ENGINE-RESYNC] Pending-engine resync check failed", exc_info=True)
        return await fut

    from miles.backends.megatron_utils.checkpoint import assert_checkpoint_writes_allowed
    from miles.ray.rollout.metrics import append_metrics_jsonl, build_step_wall_time_metrics
    from miles.utils.metric_utils import compute_rollout_step, namespace_metrics
    from miles.utils.tracking_utils import tracking

    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if _hard_wall_deadline_epoch is not None and time.time() >= _hard_wall_deadline_epoch:
            logger.warning(
                "[HARD-WALL-DEADLINE] Remote wall deadline reached (epoch=%.1f) before rollout_id=%d; stopping cleanly.",
                _hard_wall_deadline_epoch,
                rollout_id,
            )
            break
        _t_step_start = time.perf_counter()
        step_rollout_secs = 0.0
        step_train_secs = 0.0
        step_release_secs = 0.0
        step_sync_secs = 0.0
        step_save_secs = 0.0
        step_eval_secs = 0.0

        # Sync the last generation
        if rollout_data_next_future is not None:
            _t_rollout = time.perf_counter()
            rollout_data_curr_ref = await _await_rollout_with_pending_resync(rollout_data_next_future)
            step_rollout_secs = time.perf_counter() - _t_rollout

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0

        # A fully-async producer keeps generating without a pending get(). When
        # weights will change, defer the next drain so it uses the new version.
        defer_next_drain = args.fully_async and has_next_rollout and weight_update_due
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        _t_train = time.perf_counter()
        if args.use_critic:
            values = await _run_with_peer_resync_while_actor_busy(
                critic_model.train(rollout_id, rollout_data_curr_ref)
            )
            if args.offload_train:
                await critic_model.offload()
            if rollout_id >= args.num_critic_only_steps:
                await _run_with_peer_resync_while_actor_busy(
                    actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
                )
                if args.offload_train:
                    await actor_model.offload()
            remove_train_output_refs(values)
        else:
            await _run_with_peer_resync_while_actor_busy(
                actor_model.train(rollout_id, rollout_data_curr_ref)
            )
        step_train_secs = time.perf_counter() - _t_train
        _t_release = time.perf_counter()
        remove_rollout_data_refs(args, rollout_data_curr_ref)
        await rollout_executor.release(rollout_id)
        step_release_secs = time.perf_counter() - _t_release

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if external_save or should_save(args, rollout_id, num_rollout_per_epoch):
            # Fail-closed CPFS guard before periodic, final, or sentinel-triggered checkpoint writes.
            assert_checkpoint_writes_allowed(getattr(args, "save", None))
            _t_save = time.perf_counter()
            is_debug_exit_step = (
                args.debug_exit_after_rollout is not None
                and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
            )
            force_sync = external_save or rollout_id == args.num_rollout - 1 or is_debug_exit_step
            await _run_with_peer_resync_while_actor_busy(
                save_training_model(actor_model, rollout_id, force_sync)
            )
            if args.use_critic:
                await _run_with_peer_resync_while_actor_busy(
                    save_training_model(critic_model, rollout_id, force_sync)
                )
            await rollout_executor.save(rollout_id)
            if external_save:
                os.remove(args.save_trigger_sentinel)
            step_save_secs = time.perf_counter() - _t_save

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            if not args.fully_async:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = (await x) if (x := rollout_data_next_future) is not None else None
                rollout_data_next_future = None
            _t_sync = time.perf_counter()
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            step_sync_secs = time.perf_counter() - _t_sync
            if defer_next_drain and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch, args.num_rollout):
            _t_eval = time.perf_counter()
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)
            step_eval_secs = time.perf_counter() - _t_eval

        # TC-03 Day-1 per-step wall-time breakdown (rollout / train / release / sync / save / eval / overhead / total).
        wall_metrics = build_step_wall_time_metrics(
            rollout_secs=step_rollout_secs,
            train_secs=step_train_secs,
            release_secs=step_release_secs,
            sync_secs=step_sync_secs,
            save_secs=step_save_secs,
            eval_secs=step_eval_secs,
            total_wall_secs=time.perf_counter() - _t_step_start,
        )
        step = compute_rollout_step(args, rollout_id)
        ns_wall, step_key = namespace_metrics(wall_metrics, trainer_model_id=None, step_name="rollout/step", step=step)
        tracking.log(args, ns_wall, step_key=step_key)
        append_metrics_jsonl(args, {"event": "step_wall_time", "rollout_id": rollout_id, "step": step, **ns_wall})

        if (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        ):
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break

    # Explicitly drain any in-flight async saves before normal loop exit so finalize/post-save errors propagate.
    await actor_model.finalize_pending_async_save(terminate=True)
    if args.use_critic:
        await critic_model.finalize_pending_async_save(terminate=True)


if __name__ == "__main__":
    asyncio.run(with_disposer(train, parse_orchestrator_startup_info()))
