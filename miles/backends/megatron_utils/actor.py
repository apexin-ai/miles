import atexit
import logging
import os
import shutil
from contextlib import ExitStack, nullcontext

import torch
import torch.distributed as dist
from megatron.training.async_utils import maybe_finalize_async_save
from torch_memory_saver import torch_memory_saver

from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.megatron_utils.hf_export import save_hf_model
from miles.backends.megatron_utils.lora.utils import is_lora_enabled, lora_rollout_enabled
from miles.backends.megatron_utils.megatron_config import has_megatron_checkpoint
from miles.backends.megatron_utils.megatron_to_hf import converter_model_name
from miles.backends.megatron_utils.rematerialize_utils import build_main_cast_context
from miles.backends.megatron_utils.update_weight.hf_weight_iterator import get_hf_weight_iterator
from miles.backends.training_utils.data.rollout import (
    DataIterator,
    get_data_iterator,
    get_num_rollouts,
    get_rollout_data,
)
from miles.backends.training_utils.loss.objective import (
    compute_advantages_and_returns,
    get_log_probs_and_entropy,
    get_values,
    log_train_advantage_computation_event,
)
from miles.backends.training_utils.metrics import train_dump
from miles.backends.training_utils.metrics.log_utils import log_cpu_memory, log_perf_data, log_rollout_data
from miles.backends.training_utils.model_companion import (
    ModelCompanionInstallationUtils,
    ModelCompanionWeightVersionUtils,
)
from miles.backends.training_utils.replay.data import fill_replay_data, register_replay_list_sequential
from miles.backends.training_utils.types import TrainStepOutput
from miles.backends.training_utils.weight_update.hf_passthrough import hf_export_passthrough
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.backends.training_utils.weight_update.updater import WeightUpdater
from miles.dashboard import hooks as dashboard_hooks
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.specs.train import compute_trainer_pool_id
from miles.ray.train_actor import TrainRayActor, WeightUpdateOutput
from miles.utils import object_store
from miles.utils.argparse_utils import inplace_modify_args
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles.utils.audit_utils.event_logger.logger import event_logger_context
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.context_utils import with_defer
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.logging_utils import rebind_env_reporting
from miles.utils.lora.utils import build_lora_config, is_multi_lora_enabled
from miles.utils.memory_utils import clear_memory, print_memory
from miles.utils.misc import partition
from miles.utils.object_store import StoreObjectRef, ValueSpec
from miles.utils.reloadable_process_group import destroy_process_groups, monkey_patch_torch_dist, reload_process_groups
from miles.utils.replay_base import all_replay_managers, routing_replay_manager
from miles.utils.test_utils.fault_injector.actions.base import FaultHookContext, FaultHookResources
from miles.utils.test_utils.fault_injector.controller import fault_hook_controller
from miles.utils.test_utils.fault_injector.models import FaultHookOwner
from miles.utils.timer import Timer, inverse_timer, timer
from miles.utils.tracking_utils.structured_log import with_logs
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.types import RolloutBatch
from miles.utils.workers.naming import compute_cell_id
from miles.utils.workers.rpc.common.wire_types import Pickled

from ...utils.profile_utils import TrainProfiler
from ...utils.tensor_backper import TensorBackuper
from ..training_utils.parallel import get_parallel_state
from .checkpoint import load_checkpoint
from .ft.checkpoint_transfer import recv_ckpt
from .ft.checkpoint_transfer import send_ckpt as _send_ckpt
from .ft.in_memory_checkpoint import InMemoryCheckpointManager
from .ft.indep_dp import reconfigure_indep_dp_group
from .initialize import RandomState, init, is_first_replica_megatron_main_rank, is_local_replica_megatron_main_rank
from .model import (
    LoadCheckpointOutput,
    TrainStepOutcome,
    build_model_and_optimizer,
    forward_only,
    load_model_state,
    save,
    train,
    warmup_forward_backward_no_step,
)
from .named_weights import named_params_and_buffers
from .optimizer_utils import reset_optimizer_state
from .parallel import verify_allgather_cp_support, verify_megatron_parallel_state
from .replay_utils import register_replay_list_moe

logging.getLogger("megatron").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

CRITIC_VALUES_VALUE_SPEC: dict[str, ValueSpec] = {"values": ValueSpec(codec="typed_ragged")}


def _rl_clear_custom_weight_caches() -> int:
    """Clear B300/SM90 step-level MXFP8 weight caches before offload or model switch.

    Enabled by default (`MILES_RL_CLEAR_CUSTOM_WEIGHT_CACHES=1`). Prevents
    torch_memory_saver from backing up/restoring ~28-29 GiB/GPU of dead
    step-level quantized weight caches on sleep()/wake_up(), and prevents
    stale MXFP8 weights after _switch_model() (e.g. ref/teacher/old_actor).
    """
    if os.environ.get("MILES_RL_CLEAR_CUSTOM_WEIGHT_CACHES", "1").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return 0
    cleared = 0
    for mod_name, fn_name in (
        ("miles.kernels.moe.grouped_mlp_b300", "clear_b300_moe_weight_cache"),
        ("miles.kernels.linear.dense_mxfp8_b300", "clear_b300_dense_mxfp8_cache"),
        ("miles.kernels.moe.deepgemm_grouped_mlp_sm90", "clear_sm90_moe_weight_cache"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            fn = getattr(mod, fn_name, None)
            if fn is not None:
                fn()
                cleared += 1
        except Exception:
            pass
    return cleared


def _rl_keep_process_groups_enabled() -> bool:
    """Opt-in (`MILES_RL_KEEP_PROCESS_GROUPS=1`): keep Megatron NCCL process groups alive across sleep/sync."""
    return os.environ.get("MILES_RL_KEEP_PROCESS_GROUPS", "0").strip().lower() in ("1", "true", "yes", "on")


def _rl_host_ram_used_fraction() -> float | None:
    """Read Linux host RAM used fraction from /proc/meminfo without external deps."""
    try:
        mem_total = 0
        mem_avail = 0
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail = int(line.split()[1])
                if mem_total and mem_avail:
                    break
        if mem_total > 0:
            return max(0.0, min(1.0, (mem_total - mem_avail) / float(mem_total)))
    except Exception:
        pass
    return None


def _rl_sleep_clear_host_memory() -> bool:
    """Return whether sleep() should call _host_emptyCache().

    When `MILES_RL_SKIP_HOST_EMPTY_CACHE=1`, keeps PyTorch's pinned host pool warm
    across RL sleep/wake cycles as long as host RAM usage stays strictly below
    `MILES_RL_HOST_CACHE_MAX_RSS_FRAC` (default 0.85). Fails closed to True if
    host memory cannot be read or exceeds the watermark.
    """
    if os.environ.get("MILES_RL_SKIP_HOST_EMPTY_CACHE", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return True
    try:
        max_frac = float(os.environ.get("MILES_RL_HOST_CACHE_MAX_RSS_FRAC", "0.85"))
    except ValueError:
        max_frac = 0.85
    used_frac = _rl_host_ram_used_fraction()
    if used_frac is None or used_frac >= max_frac:
        return True
    return False


def _setup_disk_offload_reclaim(disk_dir: str) -> None:
    """Wipe this rank's train disk-offload dir on startup and re-arm the atexit wipe.

    torch_memory_saver unlinks each backup file as its allocation is freed on a
    graceful teardown, but a SIGKILL'd run leaves stale files behind. The dir is
    per-rank (see actor_factory), so clearing it wholesale touches nobody else.
    """
    if not disk_dir:
        return
    shutil.rmtree(disk_dir, ignore_errors=True)
    os.makedirs(disk_dir, exist_ok=True)
    atexit.register(shutil.rmtree, disk_dir, ignore_errors=True)
    logger.info(f"Train disk-offload reclaim armed for {disk_dir} (startup wipe + atexit)")


class MegatronTrainRayActor(TrainRayActor):
    @property
    def _trains_indexers(self) -> bool:
        # Megatron leaves --dsa-indexer-loss-coeff None unless set, which like 0 means no indexer loss
        return (self.args.backend.dsa_indexer_loss_coeff or 0) > 0

    @with_logs
    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:
        if recv_ckpt_src_rank is not None:
            assert ckpt_load_config is None, "Peer recovery does not use disk checkpoint load inputs"
            ckpt_load_config = MegatronCkptLoadConfig.for_peer_recovery()
        assert ckpt_load_config is not None, "Megatron initialization requires checkpoint load inputs"
        self.weight_updater: WeightUpdater | None = None
        self.snapshot_publisher: SnapshotPublisher | None = None
        monkey_patch_torch_dist()

        self._last_rollout_id: int | None = None
        self._cell_index = indep_dp_info.cell_index
        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)

        for m in all_replay_managers:
            m.register_replay_list_func = register_replay_list_sequential
        routing_replay_manager.register_replay_list_func = register_replay_list_moe

        init(
            args,
            indep_dp_store_addr=indep_dp_store_addr,
            indep_dp_info=indep_dp_info,
            ckpt_load_config=ckpt_load_config,
        )

        trainer_pool_id = compute_trainer_pool_id(args.trainer_id)
        fault_hook_controller.configure(
            resources=FaultHookResources(args=args),
            owner=FaultHookOwner.TRAINER_ACTOR,
            cell_id=compute_cell_id(pool_id=trainer_pool_id, cell_index=indep_dp_info.cell_index),
            rank=self._rank,
        )

        if args.dumper_enable:
            from sglang.srt.debug_utils.dumper import dumper

            dumper.apply_source_patches()

        self._is_first_replica_megatron_main_rank = is_first_replica_megatron_main_rank()

        if self._is_first_replica_megatron_main_rank:
            init_tracking(args, primary=False)

        dashboard_hooks.register_train_actor(args)

        unsupported = {"train_actor", "train_log_probs"} & set(args.profile_target)
        if unsupported and args.backend.use_pytorch_profiler:
            raise NotImplementedError(
                f"--profile-target {' '.join(sorted(unsupported))} is not supported for Megatron backend"
            )
        self.prof = TrainProfiler(args)

        self.load_hf_assets()

        self.train_parallel_config = (
            None if args.indep_dp else get_parallel_state().train_parallel_config(supports_precomputed_schedule=True)
        )
        dist.barrier(group=get_gloo_group())

        if args.offload_train:
            if (x := args.train_memory_margin_bytes) > 0:
                # --train-memory-margin-bytes can tune this
                logger.info(f"Set torch_memory_saver.memory_margin_bytes to {x}")
                torch_memory_saver.memory_margin_bytes = x
            if args.offload_train_target == "disk":
                _setup_disk_offload_reclaim(os.environ.get("TMS_DISK_BACKUP_DIR"))

        if self.args.debug_rollout_only:
            return 0

        if role != "critic":
            for m in all_replay_managers:
                m.enabled = getattr(
                    self.args, f"use_{m.name}_replay", False
                )  # config-access-exempt: attribute selected at runtime from f'use_{m.name}_replay'
                m.enable_check_replay_result = m.enabled and self.args.ci_test

        checkpointing_context = None
        if recv_ckpt_src_rank is not None:
            ckpt_manager = recv_ckpt(
                indep_dp=get_parallel_state().indep_dp,
                src_rank=recv_ckpt_src_rank,
            )
            checkpointing_context = {"local_checkpoint_manager": ckpt_manager}
        elif args.backend.non_persistent_ckpt_type == "local":
            checkpointing_context = {"local_checkpoint_manager": InMemoryCheckpointManager()}

        # Peer recovery loads the received state, not a startup checkpoint or disk fallback.
        heal_load_overrides: dict[str, object] = (
            dict(pretrained_checkpoint=None) if recv_ckpt_src_rank is not None else {}
        )
        with ckpt_load_config.apply(args.backend):
            self.model, self.optimizer, self.opt_param_scheduler = build_model_and_optimizer(args, role=role)
        self._post_init_random_state = RandomState.capture()

        parallel_state = get_parallel_state()
        if parallel_state.cp.size > 1:
            from miles_plugins.models.hf_attention import detect_and_setup_hybrid_cp

            for model_chunk in self.model:
                detect_and_setup_hybrid_cp(
                    model_chunk, parallel_state.cp.group, parallel_state.cp.rank, parallel_state.cp.size
                )

        verify_megatron_parallel_state(self.model)
        # After the hybrid-CP setup above, which decides whether those layers read the contiguous layout.
        verify_allgather_cp_support(self.model, allgather_cp=args.allgather_cp)

        self._asleep = False
        self._grad_buffer_paused = False

        if role == "critic":
            with ckpt_load_config.apply(args.backend):
                load_output = self._load_state_core(
                    checkpointing_context=checkpointing_context,
                    overrider_for_loading=heal_load_overrides,
                    resume_from_ckpt=ckpt_load_config.resume_from_ckpt,
                )
            if self.args.offload_train:
                self.sleep()
            return load_output.start_rollout_id

        main_cast_ctx = None
        if args.rematerialize_param_from_master_weight:
            main_cast_ctx = build_main_cast_context(args, model=self.model, optimizer=self.optimizer)

        self.weights_backuper = TensorBackuper.create(
            source_getter=self._actor_weights_to_back_up,
            main_cast_ctx=main_cast_ctx,
        )
        self._active_model_tag: str | None = "actor"

        if self.args.backend.vocab_size is None:
            with self.args.backend.mutable():
                self.args.backend.vocab_size = self.tokenizer.vocab_size

        with ckpt_load_config.apply(args.backend):
            load_output = self._load_state_core(
                checkpointing_context=checkpointing_context,
                overrider_for_loading=heal_load_overrides,
                resume_from_ckpt=ckpt_load_config.resume_from_ckpt,
            )

        self._init_training_state()

        self.rollout_data_postprocess = None
        if (x := self.args.rollout_data_postprocess_path) is not None:
            from miles.utils.function_registry import load_function

            self.rollout_data_postprocess = load_function(x)

        if self.args.offload_train:
            self.sleep()

        self.prof.on_init_end()

        return load_output.start_rollout_id

    def _init_training_state(self) -> None:
        args = self.args
        self._init_weight_updater_and_publisher(
            update_weights=not args.debug_train_only,
            publish_snapshots=(
                args.save_hf is not None
                or (args.eval_uses_snapshots and args.eval_hf_dir is not None)
                or (is_lora_enabled(args) and args.backend.save is not None and args.megatron_to_hf_mode != "raw")
            ),
        )

    def _init_weight_updater_and_publisher(self, *, update_weights: bool, publish_snapshots: bool) -> None:
        args = self.args
        model_name = converter_model_name(args, self.hf_config)
        quantization_config = getattr(
            self.hf_config, "quantization_config", None
        )  # config-access-exempt: model-family schemas differ in optional quantization_config metadata
        self.weight_updater = None
        self.snapshot_publisher = None

        if update_weights:
            is_lora = lora_rollout_enabled(args)
            self.weight_updater = WeightUpdater(
                args,
                self.model,
                weights_getter=self._get_actor_weights,
                model_name=model_name,
                quantization_config=quantization_config,
                iterator_factory=get_hf_weight_iterator,
                parallel_state=get_parallel_state(),
                is_lora=is_lora,
                lora_sync_config=(
                    build_lora_config(args, target_modules=args.lora_adapter_targets) if is_lora else None
                ),
            )

        if publish_snapshots:
            is_lora = is_lora_enabled(args)
            iterator = get_hf_weight_iterator(
                args,
                self.model,
                required_placement=WeightUpdatePlacement(gather_pp=True),
                model_name=model_name,
                quantization_config=None if is_lora else quantization_config,
            )
            self.snapshot_publisher = SnapshotPublisher(
                iterator,
                build_lora_config(args, target_modules=args.lora_adapter_targets) if is_lora else None,
                # fixed from the config the run started with, so a base checkpoint changed later fails the export
                export_passthrough=hf_export_passthrough(self.hf_config.model_type, args),
            )

    def _clear_quantized_weight_workspaces(self) -> None:
        if not (
            self.args.clear_quantized_weight_workspaces_on_offload
            # A captured CUDA graph replays with the workspace address baked in.
            and self.args.backend.cuda_graph_impl == "none"
        ):
            return
        _rl_clear_custom_weight_caches()
        if self.args.backend.transformer_impl != "transformer_engine":
            return
        from transformer_engine.pytorch.module.base import TransformerEngineBaseModule

        for model_chunk in self.model:
            for module in model_chunk.modules():
                if isinstance(module, TransformerEngineBaseModule):
                    module._fp8_workspaces.clear()

    @with_logs
    def load_state(self, ckpt_load_config: MegatronCkptLoadConfig | None) -> int:
        assert ckpt_load_config is not None, "Megatron reload requires checkpoint load inputs"
        resume_from_ckpt = ckpt_load_config.resume_from_ckpt
        assert self.is_initialized()

        # reloading does not support things like these
        assert not self.args.debug_rollout_only
        assert not is_lora_enabled(self.args)
        assert not is_multi_lora_enabled(self.args)
        assert not self.args.colocate
        assert not self.args.rematerialize_param_from_master_weight
        assert self.args.backend.non_persistent_ckpt_type != "local"
        assert not self.args.offload_train
        assert not self.args.backend.use_pytorch_profiler
        assert not self.args.backend.record_memory_history
        assert not self.args.keep_old_actor, (
            "--keep-old-actor holds a second copy of the actor this reload does not roll back, so the run would "
            "compare the reloaded actor against weights of a rollout it no longer stands at"
        )
        assert not (
            self.with_ref and self.args.ref_update_interval is not None
        ), "--ref-update-interval keeps the reference in memory only, and no checkpoint holds it"

        self._finalize_pending_async_save()

        if not resume_from_ckpt and not (
            ckpt_load_config.ckpt_step is not None
            and has_megatron_checkpoint(ckpt_load_config.load, ckpt_step=ckpt_load_config.ckpt_step)
        ):
            assert self.args.megatron_to_hf_mode != "bridge", "bridge mode unsupported"
            assert ckpt_load_config.finetune
            assert ckpt_load_config.no_load_optim
            assert ckpt_load_config.no_load_rng
            assert ckpt_load_config.ckpt_step == self.args.ref_ckpt_step

        if self.opt_param_scheduler is not None:
            self.opt_param_scheduler.num_steps = 0

        if resume_from_ckpt:
            overrider_for_loading: dict[str, object] = dict(
                load=ckpt_load_config.load, ckpt_step=None, finetune=False, no_load_optim=False, no_load_rng=False
            )
        else:
            logger.info("No checkpoint to resume; loading initial weights from %r", ckpt_load_config.load)
            overrider_for_loading = {}
            reset_optim = ckpt_load_config.finetune or ckpt_load_config.no_load_optim
            if reset_optim:
                assert not self.args.backend.fp16
                assert not self.args.backend.use_precision_aware_optimizer
                assert not self.args.backend.optimizer_cpu_offload
                assert not self.args.backend.offload_optimizer_states
            if ckpt_load_config.finetune or ckpt_load_config.no_load_rng:
                self._post_init_random_state.restore()
            if reset_optim and self.optimizer is not None:
                reset_optimizer_state(
                    self.optimizer,
                    stream_optimizer_state_to_disk=self.args.stream_optimizer_state_to_disk,
                    chunked_optimizer_state_offload=self.args.backend.chunked_optimizer_state_offload,
                )

        with ckpt_load_config.apply(self.args.backend):
            load_output = self._load_state_core(
                checkpointing_context=None,
                overrider_for_loading=overrider_for_loading,
                resume_from_ckpt=resume_from_ckpt,
            )
        self._last_rollout_id = None

        rebind_env_reporting(self.args)
        logger.info(f"load_state rolled this trainer back to checkpoint iteration {load_output.loaded_rollout_id}")
        return load_output.start_rollout_id

    def _load_state_core(
        self, *, checkpointing_context: dict | None, overrider_for_loading: dict[str, object], resume_from_ckpt: bool
    ) -> LoadCheckpointOutput:
        with self.args.backend.mutable(), inplace_modify_args(self.args.backend, overrider_for_loading):
            load_output = load_model_state(
                self.args,
                model=self.model,
                optimizer=self.optimizer,
                opt_param_scheduler=self.opt_param_scheduler,
                role=self.role,
                checkpointing_context=checkpointing_context,
                resume_from_ckpt=resume_from_ckpt,
            )

        if self.role != "critic":
            self._load_auxiliary_checkpoints()
            self._switch_model("actor")

        from miles.backends.megatron_utils import async_ckpt as _async_ckpt

        self._init_forkfree_async_ckpt(_async_ckpt)

        # empty cache after initialization
        clear_memory()

        return load_output

    def _load_auxiliary_checkpoints(self) -> None:
        if self._enable_weight_backup:
            self.weights_backuper.backup("actor")

        if self.with_ref:
            self.load_other_checkpoint("ref", self.args.ref_load)

        # Load teacher model for Megatron-based on-policy distillation
        if self.with_opd_teacher:
            self.load_other_checkpoint("teacher", self.args.opd_teacher_load)

        if self.args.keep_old_actor:
            # Load old_actor checkpoint
            self.load_other_checkpoint("old_actor", self.args.backend.load)
            # Create rollout_actor as a copy of current actor
            if self.args.update_weights_interval == 1:
                self.weights_backuper.backup("rollout_actor")

    def _disable_async_save_fail_closed(self) -> None:
        if hasattr(self.args.backend, "force_all_mutable"):
            with self.args.backend.force_all_mutable():
                self.args.backend.async_save = False
        else:
            self.args.backend.async_save = False

    def _init_forkfree_async_ckpt(self, async_ckpt_mod) -> None:
        if self.args.backend.async_save:
            if async_ckpt_mod.is_enabled(async_save_requested=True):
                installed = async_ckpt_mod.install_forkfree_async_ckpt()
                if not installed and not getattr(self.args.backend, "use_persistent_ckpt_worker", False):
                    logger.warning(
                        "[WAVE2-ASYNC-CKPT] Failed to install fork-free async writer without "
                        "--use-persistent-ckpt-worker; disabling async_save (fail-closed)."
                    )
                    self._disable_async_save_fail_closed()
            elif not getattr(self.args.backend, "use_persistent_ckpt_worker", False):
                logger.warning(
                    "[WAVE2-ASYNC-CKPT] MILES_FORKFREE_ASYNC_SAVE is disabled without "
                    "--use-persistent-ckpt-worker; disabling async_save (fail-closed)."
                )
                self._disable_async_save_fail_closed()
        elif async_ckpt_mod.is_enabled(async_save_requested=False):
            async_ckpt_mod.install_forkfree_async_ckpt()

    def _finalize_pending_async_save(self, *, terminate: bool = False) -> None:
        if not self.args.backend.async_save:
            return

        maybe_finalize_async_save(blocking=True, terminate=terminate)

    def finalize_pending_async_save(self, terminate: bool = False) -> None:
        """Collectively block until any in-flight async checkpoint save finishes and runs post-save hooks."""
        self._finalize_pending_async_save(terminate=terminate)

    def _poll_pending_async_save(self) -> None:
        if not self.args.backend.async_save:
            return

        from megatron.training.async_utils import is_empty_async_queue

        if not is_empty_async_queue():
            maybe_finalize_async_save(blocking=False)

    @with_logs
    @timer
    def sleep(self) -> None:
        assert self.args.offload_train
        if self._asleep:
            logger.info("sleep() called while already offloaded; skipping")
            return

        self._finalize_pending_async_save()
        self._clear_quantized_weight_workspaces()
        clear_memory(clear_host_memory=_rl_sleep_clear_host_memory(), force=True)
        print_memory("before offload model")
        should_log_cpu_memory = is_first_replica_megatron_main_rank() and self._last_rollout_id is not None

        if not _rl_keep_process_groups_enabled():
            destroy_process_groups()

        if self.args.rematerialize_param_from_master_weight and self.role == "actor":
            # Params stay resident for update_weights, which pauses them afterwards.
            torch_memory_saver.pause(tag="grad_buffer")
            torch_memory_saver.pause(tag="default")
        elif lora_rollout_enabled(self.args):
            # adapter params keep their host backup in "default"; the grad buffers have none
            if not self._grad_buffer_paused:
                torch_memory_saver.pause(tag="grad_buffer")
                self._grad_buffer_paused = True
            torch_memory_saver.pause(tag="default")
        else:
            torch_memory_saver.pause(tag=None)

        self._asleep = True
        print_memory("after offload model")

        if should_log_cpu_memory:
            log_cpu_memory(self._last_rollout_id, self.args, "after_offload_train")

    @with_logs
    @timer
    def offload_grad_buffer(self) -> None:
        """Free the LoRA grad buffers ahead of sleep(), so the engine can resume its weights first."""
        assert self.args.offload_train
        assert lora_rollout_enabled(self.args), "only LoRA keeps its grad buffers in a no-backup region"
        if self._asleep or self._grad_buffer_paused:
            return
        print_memory("before offload grad buffer")
        torch_memory_saver.pause(tag="grad_buffer")
        self._grad_buffer_paused = True
        print_memory("after offload grad buffer")

    @with_logs
    @timer
    def wake_up(self) -> None:
        assert self.args.offload_train
        if not self._asleep:
            logger.info("wake_up() called while already resident; ensuring process groups only")
            reload_process_groups()
            return
        print_memory("before wake_up model")

        if lora_rollout_enabled(self.args):
            torch_memory_saver.resume(tag="default")
            torch_memory_saver.resume(tag="grad_buffer")
            self._grad_buffer_paused = False
        else:
            torch_memory_saver.resume(tag=None)

        clear_memory()
        reload_process_groups()
        self._asleep = False
        print_memory("after wake_up model")

    @property
    def _weight_sync_reads_tms_backup(self) -> bool:
        """Under colocated LoRA the frozen base already has a memory-saver host backup; a
        pinned "actor" copy of it would duplicate the whole base per rank. Model switching
        still needs the real backups, and a disk offload target leaves no host backup to read."""
        return (
            self.args.colocate
            and is_lora_enabled(self.args)
            and self.args.offload_train_target == "cpu"
            and not self._switches_models
        )

    @property
    def _switches_models(self) -> bool:
        """Restoring another model's weights needs a full host backup of every model."""
        return self.with_ref or self.with_opd_teacher or self.args.keep_old_actor

    @property
    def _host_backup_skips_frozen_params(self) -> bool:
        """Colocated LoRA whose sync never sends the frozen base (the engines keep it) and that
        switches no models: a host copy of frozen params is never read, and costs the whole
        base per rank, which is what an --offload-train-target=disk run cannot afford."""
        return (
            self.args.colocate
            and is_lora_enabled(self.args)
            and not self.args.lora_sync_sends_base
            and not self._switches_models
        )

    def _actor_weights_to_back_up(self):
        weights = self._named_actor_weights(include_model_companion=True)
        if not self._host_backup_skips_frozen_params:
            return weights
        return (
            (name, tensor)
            for name, tensor in weights
            if tensor.requires_grad or ModelCompanionInstallationUtils.is_companion_parameter(name)
        )

    @property
    def _enable_weight_backup(self) -> bool:
        """Keep host weights for model switching and weight sync while offloaded."""
        if self._weight_sync_reads_tms_backup:
            return False
        return (
            self.with_ref
            or self.with_opd_teacher
            or self.args.keep_old_actor
            or self.args.colocate
            or self.args.offload_train
        )

    def _switch_model(self, target_tag: str) -> None:
        if not self._enable_weight_backup:
            return
        if target_tag not in self.weights_backuper.backup_tags:
            raise ValueError(f"Cannot switch to unknown model tag: {target_tag}")
        self.weights_backuper.restore(target_tag)
        _rl_clear_custom_weight_caches()
        self._active_model_tag = target_tag

    def _set_replay_stage(self, stage: str) -> None:
        for m in all_replay_managers:
            m.stage = stage

    @with_logs
    def _compute_log_prob(
        self,
        data_iterator: list[DataIterator],
        num_microbatches: list[int],
        rollout_id: int,
        store_prefix: str = "",
    ) -> dict[str, list[torch.Tensor]]:

        with timer(f"{store_prefix}log_probs"):
            return forward_only(
                get_log_probs_and_entropy,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                rollout_id=rollout_id,
                store_prefix=store_prefix,
                fp32_output=False,
                use_rollout_sampling_mask=store_prefix == "" and self.args.use_sampling_support_replay,
            )

    @with_logs
    @event_logger_context(
        lambda _self, rollout_id, rollout_data_ref, witness_info=None, attempt=0, external_data=None: dict(
            rollout_id=rollout_id, attempt=attempt
        )
    )
    def train(
        self,
        rollout_id: int,
        rollout_data_ref: StoreObjectRef | list[StoreObjectRef],
        witness_info: WitnessInfo | None = None,
        attempt: int = 0,
        external_data: TrainStepOutput | None = None,
    ) -> TrainStepOutput:
        self._heartbeat.bump()
        self._last_rollout_id = rollout_id
        if self.args.offload_train and self._asleep:
            self.wake_up()

        with ExitStack() as stack:
            with timer("data_preprocess"):
                rollout_data, store_get_result = get_rollout_data(
                    args=self.args,
                    rollout_data_ref=rollout_data_ref,
                    output_store_read=self.output_store_read,
                    witness_info=witness_info,
                    train_parallel_config=get_parallel_state().train_parallel_config(
                        supports_precomputed_schedule=True
                    ),
                )
                stack.enter_context(store_get_result)
                if self.args.debug_rollout_only:
                    log_rollout_data(rollout_id, self.args, rollout_data)
                    return TrainStepOutput(outcome=TrainStepOutcome.NORMAL)

            if self.role == "critic":
                with timer("critic_train"):
                    result = self._train_critic(rollout_id, rollout_data)
            else:
                result = self._train_actor(
                    rollout_id,
                    rollout_data,
                    external_data=external_data,
                    witness_info=witness_info,
                    attempt=attempt,
                )

            self._publish_model_companion_info(rollout_id=rollout_id, attempt=attempt, result=result)
            return result

    @with_logs
    def warmup_no_step(self) -> None:
        """Warm up DeepGEMM/Triton/DSA/DeepEP/NCCL training kernels via synthetic fwd+bwd without stepping optimizer."""
        if self.role != "actor" or self.args.debug_rollout_only:
            return
        if self.args.offload_train and self._asleep:
            return

        import time as _time

        from miles.backends.training_utils.data.context_parallel import slice_log_prob_with_cp
        from miles.backends.training_utils.data.rollout import _rollout_logprob_dtype

        t0 = _time.perf_counter()
        parallel_state = get_parallel_state()
        dev = torch.cuda.current_device()
        cp_size = int(parallel_state.cp.size)
        tp_size = int(parallel_state.tp.size)
        pp_size = int(parallel_state.pp.size)
        vpp_size = int(parallel_state.vpp_size)

        pad_mult = int(getattr(self.args, "data_pad_size_multiplier", 128) or 128)
        max_compress = max(self.args.backend.compress_ratios) if self.args.backend.compress_ratios else 0
        seq_align = max(tp_size * pad_mult, cp_size * 2 * max(1, max_compress))
        if cp_size > 1:
            seq_align = max(seq_align, 2 * cp_size * tp_size * pad_mult)

        default_tok_gpu = min(int(self.args.max_tokens_per_gpu or 8192), 16384)
        warmup_tok_gpu = int(os.environ.get("MILES_ASYNC_WARMUP_TOKENS_PER_GPU", str(default_tok_gpu)))
        raw_total = max(seq_align * 2, warmup_tok_gpu * cp_size)
        total_len = max(seq_align, (raw_total // seq_align) * seq_align)
        resp_len = max(seq_align // 2, total_len // 2)
        num_mbs = int(os.environ.get("MILES_ASYNC_WARMUP_MICROBATCHES", str(max(pp_size, 2))))
        vocab_hi = min(int(getattr(self.args.backend, "padded_vocab_size", 32000) or 32000), 32000)

        if is_first_replica_megatron_main_rank():
            logger.info(
                f"[ASYNC-WARMUP] Starting no-step fwd+bwd warmup: num_mbs={num_mbs}, "
                f"total_len={total_len} ({total_len // cp_size} tok/gpu), resp_len={resp_len}, "
                f"qkv_format={self.args.qkv_format}"
            )

        try:
            gen = torch.Generator(device="cpu").manual_seed(12345)
            lp_dtype = _rollout_logprob_dtype(self.args)
            dummy_lp_full = [-1.0] * resp_len
            max_seq_arg = total_len if self.args.qkv_format == "bshd" else None
            sliced_lp = slice_log_prob_with_cp(
                dummy_lp_full, total_len, resp_len, self.args.qkv_format, max_seq_arg
            )
            local_lp = torch.as_tensor(sliced_lp, dtype=lp_dtype, device=dev)
            local_adv = torch.full_like(local_lp, 0.1, dtype=torch.float32)
            local_ret = torch.zeros_like(local_lp, dtype=torch.float32)

            tokens_list = []
            loss_masks_list = []
            for _ in range(num_mbs):
                toks = torch.randint(10, vocab_hi, (total_len,), generator=gen, dtype=torch.long).to(dev)
                tokens_list.append(toks)
                loss_masks_list.append(torch.ones(resp_len, dtype=torch.int, device=dev))

            rollout_data: RolloutBatch = {
                "tokens": tokens_list,
                "loss_masks": loss_masks_list,
                "total_lengths": [total_len] * num_mbs,
                "response_lengths": [resp_len] * num_mbs,
                "rollout_log_probs": [local_lp.clone() for _ in range(num_mbs)],
                "advantages": [local_adv.clone() for _ in range(num_mbs)],
                "returns": [local_ret.clone() for _ in range(num_mbs)],
            }
            if not self.args.use_rollout_logprobs and not self.args.skip_actor_forward_only:
                rollout_data["log_probs"] = [local_lp.clone() for _ in range(num_mbs)]
            if self.args.qkv_format == "bshd":
                rollout_data["max_seq_lens"] = [total_len] * num_mbs
                rollout_data["max_compress_ratio"] = max_compress

            # Populate balanced synthetic MoE R3 expert indices if routing replay is enabled.
            if self._use_rollout_replay(routing_replay_manager):
                num_experts = int(getattr(self.args.backend, "num_experts", None) or 0)
                topk = int(getattr(self.args.backend, "moe_router_topk", None) or 1)
                num_layers = int(getattr(self.args.backend, "num_layers", 1) or 1)
                max_stream = max(
                    (r.stream_idx + 1 for r in routing_replay_manager.replays if r.stream_idx is not None),
                    default=0,
                )
                num_streams = max(num_layers, len(routing_replay_manager.replays), max_stream)
                if num_experts > 0:
                    pos = torch.arange(total_len - 1, dtype=torch.int32).unsqueeze(1)
                    k_off = torch.arange(topk, dtype=torch.int32).unsqueeze(0)
                    base_ids = ((pos * topk + k_off) % num_experts).unsqueeze(1).expand(
                        total_len - 1, num_streams, topk
                    ).contiguous()
                    rollout_data["rollout_routed_experts"] = [base_ids for _ in range(num_mbs)]

            micro_batch_indices = [[i] for i in range(num_mbs)]
            data_iterator = [
                DataIterator(rollout_data, micro_batch_indices=micro_batch_indices) for _ in range(vpp_size)
            ]

            for m in all_replay_managers:
                if self._use_rollout_replay(m) and m.data_key in rollout_data:
                    fill_replay_data(
                        args=self.args,
                        models=self.model,
                        data_iterator=data_iterator,
                        num_microbatches=[num_mbs],
                        rollout_data=rollout_data,
                        data_key=m.data_key,
                        replay_list=m.replays,
                        register_replay_list_func=m.register_replay_list_func,
                        if_sp_region=m.if_sp_region,
                        indices_are_token_positions=m.replay_indices_are_token_positions,
                        sequence_first=m is routing_replay_manager,
                        kept_in_train_dump=False,
                    )

            self._set_replay_stage("replay_backward")
            self._log_first_train_config()
            torch.cuda.reset_peak_memory_stats(dev)
            warmup_forward_backward_no_step(
                self.args,
                self.model,
                self.optimizer,
                data_iterator,
                num_microbatches=num_mbs,
            )
            torch.cuda.synchronize()
            dt = _time.perf_counter() - t0
            peak_alloc_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
            peak_resv_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
            free_b, total_b = torch.cuda.mem_get_info(dev)
            logger.info(
                f"[ASYNC-WARMUP] Rank {dist.get_rank() if dist.is_initialized() else 0} completed "
                f"no-step fwd+bwd warmup in {dt:.1f}s (total_len={total_len}, num_mbs={num_mbs}): "
                f"peak_alloc={peak_alloc_gb:.2f}GiB peak_resv={peak_resv_gb:.2f}GiB "
                f"post_free={free_b / (1024 ** 3):.2f}/{total_b / (1024 ** 3):.2f}GiB"
            )
        except Exception as exc:
            fail_on_oom = os.environ.get("MILES_ASYNC_WARMUP_FAIL_ON_OOM", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
            if fail_on_oom and isinstance(exc, torch.OutOfMemoryError):
                logger.error(
                    f"[ASYNC-WARMUP] FATAL OOM at total_len={total_len}, num_mbs={num_mbs} "
                    f"(MILES_ASYNC_WARMUP_FAIL_ON_OOM=1): {exc!r}",
                    exc_info=True,
                )
                raise
            logger.warning(f"[ASYNC-WARMUP] Skipped/aborted cleanly due to: {exc!r}", exc_info=True)
        finally:
            for m in all_replay_managers:
                if m.enabled:
                    m.clear_all()
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            for model_chunk in self.model:
                if hasattr(model_chunk, "zero_grad_buffer"):
                    model_chunk.zero_grad_buffer()
            clear_memory()
            if dist.is_initialized():
                dist.barrier()

    @with_logs
    def _train_critic(self, rollout_id: int, rollout_data: RolloutBatch) -> TrainStepOutput:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        rollout_data.update(
            forward_only(
                get_values,
                self.args,
                self.model,
                data_iterator,
                num_microbatches,
                rollout_id=rollout_id,
            )
        )

        compute_advantages_and_returns(self.args, rollout_data)

        assert self.args.loss_type == "value_loss"
        self._log_first_train_config()
        train_step_outcome: TrainStepOutcome = train(
            self.args,
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            data_iterator,
            num_microbatches,
            get_num_rollouts(self.args, rollout_data, len(num_microbatches)),
            witness_info=None,
            attempt=0,
        )

        self._heartbeat.bump()
        values = None
        if get_parallel_state().is_pp_last_stage and "values" in rollout_data:
            # Ship by object reference
            values = object_store.get_instance().put(
                value={"values": [value.detach().cpu() for value in rollout_data["values"]]},
                value_spec=CRITIC_VALUES_VALUE_SPEC,
            )
        return TrainStepOutput(outcome=train_step_outcome, values=values)

    def _use_rollout_replay(self, m) -> bool:
        return getattr(
            self.args, f"use_rollout_{m.name}_replay", False
        )  # config-access-exempt: attribute selected at runtime from f'use_rollout_{m.name}_replay'

    @with_logs
    def _train_actor(
        self,
        rollout_id: int,
        rollout_data: RolloutBatch,
        external_data=None,
        *,
        witness_info: WitnessInfo | None,
        attempt: int,
    ) -> TrainStepOutput:
        # Create data iterator for log_probs and train.
        data_iterator, num_microbatches = get_data_iterator(self.args, self.model, rollout_data)
        num_optimizer_steps = len(num_microbatches)
        skip_actor_forward_only = self.args.skip_actor_forward_only
        if skip_actor_forward_only:
            option = "--skip-actor-forward-only"
            assert num_optimizer_steps == 1, f"{option} requires 1 optimizer step, got {num_optimizer_steps}"
            assert rollout_data.get("log_probs") is None, f"{option} requires rollout data without actor log probs"

        for m in all_replay_managers:
            if self._use_rollout_replay(m):
                fill_replay_data(
                    args=self.args,
                    models=self.model,
                    data_iterator=data_iterator,
                    num_microbatches=num_microbatches,
                    rollout_data=rollout_data,
                    data_key=m.data_key,
                    replay_list=m.replays,
                    register_replay_list_func=m.register_replay_list_func,
                    if_sp_region=m.if_sp_region,
                    indices_are_token_positions=m.replay_indices_are_token_positions,
                    sequence_first=m is routing_replay_manager,
                    kept_in_train_dump=m.kept_in_train_dump,
                )

        with inverse_timer("train_wait"), timer("train"):
            if self.args.compute_advantages_and_returns:
                if "ref" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("ref")
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="ref_",
                        )
                    )
                # Forward teacher model to get teacher_log_probs for Megatron-based OPD
                if "teacher" in self.weights_backuper.backup_tags:
                    self._set_replay_stage("fallthrough")
                    self._switch_model("teacher")
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="teacher_",
                        )
                    )
                self._switch_model("old_actor" if self.args.keep_old_actor else "actor")
                if not skip_actor_forward_only and (
                    not self.args.use_rollout_logprobs or self.args.get_mismatch_metrics
                ):
                    for m in all_replay_managers:
                        if m.enabled:
                            if self._use_rollout_replay(m):
                                m.stage = "replay_forward"
                            else:
                                m.stage = "record"
                    rollout_data.update(
                        self._compute_log_prob(
                            data_iterator,
                            num_microbatches,
                            rollout_id=rollout_id,
                            store_prefix="",
                        )
                    )
                    for m in all_replay_managers:
                        if self._use_rollout_replay(m):
                            m.clear_all_forward()

                if self.args.use_critic:
                    if external_data is not None and get_parallel_state().is_pp_last_stage:
                        values_ref = external_data.values
                        assert values_ref is not None, (
                            "actor and critic share the same parallel topology, so the critic rank "
                            "paired with a pp-last-stage actor rank must have shipped 'values'"
                        )
                        with object_store.get_instance().get(values_ref) as shipped:
                            rollout_data["values"] = _materialize_critic_values(
                                values=shipped["values"], device=torch.cuda.current_device()
                            )
                if self._active_model_tag != "actor":
                    self._switch_model("actor")

                # Calculate adv and returns. Need to performed before training (instead of on the fly),
                # because we may need normalize the whole rollout.
                compute_advantages_and_returns(self.args, rollout_data)
                log_train_advantage_computation_event(rollout_data)

            if self.rollout_data_postprocess is not None:
                fn_args = compute_custom_function_config(self.args, self.args.rollout_data_postprocess_path)
                self.rollout_data_postprocess(fn_args)

            log_rollout_data(rollout_id, self.args, rollout_data)

            # Train
            num_rollouts = get_num_rollouts(self.args, rollout_data, num_optimizer_steps)
            self._set_replay_stage("replay_backward")
            with timer("actor_train"):
                self._log_first_train_config()
                train_step_outcome = train(
                    self.args,
                    rollout_id,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    data_iterator,
                    num_microbatches,
                    num_rollouts,
                    witness_info=witness_info,
                    attempt=attempt,
                )

            self.prof.step(rollout_id=rollout_id)

        train_dump.save_debug_train_data(self.args, rollout_id=rollout_id, rollout_data=rollout_data)

        for m in all_replay_managers:
            if m.enabled:
                m.clear_all()

        if train_step_outcome == TrainStepOutcome.NORMAL:
            # update the cpu actor weight to the latest model
            if self._enable_weight_backup:
                self.weights_backuper.backup("actor")
            else:
                torch.cuda.synchronize()

            # Update ref model if needed
            if (
                self.args.ref_update_interval is not None
                and (rollout_id + 1) % self.args.ref_update_interval == 0
                and "ref" in self.weights_backuper.backup_tags
            ):
                with timer("ref_model_update"):
                    if is_first_replica_megatron_main_rank():
                        logger.info(f"Updating ref model at rollout_id {rollout_id}")
                    self.weights_backuper.backup("ref")

        log_perf_data(
            rollout_id,
            self.args,
            compute_total_fwd_flops=self._fwd_tflops,
            compute_total_train_flops=self._train_tflops,
            extra_metrics=self.weight_updater.pop_metrics() if self.weight_updater is not None else {},
        )

        self._poll_pending_async_save()
        self._heartbeat.bump()
        return TrainStepOutput(outcome=train_step_outcome)

    def _log_first_train_config(self) -> None:
        if SNAPSHOT_TESTING_ENABLED and not self._config_snapshot_train_recorded:
            ConfigSnapshotDumper.dump(stage="train_first_step", config={"args": self.args, "role": self.role})
            self._config_snapshot_train_recorded = True

    def _publish_model_companion_info(self, *, rollout_id: int, attempt: int, result: TrainStepOutput) -> None:
        if (
            not self.args.enable_sample_ownership_checker
            or self.role != "actor"
            or result.outcome != TrainStepOutcome.NORMAL
            or not is_local_replica_megatron_main_rank()
        ):
            return

        SampleOwnershipRecorder.publish_model_companion_info(
            self.model,
            rollout_id=rollout_id,
            attempt=attempt,
            cell_index=self._cell_index,
        )

    @timer
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        self._heartbeat.bump()
        if self.args.debug_rollout_only:
            return

        self._finalize_pending_async_save()

        save(
            self.args,
            rollout_id,
            self.model,
            self.optimizer,
            self.opt_param_scheduler,
            snapshot_publisher=self.snapshot_publisher,
        )

        if self.args.save_hf is not None and self.role == "actor":
            assert self.snapshot_publisher is not None, "HF export requires a snapshot publisher"
            save_hf_model(self.args, rollout_id, self.model, publisher=self.snapshot_publisher)

        if (x := self.args.custom_megatron_post_save_hook_path) is not None:
            from megatron.training.checkpointing import get_checkpoint_name

            from miles.backends.megatron_utils import async_ckpt as _async_ckpt
            from miles.utils.function_registry import load_function

            checkpoint_dir = get_checkpoint_name(self.args.backend.save, rollout_id, return_base_dir=True)
            hf_checkpoint_dir = (
                self.args.save_hf.format(rollout_id=rollout_id)
                if self.args.save_hf is not None and self.role == "actor"
                else None
            )
            post_save_hook = load_function(x)
            fn_args = compute_custom_function_config(self.args, x)

            def _run_post_save_on_rank0() -> None:
                if dist.get_rank() == 0:
                    post_save_hook(fn_args, rollout_id, checkpoint_dir, hf_checkpoint_dir)

            if self.args.backend.async_save:
                attached = _async_ckpt.register_post_save_finalize_fn(_run_post_save_on_rank0)
                if force_sync:
                    # Collective across ALL ranks (fixes legacy rank-0-only finalize deadlock).
                    self._finalize_pending_async_save()
                if not attached:
                    _run_post_save_on_rank0()
            else:
                _run_post_save_on_rank0()
        elif force_sync:
            self._finalize_pending_async_save()

    @with_logs
    @timer
    def export_hf(self, rollout_id: int, path: str) -> None:
        """Export current weights as an HF checkpoint to ``path`` (collective).

        Uses the direct megatron->HF converters (the weight updater's machinery), so
        export coverage matches weight-sync coverage. Unlike the periodic --save-hf
        path inside save_model, failures propagate to the caller so an eval snapshot
        that failed to export can be skipped loudly.
        """
        self._heartbeat.bump()
        assert self.snapshot_publisher is not None, "HF export requires a snapshot publisher"
        save_hf_model(
            self.args, rollout_id, self.model, publisher=self.snapshot_publisher, path=path, raise_on_error=True
        )

    def _named_actor_weights(self, *, translate_gpu_to_cpu: bool = False, include_model_companion: bool = False):
        return named_params_and_buffers(
            self.args,
            self.model,
            convert_to_global_name=self.args.megatron_to_hf_mode == "raw",
            translate_gpu_to_cpu=translate_gpu_to_cpu,
            include_model_companion=include_model_companion,
        )

    def _get_actor_weights(self, *, include_model_companion: bool = False) -> dict[str, torch.Tensor]:
        if self._weight_sync_reads_tms_backup:
            return dict(
                self._named_actor_weights(translate_gpu_to_cpu=True, include_model_companion=include_model_companion)
            )
        # use cpu backup only when weight is not live on gpu
        if self.args.colocate or self._asleep or self._active_model_tag != "actor":
            return {
                name: tensor
                for name, tensor in self.weights_backuper.get("actor").items()
                if include_model_companion or not ModelCompanionInstallationUtils.is_companion_parameter(name)
            }
        return dict(self._named_actor_weights(include_model_companion=include_model_companion))

    def _get_actor_weight_version(self) -> int:
        return ModelCompanionWeightVersionUtils.from_params(
            self._get_actor_weights(include_model_companion=True).items()
        )

    @with_logs
    @timer
    def update_weights(
        self, info: UpdatableEngines, debug_weight_update_id: str, rollout_id: int | None
    ) -> WeightUpdateOutput:
        self._heartbeat.bump()
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())

        assert self.weight_updater is not None, "weight update requires a weight updater"
        with self.weight_updater.receiver_pool(info.receiver_pool):
            return self._update_receiver_weights(info, debug_weight_update_id, rollout_id)

    def _update_receiver_weights(
        self, info: UpdatableEngines, debug_weight_update_id: str, rollout_id: int | None
    ) -> WeightUpdateOutput:
        rollout_engines = info.rollout_engines

        process_groups_are_temporary = (
            self.args.offload_train and self._asleep and not _rl_keep_process_groups_enabled()
        )
        if process_groups_are_temporary:
            reload_process_groups()

        needs_reconnect = self.weight_updater.conn_status.needs_reconnect(info.snapshot_cell_id_to_hashes)
        if needs_reconnect:
            # Connection setup also allocates CUDA tensors (e.g. NCCL object
            # collectives). Do not reuse unmapped, offloaded allocator blocks.
            with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
                self.weight_updater.reconnect(info)

        if self.args.debug_skip_weight_update:
            if dist.get_rank() == 0:
                logger.warning("Skipping actor-to-rollout weight update because " "--debug-skip-weight-update is set.")
            if self.args.rematerialize_param_from_master_weight:
                torch_memory_saver.pause(tag="param_buffer")
            if process_groups_are_temporary:
                destroy_process_groups()
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())

        with torch_memory_saver.disable() if self.args.offload_train else nullcontext():
            print_memory("before update_weights")
            weight_version = self._get_actor_weight_version()
            with fault_hook_controller.with_context(
                FaultHookContext(
                    rollout_id=rollout_id,
                    weight_version=weight_version,
                    debug_weight_update_id=debug_weight_update_id,
                    snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
                )
            ):
                self.weight_updater.update_weights(weight_version=weight_version)
            print_memory("after update_weights")

            cell_updaters = self.weight_updater.protocol.cell_updaters_of_cell_id
            failed_cells, updated_cells = partition(cell_updaters.items(), lambda kv: not kv[1].is_errored)
            updated_cell_ids = tuple(cell_id for cell_id, _ in updated_cells)
            failed_cell_ids = tuple(cell_id for cell_id, _ in failed_cells)

            updated_engines = [
                e for e, c in zip(rollout_engines, info.engine_cell_ids, strict=True) if c in updated_cell_ids
            ]
            if self.args.ci_test and not is_lora_enabled(self.args):
                self.weight_updater.verify_engine_version(updated_engines, weight_version=weight_version)

            if info.receiver_pool == "rollout" and self.args.keep_old_actor:
                if self.args.update_weights_interval == 1:
                    logger.info("updating model queue: rollout_actor -> old_actor, actor -> rollout_actor")
                    # Queue-style update: rollout_actor params -> old_actor, actor params -> rollout_actor
                    # First copy rollout_actor to old_actor
                    self.weights_backuper.copy(src_tag="rollout_actor", dst_tag="old_actor")
                    # Then copy current actor to rollout_actor
                    self.weights_backuper.backup("rollout_actor")
                else:
                    self.weights_backuper.backup("old_actor")

        if self.args.rematerialize_param_from_master_weight:
            torch_memory_saver.pause(tag="param_buffer")
        if process_groups_are_temporary:
            destroy_process_groups()

        return WeightUpdateOutput(weight_version=weight_version, failed_cell_ids=failed_cell_ids)

    @with_logs
    def load_other_checkpoint(self, model_tag: str, path: str) -> None:
        ckpt_step = self.args.backend.ckpt_step
        if model_tag == "ref":
            ckpt_step = self.args.ref_ckpt_step
        elif model_tag == "teacher":
            ckpt_step = self.args.opd_teacher_ckpt_step

        with self.args.backend.mutable(), inplace_modify_args(
            self.args.backend,
            dict(load=path, no_load_optim=True, no_load_rng=True, finetune=True, ckpt_step=ckpt_step),
        ):
            load_checkpoint(
                self.model,
                None,
                None,
                checkpointing_context={},
                args=self.args,
                skip_load_to_model_and_opt=False,
            )

        self.weights_backuper.backup(model_tag)
        self._active_model_tag = model_tag

    @with_logs
    def send_ckpt(self, dst_rank: int) -> None:
        # These states are not handled
        assert not self.args.keep_old_actor
        assert self._last_rollout_id is not None, "healing before the first train step is unsupported"

        _send_ckpt(
            args=self.args,
            indep_dp=get_parallel_state().indep_dp,
            model=self.model,
            optimizer=self.optimizer,
            opt_param_scheduler=self.opt_param_scheduler,
            iteration=self._last_rollout_id,
            dst_rank=dst_rank,
        )

    @with_logs
    def reconfigure_indep_dp(self, indep_dp_info: IndepDPInfo, indep_dp_store_addr: str | None) -> None:
        reconfigure_indep_dp_group(
            parallel_state=get_parallel_state(),
            store_addr=indep_dp_store_addr,
            indep_dp_info=indep_dp_info,
            megatron_rank=dist.get_rank(),
            megatron_world_size=dist.get_world_size(),
        )
        if self.weight_updater is not None:
            self.weight_updater.mark_trainer_stale()


def _materialize_critic_values(
    values: list[list[float] | torch.Tensor], device: torch.device | int
) -> list[torch.Tensor]:
    return [torch.as_tensor(value, dtype=torch.float32, device=device).clone() for value in values]
