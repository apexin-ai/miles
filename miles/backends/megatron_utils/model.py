from __future__ import annotations

import dataclasses
import gc
import logging
import math
import os
from collections.abc import Callable, Sequence
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

import torch
from megatron.core import mpu
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.enums import ModelType
from megatron.core.models.gpt import GPTModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.optimizer.muon import get_megatron_muon_optimizer
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.utils import get_model_config, unwrap_model
from megatron.training.training import get_model

from miles.backends.megatron_utils import ddp_trace, f8_guard, grad_ready_check, ple_provenance
from miles.backends.megatron_utils.ft.indep_dp import allreduce_grads_and_losses_across_replicas
from miles.backends.megatron_utils.local_weight_checksum import dump_local_weight_checksums
from miles.backends.megatron_utils.lora.native import wrap_model_provider_with_lora
from miles.backends.megatron_utils.optimizer_state_reset import reset_optimizer_states
from miles.backends.megatron_utils.tp_replica_check import check_tp_replicas
from miles.backends.megatron_utils.unstepped_optimizer_state import materialize_unstepped_optimizer_states
from miles.backends.training_utils.data.rollout import DataIterator, get_batch
from miles.backends.training_utils.data.sampling_mask import get_rollout_sampling_masks
from miles.backends.training_utils.loss.objective import loss_function
from miles.backends.training_utils.metrics.checks import check_grad_norm, check_kl
from miles.backends.training_utils.metrics.log_utils import (
    aggregate_forward_results,
    aggregate_train_losses,
    log_train_step,
)
from miles.backends.training_utils.model_companion import (
    ModelCompanionSampleConsumptionUtils,
    ModelCompanionWeightVersionUtils,
    SampleIdentityExtractor,
)
from miles.backends.training_utils.types import TrainStepOutcome
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.witness.allocator import WitnessInfo
from miles.utils.audit_utils.witness.module import witness_dump_and_clear_stale
from miles.utils.dumper_utils import DumperMegatronUtil, DumperPhase
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.memory_utils import clear_memory
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook
from miles.utils.test_utils.fault_injector.models import FaultHookName
from miles.utils.tracking_utils.structured_log import log_structured
from miles.utils.types import SampleLineage

from ...utils.misc import filter_keys
from ..training_utils.parallel import get_parallel_state
from .checkpoint import is_release_checkpoint, load_checkpoint, save_checkpoint, save_checkpoint_with_lora
from .ci_utils import (
    check_model_hashes,
    check_peak_gpu_memory_after_load,
    compute_model_hashes_by_layer,
    save_model_hashes,
)
from .initialize import is_first_replica_megatron_main_rank
from .lora.utils import (
    is_lora_enabled,
    is_lora_model,
    patch_param_grad_buffer_for_colocate_mode_lora,
    restore_lora_adapter,
)
from .model_provider import get_model_provider_func
from .parallel import get_packed_seq_params

logger = logging.getLogger(__name__)


def _has_loadable_ckpt(load_dir: str | None) -> bool:
    """Whether ``--load`` holds anything; ``load_checkpoint`` dispatches dist vs HF itself."""
    return bool(load_dir) and Path(load_dir).is_dir() and any(Path(load_dir).iterdir())


from .fp32_param_utils import enforce_marked_param_dtypes
from .lora.bridge import _ensure_model_list, _setup_lora_model_via_bridge  # noqa: F401


def get_optimizer_param_scheduler(args: TrainerConfig, optimizer: MegatronOptimizer) -> OptimizerParamScheduler | None:
    """Create and configure the optimizer learning-rate/weight-decay scheduler.

    This configures iteration-based schedules derived from the global batch size
    and run-time arguments.

    Args:
        args (Namespace): Training/runtime arguments (argparse namespace).
        optimizer (MegatronOptimizer): Megatron optimizer bound to the model.

    Returns:
        OptimizerParamScheduler: Initialized scheduler bound to ``optimizer``.
    """
    # Iteration-based training.
    with args.backend.mutable():
        args.backend.train_iters = (
            args.num_rollout * args.rollout_batch_size * args.n_samples_per_prompt // args.backend.global_batch_size
        )
        if args.backend.lr_decay_iters is None:
            args.backend.lr_decay_iters = args.backend.train_iters
    lr_decay_steps = args.backend.lr_decay_iters * args.backend.global_batch_size
    wd_incr_steps = args.backend.train_iters * args.backend.global_batch_size
    wsd_decay_steps = None
    if args.backend.lr_wsd_decay_iters is not None:
        wsd_decay_steps = args.backend.lr_wsd_decay_iters * args.backend.global_batch_size
    if args.backend.lr_warmup_fraction is not None:
        lr_warmup_steps = args.backend.lr_warmup_fraction * lr_decay_steps
    else:
        lr_warmup_steps = args.backend.lr_warmup_iters * args.backend.global_batch_size

    opt_param_scheduler = OptimizerParamScheduler(
        optimizer,
        init_lr=args.backend.lr_warmup_init,
        max_lr=args.backend.lr,
        min_lr=args.backend.min_lr,
        lr_warmup_steps=lr_warmup_steps,
        lr_decay_steps=lr_decay_steps,
        lr_decay_style=args.backend.lr_decay_style,
        start_wd=args.backend.start_weight_decay,
        end_wd=args.backend.end_weight_decay,
        wd_incr_steps=wd_incr_steps,
        wd_incr_style=args.backend.weight_decay_incr_style,
        use_checkpoint_opt_param_scheduler=args.backend.use_checkpoint_opt_param_scheduler,
        override_opt_param_scheduler=args.backend.override_opt_param_scheduler,
        wsd_decay_steps=wsd_decay_steps,
        lr_wsd_decay_style=args.backend.lr_wsd_decay_style,
    )

    return opt_param_scheduler


# ---------------------------------------------------------------------------
# Model + Optimizer setup
# ---------------------------------------------------------------------------


def _is_muon_optimizer(optimizer: str | None) -> bool:
    return optimizer is not None and "muon" in optimizer.lower()


_QWEN38_VISION_PROVIDER = "miles_plugins.models.qwen3_8_next.vision.get_qwen38_vision_model_provider"


def _uses_qwen38_vision(args: TrainerConfig) -> bool:
    provider = args.custom_model_provider_path
    return getattr(provider, "path", provider) == _QWEN38_VISION_PROVIDER


def _qwen38_vision_config_overrides(args: TrainerConfig, config: OptimizerConfig, model) -> dict | None:
    """Megatron's standard param groups plus the Qwen3.8 ViT lr / wd rule; None (Megatron's own default) otherwise.

    Checks, on every rank before the optimizer exists, the vision scope's trainable set and each trainable
    parameter's lr / wd (vision_optimizer.check_vision_param_groups), and logs the summary.
    """
    from miles_plugins.models.qwen3_8_next import vision_optimizer

    lr_mult, wd_mult = args.qwen38_vit_lr_mult, args.qwen38_vit_wd_mult
    vision_optimizer.check_multipliers(lr_mult, wd_mult)
    if not _uses_qwen38_vision(args):
        if not vision_optimizer.is_default(lr_mult, wd_mult):
            raise ValueError("--qwen38-vit-lr-mult / --qwen38-vit-wd-mult need the Qwen3.8 vision provider")
        return None
    if not vision_optimizer.is_default(lr_mult, wd_mult) and args.qwen38_vision_trainable != "full":
        raise ValueError(
            "--qwen38-vit-lr-mult / --qwen38-vit-wd-mult need a trainable ViT (--qwen38-vision-trainable full)"
        )
    overrides = vision_optimizer.vision_config_overrides(config, lr_mult=lr_mult, wd_mult=wd_mult)
    summary = vision_optimizer.check_vision_param_groups(
        model, config, overrides, scope=args.qwen38_vision_trainable, lr_mult=lr_mult, wd_mult=wd_mult
    )
    if mpu.get_data_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0:
        logger.info("qwen38 vision param groups (pp rank %d): %s", mpu.get_pipeline_model_parallel_rank(), summary)
    if vision_optimizer.is_default(lr_mult, wd_mult):
        return None  # get_megatron_optimizer applies the same standard overrides itself
    return overrides


def _log_qwen38_vision_optimizer(model, optimizer) -> None:
    from miles_plugins.models.qwen3_8_next import vision_optimizer

    if mpu.get_data_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0:
        logger.info(
            "qwen38 vision optimizer (pp rank %d): %s",
            mpu.get_pipeline_model_parallel_rank(),
            vision_optimizer.describe_optimizer(model, optimizer),
        )


def setup_model_and_optimizer(
    args: TrainerConfig,
    role: str = "actor",
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None]:
    """Build model(s), wrap with DDP, and construct optimizer and scheduler.

    Args:
        args (Namespace): Training/runtime arguments (argparse namespace).
        role (str): Logical role of the model (e.g., "actor", "critic").

    Returns:
        tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler]:
            - List of model chunks wrapped by ``DDP``.
            - The constructed ``MegatronOptimizer`` instance, or ``None`` when
              ``--debug-disable-optimizer`` is set.
            - The learning-rate/weight-decay scheduler tied to the optimizer, or
              ``None`` when ``--debug-disable-optimizer`` is set.
    """
    assert isinstance(args, TrainerConfig)
    assert not args.backend.moe_use_upcycling

    lora_attached = is_multi_lora_enabled(args) or (is_lora_enabled(args) and role == "actor")
    # Multi-LoRA and single-LoRA (actor, bridge) both build via the bridge helper,
    # which picks the adapter type internally.
    if is_multi_lora_enabled(args) or (lora_attached and args.megatron_to_hf_mode == "bridge"):
        model = _setup_lora_model_via_bridge(args)
        enforce_marked_param_dtypes(model)
    else:
        provider_func = get_model_provider_func(args, role)
        if lora_attached:
            provider_func = wrap_model_provider_with_lora(provider_func, args)
            if args.offload_train:
                patch_param_grad_buffer_for_colocate_mode_lora()
        import os as _os

        if _os.environ.get('Q38_CG_STATIC') == '1' and str(
            getattr(args.backend, 'cuda_graph_impl', 'none')
        ) == 'local':
            from megatron.core.transformer.enums import CudaGraphModule as _CGM

            if _CGM.moe in (getattr(args.backend, 'cuda_graph_modules', None) or []):
                from megatron.core.transformer.transformer_layer import (
                    HyperConnectionTransformerLayer as _HC,
                    MoETransformerLayer as _MoE,
                )

                _HC.create_mcore_cudagraph_manager = _MoE.create_mcore_cudagraph_manager

                from megatron.core.transformer.transformer_layer import (
                    TransformerLayer as _TL,
                    MoETransformerLayer as _MoE2,
                )

                _orig_scope = _TL._get_submodules_under_cudagraphs
                _diag_left = [2]

                def _scope_with_moe_detection(self):
                    if not getattr(self, 'is_moe_layer', False):
                        _mlp = getattr(self, 'mlp', None)
                        if _mlp is not None and any(
                            'MoE' in type(_m).__name__ for _m in _mlp.modules()
                        ):
                            self.is_moe_layer = True
                    _subs = _orig_scope(self)
                    if _diag_left[0] > 0 and is_first_replica_megatron_main_rank():
                        _diag_left[0] -= 1
                        logger.warning(
                            'graph scope: cls=%s is_moe_layer=%s mlp=%s submodules=%s'
                            % (
                                type(self).__name__,
                                getattr(self, 'is_moe_layer', None),
                                type(getattr(self, 'mlp', None)).__name__,
                                [type(s).__name__ for s in _subs],
                            )
                        )
                    return _subs

                _TL._get_submodules_under_cudagraphs = _scope_with_moe_detection
                _MoE2._get_submodules_under_cudagraphs = _scope_with_moe_detection
                import megatron.core.transformer.cuda_graphs as _cgmod

                _orig_check = _cgmod._check_supported_type

                _seen_tuple_types = set()

                def _check_supported_type_lenient(meta):
                    try:
                        return _orig_check(meta)
                    except AssertionError:
                        val = getattr(meta, 'value', None)
                        if isinstance(val, tuple):
                            kinds = tuple(type(v).__name__ for v in val)
                            if kinds not in _seen_tuple_types:
                                _seen_tuple_types.add(kinds)
                                if is_first_replica_megatron_main_rank():
                                    logger.warning(f'graph input tuple allowed: {kinds}')
                            return
                        raise

                _cgmod._check_supported_type = _check_supported_type_lenient
                if is_first_replica_megatron_main_rank():
                    logger.warning(
                        'mHC layer now installs the MoE cuda graph manager '
                        '(tuple inputs of tensors allowed)'
                    )

        with args.backend.mutable():
            model = get_model(provider_func, ModelType.encoder_or_decoder)

        if _os.environ.get('Q38_CG_STATIC') == '1' and str(
            getattr(args.backend, 'cuda_graph_impl', 'none')
        ) == 'local':
            from megatron.core.transformer.enums import CudaGraphModule as _CGM2

            if _CGM2.moe in (getattr(args.backend, 'cuda_graph_modules', None) or []):
                _fixed = 0
                for _chunk in model:
                    for _layer in getattr(getattr(_chunk, 'decoder', None), 'layers', []):
                        if getattr(_layer, 'is_moe_layer', False):
                            continue
                        _mlp = getattr(_layer, 'mlp', None)
                        if _mlp is not None and 'MoE' in type(_mlp).__name__ or (
                            _mlp is not None and 'moe' in type(_mlp).__name__.lower()
                        ):
                            _layer.is_moe_layer = True
                            _fixed += 1
                if _fixed and is_first_replica_megatron_main_rank():
                    logger.warning(f'marked {_fixed} layer(s) as MoE for graph scoping')
                if is_first_replica_megatron_main_rank():
                    _chunk0 = model[0]
                    _layers0 = getattr(getattr(_chunk0, 'decoder', None), 'layers', [])
                    for _idx, _l in enumerate(_layers0[:2]):
                        logger.warning(
                            'graph scope diag layer %d: cls=%s is_moe_layer=%s mlp=%s '
                            'has_mgr=%s scope_fn=%s'
                            % (
                                _idx,
                                type(_l).__name__,
                                getattr(_l, 'is_moe_layer', None),
                                type(getattr(_l, 'mlp', None)).__name__,
                                hasattr(_l, 'cudagraph_manager'),
                                hasattr(_l, '_get_submodules_under_cudagraphs'),
                            )
                        )
        import os as _os

        if _os.environ.get('Q38_COMPILE') == '1':
            from miles.utils.q38_compile import install as _q38_compile_install

            _q38_compile_install(model)
    for model_chunk in model:
        model_chunk.lora_attached = lora_attached

    if _uses_qwen38_vision(args):
        from miles_plugins.models.qwen3_8_next.vision_grad_sync import defer_vision_bucket_groups

        defer_vision_bucket_groups(model)  # with --overlap-grad-reduce: vision bucket groups at finish_grad_sync
    grad_ready_check.install(model)  # with --overlap-grad-reduce: fail closed on reports after issue / count drift
    f8_guard.install(model)  # with --overlap-grad-reduce: per-bucket norms, written-after-issue check, alerts
    ddp_trace.install(model)  # Q38_DDP_TRACE=<dir> only; after the bucket groups' final wrapping

    if args.debug_disable_optimizer:
        if is_first_replica_megatron_main_rank():
            logger.warning(
                "Skipping Megatron optimizer and LR scheduler initialization "
                "because --debug-disable-optimizer is set."
            )
        return model, None, None

    # Optimizer
    kwargs = {}
    for f in dataclasses.fields(OptimizerConfig):
        if hasattr(args.backend, f.name):  # config-access-exempt: attribute selected at runtime from f.name
            kwargs[f.name] = getattr(
                args.backend, f.name
            )  # config-access-exempt: attribute selected at runtime from f.name
    config = OptimizerConfig(**kwargs)
    if args.stream_optimizer_state_to_disk and not _is_muon_optimizer(config.optimizer):
        config.defer_main_param_initialization = True
    config.timers = None

    if _is_muon_optimizer(config.optimizer):
        if (
            not (args.qwen38_vit_lr_mult == 1.0 and args.qwen38_vit_wd_mult == 1.0)
            or args.qwen38_vision_load_from_scope
            or args.qwen38_vision_lazy != "off"
        ):
            raise ValueError(
                "--qwen38-vit-*-mult / --qwen38-vision-load-from-scope / --qwen38-vision-lazy are not wired into "
                "the Muon optimizer"
            )
        if args.stream_optimizer_state_to_disk:
            from miles_plugins.optimizers.nvme_stream import setup_muon_state_on_disk

            setup_muon_state_on_disk(args)
        if (
            config.muon_split_qkv
            and (provider := args.custom_model_provider_path) is not None
            and "inkling" in provider.path
        ):
            if is_first_replica_megatron_main_rank():
                logger.info(
                    "Inkling fused qkvr detected: forcing muon_split_qkv=False " "(whole-matrix orthogonalization)."
                )
            config.muon_split_qkv = False
        optimizer = get_megatron_muon_optimizer(
            config=config,
            model_chunks=model,
            use_gloo_process_groups=args.backend.use_gloo_process_groups,
            layer_wise_distributed_optimizer="dist" in config.optimizer.lower(),
        )
    elif is_multi_lora_enabled(args):
        from miles.backends.megatron_utils.lora.optimizer import validate_multi_lora_optimizer_args

        # per-tenant SlotOptimizers are built at load_slot; there is no pool optimizer
        validate_multi_lora_optimizer_args(args)
        return model, None, None
    else:
        config_overrides = _qwen38_vision_config_overrides(args, config, model)
        optimizer = get_megatron_optimizer(
            config=config,
            model_chunks=model,
            use_gloo_process_groups=args.backend.use_gloo_process_groups,
            **({} if config_overrides is None else {"config_overrides": config_overrides}),
        )
        if config.optimizer_cpu_offload and config.optimizer_offload_fraction < 1.0:
            # HDO with a GPU sub-optimizer: keep its group step across resumes (M-023); before vision_lazy wraps step
            from miles.backends.megatron_utils import hdo_group_step

            hdo_group_step.install(optimizer)
        if _uses_qwen38_vision(args):
            _log_qwen38_vision_optimizer(model, optimizer)
            if args.qwen38_vision_load_from_scope is not None:
                from miles_plugins.models.qwen3_8_next import vision_scope_switch

                vision_scope_switch.install(
                    model,
                    optimizer,
                    from_scope=args.qwen38_vision_load_from_scope,
                    to_scope=args.qwen38_vision_trainable,
                )
            if args.qwen38_vision_lazy != "off":
                # after the scope switch: that only changes how a checkpoint loads; lazy wraps the step
                from miles_plugins.models.qwen3_8_next import vision_lazy

                vision_lazy.install(model, optimizer, mode=args.qwen38_vision_lazy)
        elif args.qwen38_vision_load_from_scope is not None:
            raise ValueError("--qwen38-vision-load-from-scope needs the Qwen3.8 vision provider")
        elif args.qwen38_vision_lazy != "off":
            raise ValueError("--qwen38-vision-lazy needs the Qwen3.8 vision provider")

    if args.stream_optimizer_state_to_disk and not _is_muon_optimizer(config.optimizer):
        # Muon took the chunked-offloader route above; this store is DistOpt-only.
        from miles_plugins.optimizers.nvme_stream import setup_optimizer_state_streaming

        setup_optimizer_state_streaming(args, optimizer)

    opt_param_scheduler = get_optimizer_param_scheduler(args, optimizer)
    return model, optimizer, opt_param_scheduler


# ---------------------------------------------------------------------------
# Forward pre-hook helpers
# ---------------------------------------------------------------------------


def enable_forward_pre_hook(model_chunks: Sequence[DDP]) -> None:
    """Enable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to enable hooks on.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(model_chunks: Sequence[DDP], param_sync: bool = True) -> None:
    """Disable forward pre-hooks for provided DDP-wrapped model chunks.

    Args:
        model_chunks (Sequence[DDP]): Sequence of DDP modules to disable hooks on.
        param_sync (bool): Whether to synchronize parameters when disabling.
    """
    for model_chunk in model_chunks:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def should_disable_forward_pre_hook(args: TrainerConfig) -> bool:
    """Block forward pre-hook for certain configurations."""
    return args.backend.use_distributed_optimizer and args.backend.overlap_param_gather


# ---------------------------------------------------------------------------
# Forward-only inference
# ---------------------------------------------------------------------------


@torch.no_grad()
def forward_only(
    f: Callable[..., dict[str, list[torch.Tensor]]],
    args: TrainerConfig,
    model: Sequence[DDP],
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    rollout_id: int,
    store_prefix: str = "",
    fp32_output: bool = True,
    use_rollout_sampling_mask: bool = False,
) -> dict[str, list[torch.Tensor]]:
    """Run forward passes only and collect non-loss outputs (e.g., logprobs).

    The model is put into evaluation mode, a forward-only pipeline pass is
    executed, and relevant outputs are aggregated and returned.

    Args:
        f: Post-forward callback used to compute and package outputs to collect.
        args: Runtime arguments.
        model: Sequence of DDP-wrapped model chunks.
        data_iterator: Iterable(s) yielding batches for inference.
        num_microbatches: Number of microbatches per rollout step.
        rollout_id: Rollout identifier (selects the per-rollout dump subdirectory).
        store_prefix: Prefix to prepend to stored output keys.
        fp32_output: Whether Megatron should upcast the complete model output to FP32.
        use_rollout_sampling_mask: Whether to score over each rollout token's
            captured sampling support.

    Returns:
        Aggregated outputs keyed by ``store_prefix + key``.
    """

    dumper_phase_util = DumperMegatronUtil(
        args, model, DumperPhase.FWD_ONLY, rollout_id=rollout_id, store_prefix=store_prefix
    )

    # reset data iterator
    for iterator in data_iterator:
        iterator.reset()

    config = get_model_config(model[0])

    @dumper_phase_util.wrap_forward_step
    def forward_step(
        data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False
    ) -> tuple[torch.Tensor, Callable[[torch.Tensor], dict[str, list[torch.Tensor]]]]:
        """Return the model output and its batch-bound loss callback."""

        forward_only_keys = [
            "tokens",
            "loss_masks",
            "multimodal_train_inputs",
            "total_lengths",
            "response_lengths",
            "max_seq_lens",
            "witness_ids",
        ]
        if use_rollout_sampling_mask:
            forward_only_keys.extend(["rollout_sampling_mask_ids", "rollout_sampling_mask_offsets"])
        batch = get_batch(
            data_iterator,
            forward_only_keys,
            args.data_pad_size_multiplier,
            args.qkv_format,
            allgather_cp=args.allgather_cp,
        )
        unconcat_tokens = batch["unconcat_tokens"]
        tokens = batch["tokens"]
        packed_seq_params = get_packed_seq_params(batch, args)
        total_lengths = batch["total_lengths"]
        response_lengths = batch["response_lengths"]
        rollout_sampling_mask = get_rollout_sampling_masks(batch) if use_rollout_sampling_mask else None

        if "adapter_token_counts" in batch:
            from megatron.bridge.peft.multi_lora_layers import set_tokens_per_adapter_slot

            set_tokens_per_adapter_slot(model, batch["adapter_token_counts"])

        output_tensor = model(
            input_ids=tokens,
            position_ids=None,
            attention_mask=None,
            labels=None,
            packed_seq_params=packed_seq_params,
            loss_mask=batch["input_loss_masks"],
            **(filter_keys(batch, ["witness_ids"]) if args.enable_witness else {}),
            **(batch["multimodal_train_inputs"] if batch["multimodal_train_inputs"] is not None else {}),
            fp32_output=fp32_output,
        )

        callback_kwargs = dict(
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            with_entropy=args.use_rollout_entropy,
            max_seq_lens=batch.get("max_seq_lens", None),
        )
        if use_rollout_sampling_mask:
            callback_kwargs["rollout_sampling_mask"] = rollout_sampling_mask

        return output_tensor, partial(f, **callback_kwargs)

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    if (x := args.custom_megatron_before_log_prob_hook_path) is not None:
        from miles.utils.args.custom_view import compute_custom_function_config
        from miles.utils.function_registry import load_function

        custom_before_log_prob_hook = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        custom_before_log_prob_hook(fn_args, model, store_prefix)

    forward_backward_func = get_forward_backward_func()
    # Don't care about timing during evaluation
    config.timers = None
    forward_data_store = []
    num_steps_per_rollout = len(num_microbatches)
    for step_id in range(num_steps_per_rollout):
        # collect_non_loss_data
        forward_data_store += forward_backward_func(
            forward_step_func=forward_step,
            data_iterator=data_iterator,
            model=model,
            num_microbatches=num_microbatches[step_id],
            seq_length=args.backend.seq_length,
            micro_batch_size=args.backend.micro_batch_size,
            forward_only=True,
            collect_non_loss_data=True,
        )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    dumper_phase_util.finalize(model)

    rollout_data = {}
    # Store the results on the last stage
    if mpu.is_pipeline_last_stage():
        aggregated = aggregate_forward_results(forward_data_store, data_iterator[0], args, store_prefix="")
        for key, value in aggregated.items():
            rollout_data[f"{store_prefix}{key}"] = value
    return rollout_data


def _zero_grads(model: Sequence[DDP], optimizer: MegatronOptimizer | None, disable_optimizer: bool) -> None:
    for model_chunk in model:
        model_chunk.zero_grad_buffer()
    if not disable_optimizer:
        optimizer.zero_grad()


def run_forward_backward_pass(
    args, dumper_phase_util, data_iterator, model, num_microbatches, num_rollouts, forward_only=False
):
    """One pipeline forward/backward pass over the microbatches; no optimizer interaction."""

    sampling_mask_keys = (
        ("rollout_sampling_mask_ids", "rollout_sampling_mask_offsets")
        if args.use_sampling_support_replay and args.loss_type in ("policy_loss", "score_centering", "custom_loss")
        else ()
    )

    @dumper_phase_util.wrap_forward_step
    def forward_step(data_iterator: DataIterator, model: GPTModel, return_schedule_plan: bool = False) -> tuple[
        torch.Tensor,
        Callable[[torch.Tensor], tuple[torch.Tensor, int, dict]],
    ]:
        """Forward step used by Megatron's pipeline engine during training.

        Args:
            data_iterator (DataIterator): Input data iterator.
            model (GPTModel): The GPT model chunk to execute.

        Returns:
            tuple[torch.Tensor, Callable[[torch.Tensor], tuple[torch.Tensor, int, dict]]]:
            Output tensor(s) and the loss function, which returns
            (loss, num_elems, {"keys": list[str], "values": torch.Tensor}).
        """

        # Get the batch.
        batch = get_batch(
            data_iterator,
            [
                "tokens",
                "multimodal_train_inputs",
                "packed_seq_params",
                "total_lengths",
                "response_lengths",
                "loss_masks",
                "log_probs",
                "ref_log_probs",
                "values",
                "advantages",
                "returns",
                "rollout_log_probs",
                "rollout_topk_token_ids",
                "rollout_topk_lengths",
                "rollout_topk_log_probs",
                "max_seq_lens",
                "witness_ids",
                "opd_reverse_kl",
                "rollout_mask_sums",
                "loss_weights",
                "target_tokens",
                "sample_indices",
                *sampling_mask_keys,
            ],
            args.data_pad_size_multiplier,
            args.qkv_format,
            allgather_cp=args.allgather_cp,
        )
        ddp_trace.on_microbatch(batch)

        if "adapter_token_counts" in batch:
            from megatron.bridge.peft.multi_lora_layers import set_tokens_per_adapter_slot

            set_tokens_per_adapter_slot(model, batch["adapter_token_counts"])

        from miles.utils.replay_base import all_replay_managers

        old_stages = [m.stage for m in all_replay_managers]
        for m in all_replay_managers:
            m.stage = "replay_forward"

        if return_schedule_plan:
            assert not args.enable_mtp_training, "MTP training should not be enabled when using combined 1f1b"
            assert not args.enable_witness, "Witness is not supported with combined 1f1b (build_schedule_plan)"
            output_tensor = model.build_schedule_plan(
                input_ids=batch["tokens"],
                position_ids=None,
                attention_mask=None,
                labels=None,
                packed_seq_params=get_packed_seq_params(batch, args),
                loss_mask=batch["input_loss_masks"],
            )
        else:
            forward_kwargs = {
                "input_ids": batch["tokens"],
                "position_ids": None,
                "attention_mask": None,
                "labels": None,
                "packed_seq_params": get_packed_seq_params(batch, args),
                # Aligned with input_ids. With labels=None, Megatron derives the MTP labels
                # from input_ids and shifts this mask itself; without MTP it never reads it.
                "loss_mask": batch["input_loss_masks"],
                **(filter_keys(batch, ["witness_ids"]) if args.enable_witness else {}),
            }

            if (x := batch["multimodal_train_inputs"]) is not None:
                forward_kwargs.update(x)

            _lora_on = bool(getattr(args, "lora_rank", 0) or getattr(args.backend, "lora_rank", 0))
            _multi_lora_on = bool(
                getattr(args, "multi_lora", False)
                or getattr(args.backend, "multi_lora", False)
                or getattr(args, "enable_multi_lora", False)
            )
            if (
                not forward_only
                and args.loss_type == "sft_loss"
                and batch.get("loss_fn") is None
                and getattr(args, "loss_fn", None) is None
                and args.log_probs_backend == "fused"
                and not args.enable_mtp_training
                and not args.enable_witness
                and args.qkv_format == "thd"
                and not getattr(args, "recompute_loss_function", False)
                and not getattr(args, "allgather_cp", False)
                and getattr(args.backend, "context_parallel_size", 1) == 1
                and not _lora_on
                and not _multi_lora_on
                and not getattr(dumper_phase_util, "enabled", False)
                and not getattr(args, "dump_dir", None)
                and not getattr(args.backend, "fp8", None)
                and not getattr(args.backend, "fp4", None)
                and not getattr(args.backend, "use_mup", False)
                and not getattr(args.backend, "use_megatron_fsdp", False)
            ):
                _unwrapped_m = unwrap_model(model)
                _out_layer = getattr(_unwrapped_m, "output_layer", None)
                _is_std_gpt_output = (
                    _out_layer is not None
                    and type(_out_layer).__name__ == "ColumnParallelLinear"
                    and "forward" not in _out_layer.__dict__
                    and not getattr(_out_layer, "_forward_hooks", None)
                    and hasattr(_unwrapped_m, "_postprocess")
                    and "GPTModel" in [c.__name__ for c in type(_unwrapped_m).__mro__]
                    and not getattr(model, "lora_attached", False)
                )
                if _is_std_gpt_output:
                    from miles.backends.training_utils.loss.hub.chunked_lm_head import (
                        capture_hidden_for_chunked_lm_head,
                        is_enabled as _chunked_lm_head_enabled,
                    )
                    if _chunked_lm_head_enabled():
                        forward_kwargs["output_processor"] = capture_hidden_for_chunked_lm_head

            output_tensor = model(
                **forward_kwargs, fp32_output=args.loss_type not in ("policy_loss", "sft_loss", "score_centering")
            )

        for m, old_stage in zip(all_replay_managers, old_stages, strict=True):
            m.stage = old_stage

        return output_tensor, partial(
            loss_function,
            args,
            batch,
            num_microbatches,
            apply_megatron_loss_scaling=True,
            num_rollouts=num_rollouts,
        )

    # Forward pass.
    forward_backward_func = get_forward_backward_func()
    # [dsf] --cuda-graph-impl full_iteration only takes effect where megatron installs
    # FullCudaGraphWrapper (training.py:4173, rl_utils.py:1675). This training call site does not,
    # so the flag was silently a no-op here: a trace with the flag set showed 0 cudaGraphLaunch and
    # the same kernel-launch count as without it. Install it for the training step only.
    if not forward_only and str(getattr(args.backend, 'cuda_graph_impl', 'none')) == 'full_iteration':
        from megatron.core.full_cuda_graph import FullCudaGraphWrapper
        import megatron.core.full_cuda_graph as _fcg
        from megatron.core.packed_seq_params import PackedSeqParams as _PSP

        def _psp_post_init_cg(self):
            cu = self.cu_seqlens_q_padded if self.cu_seqlens_q_padded is not None else self.cu_seqlens_q
            if isinstance(cu, torch.Tensor) and self.total_tokens is not None:
                # device-side sentinel instead of torch.tensor([total_tokens], device=...)
                # token t belongs to the last i with cu[i] <= t; shapes are static so capture
                # accepts it (repeat_interleave does not survive capture)
                positions = torch.arange(
                    int(self.total_tokens), device=cu.device, dtype=cu.dtype
                )
                self.seq_idx = (
                    (positions.unsqueeze(1) >= cu.unsqueeze(0)).sum(dim=1) - 1
                ).clamp(min=0).to(torch.int32).unsqueeze(0)

        _PSP.__post_init__ = _psp_post_init_cg

        # [dsf] fla's index builders use repeat_interleave, which cannot run inside a capture.
        try:
            import fla.ops.utils.index as _fla_index

            def _cg_segmented(counts, cu, total):
                cum = torch.cumsum(counts, 0)
                idx = torch.arange(total, device=cu.device, dtype=cu.dtype)
                seg_id = torch.searchsorted(cum, idx, right=True)
                seg_start = cum - counts
                return seg_id, idx - seg_start[seg_id]

            _cg_total_cache = {}

            def _cg_total(cu_seqlens, cu_seqlens_cpu, chunk_size):
                # int() on a CUDA tensor is a sync and is forbidden while capturing; the static
                # buffers make the pack length constant, so read it once and reuse it.
                if cu_seqlens_cpu is not None:
                    return int(cu_seqlens_cpu[-1])
                from miles.backends.training_utils.data import rollout as _rollout_mod

                published = getattr(_rollout_mod, '_CG_PACK_TOTAL', None)
                if published is not None:
                    return published
                key = (cu_seqlens.data_ptr(), chunk_size)
                cached = _cg_total_cache.get(key)
                if cached is None:
                    cached = int(cu_seqlens[-1])
                    _cg_total_cache[key] = cached
                return cached

            def _cg_prepare_position_ids(cu_seqlens, cu_seqlens_cpu=None):
                total = _cg_total(cu_seqlens, cu_seqlens_cpu, 64)
                counts = cu_seqlens[1:] - cu_seqlens[:-1]
                _, pos = _cg_segmented(counts, cu_seqlens, total)
                return pos.to(cu_seqlens)

            def _cg_prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu=None):
                return _cg_prepare_position_ids(cu_seqlens, cu_seqlens_cpu).eq(0).cumsum(0) - 1

            def _cg_prepare_token_indices(cu_seqlens, cu_seqlens_cpu=None):
                return torch.stack(
                    [
                        _cg_prepare_sequence_ids(cu_seqlens, cu_seqlens_cpu),
                        _cg_prepare_position_ids(cu_seqlens, cu_seqlens_cpu),
                    ],
                    1,
                ).to(cu_seqlens)

            def _cg_prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=None):
                total_tokens = _cg_total(cu_seqlens, cu_seqlens_cpu, chunk_size)
                # requires every segment to be a multiple of chunk_size (enforced at packing time)
                total_chunks = total_tokens // chunk_size
                lens = cu_seqlens[1:] - cu_seqlens[:-1]
                counts = (lens + chunk_size - 1) // chunk_size
                seg_id, intra = _cg_segmented(counts, cu_seqlens, total_chunks)
                return torch.stack([seg_id, intra], 1).to(cu_seqlens)

            _repl = {
                'prepare_position_ids': _cg_prepare_position_ids,
                'prepare_sequence_ids': _cg_prepare_sequence_ids,
                'prepare_token_indices': _cg_prepare_token_indices,
                'prepare_chunk_indices': _cg_prepare_chunk_indices,
            }
            for _name, _fn in _repl.items():
                setattr(_fla_index, _name, _fn)
            # the kernels imported these by name, so rebind in every module that holds them
            import sys as _sys

            for _mod in list(_sys.modules.values()):
                if _mod is None or not getattr(_mod, '__name__', '').startswith('fla'):
                    continue
                for _name, _fn in _repl.items():
                    if getattr(_mod, _name, None) is not None and _mod is not _fla_index:
                        setattr(_mod, _name, _fn)
        except Exception as _exc:  # pragma: no cover - the experiment must not mask a real import error
            print(f'[dsf] fla index patch skipped: {_exc!r}')

        # [dsf] CP planning cannot run inside a capture (it reads cu_seqlens back to the host).
        # With CP=1 its only possible answer is "no CP", so answer that directly.
        try:
            from megatron.core import parallel_state as _ps

            if _ps.get_context_parallel_world_size() == 1:
                import flash_qla.ops.gated_delta_rule.chunk.cp_context as _cp_ctx
                import sys as _sys2

                def _cg_calc_cp_seqs(raw_cu_seqlens, chunk_size, num_v_heads, is_bwd=False):
                    return False, raw_cu_seqlens, None, None, None, None

                for _mod in list(_sys2.modules.values()):
                    if _mod is None or not getattr(_mod, '__name__', '').startswith('flash_qla'):
                        continue
                    if getattr(_mod, '_calc_cp_seqs', None) is not None:
                        setattr(_mod, '_calc_cp_seqs', _cg_calc_cp_seqs)
        except Exception as _exc:  # pragma: no cover
            print(f'[dsf] cp short-circuit skipped: {_exc!r}')

        # [dsf] flash_qla's own index builders sync (.tolist() / .item()) and their tensor_cache
        # refuses a miss while capturing. Replace them with device-only versions; segment alignment
        # to the chunk size makes the chunk count total_tokens//chunk_size.
        try:
            import flash_qla.utils.index as _qla_index
            import sys as _sys3

            def _qla_lens(cu_seqlens):
                return torch.diff(cu_seqlens)

            def _qla_chunk_offsets(cu_seqlens, chunk_size):
                counts = (torch.diff(cu_seqlens) + chunk_size - 1) // chunk_size
                offsets = torch.zeros_like(cu_seqlens)
                offsets[1:] = torch.cumsum(counts, 0)
                total = _cg_total(cu_seqlens, None, chunk_size)
                return offsets, total // chunk_size

            def _qla_chunk_indices(cu_seqlens, chunk_size):
                total = _cg_total(cu_seqlens, None, chunk_size)
                counts = (torch.diff(cu_seqlens) + chunk_size - 1) // chunk_size
                cum = torch.cumsum(counts, 0)
                idx = torch.arange(total // chunk_size, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
                seg = torch.searchsorted(cum, idx, right=True)
                intra = idx - (cum - counts)[seg]
                return torch.stack([seg, intra], 1).to(cu_seqlens)

            _qla_repl = {
                'prepare_lens': _qla_lens,
                'prepare_chunk_offsets': _qla_chunk_offsets,
                'prepare_chunk_indices': _qla_chunk_indices,
            }
            for _name, _fn in _qla_repl.items():
                setattr(_qla_index, _name, _fn)
            for _mod in list(_sys3.modules.values()):
                if _mod is None or not getattr(_mod, '__name__', '').startswith('flash_qla'):
                    continue
                for _name, _fn in _qla_repl.items():
                    if getattr(_mod, _name, None) is not None and _mod is not _qla_index:
                        setattr(_mod, _name, _fn)
        except Exception as _exc:  # pragma: no cover
            print(f'[dsf] flash_qla index patch skipped: {_exc!r}')

        # [dsf] a zero grid in chunk_local_cumsum means cu_seqlens described no chunks; log the
        # inputs once so the cause (empty capture buffer vs. graph scope) is visible.
        try:
            import flash_qla.ops.utils.cumsum as _cum
            import sys as _sys4

            _orig_cumsum = _cum.chunk_local_cumsum
            _cum_logged = [0]

            def _cumsum_diag(g, cu_seqlens, chunk_indices=None, **kw):
                if _cum_logged[0] < 3:
                    _cum_logged[0] += 1
                    try:
                        _cu = cu_seqlens.tolist() if hasattr(cu_seqlens, 'tolist') else cu_seqlens
                        try:
                            with open('/tmp/dsf_diag.log', 'a') as _fh:
                                _fh.write(
                                    'gdn capturing=%s g=%s cu=%s chunks=%s\n'
                                    % (
                                        torch.cuda.is_current_stream_capturing(),
                                        tuple(g.shape),
                                        _cu[:8] if isinstance(_cu, list) else _cu,
                                        None
                                        if chunk_indices is None
                                        else tuple(chunk_indices.shape),
                                    )
                                )
                        except Exception:
                            pass
                    except Exception:
                        pass
                return _orig_cumsum(g, cu_seqlens, chunk_indices, **kw)

            for _mod in list(_sys4.modules.values()):
                if _mod is None or not getattr(_mod, '__name__', '').startswith('flash_qla'):
                    continue
                if getattr(_mod, 'chunk_local_cumsum', None) is not None:
                    setattr(_mod, 'chunk_local_cumsum', _cumsum_diag)
        except Exception as _exc:  # pragma: no cover
            print(f'[dsf] gdn diag skipped: {_exc!r}')

        def _tolerant_clone(tgt, src):
            if isinstance(src, torch.Tensor):
                if (
                    not isinstance(tgt, torch.Tensor)
                    or tgt.shape != src.shape
                    or tgt.dtype != src.dtype
                ):
                    return _fcg.copy_tensors_in_struct(src)
                tgt.copy_(src, non_blocking=True)
                return tgt
            if isinstance(src, tuple):
                if not isinstance(tgt, (tuple, list)) or len(tgt) != len(src):
                    return _fcg.copy_tensors_in_struct(src)
                return tuple(_tolerant_clone(t, s) for t, s in zip(tgt, src))
            if isinstance(src, list):
                if not isinstance(tgt, list) or len(tgt) != len(src):
                    return _fcg.copy_tensors_in_struct(src)
                return [_tolerant_clone(t, s) for t, s in zip(tgt, src)]
            if isinstance(src, dict):
                if not isinstance(tgt, dict):
                    return _fcg.copy_tensors_in_struct(src)
                return {
                    k: (_tolerant_clone(tgt[k], src[k]) if k in tgt else _fcg.copy_tensors_in_struct(src[k]))
                    for k in src
                }
            return src

        def _tolerant_call(self, inputs, stage, microbatch):
            bufs = _fcg.StaticBufferLoader.static_buffers[stage]
            assert isinstance(inputs, dict)
            if microbatch == len(bufs):
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    bufs.append(_fcg.copy_tensors_in_struct(inputs))
            else:
                for k in inputs.keys():
                    if k not in bufs[microbatch]:
                        if isinstance(inputs[k], torch.Tensor):
                            bufs[microbatch][k] = torch.empty_like(inputs[k], device='cuda')
                        else:
                            bufs[microbatch][k] = _fcg.copy_tensors_in_struct(inputs[k])
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    bufs[microbatch] = _tolerant_clone(bufs[microbatch], inputs)
            torch.cuda.current_stream().wait_stream(self.stream)
            return bufs[microbatch]

        _fcg.StaticBufferLoader.__call__ = _tolerant_call

        class _CGPrefetchedBatches:
            """[dsf] the graph wrapper replaces data_iterator with a list of prefetched
            microbatches; miles' forward step wants a get_next(keys) object and also reads
            attributes such as rollout_data off the iterator.

            Attribute reads are delegated to the pre-capture DataIterator: the prefetched list
            already holds the batches, so only batch delivery moves.
            """

            def __init__(self, iterator, original):
                object.__setattr__(self, '_it', iterator)
                object.__setattr__(self, '_original', original)

            def get_next(self, keys):
                # the prefetched rows only carry per-sample fields; a requested key that the
                # iterator does not hold is None, which is what get_batch expects
                batch = next(self._it)
                return {k: batch.get(k) for k in keys}

            def __next__(self):
                return next(self._it)

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, '_original'), name)

        _inner_fb = forward_backward_func

        # [dsf] get_data_iterator returns one DataIterator per VPP stage; unwrap before the
        # wrapper turns the iterator into a list of prefetched microbatches.
        _cg_original_data_iterator = (
            data_iterator[0] if isinstance(data_iterator, list) else data_iterator
        )

        def _cg_inner(**kwargs):
            di = kwargs.get('data_iterator')
            if isinstance(di, list):
                kwargs['data_iterator'] = _CGPrefetchedBatches(di[0], _cg_original_data_iterator)
            return _inner_fb(**kwargs)

        forward_backward_func = FullCudaGraphWrapper(
            _cg_inner,
            cuda_graph_warmup_steps=int(getattr(args.backend, 'cuda_graph_warmup_steps', 3) or 3),
            use_single_mempool=bool(getattr(args.backend, 'cuda_graph_use_single_mempool', False)),
        )
    _ar_mod = None
    if not forward_only:
        try:
            from miles.kernels import adaptive_recompute as _ar_mod
        except ImportError:
            _ar_mod = None
        if _ar_mod is not None and _ar_mod.is_enabled():
            _ar_mod.prepare_step_schedule(
                data_iterator=data_iterator,
                num_microbatches=num_microbatches,
                model=model,
                args=args,
            )
        else:
            _ar_mod = None
    try:
        with torch.no_grad() if forward_only else nullcontext():
            return forward_backward_func(
                forward_step_func=forward_step,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=num_microbatches,
                seq_length=args.backend.seq_length,
                micro_batch_size=args.backend.micro_batch_size,
                decoder_seq_length=args.backend.decoder_seq_length,
                forward_only=forward_only,
            )
    finally:
        if _ar_mod is not None:
            _ar_mod.clear_step_schedule()


def train_one_step(
    args: TrainerConfig,
    rollout_id: int,
    step_id: int,
    data_iterator: Sequence[DataIterator],
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    num_microbatches: int,
    num_rollouts: int,
    witness_info: WitnessInfo | None,
    attempt: int,
) -> tuple[dict[str, float], float, TrainStepOutcome]:
    """Run pipeline forward/backward, then step the optimizer and scheduler when gradients are valid."""
    parallel_state = get_parallel_state()
    dumper_phase_util = DumperMegatronUtil(args, model, DumperPhase.FWD_BWD, rollout_id=rollout_id)
    disable_optimizer = args.debug_disable_optimizer or optimizer is None
    if args.enable_sample_ownership_checker:
        sample_consumption_start = data_iterator[0].offset
    _zero_grads(model, optimizer, disable_optimizer)
    ddp_trace.begin_step()
    f8_guard.begin_step(rollout_id)
    global _step_num_tokens
    _step_num_tokens = None

    if (x := args.custom_megatron_before_train_step_hook_path) is not None:
        from miles.utils.args.custom_view import compute_custom_function_config
        from miles.utils.function_registry import load_function

        custom_before_train_step_hook = load_function(x)
        fn_args = compute_custom_function_config(args, x)
        custom_before_train_step_hook(fn_args, rollout_id, step_id, model, optimizer, opt_param_scheduler)

    losses_reduced = run_forward_backward_pass(
        args, dumper_phase_util, data_iterator, model, num_microbatches, num_rollouts
    )
    ddp_trace.end_step(rollout_id)  # Q38_DDP_TRACE only: the step's reductions, after finalize_model_grads
    if args.enable_sample_ownership_checker:
        local_consumed_identities = SampleIdentityExtractor.get_consumed_sample_identities(
            start_offset=sample_consumption_start,
            end_offset=data_iterator[0].offset,
            data=data_iterator[0].rollout_data,
            micro_batch_indices=data_iterator[0].micro_batch_indices,
        )
        consumed_identities: list[SampleLineage] = []

    # finalize_model_grads clamps a zero token count to one: no nan, but the optimizer and the scheduler would
    # still step and apply weight decay with nothing to learn. The count is global, so every rank skips alike.
    unsupervised_step = _step_num_tokens is not None and _step_num_tokens.item() == 0
    if unsupervised_step and is_first_replica_megatron_main_rank():
        logger.warning(f"rollout {rollout_id} step {step_id} has no supervised token; skipping its update")
        if getattr(
            args.backend, "moe_router_enable_expert_bias", False
        ):  # config-access-exempt: minimal backend namespaces (tests, non-MoE models) omit MoE router fields
            # finalize_model_grads runs the router expert-bias update before the token count decides the skip
            logger.warning(
                "the skipped step may still have moved the MoE router expert bias (--moe-router-enable-expert-bias)"
            )

    outcome = TrainStepOutcome.NORMAL
    grad_norm = 0.0
    valid_step = not unsupervised_step
    indep_dp_loss_reduced: dict[str, float] = {}

    if parallel_state.indep_dp.size > 1:
        assert step_id == 0, "indep-dp does not support multi step per train yet"

        reach_fault_hook(FaultHookName.TRAINER_STEP_BEFORE_ALLREDUCE, rollout_id=rollout_id, attempt=attempt)

        metric_num_rollouts = None if args.backend.calculate_per_token_loss else num_rollouts
        ok, indep_dp_loss_reduced = allreduce_grads_and_losses_across_replicas(
            args,
            model,
            parallel_state,
            losses_reduced=losses_reduced,
            num_rollouts=metric_num_rollouts,
            collect_training_metadata=(
                (
                    lambda: consumed_identities.extend(
                        SampleIdentityExtractor.gather_sample_identities(local_consumed_identities)
                    )
                )
                if args.enable_sample_ownership_checker
                else None
            ),
        )
        if not ok:
            outcome = TrainStepOutcome.DISCARDED_SHOULD_RETRY
            valid_step = False

    if (not disable_optimizer) and (not args.backend.check_for_nan_in_loss_and_grad):
        found_inf_flag = optimizer.prepare_grads()
        if found_inf_flag:
            valid_step = False
        else:
            grad_norm = optimizer.get_grad_norm()
            if isinstance(grad_norm, torch.Tensor):
                valid_step &= not (torch.isnan(grad_norm) or torch.isinf(grad_norm))
            else:
                valid_step &= not (math.isnan(grad_norm) or math.isinf(grad_norm))

    # CI check: verify only MTP parameters have non-zero gradients when truncation happens
    # This check must happen before optimizer.step() as gradients may be modified during step
    if (
        args.ci_test
        and args.enable_mtp_training
        and args.backend.mtp_detach_heads
        and args.rollout_max_response_len <= 128
    ):
        # under response length <= 128, all outputs are truncated and loss mask is all zeros, so only MTP parameters have non-zero gradients
        from miles.backends.megatron_utils.ci_utils import check_mtp_only_grad

        check_mtp_only_grad(model, step_id)

    # Dump backward tensors while gradients are still attached. The optimizer
    # step and subsequent zero_grad release them.
    if outcome == TrainStepOutcome.NORMAL:
        dumper_phase_util.finalize(model)

    if not disable_optimizer and valid_step:
        update_successful, grad_norm, num_zeros_in_grad = optimizer.step()
        assert update_successful
        from miles.kernels.hyper_connection.hc_fused_v2 import clear_hc_weight_f32_cache
        clear_hc_weight_f32_cache()
        ModelCompanionWeightVersionUtils.bump_weight_version(model)
        opt_param_scheduler.step(increment=num_rollouts)
    f8_guard.end_step(grad_norm if valid_step else None)  # F8 guards: (b) compare, (c) grad-norm alert

    if args.enable_sample_ownership_checker:
        if parallel_state.indep_dp.size == 1:
            consumed_identities = SampleIdentityExtractor.gather_sample_identities(local_consumed_identities)
        if outcome == TrainStepOutcome.NORMAL:
            ModelCompanionSampleConsumptionUtils.record(
                model=model, samples=consumed_identities, is_skipped=not valid_step
            )

    _zero_grads(model, optimizer, disable_optimizer)

    log_structured(
        logger.info,
        tag="train",
        op="train_step",
        rollout=rollout_id,
        step=step_id,
        attempt=attempt,
        outcome=outcome.name,
        valid_step=valid_step,
    )

    if outcome == TrainStepOutcome.NORMAL:
        dump_local_weight_checksums(args=args, model=model, optimizer=optimizer)
        if args.enable_witness:
            witness_dump_and_clear_stale(model=model, witness_info=witness_info, optimizer=optimizer)

        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            metric_num_rollouts = None if args.backend.calculate_per_token_loss else num_rollouts
            loss_reduced = (
                indep_dp_loss_reduced
                if parallel_state.indep_dp.size > 1
                else aggregate_train_losses(losses_reduced, metric_num_rollouts)
            )
            if unsupervised_step:
                loss_reduced = {**loss_reduced, "skipped_unsupervised_step": 1.0}
            return loss_reduced, grad_norm, outcome

    return {}, grad_norm, outcome


# This step's supervised-token count as finalize_model_grads leaves it: broadcast over PP and all-reduced over
# DP-CP in place, so every rank holds the same value. None unless the loss is per-token normalized.
_step_num_tokens: torch.Tensor | None = None


_low_memory_clears = 0


def _log_low_memory_clear(free: int, total: int, low_mem_frac: float = 0.10) -> None:
    """Log this rank's in-step low-memory clears (1st, 2nd, 4th, 8th, ...): with --no-clear-memory-every-step a
    clear here on most steps would spend the time the flag saves."""
    global _low_memory_clears
    _low_memory_clears += 1
    if _low_memory_clears & (_low_memory_clears - 1) == 0:
        logger.info(
            f"finalize_model_grads: free {free / 2**30:.1f} of {total / 2**30:.1f} GiB is under {low_mem_frac * 100:.1f}%, "
            f"cleared the CUDA cache (low-memory clear #{_low_memory_clears} on this rank)"
        )


_VMM_PREWARMED = False


def _maybe_prewarm_vmm_pool(args=None) -> None:
    global _VMM_PREWARMED
    if _VMM_PREWARMED:
        return
    _VMM_PREWARMED = True
    raw_target = os.environ.get("MILES_PREWARM_VMM_GIB", "auto").strip().lower()
    dev = torch.cuda.current_device()
    gib = float(1 << 30)
    cur_res = torch.cuda.memory_reserved(dev) / gib
    free_b, total_b = torch.cuda.mem_get_info(dev)
    total_gib = total_b / gib
    if raw_target == "auto":
        alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments:true" in alloc_conf.lower() and total_gib >= 200.0:
            # Cap auto prewarm at 210 GiB (< Q38 empty_cache_reserved_gib=218 GiB) to prevent empty_cache thrashing
            # while leaving ~58 GiB headroom on 268 GiB B300 for NCCL/cuBLASLt and dynamic VL spikes.
            target_gib = min(210.0, total_gib - 55.0)
        else:
            target_gib = 0.0
    else:
        target_gib = float(raw_target)
    # P1-06: never return early before dist.barrier(); gate prewarm body cleanly instead.
    if target_gib > 0.0:
        # Never push physical free memory below 14 GiB safety margin during prewarm
        max_add_gib = max(0.0, (free_b / gib) - 14.0)
        need_gib = min(max(0.0, target_gib - cur_res), max_add_gib)
        if need_gib >= 1.0:
            import time as _time
            t0 = _time.perf_counter()
            try:
                # Pre-warm large expandable segment pool + 1 GiB small pool (no barrier inside if/try)
                n_large = int(max(0.0, need_gib - 1.0) * gib)
                smalls = [torch.empty(512 * 1024, dtype=torch.uint8, device=dev) for _ in range(2048)]
                big = torch.empty(n_large, dtype=torch.uint8, device=dev) if n_large > 0 else None
                del big, smalls
                torch.cuda.synchronize(dev)
                dt = (_time.perf_counter() - t0) * 1000.0
                new_res = torch.cuda.memory_reserved(dev) / gib
                logger.info(
                    f"[VMM-PREWARM] Pre-mapped expandable_segments pool: {cur_res:.1f} -> {new_res:.1f} GiB "
                    f"(target={target_gib:.1f}G, total={total_b/gib:.1f}G) in {dt:.0f} ms"
                )
            except Exception as exc:
                logger.warning(f"[VMM-PREWARM] Skipped due to {exc!r}")
    _pp_size = getattr(getattr(args, "backend", None), "pipeline_model_parallel_size", 1) if args is not None else 1
    _vpp_size = (getattr(getattr(args, "backend", None), "virtual_pipeline_model_parallel_size", None) or 1) if args is not None else 1
    if os.environ.get("MILES_QSA_HOST_OFFLOAD", "0") == "1" and _pp_size == 1 and _vpp_size == 1:
        try:
            from miles.kernels import adaptive_recompute as _ar_mod
            if getattr(_ar_mod, "_PATCHED", False):
                import time as _time
                from miles.kernels.qsa_host_offload import get_slab
                t_s = _time.perf_counter()
                slab = get_slab()
                dt_s = (_time.perf_counter() - t_s) * 1000.0
                logger.info(
                    f"[VMM-PREWARM] Pre-allocated QSA pinned host slab: {slab.max_bytes / gib:.1f} GiB in {dt_s:.0f} ms"
                )
        except Exception as exc:
            logger.warning(f"[VMM-PREWARM] QSA pinned slab prewarm skipped: {exc!r}")
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def finalize_model_grads_with_empty_cache(model, num_tokens=None, *args, finalize=finalize_model_grads, **kwargs):
    global _step_num_tokens
    # TODO: this is an ad-hoc method and we should figure out why the oom happens in the first place.
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    _default_low_frac = "0.025" if total >= 200 * (1 << 30) else "0.10"
    low_mem_frac = float(os.environ.get("MILES_LOW_MEM_CLEAR_FRAC", _default_low_frac))
    if low_mem_frac > 0.0 and (free / total) < low_mem_frac:
        clear_memory()
        _log_low_memory_clear(free, total, low_mem_frac)
    from .lora.utils import reduce_marked_lora_grads

    reduce_marked_lora_grads(model)
    result = finalize(model, num_tokens, *args, **kwargs)
    _step_num_tokens = num_tokens
    return result


def setup_train_iteration_config(args, model, optimizer, disable_optimizer):
    """Set the DDP gradient and parameter sync hooks for this training iteration."""
    config = get_model_config(model[0])
    config.grad_scale_func = None if disable_optimizer else optimizer.scale_loss
    config.timers = None
    if isinstance(model[0], DDP) and args.backend.overlap_grad_reduce:
        no_sync_funcs = [model_chunk.no_sync for model_chunk in model]
        config.no_sync_func = no_sync_funcs[0] if len(model) == 1 else no_sync_funcs
        if args.backend.align_grad_reduce:
            grad_sync_funcs = [model_chunk.start_grad_sync for model_chunk in model]
            config.grad_sync_func = grad_sync_funcs[0] if len(model) == 1 else grad_sync_funcs
    if args.backend.overlap_param_gather and args.backend.align_param_gather:
        param_sync_funcs = [model_chunk.start_param_sync for model_chunk in model]
        config.param_sync_func = param_sync_funcs[0] if len(model) == 1 else param_sync_funcs
    finalize = finalize_model_grads
    if is_multi_lora_enabled(args) or (is_lora_enabled(args) and args.megatron_to_hf_mode == "bridge"):
        # Bridge expert adapters sum their EP-replicated grads in finalize; other runs need no Bridge
        from megatron.bridge.peft.utils import finalize_model_grads_with_expert_adapter_sync as finalize
    config.finalize_model_grads_func = partial(finalize_model_grads_with_empty_cache, finalize=finalize)
    return config


def train(
    args: TrainerConfig,
    rollout_id: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    data_iterator: Sequence[DataIterator],
    num_microbatches: Sequence[int],
    num_rollouts: Sequence[int],
    witness_info: WitnessInfo | None,
    attempt: int,
) -> TrainStepOutcome:
    """Run training over a rollout consisting of multiple steps.

    The model is switched to train mode, training hooks are configured, and
    ``train_one_step`` is invoked for each step in the rollout.

    Args:
        rollout_id (int): Rollout identifier.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        data_iterator (Sequence[DataIterator]): Iterable(s) yielding training batches.
        num_microbatches (Sequence[int]): Microbatches per step in the rollout.
        num_rollouts (Sequence[int]): Rollout count per step (total across DP).
    """
    parallel_state = get_parallel_state()
    disable_optimizer = args.debug_disable_optimizer or optimizer is None

    assert len(num_microbatches) == len(num_rollouts), (
        f"num_microbatches and num_rollouts must have the same length, "
        f"got {len(num_microbatches)} vs {len(num_rollouts)}"
    )

    for iterator in data_iterator:
        iterator.reset()

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    config = setup_train_iteration_config(args, model, optimizer, disable_optimizer)
    _maybe_prewarm_vmm_pool(args)

    pre_hook_enabled = False

    if args.reset_optimizer_states and not disable_optimizer:
        if is_first_replica_megatron_main_rank():
            logger.info("Reset optimizer states")
        reset_optimizer_states(optimizer)

    if args.backend.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert (
            args.backend.manual_gc_interval >= 0
        ), "Manual garbage collection interval should be larger than or equal to 0"
        gc.disable()
        gc.collect()

    # Disable forward pre-hook to start training to ensure that errors in checkpoint loading
    # or random initialization don't propagate to all ranks in first all-gather (which is a
    # no-op if things work correctly).
    if should_disable_forward_pre_hook(args):
        disable_forward_pre_hook(model, param_sync=False)
        # Also remove param_sync_func temporarily so that sync calls made in
        # `forward_backward_func` are no-ops.
        param_sync_func = config.param_sync_func
        config.param_sync_func = None
        pre_hook_enabled = False

    num_steps_per_rollout = len(num_microbatches)
    if parallel_state.indep_dp.size > 1:
        assert num_steps_per_rollout == 1, "indep_dp is incompatible with num_steps_per_rollout>1 currently"

    # Run training iterations till done.
    for step_id in range(num_steps_per_rollout):

        # Run training step.
        loss_dict, grad_norm, train_step_outcome = train_one_step(
            args,
            rollout_id,
            step_id,
            data_iterator,
            model,
            optimizer,
            opt_param_scheduler,
            num_microbatches[step_id],
            num_rollouts[step_id],
            witness_info=witness_info,
            attempt=attempt,
        )

        if step_id == 0:
            # Enable forward pre-hook after training step has successfully run. All subsequent
            # forward passes will use the forward pre-hook / `param_sync_func` in
            # `forward_backward_func`.
            if should_disable_forward_pre_hook(args):
                enable_forward_pre_hook(model)
                config.param_sync_func = param_sync_func
                pre_hook_enabled = True

        mtp_losses = None
        if args.enable_mtp_training:
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

            mtp_loss_scale = 1.0 if args.backend.calculate_per_token_loss else 1 / num_microbatches[step_id]
            MTPLossLoggingHelper.reduce_loss_in_tracker()
            tracker = MTPLossLoggingHelper.tracker
            # here we assume only one mtp layer
            if "values" in tracker:
                mtp_losses = (tracker["values"] * mtp_loss_scale).item()
            elif "loss_values" in tracker:
                mtp_losses = (tracker["loss_values"] * mtp_loss_scale).item()

            if mtp_losses is not None:
                MTPLossLoggingHelper.clean_loss_in_tracker()

                # CI check: verify MTP loss is within expected bounds
                if args.ci_test:
                    from miles.backends.megatron_utils.ci_utils import check_mtp_loss

                    check_mtp_loss(mtp_losses)

        # per train step log.
        if (train_step_outcome == TrainStepOutcome.NORMAL) and is_first_replica_megatron_main_rank():
            accumulated_step_id = rollout_id * num_steps_per_rollout + step_id
            role = getattr(
                model[0], "role", "actor"
            )  # config-access-exempt: upstream model wrappers do not carry Miles actor/critic roles
            role_tag = "" if role == "actor" else f"{role}-"

            extra_metrics = {}
            if args.enable_mtp_training and mtp_losses is not None:
                extra_metrics["mtp_loss"] = mtp_losses

            if not disable_optimizer:
                for param_group_id, param_group in enumerate(optimizer.param_groups):
                    extra_metrics[f"lr-pg_{param_group_id}"] = opt_param_scheduler.get_lr(param_group)

            log_dict = log_train_step(
                args=args,
                loss_dict=loss_dict,
                grad_norm=grad_norm,
                rollout_id=rollout_id,
                step_id=step_id,
                num_steps_per_rollout=num_steps_per_rollout,
                role=role,
                extra_metrics=extra_metrics,
                should_log=True,
            )

            if args.ci_test and not args.ci_disable_kl_checker:
                check_kl(args, log_dict, step_id, accumulated_step_id)

            logger.info(f"{role_tag}step {accumulated_step_id}: {log_dict}")

            if args.ci_test:
                check_grad_norm(
                    args=args,
                    grad_norm=grad_norm,
                    rollout_id=rollout_id,
                    step_id=step_id,
                    role=role,
                    rank=parallel_state.effective_dp.rank,
                )

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model)

    return train_step_outcome


def save(
    args: TrainerConfig,
    iteration: int,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    checkpointing_context: dict | None = None,
    non_persistent_ckpt: bool = False,
    *,
    snapshot_publisher: SnapshotPublisher | None = None,
) -> None:
    """Persist a training checkpoint safely with forward hooks disabled.

    Args:
        iteration (int): Current global iteration number.
        model (Sequence[DDP]): Sequence of DDP-wrapped model chunks.
        optimizer (MegatronOptimizer): Optimizer instance.
        opt_param_scheduler (OptimizerParamScheduler): LR/WD scheduler.
        checkpointing_context (dict | None): Context passed to Megatron's save_checkpoint
            (e.g. ``{'local_checkpoint_manager': manager}`` for in-memory checkpoints).
        non_persistent_ckpt (bool): If True, save a non-persistent (in-memory) checkpoint.
    """
    if not non_persistent_ckpt:
        # Megatron publishes the tracker inside save_checkpoint (sync) or in a later finalize (async), so the
        # PLE manifest must be on disk before it is called
        ple_provenance.before_save(args.backend.save, iteration)

    hashes = None
    if args.ci_test and args.ci_save_model_hash:
        hashes = compute_model_hashes_by_layer(model)
    if should_disable_forward_pre_hook(args):
        # also finishes the param all-gather an overlapped optimizer step left pending
        disable_forward_pre_hook(model)
    try:
        # every step so far may have been skipped as unsupervised: Megatron's save reads state the first step builds
        if materialize_unstepped_optimizer_states(optimizer) and is_first_replica_megatron_main_rank():
            logger.warning(f"optimizer has not stepped before save iteration {iteration}; filled its initial state")
        # after that sync, so the check sees the values the checkpoint stores
        check_tp_replicas(model, optimizer, where=f"save iteration {iteration}")
        if is_lora_model(model):
            save_checkpoint_with_lora(
                iteration, model, optimizer, opt_param_scheduler, args=args, publisher=snapshot_publisher
            )
        else:
            save_checkpoint(
                iteration,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far=0,
                train_data_iterator=None,
                preprocess_common_state_dict_fn=None,
                checkpointing_context=checkpointing_context,
                non_persistent_ckpt=non_persistent_ckpt,
            )
        if hashes is not None:
            save_model_hashes(args, model, iteration, hashes)
    finally:
        if should_disable_forward_pre_hook(args):
            enable_forward_pre_hook(model)


def initialize_model_and_optimizer(
    args: TrainerConfig,
    role: str = "actor",
    checkpointing_context=None,
    *,
    resume_from_ckpt: bool,
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None, LoadCheckpointOutput]:
    """Initialize model(s), optimizer, scheduler, and load from checkpoint.

    Args:
        args (Namespace): Runtime arguments.
        role (str): Logical role of the model (e.g., "actor", "critic").
        checkpointing_context: pass-through checkpointing context

    Returns:
        tuple[list[DDP], MegatronOptimizer, OptimizerParamScheduler, LoadCheckpointOutput]:
            DDP-wrapped model chunks, optimizer, scheduler, and what the load answered.
    """
    assert isinstance(args, TrainerConfig)
    model, optimizer, opt_param_scheduler = build_model_and_optimizer(args, role=role)

    load_output = load_model_state(
        args,
        model=model,
        optimizer=optimizer,
        opt_param_scheduler=opt_param_scheduler,
        role=role,
        checkpointing_context=checkpointing_context,
        resume_from_ckpt=resume_from_ckpt,
    )
    return model, optimizer, opt_param_scheduler, load_output


def build_model_and_optimizer(
    args: TrainerConfig, *, role: str
) -> tuple[list[DDP], MegatronOptimizer | None, OptimizerParamScheduler | None]:
    model, optimizer, opt_param_scheduler = setup_model_and_optimizer(args, role)
    model[0].role = role
    clear_memory()
    return model, optimizer, opt_param_scheduler


@dataclasses.dataclass(frozen=True)
class LoadCheckpointOutput:
    loaded_rollout_id: int
    start_rollout_id: int


def load_model_state(
    args: TrainerConfig,
    *,
    model: list[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    role: str,
    checkpointing_context: dict | None,
    resume_from_ckpt: bool,
) -> LoadCheckpointOutput:
    if is_multi_lora_enabled(args):
        # Hide adapter params so the bridge's conversion-task walk doesn't see them
        # while loading the base checkpoint.
        from megatron.bridge.peft.multi_lora_layers import hide_adapters

        load_ctx = hide_adapters(model)
    else:
        load_ctx = nullcontext()

    load_dir = args.backend.load
    # --load may be unset when pretrained weights or an in-memory checkpoint supplies the state.
    assert (
        load_dir is not None
        or args.backend.pretrained_checkpoint is not None
        or "local_checkpoint_manager" in (checkpointing_context or {})
    )
    explicit_selection = args.backend.ckpt_step is not None or args.backend.exit_on_missing_checkpoint
    with _record_scheduler_restore(opt_param_scheduler) as restore_record:
        (
            iteration,
            restored_trained_iteration,
            adapter_iteration,
            trained_checkpoint,
            trained_checkpoint_dir,
        ) = _load_weights_and_training_state(
            args,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            role=role,
            checkpointing_context=checkpointing_context,
            load_ctx=load_ctx,
            explicit_selection=explicit_selection,
        )

    check_peak_gpu_memory_after_load(args)
    clear_memory()

    check_model_hashes(args, model, iteration)
    check_tp_replicas(model, optimizer, where=f"load iteration {iteration}")
    # the frozen PLE table is re-read from --hf-checkpoint on every start: verify it is the one the
    # resumed checkpoint trained with, or bind this run to it
    ple_provenance.on_load(args.hf_checkpoint, trained_checkpoint_dir=trained_checkpoint_dir)

    # A restored scheduler already carries the exact progress of every successful update (dynamic batch
    # sizes and skipped steps included); stepping it again by iteration*GBS doubled the LR progress.
    # Without a restore there is no record of that progress, so continuing a trained run is refused,
    # rollout 0 included (iteration is the zero-based rollout id of a checkpoint written after training).
    # The single decision point: restore_record says whether a load really called load_state_dict.
    if opt_param_scheduler is not None and not restore_record.restored:
        if trained_checkpoint or iteration > 0:
            raise RuntimeError(
                f"Loaded trained iteration {iteration} but no LR scheduler state (--no-load-optim, or the "
                "checkpoint was saved with --no-save-optim). The LR progress cannot be reconstructed: resume "
                "with the optimizer state, or pass --finetune to start a new LR schedule from step 0."
            )
        # write the step-0 LR/WD into the param groups, which still hold the previous run's values on a reload
        opt_param_scheduler.step(increment=0)

    if not restored_trained_iteration:
        assert iteration == 0, f"Weight initialization returned a trained iteration: {iteration}"
        start_rollout_id = 0
    elif resume_from_ckpt or explicit_selection or adapter_iteration is not None:
        start_rollout_id = iteration + 1
    else:
        start_rollout_id = 0

    return LoadCheckpointOutput(loaded_rollout_id=iteration, start_rollout_id=start_rollout_id)


@dataclasses.dataclass
class _SchedulerRestoreRecord:
    restored: bool = False


@contextmanager
def _record_scheduler_restore(opt_param_scheduler: OptimizerParamScheduler | None):
    """Record whether the checkpoint load inside this context calls opt_param_scheduler.load_state_dict.

    The scope covers everything that can restore the scheduler: the Megatron load and restore_lora_adapter.
    The restore is made absolute: OptimizerParamScheduler.load_state_dict steps by the saved count on top
    of the current one, so the count is reset first. A load that raises is not recorded. On exit the
    scheduler gets back exactly the load_state_dict it had, an instance override included.
    """
    record = _SchedulerRestoreRecord()
    load_state_dict = getattr(
        opt_param_scheduler, "load_state_dict", None
    )  # config-access-exempt: schedulers without load_state_dict cannot be restored by a load
    if load_state_dict is None:
        yield record
        return

    own_attributes = vars(opt_param_scheduler)
    had_own_attribute = "load_state_dict" in own_attributes
    own_attribute = own_attributes.get("load_state_dict")
    resolved_from_class = not had_own_attribute and hasattr(type(opt_param_scheduler), "load_state_dict")

    def _recording_load_state_dict(state_dict):
        opt_param_scheduler.num_steps = 0
        result = load_state_dict(state_dict)
        record.restored = True
        return result

    opt_param_scheduler.load_state_dict = _recording_load_state_dict
    try:
        yield record
    finally:
        if resolved_from_class:
            # the class method shows through again, as before the load
            del opt_param_scheduler.load_state_dict
        else:
            # an instance override (or a mock's attribute) is put back as it was, not deleted
            opt_param_scheduler.load_state_dict = own_attribute if had_own_attribute else load_state_dict


def _load_weights_and_training_state(
    args: TrainerConfig,
    *,
    model: list[DDP],
    optimizer: MegatronOptimizer | None,
    opt_param_scheduler: OptimizerParamScheduler | None,
    role: str,
    checkpointing_context: dict | None,
    load_ctx,
    explicit_selection: bool,
) -> tuple[int, bool, int | None, bool, Path | None]:
    """(iteration, restored_trained_iteration, adapter_iteration, trained_checkpoint, trained_checkpoint_dir).

    trained_checkpoint: the load continued a run that had trained (a Megatron checkpoint that is not a
    release and not read with --finetune, or a LoRA training state), whatever its iteration.
    trained_checkpoint_dir: the iteration directory of that checkpoint, where its PLE manifest is; None for
    an in-memory checkpoint and for every load that is not trained_checkpoint (a new PLE binding).
    """
    import os as _os
    if _os.environ.get("MILES_SKIP_LOAD_CKPT", "0") == "1":
        if is_first_replica_megatron_main_rank():
            logger.warning("[L1] MILES_SKIP_LOAD_CKPT=1: skipping checkpoint load (48L random init)")
        return 0, False, None, False, None

    load_dir = args.backend.load
    trained_checkpoint = False
    trained_checkpoint_dir = None
    if load_dir is None or explicit_selection or _has_loadable_ckpt(load_dir):
        with load_ctx:
            iteration, restored_trained_iteration = load_checkpoint(
                model,
                optimizer,
                opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                args=args,
                skip_load_to_model_and_opt=False,
            )
        trained_checkpoint = restored_trained_iteration and not is_release_checkpoint(load_dir, args.backend.ckpt_step)
        if (
            trained_checkpoint
            and load_dir is not None
            and "local_checkpoint_manager" not in (checkpointing_context or {})
        ):
            trained_checkpoint_dir = ple_provenance.manifest_path(load_dir, iteration).parent
    else:
        if is_first_replica_megatron_main_rank():
            logger.warning("--load %r is empty; starting from model_provider-initialized weights", load_dir)
        iteration = 0
        restored_trained_iteration = not args.backend.finetune

    adapter_iteration = None
    if is_lora_enabled(args) and role == "actor" and args.lora_adapter_path is not None:
        adapter_iteration = restore_lora_adapter(
            model, args, optimizer=optimizer, opt_param_scheduler=opt_param_scheduler
        )
        if adapter_iteration is not None:
            iteration = adapter_iteration
            restored_trained_iteration = True
            trained_checkpoint = True
            # a native adapter is saved to <save>/iter_NNNNNNN/adapter, next to the manifest
            trained_checkpoint_dir = Path(args.lora_adapter_path).resolve().parent
    return iteration, restored_trained_iteration, adapter_iteration, trained_checkpoint, trained_checkpoint_dir
