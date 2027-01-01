import logging
import os
import re
import shutil
import sys
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.utils import unwrap_model

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from torch.serialization import safe_globals

from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace, has_hf_checkpoint
from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LINEAR_ATTN_LAYOUT_KEY
from miles.backends.training_utils.model_companion import (
    ModelCompanionInstallationUtils,
    ModelCompanionSampleConsumptionUtils,
)
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.utils import megatron_bridge_utils
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles_plugins.models.deepseek_v4.arguments import assert_checkpoint_is_current, is_dsv4_model

from .lora.utils import is_lora_model, save_lora_checkpoint
from .model_provider import LinearForLastLayer

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = ["save_checkpoint", "save_checkpoint_with_lora", "load_checkpoint"]


class _CheckpointLoadResult(NamedTuple):
    iteration: int
    restored_trained_iteration: bool


def load_checkpoint(
    ddp_model: Sequence[torch.nn.Module],
    optimizer: Any | None,
    opt_param_scheduler: Any | None,
    checkpointing_context: dict[str, Any] | None,
    skip_load_to_model_and_opt: bool,
    *,
    args: TrainerConfig,
) -> _CheckpointLoadResult:
    # ref: how megatron `load_checkpoint` gets directory

    load_path = args.backend.load
    ckpt_step = args.backend.ckpt_step

    has_local_checkpoint_manager = "local_checkpoint_manager" in (checkpointing_context or {})
    if has_local_checkpoint_manager:
        logger.info("Skipping disk path validation: using in-memory checkpoint via local_checkpoint_manager")
    else:
        assert Path(load_path).exists() and _is_dir_nonempty(
            load_path
        ), f"{args.backend.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if SNAPSHOT_TESTING_ENABLED:
        ConfigSnapshotDumper.dump(
            stage="checkpoint_load",
            config={"args": args, "load": load_path, "local_checkpoint_manager": has_local_checkpoint_manager},
        )

    if has_local_checkpoint_manager or ckpt_step is not None or _is_megatron_checkpoint(load_path):
        checkpoint_path = (
            get_checkpoint_name(load_path, ckpt_step, return_base_dir=True) if ckpt_step is not None else load_path
        )
        if not has_local_checkpoint_manager and is_dsv4_model(args.backend):
            assert_checkpoint_is_current(checkpoint_path)
        if not has_local_checkpoint_manager and _has_linear_attention(ddp_model):
            assert_linear_attn_checkpoint_is_current(checkpoint_path)
        elif not has_local_checkpoint_manager and _has_replicated_gdn(ddp_model):
            assert_checkpoint_has_replicated_gdn_layout(checkpoint_path)
        use_v41_base_dcp_init = bool(args.dsv41_init_from_base_dcp)
        v41_projected_keys: set[str] | None = None
        v41_schema = None
        if use_v41_base_dcp_init:
            if has_local_checkpoint_manager or not is_release_checkpoint(load_path, ckpt_step):
                raise ValueError(
                    "--dsv41-init-from-base-dcp is strictly forbidden on trained resume checkpoints "
                    f"(load={load_path!r}, ckpt_step={ckpt_step!r}); trained resume requires 0 missing keys."
                )
            if not args.backend.finetune:
                raise ValueError("--dsv41-init-from-base-dcp requires --finetune (base release init only)")
            from miles_plugins.models.deepseek_v4_1.multimodal import build_v41_base_missing_schema

            v41_schema = build_v41_base_missing_schema(
                args.hf_checkpoint,
                hidden_size=int(args.backend.hidden_size),
                num_layers=int(args.backend.num_layers),
                num_experts=int(args.backend.num_experts or 384),
            )
            v41_projected_keys = set()
            load_guard = _hide_v41_base_dcp_whitelist(
                ddp_model, v41_schema, projected_keys_out=v41_projected_keys
            )
        else:
            v41_resume_check = not has_local_checkpoint_manager and _is_v41_vlm_model(ddp_model)
            if v41_resume_check:
                _verify_v41_resume_checkpoint_complete(ddp_model, checkpoint_path, args.hf_checkpoint)
            load_guard = (
                _v41_resume_strict_overwrite_guard(ddp_model)
                if (v41_resume_check and not skip_load_to_model_and_opt)
                else nullcontext()
            )
        with safe_globals([MegatronArgsNamespace]), args.backend.mutable(), load_guard:
            result_iteration, _ = _load_checkpoint_megatron(
                ddp_model=ddp_model,
                optimizer=optimizer,
                opt_param_scheduler=opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=skip_load_to_model_and_opt,
            )
        if use_v41_base_dcp_init:
            from miles_plugins.models.deepseek_v4_1.multimodal import load_missing_v41_buffers_from_hf

            receipt = load_missing_v41_buffers_from_hf(
                ddp_model,
                args.hf_checkpoint,
                schema=v41_schema,
                expected_local_keys=v41_projected_keys,
            )
            if v41_projected_keys is not None and set(receipt.keys()) != v41_projected_keys:
                raise ValueError(
                    f"V4.1 Base DCP backfill receipt mismatch: loaded {len(receipt)} != projected {len(v41_projected_keys)}"
                )
            for chunk in unwrap_model(ddp_model):
                chunk._v41_base_init_receipt = dict(receipt)
            logger.info(f"Verified V4.1 Base DCP HF backfill: {len(receipt)} projected local keys verified post-write.")
        if ckpt_step is not None and not args.backend.finetune and result_iteration != ckpt_step:
            raise ValueError(f"Requested checkpoint step {ckpt_step}, but Megatron loaded step {result_iteration}")
        restored_trained_iteration = not args.backend.finetune
    else:
        if args.backend.exit_on_missing_checkpoint and not has_hf_checkpoint(load_path):
            raise FileNotFoundError(f"No checkpoint found under --load={load_path!r}")
        result_iteration, _ = _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )
        restored_trained_iteration = False

    ModelCompanionSampleConsumptionUtils.clear_for_finetune(ddp_model, args=args.backend)

    return _CheckpointLoadResult(iteration=result_iteration, restored_trained_iteration=restored_trained_iteration)


def save_checkpoint_with_lora(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    *,
    args: TrainerConfig,
    publisher: SnapshotPublisher | None = None,
):
    """Extended save that handles LoRA adapters separately."""

    if is_lora_model(model):
        assert (
            publisher is not None or args.megatron_to_hf_mode == "raw"
        ), "Bridge LoRA checkpoint requires a snapshot publisher"
        save_dir = Path(args.backend.save) / f"iter_{iteration:07d}" / "adapter"
        logger.info(f"Saving LoRA checkpoint to {save_dir}")
        save_lora_checkpoint(
            model,
            args,
            str(save_dir),
            publisher=publisher,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            iteration=iteration,
        )
    else:
        save_checkpoint(iteration, model, optimizer, opt_param_scheduler)


def publish_as_release(save_dir: str) -> None:
    """Rename this run's iteration directory to ``release``, replacing an earlier conversion.

    ``shutil.move`` into an existing directory nests rather than replaces, which would leave the
    previous conversion's weights in place behind a tracker that says the new one is there.
    """
    source_dir = get_checkpoint_name(save_dir, 1, False, return_base_dir=True)
    target_dir = get_checkpoint_name(save_dir, -1, True, return_base_dir=True)
    shutil.rmtree(target_dir, ignore_errors=True)
    shutil.move(source_dir, target_dir)


def _has_linear_attention(ddp_model) -> bool:
    return any(LINEAR_ATTN_LAYOUT_KEY in name for chunk in ddp_model for name, _ in chunk.named_buffers())


def _has_replicated_gdn(ddp_model) -> bool:
    # a model holding the replicated GDN has imported its module; other models skip the plugin's heavy imports
    gdn = sys.modules.get("miles_plugins.models.qwen3_8_next.gdn")
    if gdn is None:
        return False
    return any(isinstance(module, gdn.ReplicatedGDNAttention) for chunk in ddp_model for module in chunk.modules())


def _checkpoint_iteration_dir(load_dir: str) -> Path:
    path = Path(load_dir)
    step_file = path / "latest_checkpointed_iteration.txt"
    if step_file.is_file():
        step = step_file.read_text().strip()
        path = path / (step if step == "release" else f"iter_{int(step):07d}")
    return path


def assert_checkpoint_has_replicated_gdn_layout(load_dir: str) -> None:
    """Reject a torch_dist checkpoint written by the head-sharded GDN (Qwen3.8-Next with
    --qwen38-gdn-head-sharded: group-major q/k/v and conv rows) when this model runs the replicated GDN, which
    holds HF's flat rows under the same names and global shapes, so the load would succeed scrambled."""
    from torch.distributed.checkpoint import FileSystemReader

    path = _checkpoint_iteration_dir(load_dir)
    if not path.is_dir():
        return
    if any(key.endswith(LINEAR_ATTN_LAYOUT_KEY) for key in FileSystemReader(path).read_metadata().state_dict_metadata):
        raise ValueError(
            f"{load_dir} was written by the head-sharded GDN (--qwen38-gdn-head-sharded) and would load scrambled "
            "into the replicated GDN. Load it with --qwen38-gdn-head-sharded, or go through an HF export."
        )


def assert_linear_attn_checkpoint_is_current(load_dir: str) -> None:
    """Reject torch_dist checkpoints written before the shared linear-attention layer (group-major GDN
    q/k/v and conv rows, Kimi-K3 KDA under linear_attn.*). Megatron skips tensors a checkpoint lacks, so
    such a checkpoint would load scrambled or half-initialized instead of failing."""
    from torch.distributed.checkpoint import FileSystemReader

    path = _checkpoint_iteration_dir(load_dir)
    if not path.is_dir():
        return
    if not any(
        key.endswith(LINEAR_ATTN_LAYOUT_KEY) for key in FileSystemReader(path).read_metadata().state_dict_metadata
    ):
        raise ValueError(
            f"{load_dir} was written before the shared linear-attention layer's weight layout and would load "
            "scrambled. Re-convert it from the HuggingFace checkpoint (tools/convert_hf_to_torch_dist.py)."
        )


def is_release_checkpoint(load_path: str | Path | None, ckpt_step: int | None) -> bool:
    """Whether Megatron reads ``load_path`` as a release (converted, untrained) checkpoint."""
    if load_path is None or ckpt_step is not None:
        return False
    path = Path(load_path)
    tracker = path / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        # what Megatron reads, even in a directory that happens to be named release
        return tracker.read_text().strip() == "release"
    return path.name == "release"


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


def _is_v41_vlm_model(ddp_model) -> bool:
    for chunk in unwrap_model(ddp_model):
        if "visual" in chunk._modules:
            return True
        for _, mod in chunk.named_modules():
            if "expert_bias_vl" in mod._buffers:
                return True
    return False


def _local_to_global_dcp_key(chunk, name: str) -> str:
    m = re.match(r"^decoder\.layers\.(\d+)\.(.+)$", name)
    if not m:
        return name
    local_idx = int(m.group(1))
    rest = m.group(2)
    decoder = chunk._modules.get("decoder")
    layers = decoder._modules.get("layers") if decoder is not None else None
    if layers is not None and local_idx < len(layers) and "layer_number" in layers[local_idx].__dict__:
        global_idx = int(layers[local_idx].layer_number) - 1
        return f"decoder.layers.{global_idx}.{rest}"
    return name


def _collect_expected_dcp_storage_specs(chunk) -> tuple[dict[str, tuple[tuple[int, ...], torch.dtype]], str]:
    """Extract expected DCP storage keys + global shapes + dtypes from Megatron `sharded_state_dict()`.

    Closes P1-B2R2-01: uses the real Megatron `ShardedTensor` / `ShardedTensorFactory` storage keys
    (e.g. stacked TE grouped-expert keys `decoder.layers.{g}.mlp.experts.experts.linear_fc1.weight`)
    instead of comparing flat runtime `state_dict()` parameter names (`...linear_fc1.weight0`) against
    `.metadata.state_dict_metadata`.
    """
    specs: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}

    if hasattr(chunk, "sharded_state_dict") and callable(chunk.sharded_state_dict):  # config-access-exempt: optional Megatron module method check
        from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor, ShardedTensorFactory

        def _walk(obj: Any) -> None:
            if isinstance(obj, ShardedTensor):
                if obj.key.endswith("._extra_state") or "._extra_state" in obj.key:
                    return
                if obj.key.startswith("model_companion.") or ".model_companion." in obj.key:
                    return
                specs[obj.key] = (tuple(int(x) for x in obj.global_shape), obj.dtype)
            elif isinstance(obj, ShardedTensorFactory):
                built = obj.build()
                _walk(built)
            elif isinstance(obj, ShardedObject):
                return
            elif isinstance(obj, dict):
                for v in obj.values():
                    _walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    _walk(v)

        _walk(chunk.sharded_state_dict())
        return specs, "sharded_state_dict"

    # Fallback ONLY for minimal test modules without Megatron's `sharded_state_dict()` method.
    for name, tensor in chunk.state_dict().items():
        if name.endswith("._extra_state") or "._extra_state" in name:
            continue
        if name.startswith("model_companion.") or ".model_companion." in name:
            continue
        if not isinstance(tensor, torch.Tensor):
            continue
        dcp_key = _local_to_global_dcp_key(chunk, name)
        specs[dcp_key] = (tuple(int(x) for x in tensor.shape), tensor.dtype)
    return specs, "state_dict_fallback"


def _verify_v41_resume_checkpoint_complete(ddp_model, checkpoint_path: str | Path, hf_checkpoint: str | Path | None) -> None:
    """Fail-closed trained `--resume` check (P1-B2R2-01): verify DCP `.metadata` contains EVERY
    storage key produced by each chunk's real Megatron `sharded_state_dict()` (covering PP/VPP
    global layer offsets, stacked TE grouped-expert keys, `visual.*`, and `expert_bias_vl`),
    including global shape & dtype compatibility, so preloaded Base weights can NEVER survive silently."""
    try:
        from miles.backends.megatron_utils.torch_dist_checkpoint import WrappedStorageReader as _MetaReader
    except Exception:
        from torch.distributed.checkpoint import FileSystemReader as _MetaReader

    ckpt_dir = _checkpoint_iteration_dir(str(checkpoint_path))
    if not (ckpt_dir / ".metadata").is_file():
        raise ValueError(f"Trained V4.1 resume checkpoint missing DCP .metadata: {ckpt_dir}")
    md_map = _MetaReader(str(ckpt_dir)).read_metadata().state_dict_metadata

    missing: list[str] = []
    mismatched: list[str] = []
    for chunk in unwrap_model(ddp_model):
        expected_specs, _ = _collect_expected_dcp_storage_specs(chunk)
        for storage_key, (exp_shape, exp_dtype) in sorted(expected_specs.items()):
            entry = md_map.get(storage_key)
            if entry is None:
                missing.append(storage_key)
                continue
            if hasattr(entry, "size") and hasattr(entry, "properties"):  # config-access-exempt: torch DCP TensorStorageMetadata vs BytesStorageMetadata check
                actual_shape = tuple(int(x) for x in entry.size)
                actual_dtype = entry.properties.dtype
                if actual_shape != exp_shape or actual_dtype != exp_dtype:
                    mismatched.append(
                        f"{storage_key}: ckpt=({actual_shape}, {actual_dtype}) != expected=({exp_shape}, {exp_dtype})"
                    )
    if missing:
        raise ValueError(
            f"Trained V4.1 --resume checkpoint {ckpt_dir} is missing {len(missing)} required local model keys "
            f"(0 missing allowed; refusing to leave Base HF weights in place): {missing[:10]}"
        )
    if mismatched:
        raise ValueError(
            f"Trained V4.1 --resume checkpoint {ckpt_dir} has {len(mismatched)} storage shape/dtype mismatches: "
            f"{mismatched[:10]}"
        )


@contextmanager
def _v41_resume_strict_overwrite_guard(ddp_model):
    """Poison preloaded Base visual & `expert_bias_vl` tensors with NaN immediately before trained `--resume`
    DCP load, and verify 100% finite post-load so preloaded `wire_visual()` Base weights can NEVER survive
    if a loader silently skips any key."""
    guarded: list[tuple[str, torch.Tensor]] = []
    with torch.no_grad():
        for chunk in unwrap_model(ddp_model):
            vis = chunk._modules.get("visual")
            if vis is not None:
                for v_name, t in vis.state_dict().items():
                    if t.is_floating_point():
                        t.fill_(float("nan"))
                        guarded.append((f"visual.{v_name}", t))
            for b_name, buf in chunk.named_buffers():
                if b_name.endswith("expert_bias_vl") and buf.is_floating_point():
                    buf.fill_(float("nan"))
                    guarded.append((b_name, buf))
    yield
    unloaded = [k for k, t in guarded if not torch.isfinite(t.float()).all()]
    if unloaded:
        raise ValueError(
            f"Trained V4.1 --resume left {len(unloaded)} visual/expert_bias_vl tensors unloaded "
            f"(sentinel NaN still present; Base HF fallback forbidden): {unloaded[:10]}"
        )


@contextmanager
def _hide_v41_base_dcp_whitelist(
    ddp_model,
    schema,
    *,
    projected_keys_out: set[str] | None = None,
):
    """Hide ONLY the PP/VPP-projected exact canonical Base-DCP-missing V4.1 keys verified against `schema`.

    Rejects any extra visual keys, any non-canonical `expert_bias_vl` buffer (e.g. `aux.expert_bias_vl`),
    or any shape/dtype mismatch BEFORE hiding anything.
    """
    from miles_plugins.models.deepseek_v4_1.multimodal import project_v41_local_base_missing_targets

    visual_chunks, bias_vl_targets = project_v41_local_base_missing_targets(ddp_model, schema)
    if projected_keys_out is not None:
        for _, matched_vis in visual_chunks:
            for spec, _ in matched_vis.values():
                projected_keys_out.add(spec.megatron_key)
        for _, spec, _ in bias_vl_targets:
            projected_keys_out.add(spec.megatron_key)

    hidden_visual = []
    hidden_bias_vl = []
    for chunk, _ in visual_chunks:
        hidden_visual.append((chunk, chunk._modules.pop("visual")))
    for router, _, _ in bias_vl_targets:
        hidden_bias_vl.append((router, router._buffers.pop("expert_bias_vl")))
    try:
        yield
    finally:
        for chunk, visual in hidden_visual:
            chunk.add_module("visual", visual)
        for router, buf in hidden_bias_vl:
            router._buffers["expert_bias_vl"] = buf


@contextmanager
def _hide_critic_value_head_from_hf_load(ddp_model):
    value_heads = [
        (chunk, name, head)
        for chunk in unwrap_model(ddp_model)
        for name, head in chunk.named_children()
        if isinstance(head, LinearForLastLayer)
    ]
    for chunk, name, _ in value_heads:
        delattr(chunk, name)
    try:
        yield
    finally:
        for chunk, name, head in value_heads:
            setattr(chunk, name, head)


@contextmanager
def _hide_native_lora_adapters_from_hf_load(ddp_model):
    """mbridge maps every parameter to an HF weight, and the base checkpoint has no adapter weights."""
    from miles.backends.megatron_utils.lora.native.modules.linear import NativeLoRAAdapter

    adapters = [
        (parent, name, child)
        for chunk in unwrap_model(ddp_model)
        for parent in list(chunk.modules())
        for name, child in list(parent.named_children())
        if isinstance(child, NativeLoRAAdapter)
    ]
    for parent, name, _ in adapters:
        delattr(parent, name)
    try:
        yield
    finally:
        for parent, name, child in adapters:
            parent.add_module(name, child)


def _load_hf_weights_with_mbridge(ddp_model, args, load_path: str) -> None:
    """Raw-mode HF load through mbridge for models Megatron-Bridge lacks; staging copies bypass the memory saver."""
    from contextlib import nullcontext

    import torch

    import miles_plugins.mbridge  # noqa: F401
    from mbridge import AutoBridge

    if args.offload_train:
        from torch_memory_saver import torch_memory_saver

        bypass = torch_memory_saver.disable()
        # mbridge's state_dict() would re-allocate expert_bias as fp32 inside the bypass,
        # leaving that persistent buffer outside the saver
        for chunk in unwrap_model(ddp_model):
            for module in chunk.modules():
                if isinstance(module, TopKRouter):
                    module._maintain_float32_expert_bias()
    else:
        bypass = nullcontext()
    logger.info(f"Load checkpoint from HuggingFace model into Megatron via mbridge (path={load_path})")
    with (
        ModelCompanionInstallationUtils.hide(ddp_model),
        _hide_critic_value_head_from_hf_load(ddp_model),
        _hide_native_lora_adapters_from_hf_load(ddp_model),
        bypass,
    ):
        bridge = AutoBridge.from_pretrained(load_path, trust_remote_code=True)
        bridge.load_weights(ddp_model, load_path, memory_efficient=True)
    torch.cuda.synchronize()


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    if args.megatron_to_hf_mode != "bridge":
        _load_hf_weights_with_mbridge(ddp_model, args, load_path)
    else:
        logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")

        with megatron_bridge_utils.patch_megatron_model(ddp_model), _hide_critic_value_head_from_hf_load(ddp_model):
            bridge = megatron_bridge_utils.load_auto_bridge(load_path)
            bridge.load_hf_weights(ddp_model)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.backend.fp16 or args.backend.bf16) and optimizer is not None:
        assert not args.backend.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
