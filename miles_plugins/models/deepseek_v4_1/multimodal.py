"""Attach native image embeddings before DDP, preserving language weight names."""

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

from miles_plugins.models.deepseek_v4_1.image_processing import span_length
from miles_plugins.models.deepseek_v4_1.vision import DeepSeekV41Visual, VisionConfig
from miles_plugins.models.deepseek_v4_1.weights import decode_weight

VISION_DATA_MODES = ("image", "text", "mixed")
_EXPERT_BIAS_VL_RE = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\.mlp\.router\.expert_bias_vl$")
VISION_NORM_F32_RE = re.compile(r"^vision\.(?:blocks\.\d+\.norm[12]|norm)\.weight$")


@dataclass(frozen=True)
class V41BaseMissingKeySpec:
    megatron_key: str
    hf_key: str
    shape: tuple[int, ...]
    source_dtype: torch.dtype
    allowed_target_dtypes: tuple[torch.dtype, ...]
    kind: str  # "visual" | "expert_bias_vl"


@dataclass(frozen=True)
class V41BaseMissingSchema:
    num_layers: int
    num_experts: int
    hidden_size: int
    visual_specs: dict[str, V41BaseMissingKeySpec]      # keyed by visual sub-name (e.g. "vision.norm.weight")
    bias_vl_specs: dict[int, V41BaseMissingKeySpec]     # keyed by global 0-based layer index

    @property
    def all_megatron_keys(self) -> set[str]:
        return {s.megatron_key for s in self.visual_specs.values()} | {
            s.megatron_key for s in self.bias_vl_specs.values()
        }


def build_v41_base_missing_schema(
    hf_checkpoint: str | Path,
    *,
    hidden_size: int = 5120,
    num_layers: int = 40,
    num_experts: int = 384,
) -> V41BaseMissingSchema:
    """Derive the exact canonical Base-DCP-missing schema bound to Base HF `config.json` and `DeepSeekV41Visual`."""
    root = Path(hf_checkpoint)
    cfg_path = root / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"Base HF checkpoint missing config.json: {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "deepseek_v41":
        raise ValueError(f"Expected Base HF model_type='deepseek_v41', got {cfg.get('model_type')!r}")
    if not cfg.get("vision_config"):
        raise ValueError(f"Base HF config.json missing vision_config: {cfg_path}")

    vis_cfg = VisionConfig.from_dict(cfg["vision_config"])
    with torch.device("meta"):
        vis_meta = DeepSeekV41Visual(vis_cfg, hidden_size).bfloat16()

    visual_specs: dict[str, V41BaseMissingKeySpec] = {}
    for v_name, tensor in vis_meta.state_dict().items():
        if VISION_NORM_F32_RE.fullmatch(v_name):
            allowed_targets = (torch.bfloat16, torch.float32)
        else:
            allowed_targets = (torch.bfloat16,)
        visual_specs[v_name] = V41BaseMissingKeySpec(
            megatron_key=f"visual.{v_name}",
            hf_key=v_name,
            shape=tuple(tensor.shape),
            source_dtype=torch.bfloat16,
            allowed_target_dtypes=allowed_targets,
            kind="visual",
        )

    bias_vl_specs: dict[int, V41BaseMissingKeySpec] = {}
    for layer_idx in range(num_layers):
        bias_vl_specs[layer_idx] = V41BaseMissingKeySpec(
            megatron_key=f"decoder.layers.{layer_idx}.mlp.router.expert_bias_vl",
            hf_key=f"layers.{layer_idx}.ffn.gate.bias_vl",
            shape=(num_experts,),
            source_dtype=torch.float32,
            allowed_target_dtypes=(torch.float32,),
            kind="expert_bias_vl",
        )

    return V41BaseMissingSchema(
        num_layers=num_layers,
        num_experts=num_experts,
        hidden_size=hidden_size,
        visual_specs=visual_specs,
        bias_vl_specs=bias_vl_specs,
    )


def project_v41_local_base_missing_targets(
    ddp_model,
    schema: V41BaseMissingSchema,
) -> tuple[list[tuple[torch.nn.Module, dict[str, tuple[V41BaseMissingKeySpec, torch.Tensor]]]], list[tuple[torch.nn.Module, V41BaseMissingKeySpec, torch.Tensor]]]:
    """Project canonical Base-missing allowlist strictly to this PP/VPP rank's local model keys.

    Fail-closed on ANY extra/unexpected visual key, ANY non-canonical `expert_bias_vl` buffer
    (e.g. `aux.expert_bias_vl`), ANY missing expected key on this PP stage, or ANY shape/dtype mismatch.
    """
    from megatron.core.utils import unwrap_model

    visual_chunks: list[tuple[torch.nn.Module, dict[str, tuple[V41BaseMissingKeySpec, torch.Tensor]]]] = []
    bias_vl_targets: list[tuple[torch.nn.Module, V41BaseMissingKeySpec, torch.Tensor]] = []
    verified_router_ids: set[int] = set()

    for chunk in unwrap_model(ddp_model):
        is_pre_process = bool(chunk.pre_process) if "pre_process" in chunk.__dict__ else ("visual" in chunk._modules)
        vis = chunk._modules.get("visual")
        if is_pre_process and vis is None:
            raise ValueError("PP pre_process stage is missing required 'visual' module")
        if not is_pre_process and vis is not None:
            raise ValueError("Non-pre_process PP stage must not carry 'visual' module")
        if vis is not None:
            vis_sd = vis.state_dict()
            actual_names = set(vis_sd.keys())
            expected_names = set(schema.visual_specs.keys())
            extra_vis = sorted(actual_names - expected_names)
            missing_vis = sorted(expected_names - actual_names)
            if extra_vis or missing_vis:
                raise ValueError(
                    f"Visual module schema mismatch on PP stage: extra={extra_vis[:5]}, missing={missing_vis[:5]}"
                )
            matched_vis: dict[str, tuple[V41BaseMissingKeySpec, torch.Tensor]] = {}
            for v_name in sorted(expected_names):
                spec = schema.visual_specs[v_name]
                t = vis_sd[v_name]
                if tuple(t.shape) != spec.shape:
                    raise ValueError(f"Visual shape mismatch on visual.{v_name}: {tuple(t.shape)} != {spec.shape}")
                if t.dtype not in spec.allowed_target_dtypes:
                    raise ValueError(
                        f"Visual target dtype mismatch on visual.{v_name}: {t.dtype} not in {spec.allowed_target_dtypes}"
                    )
                matched_vis[v_name] = (spec, t)
            visual_chunks.append((chunk, matched_vis))

        decoder = chunk._modules.get("decoder")
        layers = decoder._modules.get("layers") if decoder is not None else None
        if layers is not None:
            for local_idx, layer in enumerate(layers):
                global_idx = int(layer.layer_number) - 1 if "layer_number" in layer.__dict__ else local_idx
                if global_idx not in schema.bias_vl_specs:
                    raise ValueError(
                        f"Decoder layer index {global_idx} out of canonical schema range [0, {schema.num_layers})"
                    )
                mlp = layer._modules.get("mlp")
                router = mlp._modules.get("router") if mlp is not None else None
                if router is None or "expert_bias_vl" not in router._buffers:
                    raise ValueError(
                        f"Canonical router buffer missing on layer {global_idx}: "
                        f"decoder.layers.{global_idx}.mlp.router.expert_bias_vl"
                    )
                buf = router._buffers["expert_bias_vl"]
                spec = schema.bias_vl_specs[global_idx]
                if tuple(buf.shape) != spec.shape:
                    raise ValueError(f"Shape mismatch on {spec.megatron_key}: {tuple(buf.shape)} != {spec.shape}")
                if buf.dtype not in spec.allowed_target_dtypes:
                    raise ValueError(
                        f"Target dtype mismatch on {spec.megatron_key}: {buf.dtype} not in {spec.allowed_target_dtypes}"
                    )
                verified_router_ids.add(id(router))
                bias_vl_targets.append((router, spec, buf))

        # Fail closed if ANY non-canonical module anywhere in chunk carries a buffer/param named expert_bias_vl!
        for mod_name, module in chunk.named_modules():
            has_bias_vl = ("expert_bias_vl" in module._buffers) or ("expert_bias_vl" in module._parameters)
            if has_bias_vl and id(module) not in verified_router_ids:
                raise ValueError(
                    f"Non-allowlisted expert_bias_vl found at module {mod_name!r}; refusing to hide or skip"
                )

    return visual_chunks, bias_vl_targets


class _ZeroGradsFor(torch.autograd.Function):
    """Passes hidden through unchanged; backward emits exact zero gradients for each visual parameter."""

    @staticmethod
    def forward(ctx, output, *parameters):
        ctx.shapes = [(p.shape, p.dtype, p.device) for p in parameters]
        return output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        zeros = (torch.zeros((), dtype=dtype, device=device).expand(shape) for shape, dtype, device in ctx.shapes)
        return (grad_output, *zeros)


def _zero_grads_in_tower_backward_order(hidden, parameters):
    """Return ``hidden`` unchanged; backward reports exact zero grads for every parameter in reverse order."""
    for parameter in parameters:
        hidden = _ZeroGradsFor.apply(hidden, parameter)
    return hidden


def load_visual_weights(visual, checkpoint):
    root = Path(checkpoint)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as shard:
            index = {name: "model.safetensors" for name in shard.keys()}
    state = {}
    grouped = {}
    for name in visual.state_dict():
        if name not in index:
            raise ValueError(f"Missing native V4.1 visual tensor: {name}")
        grouped.setdefault(index[name], []).append(name)
    for filename, names in grouped.items():
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            for name in names:
                value = shard.get_tensor(name)
                scale_name = name.removesuffix(".weight") + ".scale"
                if value.dtype not in (torch.bfloat16, torch.float32, torch.float16):
                    if scale_name not in index:
                        raise ValueError(f"Missing V4.1 visual quantization scale: {name}")
                    with safe_open(root / index[scale_name], framework="pt", device="cpu") as scales:
                        value = decode_weight(value, scales.get_tensor(scale_name), name=name)
                if not torch.isfinite(value.float()).all():
                    raise ValueError(f"Non-finite values in Base HF visual tensor: {name}")
                state[name] = value
    visual.load_state_dict(state, strict=True)


def _tensor_bytes_sha256(tensor: torch.Tensor) -> str:
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def load_missing_v41_buffers_from_hf(
    ddp_model,
    checkpoint,
    *,
    schema: V41BaseMissingSchema | None = None,
    expected_local_keys: set[str] | None = None,
    hidden_size: int = 5120,
    num_layers: int = 40,
    num_experts: int = 384,
) -> dict[str, str]:
    """Fail-closed backfill of PP/VPP-projected Base-DCP-missing V4.1 keys (`visual.*` + `expert_bias_vl`).

    Enforces:
      - Exact schema-projected local target set (empty allowed ONLY when this PP stage truly owns
        neither `pre_process` visual nor any decoder layers).
      - Exact source dtype validation (Base F32 for `expert_bias_vl`; Base BF16 for `visual.*` with
        ONLY the 65 `VisionRMSNorm` keys allowed to widen `BF16 -> F32` when target is F32).
      - 100% finite check on both source and post-write target tensors, exact write verification, and
        returns `{megatron_key: post_write_target_sha256}` audit receipt.
    """
    if schema is None:
        schema = build_v41_base_missing_schema(
            checkpoint,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_experts=num_experts,
        )

    visual_chunks, bias_vl_targets = project_v41_local_base_missing_targets(ddp_model, schema)

    all_targets: list[tuple[V41BaseMissingKeySpec, torch.Tensor]] = []
    for _, matched_vis in visual_chunks:
        for v_name in sorted(matched_vis):
            all_targets.append(matched_vis[v_name])
    for _, spec, buf in bias_vl_targets:
        all_targets.append((spec, buf))

    actual_local_keys = {spec.megatron_key for spec, _ in all_targets}
    if expected_local_keys is not None and actual_local_keys != expected_local_keys:
        missing_exp = sorted(expected_local_keys - actual_local_keys)
        extra_exp = sorted(actual_local_keys - expected_local_keys)
        raise ValueError(
            f"Projected local backfill target set mismatch: missing={missing_exp[:5]}, extra={extra_exp[:5]}"
        )
    if not all_targets:
        # Empty target set is ONLY allowed if schema/PP projection genuinely has 0 visual & 0 decoder layers
        return {}

    root = Path(checkpoint)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as shard:
            index = {name: "model.safetensors" for name in shard.keys()}

    grouped: dict[str, list[tuple[V41BaseMissingKeySpec, torch.Tensor]]] = {}
    for spec, target in all_targets:
        if spec.hf_key not in index:
            raise ValueError(f"Missing native V4.1 tensor in Base HF: {spec.hf_key} (for {spec.megatron_key})")
        grouped.setdefault(index[spec.hf_key], []).append((spec, target))

    receipt: dict[str, str] = {}
    with torch.no_grad():
        for filename, pairs in grouped.items():
            with safe_open(root / filename, framework="pt", device="cpu") as shard:
                for spec, target in pairs:
                    value = shard.get_tensor(spec.hf_key)
                    if tuple(value.shape) != spec.shape or tuple(target.shape) != spec.shape:
                        raise ValueError(
                            f"Shape mismatch for {spec.megatron_key} ({spec.hf_key}): "
                            f"source={tuple(value.shape)}, target={tuple(target.shape)}, expected={spec.shape}"
                        )
                    if value.dtype != spec.source_dtype:
                        raise ValueError(
                            f"Source dtype mismatch for {spec.megatron_key} ({spec.hf_key}): "
                            f"Base HF has {value.dtype}, expected strict {spec.source_dtype}"
                        )
                    if target.dtype not in spec.allowed_target_dtypes:
                        raise ValueError(
                            f"Target dtype mismatch for {spec.megatron_key}: "
                            f"model has {target.dtype}, allowed={spec.allowed_target_dtypes}"
                        )
                    if not torch.isfinite(value.float()).all():
                        raise ValueError(f"Non-finite values in Base HF source tensor: {spec.hf_key}")
                    expected_written = value.to(dtype=target.dtype)
                    target.copy_(expected_written.to(device=target.device))
                    written_cpu = target.detach().cpu()
                    if not torch.isfinite(written_cpu.float()).all():
                        raise ValueError(f"Non-finite values after write into target tensor: {spec.megatron_key}")
                    if not torch.equal(written_cpu, expected_written):
                        raise ValueError(f"Post-write value verification failed for {spec.megatron_key}")
                    receipt[spec.megatron_key] = _tensor_bytes_sha256(written_cpu)

    if set(receipt.keys()) != actual_local_keys:
        raise ValueError(
            f"Incomplete backfill receipt: got {len(receipt)} keys, expected {len(actual_local_keys)}"
        )
    return receipt


def scatter_image_embeddings(
    decoder_input,
    positions,
    image_embeddings,
    *,
    tp_rank=0,
    tp_size=None,
    sequence_parallel=False,
    cp_rank=0,
    cp_size=1,
    local_seq_len=None,
):
    if decoder_input.shape[1] != 1:
        raise ValueError("V4.1 image SFT requires micro-batch-size 1")
    if positions.numel() != image_embeddings.shape[0]:
        raise ValueError("V4.1 image token positions and feature rows do not match")
    if positions.numel() == 0:
        raise ValueError("Empty V4.1 image positions")
    if cp_size < 1 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP coordinates: cp_rank={cp_rank}, cp_size={cp_size}")
    if tp_rank < 0 or (tp_size is not None and (tp_size < 1 or tp_rank >= tp_size)):
        raise ValueError(f"Invalid TP coordinates: tp_rank={tp_rank}, tp_size={tp_size}")

    if cp_size > 1:
        if local_seq_len is None or local_seq_len <= 0:
            raise ValueError("CP>1 image scatter requires positive local_seq_len")
        global_seq_len = int(local_seq_len) * int(cp_size)
        cp_offset = cp_rank * local_seq_len
    else:
        if local_seq_len is not None:
            global_seq_len = int(local_seq_len)
        elif sequence_parallel and tp_size is not None and tp_size > 1:
            global_seq_len = int(decoder_input.shape[0]) * int(tp_size)
        elif sequence_parallel:
            global_seq_len = None
        else:
            global_seq_len = int(decoder_input.shape[0])
        cp_offset = 0

    # P1-B2-04: Validate ALL global image positions against [0, global_seq_len) BEFORE CP/SP slicing!
    if bool((positions < 0).any()):
        raise ValueError("Image span contains negative token positions")
    if global_seq_len is not None and bool((positions >= global_seq_len).any()):
        raise ValueError(
            f"Image span lies outside the global sequence [0, {global_seq_len}): "
            f"min={int(positions.min())}, max={int(positions.max())}"
        )

    local_positions = positions.to(decoder_input.device) - cp_offset
    if sequence_parallel:
        local_positions = local_positions - tp_rank * decoder_input.shape[0]
    selected = (local_positions >= 0) & (local_positions < decoder_input.shape[0])
    if not sequence_parallel and cp_size == 1 and not selected.all():
        raise ValueError("Image span lies outside the input sequence")
    output = decoder_input.clone()
    if selected.any():
        output[local_positions[selected], 0] = image_embeddings[selected].to(output.dtype)
    # Every TP/CP replica must fire its visual DDP hooks uniformly, even on slices with no image tokens.
    return output + image_embeddings.sum().to(output.dtype) * 0


def image_positions(starts, grids, ratio, device):
    if len(starts) != len(grids):
        raise ValueError("Each image needs a matching span start and patch grid")
    if bool((starts < 0).any()):
        raise ValueError("V4.1 image span start must be non-negative")
    positions = [
        torch.arange(start, start + span_length(h, w, ratio), device=device)
        for start, (h, w) in zip(starts.tolist(), grids.tolist(), strict=True)
    ]
    if not positions:
        raise ValueError("Empty V4.1 image batch")
    positions = torch.cat(positions)
    if positions.unique().numel() != positions.numel():
        raise ValueError("V4.1 image spans overlap")
    return positions


def wire_visual(
    model,
    checkpoint,
    *,
    scope,
    recompute=False,
    outer_checkpoint=False,
    freeze_language=False,
    data="image",
):
    if data not in VISION_DATA_MODES:
        raise ValueError(f"Unknown V4.1 visual data mode: {data}")
    if data == "text" and scope != "none":
        raise ValueError("Text-only V4.1 SFT requires frozen visual tower (--dsv41-vision-trainable none)")
    # Hard top-k indexers have no task-loss backward in the native plugin.
    # Exclude them from Adam instead of letting weight decay mimic learning.
    for name, parameter in model.named_parameters():
        if ".core_attention.indexer." in name:
            parameter.requires_grad_(False)
        elif name.endswith(".router.weight") and not freeze_language and not parameter.requires_grad:
            raise ValueError("Joint V4.1 SFT must not inherit the text recipe's frozen router gates")
    if freeze_language:
        if scope == "none":
            raise ValueError("Vision-only SFT requires trainable visual parameters")
        model.requires_grad_(False)
    original_forward = model.forward
    visual_config = None
    if model.pre_process:
        config = json.loads((Path(checkpoint) / "config.json").read_text())
        visual_config = VisionConfig.from_dict(config["vision_config"])
        with torch.device(model.embedding.word_embeddings.weight.device):
            visual = DeepSeekV41Visual(
                visual_config,
                model.config.hidden_size,
                recompute=recompute,
                outer_checkpoint=outer_checkpoint,
            )
        visual.to(dtype=model.config.params_dtype)
        load_visual_weights(visual, checkpoint)
        visual.set_trainable_scope(scope, sequence_parallel=model.config.sequence_parallel)
        # Include frozen visual weights too: native saves must be self-consistent.
        model.add_module("visual", visual)

    def forward(*args, dsv41_patches=None, dsv41_grids=None, dsv41_image_positions=None, **kwargs):
        if not model.pre_process:
            return original_forward(*args, **kwargs)
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.shape[0] != 1:
            raise ValueError("V4.1 image SFT expects [1, sequence] token IDs")
        local_placeholder_positions = (ids[0] == model.config.v41_image_token_id).nonzero().flatten()
        has_media_inputs = (
            dsv41_patches is not None or dsv41_grids is not None or dsv41_image_positions is not None
        )
        if data == "text" and (local_placeholder_positions.numel() > 0 or has_media_inputs):
            raise ValueError("Image tokens or inputs reached a V4.1 model configured with --dsv41-vision-data text")
        if dsv41_patches is None:
            if local_placeholder_positions.numel() or dsv41_grids is not None or dsv41_image_positions is not None:
                raise ValueError("V4.1 image placeholders require image patches, grids and starts")
            if data == "image":
                raise ValueError("Image-only V4.1 SFT (--dsv41-vision-data image) requires images in every micro-batch")
            if scope != "none" and torch.is_grad_enabled():
                if kwargs.get("decoder_input") is not None:
                    raise ValueError("Mixed V4.1 text micro-batch expects no precomputed decoder_input")
                trainable = [p for p in model.visual.parameters() if p.requires_grad]
                decoder = model.embedding(input_ids=ids, position_ids=kwargs.get("position_ids"))
                kwargs["decoder_input"] = _zero_grads_in_tower_backward_order(decoder, trainable)
            return original_forward(*args, **kwargs)
        if dsv41_grids is None or dsv41_image_positions is None or kwargs.get("decoder_input") is not None:
            raise ValueError("V4.1 image SFT needs complete image metadata and no precomputed decoder input")

        from megatron.core import parallel_state

        cp_size = parallel_state.get_context_parallel_world_size()
        cp_rank = parallel_state.get_context_parallel_rank() if cp_size > 1 else 0
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        tp_size = (
            parallel_state.get_tensor_model_parallel_world_size()
            if hasattr(parallel_state, "get_tensor_model_parallel_world_size")  # config-access-exempt: Megatron parallel_state
            else 1
        )
        local_seq_len = int(ids.shape[1])
        global_seq_len = local_seq_len * cp_size
        cp_offset = cp_rank * local_seq_len

        # P1-B2-04: Validate full global span [0, global_seq_len) BEFORE filtering to local CP slice!
        positions = image_positions(dsv41_image_positions, dsv41_grids, visual_config.downsample_ratio, ids.device)
        if bool((positions < 0).any()) or bool((positions >= global_seq_len).any()):
            raise ValueError(
                f"Expanded V4.1 image spans lie outside global sequence [0, {global_seq_len}): "
                f"min={int(positions.min())}, max={int(positions.max())}"
            )
        in_cp = (positions >= cp_offset) & (positions < cp_offset + local_seq_len)
        expected_local = positions[in_cp] - cp_offset
        if not torch.equal(expected_local, local_placeholder_positions):
            raise ValueError("Expanded V4.1 image spans do not match local CP input token positions")

        decoder = model.embedding(input_ids=ids, position_ids=kwargs.get("position_ids"))
        with torch.set_grad_enabled(torch.is_grad_enabled() and scope != "none"):
            embeds = model.visual(
                dsv41_patches.to(device=decoder.device, dtype=model.config.params_dtype), dsv41_grids
            )

        kwargs["decoder_input"] = scatter_image_embeddings(
            decoder,
            positions,
            embeds,
            tp_rank=tp_rank,
            tp_size=tp_size,
            sequence_parallel=model.config.sequence_parallel,
            cp_rank=cp_rank,
            cp_size=cp_size,
            local_seq_len=local_seq_len,
        )
        return original_forward(*args, **kwargs)

    model.forward = forward
    return model


def deepseek_v41_vlm_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    from miles.backends.megatron_utils.model_provider import get_model_provider_func

    if args.qkv_format != "bshd" or args.micro_batch_size != 1:
        raise ValueError("V4.1 SFT requires BSHD and micro-batch-size 1 (multi-conversation THD packing is forbidden)")
    if args.context_parallel_size > 1:
        if not args.allgather_cp:
            raise ValueError("V4.1 SFT with CP>1 requires --allgather-cp (zigzag CP is unsupported)")
        if args.dsv41_vision_trainable != "none" and not args.calculate_per_token_loss:
            raise ValueError(
                "Trainable V4.1 visual SFT with CP>1 requires --calculate-per-token-loss for exact CP gradient sums"
            )
    if not args.sequence_parallel and args.tensor_model_parallel_size > 1:
        raise ValueError("Replicated V4.1 visual gradients require sequence parallelism at TP>1")
    if args.use_rollout_routing_replay or args.enable_mtp_training:
        raise ValueError("V4.1 image SFT does not support routing replay or MTP training")
    if not args.hf_checkpoint:
        raise ValueError("V4.1 image SFT requires --hf-checkpoint for native vision weights")
    provider_args = type(args).model_validate(
        dict(args) | {"custom_model_provider_path": None, "dsv41_image_sft": True}
    )
    model = get_model_provider_func(provider_args, role="actor")(
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
    )
    config = json.loads((Path(args.hf_checkpoint) / "config.json").read_text())
    model.config.v41_image_token_id = config["image_token_id"]
    wire_visual(
        model,
        args.hf_checkpoint,
        scope=args.dsv41_vision_trainable,
        recompute=args.dsv41_vision_recompute,
        outer_checkpoint=args.dsv41_vision_outer_checkpoint,
        freeze_language=args.dsv41_freeze_language,
        data=args.dsv41_vision_data,
    )
    from miles_plugins.models.deepseek_v4_1.audit import record_inventory

    record_inventory(model)
    return model
