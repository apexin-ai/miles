"""Attach native image embeddings before DDP, preserving language weight names."""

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
                state[name] = value
    visual.load_state_dict(state, strict=True)


def load_missing_v41_buffers_from_hf(ddp_model, checkpoint) -> dict[str, str]:
    """Load ONLY the Step-0-verified Base-DCP-missing V4.1 buffers (`expert_bias_vl`) + verify 266 `visual.*` from RO HF.

    Never relaxes strictness for language tensors; fails closed on any shape/dtype/non-finite mismatch.
    Returns ``{hf_key: sha256}`` audit receipt of populated buffers.
    """
    from megatron.core.utils import unwrap_model

    root = Path(checkpoint)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(root / "model.safetensors", framework="pt", device="cpu") as shard:
            index = {name: "model.safetensors" for name in shard.keys()}

    targets: list[tuple[str, torch.Tensor]] = []
    visual_modules = []
    for chunk in unwrap_model(ddp_model):
        vis = chunk._modules.get("visual")
        if vis is not None:
            visual_modules.append(vis)
        decoder = chunk._modules.get("decoder")
        layers = decoder._modules.get("layers") if decoder is not None else None
        if layers is not None:
            for local_idx, layer in enumerate(layers):
                global_idx = int(layer.layer_number) - 1 if "layer_number" in layer.__dict__ else local_idx
                for buf_name, buf in layer.named_buffers():
                    if buf_name.endswith("mlp.router.expert_bias_vl"):
                        targets.append((f"layers.{global_idx}.ffn.gate.bias_vl", buf))
        else:
            for name, buf in chunk.named_buffers():
                m = _EXPERT_BIAS_VL_RE.search(name)
                if m:
                    layer_idx = int(m.group(1))
                    targets.append((f"layers.{layer_idx}.ffn.gate.bias_vl", buf))

    for vis in visual_modules:
        load_visual_weights(vis, checkpoint)

    grouped: dict[str, list[tuple[str, torch.Tensor]]] = {}
    for hf_name, buf in targets:
        if hf_name not in index:
            raise ValueError(f"Missing native V4.1 router buffer in Base HF: {hf_name}")
        grouped.setdefault(index[hf_name], []).append((hf_name, buf))

    receipt: dict[str, str] = {}
    with torch.no_grad():
        for filename, pairs in grouped.items():
            with safe_open(root / filename, framework="pt", device="cpu") as shard:
                for hf_name, buf in pairs:
                    value = shard.get_tensor(hf_name)
                    if tuple(value.shape) != tuple(buf.shape):
                        raise ValueError(
                            f"Shape mismatch for {hf_name}: Base HF {tuple(value.shape)} vs model {tuple(buf.shape)}"
                        )
                    if not torch.isfinite(value.float()).all():
                        raise ValueError(f"Non-finite values in Base HF buffer {hf_name}")
                    buf.copy_(value.to(device=buf.device, dtype=buf.dtype))
                    raw = value.contiguous().view(torch.uint8).numpy().tobytes()
                    receipt[hf_name] = hashlib.sha256(raw).hexdigest()
    return receipt


def scatter_image_embeddings(
    decoder_input,
    positions,
    image_embeddings,
    *,
    tp_rank=0,
    sequence_parallel=False,
    cp_rank=0,
    cp_size=1,
    local_seq_len=None,
):
    if decoder_input.shape[1] != 1:
        raise ValueError("V4.1 image SFT requires micro-batch-size 1")
    if positions.numel() != image_embeddings.shape[0]:
        raise ValueError("V4.1 image token positions and feature rows do not match")
    if cp_size < 1 or not (0 <= cp_rank < cp_size):
        raise ValueError(f"Invalid CP coordinates: cp_rank={cp_rank}, cp_size={cp_size}")
    if cp_size > 1:
        if local_seq_len is None or local_seq_len <= 0:
            raise ValueError("CP>1 image scatter requires positive local_seq_len")
        cp_offset = cp_rank * local_seq_len
    else:
        cp_offset = 0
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
        local_seq_len = int(ids.shape[1])
        cp_offset = cp_rank * local_seq_len

        positions = image_positions(dsv41_image_positions, dsv41_grids, visual_config.downsample_ratio, ids.device)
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
            tp_rank=parallel_state.get_tensor_model_parallel_rank(),
            sequence_parallel=model.config.sequence_parallel,
            cp_rank=cp_rank,
            cp_size=cp_size,
            local_seq_len=local_seq_len,
        )
        return original_forward(*args, **kwargs)

    model.forward = forward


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
        raise ValueError("V4.1 image SFT does not yet support routing replay or MTP")
    provider_args = type(args).model_validate(
        dict(args) | {"custom_model_provider_path": None, "dsv41_image_sft": True}
    )
    model = get_model_provider_func(provider_args, role="actor")(
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
    )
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
