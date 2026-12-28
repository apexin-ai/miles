"""Attach Qwen's complete native ViT before Megatron DDP/optimizer construction."""

import json
from copy import copy
from pathlib import Path

import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from miles_plugins.models.qwen3_8_next.ops.cp import cp_enabled, gather_sequence_no_grad, local_rows
from miles_plugins.models.qwen3_8_next.vision_host_lengths import install_host_cu_seqlens
from miles_plugins.models.qwen3_8_next.vision_inputs import (
    image_span_starts,
    packed_rope_positions,
    scatter_image_embeddings,
)
from miles_plugins.models.qwen3_8_next.vision_mtp import MTPImageEmbedding, mask_image_targets, validate_vision_mtp

# What the training data holds: "image" = every microbatch has images; "text" = none does (the tower is held but
# frozen and never run); "mixed" = a microbatch (one row, or several rows packed by THD) may have either.
_VISION_FA2_PROBE_CACHE: dict[tuple[str, int, str], bool] = {}


def _probe_vision_flash_attn(params_dtype: torch.dtype, device: torch.device, head_dim: int = 72) -> bool:
    """Verify flash_attn varlen kernel executes on current arch (e.g. sm_103a) with head_dim=72 & matches SDPA."""
    key = (str(params_dtype), int(head_dim), str(device))
    if key in _VISION_FA2_PROBE_CACHE:
        return _VISION_FA2_PROBE_CACHE[key]
    try:
        import torch.nn.functional as F
        from flash_attn import flash_attn_varlen_func

        with torch.no_grad():
            g = torch.Generator(device="cpu").manual_seed(0)
            q = torch.randn((4, 2, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=params_dtype)
            k = torch.randn((4, 2, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=params_dtype)
            v = torch.randn((4, 2, head_dim), generator=g, dtype=torch.float32).to(device=device, dtype=params_dtype)
            cu = torch.tensor([0, 4], dtype=torch.int32, device=device)
            out_fa = flash_attn_varlen_func(q, k, v, cu, cu, 4, 4, causal=False)
            out_ref = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            ).squeeze(0).transpose(0, 1)
            max_diff = float((out_fa.float() - out_ref.float()).abs().max().item())
            ok = bool(torch.isfinite(out_fa).all().item()) and max_diff <= 2.5e-2
            if not ok:
                logger.warning(
                    "[W2-HOT-04] ViT flash_attention_2 probe failed parity (head_dim=%d max_diff=%.4e); falling back to sdpa",
                    head_dim,
                    max_diff,
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[W2-HOT-04] ViT flash_attention_2 runtime probe failed on %s (head_dim=%d): %s; falling back to sdpa",
            device,
            head_dim,
            exc,
        )
        ok = False
    _VISION_FA2_PROBE_CACHE[key] = ok
    return ok


def _select_vision_attn_impl(
    params_dtype: torch.dtype,
    *,
    device: torch.device | None = None,
    head_dim: int = 72,
) -> str:
    """W2-HOT-04: Use packed flash_attention_2 varlen kernel for Qwen3-VL ViT when available and verified.

    Avoids Qwen3VLVisionAttention's per-image SDPA Python loop (4,077 calls / ~2.1s CPU wall time per step).
    On CUDA devices, runs a one-time head_dim=72 self-probe (checking arch support & BF16/FP16 parity vs SDPA)
    and falls back cleanly to ``sdpa`` if the probe fails or ``MILES_VISION_FLASH_ATTN=0``.
    """
    import importlib.util
    import os

    if os.environ.get("MILES_VISION_FLASH_ATTN", "1") != "1":
        return "sdpa"
    if params_dtype not in (torch.bfloat16, torch.float16):
        return "sdpa"
    if importlib.util.find_spec("flash_attn") is None:
        return "sdpa"
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        if not _probe_vision_flash_attn(params_dtype, device, head_dim=head_dim):
            return "sdpa"
    return "flash_attention_2"


VISION_DATA_MODES = ("image", "text", "mixed")


class _ZeroGradsFor(torch.autograd.Function):
    """Passes the input through unchanged; its backward gives each parameter an exact zero gradient.

    With --overlap-grad-reduce, Megatron DDP reduces a bucket only after every parameter in it reported a gradient in
    the last microbatch of the step. A trainable tower skipped on a text microbatch would never report.

    The result is not a view of the input (Megatron refuses views of tensors it frees, e.g. deallocate_output_tensor).
    """

    @staticmethod
    def forward(ctx, output, *parameters):
        ctx.shapes = [(p.shape, p.dtype, p.device) for p in parameters]
        return output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        zeros = (torch.zeros((), dtype=dtype, device=device).expand(shape) for shape, dtype, device in ctx.shapes)
        return (grad_output, *zeros)


def _zero_grads_in_tower_backward_order(hidden, parameters):
    """``hidden`` unchanged; its backward reports a zero gradient for each parameter, last parameter first.

    One autograd node per parameter, chained in registration order: autograd runs a node's gradient accumulation
    (sequence number "max") before the chain's earlier node, so the reports come in reverse registration order, the
    order of Megatron DDP's buckets. The order within the tower is not load-bearing: with --overlap-grad-reduce every
    bucket group holding a vision parameter is reduced at finish_grad_sync, in a fixed order
    (vision_grad_sync.defer_vision_bucket_groups); an image microbatch's tower backward reports in its own order.
    """
    for parameter in parameters:
        hidden = _ZeroGradsFor.apply(hidden, parameter)
    return hidden


def set_visual_scope(visual, scope, *, sequence_parallel=False):
    if scope not in ("none", "projector", "full"):
        raise ValueError(f"Unknown Qwen visual scope: {scope}")
    for name, parameter in visual.named_parameters():
        parameter.requires_grad_(scope == "full" or (scope == "projector" and name.startswith("merger.")))
        parameter.sequence_parallel = sequence_parallel


def wire_visual(model, hf_config, *, scope, recompute, freeze_language, data="image", enable_mtp_training=False):
    if data not in VISION_DATA_MODES:
        raise ValueError(f"Unknown Qwen vision data mode: {data}")
    if data == "text" and scope != "none":
        # A tower that is never run but still in the optimizer gets zero grads, and AdamW weight decay shrinks it.
        raise ValueError("Text-only data needs a frozen vision tower: run with --qwen38-vision-trainable none")
    if freeze_language:
        if scope == "none":
            raise ValueError("Freezing language and vision would leave no trainable parameters")
        model.requires_grad_(False)
    else:
        # QSA selects discrete indices under no_grad; weight decay must not masquerade as learning.
        for name, parameter in model.named_parameters():
            if ".self_attention.indexer." in name:
                parameter.requires_grad_(False)
    if hf_config["vision_config"].get("deepstack_visual_indexes"):
        raise ValueError("This Qwen3.8-Next integration does not implement deepstack injection")
    if model.pre_process:
        vision_config = Qwen3VLVisionConfig(**hf_config["vision_config"])
        _v_head_dim = getattr(vision_config, "hidden_size", 1152) // max(1, getattr(vision_config, "num_heads", 16))
        vision_config._attn_implementation = _select_vision_attn_impl(
            model.config.params_dtype,
            device=model.embedding.word_embeddings.weight.device,
            head_dim=_v_head_dim,
        )
        with torch.device(model.embedding.word_embeddings.weight.device):
            visual = Qwen3VLVisionModel(vision_config).to(dtype=model.config.params_dtype)
        set_visual_scope(visual, scope, sequence_parallel=model.config.sequence_parallel)
        if recompute and scope == "full":
            visual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        install_host_cu_seqlens(visual)  # sdpa splits per image on host lengths: one sync per tower forward
        # The existing Qwen38NextBridge maps this exact prefix, including every frozen tensor.
        model.add_module("vision_model", visual)
    original_forward = model.forward

    def forward(*args, pixel_values=None, image_grid_thw=None, qwen38_position_ids=None, **kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Qwen image SFT requires a single packed input sequence per microbatch")
        if kwargs.get("decoder_input") is not None or kwargs.get("position_ids") is not None:
            raise ValueError("Qwen image SFT owns image injection and native mRoPE positions")
        if (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("Qwen image SFT requires genuine image patches and grids together")
        packed = kwargs.get("packed_seq_params")
        # Under --allgather-cp ``ids`` is this CP rank's contiguous slice [lo, hi) of the packed stream, while
        # cu_seqlens, the image patches, their grids and the rows' positions describe the whole microbatch. Every
        # CP rank works on the whole stream's ids (one all-gather of the token ids, as the PLE hook does): all of
        # them take the same text / image branch, run the tower on every image and build the whole positions.
        cp = _allgather_cp(model.config)
        if cp and packed is None:
            raise ValueError("Qwen image SFT under context parallelism needs the packed (thd) layout")
        whole_ids = gather_sequence_no_grad(ids[0])[None] if cp else ids
        # every integer check below runs on one host copy of the token ids (one device sync per microbatch
        # instead of one per check); the results go back with a non-blocking copy, values unchanged
        ids_host = whole_ids[0].to("cpu")
        has_images = bool(image_span_starts(ids_host, hf_config["image_token_id"]))
        if data == "image" and not has_images:
            raise ValueError("Qwen image SFT requires genuine image patches, grids and mRoPE positions")
        if has_images and data == "text":
            raise ValueError("Image inputs reached a model configured with --qwen38-vision-data text")
        if has_images != (pixel_values is not None):
            raise ValueError("Image tokens and image patches must come together in a microbatch")
        if enable_mtp_training and has_images:
            if packed is None:
                raise ValueError("Qwen3.8 image MTP requires packed sequence metadata")
            # Miles passes labels=None and an input-aligned response mask. Explicit Megatron labels
            # are already next-token aligned, so use the corresponding IDs when masking their targets.
            targets = kwargs.get("labels")
            kwargs["loss_mask"] = mask_image_targets(
                kwargs.get("loss_mask"),
                ids if targets is None else targets,
                image_token_id=hf_config["image_token_id"],
            )
        total = whole_ids.shape[1]
        boundaries, rows = ((0, total), 1) if packed is None else _host_boundaries(packed, total, cp=cp)
        # One row, or THD rows back to back: each row restarts at 0 (text) or has its native image mRoPE.
        positions = packed_rope_positions(
            ids_host,
            boundaries,
            qwen38_position_ids,
            image_grid_thw,
            rows=rows,
            image_token_id=hf_config["image_token_id"],
            vision_start_token_id=hf_config["vision_start_token_id"],
            vision_end_token_id=hf_config["vision_end_token_id"],
            merge_size=hf_config["vision_config"]["spatial_merge_size"],
        )
        # Under CP too these are the whole stream's positions: GPTModel keeps THD RoPE frequencies whole, the QSA
        # indexer scores the gathered sequence by token index, and Qwen38NextAttention gives SelfAttention this
        # rank's rows of them (ops/attention.py).
        kwargs["position_ids"] = _to_device(positions.T.unsqueeze(1).contiguous(), ids.device)
        if not has_images:
            # A text microbatch: the vision tower does not run.
            trainable = [p for p in model.vision_model.parameters() if p.requires_grad] if model.pre_process else []
            if trainable and torch.is_grad_enabled():
                # The tower's zero gradients are reported where an image microbatch merges the tower's output into
                # the input embeddings, so they become ready at the same point of the backward and in the same
                # order as on an image microbatch: after the whole language model, before the word embeddings.
                # With --overlap-grad-reduce the language model's buckets are then ready in one order on text and
                # image microbatches (F8, 2026-11-02: a DP rank on each deadlocked); the vision buckets are reduced
                # at finish_grad_sync in a fixed order (vision_grad_sync).
                kwargs["decoder_input"] = _zero_grads_in_tower_backward_order(
                    _text_decoder_input(model, ids, kwargs), trainable
                )
            return original_forward(*args, **kwargs)
        if model.pre_process:
            from megatron.core import parallel_state

            decoder = model.embedding(input_ids=ids, position_ids=None)
            with torch.set_grad_enabled(torch.is_grad_enabled() and scope != "none"):
                result = model.vision_model(
                    pixel_values.to(device=decoder.device, dtype=model.config.params_dtype),
                    grid_thw=image_grid_thw,
                    return_dict=True,
                )
            # images in row order, rows in pack order: the tower's outputs line up with the pad tokens
            # Keep image_positions on CPU so scatter_image_embeddings (main & MTP) avoids blocking D2H syncs.
            image_positions = (ids_host == hf_config["image_token_id"]).nonzero().flatten()
            # under CP each rank keeps the image tokens of its own slice (positions are global)
            tp_rank = parallel_state.get_tensor_model_parallel_rank()
            window_start = local_rows(total)[0] if cp else None
            kwargs["decoder_input"] = scatter_image_embeddings(
                decoder,
                image_positions,
                result.pooler_output,
                tp_rank=tp_rank,
                sequence_parallel=model.config.sequence_parallel,
                window_start=window_start,
            )
            if enable_mtp_training:
                # Keep visual state per forward. Activation recompute and other in-flight microbatches
                # retain their own PackedSeqParams, without placing autograd tensors on a shared model.
                packed = copy(packed)
                packed.qwen38_mtp_embedding = MTPImageEmbedding(
                    model.embedding,
                    image_positions,
                    result.pooler_output,
                    tp_rank,
                    model.config.sequence_parallel,
                    window_start=window_start,
                )
                kwargs["packed_seq_params"] = packed
        return original_forward(*args, **kwargs)

    model.forward = forward


def _allgather_cp(config):
    """Whether this forward runs under allgather-CP. False without a CP group (one process, CPU tests): Megatron's
    get_context_parallel_world_size asserts on a missing group once torch.distributed is up."""
    from megatron.core import parallel_state

    if parallel_state.get_context_parallel_group(check_initialized=False) is None:
        return False
    return cp_enabled(config)


def _text_decoder_input(model, ids, kwargs):
    """The input embeddings GPTModel._preprocess computes for ``ids`` (no learned positions: mRoPE), as the image path
    computes them."""
    if kwargs.get("padding_mask") is not None:
        raise ValueError("Qwen image SFT does not take a padding_mask: GPTModel skips it once decoder_input is given")
    scatters = getattr(  # config-access-exempt: older Megatron embeddings have no switch and always scatter
        model.embedding, "scatter_to_sequence_parallel", True
    )
    if model.config.sequence_parallel and not scatters:
        raise ValueError("Qwen image SFT needs the embedding to scatter its output to the sequence-parallel region")
    return model.embedding(input_ids=ids, position_ids=None)


def _to_device(host_tensor, device):
    """A host tensor on ``device`` without waiting for the device: pinned memory, non-blocking copy (the caching
    host allocator keeps the pinned buffer until the copy has run)."""
    if host_tensor.device == device:
        return host_tensor
    if device.type == "cuda":
        return host_tensor.pin_memory().to(device, non_blocking=True)
    return host_tensor.to(device)


def _host_boundaries(packed_seq_params, total, *, cp=False):
    """The pack's cu_seqlens (host copy miles keeps, no device sync) and how many of its segments are rows."""
    host = getattr(packed_seq_params, "cu_seqlens_host", None)
    if host is None:
        host = packed_seq_params.cu_seqlens_q.tolist()
    bounds = tuple(int(b) for b in host)
    if bounds[-1] != total:
        if cp:
            raise ValueError(
                f"cu_seqlens end at {bounds[-1]}, the whole allgather-CP stream has {total} tokens "
                "(get_batch keeps cu_seqlens global under --allgather-cp)"
            )
        raise ValueError(f"cu_seqlens end at {bounds[-1]}, the microbatch has {total} tokens (CP must be 1)")
    # rows and get_batch's trailing pad cannot be told apart from token values (a real row may be all token 0)
    rows = getattr(packed_seq_params, "sample_count", None)
    if rows is None:
        raise ValueError("Packed Qwen image SFT needs packed_seq_params.sample_count (miles get_batch sets it)")
    return bounds, int(rows)


def get_qwen38_vision_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    from miles.backends.megatron_utils.model_provider import get_model_provider_func
    from miles_plugins.models.qwen3_8_next.model_provider import _install_ple_context_hooks, _install_qwen38_perf_hooks

    if args.qkv_format != "thd" or (args.context_parallel_size != 1 and not args.allgather_cp):
        # Under --allgather-cp every CP rank holds one contiguous slice of the packed stream (wire_visual places
        # each rank's image tokens by that slice); the zigzag split has no such map.
        raise ValueError(
            "Qwen image SFT requires CP1, THD (rows are packed by cu_seqlens), or THD with context parallelism "
            "under --allgather-cp"
        )
    if args.tensor_model_parallel_size > 1 and not args.sequence_parallel:
        raise ValueError("Qwen image SFT requires sequence parallelism at TP>1")
    if args.use_rollout_routing_replay or args.virtual_pipeline_model_parallel_size:
        raise ValueError("Qwen image SFT does not support routing replay or interleaved pipelines")
    if args.enable_mtp_training:
        validate_vision_mtp(args)
    if args.position_embedding_type != "mrope":
        # rope fusion is fine: attention takes MCore's raw mRoPE freqs, the QSA indexer a materialized table
        raise ValueError("Qwen image SFT needs mRoPE positions (--position-embedding-type mrope)")
    config = json.loads((Path(args.hf_checkpoint) / "config.json").read_text())
    if config.get("model_type") not in ("qwen4_exp", "qwen4_moe") or config.get("language_model_only"):
        raise ValueError("Expected a complete native Qwen3.8-Flash-Next / Qwen4-MoE multimodal model")
    provider_args = type(args).model_validate(dict(args) | {"custom_model_provider_path": None})
    model = get_model_provider_func(provider_args)(
        pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
    )
    wire_visual(
        model,
        config,
        scope=args.qwen38_vision_trainable,
        recompute=args.qwen38_vision_recompute,
        freeze_language=args.qwen38_freeze_language,
        data=args.qwen38_vision_data,
        enable_mtp_training=args.enable_mtp_training,
    )
    _install_ple_context_hooks(model)
    _install_qwen38_perf_hooks(model)
    from miles_plugins.models.qwen3_8_next.loop_decoder import install_loop_decoder

    install_loop_decoder(model, args)
    return model
