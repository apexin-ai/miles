"""Megatron -> HF weight conversion for Qwen3.8-Flash-Next (Qwen4Exp).

Inverse of the HF -> mcore names in ``Qwen38NextBridge``; everything Qwen3.5-shaped
delegates to ``convert_qwen3_5_to_hf``.
"""

import re

import torch

from miles.backends.megatron_utils.megatron_to_hf.qwen3_5 import convert_qwen3_5_to_hf
from miles.backends.training_utils.weight_update.hf_passthrough import (
    PassthroughGroup,
    register_hf_export_extra_specs,
    register_hf_export_passthrough,
)
from miles.utils.args.runtime import TrainerConfig
from miles_plugins.models.qwen3_8_next.loop_decoder import (
    LOOP_HF_PREFIX,
    expected_loop_key_specs,
    map_loop_adapter_mcore_to_hf,
)

# mcore suffix (under decoder.layers.N.) -> HF suffix (under the HF layer prefix)
_HC_SUFFIX_MAPPING = {
    "self_attention_hyper_connection.hc_norm_weight": "attn_hyper_connection.hc_norm.weight",
    "self_attention_hyper_connection.input_mix_weight_down": "attn_hyper_connection.input_mix_weight_down.weight",
    "self_attention_hyper_connection.input_mix_weight_up": "attn_hyper_connection.input_mix_weight_up.weight",
    "self_attention_hyper_connection.block_inject_weight": "attn_hyper_connection.block_inject_weight.weight",
    "mlp_hyper_connection.hc_norm_weight": "mlp_hyper_connection.hc_norm.weight",
    "mlp_hyper_connection.input_mix_weight_down": "mlp_hyper_connection.input_mix_weight_down.weight",
    "mlp_hyper_connection.input_mix_weight_up": "mlp_hyper_connection.input_mix_weight_up.weight",
    "mlp_hyper_connection.block_inject_weight": "mlp_hyper_connection.block_inject_weight.weight",
    # the frozen n-gram table is not a parameter, so it never goes through weight sync
    "self_attention_hyper_connection.ple.key_proj.weight": "ple.key_proj.weight",
    "self_attention_hyper_connection.ple.value_proj.weight": "ple.value_proj.weight",
    "self_attention_hyper_connection.ple.conv1d_weight": "ple.conv1d.weight",
    "self_attention_hyper_connection.ple.norm_conv": "ple.norm_conv.weight",
    "self_attention_hyper_connection.ple.norm_key": "ple.norm_key.weight",
    "self_attention_hyper_connection.ple.norm_query": "ple.norm_query.weight",
    "self_attention.indexer.index_qk_proj.weight": "self_attn.indexer.index_qk_proj.weight",
    "self_attention.indexer.q_layernorm": "self_attn.indexer.q_layernorm.weight",
    "self_attention.indexer.k_layernorm": "self_attn.indexer.k_layernorm.weight",
}

# the final mixer's hc_norm stands in for decoder.final_layernorm
_HEAD_CONTRACTION_MAPPING = {
    "module.module.decoder.hc_head_contraction.hc_norm_weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
    "module.module.decoder.hc_head_contraction.input_mix_weight_down": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "module.module.decoder.hc_head_contraction.input_mix_weight_up": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
}

# The replicated GDN (the default) holds these in HF's own layout rather than the head-sharded layer's group-major
# rows, so they skip the Qwen3.5 permutation; with --qwen38-gdn-head-sharded they take it. The offline torch_dist
# converters set args.qwen38_gdn_head_sharded from the checkpoint's linear-attention layout marker.
_HF_LAYOUT_GDN = ("self_attention.linear_attn.in_proj_qkv.weight", "self_attention.linear_attn.conv1d.weight")

_LAYER_PATTERN = re.compile(r"module\.module\.decoder\.layers\.(\d+)\.(.+)")


_MTP_DIRECT = {
    "enorm.weight": "mtp.pre_fc_norm_embedding.weight",
    "hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
    "e_proj.weight": "mtp.fc_embedding.weight",
    "h_proj.weight": "mtp.fc_hidden.weight",
    "hc_head_contraction.hc_norm_weight": "mtp.hyper_connection_mixer.hc_norm.weight",
    "hc_head_contraction.input_mix_weight_down": "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "hc_head_contraction.input_mix_weight_up": "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
}


def qwen38_mtp_weight(name: str) -> str:
    """Return either the direct HF name or the equivalent decoder parameter for the single draft layer."""
    prefix = "mtp.layers.0."
    if name.startswith(prefix):
        suffix = name.removeprefix(prefix)
        if suffix in _MTP_DIRECT:
            return _MTP_DIRECT[suffix]
        # Megatron saves the runtime mtp_model_layer under the older transformer_layer spelling.
        inner, _, block_suffix = suffix.partition(".")
        if inner in ("mtp_model_layer", "transformer_layer") and block_suffix:
            return f"decoder.layers.0.{block_suffix}"
    raise ValueError(f"Unexpected Qwen3.8 MTP weight: {name}")


def qwen38_mtp_hf_name(decoder_name: str) -> str:
    prefix = "model.language_model.layers.0."
    if not decoder_name.startswith(prefix):
        raise ValueError(f"Expected a Qwen3.8 decoder layer parameter, received {decoder_name}")
    return "mtp.layers.0." + decoder_name.removeprefix(prefix)


def convert_qwen3_8_next_to_hf(args: TrainerConfig, name: str, param: torch.Tensor) -> list[tuple[str, torch.Tensor]]:
    if "loop_adapter" in name.split("."):
        max_iters = int(getattr(args, "loop_max_iters", 0) or 0) or None
        prelude = int(getattr(args, "loop_prelude_layers", 0) or 0)
        core = int(getattr(args, "loop_core_layers", 0) or 0)
        core_range = (prelude, prelude + core) if (prelude > 0 and core > 0) else None
        allow_rd = True
        if hasattr(args, "loop_router_delta_rank"):
            allow_rd = int(getattr(args, "loop_router_delta_rank", 0) or 0) > 0
        return [
            (
                map_loop_adapter_mcore_to_hf(
                    name,
                    max_trained_loop_steps=max_iters,
                    core_range=core_range,
                    allow_router_delta=allow_rd,
                ),
                param,
            )
        ]
    if name.startswith("module.module.mtp."):
        target = qwen38_mtp_weight(name.removeprefix("module.module."))
        if target.startswith("mtp."):
            return [(target, param)]
        pairs = convert_qwen3_8_next_to_hf(args, "module.module." + target, param)
        return [(qwen38_mtp_hf_name(key), value) for key, value in pairs]
    if name.startswith("module.module.vision_model."):
        return [("model.visual." + name.removeprefix("module.module.vision_model."), param)]
    if name in _HEAD_CONTRACTION_MAPPING:
        return [(_HEAD_CONTRACTION_MAPPING[name], param)]

    match = _LAYER_PATTERN.match(name)
    if match:
        layer_idx, rest = match.groups()
        hf_suffix = _HC_SUFFIX_MAPPING.get(rest)
        if hf_suffix is not None:
            return [(f"model.language_model.layers.{layer_idx}.{hf_suffix}", param)]
        if rest in _HF_LAYOUT_GDN and not args.qwen38_gdn_head_sharded:
            hf_rest = rest[len("self_attention.") :]
            return [(f"model.language_model.layers.{layer_idx}.{hf_rest}", param)]

    return convert_qwen3_5_to_hf(args, name, param)


def _hf_export_passthrough(args: TrainerConfig) -> dict[str, PassthroughGroup]:
    """Base checkpoint tensors a raw export takes from the base: the converter never emits them."""
    groups = {
        # the frozen n-gram table is a buffer, not a parameter
        "ple_table": PassthroughGroup(
            r"model\.language_model\.layers\.\d+\.ple\.ple_embedding\."
            r"(?:layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes|ngram_embedding\.shard_\d+\.weight)"
        ),
        # the vision tower is not built for text-only training
        "visual": PassthroughGroup(r"model\.visual\..+", only_if_absent=True),
    }
    if not args.enable_mtp_training:
        # a trained MTP head must be exported, never replaced by the base copy. An untrained one always
        # comes from the base: an export that holds MTP keys without MTP training is refused (stricter than
        # only_if_absent=True upstream; pending coordinator decision)
        groups["mtp"] = PassthroughGroup(r"mtp\..+", only_if_absent=False)
    return groups


def _hf_export_extra_specs(args: TrainerConfig) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Exact expected extra HF keys emitted by trained LoopAdapter (never passthrough)."""
    loop_cfg = getattr(args, "loop_config", None)
    if loop_cfg is not None:
        if isinstance(loop_cfg, dict):
            max_iters = int(loop_cfg["max_trained_loop_steps"])
            streams = int(loop_cfg["streams"])
            stream_width = int(loop_cfg["stream_width"])
            rank = int(loop_cfg["rank"])
            dtype = str(loop_cfg.get("param_dtype", "bf16"))
            router_delta_rank = int(loop_cfg.get("router_delta_rank", 0) or 0)
            core_layers = loop_cfg.get("core_layers", [8, 40])
            core_range = (int(core_layers[0]), int(core_layers[1]))
            num_experts = int(loop_cfg.get("router_delta_num_experts", 512) or 512)
        else:
            max_iters = int(getattr(loop_cfg, "max_iters", getattr(loop_cfg, "max_trained_loop_steps", 1)))
            streams = int(getattr(loop_cfg, "streams", 4))
            stream_width = int(getattr(loop_cfg, "stream_width", 2560))
            rank = int(getattr(loop_cfg, "rank", 320))
            dtype = str(getattr(loop_cfg, "param_dtype", "bf16"))
            router_delta_rank = int(getattr(loop_cfg, "router_delta_rank", 0) or 0)
            core_range = getattr(loop_cfg, "core_range", (8, 40))
            num_experts = int(getattr(loop_cfg, "num_experts", 512) or 512)
        if max_iters < 2:
            return {}
        return expected_loop_key_specs(
            max_iters,
            LOOP_HF_PREFIX,
            wide_dim=streams * stream_width,
            rank=rank,
            dtype=dtype,
            router_delta_rank=router_delta_rank,
            core_range=core_range,
            num_experts=num_experts,
            stream_width=stream_width,
        )

    prelude = int(getattr(args, "loop_prelude_layers", 0) or 0)
    max_iters = int(getattr(args, "loop_max_iters", 1) or 1)
    if prelude <= 0 or max_iters < 2:
        return {}
    core = int(getattr(args, "loop_core_layers", 32) or 32)
    backend = getattr(args, "backend", None)
    hidden = int(getattr(backend, "hidden_size", 0) or getattr(args, "hidden_size", 2560) or 2560)
    streams = int(getattr(backend, "num_residual_streams", 0) or getattr(args, "num_residual_streams", 4) or 4)
    rank = int(getattr(args, "loop_adapter_rank", 320) or 320)
    router_delta_rank = int(getattr(args, "loop_router_delta_rank", 0) or 0)
    num_experts = int(
        getattr(backend, "num_moe_experts", 0)
        or getattr(backend, "num_experts", 0)
        or getattr(args, "num_experts", 512)
        or 512
    )
    return expected_loop_key_specs(
        max_iters,
        LOOP_HF_PREFIX,
        wide_dim=streams * hidden,
        rank=rank,
        dtype="BF16",
        router_delta_rank=router_delta_rank,
        core_range=(prelude, prelude + core),
        num_experts=num_experts,
        stream_width=hidden,
    )


register_hf_export_passthrough("qwen4_exp", _hf_export_passthrough)
register_hf_export_passthrough("qwen4_moe", _hf_export_passthrough)
register_hf_export_extra_specs("qwen4_exp", _hf_export_extra_specs)
register_hf_export_extra_specs("qwen4_moe", _hf_export_extra_specs)
