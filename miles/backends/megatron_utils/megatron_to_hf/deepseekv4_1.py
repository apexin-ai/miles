import re

from miles.backends.training_utils.weight_update.hf_passthrough import PassthroughGroup, register_hf_export_passthrough

from .deepseekv4 import _packed_alphas

_VALID_VISION_SCOPES = ("none", "projector", "full")
_FROZEN_INDEXER_AND_BIAS_RESTS = frozenset({
    "self_attention.core_attention.indexer.linear_wq_b.weight",
    "self_attention.core_attention.indexer.linear_weights_proj.weight",
    "self_attention.core_attention.indexer.linear_wk.weight",
    "self_attention.core_attention.indexer.k_norm.weight",
    "mlp.router.expert_bias",
    "mlp.router.expert_bias_vl",
})


def _export_vision_scope(args) -> str | None:
    if args is None:
        return None
    if "dsv41_vision_trainable" in vars(args) if hasattr(args, "__dict__") else False:  # config-access-exempt: supports SimpleNamespace and TrainerConfig
        return getattr(args, "dsv41_vision_trainable")  # config-access-exempt: supports SimpleNamespace and TrainerConfig
    # TrainerConfig uses properties/delegation rather than __dict__
    try:
        return args.dsv41_vision_trainable
    except AttributeError:
        return None


def convert_deepseekv4_1_to_hf(args, name, param):
    # Note: test_dsv41_vision.py exec()s this function standalone with scope={"re": re},
    # so keep scope lookup & frozen key list self-contained inside this function body.
    scope = None
    if args is not None:
        try:
            scope = args.dsv41_vision_trainable
        except AttributeError:
            scope = None

    if name.startswith("module.module.visual."):
        hf_vis_name = name.removeprefix("module.module.visual.")
        # Mode-aware frozen visual stripping (P1-B2-03):
        # - scope == "none" (1A): ALL 266 visual keys come strictly from RO Base raw bytes
        # - scope == "projector": frozen ViT ("vision.*") comes strictly from RO Base raw bytes
        # - scope == "full": ALL 266 visual keys come strictly from trainer state
        if scope == "none":
            return []
        if scope == "projector" and hf_vis_name.startswith("vision."):
            return []
        return [(hf_vis_name, param)]
    if name == "module.module.embedding.word_embeddings.weight":
        return [("embed.weight", param)]
    if name == "module.module.output_layer.weight":
        return [("head.weight", param)]
    if name == "module.module.decoder.final_layernorm.weight":
        return [("norm.weight", param)]
    if name.startswith("module.module.decoder.hc_head_"):
        return []

    match = re.match(r"module\.module\.decoder\.layers\.(\d+)\.(.+)", name)
    if not match:
        raise ValueError(f"Unknown parameter name: {name}")
    layer_idx, rest = match.groups()
    prefix = f"layers.{layer_idx}"

    # When running mode-aware SFT export (scope is set), NEVER emit or re-quantize frozen
    # indexer.* or router bias/bias_vl — they come strictly from RO Base raw bytes (only_if_absent=False).
    frozen_indexer_and_bias = (
        "self_attention.core_attention.indexer.linear_wq_b.weight",
        "self_attention.core_attention.indexer.linear_weights_proj.weight",
        "self_attention.core_attention.indexer.linear_wk.weight",
        "self_attention.core_attention.indexer.k_norm.weight",
        "mlp.router.expert_bias",
        "mlp.router.expert_bias_vl",
    )
    if scope is not None and rest in frozen_indexer_and_bias:
        return []

    if rest == "self_attention_hyper_connection.mapping_proj.weight":
        return [(f"{prefix}.hc_attn_fn", param)]
    if rest == "self_attention_hyper_connection.bias":
        return [(f"{prefix}.hc_attn_base", param)]
    if rest.startswith("self_attention_hyper_connection.alpha_"):
        packed = _packed_alphas(name, param)
        return [] if packed is None else [(f"{prefix}.hc_attn_scale", packed)]
    if rest == "mlp_hyper_connection.mapping_proj.weight":
        return [(f"{prefix}.hc_ffn_fn", param)]
    if rest == "mlp_hyper_connection.bias":
        return [(f"{prefix}.hc_ffn_base", param)]
    if rest.startswith("mlp_hyper_connection.alpha_"):
        packed = _packed_alphas(name, param)
        return [] if packed is None else [(f"{prefix}.hc_ffn_scale", packed)]

    if rest in ("v41_engram.table", "v41_engram.table_scale"):
        return []
    if rest == "v41_engram.linear_wkv.weight":
        return [(f"{prefix}.engram.wkv.weight", param)]
    if rest == "v41_engram.q_weight":
        return [(f"{prefix}.engram.q_weight", param)]
    if rest == "v41_engram.k_weight":
        return [(f"{prefix}.engram.k_weight", param)]

    expert = re.match(r"mlp\.experts\.(.+)\.weight(\d+)", rest)
    if expert:
        proj, expert_idx = expert.groups()
        if proj == "linear_fc1":
            gate_weight, up_weight = param.chunk(2, dim=0)
            return [
                (f"{prefix}.ffn.experts.{expert_idx}.w1.weight", gate_weight),
                (f"{prefix}.ffn.experts.{expert_idx}.w3.weight", up_weight),
            ]
        if proj == "linear_fc2":
            return [(f"{prefix}.ffn.experts.{expert_idx}.w2.weight", param)]
        raise ValueError(f"Unknown expert parameter name: {name}")

    if rest == "mlp.shared_experts.linear_fc1.weight":
        gate_weight, up_weight = param.chunk(2, dim=0)
        return [
            (f"{prefix}.ffn.shared_experts.w1.weight", gate_weight),
            (f"{prefix}.ffn.shared_experts.w3.weight", up_weight),
        ]
    if rest == "mlp.shared_experts.linear_fc2.weight":
        return [(f"{prefix}.ffn.shared_experts.w2.weight", param)]

    direct_names = {
        "self_attention.linear_q_down_proj.weight": "attn.wq_a.weight",
        "self_attention.q_layernorm.weight": "attn.q_norm.weight",
        "self_attention.linear_q_up_proj.weight": "attn.wq_b.weight",
        "self_attention.linear_kv_proj.weight": "attn.wkv.weight",
        "self_attention.kv_layernorm.weight": "attn.kv_norm.weight",
        "self_attention.linear_o_group_proj": "attn.wo_a.weight",
        "self_attention.linear_proj.weight": "attn.wo_b.weight",
        "self_attention.core_attention.attn_sink": "attn.attn_sink",
        "self_attention.core_attention.compressor.linear_wkv.weight": "attn.compressor.wkv.weight",
        "self_attention.core_attention.compressor.linear_wgate.weight": "attn.compressor.wgate.weight",
        "self_attention.core_attention.compressor.norm.weight": "attn.compressor.norm.weight",
        "self_attention.core_attention.indexer.linear_wq_b.weight": "attn.indexer.wq_b.weight",
        "self_attention.core_attention.indexer.linear_weights_proj.weight": "attn.indexer.weights_proj.weight",
        "self_attention.core_attention.indexer.linear_wk.weight": "attn.indexer.wk.weight",
        "self_attention.core_attention.indexer.k_norm.weight": "attn.indexer.k_norm.weight",
        "input_layernorm.weight": "attn_norm.weight",
        "pre_mlp_layernorm.weight": "ffn_norm.weight",
        "mlp.router.weight": "ffn.gate.weight",
        "mlp.router.expert_bias": "ffn.gate.bias",
        "mlp.router.expert_bias_vl": "ffn.gate.bias_vl",
    }
    if rest in direct_names:
        return [(f"{prefix}.{direct_names[rest]}", param)]
    raise ValueError(f"Unknown parameter name: {name}")


def _dsv41_hf_export_passthrough(args) -> dict[str, PassthroughGroup]:
    """Mode-aware DeepSeek-V4.1-Flash-1214 Base HF passthrough groups (P1-B2-03).

    Every group has a single unambiguous source:
      - Always frozen (`only_if_absent=False`): `engram_embed`, `mtp`, `dsa_indexer`, `router_bias`.
      - `vision_trainable == "none"` (1A): ALL 266 `visual` keys come strictly from Base (`only_if_absent=False`).
      - `vision_trainable == "projector"`: frozen `vision.*` encoder from Base (`only_if_absent=False`);
        trainable `aligner.*` + `image_{start,end,newline}` strictly from trainer (NO Base fallback).
      - `vision_trainable == "full"` (1B/2): NO visual passthrough group (ALL 266 keys strictly from trainer;
        omitting 1 or ALL 266 fails closed with `ExportIncomplete`).
    """
    scope = _export_vision_scope(args)
    if scope not in _VALID_VISION_SCOPES:
        raise ValueError(
            f"DeepSeek-V4.1 HF export passthrough requires explicit dsv41_vision_trainable in "
            f"{_VALID_VISION_SCOPES}, got {scope!r}"
        )

    groups: dict[str, PassthroughGroup] = {
        "engram_embed": PassthroughGroup(
            r"layers\.\d+\.engram\.embed\.(?:weight|scale)",
            only_if_absent=False,
        ),
        "mtp": PassthroughGroup(
            r"mtp\..+",
            only_if_absent=False,
        ),
        "dsa_indexer": PassthroughGroup(
            r"layers\.\d+\.attn\.indexer\..+",
            only_if_absent=False,
        ),
        "router_bias": PassthroughGroup(
            r"layers\.\d+\.ffn\.gate\.bias(?:_vl)?",
            only_if_absent=False,
        ),
    }
    if scope == "none":
        groups["visual"] = PassthroughGroup(
            r"(?:vision|aligner)\..+|image_(?:start|end|newline)",
            only_if_absent=False,
        )
    elif scope == "projector":
        groups["visual_encoder"] = PassthroughGroup(
            r"vision\..+",
            only_if_absent=False,
        )
    # scope == "full": intentionally NO visual passthrough -> 0 Base fallback!
    return groups


register_hf_export_passthrough("deepseek_v41", _dsv41_hf_export_passthrough)
