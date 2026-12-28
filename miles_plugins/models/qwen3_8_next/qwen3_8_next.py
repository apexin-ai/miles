"""Qwen3.8-Next block spec: the GPT decoder with Qwen3.8-Next hyper-connections.

Every block layernorm is dropped: the checkpoint has none (each HC's ``hc_norm`` is the
pre-block norm), and a leftover norm would load at init values.
"""

import copy

import torch
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset

from miles.utils.hf_utils.config import load_hf_config
from miles_plugins.models.qwen3_5 import _get_text_config
from miles_plugins.models.qwen3_8_next.gdn import HeadShardedGDNAttention
from miles_plugins.models.qwen3_8_next.gdn import ReplicatedGDNAttention as Qwen35LinearAttention
from miles_plugins.models.qwen3_8_next.hyper_connection import (
    Qwen38NextHCHeadContraction,
    Qwen38NextHyperConnection,
    Qwen38NextPLEHyperConnection,
)
from miles_plugins.models.qwen3_8_next.mtp_config import validate_qwen38_mtp_config
from miles_plugins.models.qwen3_8_next.ops.attention import Qwen38NextAttention


def _hc_spec(*, with_ple: bool = False):
    """The attention-site HC on the PLE layer also owns the PLE module.

    PLE's increment lands on the widened residual before the read gate, and the HC
    state is PLE's query.
    """
    return ModuleSpec(module=Qwen38NextPLEHyperConnection if with_ple else Qwen38NextHyperConnection)


def _strip_block_layernorms(layer_spec):
    """Replace the fused-layernorm qkv with a plain TE linear, and drop pre_mlp_layernorm."""
    submodules = layer_spec.submodules
    attn = submodules.self_attention
    if getattr(attn, "submodules", None) is not None and hasattr(
        attn.submodules, "linear_qkv"
    ):  # config-access-exempt: attention specs differ in submodule layout
        attn.submodules.linear_qkv = TEColumnParallelLinear
    submodules.input_layernorm = IdentityOp
    submodules.pre_mlp_layernorm = IdentityOp


def make_qwen38_full_attention_spec(base_layer_spec, *, with_ple):
    """Independent full-attention MoE block for the decoder or its native draft."""
    layer = copy.deepcopy(base_layer_spec)
    modules = layer.submodules
    modules.self_attention_hyper_connection = _hc_spec(with_ple=with_ple)
    modules.mlp_hyper_connection = _hc_spec()
    modules.self_attention = ModuleSpec(
        module=Qwen38NextAttention,
        params=dict(modules.self_attention.params or {}),
        submodules=modules.self_attention.submodules,
    )
    _strip_block_layernorms(layer)
    return layer


class Qwen38NextLinearAttention(Qwen35LinearAttention):
    """Qwen3.5's gated-delta-net wrapper with its input layernorm removed.

    The attention HC's ``hc_norm`` already normalises the GDN input. Identity rather
    than deletion keeps ``hf_forward`` inherited unchanged.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_layernorm = torch.nn.Identity()


def _resolve_hc_fused_enabled(args) -> bool:
    """W2-HOT-01: Enable fused sm_103a HC by default when lib_hc_fused_cuda.so is active (MILES_HC_FUSED_DEFAULT=1)."""
    if bool(getattr(args, "qwen38_hc_fused", False)):  # config-access-exempt: hand-built test args may omit the knob
        return True
    if __import__("os").environ.get("MILES_HC_FUSED_DEFAULT", "1") != "1":
        return False
    try:
        from miles.kernels.hyper_connection import hc_fused_cuda as _hc_cu

        return bool(_hc_cu.is_enabled())
    except Exception:
        return False


def _apply_qwen3_8_next_config(config, text_config) -> None:
    """Put the Qwen3.8-Next fields on a TransformerConfig built from argparse.

    Megatron has no CLI flags for them; mirrors ``Qwen38NextBridge._build_config``.
    """
    config.enable_hyper_connections = True
    config.num_residual_streams = text_config.hc_count
    config.qwen3_8_next_hc_lowrank = text_config.hc_lowrank

    # the native config keeps ple_layer_ids sorted, unique and 1-based
    config.qwen3_8_next_ple_layer_ids = [i - 1 for i in text_config.ple_layer_ids]
    config.qwen3_8_next_ple_embed_dim = text_config.ple_embed_dim
    config.qwen3_8_next_ngram_size = text_config.ngram_size
    config.qwen3_8_next_heads_per_ngram = text_config.heads_per_ngram
    config.qwen3_8_next_ngram_vocab_size_base = text_config.ngram_vocab_size_base
    config.qwen3_8_next_split_ngram_parts = text_config.split_ngram_parts
    config.qwen3_8_next_ple_conv_kernel_size = text_config.ple_conv_kernel_size
    config.qwen3_8_next_eos_token_id = text_config.eos_token_id

    config.qwen3_8_next_indexer_budget = text_config.indexer_budget
    config.qwen3_8_next_indexer_compress_ratio = text_config.indexer_compress_ratio
    config.qwen3_8_next_indexer_n_heads = text_config.indexer_n_heads
    config.qwen3_8_next_indexer_head_dim = text_config.indexer_head_dim
    config.qwen3_8_next_indexer_kv_heads = text_config.indexer_kv_heads


def get_qwen3_8_next_spec(args, config, vp_stage=None):
    """Transformer block spec for Qwen3.8-Next."""
    hf_config = load_hf_config(args.hf_checkpoint)
    text_config = _get_text_config(hf_config)

    if getattr(config, "mtp_num_layers", None):  # Small trunk-only spec fixtures omit the optional MTP fields.
        validate_qwen38_mtp_config(text_config)

    _apply_qwen3_8_next_config(config, text_config)
    config.qwen3_8_next_hf_checkpoint = args.hf_checkpoint
    config.qwen3_8_next_kv_fp4_quant = hf_config.model_type == "qwen4_moe"
    if args.backend.position_embedding_type == "mrope":
        rope = text_config.rope_parameters
        if list(args.backend.mrope_section) != list(rope["mrope_section"]):
            raise ValueError("Qwen image mRoPE sections must match the native checkpoint")
        # This model requires the checkpoint's axis interleaving, not the text-RoPE default.
        config.mrope_interleaved = rope["mrope_interleaved"]
    config.qwen3_8_next_materialized_rope = args.backend.position_embedding_type == "mrope"
    # QSA indexer speed knobs (selection only); argparse namespaces built by hand in tests may omit them
    config.qwen3_8_next_indexer_score_dtype = getattr(
        args, "qwen38_indexer_score_dtype", "fp32"
    )  # config-access-exempt: hand-built test args may omit the knob
    config.qwen3_8_next_indexer_tp_shard = bool(
        getattr(args, "qwen38_indexer_tp_shard", False)
    )  # config-access-exempt: hand-built test args may omit the knob
    config.qwen3_8_next_ple_deterministic_conv_grad = bool(
        getattr(args, "qwen38_ple_deterministic_conv_grad", True)
    )  # config-access-exempt: hand-built test args may omit the knob
    config.qwen3_8_next_hc_matmul_precision = getattr(
        args, "qwen38_hc_matmul_precision", "fp32"
    )  # config-access-exempt: hand-built test args may omit the knob
    config.qwen3_8_next_hc_fused = _resolve_hc_fused_enabled(args)
    if getattr(args, "qwen38_fla_conv_pinned", False):  # config-access-exempt: hand-built test args may omit the knob
        from miles_plugins.models.qwen3_8_next.ops.fla_conv_tuning import pin_fla_autotune

        pin_fla_autotune()

    if getattr(
        config, "virtual_pipeline_model_parallel_size", None
    ):  # config-access-exempt: Megatron configs set virtual pipeline size only when enabled
        raise NotImplementedError(
            "Qwen3.8-Next + interleaved pipeline parallelism is unverified: "
            "megatron/core/pipeline_parallel/schedules.py widens every intermediate "
            "P2P buffer uniformly on the VPP path and flags its own logic as "
            "simplified. Run with --num-layers-per-virtual-pipeline-stage unset."
        )

    cp_size = getattr(config, "context_parallel_size", 1) or 1  # config-access-exempt: test configs may omit CP
    allgather_cp = bool(
        getattr(args, "allgather_cp", False)
    )  # config-access-exempt: test configs build a spec without the training-arg view
    if cp_size > 1 and not allgather_cp:
        raise NotImplementedError(
            f"Qwen3.8-Next supports context parallelism only under --allgather-cp "
            f"(context_parallel_size={cp_size}). Under the default zigzag layout each rank "
            "holds two disjoint ranges per sequence, so no affine map from a local token to "
            "its global position exists: the QSA indexer would place positions wrong and "
            "select over local keys only, and PLE would hash a shard against the global "
            "cu_seqlens -- both silently, without a shape change. Pass --allgather-cp, "
            "which gives each rank one contiguous global range, or --context-parallel-size 1."
        )
    # The QSA indexer and PLE gather over the CP group under this flag (ops/cp.py); the
    # attention queries stay sharded. Set on every build, not only the CP ones, so a layer
    # built at CP=1 still carries an explicit answer rather than an absent attribute.
    config.qwen3_8_next_allgather_cp = allgather_cp

    if not args.backend.num_experts:
        config.moe_layer_freq = [0] * config.num_layers

    kwargs = {"use_transformer_engine": True}
    if vp_stage is not None:
        kwargs["vp_stage"] = vp_stage
    transformer_layer_spec = get_gpt_decoder_block_spec(config, **kwargs)

    assert config.pipeline_model_parallel_layout is None, "not support this at the moment"

    num_layers_to_build = get_num_layers_to_build(config, vp_stage=vp_stage)
    offset = get_transformer_layer_offset(config, vp_stage=vp_stage)

    # the native config labels every layer linear_attention or indexed_attention (QSA)
    layer_types = text_config.layer_types

    ple_here = [i for i in config.qwen3_8_next_ple_layer_ids if offset <= i < offset + num_layers_to_build]
    if ple_here and offset > 0:
        raise NotImplementedError(
            f"PLE layers {ple_here} landed on pipeline stage starting at layer {offset}, "
            "not the first stage. PLE hashes input token ids, which are only available "
            "where the embedding is; a later stage has hidden states and nothing to hash."
        )

    for layer_id in range(num_layers_to_build):
        global_layer_id = layer_id + offset
        base_spec = transformer_layer_spec.layer_specs[layer_id]
        with_ple = global_layer_id in config.qwen3_8_next_ple_layer_ids
        if layer_types[global_layer_id] == "linear_attention":
            layer_spec = copy.deepcopy(base_spec)
            layer_spec.submodules.self_attention_hyper_connection = _hc_spec(with_ple=with_ple)
            layer_spec.submodules.mlp_hyper_connection = _hc_spec()
            layer_spec.submodules.self_attention = ModuleSpec(
                module=HeadShardedGDNAttention if args.qwen38_gdn_head_sharded else Qwen38NextLinearAttention,
                params={"args": args},
            )
            _strip_block_layernorms(layer_spec)
        else:
            layer_spec = make_qwen38_full_attention_spec(base_spec, with_ple=with_ple)
        transformer_layer_spec.layer_specs[layer_id] = layer_spec

    transformer_layer_spec.hc_head_contraction = ModuleSpec(module=Qwen38NextHCHeadContraction)

    transformer_layer_spec.layer_norm = IdentityOp

    return transformer_layer_spec
