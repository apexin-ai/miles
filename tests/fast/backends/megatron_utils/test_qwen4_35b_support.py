"""Unit tests for Qwen4-35B-A3B (qwen4_moe) support and M-045 async_save preservation."""

from types import SimpleNamespace
import json

import pytest

from miles.backends.megatron_utils.async_ckpt import should_preserve_async_save_without_persistent_worker
from miles.backends.megatron_utils.megatron_to_hf import convert_to_hf
from miles.backends.training_utils.weight_update.hf_base_dtype import native_export_dtype
from miles.backends.training_utils.weight_update.hf_passthrough import hf_export_passthrough
from miles.utils.flops_utils import model_flops_from_hf_config
from miles.utils.hf_utils.config import load_hf_config

_QWEN4_35B_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": {
            "hybrid": True,
            "layer_types": ["full_attention"],
            "mtp_use_hidden_state_from_layer": None,
            "num_hidden_layers": 1,
            "rope_theta": 10000000,
        },
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "intermediate_size": 4304,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2048,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}


def test_load_hf_config_qwen4_moe_alias(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_QWEN4_35B_CONFIG))
    cfg = load_hf_config(str(tmp_path))
    assert cfg.model_type == "qwen4_moe"
    assert cfg.text_config.hidden_size == 2048
    assert cfg.text_config.num_hidden_layers == 40
    assert cfg.text_config.num_experts == 256
    assert cfg.text_config.hc_lowrank == 256
    assert cfg.vision_config.out_hidden_size == 2048


def test_qwen4_moe_export_passthrough_and_native_dtype():
    args = SimpleNamespace(enable_mtp_training=True)
    p_moe = hf_export_passthrough("qwen4_moe", args)
    p_exp = hf_export_passthrough("qwen4_exp", args)
    assert set(p_moe.groups.keys()) == set(p_exp.groups.keys())
    assert native_export_dtype("qwen4_moe", "model.language_model.layers.0.linear_attn.A_log", "BF16") == "F32"
    assert native_export_dtype("qwen4_moe", "model.language_model.layers.0.self_attn.q_proj.weight", "BF16") is None


def test_qwen4_moe_flops_counter(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_QWEN4_35B_CONFIG))
    cfg = load_hf_config(str(tmp_path))
    model_flops = model_flops_from_hf_config(cfg)
    assert model_flops is not None
    assert model_flops.per_token > 0
    assert len(model_flops.layers) == 40


def test_qwen4_moe_convert_to_hf_dispatch():
    import torch

    args = SimpleNamespace(
        backend=SimpleNamespace(vocab_size=248320),
        qwen38_gdn_head_sharded=False,
    )
    t = torch.zeros(4)
    pairs = convert_to_hf(
        args,
        "qwen4_moe",
        "module.module.decoder.hc_head_contraction.hc_norm_weight",
        t,
    )
    assert len(pairs) == 1
    assert pairs[0][0] == "model.language_model.hyper_connection_mixer.hc_norm.weight"


def test_m045_preserve_async_save_before_megatron_derives_use_dist_ckpt(monkeypatch):
    monkeypatch.setenv("MILES_FORKFREE_ASYNC_SAVE", "1")
    # Before megatron_validate_args runs, use_dist_ckpt is still False while ckpt_format == 'torch_dist'.
    args = SimpleNamespace(
        use_dist_ckpt=False,
        no_use_dist_ckpt=False,
        ckpt_format="torch_dist",
        async_save=True,
        use_persistent_ckpt_worker=False,
    )
    assert should_preserve_async_save_without_persistent_worker(args) is True

    args_disabled = SimpleNamespace(
        use_dist_ckpt=False,
        no_use_dist_ckpt=True,
        ckpt_format="torch_dist",
        async_save=True,
        use_persistent_ckpt_worker=False,
    )
    assert should_preserve_async_save_without_persistent_worker(args_disabled) is False
