"""Bridge for Qwen3.8-Next (HF ``Qwen4ExpForConditionalGeneration``).

Qwen3.5 plus two hyper-connections per layer, a model-level HC mixer, one PLE layer
and a QSA indexer on the full-attention layers. The checkpoint has no block or final
layernorms (each ``hc_norm`` is the pre-block norm), so the inherited entries are popped.
"""

import json
from functools import lru_cache
from pathlib import Path

import torch
from mbridge.core import register_model

from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LINEAR_ATTN_LAYOUT_KEY
from miles.backends.megatron_utils.megatron_to_hf.qwen3_8_next import qwen38_mtp_hf_name, qwen38_mtp_weight
from miles_plugins.mbridge.qwen3_5 import Qwen3_5Bridge
from miles_plugins.models.qwen3_8_next.loop_decoder import (
    LOOP_HF_PREFIX,
    LoopAdapter,
    LoopConfig,
    compute_loop_config_digest,
    expected_loop_key_specs,
    map_loop_adapter_mcore_to_hf,
)


@register_model(["qwen3.8_next", "qwen3_8_next", "qwen4_exp", "qwen4_moe"])
class Qwen38NextBridge(Qwen3_5Bridge):
    """Weight mapping + Megatron config for Qwen3.8-Next."""

    # The replicated GDN (the default) holds q/k/v and the conv in HF's own layout rather than the
    # head-sharded layer's group-major rows. load / save / export pick the layout of the model they
    # are given (_select_gdn_layout): a --qwen38-gdn-head-sharded model carries the layout marker.
    _GDN_GROUP_MAJOR = ()

    _DIRECT_MAPPING = Qwen3_5Bridge._DIRECT_MAPPING.copy()

    # no final norm in the checkpoint: the final mixer's hc_norm is the final norm
    _DIRECT_MAPPING.pop("decoder.final_layernorm.weight", None)

    _DIRECT_MAPPING.update(
        {
            "decoder.hc_head_contraction.hc_norm_weight": "model.language_model.hyper_connection_mixer.hc_norm.weight",
            "decoder.hc_head_contraction.input_mix_weight_down": "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
            "decoder.hc_head_contraction.input_mix_weight_up": "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
        }
    )

    _ATTENTION_MAPPING = Qwen3_5Bridge._ATTENTION_MAPPING.copy()

    # the spec drops the fused pre-attention norm, so nothing fills layer_norm_weight
    _ATTENTION_MAPPING.pop("self_attention.linear_qkv.layer_norm_weight", None)
    _ATTENTION_MAPPING.pop("self_attention.input_layernorm.weight", None)

    _ATTENTION_MAPPING.update(
        {
            "self_attention.indexer.index_qk_proj.weight": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.index_qk_proj.weight"
            ],
            # plain nn.Parameters on the mcore side; HF wraps each in a submodule
            "self_attention.indexer.q_layernorm": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.q_layernorm.weight"
            ],
            "self_attention.indexer.k_layernorm": [
                "model.language_model.layers.{layer_number}.self_attn.indexer.k_layernorm.weight"
            ],
        }
    )

    _MLP_MAPPING = Qwen3_5Bridge._MLP_MAPPING.copy()

    _MLP_MAPPING.pop("mlp.linear_fc1.layer_norm_weight", None)
    _MLP_MAPPING.pop("pre_mlp_layernorm", None)

    # mcore's self_attention_hyper_connection slot is attn_hyper_connection in HF
    _OTHER_MAPPING = {
        "self_attention_hyper_connection.hc_norm_weight": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.hc_norm.weight"
        ],
        "self_attention_hyper_connection.input_mix_weight_down": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.input_mix_weight_down.weight"
        ],
        "self_attention_hyper_connection.input_mix_weight_up": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.input_mix_weight_up.weight"
        ],
        "self_attention_hyper_connection.block_inject_weight": [
            "model.language_model.layers.{layer_number}.attn_hyper_connection.block_inject_weight.weight"
        ],
        "mlp_hyper_connection.hc_norm_weight": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.hc_norm.weight"
        ],
        "mlp_hyper_connection.input_mix_weight_down": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.input_mix_weight_down.weight"
        ],
        "mlp_hyper_connection.input_mix_weight_up": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.input_mix_weight_up.weight"
        ],
        "mlp_hyper_connection.block_inject_weight": [
            "model.language_model.layers.{layer_number}.mlp_hyper_connection.block_inject_weight.weight"
        ],
        "self_attention_hyper_connection.ple.key_proj.weight": [
            "model.language_model.layers.{layer_number}.ple.key_proj.weight"
        ],
        "self_attention_hyper_connection.ple.value_proj.weight": [
            "model.language_model.layers.{layer_number}.ple.value_proj.weight"
        ],
        "self_attention_hyper_connection.ple.conv1d_weight": [
            "model.language_model.layers.{layer_number}.ple.conv1d.weight"
        ],
        "self_attention_hyper_connection.ple.norm_conv": [
            "model.language_model.layers.{layer_number}.ple.norm_conv.weight"
        ],
        "self_attention_hyper_connection.ple.norm_key": [
            "model.language_model.layers.{layer_number}.ple.norm_key.weight"
        ],
        "self_attention_hyper_connection.ple.norm_query": [
            "model.language_model.layers.{layer_number}.ple.norm_query.weight"
        ],
        # the n-gram table and its hash metadata are read from the HF safetensors on
        # first use, so they never enter the torch_dist checkpoint
    }

    # vision tower: resolved only for parameters the model creates, so text-only runs skip it
    _VISION_DIRECT_MAPPING = {
        "vision_model.patch_embed.proj.weight": "model.visual.patch_embed.proj.weight",
        "vision_model.patch_embed.proj.bias": "model.visual.patch_embed.proj.bias",
        "vision_model.pos_embed.weight": "model.visual.pos_embed.weight",
        "vision_model.merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
        "vision_model.merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
        "vision_model.merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
        "vision_model.merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
        "vision_model.merger.norm.weight": "model.visual.merger.norm.weight",
        "vision_model.merger.norm.bias": "model.visual.merger.norm.bias",
    }

    _VISION_LAYER_MAPPING = {
        "attn.qkv.weight": ["model.visual.blocks.{layer_number}.attn.qkv.weight"],
        "attn.qkv.bias": ["model.visual.blocks.{layer_number}.attn.qkv.bias"],
        "attn.proj.weight": ["model.visual.blocks.{layer_number}.attn.proj.weight"],
        "attn.proj.bias": ["model.visual.blocks.{layer_number}.attn.proj.bias"],
        "mlp.linear_fc1.weight": ["model.visual.blocks.{layer_number}.mlp.linear_fc1.weight"],
        "mlp.linear_fc1.bias": ["model.visual.blocks.{layer_number}.mlp.linear_fc1.bias"],
        "mlp.linear_fc2.weight": ["model.visual.blocks.{layer_number}.mlp.linear_fc2.weight"],
        "mlp.linear_fc2.bias": ["model.visual.blocks.{layer_number}.mlp.linear_fc2.bias"],
        "norm1.weight": ["model.visual.blocks.{layer_number}.norm1.weight"],
        "norm1.bias": ["model.visual.blocks.{layer_number}.norm1.bias"],
        "norm2.weight": ["model.visual.blocks.{layer_number}.norm2.weight"],
        "norm2.bias": ["model.visual.blocks.{layer_number}.norm2.bias"],
    }

    def _weight_name_mapping_vision(self, mcore_weights_name: str) -> list[str]:
        """``vision_model.*`` -> ``model.visual.*``."""
        if mcore_weights_name in self._VISION_DIRECT_MAPPING:
            return [self._VISION_DIRECT_MAPPING[mcore_weights_name]]

        prefix = "vision_model.blocks."
        if mcore_weights_name.startswith(prefix):
            rest = mcore_weights_name[len(prefix) :]
            layer_number, _, tail = rest.partition(".")
            if tail in self._VISION_LAYER_MAPPING:
                return [t.format(layer_number=int(layer_number)) for t in self._VISION_LAYER_MAPPING[tail]]

        raise NotImplementedError(f"Unsupported vision parameter name: {mcore_weights_name}")

    def _ple_layer_ids(self) -> list[int]:
        """0-based decoder layer indices carrying PLE; the native config keeps ``ple_layer_ids`` sorted and 1-based."""
        return [i - 1 for i in self._get_text_config().ple_layer_ids]

    def _ngram_rows_per_shard(self) -> int | None:
        """Height of one n-gram shard, read from the checkpoint; None when the index is unavailable."""
        layer_ids = self._ple_layer_ids()
        if not layer_ids:
            return None
        key = f"model.language_model.layers.{layer_ids[0]}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        try:
            shape = self.safetensor_io.get_tensor_shape(key)
        except Exception:
            return None
        return int(shape[0]) if shape else None

    def _weight_name_mapping_other(self, mcore_weights_name: str) -> list[str]:
        """HC / indexer / PLE names."""
        layer_number = None
        name = mcore_weights_name
        # a bare TransformerBlock has no "decoder." prefix; the remaining keys are unambiguous
        if name.startswith("decoder."):
            name = name[len("decoder.") :]
        if name.startswith("layers."):
            parts = name.split(".")
            layer_number = int(parts[1])
            name = ".".join(parts[2:])

        if name in self._OTHER_MAPPING:
            if layer_number is None:
                raise NotImplementedError(f"{mcore_weights_name} needs a layer index")
            return [t.format(layer_number=layer_number) for t in self._OTHER_MAPPING[name]]

        raise NotImplementedError(f"Unsupported parameter name: {mcore_weights_name}")

    def _weight_name_mapping_mcore_to_hf(self, mcore_weights_name: str) -> list[str]:
        if "loop_adapter" in mcore_weights_name.split("."):
            return [map_loop_adapter_mcore_to_hf(mcore_weights_name)]
        if mcore_weights_name.startswith("mtp."):
            target = qwen38_mtp_weight(mcore_weights_name)
            if target.startswith("mtp."):
                return [target]
            if ".mlp.experts.linear_fc" in target:
                # Qwen3.8 packs all draft experts even when another export stored main experts split.
                kind = "gate_up_proj" if ".linear_fc1." in target else "down_proj"
                return [f"mtp.layers.0.mlp.experts.{kind}"]
            return [qwen38_mtp_hf_name(key) for key in self._weight_name_mapping_mcore_to_hf(target)]
        if mcore_weights_name.startswith("vision_model."):
            return self._weight_name_mapping_vision(mcore_weights_name)
        try:
            return super()._weight_name_mapping_mcore_to_hf(mcore_weights_name)
        except NotImplementedError:
            return self._weight_name_mapping_other(mcore_weights_name)

    # every per-expert mcore param slices the same fused HF tensor, so one upload serves
    # a layer's experts; two entries because the loop alternates gate_up and down
    _GPU_CACHE_SIZE = 2

    def _get_safetensor_io(self, weights_path):
        io = super()._get_safetensor_io(weights_path)
        # Reopening a safetensors file creates a new mmap even for the same expert matrix.
        self._cached_cpu_reader = lru_cache(maxsize=self._GPU_CACHE_SIZE)(io.load_one_hf_weight)
        io.load_one_hf_weight = self._cached_cpu_reader
        return io

    def _weight_split_across_tp(self, mcore_weights_name, mcore_weights, param, tp_split_size):
        if mcore_weights_name.startswith(("decoder.loop_adapter.", "loop_adapter.", "module.decoder.loop_adapter.", "module.module.decoder.loop_adapter.")):
            if mcore_weights.shape != param.shape:
                raise ValueError(f"Native replicated loop_adapter shape mismatch: {mcore_weights_name}")
            return [mcore_weights] * tp_split_size
        if mcore_weights_name.startswith("vision_model."):
            # The native HF tower is replicated, including its non-gated linear_fc1.
            # mbridge's decoder-name heuristics otherwise split that matrix as a GLU.
            if mcore_weights.shape != param.shape:
                raise ValueError(f"Native replicated vision shape mismatch: {mcore_weights_name}")
            return [mcore_weights] * tp_split_size
        return super()._weight_split_across_tp(mcore_weights_name, mcore_weights, param, tp_split_size)

    def _weight_to_mcore_format(self, mcore_weights_name: str, hf_weights: list[torch.Tensor]):
        """Slice on the device, reusing one upload across a layer's experts."""
        if not torch.cuda.is_available():
            return super()._weight_to_mcore_format(mcore_weights_name, hf_weights)

        cache = getattr(
            self, "_gpu_weight_cache", None
        )  # config-access-exempt: the GPU weight cache is created lazily
        if cache is None:
            cache = self._gpu_weight_cache = {}

        moved = []
        for w in hf_weights:
            # Keep the source alive: an unmapped address can be reused by a different weight.
            # The stride tells apart live views of one buffer that share address and shape (W and W.T).
            key = (w.data_ptr(), tuple(w.shape), w.stride(), w.dtype)
            hit = cache.get(key)
            if hit is None:
                if len(cache) >= self._GPU_CACHE_SIZE:
                    cache.pop(next(iter(cache)))
                hit = (w, w.to(torch.cuda.current_device(), non_blocking=False))
                cache[key] = hit
            moved.append(hit[1])
        return super()._weight_to_mcore_format(mcore_weights_name, moved)

    def _select_gdn_layout(self, model) -> None:
        """Group-major q/k/v and conv rows for the head-sharded GDN, HF's flat rows for the replicated one. Only the
        head-sharded layer registers the ``weight_layout_version`` buffer."""
        chunks = model if isinstance(model, (list, tuple)) else [model]
        sharded = any(
            name.endswith(f"linear_attn.{LINEAR_ATTN_LAYOUT_KEY}")
            for chunk in chunks
            for name, _ in chunk.named_buffers()
        )
        self._GDN_GROUP_MAJOR = Qwen3_5Bridge._GDN_GROUP_MAJOR if sharded else ()

    def save_weights(self, models, *args, **kwargs):
        self._select_gdn_layout(models)
        return super().save_weights(models, *args, **kwargs)

    def export_weights(self, models, *args, **kwargs):
        self._select_gdn_layout(models)
        return super().export_weights(models, *args, **kwargs)

    @staticmethod
    def _read_source_loop_config(weights_path: str | Path | None) -> dict | None:
        if not weights_path:
            return None
        cfg_path = Path(weights_path) / "config.json"
        if not cfg_path.is_file():
            return None
        raw = json.loads(cfg_path.read_text())
        text_cfg = raw.get("text_config")
        if isinstance(text_cfg, dict) and "loop_config" in text_cfg:
            return text_cfg["loop_config"]
        return raw.get("loop_config")

    @staticmethod
    def _read_source_hf_keys(weights_path: str | Path | None) -> set[str] | None:
        if not weights_path:
            return None
        base = Path(weights_path)
        idx = base / "model.safetensors.index.json"
        if idx.is_file():
            return set(json.loads(idx.read_text())["weight_map"].keys())
        single = base / "model.safetensors"
        if single.is_file():
            from miles.backends.training_utils.weight_update.hf_passthrough import read_header

            return set(read_header(single)[1].keys())
        return None

    @staticmethod
    def _find_loop_adapters(chunks) -> list[tuple[torch.nn.Module, str, LoopAdapter]]:
        found = []
        seen = set()
        for chunk in chunks:
            for parent in chunk.modules():
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, LoopAdapter) and id(child) not in seen:
                        seen.add(id(child))
                        found.append((parent, child_name, child))
        return found

    def load_weights(self, model, *args, loop_allow_warmstart_init: bool = False, **kwargs):
        """Memoise ``state_dict()`` for the load, then drop the device cache.

        For Loop models:
          - If the source HF ``config.json`` contains ``loop_config``, every expected loop key
            must exist in the checkpoint (warmstart init is forbidden on Loop checkpoints).
          - Missing the exact expected loop key set is permitted ONLY when
            ``loop_allow_warmstart_init=True`` AND the source HF ``config.json`` has NO
            ``loop_config`` (Base warmstart); those keys are deterministically initialized.
          - Any partial or missing key in non-warmstart / resume mode fails closed.
        """
        self._select_gdn_layout(model)
        chunks = model if isinstance(model, (list, tuple)) else [model]
        weights_path = args[0] if args else kwargs.get("weights_path")
        source_loop_cfg = self._read_source_loop_config(weights_path)
        source_keys = self._read_source_hf_keys(weights_path)
        adapters = self._find_loop_adapters(chunks)

        if source_loop_cfg is not None and not adapters:
            raise ValueError(
                "Source HF checkpoint declares text_config.loop_config, but the target Megatron model "
                "has no LoopAdapter installed (refusing silent fallback to non-loop 48-layer load)."
            )

        detached_adapters: list[tuple[torch.nn.Module, str, LoopAdapter]] = []
        if adapters:
            # Fail-closed: source HF key inventory MUST be obtainable and verifiable.
            if source_keys is None:
                raise ValueError(
                    f"Cannot verify source HF checkpoint key inventory at {weights_path!r}: "
                    "neither model.safetensors.index.json nor model.safetensors is readable."
                )

            expected_hf_keys: set[str] = set()
            for _, _, adapter in adapters:
                specs = expected_loop_key_specs(
                    adapter.loop_config.max_iters,
                    LOOP_HF_PREFIX,
                    wide_dim=adapter.wide_dim,
                    rank=adapter.rank,
                    dtype=adapter.loop_config.safetensors_dtype,
                    router_delta_rank=adapter.loop_config.router_delta_rank,
                    core_range=adapter.loop_config.core_range,
                    num_experts=adapter.loop_config.num_experts,
                    stream_width=adapter.stream_width,
                )
                local_hf_keys = {
                    map_loop_adapter_mcore_to_hf(
                        f"decoder.loop_adapter.{k}",
                        max_trained_loop_steps=adapter.loop_config.max_iters,
                        core_range=adapter.loop_config.core_range,
                        allow_router_delta=adapter.loop_config.router_delta_rank > 0,
                    )
                    for k, _ in adapter.named_parameters()
                }
                if local_hf_keys != set(specs.keys()):
                    raise ValueError(
                        f"LoopAdapter parameter set mismatch: local={sorted(local_hf_keys)} vs expected={sorted(specs.keys())}"
                    )
                expected_hf_keys |= set(specs.keys())

            source_loop_keys = {k for k in source_keys if "loop_adapter" in k.split(".")}

            if source_loop_cfg is not None:
                # Loop checkpoint: strictly validate canonical loop_config + exact canonical digest + exact key set.
                src_cfg = LoopConfig.from_canonical_dict(source_loop_cfg)
                src_digest = compute_loop_config_digest(source_loop_cfg)
                for _, _, adapter in adapters:
                    expected_digest = compute_loop_config_digest(adapter.loop_config)
                    if src_digest != expected_digest:
                        raise ValueError(
                            f"Source loop_config digest {src_digest} does not match expected "
                            f"model loop_config digest {expected_digest} ({src_cfg} vs {adapter.loop_config})"
                        )
                missing = sorted(expected_hf_keys - source_keys)
                if missing:
                    raise KeyError(
                        f"Loop HF checkpoint is missing {len(missing)} required loop_adapter key(s): {missing}"
                    )
                extra_loop = sorted(source_loop_keys - expected_hf_keys)
                if extra_loop:
                    raise ValueError(
                        f"Loop HF checkpoint contains unexpected extra loop_adapter key(s): {extra_loop}"
                    )
            else:
                # Base HF checkpoint (no loop_config in config.json).
                if not loop_allow_warmstart_init:
                    raise ValueError(
                        "Target model has LoopAdapter parameters, source HF config.json has no loop_config, "
                        "and --loop-allow-warmstart-init is False (fail-closed)."
                    )
                if source_loop_keys:
                    raise ValueError(
                        "Source HF config.json has no loop_config but checkpoint already contains "
                        f"residual loop_adapter key(s): {sorted(source_loop_keys)} (refusing ambiguous warmstart)."
                    )
                # Hide LoopAdapter while validating and loading Base weights so every Base key is strictly required.
                for parent, child_name, adapter in adapters:
                    delattr(parent, child_name)
                    detached_adapters.append((parent, child_name, adapter))

                # Fail-closed Base inventory pre-check: every expected non-loop HF key must exist in source_keys.
                try:
                    missing_base: list[str] = []
                    for chunk in chunks:
                        local_to_global = self._weight_name_mapping_mcore_local_to_global(chunk)
                        for local_name, global_name in local_to_global.items():
                            if "_extra_state" in local_name:
                                continue
                            for hf_name in self._weight_name_mapping_mcore_to_hf(global_name):
                                if hf_name not in source_keys:
                                    missing_base.append(hf_name)
                    if missing_base:
                        raise KeyError(
                            f"Base HF checkpoint is missing {len(missing_base)} required non-loop key(s): "
                            f"{sorted(set(missing_base))[:10]}"
                        )
                except Exception:
                    for parent, child_name, adapter in detached_adapters:
                        parent.add_module(child_name, adapter)
                    raise

        originals = []
        self._cached_cpu_reader = None
        for chunk in chunks:
            cached = chunk.state_dict()
            originals.append((chunk, chunk.state_dict))
            chunk.state_dict = lambda *a, _c=cached, **k: _c
        try:
            result = super().load_weights(model, *args, **kwargs)
        finally:
            if self._cached_cpu_reader is not None:
                self._cached_cpu_reader.cache_clear()
                self._cached_cpu_reader = None
            for chunk, orig in originals:
                try:
                    del chunk.state_dict
                except AttributeError:
                    chunk.state_dict = orig
            for parent, child_name, adapter in detached_adapters:
                parent.add_module(child_name, adapter)
            self._gpu_weight_cache = {}
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for _, _, adapter in detached_adapters:
            adapter.reset_parameters()
        return result

    def _build_config(self):
        text_config = self._get_text_config()
        config = super()._build_config()

        config.enable_hyper_connections = True
        config.num_residual_streams = text_config.hc_count
        config.qwen3_8_next_hc_lowrank = text_config.hc_lowrank

        config.qwen3_8_next_ple_layer_ids = self._ple_layer_ids()
        config.qwen3_8_next_ple_embed_dim = text_config.ple_embed_dim
        config.qwen3_8_next_ngram_size = text_config.ngram_size
        config.qwen3_8_next_heads_per_ngram = text_config.heads_per_ngram
        config.qwen3_8_next_ngram_vocab_size_base = text_config.ngram_vocab_size_base
        config.qwen3_8_next_split_ngram_parts = text_config.split_ngram_parts
        config.qwen3_8_next_ple_conv_kernel_size = text_config.ple_conv_kernel_size
        # the n-gram hash resets at EOS so n-grams never straddle a document
        config.qwen3_8_next_eos_token_id = text_config.eos_token_id
        # the checkpoint pads the last shard, so the height is not a ceil over the config
        config.qwen3_8_next_ngram_rows_per_shard = self._ngram_rows_per_shard()

        config.qwen3_8_next_indexer_budget = text_config.indexer_budget
        config.qwen3_8_next_indexer_compress_ratio = text_config.indexer_compress_ratio
        config.qwen3_8_next_indexer_n_heads = text_config.indexer_n_heads
        config.qwen3_8_next_indexer_head_dim = text_config.indexer_head_dim
        config.qwen3_8_next_indexer_kv_heads = text_config.indexer_kv_heads

        config.qwen3_8_next_no_block_layernorms = True
        config.qwen3_8_next_kv_fp4_quant = self.hf_config.model_type == "qwen4_moe"

        return config
