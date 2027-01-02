"""Typed-config contracts for the PR #5/#6 image providers.

Upstream #3496/#3507 passes the custom provider a frozen flat view via ``args=``
instead of exposing Megatron's global ``get_args()``. These tests drive the
providers through the real ``get_model_provider_func`` wrapper.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from tests.fast.fixtures.args_fixtures import parse_megatron_test_config, replace_config_values

from miles.backends.megatron_utils import model_provider
from miles.backends.training_utils import parallel
from miles.utils.args.custom_view import ImmutableNamespace
from miles.utils.args.trainer_utils import compute_trainer_config


def _trainer_config(provider: str, *argv: str, **updates: Any):
    parsed = parse_megatron_test_config(
        "--custom-model-provider-path",
        provider,
        "--megatron-to-hf-mode",
        "raw",
        "--transformer-impl",
        "local",
        "--vocab-size",
        "8",
        "--make-vocab-size-divisible-by",
        "1",
        *argv,
    )
    args = compute_trainer_config(all_config=parsed, trainer=parsed.raw_megatron.trainers[0])
    # Set after parsing: the parser validates --hf-checkpoint against the toy Megatron shape.
    return replace_config_values(args, **updates)


@pytest.fixture
def base_model(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    constructed: list[dict[str, Any]] = []
    config = SimpleNamespace(use_kitchen=False, use_kitchen_attention=False, kitchen_attention_backend=None)

    def build_model(**kwargs: Any) -> torch.nn.Module:
        constructed.append(kwargs)
        result = torch.nn.Module()
        result.config = kwargs["config"]
        return result

    rank = SimpleNamespace(rank=0)
    monkeypatch.setattr(parallel, "_parallel_state", SimpleNamespace(pp=rank, tp=rank, cp=rank, intra_dp=rank))
    monkeypatch.setattr(model_provider, "core_transformer_config_from_args", lambda _args: config)
    monkeypatch.setattr(model_provider, "get_gpt_layer_local_spec", lambda **kwargs: object())
    monkeypatch.setattr(model_provider, "GPTModel", build_model)
    return constructed


def _record_base_provider_args(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    seen: list[Any] = []
    original = model_provider.get_model_provider_func

    def recording(args, role="actor"):
        if args.custom_model_provider_path is None:
            seen.append(args)
        return original(args, role=role)

    monkeypatch.setattr(model_provider, "get_model_provider_func", recording)
    return seen


class TestQwenVisionProvider:
    PROVIDER = "miles_plugins.models.qwen3_8_next.vision.get_qwen38_vision_model_provider"

    def _args(self, tmp_path, **updates: Any):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
        return _trainer_config(
            self.PROVIDER,
            "--qkv-format",
            "thd",
            "--position-embedding-type",
            "mrope",
            "--mrope-section",
            "1",
            "1",
            "2",
            "--no-rope-fusion",
            "--qwen38-vision-trainable",
            "projector",
            "--qwen38-vision-recompute",
            hf_checkpoint=str(tmp_path),
            **updates,
        )

    def test_framework_args_reach_the_provider_and_base_model_is_built_once(
        self, monkeypatch, tmp_path, base_model
    ) -> None:
        """The provider reads plugin fields from the framework view and never recurses into itself."""
        from miles_plugins.models.qwen3_8_next import vision

        args = self._args(tmp_path)
        original = args.model_dump()
        wired = []
        monkeypatch.setattr(vision, "wire_visual", lambda model, config, **kwargs: wired.append(kwargs))
        seen = _record_base_provider_args(monkeypatch)

        model = model_provider.get_model_provider_func(args)(pre_process=True, post_process=True, vp_stage=None)

        assert args.model_dump() == original
        assert len(base_model) == 1 and len(seen) == 1
        assert isinstance(seen[0], ImmutableNamespace)
        assert wired == [dict(scope="projector", recompute=True, freeze_language=False, data="image")]
        assert len(model._forward_pre_hooks) == 0  # no PLE embedding in the stub model

    def test_provider_no_longer_reads_megatron_global_args(self, monkeypatch, tmp_path, base_model) -> None:
        """A stale get_args() call would fail here, since the global Megatron args are never set."""
        import megatron.training.global_vars as global_vars

        from miles_plugins.models.qwen3_8_next import vision

        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
        monkeypatch.setattr(vision, "wire_visual", lambda *a, **k: None)
        model_provider.get_model_provider_func(self._args(tmp_path))(pre_process=False, post_process=True)
        assert len(base_model) == 1

    def test_guards_read_backend_fields_from_the_flat_view(self, monkeypatch, tmp_path, base_model) -> None:
        from miles_plugins.models.qwen3_8_next import vision

        monkeypatch.setattr(vision, "wire_visual", lambda *a, **k: None)
        args = self._args(tmp_path, context_parallel_size=2)
        with pytest.raises(ValueError, match="CP1, THD"):
            model_provider.get_model_provider_func(args)(pre_process=True, post_process=True)
        assert base_model == []

    def test_cp_without_allgather_cp_is_refused(self, monkeypatch, tmp_path, base_model) -> None:
        from miles_plugins.models.qwen3_8_next import vision

        monkeypatch.setattr(vision, "wire_visual", lambda *a, **k: None)
        args = self._args(tmp_path, context_parallel_size=2, allgather_cp=False)
        with pytest.raises(ValueError, match="--allgather-cp"):
            model_provider.get_model_provider_func(args)(pre_process=True, post_process=True)
        assert base_model == []

    def test_cp_with_allgather_cp_builds(self, monkeypatch, tmp_path, base_model) -> None:
        """The CP layout the vision wrapper reads (vision.py): one contiguous slice per CP rank."""
        from miles_plugins.models.qwen3_8_next import vision

        wired = []
        monkeypatch.setattr(vision, "wire_visual", lambda model, config, **kwargs: wired.append(kwargs))
        args = self._args(tmp_path, context_parallel_size=2, allgather_cp=True)
        model_provider.get_model_provider_func(args)(pre_process=True, post_process=True)
        assert len(base_model) == 1 and len(wired) == 1

    def test_rope_fusion_is_allowed_with_mrope(self, monkeypatch, tmp_path, base_model) -> None:
        """Packed rows and fused raw mRoPE freqs are supported (the QSA indexer converts them to its table)."""
        from miles_plugins.models.qwen3_8_next import vision

        monkeypatch.setattr(vision, "wire_visual", lambda *a, **k: None)
        args = self._args(tmp_path, apply_rope_fusion=True, micro_batch_size=2, use_dynamic_batch_size=True)
        model_provider.get_model_provider_func(args)(pre_process=True, post_process=True)
        assert len(base_model) == 1

    def test_text_rope_is_still_refused(self, monkeypatch, tmp_path, base_model) -> None:
        from miles_plugins.models.qwen3_8_next import vision

        monkeypatch.setattr(vision, "wire_visual", lambda *a, **k: None)
        with pytest.raises(ValueError, match="needs mRoPE positions"):
            model_provider.get_model_provider_func(self._args(tmp_path, position_embedding_type="rope"))(
                pre_process=True, post_process=True
            )
        assert base_model == []


class TestDeepSeekVisionProvider:
    PROVIDER = "miles_plugins.models.deepseek_v4_1.multimodal.deepseek_v41_vlm_model_provider"

    def test_framework_args_reach_the_provider_with_the_image_flag(self, monkeypatch, tmp_path, base_model) -> None:
        from miles_plugins.models.deepseek_v4_1 import audit, multimodal

        (tmp_path / "config.json").write_text(json.dumps({"image_token_id": 128815}))
        args = _trainer_config(
            self.PROVIDER,
            "--qkv-format",
            "bshd",
            "--dsv41-vision-trainable",
            "full",
            "--dsv41-freeze-language",
            hf_checkpoint=str(tmp_path),
        )
        original = args.model_dump()
        wired = []
        monkeypatch.setattr(multimodal, "wire_visual", lambda model, ckpt, **kwargs: wired.append((ckpt, kwargs)))
        monkeypatch.setattr(audit, "record_inventory", lambda model: None)
        seen = _record_base_provider_args(monkeypatch)

        model_provider.get_model_provider_func(args)(pre_process=True, post_process=True, vp_stage=None)

        assert args.model_dump() == original
        assert len(base_model) == 1 and len(seen) == 1
        assert seen[0].dsv41_image_sft is True
        assert wired == [
            (
                str(tmp_path),
                dict(scope="full", recompute=False, outer_checkpoint=False, freeze_language=True, data="image"),
            )
        ]


class TestDeepSeekV41AttnSinkInit:
    def test_attn_sink_zero_initialized_and_finite(self, monkeypatch) -> None:
        from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as dsv41

        class _DummyLinear(torch.nn.Module):
            def __init__(self, *a, **kw):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

        class _DummyNorm(torch.nn.Module):
            def __init__(self, *a, **kw):
                super().__init__()

        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        monkeypatch.setattr(dsv41, "TELinear", _DummyLinear)
        monkeypatch.setattr(dsv41, "TENorm", _DummyNorm)
        monkeypatch.setattr(dsv41, "TEColumnParallelLinear", _DummyLinear)
        monkeypatch.setattr(dsv41, "TERowParallelLinear", _DummyLinear)
        monkeypatch.setattr(dsv41, "DeepSeekV41Indexer", _DummyNorm)
        monkeypatch.setattr(dsv41, "DeepSeekV41Compressor", _DummyNorm)
        monkeypatch.setattr(dsv41, "mark_keep_in_fp32", lambda t: None)
        monkeypatch.setattr(dsv41, "set_tensor_model_parallel_attributes", lambda *a, **kw: None)

        cfg = SimpleNamespace(
            hidden_size=5120,
            num_attention_heads=64,
            tensor_model_parallel_size=4,
            q_lora_rank=1280,
            o_lora_rank=1024,
            kv_lora_rank=512,
            qk_pos_emb_head_dim=64,
            o_groups=8,
            csa_window_size=128,
            csa_compress_ratios=[0, 0, 2, 2],
            v41_kv_source_layer_ids=[0, 1, 2],
            v41_index_source_layer_ids=[0, 1, 2],
            v41_candidate_source_layer_id=0,
            layernorm_epsilon=1e-20,
            sequence_parallel=True,
            params_dtype=torch.bfloat16,
            init_method=lambda t: torch.nn.init.zeros_(t),
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            rotary_base=10000,
            rotary_scaling_factor=16.0,
            original_max_position_embeddings=65536,
            beta_fast=32.0,
            beta_slow=1.0,
            mscale_all_dim=0.0,
        )
        pg = SimpleNamespace(tp=SimpleNamespace(size=lambda: 4, rank=lambda: 0), cp=None)
        attn = dsv41.DeepSeekV41Attention(cfg, layer_number=1, pg_collection=pg)
        sink = attn.core_attention.attn_sink
        assert sink.shape == (16,)
        assert sink.dtype == torch.float32
        assert bool(torch.isfinite(sink).all().item())
        assert torch.equal(sink, torch.zeros(16, dtype=torch.float32))
