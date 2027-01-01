"""WS-2 R2 unit tests for DeepSeek-V4.1-Flash-1214 SFT adaptations (0 .cu changes, pure CPU).

Covers all Phase 0.5 WS-2 features plus all REV-P05-BATCH2-CX closures (P1-B2-01..05, P2-B2-01).
Note: scaled-down multi-image CPU lifecycle tests verify structural saved-tensor scaling and
graph release; full 32L CUDA allocator peak remains an L3 GPU qualification gate.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
import weakref

import pytest
import torch
from safetensors.torch import save_file

from miles_plugins.models.deepseek_v4_1.multimodal import (
    _zero_grads_in_tower_backward_order,
    build_v41_base_missing_schema,
    image_positions,
    load_missing_v41_buffers_from_hf,
    project_v41_local_base_missing_targets,
    scatter_image_embeddings,
    wire_visual,
)
from miles_plugins.models.deepseek_v4_1.processor import DeepSeekV41Processor
from miles_plugins.models.deepseek_v4_1.vision import DeepSeekV41Visual, VisionConfig
from miles_plugins.models.deepseek_v4_1.vision_grad_sync import (
    MARKER,
    defer_vision_bucket_groups,
    is_dsv41_vision_parameter_name,
)


@pytest.fixture
def small_vision_config():
    return VisionConfig(
        num_hidden_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        patch_size=2,
        downsample_ratio=3,
        min_pixels=16,
        max_image_tokens=64,
    )


def _write_small_base_config(root: Path, vis_cfg: VisionConfig, *, model_type: str = "deepseek_v41") -> None:
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "image_token_id": 99,
                "vision_config": {
                    "num_hidden_layers": vis_cfg.num_hidden_layers,
                    "hidden_size": vis_cfg.hidden_size,
                    "num_attention_heads": vis_cfg.num_attention_heads,
                    "intermediate_size": vis_cfg.intermediate_size,
                    "patch_size": vis_cfg.patch_size,
                    "downsample_ratio": vis_cfg.downsample_ratio,
                    "min_pixels": vis_cfg.min_pixels,
                    "max_image_tokens": vis_cfg.max_image_tokens,
                },
            }
        )
    )


def _install_fake_megatron_utils(monkeypatch):
    meg = ModuleType("megatron")
    core = ModuleType("megatron.core")
    utils = ModuleType("megatron.core.utils")
    utils.unwrap_model = lambda m: m if isinstance(m, list) else [m]
    pstate = ModuleType("megatron.core.parallel_state")
    pstate.get_context_parallel_world_size = lambda: 1
    pstate.get_context_parallel_rank = lambda: 0
    pstate.get_tensor_model_parallel_rank = lambda: 0
    pstate.get_tensor_model_parallel_world_size = lambda: 1
    core.utils = utils
    core.parallel_state = pstate
    meg.core = core
    monkeypatch.setitem(sys.modules, "megatron", meg)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", pstate)
    return pstate


class _FakeRouter(torch.nn.Module):
    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.register_buffer("expert_bias_vl", torch.zeros(num_experts, dtype=torch.float32))
        self.weight = torch.nn.Parameter(torch.ones(num_experts, 4, dtype=torch.bfloat16))


class _FakeLayer(torch.nn.Module):
    def __init__(self, layer_number: int, num_experts: int = 4):
        super().__init__()
        self.layer_number = layer_number
        self.mlp = torch.nn.Module()
        self.mlp.router = _FakeRouter(num_experts)


class _FakePPStageModel(torch.nn.Module):
    def __init__(
        self,
        vis_cfg: VisionConfig | None,
        layer_numbers: list[int],
        *,
        pre_process: bool,
        hidden_size: int = 16,
        num_experts: int = 4,
    ):
        super().__init__()
        self.pre_process = pre_process
        if vis_cfg is not None:
            self.visual = DeepSeekV41Visual(vis_cfg, hidden_size).bfloat16()
        if layer_numbers:
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([_FakeLayer(n, num_experts) for n in layer_numbers])
        self.lang_norm = torch.nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))


# ── async_ckpt fail-closed & cgroup ancestor walk ────────────────────────────────────────────────────────


def test_async_ckpt_unknown_ram_fails_closed(monkeypatch):
    from miles.backends.megatron_utils import async_ckpt

    monkeypatch.setattr(async_ckpt, "get_available_host_ram_bytes", lambda: None)
    monkeypatch.delenv("MILES_ASYNC_SAVE_FORCE_SYNC", raising=False)
    fallback, reason = async_ckpt._should_fallback_to_sync([], node_snapshot_bytes=1024)
    assert fallback is True
    assert reason == "unknown_ram_fallback_sync"


def test_async_ckpt_cgroup_v2_ancestor_walk(tmp_path):
    from miles.backends.megatron_utils import async_ckpt

    proc_cg = tmp_path / "cgroup"
    proc_cg.write_text("0::/kubepods.slice/kubepods-burstable.slice/pod123/cri-containerd\n")
    cg_root = tmp_path / "sys_cg"
    pod_dir = cg_root / "kubepods.slice" / "kubepods-burstable.slice" / "pod123"
    leaf_dir = pod_dir / "cri-containerd"
    leaf_dir.mkdir(parents=True)
    (leaf_dir / "memory.max").write_text("max\n")
    (leaf_dir / "memory.current").write_text("1000000000\n")
    (pod_dir / "memory.max").write_text(str(100 * (1 << 30)) + "\n")
    (pod_dir / "memory.current").write_text(str(40 * (1 << 30)) + "\n")
    (pod_dir / "memory.stat").write_text(f"inactive_file {10 * (1 << 30)}\n")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {3000 * (1 << 20)} kB\n")

    avail = async_ckpt.get_available_host_ram_bytes(
        proc_cgroup=proc_cg,
        cgroup_v2_root=cg_root,
        cgroup_v1_memory_root=tmp_path / "missing_v1",
        meminfo=meminfo,
    )
    assert avail == 70 * (1 << 30)


# ── P1-B2-01 & P1-B2-02: exact PP-projected Base DCP allowlist, strict resume, & target-value backfill ──


def test_p1_b2_01_and_02_exact_pp_projected_allowlist_backfill_and_negatives(
    tmp_path, small_vision_config, monkeypatch
):
    from miles.backends.megatron_utils import checkpoint as ckpt_mod

    _install_fake_megatron_utils(monkeypatch)
    monkeypatch.setattr(ckpt_mod, "unwrap_model", lambda m: m if isinstance(m, list) else [m])

    # Build Base HF with BF16 visual (matching real Base 1214!) + F32 bias_vl for 4 layers
    base_hf = tmp_path / "base_hf"
    base_hf.mkdir()
    _write_small_base_config(base_hf, small_vision_config)
    ref_vis = DeepSeekV41Visual(small_vision_config, 16).bfloat16()
    base_tensors = {k: v.detach().bfloat16().clone() + 0.25 for k, v in ref_vis.state_dict().items()}
    for li in range(4):
        base_tensors[f"layers.{li}.ffn.gate.bias_vl"] = torch.full((4,), float(li + 1), dtype=torch.float32)
    save_file(base_tensors, str(base_hf / "model.safetensors"))

    schema = build_v41_base_missing_schema(base_hf, hidden_size=16, num_layers=4, num_experts=4)
    vis_key_count = len(schema.visual_specs)

    # 1. PP stage 0 (pre_process=True, global layers 0,1) projects ONLY vis + layers 0,1 (NOT layers 2,3!)
    stage0 = _FakePPStageModel(small_vision_config, [1, 2], pre_process=True)
    projected0: set[str] = set()
    with ckpt_mod._hide_v41_base_dcp_whitelist([stage0], schema, projected_keys_out=projected0):
        assert "visual" not in stage0._modules
        assert "expert_bias_vl" not in stage0.decoder.layers[0].mlp.router._buffers
        assert "lang_norm" in stage0._parameters  # non-allowlist language key stays visible!
    assert "visual" in stage0._modules and "expert_bias_vl" in stage0.decoder.layers[0].mlp.router._buffers
    assert len(projected0) == vis_key_count + 2
    assert "decoder.layers.2.mlp.router.expert_bias_vl" not in projected0

    receipt0 = load_missing_v41_buffers_from_hf(
        [stage0], base_hf, schema=schema, expected_local_keys=projected0
    )
    assert set(receipt0.keys()) == projected0
    # Verify post-write target bytes SHA (for VisionRMSNorm widened BF16->F32, SHA must match F32 target bytes!)
    norm_t = stage0.visual.vision.norm.weight.detach().cpu()
    assert norm_t.dtype == torch.float32
    expected_norm_sha = hashlib.sha256(norm_t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    assert receipt0["visual.vision.norm.weight"] == expected_norm_sha
    assert torch.equal(stage0.decoder.layers[1].mlp.router.expert_bias_vl, base_tensors["layers.1.ffn.gate.bias_vl"])

    # 2. PP stage 1 (pre_process=False, global layers 2,3) projects ONLY 2 bias_vl keys
    stage1 = _FakePPStageModel(None, [3, 4], pre_process=False)
    projected1: set[str] = set()
    with ckpt_mod._hide_v41_base_dcp_whitelist([stage1], schema, projected_keys_out=projected1):
        assert "expert_bias_vl" not in stage1.decoder.layers[0].mlp.router._buffers
    assert projected1 == {
        "decoder.layers.2.mlp.router.expert_bias_vl",
        "decoder.layers.3.mlp.router.expert_bias_vl",
    }
    receipt1 = load_missing_v41_buffers_from_hf([stage1], base_hf, schema=schema, expected_local_keys=projected1)
    assert set(receipt1.keys()) == projected1

    # 3. Empty PP stage (pre_process=False, 0 layers) allowed ONLY when schema has 0 local targets
    empty_stage = _FakePPStageModel(None, [], pre_process=False)
    assert load_missing_v41_buffers_from_hf([empty_stage], base_hf, schema=schema, expected_local_keys=set()) == {}
    # Empty stage claiming pre_process=True without visual -> FAIL-CLOSED!
    bad_pre = _FakePPStageModel(None, [], pre_process=True)
    with pytest.raises(ValueError, match="missing required 'visual'"):
        project_v41_local_base_missing_targets([bad_pre], schema)

    # 4. NEGATIVE: extra non-canonical aux.expert_bias_vl -> FAIL-CLOSED (NEVER hidden!)
    bad_aux = _FakePPStageModel(small_vision_config, [1, 2], pre_process=True)
    bad_aux.aux = torch.nn.Module()
    bad_aux.aux.register_buffer("expert_bias_vl", torch.zeros(4, dtype=torch.float32))
    with pytest.raises(ValueError, match="Non-allowlisted expert_bias_vl"):
        with ckpt_mod._hide_v41_base_dcp_whitelist([bad_aux], schema):
            pass

    # 5. NEGATIVE: extra buffer inside visual subtree -> FAIL-CLOSED (NEVER hidden!)
    bad_vis = _FakePPStageModel(small_vision_config, [1, 2], pre_process=True)
    bad_vis.visual.register_buffer("extra_buf", torch.zeros(4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Visual module schema mismatch"):
        with ckpt_mod._hide_v41_base_dcp_whitelist([bad_vis], schema):
            pass

    # 6. NEGATIVE: wrong model_type in Base config.json -> FAIL-CLOSED
    wrong_hf = tmp_path / "wrong_hf"
    wrong_hf.mkdir()
    _write_small_base_config(wrong_hf, small_vision_config, model_type="qwen4_exp")
    with pytest.raises(ValueError, match="deepseek_v41"):
        build_v41_base_missing_schema(wrong_hf, hidden_size=16, num_layers=4, num_experts=4)

    # 7. NEGATIVE (P1-B2-02): wrong source dtype (BF16 into expert_bias_vl) -> FAIL-CLOSED (NO silent cast!)
    bad_dt_hf = tmp_path / "bad_dt_hf"
    bad_dt_hf.mkdir()
    _write_small_base_config(bad_dt_hf, small_vision_config)
    bad_dt_tensors = dict(base_tensors)
    bad_dt_tensors["layers.0.ffn.gate.bias_vl"] = torch.ones(4, dtype=torch.bfloat16)
    save_file(bad_dt_tensors, str(bad_dt_hf / "model.safetensors"))
    with pytest.raises(ValueError, match="Source dtype mismatch"):
        load_missing_v41_buffers_from_hf([stage0], bad_dt_hf, schema=schema)

    # 8. NEGATIVE (P1-B2-02): wrong source dtype on non-norm visual weight (F32 instead of Base BF16) -> FAIL
    bad_vis_dt = tmp_path / "bad_vis_dt"
    bad_vis_dt.mkdir()
    _write_small_base_config(bad_vis_dt, small_vision_config)
    t_vdt = dict(base_tensors)
    t_vdt["aligner.w1.weight"] = t_vdt["aligner.w1.weight"].float()
    save_file(t_vdt, str(bad_vis_dt / "model.safetensors"))
    with pytest.raises(ValueError, match="Source dtype mismatch"):
        load_missing_v41_buffers_from_hf([stage0], bad_vis_dt, schema=schema)

    # 9. NEGATIVE (P1-B2-02): NaN in visual source tensor -> FAIL-CLOSED
    bad_nan = tmp_path / "bad_nan"
    bad_nan.mkdir()
    _write_small_base_config(bad_nan, small_vision_config)
    t_nan = dict(base_tensors)
    t_nan["image_start"] = torch.full_like(t_nan["image_start"], float("nan"))
    save_file(t_nan, str(bad_nan / "model.safetensors"))
    with pytest.raises(ValueError, match="Non-finite"):
        load_missing_v41_buffers_from_hf([stage0], bad_nan, schema=schema)

    # 10. NEGATIVE (P1-B2-01): trained --resume missing 1 visual OR 1 expert_bias_vl OR 1 language key -> FAIL!
    import torch.distributed.checkpoint as dcp

    ckpt_ok = tmp_path / "trained_ckpt_ok"
    sd_global = {
        ckpt_mod._local_to_global_dcp_key(stage0, k): v.detach().clone()
        for k, v in stage0.state_dict().items()
    }
    dcp.save(sd_global, checkpoint_id=str(ckpt_ok))
    ckpt_mod._verify_v41_resume_checkpoint_complete([stage0], ckpt_ok, base_hf)

    for drop_key in ("visual.image_start", "decoder.layers.0.mlp.router.expert_bias_vl", "lang_norm"):
        ckpt_miss = tmp_path / f"ckpt_miss_{drop_key.replace('.', '_')}"
        sd_miss = {k: v for k, v in sd_global.items() if k != drop_key}
        dcp.save(sd_miss, checkpoint_id=str(ckpt_miss))
        with pytest.raises(ValueError, match="missing 1 required local model keys"):
            ckpt_mod._verify_v41_resume_checkpoint_complete([stage0], ckpt_miss, base_hf)

    # 11. NEGATIVE (P1-B2-01): _v41_resume_strict_overwrite_guard catches silent partial loader (Base values cannot survive!)
    with pytest.raises(ValueError, match="sentinel NaN still present"):
        with ckpt_mod._v41_resume_strict_overwrite_guard([stage0]):
            pass  # Simulate broken loader that failed to overwrite visual/bias_vl!
    # When loader overwrites all visual/bias_vl with finite values, guard succeeds:
    with ckpt_mod._v41_resume_strict_overwrite_guard([stage0]):
        with torch.no_grad():
            for k, t in stage0.visual.state_dict().items():
                t.zero_()
            for l in stage0.decoder.layers:
                l.mlp.router.expert_bias_vl.zero_()

    # 12. NEGATIVE + POSITIVE through load_checkpoint():
    #     - non-release / ckpt_step / non-finetune with --dsv41-init-from-base-dcp -> FAIL
    #     - valid release + finetune -> hides projected allowlist, calls megatron load, consumes & stores receipt!
    rel_root = tmp_path / "base_dcp_root"
    (rel_root / "release").mkdir(parents=True)
    (rel_root / "release" / ".metadata").write_bytes(b"meta")
    (rel_root / "latest_checkpointed_iteration.txt").write_text("release\n")

    iter_root = tmp_path / "trained_dcp_root"
    (iter_root / "iter_0000010").mkdir(parents=True)
    (iter_root / "iter_0000010" / ".metadata").write_bytes(b"meta")
    (iter_root / "latest_checkpointed_iteration.txt").write_text("10\n")

    class _DummyCtx:
        def __enter__(self): return None
        def __exit__(self, *a): return False

    def make_load_args(load_dir, *, finetune=True, init_base=True, ckpt_step=None):
        backend = SimpleNamespace(
            load=str(load_dir),
            ckpt_step=ckpt_step,
            finetune=finetune,
            hidden_size=16,
            num_layers=4,
            num_experts=4,
            exit_on_missing_checkpoint=True,
            mutable=lambda: _DummyCtx(),
        )
        return SimpleNamespace(
            backend=backend,
            hf_checkpoint=str(base_hf),
            dsv41_init_from_base_dcp=init_base,
        )

    monkeypatch.setattr(ckpt_mod, "is_dsv4_model", lambda b: False)
    monkeypatch.setattr(ckpt_mod, "_has_linear_attention", lambda m: False)
    monkeypatch.setattr(ckpt_mod, "_has_replicated_gdn", lambda m: False)
    monkeypatch.setattr(ckpt_mod, "_load_checkpoint_megatron", lambda **kw: (0, 0))
    monkeypatch.setattr(ckpt_mod.ModelCompanionSampleConsumptionUtils, "clear_for_finetune", staticmethod(lambda *a, **kw: None))

    # Non-release tracker ("10") with --dsv41-init-from-base-dcp -> FAIL
    with pytest.raises(ValueError, match="strictly forbidden on trained resume"):
        ckpt_mod.load_checkpoint([stage0], None, None, None, False, args=make_load_args(iter_root, finetune=True, init_base=True))
    # Explicit ckpt_step with --dsv41-init-from-base-dcp -> FAIL
    with pytest.raises(ValueError, match="strictly forbidden on trained resume"):
        ckpt_mod.load_checkpoint([stage0], None, None, None, False, args=make_load_args(rel_root, finetune=True, init_base=True, ckpt_step=10))
    # Non-finetune with --dsv41-init-from-base-dcp -> FAIL
    with pytest.raises(ValueError, match="requires --finetune"):
        ckpt_mod.load_checkpoint([stage0], None, None, None, False, args=make_load_args(rel_root, finetune=False, init_base=True))
    # Valid release + finetune -> consumes & verifies post-write receipt and attaches it to stage0!
    ckpt_mod.load_checkpoint([stage0], None, None, None, False, args=make_load_args(rel_root, finetune=True, init_base=True))
    assert set(stage0._v41_base_init_receipt.keys()) == projected0


# ── P1-B2-03: mode-aware export passthrough & strict frozen-byte guarantee ───────────────────────────────


def test_p1_b2_03_mode_aware_passthrough_and_frozen_byte_negatives(tmp_path):
    from miles.backends.megatron_utils.megatron_to_hf.deepseekv4_1 import convert_deepseekv4_1_to_hf
    from miles.backends.training_utils.weight_update.hf_base_dtype import native_export_dtype
    from miles.backends.training_utils.weight_update.hf_passthrough import (
        ExportIncomplete,
        complete_hf_export,
        hf_export_passthrough,
        plan,
    )

    # 1. native_export_dtype allows 65 VisionRMSNorm BF16->F32 ONLY in scope=="full"
    assert native_export_dtype("deepseek_v41", "vision.blocks.0.norm1.weight", "BF16", vision_trainable="full") == "F32"
    assert native_export_dtype("deepseek_v41", "vision.norm.weight", "BF16", vision_trainable="full") == "F32"
    assert native_export_dtype("deepseek_v41", "vision.blocks.0.norm1.weight", "BF16", vision_trainable="none") is None
    assert native_export_dtype("deepseek_v41", "vision.blocks.0.norm1.weight", "BF16", vision_trainable="projector") is None
    assert native_export_dtype("deepseek_v41", "vision.blocks.0.norm1.weight", "BF16") is None

    # 2. convert_deepseekv4_1_to_hf strips frozen indexer/bias in all SFT modes, and visual by scope
    args_1a = SimpleNamespace(dsv41_vision_trainable="none")
    args_proj = SimpleNamespace(dsv41_vision_trainable="projector")
    args_full = SimpleNamespace(dsv41_vision_trainable="full")
    t_bf16 = torch.ones(4, dtype=torch.bfloat16)

    assert convert_deepseekv4_1_to_hf(args_1a, "module.module.decoder.layers.0.self_attention.core_attention.indexer.k_norm.weight", t_bf16) == []
    assert convert_deepseekv4_1_to_hf(args_full, "module.module.decoder.layers.0.mlp.router.expert_bias_vl", torch.ones(4)) == []
    assert convert_deepseekv4_1_to_hf(args_1a, "module.module.visual.vision.norm.weight", t_bf16) == []
    assert convert_deepseekv4_1_to_hf(args_proj, "module.module.visual.vision.norm.weight", t_bf16) == []
    assert convert_deepseekv4_1_to_hf(args_proj, "module.module.visual.aligner.w1.weight", t_bf16)[0][0] == "aligner.w1.weight"
    assert convert_deepseekv4_1_to_hf(args_full, "module.module.visual.vision.norm.weight", t_bf16)[0][0] == "vision.norm.weight"

    # 3. Build synthetic Base HF checkpoint to test complete_hf_export end-to-end across all 3 scopes
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type": "deepseek_v41"}\n')
    base_tensors = {
        "embed.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        "layers.1.engram.embed.weight": torch.ones(4, 4, dtype=torch.int8),
        "layers.1.engram.embed.scale": torch.ones(4, 1, dtype=torch.uint8),
        "mtp.0.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.0.attn.indexer.k_norm.weight": torch.ones(4, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias_vl": torch.ones(4, dtype=torch.float32),
        "vision.blocks.0.norm1.weight": torch.ones(4, dtype=torch.bfloat16),
        "aligner.w1.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        "image_start": torch.ones(4, dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in base_tensors}})
    )

    def make_export(name: str, tensors: dict[str, torch.Tensor]) -> Path:
        d = tmp_path / name
        d.mkdir()
        save_file(tensors, str(d / "model-00001-of-00001.safetensors"))
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}})
        )
        return d

    # 3a. NEGATIVE: scope="full" omitting ALL visual keys MUST FAIL (NO Base fallback!)
    pt_full = hf_export_passthrough("deepseek_v41", args_full)
    exp_missing_vis = make_export("exp_full_no_vis", {"embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2})
    with pytest.raises(ExportIncomplete, match="neither exported nor passed through"):
        complete_hf_export(exp_missing_vis, base_dir, pt_full)

    # 3b. POSITIVE: scope="full" with trained visual (including F32 norm) succeeds!
    exp_full_ok = make_export(
        "exp_full_ok",
        {
            "embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2,
            "vision.blocks.0.norm1.weight": torch.ones(4, dtype=torch.float32) * 1.1,
            "aligner.w1.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2,
            "image_start": torch.ones(4, dtype=torch.bfloat16) * 2,
        },
    )
    rec_full = complete_hf_export(exp_full_ok, base_dir, pt_full)
    assert set(rec_full["passthrough_groups"]) == {"dsa_indexer", "engram_embed", "mtp", "router_bias"}

    # 3c. NEGATIVE: exporting a tampered/any frozen group (indexer / bias) MUST FAIL (only_if_absent=False!)
    exp_tampered_idx = make_export(
        "exp_tampered_idx",
        {
            "embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2,
            "layers.0.attn.indexer.k_norm.weight": torch.ones(4, dtype=torch.bfloat16) * 9,
            "vision.blocks.0.norm1.weight": torch.ones(4, dtype=torch.float32),
            "aligner.w1.weight": torch.ones(4, 4, dtype=torch.bfloat16),
            "image_start": torch.ones(4, dtype=torch.bfloat16),
        },
    )
    with pytest.raises(ExportIncomplete, match="comes from the base"):
        complete_hf_export(exp_tampered_idx, base_dir, pt_full)

    # 3d. NEGATIVE: 1A (scope="none") attempting to export widened F32 visual norm MUST FAIL!
    pt_1a = hf_export_passthrough("deepseek_v41", args_1a)
    exp_1a_bad = make_export(
        "exp_1a_bad",
        {
            "embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2,
            "vision.blocks.0.norm1.weight": torch.ones(4, dtype=torch.float32),
        },
    )
    with pytest.raises(ExportIncomplete):
        complete_hf_export(exp_1a_bad, base_dir, pt_1a)

    # 3e. POSITIVE: 1A (scope="none") with ONLY trainable language weights passes; all 266 visual + frozen from Base!
    exp_1a_ok = make_export("exp_1a_ok", {"embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2})
    rec_1a = complete_hf_export(exp_1a_ok, base_dir, pt_1a)
    assert "visual" in rec_1a["passthrough_groups"]

    # 3f. scope="projector": frozen vision.* from Base, trainable aligner/boundary from trainer (fails if missing!)
    pt_proj = hf_export_passthrough("deepseek_v41", args_proj)
    exp_proj_miss = make_export("exp_proj_miss", {"embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2})
    with pytest.raises(ExportIncomplete, match="aligner.w1.weight"):
        complete_hf_export(exp_proj_miss, base_dir, pt_proj)
    exp_proj_ok = make_export(
        "exp_proj_ok",
        {
            "embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2,
            "aligner.w1.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 3,
            "image_start": torch.ones(4, dtype=torch.bfloat16) * 3,
        },
    )
    rec_proj = complete_hf_export(exp_proj_ok, base_dir, pt_proj)
    assert "visual_encoder" in rec_proj["passthrough_groups"]
    assert rec_proj["dsv41_vision_trainable"] == "projector"
    assert rec_1a["dsv41_vision_trainable"] == "none"
    assert rec_full["dsv41_vision_trainable"] == "full"

    # 4. P1-B2R2-02: End-to-end public verify_export() + CLI across ALL 3 modes (none / projector / full) + negatives!
    from miles.backends.training_utils.weight_update.hf_passthrough import (
        RECEIPT as HP_RECEIPT,
        main as hf_passthrough_cli_main,
        verify_export,
    )

    for scope, exp_dir in (("none", exp_1a_ok), ("projector", exp_proj_ok), ("full", exp_full_ok)):
        # Public verify_export() with explicit scope AND reading scope from receipt
        rep_auto = verify_export(exp_dir, base_dir)
        rep_exp = verify_export(exp_dir, base_dir, dsv41_vision_trainable=scope)
        assert rep_auto["dsv41_vision_trainable"] == scope
        assert rep_exp["dsv41_vision_trainable"] == scope
        assert rep_exp["changed"] >= 1
        # Public CLI with --dsv41-vision-trainable and auto-from-receipt
        assert hf_passthrough_cli_main([str(exp_dir), str(base_dir), "--dsv41-vision-trainable", scope]) == 0
        assert hf_passthrough_cli_main([str(exp_dir), str(base_dir)]) == 0

    # NEGATIVE (P1-B2R2-02): mode mismatch between caller/CLI and receipt -> FAIL!
    with pytest.raises(ExportIncomplete, match="dsv41_vision_trainable mismatch"):
        verify_export(exp_full_ok, base_dir, dsv41_vision_trainable="none")
    assert hf_passthrough_cli_main([str(exp_full_ok), str(base_dir), "--dsv41-vision-trainable", "projector"]) == 1

    # NEGATIVE (P1-B2R2-02): missing dsv41_vision_trainable in BOTH receipt & caller -> FAIL!
    import shutil as _shutil

    exp_no_scope = tmp_path / "exp_no_scope"
    _shutil.copytree(exp_1a_ok, exp_no_scope)
    r_ns = json.loads((exp_no_scope / HP_RECEIPT).read_text())
    del r_ns["dsv41_vision_trainable"]
    (exp_no_scope / HP_RECEIPT).write_text(json.dumps(r_ns))
    with pytest.raises(ExportIncomplete, match="requires explicit dsv41_vision_trainable"):
        verify_export(exp_no_scope, base_dir)
    assert hf_passthrough_cli_main([str(exp_no_scope), str(base_dir)]) == 1

    # NEGATIVE (P1-B2R2-02): 1-byte tamper of frozen passthrough tensor after export -> verify_export FAILS!
    from safetensors import safe_open as _safe_open

    exp_tampered_after = tmp_path / "exp_tampered_after"
    _shutil.copytree(exp_1a_ok, exp_tampered_after)
    idx_ta = json.loads((exp_tampered_after / "model.safetensors.index.json").read_text())["weight_map"]
    pt_sf = exp_tampered_after / idx_ta["layers.1.engram.embed.weight"]
    with _safe_open(pt_sf, framework="pt") as sf:
        tmap = {k: sf.get_tensor(k).clone() for k in sf.keys()}
    tmap["layers.1.engram.embed.weight"] = tmap["layers.1.engram.embed.weight"] + 1
    save_file(tmap, str(pt_sf))
    with pytest.raises(ExportIncomplete, match="must equal the base changed"):
        verify_export(exp_tampered_after, base_dir, dsv41_vision_trainable="none")

    # REGRESSION CHECK (P1-B2R2-02): non-DSV4.1 model verify_export() & CLI remain 100% backward-compatible!
    other_base = tmp_path / "qwen_base"
    other_base.mkdir()
    (other_base / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    save_file({"model.embed.weight": torch.ones(4, 4, dtype=torch.bfloat16)}, str(other_base / "model.safetensors"))
    other_exp = tmp_path / "qwen_exp"
    other_exp.mkdir()
    save_file({"model.embed.weight": torch.ones(4, 4, dtype=torch.bfloat16) * 2}, str(other_exp / "model.safetensors"))
    (other_exp / HP_RECEIPT).write_text(json.dumps({"passthrough_sha256": {}}))
    rep_other = verify_export(other_exp, other_base)
    assert rep_other["changed"] == 1 and "dsv41_vision_trainable" not in rep_other
    assert hf_passthrough_cli_main([str(other_exp), str(other_base)]) == 0


def test_p1_b2r2_01_real_megatron_sharded_moe_expert_resume_verification_and_load(tmp_path, small_vision_config):
    """P1-B2R2-01: Real Megatron `sharded_state_dict()` with stacked TE grouped-expert keys + PP/VPP offset.

    Proves:
      1. Runtime TE grouped-expert names (`decoder.layers.0.mlp.experts.linear_fc1.weight0..3`) map via
         real Megatron `ShardedTensor` storage keys (`decoder.layers.{g}.mlp.experts.experts.linear_fc1.weight`)
         and PASS `_verify_v41_resume_checkpoint_complete()` + real DCP load!
      2. Real DCP load clears NaN poison from `_v41_resume_strict_overwrite_guard()` and restores exact trained
         visual & `expert_bias_vl` values (Base values cannot survive!).
      3. Dropping 1 visual key, 1 `expert_bias_vl` key, or 1 stacked expert language key fails closed!
    """
    from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor
    import torch.distributed.checkpoint as dcp
    import miles.backends.megatron_utils.checkpoint as ckpt_mod

    class _GroupedExpertsLayer(torch.nn.Module):
        def __init__(self, layer_number: int, num_experts: int = 4):
            super().__init__()
            self.layer_number = layer_number
            self.num_experts = num_experts
            self.mlp = torch.nn.Module()
            self.mlp.router = torch.nn.Module()
            self.mlp.router.register_buffer("expert_bias_vl", torch.full((num_experts,), float(layer_number)))
            self.mlp.experts = torch.nn.Module()
            # Runtime TE grouped-expert naming: linear_fc1.weight0..weight3 (NOT stacked storage name!)
            self.mlp.experts.linear_fc1 = torch.nn.Module()
            for e in range(num_experts):
                self.mlp.experts.linear_fc1.register_parameter(
                    f"weight{e}", torch.nn.Parameter(torch.full((4, 8), float(layer_number * 10 + e), dtype=torch.bfloat16))
                )

    class _ShardedV41Chunk(torch.nn.Module):
        def __init__(self, global_layer_numbers: list[int], with_visual: bool):
            super().__init__()
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList([_GroupedExpertsLayer(ln) for ln in global_layer_numbers])
            if with_visual:
                self.visual = DeepSeekV41Visual(small_vision_config, 16).bfloat16()

        def sharded_state_dict(self):
            sd: dict[str, object] = {}
            for local_i, layer in enumerate(self.decoder.layers):
                g_idx = layer.layer_number - 1
                # Stacked expert storage tensor matching real Base/Megatron DCP schema!
                stacked = torch.stack(
                    [getattr(layer.mlp.experts.linear_fc1, f"weight{e}") for e in range(layer.num_experts)], dim=0
                )
                fc1_key = f"decoder.layers.{g_idx}.mlp.experts.experts.linear_fc1.weight"
                sd[f"decoder.layers.{local_i}.mlp.experts.linear_fc1"] = ShardedTensor.from_rank_offsets(
                    fc1_key, stacked, replica_id=0
                )
                bias_key = f"decoder.layers.{g_idx}.mlp.router.expert_bias_vl"
                sd[f"decoder.layers.{local_i}.mlp.router.expert_bias_vl"] = ShardedTensor.from_rank_offsets(
                    bias_key, layer.mlp.router.expert_bias_vl, replica_id=0
                )
                # Non-tensor TE _extra_state ShardedObject must be ignored by tensor-key check
                sd[f"decoder.layers.{local_i}.mlp.experts._extra_state"] = ShardedObject(
                    key=f"decoder.layers.{g_idx}.mlp.experts.experts.linear_fc1._extra_state",
                    data=b"te-meta",
                    global_shape=(1,),
                    global_offset=(0,),
                    replica_id=0,
                )
            if "visual" in self._modules:
                for v_name, t in self.visual.state_dict().items():
                    v_key = f"visual.{v_name}"
                    sd[v_key] = ShardedTensor.from_rank_offsets(v_key, t, replica_id=0)
            return sd

    # PP stage 0 (global layers 1,2 + visual) and PP stage 1 (global layers 3,4, no visual)
    torch.manual_seed(77)
    s0_trained = _ShardedV41Chunk([1, 2], with_visual=True)
    s1_trained = _ShardedV41Chunk([3, 4], with_visual=False)

    # Save a real DCP checkpoint keyed strictly by Megatron sharded_state_dict() storage keys
    ckpt_dir = tmp_path / "sharded_moe_ckpt" / "iter_0000005"
    ckpt_dir.mkdir(parents=True)
    (tmp_path / "sharded_moe_ckpt" / "latest_checkpointed_iteration.txt").write_text("5\n")
    dcp_payload: dict[str, torch.Tensor] = {}
    for ch in (s0_trained, s1_trained):
        for v in ch.sharded_state_dict().values():
            if isinstance(v, ShardedTensor):
                dcp_payload[v.key] = v.data.detach().clone()
    dcp.save(dcp_payload, checkpoint_id=str(ckpt_dir), no_dist=True)

    # 1. POSITIVE: Fresh chunks (preloaded with DIFFERENT Base values!) pass sharded metadata verification
    #    AND real DCP load clears NaN poison and restores exact trained weights!
    s0_res = _ShardedV41Chunk([1, 2], with_visual=True)
    s1_res = _ShardedV41Chunk([3, 4], with_visual=False)
    with torch.no_grad():
        for p in s0_res.visual.parameters():
            p.fill_(999.0)  # Simulated wire_visual() preloaded Base value
        for ch in (s0_res, s1_res):
            for l in ch.decoder.layers:
                l.mlp.router.expert_bias_vl.fill_(999.0)

    ckpt_mod._verify_v41_resume_checkpoint_complete([s0_res], tmp_path / "sharded_moe_ckpt", None)
    ckpt_mod._verify_v41_resume_checkpoint_complete([s1_res], tmp_path / "sharded_moe_ckpt", None)

    with ckpt_mod._v41_resume_strict_overwrite_guard([s0_res, s1_res]):
        load_targets: dict[str, torch.Tensor] = {}
        for ch in (s0_res, s1_res):
            for v in ch.sharded_state_dict().values():
                if isinstance(v, ShardedTensor):
                    load_targets[v.key] = v.data
        dcp.load(load_targets, checkpoint_id=str(ckpt_dir), no_dist=True)
        # Scatter loaded stacked expert tensor back into runtime weight{e} params
        for ch in (s0_res, s1_res):
            for l in ch.decoder.layers:
                g_idx = l.layer_number - 1
                stacked_loaded = load_targets[f"decoder.layers.{g_idx}.mlp.experts.experts.linear_fc1.weight"]
                with torch.no_grad():
                    for e in range(l.num_experts):
                        getattr(l.mlp.experts.linear_fc1, f"weight{e}").copy_(stacked_loaded[e])

    # Confirm exact trained values restored (NO Base 999.0 survived!)
    for (n1, p1), (n2, p2) in zip(s0_trained.visual.state_dict().items(), s0_res.visual.state_dict().items(), strict=True):
        assert torch.equal(p1, p2), f"Visual param {n1} not restored from DCP"
    assert torch.equal(s1_res.decoder.layers[1].mlp.router.expert_bias_vl, torch.full((4,), 4.0))

    # 2. NEGATIVES: missing 1 visual key, 1 expert_bias_vl key, OR 1 stacked expert key MUST FAIL!
    for drop_key, target_chunk in (
        ("visual.image_start", s0_res),
        ("decoder.layers.2.mlp.router.expert_bias_vl", s1_res),
        ("decoder.layers.3.mlp.experts.experts.linear_fc1.weight", s1_res),
    ):
        miss_dir = tmp_path / f"miss_{drop_key.replace('.', '_')}"
        dcp.save({k: v for k, v in dcp_payload.items() if k != drop_key}, checkpoint_id=str(miss_dir), no_dist=True)
        with pytest.raises(ValueError, match="missing 1 required local model keys"):
            ckpt_mod._verify_v41_resume_checkpoint_complete([target_chunk], miss_dir, None)

    # 3. NEGATIVE: global expert-axis shape mismatch on stacked expert key MUST FAIL!
    bad_shape_dir = tmp_path / "bad_expert_shape"
    bad_payload = dict(dcp_payload)
    bad_payload["decoder.layers.0.mlp.experts.experts.linear_fc1.weight"] = torch.zeros((2, 4, 8), dtype=torch.bfloat16)
    dcp.save(bad_payload, checkpoint_id=str(bad_shape_dir), no_dist=True)
    with pytest.raises(ValueError, match="storage shape/dtype mismatches"):
        ckpt_mod._verify_v41_resume_checkpoint_complete([s0_res], bad_shape_dir, None)


# ── P1-B2-04: global image span bounds check before CP/SP slicing ────────────────────────────────────────


def test_p1_b2_04_cp_global_bounds_check_and_asymmetric_ranks(tmp_path, small_vision_config, monkeypatch):
    pstate = _install_fake_megatron_utils(monkeypatch)
    _write_small_base_config(tmp_path, small_vision_config)
    vis_ref = DeepSeekV41Visual(small_vision_config, 16)
    save_file({k: v.detach().clone() for k, v in vis_ref.state_dict().items()}, str(tmp_path / "model.safetensors"))

    class TinyLangModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_process = True
            self.config = SimpleNamespace(
                hidden_size=16,
                params_dtype=torch.float32,
                sequence_parallel=False,
                v41_image_token_id=99,
            )
            self.embedding = torch.nn.Module()
            self.embedding.word_embeddings = torch.nn.Embedding(128, 16)
            self.embedding.forward = lambda input_ids, position_ids=None: self.embedding.word_embeddings(
                input_ids
            ).transpose(0, 1)

        def forward(self, input_ids=None, decoder_input=None, **kwargs):
            return decoder_input if decoder_input is not None else self.embedding(input_ids=input_ids)

    # CP=2, local_seq_len=8 => global_seq_len=16
    pstate.get_context_parallel_world_size = lambda: 2
    pstate.get_context_parallel_rank = lambda: 0

    m = TinyLangModel()
    wire_visual(m, tmp_path, scope="full", outer_checkpoint=True, data="mixed")
    patches = torch.randn(9, 3, 2, 2)  # 3x3 grid -> span_length(3,3,3) = 4
    grids = torch.tensor([[3, 3]], dtype=torch.long)

    # 1. Completely out-of-range [20, 24) when global_seq_len=16 -> FAIL-CLOSED!
    with pytest.raises(ValueError, match="outside global sequence"):
        m(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), dsv41_patches=patches, dsv41_grids=grids, dsv41_image_positions=torch.tensor([20]))

    # 2. Partially truncated [14, 18) when global_seq_len=16 -> FAIL-CLOSED!
    with pytest.raises(ValueError, match="outside global sequence"):
        m(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), dsv41_patches=patches, dsv41_grids=grids, dsv41_image_positions=torch.tensor([14]))

    # 3. Negative start -1 -> FAIL-CLOSED!
    with pytest.raises(ValueError, match="non-negative"):
        m(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]), dsv41_patches=patches, dsv41_grids=grids, dsv41_image_positions=torch.tensor([-1]))

    # Also test scatter_image_embeddings directly with out-of-range / negative positions under CP=2
    with pytest.raises(ValueError, match="outside the global sequence"):
        scatter_image_embeddings(torch.zeros(8, 1, 16), torch.tensor([20, 21, 22, 23]), torch.zeros(4, 16), cp_rank=0, cp_size=2, local_seq_len=8)
    with pytest.raises(ValueError, match="negative"):
        scatter_image_embeddings(torch.zeros(8, 1, 16), torch.tensor([-1, 0, 1, 2]), torch.zeros(4, 16), cp_rank=0, cp_size=2, local_seq_len=8)

    # 4. Valid asymmetric CP=2 case: image [1,2,3,4] lives ONLY in CP0; CP1 has 0 image tokens -> BOTH ranks PASS!
    pstate.get_context_parallel_rank = lambda: 0
    out0 = m(input_ids=torch.tensor([[1, 99, 99, 99, 99, 6, 7, 8]]), dsv41_patches=patches, dsv41_grids=grids, dsv41_image_positions=torch.tensor([1]))
    assert out0.shape == (8, 1, 16)
    pstate.get_context_parallel_rank = lambda: 1
    out1 = m(input_ids=torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]]), dsv41_patches=patches, dsv41_grids=grids, dsv41_image_positions=torch.tensor([1]))
    assert out1.shape == (8, 1, 16)


# ── P1-B2-05: real rollout.py + get_batch + iter_local_response_rows MBS=1 enforcement ───────────────────


def test_p1_b2_05_real_rollout_get_batch_and_iter_local_response_rows(monkeypatch):
    from miles.backends.training_utils.data import context_parallel as cp_mod
    from miles.backends.training_utils.data import rollout as rollout_mod

    fake_ps = SimpleNamespace(
        tp=SimpleNamespace(size=4, rank=0),
        cp=SimpleNamespace(size=1, rank=0),
        dp=SimpleNamespace(size=1, rank=0),
        effective_dp=SimpleNamespace(size=1, rank=0),
    )
    monkeypatch.setattr(rollout_mod, "get_parallel_state", lambda: fake_ps)
    monkeypatch.setattr(cp_mod, "get_parallel_state", lambda: fake_ps)
    monkeypatch.setattr(rollout_mod.current_platform, "current_device", lambda: torch.device("cpu"))

    def make_raw_rollout():
        return {
            "tokens": [list(range(1, 101)), list(range(1, 10001))],
            "total_lengths": [100, 10000],
            "response_lengths": [10, 10],
            "loss_masks": [[1] * 10, [1] * 10],
        }

    monkeypatch.setattr(
        rollout_mod,
        "process_rollout_data",
        lambda args, ref, **kw: (make_raw_rollout(), None),
    )

    # 1. bshd_per_microbatch_pad=True, MBS=1 -> per-sample [512, 10240] (short sample NOT inflated!)
    args_on = SimpleNamespace(
        qkv_format="bshd",
        micro_batch_size=1,
        use_dynamic_batch_size=False,
        packing_samples=False,
        bshd_per_microbatch_pad=True,
        enable_witness=False,
        data_pad_size_multiplier=128,
        backend=SimpleNamespace(compress_ratios=[2]),
    )
    rd, _ = rollout_mod.get_rollout_data(args_on, None, train_parallel_config=None)
    assert rd["max_seq_lens"] == [512, 10240]

    # Verify real iter_local_response_rows for each MBS=1 micro-batch produces exact response row ranges!
    for i, (exp_pad, exp_total) in enumerate([(512, 100), (10240, 10000)]):
        rows = list(
            cp_mod.iter_local_response_rows(
                num_rows=exp_pad,
                unconcat_tokens=[rd["tokens"][i]],
                total_lengths=[exp_total],
                response_lengths=[10],
                qkv_format="bshd",
                allgather_cp=False,
                max_seq_lens=[exp_pad],
                include_response_indices=True,
            )
        )
        assert len(rows) == 1
        assert rows[0].row_ranges == ((exp_total - 11, exp_total - 1),)

    # 2. bshd_per_microbatch_pad=False preserves legacy [10240, 10240] behavior
    args_off = SimpleNamespace(**{**vars(args_on), "bshd_per_microbatch_pad": False})
    rd_off, _ = rollout_mod.get_rollout_data(args_off, None, train_parallel_config=None)
    assert rd_off["max_seq_lens"] == [10240, 10240]

    # 3. NEGATIVE: bshd_per_microbatch_pad=True with MBS=2 / dynamic / packing / thd -> FAIL-CLOSED!
    for bad_patch in (
        {"micro_batch_size": 2},
        {"use_dynamic_batch_size": True},
        {"packing_samples": True},
        {"qkv_format": "thd"},
    ):
        bad_args = SimpleNamespace(**{**vars(args_on), **bad_patch})
        with pytest.raises(ValueError, match="bshd-per-microbatch-pad"):
            rollout_mod.get_rollout_data(bad_args, None, train_parallel_config=None)

    # 4. NEGATIVE: get_batch() directly rejects heterogeneous max_seq_lens when len(tokens) > 1 (MBS=2)!
    class FakeIter:
        def __init__(self, data):
            self.rollout_data = data

        def get_next(self, keys):
            return {k: self.rollout_data[k] for k in keys if k in self.rollout_data}

    hetero_iter = FakeIter(
        {
            "tokens": [torch.arange(1, 10001, dtype=torch.long), torch.arange(1, 101, dtype=torch.long)],
            "total_lengths": [10000, 100],
            "response_lengths": [10, 10],
            "loss_masks": [torch.ones(10), torch.ones(10)],
            "max_seq_lens": [10240, 512],
        }
    )
    with pytest.raises(ValueError, match="Heterogeneous BSHD max_seq_lens"):
        rollout_mod.get_batch(hetero_iter, ["tokens", "total_lengths", "response_lengths", "loss_masks", "max_seq_lens"], pad_multiplier=128, qkv_format="bshd", allgather_cp=False)


# ── P2-B2-01: multi-image scaling (1 -> 4 -> 12 -> 47) & weakref graph/storage release ──────────────────


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-4),
        (torch.bfloat16, 5e-3, 1e-2),
    ],
)
def test_outer_checkpoint_matches_eager_grads_and_bounds_saved_tensors(small_vision_config, dtype, atol, rtol):
    torch.manual_seed(123)
    eager = DeepSeekV41Visual(small_vision_config, 32, recompute=True, outer_checkpoint=False).to(dtype=dtype)
    outer = DeepSeekV41Visual(small_vision_config, 32, recompute=True, outer_checkpoint=True).to(dtype=dtype)
    outer.load_state_dict(eager.state_dict())

    num_images = 12
    h, w = 6, 6
    patches = torch.randn(num_images * h * w, 3, 2, 2, dtype=dtype)
    grids = torch.tensor([[h, w]] * num_images, dtype=torch.long)

    def run_and_measure_saved_bytes(mod):
        mod.train()
        mod.zero_grad(set_to_none=True)
        seen_storages: dict[tuple[int, int], int] = {}

        def pack_hook(t):
            if isinstance(t, torch.Tensor) and not isinstance(t, torch.nn.Parameter):
                st = t.untyped_storage()
                key = (st.data_ptr(), st.nbytes())
                seen_storages[key] = max(seen_storages.get(key, 0), st.nbytes())
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
            out = mod(patches, grids)
            loss = (out.float() * torch.linspace(0.1, 1.0, out.numel()).view_as(out)).sum()
        saved_bytes = sum(seen_storages.values())
        loss.backward()
        return out.detach(), saved_bytes

    out_eager, bytes_eager = run_and_measure_saved_bytes(eager)
    out_outer, bytes_outer = run_and_measure_saved_bytes(outer)

    torch.testing.assert_close(out_outer.float(), out_eager.float(), atol=atol, rtol=rtol)
    for (n1, p1), (n2, p2) in zip(eager.named_parameters(), outer.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None, n1
        assert torch.isfinite(p2.grad).all() and p2.grad.abs().sum() > 0, n1
        torch.testing.assert_close(p2.grad.float(), p1.grad.float(), atol=atol, rtol=rtol)
    assert bytes_outer < bytes_eager * 0.5


def test_p2_b2_01_outer_checkpoint_scaling_1_to_47_varying_grids_and_graph_release():
    """Scaled-down 1->4->12->47 image scaling with mixed grids + weakref release after backward."""
    cfg = VisionConfig(
        num_hidden_layers=3,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        patch_size=2,
        downsample_ratio=3,
        min_pixels=16,
        max_image_tokens=64,
    )
    eager = DeepSeekV41Visual(cfg, 32, recompute=True, outer_checkpoint=False)
    outer = DeepSeekV41Visual(cfg, 32, recompute=True, outer_checkpoint=True)
    outer.load_state_dict(eager.state_dict())

    grid_cycle = [(3, 3), (6, 6), (6, 9), (3, 6)]
    ratios = []
    for n_img in (1, 4, 12, 47):
        grids_list = [grid_cycle[i % len(grid_cycle)] for i in range(n_img)]
        total_p = sum(h * w for h, w in grids_list)
        patches = torch.randn(total_p, 3, 2, 2)
        grids = torch.tensor(grids_list, dtype=torch.long)

        def measure(mod):
            mod.zero_grad(set_to_none=True)
            storages: dict[tuple[int, int], int] = {}

            def pack(t):
                if isinstance(t, torch.Tensor) and not isinstance(t, torch.nn.Parameter):
                    st = t.untyped_storage()
                    storages[(st.data_ptr(), st.nbytes())] = st.nbytes()
                return t

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                out = mod(patches, grids)
                loss = out.square().sum()
            saved = sum(storages.values())
            loss.backward()
            return saved

        b_e = measure(eager)
        b_o = measure(outer)
        ratios.append(b_o / max(b_e, 1))

    # At 12 and 47 images, outer checkpoint retains < 40% of eager saved activation bytes!
    assert ratios[2] < 0.45 and ratios[3] < 0.40, f"scaling ratios={ratios}"

    # P2-B2R2-01: Track EVERY non-parameter, non-buffer, non-input intermediate saved activation tensor via
    # saved_tensors_hooks weakrefs across repeated fwd/bwd iterations, plus output weakrefs!
    persistent_ids = {id(p) for p in outer.parameters()} | {id(b) for b in outer.buffers()}
    out_refs = []
    intermediate_refs = []
    for _ in range(3):
        outer.zero_grad(set_to_none=True)
        patches = torch.randn(4 * 36, 3, 2, 2)
        grids = torch.tensor([[6, 6]] * 4, dtype=torch.long)
        input_ids = {id(patches), id(grids)}

        def _track_pack(t):
            if isinstance(t, torch.Tensor) and id(t) not in persistent_ids and id(t) not in input_ids:
                intermediate_refs.append(weakref.ref(t))
            return t

        with torch.autograd.graph.saved_tensors_hooks(_track_pack, lambda x: x):
            out = outer(patches, grids)
        out_refs.append(weakref.ref(out))
        loss = out.square().sum()
        loss.backward()
        del out, loss, patches, grids
    gc.collect()
    assert len(intermediate_refs) > 0, "Expected saved_tensors_hooks to capture non-persistent intermediate tensors"
    assert all(r() is None for r in intermediate_refs), "Outer checkpoint retained intermediate saved activation tensor references!"
    assert all(r() is None for r in out_refs), "Outer checkpoint retained output/graph references after backward!"


# ── Cross-boundary CP+TP scatter, mixed text zero-grads, bucket defer, processor null handling ───────────


def test_cp_tp_cross_boundary_scatter_and_gradient_equivalence():
    torch.manual_seed(7)
    global_seq = 32
    cp_size, tp_size = 2, 2
    local_seq = global_seq // cp_size
    sp_len = local_seq // tp_size
    hidden = 8

    positions = torch.tensor([14, 15, 16, 17, 18, 19], dtype=torch.long)
    features = torch.randn(len(positions), hidden, requires_grad=True)
    decoder = torch.randn(global_seq, 1, hidden, requires_grad=True)
    weights = torch.randn(global_seq, 1, hidden)

    global_out = scatter_image_embeddings(decoder, positions, features)
    global_loss = (global_out * weights).sum()
    exp_dec_grad, exp_feat_grad = torch.autograd.grad(global_loss, (decoder, features))

    shard_outs, shard_dec_grads, shard_feat_grads = [], [], []
    for cp_rank in range(cp_size):
        for tp_rank in range(tp_size):
            g_start = cp_rank * local_seq + tp_rank * sp_len
            local_dec = decoder.detach()[g_start : g_start + sp_len].clone().requires_grad_()
            local_feat = features.detach().clone().requires_grad_()
            local_w = weights[g_start : g_start + sp_len]
            out = scatter_image_embeddings(
                local_dec,
                positions,
                local_feat,
                tp_rank=tp_rank,
                tp_size=tp_size,
                sequence_parallel=True,
                cp_rank=cp_rank,
                cp_size=cp_size,
                local_seq_len=local_seq,
            )
            shard_outs.append(out.detach())
            g_dec, g_feat = torch.autograd.grad((out * local_w).sum(), (local_dec, local_feat))
            shard_dec_grads.append(g_dec)
            shard_feat_grads.append(g_feat)

    torch.testing.assert_close(torch.cat(shard_outs, dim=0), global_out.detach(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(torch.cat(shard_dec_grads, dim=0), exp_dec_grad, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(torch.stack(shard_feat_grads).sum(0), exp_feat_grad, atol=1e-5, rtol=1e-4)


def test_zero_grads_for_text_microbatch_and_bucket_defer():
    p_vis1 = torch.nn.Parameter(torch.randn(4, 4))
    p_vis2 = torch.nn.Parameter(torch.randn(4))
    p_lang = torch.nn.Parameter(torch.randn(4, 4))
    hidden = torch.randn(8, 1, 4, requires_grad=True)
    out = _zero_grads_in_tower_backward_order(hidden, [p_vis1, p_vis2])
    torch.testing.assert_close(out, hidden)
    out.square().sum().backward()
    assert p_vis1.grad is not None and torch.count_nonzero(p_vis1.grad) == 0
    assert p_vis2.grad is not None and torch.count_nonzero(p_vis2.grad) == 0
    assert hidden.grad is not None and hidden.grad.abs().sum() > 0

    assert is_dsv41_vision_parameter_name("module.visual.vision.norm.weight")
    assert is_dsv41_vision_parameter_name("visual.image_start")
    assert not is_dsv41_vision_parameter_name("module.decoder.layers.0.mlp.router.weight")

    class FakeGroup:
        def __init__(self, params):
            self.params = set(params)
            self.ddp_config = SimpleNamespace(overlap_grad_reduce=True)
            self.is_last_microbatch = True
            self.is_first_batch = False
            self.grad_reduce_finished = False
            self.grad_reduce_handle = None
            self.param_to_bucket = {p: 0 for p in params}
            self.per_param_grad_ready_counts = {}
            self.golden_per_param_grad_ready_counts = {p: 1 for p in params}
            self.started = False
            self.finished = False

        def start_grad_sync(self, force_all_reduce=False):
            self.started = True

        def finish_grad_sync(self, force_all_reduce=False):
            self.finished = True

    g_vis = FakeGroup([p_vis1, p_vis2])
    g_lang = FakeGroup([p_lang])
    chunk = SimpleNamespace(
        ddp_config=SimpleNamespace(overlap_grad_reduce=True),
        named_parameters=lambda: [("visual.a", p_vis1), ("visual.b", p_vis2), ("decoder.c", p_lang)],
        bucket_groups=[g_vis, g_lang],
        expert_parallel_bucket_groups=[],
    )
    deferred = defer_vision_bucket_groups([chunk])
    assert deferred == ["0:0"]
    assert getattr(g_vis, MARKER, False) is True
    assert getattr(g_lang, MARKER, False) is False
    g_vis.register_grad_ready(p_vis1)
    g_vis.register_grad_ready(p_vis2)
    assert g_vis.started is False
    g_vis.finish_grad_sync()
    assert g_vis.started is True and g_vis.finished is True


def test_processor_null_content_and_string_extract_media():
    proc = object.__new__(DeepSeekV41Processor)
    assert proc.extract_media("plain string prompt") == {"images": []}
    assert proc.extract_media(None) == {"images": []}
    msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]},
    ]
    assert proc.extract_media(msgs) == {"images": []}
    norm = proc.normalize_messages(msgs, None)
    assert norm[1]["content"] == ""
