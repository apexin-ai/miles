"""WS-2 unit tests for DeepSeek-V4.1-Flash-1214 SFT adaptations (0 .cu changes, pure CPU)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miles_plugins.models.deepseek_v4_1.multimodal import (
    _zero_grads_in_tower_backward_order,
    image_positions,
    load_missing_v41_buffers_from_hf,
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
        num_hidden_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=48,
        patch_size=2,
        downsample_ratio=3,
        min_pixels=16,
        max_image_tokens=64,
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
    core.utils = utils
    core.parallel_state = pstate
    meg.core = core
    monkeypatch.setitem(sys.modules, "megatron", meg)
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.utils", utils)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", pstate)
    return pstate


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
    # Leaf is unlimited ("max"), real pod limit lives on parent pod123!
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
    # Effective pod usage = 40 - 10 = 30 GiB -> headroom = 70 GiB (NOT host 3000 GiB!)
    assert avail == 70 * (1 << 30)


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-4),
        (torch.bfloat16, 5e-3, 1e-2),
    ],
)
def test_outer_checkpoint_matches_eager_grads_and_bounds_saved_tensors(small_vision_config, dtype, atol, rtol):
    torch.manual_seed(123)
    eager = DeepSeekV41Visual(small_vision_config, 64, recompute=True, outer_checkpoint=False).to(dtype=dtype)
    outer = DeepSeekV41Visual(small_vision_config, 64, recompute=True, outer_checkpoint=True).to(dtype=dtype)
    outer.load_state_dict(eager.state_dict())

    num_images = 12
    h, w = 6, 6  # 36 patches per image -> 12*36 = 432 patches total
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

        def unpack_hook(t):
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            out = mod(patches, grids)
            loss = (out.float() * torch.linspace(0.1, 1.0, out.numel()).view_as(out)).sum()
        saved_bytes = sum(seen_storages.values())
        loss.backward()
        return out.detach(), saved_bytes

    out_eager, bytes_eager = run_and_measure_saved_bytes(eager)
    out_outer, bytes_outer = run_and_measure_saved_bytes(outer)

    torch.testing.assert_close(out_outer.float(), out_eager.float(), atol=atol, rtol=rtol)
    for (n1, p1), (n2, p2) in zip(eager.named_parameters(), outer.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, n1
        assert torch.isfinite(p2.grad).all() and p2.grad.abs().sum() > 0, n1
        torch.testing.assert_close(p2.grad.float(), p1.grad.float(), atol=atol, rtol=rtol)

    # Outer checkpoint drops per-block saved activation tensors across all 12 images!
    assert bytes_outer < bytes_eager * 0.5, f"outer={bytes_outer} should be << eager={bytes_eager}"


def test_cp_tp_cross_boundary_scatter_and_gradient_equivalence():
    torch.manual_seed(7)
    # Global sequence length 32, CP=2 (local_seq=16), TP=2 (sp_len=8).
    # Single image spans global positions [14..19] -> straddles CP0/CP1 boundary (14,15 in CP0/TP1; 16..19 in CP1/TP0)!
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

    shard_outs = []
    shard_dec_grads = []
    shard_feat_grads = []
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


def test_load_missing_v41_buffers_from_hf_pp_aware_and_fail_closed(tmp_path, small_vision_config, monkeypatch):
    _install_fake_megatron_utils(monkeypatch)

    class FakeRouter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("expert_bias_vl", torch.zeros(4, dtype=torch.float32))
            self.weight = torch.nn.Parameter(torch.ones(4, 4))

    class FakeLayer(torch.nn.Module):
        def __init__(self, layer_number: int):
            super().__init__()
            self.layer_number = layer_number
            self.mlp = torch.nn.Module()
            self.mlp.router = FakeRouter()

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = DeepSeekV41Visual(small_vision_config, 16)
            self.decoder = torch.nn.Module()
            # Simulate PP stage holding global layers 20 & 21 (1-indexed 21 & 22)
            self.decoder.layers = torch.nn.ModuleList([FakeLayer(21), FakeLayer(22)])

    model = FakeModel()
    tensors = {k: v.detach().clone() + 0.25 for k, v in model.visual.state_dict().items()}
    tensors["layers.20.ffn.gate.bias_vl"] = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    tensors["layers.21.ffn.gate.bias_vl"] = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))

    receipt = load_missing_v41_buffers_from_hf([model], tmp_path)
    assert set(receipt) == {"layers.20.ffn.gate.bias_vl", "layers.21.ffn.gate.bias_vl"}
    assert torch.equal(model.decoder.layers[0].mlp.router.expert_bias_vl, tensors["layers.20.ffn.gate.bias_vl"])
    assert torch.equal(model.decoder.layers[1].mlp.router.expert_bias_vl, tensors["layers.21.ffn.gate.bias_vl"])

    # Non-finite fails closed
    bad_dir = tmp_path / "bad_nan"
    bad_dir.mkdir()
    bad_tensors = dict(tensors)
    bad_tensors["layers.20.ffn.gate.bias_vl"] = torch.tensor([float("nan"), 0.0, 0.0, 0.0], dtype=torch.float32)
    save_file(bad_tensors, str(bad_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Non-finite"):
        load_missing_v41_buffers_from_hf([model], bad_dir)

    # Shape mismatch fails closed
    bad_shape_dir = tmp_path / "bad_shape"
    bad_shape_dir.mkdir()
    bad_shape = dict(tensors)
    bad_shape["layers.20.ffn.gate.bias_vl"] = torch.zeros(8, dtype=torch.float32)
    save_file(bad_shape, str(bad_shape_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_missing_v41_buffers_from_hf([model], bad_shape_dir)


def test_wire_visual_phase1a_text_and_phase1b_mixed_cp(tmp_path, small_vision_config, monkeypatch):
    pstate = _install_fake_megatron_utils(monkeypatch)
    vis_ref = DeepSeekV41Visual(small_vision_config, 16)
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "vision_config": {
                    "num_hidden_layers": small_vision_config.num_hidden_layers,
                    "hidden_size": small_vision_config.hidden_size,
                    "num_attention_heads": small_vision_config.num_attention_heads,
                    "intermediate_size": small_vision_config.intermediate_size,
                    "patch_size": small_vision_config.patch_size,
                    "downsample_ratio": small_vision_config.downsample_ratio,
                    "min_pixels": small_vision_config.min_pixels,
                    "max_image_tokens": small_vision_config.max_image_tokens,
                }
            }
        )
    )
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

    # Phase 1A: text-only rejects image tokens
    m1a = TinyLangModel()
    wire_visual(m1a, tmp_path, scope="none", data="text")
    assert all(not p.requires_grad for p in m1a.visual.parameters())
    out_txt = m1a(input_ids=torch.tensor([[1, 2, 3, 4]]))
    assert out_txt.shape == (4, 1, 16)
    with pytest.raises(ValueError, match="vision-data text"):
        m1a(input_ids=torch.tensor([[1, 99, 3, 4]]))

    # Phase 1B: mixed mode allows pure-text micro-batch with zero grads on trainable visual params
    m1b = TinyLangModel()
    wire_visual(m1b, tmp_path, scope="full", outer_checkpoint=True, data="mixed")
    out_mix_txt = m1b(input_ids=torch.tensor([[1, 2, 3, 4]]))
    out_mix_txt.square().sum().backward()
    for p in m1b.visual.parameters():
        assert p.grad is not None and torch.count_nonzero(p.grad) == 0

    # Phase 1B CP=2: 6x6 grid -> span_length(6,6,3) = 8 tokens [2..9]; CP1 holds global [6..11] -> local [0,1,2,3]
    pstate.get_context_parallel_world_size = lambda: 2
    pstate.get_context_parallel_rank = lambda: 1
    m1b.zero_grad(set_to_none=True)
    patches = torch.randn(36, 3, 2, 2)
    grids = torch.tensor([[6, 6]], dtype=torch.long)
    starts = torch.tensor([2], dtype=torch.long)
    out_cp1 = m1b(
        input_ids=torch.tensor([[99, 99, 99, 99, 5, 6]]),
        dsv41_patches=patches,
        dsv41_grids=grids,
        dsv41_image_positions=starts,
    )
    (out_cp1 * torch.ones_like(out_cp1)).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m1b.visual.parameters())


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


def test_hf_base_dtype_and_passthrough_registration():
    from miles.backends.training_utils.weight_update.hf_base_dtype import native_export_dtype
    from miles.backends.training_utils.weight_update.hf_passthrough import hf_export_passthrough
    import miles.backends.megatron_utils.megatron_to_hf.deepseekv4_1  # noqa: F401

    assert native_export_dtype("deepseek_v41", "vision.blocks.0.norm1.weight", "BF16") == "F32"
    assert native_export_dtype("deepseek_v41", "vision.blocks.31.norm2.weight", "BF16") == "F32"
    assert native_export_dtype("deepseek_v41", "vision.norm.weight", "BF16") == "F32"
    assert native_export_dtype("deepseek_v41", "vision.blocks.0.attn.wo.weight", "BF16") is None
    assert native_export_dtype("deepseek_v41", "layers.0.attn_norm.weight", "BF16") is None

    pt = hf_export_passthrough("deepseek_v41", SimpleNamespace())
    assert pt is not None
    assert set(pt.groups) == {"engram_embed", "mtp", "dsa_indexer", "router_bias", "visual"}
    assert pt.groups["engram_embed"].only_if_absent is False
    assert pt.groups["mtp"].only_if_absent is False
    assert pt.groups["visual"].only_if_absent is True


def test_bshd_pad_unit_lcm_divisibility():
    for tp in (1, 2, 4, 8):
        for cp in (1, 2, 4, 8):
            pad_unit = math.lcm(tp * 128, 2 * cp * 2)
            assert 204800 % pad_unit == 0
            for raw_len in (1, 17097, 65535, 131072, 199605):
                padded = (raw_len + pad_unit - 1) // pad_unit * pad_unit
                assert padded >= raw_len
                assert padded % (tp * 128) == 0
                assert padded % cp == 0
                assert (padded // cp) % 2 == 0
