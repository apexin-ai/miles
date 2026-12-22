"""CPU guard/dispatch tests + Stage-2A sm_103a GPU numerical parity tests for Qwen4-35B kernels (K2 + K4)."""

from __future__ import annotations

import os
import re
import types
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from miles.kernels import _arch

KERNELS_ROOT = Path(_arch.__file__).resolve().parent


def _sm103a_available() -> bool:
    return torch.cuda.is_available() and _arch.is_sm103a()


def _strict_gpu_acceptance() -> bool:
    return os.environ.get("MILES_STRICT_GPU_ACCEPTANCE", "0").strip().lower() in ("1", "true", "yes", "on")


def _require_or_skip(cond: bool, msg: str) -> None:
    if not cond:
        if _strict_gpu_acceptance():
            pytest.fail(f"[STRICT-GPU-ACCEPTANCE] {msg}")
        pytest.skip(msg)


# =============================================================================
# 1. Static / Supply-Chain / Symbol-Export Verification (CPU)
# =============================================================================


def test_k2_all_modified_cu_sources_registered_and_export_35b_and_125b_symbols():
    """Every modified .cu is in KERNEL_CU_SOURCES, compute_cu_tree_sha256 is deterministic, and 125B+35B symbols exist."""
    expected_entries = {
        "lib_hc_fused_cuda.so": "hyper_connection/hc_fused_cuda.cu",
        "lib_moe_chunk_sort.so": "moe_router/moe_chunk_sort.cu",
        "lib_moe_topk512.so": "moe_router/moe_topk512_fp32.cu",
        "lib_shared_expert_gate_cuda.so": "moe_router/shared_expert_gate_cuda.cu",
        "lib_gdn_conv1d_split_qkv.so": "gdn_conv/gdn_conv1d_split_qkv_cuda.cu",
    }
    for so_name, rel_cu in expected_entries.items():
        assert _arch.KERNEL_CU_SOURCES[so_name] == rel_cu
        assert (KERNELS_ROOT / rel_cu).is_file()

    _arch.reset_kernel_so_cache()
    sha1 = _arch.compute_cu_tree_sha256()
    _arch.reset_kernel_so_cache()
    sha2 = _arch.compute_cu_tree_sha256()
    assert len(sha1) == 64 and sha1 == sha2

    # Verify every Python _REQ_SYMS entry has an extern "C" definition in its .cu file
    from miles.kernels.hyper_connection import hc_fused_cuda as hcu
    from miles.kernels.moe_router import moe_chunk_sort as mcs
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    hc_cu = (KERNELS_ROOT / "hyper_connection/hc_fused_cuda.cu").read_text(encoding="utf-8")
    for sym in hcu._REQ_SYMS:
        assert re.search(rf"\bint\s+{re.escape(sym)}\s*\(", hc_cu), f"Missing {sym} in hc_fused_cuda.cu"
    assert len(hcu._REQ_SYMS) == 26  # 13 for c2560 + 13 for c2048

    mcs_cu = (KERNELS_ROOT / "moe_router/moe_chunk_sort.cu").read_text(encoding="utf-8")
    for sym in mcs._REQ_SYMS:
        assert re.search(rf"\bint\s+{re.escape(sym)}\s*\(", mcs_cu), f"Missing {sym} in moe_chunk_sort.cu"

    topk_cu = (KERNELS_ROOT / "moe_router/moe_topk512_fp32.cu").read_text(encoding="utf-8")
    for sym in ("launch_moe_topk512_f32", "launch_moe_topk256_f32"):
        assert re.search(rf"\bint\s+{re.escape(sym)}\s*\(", topk_cu), f"Missing {sym} in moe_topk512_fp32.cu"

    seg_cu = (KERNELS_ROOT / "moe_router/shared_expert_gate_cuda.cu").read_text(encoding="utf-8")
    for sym in seg._REQ_SYMS:
        assert re.search(rf"\bint\s+{re.escape(sym)}\s*\(", seg_cu), f"Missing {sym} in shared_expert_gate_cuda.cu"
    assert len(seg._REQ_SYMS) == 6  # 3 for c2560 + 3 for c2048

    gdn_cu = (KERNELS_ROOT / "gdn_conv/gdn_conv1d_split_qkv_cuda.cu").read_text(encoding="utf-8")
    for sym in (
        "launch_gdn_conv1d_split_qkv_fwd_tp4",
        "launch_gdn_conv1d_merge_qkv_bwd_tp4",
        "launch_gdn_conv1d_split_qkv_fwd_v2k",
        "launch_gdn_conv1d_merge_qkv_bwd_v2k",
    ):
        assert re.search(rf"\bint\s+{re.escape(sym)}\s*\(", gdn_cu), f"Missing {sym} in gdn_conv1d_split_qkv_cuda.cu"


# =============================================================================
# 2. CPU Wrapper Dispatch & Guard Tests (K2.1 - K2.5)
# =============================================================================


def test_k2_1_hc_fused_cuda_dispatch_2048_and_2560(monkeypatch):
    from miles.kernels.hyper_connection import hc_fused_cuda as hcu

    calls = []

    class _FakeLib:
        def __getattr__(self, name):
            def _fn(*args):
                calls.append((name, args))
                return 0

            return _fn

    monkeypatch.setattr(hcu, "is_enabled", lambda: True)
    monkeypatch.setattr(hcu, "_get_lib", lambda: _FakeLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))

    for c in (2048, 2560):
        x = torch.zeros((4, 4 * c), dtype=torch.bfloat16)
        assert hcu.can_use_n4(x, 4, c, False) is True
        assert hcu.can_use_n4_c2560(x, 4, c, False) is (c == 2560)
        assert hcu.can_use_n4(x, 2, c, False) is False
        assert hcu.can_use_n4(x.float(), 4, c, False) is False

        w = torch.zeros((4 * c,), dtype=torch.bfloat16)
        winj = torch.zeros((4, 4 * c), dtype=torch.bfloat16)
        mm_f32 = torch.zeros((4, 4 * c), dtype=torch.float32)
        mm_bf16 = torch.zeros((4, 4 * c), dtype=torch.bfloat16)
        rstd = torch.ones((4, 4), dtype=torch.float32)
        hpost = torch.zeros((4, 4), dtype=torch.float32)
        z2 = torch.zeros((4, 4 * c), dtype=torch.float32)
        out = torch.zeros((4, c), dtype=torch.bfloat16)
        dz2_f32 = torch.zeros((4, 4 * c), dtype=torch.float32)
        dz2_bf16 = torch.zeros((4, 4 * c), dtype=torch.bfloat16)
        dx = torch.zeros((4, 4 * c), dtype=torch.bfloat16)
        dw_part = torch.zeros((1, 4 * c), dtype=torch.float32)
        res_out = torch.zeros((4, 4 * c), dtype=torch.bfloat16)

        calls.clear()
        hcu.norm_inject_fwd(x, w, winj, mm_f32, rstd, hpost, 4, 1e-6, True)
        hcu.norm_inject_fwd(x, w, winj, mm_bf16, rstd, hpost, 4, 1e-6, False)
        hcu.gate_mean_fwd(z2, x, w, rstd, out, 4)
        hcu.norm_and_mix_bwd(z2, x, w, rstd, out, mm_f32, dz2_f32, 4)
        hcu.norm_and_mix_bwd(z2, x, w, rstd, out, mm_bf16, dz2_bf16, 4)
        hcu.mix_bwd_only(z2, mm_f32, out, dz2_f32, 4)
        hcu.mix_bwd_only(z2, mm_bf16, out, dz2_bf16, 4)
        hcu.norm_bwd(z2, z2, x, w, rstd, out, dx, dw_part, 4, 4, use_v2=False)
        hcu.norm_bwd(z2, z2, x, w, rstd, out, dx, dw_part, 4, 4, use_v2=True)
        hcu.norm_bwd(z2, z2, x, w, rstd, out, dx, dw_part, 4, 4, use_v2=True, dout_res=x)
        hcu.combine_fwd(x, out, hpost, res_out, 4)
        hcu.combine_bwd(x, out, hpost, out, hpost, 4)

        names = [n for n, _ in calls]
        assert names == [
            f"launch_hc_norm_inject_fwd_n4_c{c}",
            f"launch_hc_norm_inject_fwd_n4_c{c}_bf16",
            f"launch_hc_gate_mean_fwd_n4_c{c}_v2",
            f"launch_hc_norm_and_mix_bwd_n4_c{c}",
            f"launch_hc_norm_and_mix_bwd_n4_c{c}_bf16",
            f"launch_hc_mix_bwd_only_n4_c{c}",
            f"launch_hc_mix_bwd_only_n4_c{c}_bf16",
            f"launch_hc_norm_bwd_n4_c{c}",
            f"launch_hc_norm_bwd_n4_c{c}_v2",
            f"launch_hc_norm_bwd_n4_c{c}_v2_resadd",
            f"launch_hc_combine_fwd_n4_c{c}",
            f"launch_hc_combine_bwd_n4_c{c}",
        ]

    # Unsupported width rejected cleanly
    x_bad = torch.zeros((4, 4 * 1024), dtype=torch.bfloat16)
    assert hcu.can_use_n4(x_bad, 4, 1024, False) is False
    with pytest.raises(ValueError, match="Unsupported HC CUDA width"):
        hcu._infer_c_n4(x_bad)


def test_k2_2_moe_bool_col_sum_dispatch_256_and_512(monkeypatch):
    from miles.kernels.moe_router import moe_chunk_sort as mcs

    dispatched = []

    class _FakeLib:
        def launch_moe_bool_col_sum_256(self, *args):
            dispatched.append(("256", args[2]))
            return 0

        def launch_moe_bool_col_sum_512(self, *args):
            dispatched.append(("512", args[2]))
            return 0

    monkeypatch.setattr(mcs, "_get_lib", lambda: _FakeLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))

    m256 = torch.zeros((1024, 256), dtype=torch.bool)
    m512 = torch.zeros((1024, 512), dtype=torch.bool)
    m128 = torch.zeros((1024, 128), dtype=torch.bool)
    m_small = torch.zeros((512, 256), dtype=torch.bool)

    mcs.fast_bool_col_sum(m256)
    mcs.fast_bool_col_sum(m512)
    out128 = mcs.fast_bool_col_sum(m128)
    out_small = mcs.fast_bool_col_sum(m_small)

    assert dispatched == [("256", 1024), ("512", 1024)]
    assert out128.shape == (128,) and out_small.shape == (256,)


def test_k2_3_moe_router_fast_topk_dispatch_256_and_512(monkeypatch):
    from miles.kernels.moe_router import moe_router_fast as mrf

    dispatched = []

    class _FakeLib:
        def launch_moe_topk256_f32(self, *args):
            dispatched.append(("256", args[3], args[4]))
            return 0

        def launch_moe_topk512_f32(self, *args):
            dispatched.append(("512", args[3], args[4]))
            return 0

    monkeypatch.setattr(mrf, "_load_topk_lib", lambda: _FakeLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))

    s256 = torch.randn((16, 256), dtype=torch.float32)
    s512 = torch.randn((16, 512), dtype=torch.float32)
    s128 = torch.randn((16, 128), dtype=torch.float32)

    mrf.fast_topk(s256, k=8, dim=1)
    mrf.fast_topk(s512, k=10, dim=-1)
    vals128, _ = mrf.fast_topk(s128, k=8, dim=1)

    assert dispatched == [("256", 16, 8), ("512", 16, 10)]
    assert vals128.shape == (16, 8)


def test_k2_4_shared_expert_gate_dispatch_2048_and_2560(monkeypatch):
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    dispatched = []

    class _FakeLib:
        def __getattr__(self, name):
            def _fn(*args):
                dispatched.append(name)
                return 0

            return _fn

    monkeypatch.setattr(seg, "_get_lib", lambda: _FakeLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    for c in (2048, 2560):
        dispatched.clear()
        x = torch.randn((4, c), dtype=torch.bfloat16, requires_grad=True)
        g = torch.full((4, 1), 0.5, dtype=torch.bfloat16, requires_grad=True)
        moe = torch.randn((4, c), dtype=torch.bfloat16, requires_grad=True)

        y1 = seg.fused_shared_gate_mul(x, g)
        y1.backward(torch.ones_like(y1))
        y2 = seg.fused_shared_gate_mul_add(moe, x, g)
        y2.backward(torch.ones_like(y2))

        assert dispatched == [
            f"launch_shared_gate_mul_fwd_c{c}_bf16",
            f"launch_shared_gate_mul_bwd_c{c}_bf16",
            f"launch_shared_gate_mul_add_fwd_c{c}_bf16",
            f"launch_shared_gate_mul_bwd_c{c}_bf16",
        ]

    # Unsupported width falls back to plain PyTorch mul
    dispatched.clear()
    x_other = torch.randn((4, 1024), dtype=torch.bfloat16)
    g_other = torch.full((4, 1), 0.5, dtype=torch.bfloat16)
    out_other = seg.fused_shared_gate_mul(x_other, g_other)
    assert dispatched == []
    assert torch.equal(out_other, x_other * g_other)


def test_k2_5_gdn_conv1d_split_qkv_dispatch_35b_tp1_tp2_tp4_and_125b(monkeypatch):
    from miles.kernels.gdn_conv import gdn_conv1d_split_qkv_cuda as gdn

    dispatched = []

    class _FakeLib:
        def launch_gdn_conv1d_split_qkv_fwd_tp4(self, *args):
            dispatched.append(("fwd_tp4", args[8]))
            return 0

        def launch_gdn_conv1d_merge_qkv_bwd_tp4(self, *args):
            dispatched.append(("bwd_tp4", args[11]))
            return 0

        def launch_gdn_conv1d_split_qkv_fwd_v2k(self, *args):
            dispatched.append(("fwd_v2k", args[8], args[10]))
            return 0

        def launch_gdn_conv1d_merge_qkv_bwd_v2k(self, *args):
            dispatched.append(("bwd_v2k", args[11], args[13]))
            return 0

    monkeypatch.setattr(gdn, "is_enabled", lambda: True)
    monkeypatch.setattr(gdn, "_get_lib", lambda: _FakeLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))

    # Qwen3.8 125B TP=4: gl=4, hl=12, dim=2560
    qkv125 = torch.zeros((1, 16, 2560), dtype=torch.bfloat16, requires_grad=True)
    w125 = torch.zeros((2560, 4), dtype=torch.bfloat16, requires_grad=True)
    q, k, v = gdn.fast_conv1d_split_qkv(qkv125, w125, "silu", None, None, 4, 128, 12, 128)
    assert q.shape == (1, 16, 4, 128) and k.shape == (1, 16, 4, 128) and v.shape == (1, 16, 12, 128)
    (q.sum() + k.sum() + v.sum()).backward()
    assert dispatched == [("fwd_tp4", 16), ("bwd_tp4", 16)]

    # Qwen4-35B TP=1 (gl=16, hl=32, dim=8192), TP=2 (gl=8, hl=16, dim=4096), TP=4 (gl=4, hl=8, dim=2048)
    for gl, hl, dim in ((16, 32, 8192), (8, 16, 4096), (4, 8, 2048)):
        dispatched.clear()
        qkv = torch.zeros((1, 16, dim), dtype=torch.bfloat16, requires_grad=True)
        w = torch.zeros((dim, 4), dtype=torch.bfloat16, requires_grad=True)
        q, k, v = gdn.fast_conv1d_split_qkv(qkv, w, "silu", None, None, gl, 128, hl, 128)
        assert q.shape == (1, 16, gl, 128) and k.shape == (1, 16, gl, 128) and v.shape == (1, 16, hl, 128)
        (q.sum() + k.sum() + v.sum()).backward()
        assert dispatched == [("fwd_v2k", 16, gl), ("bwd_v2k", 16, gl)]

    # Unsupported gl=2 or mismatched dim returns None cleanly
    qkv_bad = torch.zeros((1, 16, 1024), dtype=torch.bfloat16)
    w_bad = torch.zeros((1024, 4), dtype=torch.bfloat16)
    assert gdn.fast_conv1d_split_qkv(qkv_bad, w_bad, "silu", None, None, 2, 128, 4, 128) is None


# =============================================================================
# 3. K4 Adaptive Recompute Calibration & AllReduce_u64 Deduplication (CPU)
# =============================================================================


def test_k4_adaptive_recompute_calibration_125b_zero_regression_and_35b_scaling(monkeypatch):
    from miles.kernels import adaptive_recompute as ar

    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_AUTO_SCALE", raising=False)

    # 1. Qwen3.8 125B (TP=4, SP=True, C=2560, L=48, ffn=640, topk=10): bitwise unchanged!
    cfg_125b = types.SimpleNamespace(
        hidden_size=2560,
        moe_ffn_hidden_size=640,
        moe_router_topk=10,
        num_residual_streams=4,
        tensor_model_parallel_size=4,
        sequence_parallel=True,
        context_parallel_size=1,
        padded_vocab_size=248320,
    )
    a125, m125, t125 = ar._calibrate_per_k_costs(cfg_125b, 48, 0.022, 0.040, 0.42, mtp_active=True)
    assert (a125, m125, t125) == (0.022, 0.040, 0.42)

    # 2. Qwen4-35B TP=2, SP=True (C=2048, L=40, ffn=512, topk=8)
    cfg_35b_tp2 = types.SimpleNamespace(
        hidden_size=2048,
        moe_ffn_hidden_size=512,
        moe_router_topk=8,
        num_residual_streams=4,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        context_parallel_size=1,
        padded_vocab_size=248320,
    )
    a2, m2, t2_unchunked = ar._calibrate_per_k_costs(
        cfg_35b_tp2, 40, 0.022, 0.040, 0.42, mtp_active=True, chunked_lm_head_mtp=False
    )
    a2c, m2c, t2_chunked = ar._calibrate_per_k_costs(
        cfg_35b_tp2, 40, 0.022, 0.040, 0.42, mtp_active=True, chunked_lm_head_mtp=True
    )
    assert abs(a2 - 0.0352) < 1e-6 and abs(m2 - 0.0512) < 1e-6
    assert a2 == a2c and m2 == m2c
    # Chunked LM head removes the ~0.231 GiB/k full-logits term at TP=2
    assert abs((t2_unchunked - t2_chunked) - 1000.0 * (248320 / 2) * 2 / (1 << 30)) < 1e-6
    assert 0.42 < t2_chunked < 0.44

    # 3. Qwen4-35B TP=1, SP=False with chunked LM head + MTP
    cfg_35b_tp1 = types.SimpleNamespace(
        hidden_size=2048,
        moe_ffn_hidden_size=512,
        moe_router_topk=8,
        num_residual_streams=4,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        context_parallel_size=1,
        padded_vocab_size=248320,
    )
    a1, m1, t1_chunked = ar._calibrate_per_k_costs(
        cfg_35b_tp1, 40, 0.022, 0.040, 0.42, mtp_active=True, chunked_lm_head_mtp=True
    )
    assert abs(a1 - 2.0 * a2) < 1e-6
    assert abs(m1 - 2.0 * m2) < 1e-6
    assert abs(t1_chunked - 2.0 * t2_chunked) < 1e-6
    # At T=191.5K on TP=1, 106.0 - t1_chunked * 191.5 < 0 -> safely retains 0 layers (no OOM!)
    assert 106.0 - t1_chunked * 191.5 < 0.0

    # 4. Explicit env overrides always win
    ao, mo, to = ar._calibrate_per_k_costs(
        cfg_35b_tp1, 40, 0.011, 0.022, 0.33,
        env_attn_set=True, env_mlp_set=True, env_transient_set=True,
        mtp_active=True, chunked_lm_head_mtp=True,
    )
    assert (ao, mo, to) == (0.011, 0.022, 0.33)


def test_k4_dedup_subset_process_groups_eliminates_redundant_tp_allreduce(monkeypatch):
    from miles.kernels import adaptive_recompute as ar

    class _FakePG(ar.dist.ProcessGroup):
        def __init__(self, ranks):
            self._ranks = list(ranks)

    ep_pg = _FakePG(range(8))
    tp_pg = _FakePG([0, 1])  # Strict subset of ep_pg when ETP=1, EP=8, TP=2!
    dp_pg = _FakePG([0, 2, 4, 6, 8, 10, 12, 14])  # Cross-node DP not subset of ep_pg

    ps = types.SimpleNamespace(
        get_expert_model_parallel_group=lambda: ep_pg,
        get_tensor_model_parallel_group=lambda: tp_pg,
        get_context_parallel_group=lambda: None,
        get_data_parallel_group=lambda: dp_pg,
    )
    ar._DEDUP_GROUP_CACHE.clear()
    monkeypatch.setattr(ar.dist, "get_world_size", lambda g: len(g._ranks))
    monkeypatch.setattr(ar.dist, "get_process_group_ranks", lambda g: list(g._ranks))

    local_groups = ar._resolve_dedup_groups(ps, ar._GROUP_ORDER_LOCAL)
    assert local_groups == (ep_pg,), "TP subset of EP must be deduplicated out of local collectives"

    dp_groups = ar._resolve_dedup_groups(ps, ar._GROUP_ORDER_DP)
    assert dp_groups == (ep_pg, dp_pg), "Cross-node DP group must remain while TP subset is dropped"
    ar._DEDUP_GROUP_CACHE.clear()


def test_k2_3_topk_reference_contract_and_gdn_t0_reference_cpu():
    """Verify P2-KREV-01 deterministic tie/NaN comparator and P1-KREV-03 GDN T=0 reference shape/grad on CPU."""
    row = torch.tensor([[5.0, 5.0, 5.0, 5.0, float("nan"), float("inf"), float("-inf"), float("nan")]])
    vals, idxs = _ref_deterministic_topk_rows(row, 5)
    assert idxs[0].tolist() == [4, 7, 5, 0, 1]
    assert torch.isnan(vals[0, 0]) and torch.isnan(vals[0, 1]) and torch.isinf(vals[0, 2])
    assert vals[0, 3].item() == 5.0 and vals[0, 4].item() == 5.0

    # GDN T=0 reference path must produce valid empty outputs and zero wgrad for all 4 layouts
    for gl, hl, dim in ((16, 32, 8192), (8, 16, 4096), (4, 8, 2048), (4, 12, 2560)):
        qkv = torch.zeros((1, 0, dim), dtype=torch.float32, requires_grad=True)
        w = torch.randn((dim, 4), dtype=torch.float32, requires_grad=True)
        gv = (hl // gl) * 128
        group_dim = 256 + gv
        mixed = qkv.reshape(1, 0, dim) * (w.sum() * 0)
        q2, k2, v2 = mixed.view(1, 0, gl, group_dim).split([128, 128, gv], dim=-1)
        v2 = v2.reshape(1, 0, hl, 128)
        assert q2.shape == (1, 0, gl, 128) and k2.shape == (1, 0, gl, 128) and v2.shape == (1, 0, hl, 128)
        (q2.sum() + k2.sum() + v2.sum()).backward()
        assert qkv.grad.shape == (1, 0, dim)
        assert torch.all(w.grad == 0)


# =============================================================================
# 4. Stage 2A sm_103a GPU Numerical Parity Tests (auto-skipped on CPU CI)
# =============================================================================

_BOUNDARY_TS = (0, 1, 7, 255, 256, 1025, 32768)


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("C", (2048, 2560))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025, 32768))
@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_gpu_k2_1_hc_fused_cuda_parity(C, T, precision, monkeypatch):
    from miles.kernels.hyper_connection import hc, hc_fused_cuda as hcu

    _require_or_skip(hcu.is_enabled(), "lib_hc_fused_cuda.so not built yet")
    torch.manual_seed(42 + C + T)
    n, R, eps = 4, 256, 1e-6
    x = torch.randn(T, n * C, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n * C, device="cuda", dtype=torch.bfloat16) * 0.1
    wd = torch.randn(R, n * C, device="cuda", dtype=torch.bfloat16) * 0.02
    wu = torch.randn(n * C, R, device="cuda", dtype=torch.bfloat16) * 0.02
    wi = torch.randn(n, n * C, device="cuda", dtype=torch.bfloat16) * 0.02
    dm = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
    dh = torch.randn(T, n, device="cuda", dtype=torch.float32)

    def _run(use_cuda: bool):
        monkeypatch.setenv("MILES_HC_CUDA", "1" if use_cuda else "0")
        xi = x.detach().clone().requires_grad_(True)
        wi_n = w.detach().clone().requires_grad_(True)
        wdi = wd.detach().clone().requires_grad_(True)
        wui = wu.detach().clone().requires_grad_(True)
        wii = wi.detach().clone().requires_grad_(True)
        if T == 0:
            from miles.kernels.hyper_connection.hc_fused_v2 import _HCMixInjectFusedV2
            mix, hp = _HCMixInjectFusedV2.apply(xi, wi_n, wdi, wui, wii, n, eps, precision, None, False)
        else:
            mix, hp = hc.hc_mix_inject(xi, wi_n, wdi, wui, wii, n, eps, matmul_precision=precision, fused=True)
        (mix * dm).sum().add((hp * dh).sum()).backward()
        return mix, hp, xi.grad, wi_n.grad, wdi.grad, wui.grad, wii.grad

    out_ref = _run(False)
    out_cu = _run(True)
    for idx, (a, b) in enumerate(zip(out_cu, out_ref, strict=True)):
        if a is None or b is None:
            assert a is None and b is None, f"HC None-grad mismatch output {idx} C={C} T={T}"
            continue
        torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=2e-2, msg=f"HC mismatch output {idx} C={C} T={T}")


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("C", (2048, 2560))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025, 32768))
def test_gpu_k2_1b_hc_combine_and_resadd_parity(C, T, monkeypatch):
    """P2-KREV-03: verify C=2048/2560 hc_combine fwd/bwd and hc_fused_v2 resadd + save_z2 variants."""
    from miles.kernels.hyper_connection import hc, hc_fused_cuda as hcu
    from miles.kernels.hyper_connection.hc_fused_v2 import _HCMixInjectFusedV2

    _require_or_skip(hcu.is_enabled(), "lib_hc_fused_cuda.so not built yet")
    torch.manual_seed(142 + C + T)
    n, R, eps = 4, 256, 1e-6

    # 1. hc_combine forward + backward parity (C=2048 uses CUDA combine_fwd + combine_bwd)
    x = torch.randn(T, n * C, device="cuda", dtype=torch.bfloat16)
    out_sub = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
    h_post = torch.randn(T, n, device="cuda", dtype=torch.float32) * 0.25
    dy = torch.randn(T, n * C, device="cuda", dtype=torch.bfloat16)

    def _run_combine(use_cuda: bool):
        monkeypatch.setenv("MILES_HC_CUDA", "1" if use_cuda else "0")
        xi = x.detach().clone().requires_grad_(True)
        oi = out_sub.detach().clone().requires_grad_(True)
        hi = h_post.detach().clone().requires_grad_(True)
        y = hc.hc_combine(xi, oi, hi, n)
        (y * dy).sum().backward()
        return y, xi.grad, oi.grad, hi.grad

    c_ref = _run_combine(False)
    c_cu = _run_combine(True)
    for idx, (a, b) in enumerate(zip(c_cu, c_ref, strict=True)):
        torch.testing.assert_close(a.float(), b.float(), atol=2e-2, rtol=2e-2, msg=f"HC combine mismatch {idx} C={C} T={T}")

    # 2. hc_fused_v2 resadd + save_z2=True/False parity (small/medium T)
    if T <= 1025:
        w = torch.randn(n * C, device="cuda", dtype=torch.bfloat16) * 0.1
        wd = torch.randn(R, n * C, device="cuda", dtype=torch.bfloat16) * 0.02
        wu = torch.randn(n * C, R, device="cuda", dtype=torch.bfloat16) * 0.02
        wi = torch.randn(n, n * C, device="cuda", dtype=torch.bfloat16) * 0.02
        res_in = torch.randn(T, n * C, device="cuda", dtype=torch.bfloat16)
        dm = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
        dh = torch.randn(T, n, device="cuda", dtype=torch.float32)
        for save_z2 in (False, True):
            def _run_resadd(use_cuda: bool):
                monkeypatch.setenv("MILES_HC_CUDA", "1" if use_cuda else "0")
                xi = x.detach().clone().requires_grad_(True)
                res_slot = {"dout": res_in.detach().clone()}
                wi_n = w.detach().clone().requires_grad_(True)
                wdi = wd.detach().clone().requires_grad_(True)
                wui = wu.detach().clone().requires_grad_(True)
                wii = wi.detach().clone().requires_grad_(True)
                mix, hp = _HCMixInjectFusedV2.apply(xi, wi_n, wdi, wui, wii, n, eps, "fp32", res_slot, save_z2)
                (mix * dm).sum().add((hp * dh).sum()).backward()
                assert res_slot["dout"] is None, f"res_slot['dout'] was not cleared (use_cuda={use_cuda}, T={T})"
                return mix, hp, xi.grad, wi_n.grad, wdi.grad, wui.grad, wii.grad

            r_ref = _run_resadd(False)
            r_cu = _run_resadd(True)
            for idx, (a, b) in enumerate(zip(r_cu, r_ref, strict=True)):
                if a is None or b is None:
                    assert a is None and b is None, f"HC resadd None-grad mismatch {idx} C={C} T={T}"
                    continue
                torch.testing.assert_close(
                    a.float(), b.float(), atol=2e-2, rtol=2e-2,
                    msg=f"HC resadd(save_z2={save_z2}) mismatch {idx} C={C} T={T}",
                )


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("E", (256, 512))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025, 32768))
def test_gpu_k2_2_bool_col_sum_bit_exact(E, T):
    from miles.kernels.moe_router import moe_chunk_sort as mcs

    _require_or_skip(mcs.is_enabled(), "lib_moe_chunk_sort.so not built yet")
    torch.manual_seed(100 + E + T)
    rmap = torch.rand((T, E), device="cuda") < (8.0 / E)
    ref = rmap.sum(dim=0).long()
    out = mcs.fast_bool_col_sum(rmap)
    assert torch.equal(out, ref)


def _ref_deterministic_topk_rows(rows_cpu: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementing moe_topk's strict total order: NaN > finite, higher value > lower, lower index breaks ties."""
    import math

    vals_out = []
    idx_out = []
    for row in rows_cpu.tolist():
        ranked = sorted(
            range(len(row)),
            key=lambda i: (0 if math.isnan(row[i]) else 1, 0.0 if math.isnan(row[i]) else -row[i], i),
        )[:k]
        vals_out.append([row[i] for i in ranked])
        idx_out.append(ranked)
    return torch.tensor(vals_out, dtype=torch.float32), torch.tensor(idx_out, dtype=torch.long)


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("E,K", ((256, 8), (256, 1), (256, 16), (512, 10)))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025, 32768))
def test_gpu_k2_3_moe_topk_bit_exact(E, K, T):
    from miles.kernels.moe_router import moe_router_fast as mrf

    _require_or_skip(mrf._load_topk_lib() is not None, "lib_moe_topk512.so not built yet")
    torch.manual_seed(200 + E + K + T)
    scores = torch.randn((T, E), device="cuda", dtype=torch.float32)
    # 1. Strictly unique finite rows: exact match against torch.topk on both values and indices
    s_clean = scores.clone().requires_grad_(True)
    v_clean_cu, i_clean_cu = mrf.fast_topk(s_clean, K, dim=1)
    s_clean_ref = scores.clone().requires_grad_(True)
    v_clean_ref, i_clean_ref = torch.topk(s_clean_ref, K, dim=1)
    assert torch.equal(v_clean_cu, v_clean_ref)
    assert torch.equal(i_clean_cu, i_clean_ref)
    if T > 0:
        g = torch.randn_like(v_clean_cu)
        (v_clean_cu * g).sum().backward()
        (v_clean_ref * g).sum().backward()
        assert torch.equal(s_clean.grad, s_clean_ref.grad)

    # 2. P2-KREV-01: explicit deterministic tie/NaN/Inf contract check on edge rows
    if T >= 7:
        edge = scores[:3].clone()
        edge[0, :4] = 5.0
        edge[1, 3] = float("inf")
        edge[1, 17] = float("-inf")
        edge[2, 5] = float("nan")
        edge[2, 130] = float("nan")
        v_cu, i_cu = mrf.fast_topk(edge, K, dim=1)
        v_exp, i_exp = _ref_deterministic_topk_rows(edge.cpu(), K)
        v_cu_cpu, i_cu_cpu = v_cu.cpu(), i_cu.cpu()
        assert torch.equal(torch.isnan(v_cu_cpu), torch.isnan(v_exp))
        assert torch.equal(v_cu_cpu[~torch.isnan(v_cu_cpu)], v_exp[~torch.isnan(v_exp)])
        assert torch.equal(i_cu_cpu, i_exp)
        for r in range(3):
            assert len(set(i_cu_cpu[r].tolist())) == K


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("C", (2048, 2560))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025, 32768))
def test_gpu_k2_4_shared_expert_gate_parity(C, T):
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    _require_or_skip(seg.is_enabled(), "lib_shared_expert_gate_cuda.so not built yet")
    torch.manual_seed(300 + C + T)
    x = torch.randn((T, C), device="cuda", dtype=torch.bfloat16)
    g = torch.sigmoid(torch.randn((T, 1), device="cuda", dtype=torch.bfloat16))
    moe = torch.randn((T, C), device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((T, C), device="cuda", dtype=torch.bfloat16)

    x1, g1, m1 = x.clone().requires_grad_(True), g.clone().requires_grad_(True), moe.clone().requires_grad_(True)
    y1 = seg.fused_shared_gate_mul_add(m1, x1, g1)
    y1.backward(dy)

    x2, g2, m2 = x.clone().requires_grad_(True), g.clone().requires_grad_(True), moe.clone().requires_grad_(True)
    y2 = m2 + (x2.float() * g2.float()).to(torch.bfloat16)
    y2.backward(dy)

    torch.testing.assert_close(y1.float(), y2.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(x1.grad.float(), x2.grad.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(g1.grad.float(), g2.grad.float(), atol=1e-1, rtol=2e-2)


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("gl,hl,dim", ((16, 32, 8192), (8, 16, 4096), (4, 8, 2048), (4, 12, 2560)))
@pytest.mark.parametrize("cu_dtype", (torch.int32, torch.int64))
@pytest.mark.parametrize("T", (0, 1, 7, 255, 256, 1025))
def test_gpu_k2_5_gdn_conv1d_split_qkv_parity(gl, hl, dim, cu_dtype, T):
    from miles.kernels.gdn_conv import gdn_conv1d_split_qkv_cuda as gdn

    _require_or_skip(gdn.is_enabled(), "lib_gdn_conv1d_split_qkv.so not built yet")
    torch.manual_seed(400 + dim + T)
    qkv = torch.randn((1, T, dim), device="cuda", dtype=torch.bfloat16)
    w = torch.randn((dim, 4), device="cuda", dtype=torch.bfloat16) * 0.2
    cu = torch.tensor([0, T // 3, T], device="cuda", dtype=cu_dtype) if T >= 3 else None

    qkv1 = qkv.clone().requires_grad_(True)
    w1 = w.clone().requires_grad_(True)
    q1, k1, v1 = gdn.fast_conv1d_split_qkv(qkv1, w1, "silu", cu, None, gl, 128, hl, 128)
    dq, dk, dv = torch.randn_like(q1), torch.randn_like(k1), torch.randn_like(v1)
    (q1 * dq).sum().add((k1 * dk).sum()).add((v1 * dv).sum()).backward()

    # Exact PyTorch reference per segment (P1-KREV-03: explicit group_dim & autograd-connected T=0 path)
    qkv2 = qkv.clone().requires_grad_(True)
    w2 = w.clone().requires_grad_(True)
    gv = (hl // gl) * 128
    group_dim = 256 + gv
    if T == 0:
        assert q1.shape == (1, 0, gl, 128) and k1.shape == (1, 0, gl, 128) and v1.shape == (1, 0, hl, 128)
        assert qkv1.grad.shape == (1, 0, dim)
        assert torch.all(w1.grad == 0)
        mixed = qkv2.reshape(1, 0, dim) * (w2.sum() * 0)
    else:
        segs = [(0, T)] if cu is None else [(int(cu[i]), int(cu[i + 1])) for i in range(cu.numel() - 1)]
        # Hoist w2.float() outside the segment loop so PyTorch accumulates dw across segments in FP32
        # before a single cast to BF16, matching the CUDA kernel and avoiding per-segment BF16 cancellation.
        w2_f = w2.float()
        parts = []
        for s, e in segs:
            if e <= s:
                continue
            seg_x = qkv2[:, s:e, :].float().transpose(1, 2)  # [1, dim, L]
            seg_x = F.pad(seg_x, (3, 0))
            conv_out = F.conv1d(seg_x, w2_f.unsqueeze(1), groups=dim)
            parts.append(F.silu(conv_out).transpose(1, 2).to(torch.bfloat16))
        mixed = torch.cat(parts, dim=1) if parts else (qkv2.reshape(1, 0, dim) * (w2.sum() * 0))
    q2, k2, v2 = mixed.view(1, T, gl, group_dim).split([128, 128, gv], dim=-1)
    v2 = v2.reshape(1, T, hl, 128)
    (q2 * dq).sum().add((k2 * dk).sum()).add((v2 * dv).sum()).backward()

    torch.testing.assert_close(q1.float(), q2.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k1.float(), k2.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v1.float(), v2.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(qkv1.grad.float(), qkv2.grad.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(w1.grad.float(), w2.grad.float(), atol=5e-2, rtol=5e-2)


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
def test_gpu_strict_acceptance_18_so_and_k2_launcher_hits(monkeypatch):
    """P2-CODE-02: Verify all 18/18 sm_103a .so load cleanly and every K2 CUDA C launcher is hit with rc==0."""
    from miles.kernels.gdn_conv import gdn_conv1d_split_qkv_cuda as gdn
    from miles.kernels.hyper_connection import hc, hc_fused_cuda as hcu
    from miles.kernels.hyper_connection.hc_fused_v2 import _HCMixInjectFusedV2
    from miles.kernels.moe_router import moe_chunk_sort as mcs
    from miles.kernels.moe_router import moe_router_fast as mrf
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    # 1. All 18/18 KERNEL_CU_SOURCES .so libraries must load cleanly on sm_103a
    assert len(_arch.KERNEL_CU_SOURCES) == 18
    for so_name, rel_cu in sorted(_arch.KERNEL_CU_SOURCES.items()):
        cu_path = KERNELS_ROOT / rel_cu
        so_local = cu_path.parent / so_name
        lib = _arch.load_kernel_so(so_local, cu_source_path=cu_path, tag="STRICT-ACCEPT")
        _require_or_skip(lib is not None, f"Failed to load {so_name} ({rel_cu})")

    # 2. Assert every K2 CUDA C launcher is genuinely called (no silent fallback) and returns rc == 0
    dev = torch.device("cuda")
    hits: dict[str, int] = {}

    def _spy(lib_obj, sym: str):
        orig = getattr(lib_obj, sym)
        def _wrapped(*a, **kw):
            hits[sym] = hits.get(sym, 0) + 1
            rc = orig(*a, **kw)
            assert rc == 0, f"{sym} returned rc={rc}"
            return rc
        monkeypatch.setattr(lib_obj, sym, _wrapped)

    hc_lib = hcu._get_lib()
    for sym in (
        "launch_hc_norm_inject_fwd_n4_c2048",
        "launch_hc_gate_mean_fwd_n4_c2048_v2",
        "launch_hc_norm_and_mix_bwd_n4_c2048",
        "launch_hc_norm_bwd_n4_c2048_v2_resadd",
        "launch_hc_combine_fwd_n4_c2048",
        "launch_hc_combine_bwd_n4_c2048",
    ):
        _spy(hc_lib, sym)
    _spy(mcs._get_lib(), "launch_moe_bool_col_sum_256")
    _spy(mrf._load_topk_lib(), "launch_moe_topk256_f32")
    _spy(mrf._load_split_lib(), "launch_split_fp32_to_bf16_hilo")
    _spy(seg._get_lib(), "launch_shared_gate_mul_add_fwd_c2048_bf16")
    _spy(seg._get_lib(), "launch_shared_gate_mul_bwd_c2048_bf16")
    _spy(gdn._get_lib(), "launch_gdn_conv1d_split_qkv_fwd_v2k")
    _spy(gdn._get_lib(), "launch_gdn_conv1d_merge_qkv_bwd_v2k")

    monkeypatch.setenv("MILES_HC_CUDA", "1")
    T, n, C, R = 64, 4, 2048, 256
    x = torch.randn(T, n * C, device=dev, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(n * C, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.1
    wd = torch.randn(R, n * C, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.02
    wu = torch.randn(n * C, R, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.02
    wi = torch.randn(n, n * C, device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.02
    res_slot = {"dout": torch.randn(T, n * C, device=dev, dtype=torch.bfloat16)}
    mix, hp = _HCMixInjectFusedV2.apply(x, w, wd, wu, wi, n, 1e-6, "fp32", res_slot, False)
    hc.hc_combine(x.detach().clone().requires_grad_(True), mix, hp, n).sum().backward()

    mcs.fast_bool_col_sum(torch.rand((2048, 256), device=dev) < (8.0 / 256))
    sc = torch.randn((128, 256), device=dev, dtype=torch.float32)
    mrf.fast_topk(sc, k=8, dim=1)
    mrf._split_fp32_to_bf16_hilo(sc)

    xs = torch.randn((64, 2048), device=dev, dtype=torch.bfloat16, requires_grad=True)
    gs = torch.sigmoid(torch.randn((64, 1), device=dev, dtype=torch.bfloat16)).requires_grad_(True)
    ms = torch.randn((64, 2048), device=dev, dtype=torch.bfloat16, requires_grad=True)
    seg.fused_shared_gate_mul_add(ms, xs, gs).sum().backward()

    qkv = torch.randn((1, 64, 4096), device=dev, dtype=torch.bfloat16, requires_grad=True)
    wg = torch.randn((4096, 4), device=dev, dtype=torch.bfloat16, requires_grad=True) * 0.2
    q, k, v = gdn.fast_conv1d_split_qkv(qkv, wg, "silu", None, None, 8, 128, 16, 128)
    (q.sum() + k.sum() + v.sum()).backward()

    assert len(hits) == 13 and all(v >= 1 for v in hits.values()), f"Missing launcher hits: {hits}"
