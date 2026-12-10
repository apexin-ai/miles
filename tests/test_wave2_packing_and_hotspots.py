"""0-GPU unit tests for Wave 2 Part 2: Short-step packing cap lift & Top hotspot optimizations."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch


def _make_dp_args(*, max_tokens_per_gpu=16384, balance_data=True, lockstep=2):
    return SimpleNamespace(
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=max_tokens_per_gpu,
        allow_partial_train_step=False,
        balance_by_flops=False,
        balance_data=balance_data,
        balance_data_lockstep_group=lockstep,
        micro_batch_size=1,
        hf_checkpoint="",
    )


def test_short_step_pack_cap_reduces_microbatches_and_preserves_samples():
    """W2-PACK-01: Short steps lift packing cap cleanly; heavy steps stay at base cap; exact sample set preserved."""
    from miles.utils.dp_schedule import TrainParallelConfig, build_dp_schedule

    tpc = TrainParallelConfig(
        dp_size=8,
        cp_size=1,
        vpp_size=1,
        microbatch_group_size_per_vp_stage=1,
        independent_dp=False,
        supports_precomputed_schedule=True,
    )
    # Step 0: short step (avg ~250K tok/DP): 1 long row (180K) + 63 short rows (~6K each) -> total ~558K (~70K/DP)
    short_lengths = [180000] + [6000] * 63
    # Step 1: heavy step (avg > 1.2M tok/DP): 64 long rows (160K each)
    heavy_lengths = [160000] * 64
    all_lengths = short_lengths + heavy_lengths
    rollout_indices = list(range(len(all_lengths)))

    args = _make_dp_args(max_tokens_per_gpu=16384)
    with mock.patch.dict(os.environ, {"MILES_SHORT_STEP_PACK_CAP": "0"}, clear=False):
        base_sched = build_dp_schedule(args, tpc, all_lengths, global_batch_size=64, rollout_indices=rollout_indices)

    with mock.patch.dict(
        os.environ,
        {
            "MILES_SHORT_STEP_PACK_CAP": "32768",
            "MILES_SHORT_STEP_AVG_TOKENS_THRESHOLD": "1000000",
        },
        clear=False,
    ):
        opt_sched = build_dp_schedule(args, tpc, all_lengths, global_batch_size=64, rollout_indices=rollout_indices)

    # Short step microbatches must strictly decrease (32K packs ~5 rows/bin instead of ~2 rows/bin)
    assert opt_sched.num_microbatches[0] < base_sched.num_microbatches[0]
    # Heavy step microbatches must remain identical
    assert opt_sched.num_microbatches[1] == base_sched.num_microbatches[1]
    # Exact same global sample set across all DP ranks (0.00e+00 math drift!)
    base_samples = sorted(idx for p in base_sched.partitions for idx in p)
    opt_samples = sorted(idx for p in opt_sched.partitions for idx in p)
    assert opt_samples == base_samples == list(range(len(all_lengths)))


def test_short_step_pack_cap_defaults_opt_in_and_enforces_image_cap_and_scale_invariance():
    """P1-W2-06: Default is opt-in (0), MAX_STEP_TOKENS is scale-invariant, and image cap limits per-bin images."""
    from miles.utils.dp_schedule import TrainParallelConfig, build_dp_schedule

    tpc8 = TrainParallelConfig(
        dp_size=8, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1,
        independent_dp=False, supports_precomputed_schedule=True,
    )
    tpc16 = TrainParallelConfig(
        dp_size=16, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1,
        independent_dp=False, supports_precomputed_schedule=True,
    )
    lengths = [2000] * 64
    rollouts = list(range(64))
    args = _make_dp_args(max_tokens_per_gpu=16384)

    # 1. Default (env unset) MUST NOT override base_cap=16384!
    env_clean = {k: v for k, v in os.environ.items() if not k.startswith("MILES_SHORT_STEP_")}
    with mock.patch.dict(os.environ, env_clean, clear=True):
        s_default = build_dp_schedule(args, tpc8, lengths, global_batch_size=64, rollout_indices=rollouts)
    with mock.patch.dict(os.environ, {"MILES_SHORT_STEP_PACK_CAP": "0"}, clear=False):
        s_off = build_dp_schedule(args, tpc8, lengths, global_batch_size=64, rollout_indices=rollouts)
    assert s_default.num_microbatches == s_off.num_microbatches

    # 2. Scale-invariant MILES_SHORT_STEP_MAX_STEP_TOKENS=100000 (< 128000 total) blocks lift on BOTH DP=8 and DP=16
    with mock.patch.dict(
        os.environ,
        {"MILES_SHORT_STEP_PACK_CAP": "32768", "MILES_SHORT_STEP_MAX_STEP_TOKENS": "100000"},
        clear=False,
    ):
        s8_blocked = build_dp_schedule(args, tpc8, lengths, global_batch_size=64, rollout_indices=rollouts)
        s16_blocked = build_dp_schedule(args, tpc16, lengths, global_batch_size=64, rollout_indices=rollouts)
    with mock.patch.dict(os.environ, {"MILES_SHORT_STEP_PACK_CAP": "0"}, clear=False):
        s16_off = build_dp_schedule(args, tpc16, lengths, global_batch_size=64, rollout_indices=rollouts)
    assert s8_blocked.num_microbatches == s_off.num_microbatches
    assert s16_blocked.num_microbatches == s16_off.num_microbatches

    # 3. Explicit per-bin image count cap (4 imgs/row, cap=8 imgs/bin -> max 2 rows/bin even at 32K token cap!)
    image_counts = [4] * 64
    with mock.patch.dict(
        os.environ,
        {"MILES_SHORT_STEP_PACK_CAP": "32768", "MILES_SHORT_STEP_MAX_IMAGES_PER_BIN": "8"},
        clear=False,
    ):
        s_img = build_dp_schedule(
            args, tpc8, lengths, global_batch_size=64, rollout_indices=rollouts, image_counts=image_counts
        )
    # Every microbatch across every DP rank must have <= 8 images (<= 2 rows of 4 imgs)
    for rank_idx, rank_mbs in enumerate(s_img.micro_batch_indices):
        rank_samples = s_img.partitions[rank_idx]
        for mb in rank_mbs:
            mb_imgs = sum(image_counts[rank_samples[local_i]] for local_i in mb)
            assert mb_imgs <= 8, f"Bin exceeded image cap: {mb_imgs} > 8"
    assert sorted(i for p in s_img.partitions for i in p) == list(range(64))


def test_adaptive_recompute_caches_mem_get_info_per_step():
    """W2-HOT-02: _measure_true_used_mib_and_total_gib calls mem_get_info once per step, not every microbatch."""
    from miles.kernels import adaptive_recompute as ar

    ar._reset_meminfo_cache()
    calls = {"n": 0}
    state = {"res": 100 << 30, "alloc": 95 << 30, "free": 150 << 30, "total": 267 << 30}

    def fake_mem_get_info(dev):
        calls["n"] += 1
        return (state["free"], state["total"])

    fake_dev = SimpleNamespace(type="cuda", index=0)
    with mock.patch.dict(os.environ, {"MILES_ADAPTIVE_RECOMPUTE_CACHE_MEMINFO": "1"}, clear=False), mock.patch.object(
        torch.cuda, "memory_allocated", side_effect=lambda d: state["alloc"]
    ), mock.patch.object(
        torch.cuda, "memory_reserved", side_effect=lambda d: state["res"]
    ), mock.patch.object(
        torch.cuda, "mem_get_info", side_effect=fake_mem_get_info
    ):
        # 10 microbatches with stable reserved memory -> ONLY 1 driver ioctl call!
        for _ in range(10):
            used_mib, total_gib = ar._measure_true_used_mib_and_total_gib(fake_dev)
            assert total_gib == pytest.approx(267.0, rel=1e-3)
            assert used_mib > 0
        assert calls["n"] == 1

        # Reserved memory jumps by > 2 GiB -> fail-closed refresh triggers 1 new call!
        state["res"] += 4 << 30
        ar._measure_true_used_mib_and_total_gib(fake_dev)
        assert calls["n"] == 2

        # Kill-switch=0 restores per-call mem_get_info
        with mock.patch.dict(os.environ, {"MILES_ADAPTIVE_RECOMPUTE_CACHE_MEMINFO": "0"}, clear=False):
            ar._measure_true_used_mib_and_total_gib(fake_dev)
            assert calls["n"] == 3


def test_vision_attn_implementation_selector():
    """W2-HOT-04: ViT selects flash_attention_2 when enabled & available for bf16/fp16, else falls back to sdpa."""
    from miles_plugins.models.qwen3_8_next.vision import _select_vision_attn_impl

    with mock.patch.dict(os.environ, {"MILES_VISION_FLASH_ATTN": "0"}, clear=False):
        assert _select_vision_attn_impl(torch.bfloat16) == "sdpa"

    with mock.patch.dict(os.environ, {"MILES_VISION_FLASH_ATTN": "1"}, clear=False):
        assert _select_vision_attn_impl(torch.float32) == "sdpa"
        # flash_attn is installed in the container image -> bf16/fp16 resolves to flash_attention_2
        assert _select_vision_attn_impl(torch.bfloat16) == "flash_attention_2"


def test_hc_fused_default_gate():
    """W2-HOT-01: Fused HC defaults ON when sm_103a CUDA lib is available unless explicitly disabled."""
    from miles_plugins.models.qwen3_8_next import qwen3_8_next as q38

    with mock.patch("miles.kernels.hyper_connection.hc_fused_cuda.is_enabled", return_value=True):
        with mock.patch.dict(os.environ, {"MILES_HC_FUSED_DEFAULT": "1"}, clear=False):
            assert q38._resolve_hc_fused_enabled(SimpleNamespace(qwen38_hc_fused=False)) is True
        with mock.patch.dict(os.environ, {"MILES_HC_FUSED_DEFAULT": "0"}, clear=False):
            assert q38._resolve_hc_fused_enabled(SimpleNamespace(qwen38_hc_fused=False)) is False
            assert q38._resolve_hc_fused_enabled(SimpleNamespace(qwen38_hc_fused=True)) is True


def test_moe_chunk_sort_wrapper_and_sm103a_artifact():
    """W2-HOT-03: Verify moe_chunk_sort CUDA wrapper API and compiled sm_103a .so symbol/SHA match."""
    import ctypes
    from pathlib import Path
    from miles.kernels import _arch as loader
    from miles.kernels.moe_router import moe_chunk_sort

    assert hasattr(moe_chunk_sort, "_cuda_sort_chunks_by_map")
    assert hasattr(moe_chunk_sort, "maybe_install")
    sha16 = loader.cu_tree_sha16()
    assert sha16 == "c3fd02e989421d85"

    # Check either /work or /root/shared_data/zhoujunwei mount for prebuilt sm_103a artifact matching current tree SHA
    candidates = [
        Path(f"/work/qwen38/libs/qwen38-sm103a-kernels-by-sha/{sha16}"),
        Path(f"/root/shared_data/zhoujunwei/qwen38/libs/qwen38-sm103a-kernels-by-sha/{sha16}"),
    ]
    artifact_dir = next((p for p in candidates if p.is_dir()), None)
    if artifact_dir is not None:
        so_path = artifact_dir / "lib_moe_chunk_sort.so"
        assert so_path.is_file(), f"Missing {so_path}"
        lib = ctypes.CDLL(str(so_path))
        assert hasattr(lib, "launch_moe_sort_chunks_by_map")
        assert hasattr(lib, "launch_moe_make_chunk_sort_map")
        assert hasattr(lib, "launch_moe_make_row_id_map")
        assert (artifact_dir / "lib_hc_fused_cuda.so").is_file()


def test_hc_weight_f32_cache_defaults_off():
    """P0-W2-05: MILES_HC_WEIGHT_F32_CACHE must default OFF ('0') to prevent stale cached weights."""
    from miles.kernels.hyper_connection import hc_fused_v2

    env_no_cache = {k: v for k, v in os.environ.items() if k != "MILES_HC_WEIGHT_F32_CACHE"}
    with mock.patch.dict(os.environ, env_no_cache, clear=True):
        w = torch.randn(4, 4, dtype=torch.bfloat16)
        assert hc_fused_v2._get_hc_weights_f32(w, w, None) is None


def test_moe_chunk_sort_rejects_bad_shapes_and_devices():
    """P1-W2-04: _cuda_sort_chunks_by_map validates inp/row_id_map/probs shapes and falls back cleanly."""
    from miles.kernels.moe_router import moe_chunk_sort

    fallback_calls = []

    def fake_orig(inp, row_id_map, probs, num_tokens, hidden_size, is_forward):
        fallback_calls.append((tuple(inp.shape), row_id_map.numel(), None if probs is None else tuple(probs.shape)))
        return "fallback", None

    fake_lib = mock.MagicMock()
    with mock.patch.object(moe_chunk_sort, "_ORIG_SORT_CHUNKS", fake_orig), mock.patch.object(
        moe_chunk_sort, "_get_lib", return_value=fake_lib
    ):
        # 1. Wrong inp ndim (3D instead of 2D)
        out, _ = moe_chunk_sort._cuda_sort_chunks_by_map(
            torch.zeros(2, 4, 16, dtype=torch.bfloat16), torch.zeros(8, dtype=torch.int32), None, 8, 16, True
        )
        assert out == "fallback"
        # 2. Mismatched inp shape vs (num_tokens, hidden_size)
        out, _ = moe_chunk_sort._cuda_sort_chunks_by_map(
            torch.zeros(4, 16, dtype=torch.bfloat16), torch.zeros(8, dtype=torch.int32), None, 8, 16, True
        )
        assert out == "fallback"
        # 3. Short row_id_map
        out, _ = moe_chunk_sort._cuda_sort_chunks_by_map(
            torch.zeros(8, 16, dtype=torch.bfloat16), torch.zeros(4, dtype=torch.int32), None, 8, 16, True
        )
        assert out == "fallback"
        # 4. 2D probs (must be 1D of length num_tokens)
        out, _ = moe_chunk_sort._cuda_sort_chunks_by_map(
            torch.zeros(8, 16, dtype=torch.bfloat16),
            torch.zeros(8, dtype=torch.int32),
            torch.zeros(8, 2, dtype=torch.float32),
            8,
            16,
            True,
        )
        assert out == "fallback"
    assert len(fallback_calls) == 4
    fake_lib.launch_moe_sort_chunks_by_map.assert_not_called()


def test_vision_flash_attn_probe_fallback():
    """P1-W2-05: _select_vision_attn_impl falls back to sdpa when CUDA runtime probe fails."""
    from miles_plugins.models.qwen3_8_next import vision as vis

    fake_cuda_dev = SimpleNamespace(type="cuda", index=0)
    with mock.patch.dict(os.environ, {"MILES_VISION_FLASH_ATTN": "1"}, clear=False), mock.patch.object(
        torch.cuda, "is_available", return_value=True
    ):
        with mock.patch.object(vis, "_probe_vision_flash_attn", return_value=False):
            assert vis._select_vision_attn_impl(torch.bfloat16, device=fake_cuda_dev, head_dim=72) == "sdpa"
        with mock.patch.object(vis, "_probe_vision_flash_attn", return_value=True):
            assert vis._select_vision_attn_impl(torch.bfloat16, device=fake_cuda_dev, head_dim=72) == "flash_attention_2"


def test_adaptive_recompute_uses_current_device_when_index_none():
    """P2-W2-02: dev.index is None keys _MEMINFO_CACHE on torch.cuda.current_device(), not hardcoded 0."""
    from miles.kernels import adaptive_recompute as ar

    ar._MEMINFO_CACHE.clear()
    ar._reset_meminfo_cache()
    fake_dev = SimpleNamespace(type="cuda", index=None)
    with mock.patch.dict(os.environ, {"MILES_ADAPTIVE_RECOMPUTE_CACHE_MEMINFO": "1"}, clear=False), mock.patch.object(
        torch.cuda, "current_device", return_value=3
    ), mock.patch.object(
        torch.cuda, "memory_allocated", return_value=10 << 30
    ), mock.patch.object(
        torch.cuda, "memory_reserved", return_value=12 << 30
    ), mock.patch.object(
        torch.cuda, "mem_get_info", return_value=(200 << 30, 267 << 30)
    ):
        ar._measure_true_used_mib_and_total_gib(fake_dev)
        assert 3 in ar._MEMINFO_CACHE
        assert 0 not in ar._MEMINFO_CACHE
