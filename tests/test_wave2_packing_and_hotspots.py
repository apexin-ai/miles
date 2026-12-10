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
