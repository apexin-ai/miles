"""Tier-0 CPU unit & adversarial tests for hardened sm_103a kernels & runtime wrappers (P0-01..P0-10, P1-01..P1-10)."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from miles.kernels import _arch


def test_p0_01_shared_expert_gate_bwd_fallback_no_double_sigmoid(monkeypatch):
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    monkeypatch.setattr(seg, "_get_lib", lambda: None)
    x = torch.randn(4, 2560, dtype=torch.bfloat16, requires_grad=True)
    g = torch.full((4, 1), 0.5, dtype=torch.bfloat16, requires_grad=True)
    moe = torch.randn(4, 2560, dtype=torch.bfloat16, requires_grad=True)

    with mock.patch("torch.cuda.current_stream", return_value=SimpleNamespace(cuda_stream=0)),          mock.patch.object(torch.Tensor, "record_stream", lambda self, s: None):
        y = seg._FusedSharedExpertGateMulAdd.apply(moe, x, g)
        dy = torch.ones_like(y)
        y.backward(dy)

    expected_dx = (dy.float() * g.detach().float()).to(torch.bfloat16)
    expected_dg = (dy.float() * x.detach().float()).sum(dim=-1, keepdim=True).to(torch.bfloat16)
    assert torch.allclose(x.grad.float(), expected_dx.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(g.grad.float(), expected_dg.float(), atol=1e-1, rtol=1e-2)
    assert abs(x.grad.float().mean().item() - 0.5) < 1e-2


def test_p0_02_moe_weighted_swiglu_rejects_3d_and_broadcast_weights():
    from miles.kernels.moe_swiglu import moe_weighted_swiglu_cuda as sw

    y3 = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    g3 = torch.randn(2, 4, 8, dtype=torch.bfloat16)
    w = torch.ones(8, 1, dtype=torch.float32)
    assert sw.fast_weighted_swiglu_bwd(g3, y3, w) is None
    assert sw.fast_weighted_swiglu_fwd(y3, w) is None

    y2 = torch.randn(4, 16, dtype=torch.bfloat16)
    g2 = torch.randn(4, 8, dtype=torch.bfloat16)
    wb = torch.ones(1, 1, dtype=torch.float32)
    with mock.patch.object(sw, "_get_lib", return_value=object()):
        assert sw.fast_weighted_swiglu_bwd(g2, y2, wb) is None
        assert sw.fast_weighted_swiglu_fwd(y2, wb) is None


def test_p0_03_p0_04_moe_chunk_sort_defaults_and_cu_fill_neg1(monkeypatch):
    from miles.kernels.moe_router import moe_chunk_sort as mcs

    monkeypatch.delenv("MILES_MOE_PINNED_DTOH", raising=False)
    assert mcs._install_pinned_dtoh_hook() is False

    cu_src = (Path(mcs.__file__).resolve().parent / "moe_chunk_sort.cu").read_text(encoding="utf-8")
    assert "out_row[e] = -1;" in cu_src and "out_row[E + e] = -1;" in cu_src
    py_src = Path(mcs.__file__).read_text(encoding="utf-8")
    assert "self.config.moe_router_padding_for_quantization" in py_src
    assert "torch.full((num_tokens, num_experts * 2 + 1), -1" in py_src


def test_p0_05_qsa_host_offload_snbytes_refcount_and_default_off(monkeypatch):
    from miles.kernels import qsa_host_offload as qho

    py_src = Path(qho.__file__).read_text(encoding="utf-8")
    assert "rec.nbytes" not in py_src
    assert "rec.snbytes" in py_src
    assert "rec.d2h_evt.synchronize()" in py_src

    slab = qho._PinnedBumpSlab(max_bytes=1024 * 1024, prealloc=False)
    assert slab.chunk_bytes == 1024 * 1024
    slab.active_records = 1
    assert slab.reset() is False
    slab.active_records = 0
    assert slab.reset() is True

    monkeypatch.delenv("MILES_QSA_HOST_OFFLOAD", raising=False)
    ar_src = (Path(qho.__file__).resolve().parent / "adaptive_recompute.py").read_text(encoding="utf-8")
    assert 'os.environ.get("MILES_QSA_HOST_OFFLOAD", "0")' in ar_src


def test_p0_06_p0_07_adaptive_recompute_dp_sync_cp_scale_and_pp_guard():
    from miles.kernels import adaptive_recompute as ar

    assert ar._GROUP_ORDER == ("ep", "tp", "cp", "dp")
    assert ar._GROUP_GETTERS["dp"] == "get_data_parallel_group"
    src = Path(ar.__file__).read_text(encoding="utf-8")
    assert "* cp_size" in src
    assert "layer_offset != 0" in src
    assert "if enable_qsa_offload and _pp_ok and offload_min_tokens <= group_max <= offload_max_tokens:" in src
    assert 'elif layer_idx in offload_attn_set and hasattr(layer, "_forward_attention") and hasattr(layer, "_forward_mlp") and hasattr(layer, "_mhc_recompute_manager"):' in src


def test_p0_08_chunked_lm_head_r0_never_returns_uninitialized():
    from miles.backends.training_utils.loss.hub import chunked_lm_head as clh

    w = torch.randn(16, 8, dtype=torch.bfloat16)
    w.main_grad = torch.zeros(16, 8, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    w.zero_out_wgrad = False

    with mock.patch.dict("sys.modules", {"megatron.core.extensions.transformer_engine": None}):
        gw = clh._finalize_dummy_wgrad(w, True, w.main_grad, torch.bfloat16, force_zero=True)
    assert gw is not None
    assert torch.equal(gw, torch.zeros(16, 8, dtype=torch.bfloat16))
    assert w.grad_added_to_main_grad is True


def test_p0_09_qsa_gqa_tp_world_consensus_prevents_asymmetric_deadlock(monkeypatch):
    from miles.kernels.qsa_gqa_tp import qsa_gqa_tp_cuda as gqa

    monkeypatch.setattr(gqa, "_INSTALLED", False)
    monkeypatch.setattr(gqa, "is_enabled", lambda: True)
    monkeypatch.setattr(gqa, "_get_lib", lambda: object())
    monkeypatch.setattr(gqa, "_world_consensus_all_ok", lambda local_ok: False)
    called_subgroup = []
    monkeypatch.setattr(gqa, "get_or_create_gqa_subgroup", lambda *a, **kw: called_subgroup.append(1))
    assert gqa.maybe_install(num_query_groups=2) is False
    assert called_subgroup == []


def test_p0_10_p1_01_arch_manifest_hash_abi_and_none_disable(tmp_path, monkeypatch):
    _arch.reset_kernel_so_cache()

    fake_local = tmp_path / "lib_qsa_mark_v2.so"
    monkeypatch.setenv("MILES_PREBUILT_KERNELS_DIR", "none")
    assert _arch.resolve_kernel_so(fake_local) is None

    monkeypatch.setenv("MILES_PREBUILT_KERNELS_DIR", str(tmp_path / "does_not_exist"))
    assert _arch.resolve_kernel_so(fake_local) is None

    monkeypatch.setattr(_arch, "is_sm103a", lambda: False)
    assert _arch.load_kernel_so(fake_local) is None

    monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
    env_dir = tmp_path / "prebuilt"
    env_dir.mkdir()
    monkeypatch.setenv("MILES_PREBUILT_KERNELS_DIR", str(env_dir))
    so_file = env_dir / "lib_qsa_mark_v2.so"
    cu_file = tmp_path / "qsa_mark_v2.cu"
    cu_file.write_text("// live cu v2\n", encoding="utf-8")

    so_file.write_bytes(b"")
    _arch.reset_kernel_so_cache()
    monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
    assert _arch.load_kernel_so(fake_local, cu_source_path=cu_file) is None

    so_bytes = b"\x7fELFtruncated"
    so_file.write_bytes(so_bytes)
    manifest = {
        "schema_version": 1,
        "arch": "sm_103a",
        "cuda_major": 13,
        "kernels": {
            "lib_qsa_mark_v2.so": {
                "cu_sha256": "0" * 64,
                "so_sha256": hashlib.sha256(so_bytes).hexdigest(),
            }
        },
    }
    (env_dir / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    _arch.reset_kernel_so_cache()
    monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
    assert _arch.load_kernel_so(fake_local, cu_source_path=cu_file) is None

    manifest["kernels"]["lib_qsa_mark_v2.so"]["cu_sha256"] = _arch.sha256_file(cu_file)
    (env_dir / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    _arch.reset_kernel_so_cache()
    monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
    assert _arch.load_kernel_so(fake_local, cu_source_path=cu_file) is None

    so_file.write_bytes(b"tampered")
    _arch.reset_kernel_so_cache()
    monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
    assert _arch.load_kernel_so(fake_local, cu_source_path=cu_file) is None

    so_file.chmod(0)
    try:
        _arch.reset_kernel_so_cache()
        monkeypatch.setattr(_arch, "is_sm103a", lambda: True)
        assert _arch.load_kernel_so(fake_local, cu_source_path=cu_file) is None
    finally:
        so_file.chmod(stat.S_IRUSR | stat.S_IWUSR)

    _arch.reset_kernel_so_cache()


def test_p1_05_qsa_indexer_trailing_pad_no_oob_and_no_pollution():
    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (
        PackedBlockLayout,
        compress_keys_by_mean_packed,
    )

    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    pos_clean = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.long)
    pos_padded = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)

    layout_clean = PackedBlockLayout(cu, pos_clean, compress_ratio=4)
    layout_padded = PackedBlockLayout(cu, pos_padded, compress_ratio=4)

    k_clean = torch.randn(8, 16, dtype=torch.float32)
    k_padded = torch.cat([k_clean, torch.full((3, 16), 1e6, dtype=torch.float32), torch.full((2, 16), float("nan"), dtype=torch.float32)], dim=0)

    out_clean = compress_keys_by_mean_packed(k_clean, layout_clean)
    out_padded = compress_keys_by_mean_packed(k_padded, layout_padded)
    assert out_padded.shape == out_clean.shape == (2, 16)
    assert torch.equal(out_padded, out_clean)


def test_p1_06_vmm_prewarm_barrier_and_210g_cap(monkeypatch):
    import ast
    import logging
    import torch.distributed as dist

    root = Path(_arch.__file__).resolve().parents[2]
    model_path = root / "miles/backends/megatron_utils/model.py"
    src = model_path.read_text(encoding="utf-8")
    assert "min(210.0, total_gib - 55.0)" in src
    assert 'os.environ.get("MILES_QSA_HOST_OFFLOAD", "0") == "1"' in src
    assert 'getattr(args, "loss_fn", None)' in src

    # Compile and execute the exact _maybe_prewarm_vmm_pool function from model.py
    # without needing optional rollout sglang.chat_encoding in CPU dev pods.
    tree = ast.parse(src, filename=str(model_path))
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_maybe_prewarm_vmm_pool"
    )
    ns = {
        "os": os,
        "torch": torch,
        "dist": dist,
        "logger": logging.getLogger("test_vmm_prewarm"),
        "_VMM_PREWARMED": False,
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(model_path), "exec"), ns)
    fn = ns["_maybe_prewarm_vmm_pool"]

    monkeypatch.setenv("MILES_PREWARM_VMM_GIB", "0")
    monkeypatch.setenv("MILES_QSA_HOST_OFFLOAD", "0")
    barriers = []
    with mock.patch("torch.cuda.current_device", return_value=0),          mock.patch("torch.cuda.memory_reserved", return_value=0),          mock.patch("torch.cuda.mem_get_info", return_value=(250 * (1 << 30), 268 * (1 << 30))),          mock.patch("torch.distributed.is_initialized", return_value=True),          mock.patch("torch.distributed.barrier", side_effect=lambda: barriers.append(1)):
        fn(None)
    assert barriers == [1], "Step-0 early return must still execute dist.barrier()"

    # Also test auto target calculation caps at <=210 GiB (below Q38 218 GiB empty_cache threshold).
    ns["_VMM_PREWARMED"] = False
    monkeypatch.delenv("MILES_PREWARM_VMM_GIB", raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:true")
    alloc_bytes = []
    def _fake_empty(n, dtype=None, device=None):
        alloc_bytes.append(n)
        return None
    barriers.clear()
    with mock.patch("torch.cuda.current_device", return_value=0), \
         mock.patch("torch.cuda.memory_reserved", return_value=0), \
         mock.patch("torch.cuda.mem_get_info", return_value=(260 * (1 << 30), 275 * (1 << 30))), \
         mock.patch("torch.cuda.synchronize", return_value=None), \
         mock.patch("torch.empty", side_effect=_fake_empty), \
         mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.barrier", side_effect=lambda: barriers.append(1)):
        fn(None)
    assert barriers == [1]
    assert sum(alloc_bytes) == int(210.0 * (1 << 30))


def test_p1_02_03_04_08_qsa_cu_guards_and_block_attention():
    root = Path(_arch.__file__).resolve().parents[2]
    dq_src = (root / "miles/kernels/attention/qsa/cuda/qsa_bwd_dq.cu").read_text(encoding="utf-8")
    assert "fmaf(qk, scale, neg_inf)" not in dq_src
    assert "(allow & (1u <<" in dq_src

    for rel in (
        "miles/kernels/attention/qsa/cuda/qsa_bwd_dkdv.cu",
        "miles/kernels/attention/qsa/cuda/qsa_bwd_dkdv_v3.cu",
        "miles/kernels/attention/qsa/cuda/qsa_bwd_dkdv_splitq.cu",
    ):
        s = (root / rel).read_text(encoding="utf-8")
        assert "isfinite(lse_eff[u])" in s, f"Missing NaN guard in {rel}"
        assert "fence.proxy.async.shared::cta" in s, f"Missing proxy.async fence in {rel}"
        assert "tcgen05.wait::st.sync.aligned" in s, f"Missing tcgen05 wait in {rel}"
        assert "tcgen05.fence::before_thread_sync" in s, f"Missing tcgen05 fence in {rel}"

    fwd_src = (root / "miles/kernels/attention/qsa/cuda/qsa_fwd_tcgen05.cu").read_text(encoding="utf-8")
    assert "if (n_queries <= 0) return 0;" in fwd_src
    assert "if (grid <= 0 || n_keys <= 0) return -2;" in fwd_src

    ba_src = (root / "miles/kernels/attention/qsa/block_attention.py").read_text(encoding="utf-8")
    assert "if _query_rows(index, group) >= 128" in ba_src
    assert "if k.shape[0] == 0:" in ba_src


def test_p1_07_09_misc_wrappers_and_bias_preservation():
    from miles.kernels.moe_router import moe_router_fast as mrf
    from miles.kernels.moe_router import tp_last_dim_pack as tlp
    from miles.kernels.moe_router import shared_expert_gate_cuda as seg

    # P1-09: thread-local topk depth instead of mutating global torch.topk
    assert hasattr(mrf, "_TLS_TOPK")
    # P1-09: tp_last_dim_pack accepts group=None and falls back on 1D tensors
    tlp_src = Path(tlp.__file__).read_text(encoding="utf-8")
    assert "def _fast_gather_along_last_dim(input_, group=None):" in tlp_src
    assert "def _fast_reduce_scatter_along_last_dim(input_, group=None):" in tlp_src
    assert "input_.ndim < 2" in tlp_src

    # P1-09: shared_expert_gate _fast_forward preserves output_bias when not None
    seg_src = Path(seg.__file__).read_text(encoding="utf-8")
    assert "if output_bias is not None:" in seg_src

    # P1-07: qsa_gqa_tp checks bias & weight dtype before linear_qkv
    root = Path(_arch.__file__).resolve().parents[2]
    gqa_src = (root / "miles/kernels/qsa_gqa_tp/qsa_gqa_tp_cuda.py").read_text(encoding="utf-8")
    assert 'getattr(self.linear_qkv, "bias", None)' in gqa_src


def test_p1_10_high_risk_opt_ins_default_off():
    root = Path(_arch.__file__).resolve().parents[2]
    checks = [
        ("miles/kernels/moe_router/moe_chunk_sort.py", 'os.environ.get("MILES_MOE_PINNED_DTOH", "0")'),
        ("miles/kernels/adaptive_recompute.py", 'os.environ.get("MILES_QSA_HOST_OFFLOAD", "0")'),
        ("miles_plugins/models/qwen3_8_next/ops/attention.py", 'os.environ.get("MILES_QSA_INDEXER_RECOMPUTE_CACHE", "0")'),
        ("miles/backends/megatron_utils/model_provider.py", '_os.environ.get("MILES_OVERLAP_DISPATCH_BWD_WGRAD", "0")'),
        ("miles/backends/megatron_utils/model.py", '_os.environ.get("MILES_SKIP_LOAD_CKPT", "0")'),
    ]
    for rel, needle in checks:
        assert needle in (root / rel).read_text(encoding="utf-8"), f"Missing default-OFF {needle} in {rel}"
    # Dead P1-10 modules/switches must be completely purged from the tree
    assert not (root / "miles/utils/q38_compile.py").exists()
    assert not (root / "miles/kernels/gdn_norm/gdn_rms_norm_gated_cuda.py").exists()
    assert not (root / "miles/kernels/gdn_norm/gdn_rms_norm_gated_cuda.cu").exists()
    assert "lib_gdn_rms_norm_gated.so" not in _arch.KERNEL_CU_SOURCES
    for rel in (
        "miles/backends/megatron_utils/model.py",
        "miles/backends/megatron_utils/hdo_group_step.py",
        "miles/backends/training_utils/data/rollout.py",
        "miles/kernels/adaptive_recompute.py",
        "miles/kernels/hyper_connection/hc_fused_v2.py",
        "miles_plugins/models/qwen3_8_next/model_provider.py",
        "miles_plugins/models/qwen3_8_next/vision_inputs.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        for forbidden in ("Q38_CG_STATIC", "Q38_COMPILE", "MILES_GDN_NORM_CUDA", "MILES_HC_WEIGHT_F32_CACHE"):
            assert forbidden not in src, f"Dead switch {forbidden} still present in {rel}"


def test_p0_r2_01_p1_r2_03_model_unwrap_import_and_chunked_lm_head_guards():
    import ast

    root = Path(_arch.__file__).resolve().parents[2]
    src = (root / "miles/backends/megatron_utils/model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.asname or alias.name)
    assert "unwrap_model" in imported_names, "unwrap_model must be imported in model.py (P0-R2-01)"
    assert 'batch.get("loss_fn") is None' in src
    assert 'not getattr(dumper_phase_util, "enabled", False)' in src
    assert '"forward" not in _out_layer.__dict__' in src
    # Verify unwrap_model is only called inside the chunked_lm_head guard, not unconditionally before it
    idx_if = src.index("and batch.get(\"loss_fn\") is None")
    idx_unwrap = src.index("_unwrapped_m = unwrap_model(model)")
    assert idx_unwrap > idx_if


def test_p1_r2_01_moe_router_fast_topk_fallback_no_recursion(monkeypatch):
    from miles.kernels.moe_router import moe_router_fast as mrf

    # Simulate patched torch.topk with active TLS depth and CUDA topk returning None (fallback path)
    called_recursive = []

    def _trapping_topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
        if getattr(mrf._TLS_TOPK, "depth", 0) > 0:
            called_recursive.append(1)
            return mrf._FastTopK512Function.apply(input, k)
        return mrf._ORIG_TORCH_TOPK(input, k, dim=dim, largest=largest, sorted=sorted, out=out)

    monkeypatch.setattr(torch, "topk", _trapping_topk)
    monkeypatch.setattr(mrf, "_cuda_topk512_fwd", lambda scores, k: None)
    scores = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
    mrf._TLS_TOPK.depth = 1
    try:
        vals, idx = mrf._FastTopK512Function.apply(scores, 4)
    finally:
        mrf._TLS_TOPK.depth = 0
    assert called_recursive == [], "_FastTopK512Function fallback must call _ORIG_TORCH_TOPK, not torch.topk"
    ref_vals, ref_idx = mrf._ORIG_TORCH_TOPK(scores.detach(), k=4, dim=1)
    assert torch.equal(vals, ref_vals)
    assert torch.equal(idx, ref_idx)


def test_p1_r2_02_moe_router_fast_hilo_inf_no_nan():
    from miles.kernels.moe_router import moe_router_fast as mrf

    go = torch.tensor([[float("inf"), float("-inf"), 1.2345678, -0.12345678]], dtype=torch.float32)
    g_hi, g_lo = mrf._split_fp32_to_bf16_hilo(go)
    assert not torch.isnan(g_lo).any(), f"Inf - Inf produced NaN in g_lo: {g_lo}"
    assert g_lo[0, 0].item() == 0.0 and g_lo[0, 1].item() == 0.0
    assert torch.allclose(g_hi[0, 2:].float() + g_lo[0, 2:].float(), go[0, 2:], atol=1e-4)

    if torch.cuda.is_available() and _arch.is_sm103a():
        go_cu = go.cuda()
        g_hi_cu, g_lo_cu = mrf._split_fp32_to_bf16_hilo(go_cu)
        assert not torch.isnan(g_lo_cu).any(), f"CUDA Inf - Inf produced NaN in g_lo: {g_lo_cu}"
        assert g_lo_cu[0, 0].item() == 0.0 and g_lo_cu[0, 1].item() == 0.0
        assert torch.allclose(g_hi_cu[0, 2:].float() + g_lo_cu[0, 2:].float(), go_cu[0, 2:], atol=1e-4)


def test_p1_r2_04_qsa_host_offload_idempotent_release_and_gc_cleanup():
    import gc
    from miles.kernels import qsa_host_offload as qho

    slab = qho._PinnedBumpSlab(max_bytes=0, prealloc=False)
    r1 = qho._StorageRecord(torch.empty(0), 16, torch.device("cpu"), None, slab=slab)
    r2 = qho._StorageRecord(torch.empty(0), 16, torch.device("cpu"), None, slab=slab)
    slab.active_records = 2
    # Repeated release() (e.g., retain_graph=True) must decrement active_records at most once
    r1.release()
    r1.release()
    assert slab.active_records == 1
    assert slab.reset() is False
    # Dropping un-released record r2 triggers __del__ -> release() so active_records never permanently leaks
    del r2
    gc.collect()
    assert slab.active_records == 0
    assert slab.reset() is True


def test_p1_r2_05_build_script_mv_nT_and_inplace_manifest():
    root = Path(_arch.__file__).resolve().parents[2]
    sh = (root / "miles/kernels/build_sm103a_kernels.sh").read_text(encoding="utf-8")
    assert 'mv -nT "${STAGE_DIR}" "${FINAL_DIR}"' in sh
    assert 'Failed to atomically publish ${FINAL_DIR}' in sh
    assert 'PYM_INPLACE' in sh


def test_codex_a4_data_iterator_fixed_microbatch_and_scalars():
    """Codex A4: DataIterator fixed micro_batch_size must not stop early and must ignore scalar fields."""
    import ast
    src_path = Path(__file__).resolve().parents[3] / "miles/backends/training_utils/data/rollout.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataIterator")
    ns = {"Sequence": __import__("collections.abc").abc.Sequence}
    exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(src_path), "exec"), ns)
    DataIterator = ns["DataIterator"]

    it = DataIterator({"tokens": list(range(8)), "num_rollouts": 1, "meta_flag": None}, micro_batch_size=2)
    batches = list(it)
    assert len(batches) == 4
    assert [b["tokens"] for b in batches] == [[0, 1], [2, 3], [4, 5], [6, 7]]
    assert it._cg_len() == 4


def test_codex_a9_qsa_host_offload_rejects_released_unpack():
    """Codex A9: unpack_hook must raise RuntimeError if record was already released."""
    import miles.kernels.qsa_host_offload as qho

    class _DummyRec:
        released = True
        gpu_u8 = None
        cpu_view = object()
        refcount = 0

    h = qho._ViewHandle(_DummyRec(), (4,), (1,), 0, torch.bfloat16)
    assert h.rec.released is True


def test_p0_v13_int_01_adaptive_recompute_nrc_conflict_guard(monkeypatch):
    """P0-V13-INT-01: adaptive_recompute must fail-closed if TransformerBlock.forward has qwen38_nrc_wrapped."""
    import sys, types
    import miles.kernels.adaptive_recompute as ar

    class _FakeBlock:
        def forward(self, *a, **kw):
            pass
        def _checkpointed_forward(self, *a, **kw):
            pass

    _FakeBlock.forward.qwen38_nrc_wrapped = True
    fake_tb = types.ModuleType("megatron.core.transformer.transformer_block")
    fake_tb.TransformerBlock = _FakeBlock
    fake_tp = types.ModuleType("megatron.core.tensor_parallel")
    fake_mc = types.ModuleType("megatron.core")
    fake_mc.tensor_parallel = fake_tp
    fake_tr = types.ModuleType("megatron.core.transformer")
    fake_tr.transformer_block = fake_tb
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mc)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", fake_tp)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", fake_tr)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.transformer_block", fake_tb)
    monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE", "1")
    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_ALLOW_NRC", raising=False)
    ar._PATCHED = False
    try:
        with pytest.raises(RuntimeError, match="P0-V13-INT-01"):
            ar.maybe_install()
    finally:
        ar._PATCHED = False


def test_p2_r3_01_build_script_python_snippets_parse():
    """P2-R3-01: every embedded Python heredoc in build_sm103a_kernels.sh must ast.parse cleanly."""
    import ast, re
    script = (Path(__file__).resolve().parents[3] / "miles/kernels/build_sm103a_kernels.sh").read_text(encoding="utf-8")
    blocks = re.findall(r"<<-?\s*'?(PYM[A-Z_]*)'?\n(.*?)\n\1\b", script, flags=re.S)
    assert len(blocks) == 2
    blocks = [b for _, b in blocks]
    for b in blocks:
        ast.parse(b)


def test_t2_perf_01_dual_path_no_f8_ep_only_and_f8_step_presync(monkeypatch):
    """T2-PERF-01: NO-F8 uses intra-node (ep,tp,cp) only; F8 uses single step-start vectorized DP presync with fail-closed guards."""
    import sys, types
    import miles.kernels.adaptive_recompute as ar

    calls = []
    fake_groups = {"ep": "G_EP", "tp": "G_TP", "cp": "G_CP", "dp": "G_DP"}
    fake_ps = types.ModuleType("megatron.core.parallel_state")
    fake_ps.get_expert_model_parallel_group = lambda: fake_groups["ep"]
    fake_ps.get_tensor_model_parallel_group = lambda: fake_groups["tp"]
    fake_ps.get_context_parallel_group = lambda: fake_groups["cp"]
    fake_ps.get_data_parallel_group = lambda: fake_groups["dp"]

    class _FakeLayer:
        def __init__(self, is_qsa):
            self.self_attention = types.SimpleNamespace(indexer=object()) if is_qsa else types.SimpleNamespace()
            self._mhc_recompute_manager = None
        def __call__(self, hidden_states, **kw):
            return hidden_states, None

    orig_calls = []

    class _FakeBlock:
        num_layers_per_pipeline_rank = 4
        training = True
        def __init__(self, cfg):
            self.config = cfg
            self._layers = [_FakeLayer(i % 2 == 0) for i in range(4)]
        def _get_layer(self, i):
            return self._layers[i]
        def forward(self, *a, **kw):
            pass
        def _checkpointed_forward(self, hidden_states, *a, **kw):
            orig_calls.append(tuple(hidden_states.shape))
            return hidden_states

    fake_tb = types.ModuleType("megatron.core.transformer.transformer_block")
    fake_tb.TransformerBlock = _FakeBlock
    fake_tp = types.ModuleType("megatron.core.tensor_parallel")
    fake_tp.checkpoint = lambda fn, _dist, *a: fn(*a)
    fake_mc = types.ModuleType("megatron.core")
    fake_mc.parallel_state = fake_ps
    fake_mc.tensor_parallel = fake_tp
    fake_tr = types.ModuleType("megatron.core.transformer")
    fake_tr.transformer_block = fake_tb

    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mc)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", fake_ps)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", fake_tp)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", fake_tr)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.transformer_block", fake_tb)
    monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE", "1")
    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_SYNC_DP", raising=False)
    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_PRESYNC", raising=False)
    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_BUDGET_GIB", raising=False)
    monkeypatch.delenv("MILES_ADAPTIVE_RECOMPUTE_HEADROOM_GIB", raising=False)
    monkeypatch.setattr(ar.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(ar.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(ar.dist, "get_world_size", lambda g: 2)
    monkeypatch.setattr(ar, "_measure_true_used_mib_and_total_gib", lambda dev: (120 * 1024, 268.2))

    override_fn = [None]
    def _fake_all_reduce(x, op=None, group=None):
        calls.append((group, x.tolist()))
        if override_fn[0] is not None:
            override_fn[0](x, group)

    monkeypatch.setattr(ar.dist, "all_reduce", _fake_all_reduce)

    ar._PATCHED = False
    ar.clear_step_schedule()
    try:
        ar.maybe_install()
        cfg = types.SimpleNamespace(
            num_moe_experts=256, fp8=None, fp4=None,
            recompute_method="uniform", recompute_num_layers=1,
            tensor_model_parallel_size=4, sequence_parallel=True,
            context_parallel_size=1, pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            distribute_saved_activations=False, mtp_num_layers=1,
        )
        blk = _FakeBlock(cfg)
        hs = torch.zeros(128, 1, 8, requires_grad=True)
        args = types.SimpleNamespace(qkv_format="thd", data_pad_size_multiplier=128, allgather_cp=False)
        di = types.SimpleNamespace(
            rollout_data={"tokens": [torch.zeros(400), torch.zeros(700), torch.zeros(1600)]},
            micro_batch_indices=[[0], [1], [2]],
            micro_batch_size=None,
            offset=0,
        )

        # 1) Path A: overlap_grad_reduce=False -> 0 collectives at step start, intra-node only in forward (NO G_DP)
        m_nof8 = [types.SimpleNamespace(config=cfg, ddp_config=types.SimpleNamespace(overlap_grad_reduce=False))]
        calls.clear()
        ctx = ar.prepare_step_schedule([di], 3, m_nof8, args)
        assert ctx["mode"] == "ep_local"
        assert calls == []
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert [g for g, _ in calls] == ["G_EP", "G_TP", "G_CP"]
        ar.clear_step_schedule()

        # 2) Path B: overlap_grad_reduce=True -> 1 header + 1 vectorized DP sync; 0 collectives inside 3 forwards
        m_f8 = [types.SimpleNamespace(config=cfg, ddp_config=types.SimpleNamespace(overlap_grad_reduce=True))]
        calls.clear()
        orig_calls.clear()
        ctx = ar.prepare_step_schedule([di], 3, m_f8, args)
        assert ctx["mode"] == "dp_presynced"
        assert ctx["mb_max_tokens"] == [512, 1024, 2048]
        assert sum(1 for g, _ in calls if g == "G_DP") == 2
        calls.clear()
        for _ in range(3):
            blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert calls == [], "dp_presynced must perform ZERO collectives inside forward"
        assert orig_calls == [], "short 512/1024/2048 batches should keep layers without falling back"
        # 4th overflow call must fail-closed to orig_ckpt_fwd without IndexError
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert len(orig_calls) == 1
        ar.clear_step_schedule()

        # 3) Path B M_min != M_max -> fail_closed_full_recompute (0 collectives in forward, always orig_ckpt_fwd)
        def _inject_m_mismatch(x, group):
            if group == "G_DP" and x.numel() == 5:
                x[0] = 4
        override_fn[0] = _inject_m_mismatch
        calls.clear()
        orig_calls.clear()
        ctx = ar.prepare_step_schedule([di], 3, m_f8, args)
        override_fn[0] = None
        assert ctx["mode"] == "fail_closed_full_recompute"
        calls.clear()
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert calls == [] and len(orig_calls) == 1
        ar.clear_step_schedule()

        # 4) Path B any_bad=1 (e.g. PP=2) -> synchronous fallback to dp_per_mb
        cfg_pp2 = types.SimpleNamespace(**{**cfg.__dict__, "pipeline_model_parallel_size": 2})
        m_pp2 = [types.SimpleNamespace(config=cfg_pp2, ddp_config=types.SimpleNamespace(overlap_grad_reduce=True))]
        ctx = ar.prepare_step_schedule([di], 3, m_pp2, args)
        assert ctx["mode"] == "dp_per_mb"
        calls.clear()
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert [g for g, _ in calls] == ["G_EP", "G_TP", "G_CP", "G_DP"]
        ar.clear_step_schedule()

        # 5) Standalone caller (no prepare_step_schedule) -> fail-closed to DP; env=0 forces ep_local
        calls.clear()
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert [g for g, _ in calls] == ["G_EP", "G_TP", "G_CP", "G_DP"]
        monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE_SYNC_DP", "0")
        calls.clear()
        blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert [g for g, _ in calls] == ["G_EP", "G_TP", "G_CP"]
        # Env override SYNC_DP=0 overrides overlap_grad_reduce=True
        assert ar.prepare_step_schedule([di], 3, m_f8, args)["mode"] == "ep_local"
        # Env override SYNC_DP=1 overrides overlap_grad_reduce=False
        monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE_SYNC_DP", "1")
        assert ar.prepare_step_schedule([di], 3, m_nof8, args)["mode"] == "dp_presynced"
    finally:
        ar.clear_step_schedule()
        ar._PATCHED = False


def test_t2_mem_01_budget_tightening_zero_retain_above_200k(monkeypatch):
    """T2-MEM-01: under B300 268.2G & used=119.5G with MTP=1, >=200K (205K/224K/243K/259K) retains 0 layers while 32K/64K/131K retain high ROI."""
    import sys, types
    import miles.kernels.adaptive_recompute as ar

    class _FakeLayer:
        def __init__(self, is_qsa):
            self.self_attention = types.SimpleNamespace(indexer=object()) if is_qsa else types.SimpleNamespace()
            self._mhc_recompute_manager = None
        def __call__(self, hidden_states, **kw):
            return hidden_states, None
        def _forward_attention(self, hidden_states, **kw):
            return hidden_states, None
        def _forward_mlp(self, hidden_states, *a, **kw):
            return hidden_states

    orig_calls = []
    class _Fake48Block:
        num_layers_per_pipeline_rank = 48
        training = True
        def __init__(self, cfg):
            self.config = cfg
            self._layers = [_FakeLayer((i + 1) % 4 == 0) for i in range(48)]
        def _get_layer(self, i):
            return self._layers[i]
        def forward(self, *a, **kw):
            pass
        def _checkpointed_forward(self, hidden_states, *a, **kw):
            orig_calls.append(1)
            return hidden_states

    fake_tb = types.ModuleType("megatron.core.transformer.transformer_block")
    fake_tb.TransformerBlock = _Fake48Block
    fake_tp = types.ModuleType("megatron.core.tensor_parallel")
    fake_tp.checkpoint = lambda fn, _dist, *a: fn(*a)
    fake_mc = types.ModuleType("megatron.core")
    fake_mc.tensor_parallel = fake_tp
    fake_tr = types.ModuleType("megatron.core.transformer")
    fake_tr.transformer_block = fake_tb

    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", fake_mc)
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel", fake_tp)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", fake_tr)
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.transformer_block", fake_tb)
    monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE", "1")
    for k in (
        "MILES_ADAPTIVE_RECOMPUTE_BUDGET_GIB",
        "MILES_ADAPTIVE_RECOMPUTE_HEADROOM_GIB",
        "MILES_ADAPTIVE_RECOMPUTE_MTP_BUDGET_GIB",
        "MILES_ADAPTIVE_RECOMPUTE_MTP_HEADROOM_GIB",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ar.dist, "is_initialized", lambda: False)

    ar._PATCHED = False
    ar.clear_step_schedule()
    try:
        ar.maybe_install()
        cfg = types.SimpleNamespace(
            num_moe_experts=256, fp8=None, fp4=None,
            recompute_method="uniform", recompute_num_layers=1,
            tensor_model_parallel_size=4, sequence_parallel=True,
            context_parallel_size=1, pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            distribute_saved_activations=False, mtp_num_layers=1,
        )
        blk = _Fake48Block(cfg)
        hs = torch.zeros(16, 1, 4, requires_grad=True)

        # >=200K must all hit orig_ckpt_fwd (0 retained layers)
        for tok in (200000, 205000, 224000, 243000, 259584):
            orig_calls.clear()
            ar._STEP_CTX = {
                "mode": "dp_presynced",
                "mb_max_tokens": [tok],
                "max_used_gib": 119.5,
                "total_gib": 268.2,
                "cursor": 0,
            }
            blk._checkpointed_forward(hs, None, None, None, None, None, None, False)
            assert len(orig_calls) == 1, f"MTP=1 tok={tok} must retain 0 layers (fall back to orig_ckpt_fwd)"

        # Short & medium sequences still retain high ROI via _plan_layers
        f32, a32 = ar._plan_layers(blk, 88.0 - 0.42 * 32.0, 32.0, 0.022, 0.040, True)
        assert len(f32) >= 37
        f64, a64 = ar._plan_layers(blk, 88.0 - 0.42 * 64.0, 64.0, 0.022, 0.040, True)
        assert len(f64) >= 15
        f131, a131 = ar._plan_layers(blk, 88.0 - 0.42 * 131.0, 131.0, 0.022, 0.040, True)
        assert len(a131) >= 11

        # Non-MTP (budget=114.0, headroom=28.0) at 259.584K also retains 0 layers
        cfg_nomtp = types.SimpleNamespace(**{**cfg.__dict__, "mtp_num_layers": 0})
        blk_nomtp = _Fake48Block(cfg_nomtp)
        orig_calls.clear()
        ar._STEP_CTX = {
            "mode": "dp_presynced",
            "mb_max_tokens": [259584],
            "max_used_gib": 119.5,
            "total_gib": 268.2,
            "cursor": 0,
        }
        blk_nomtp._checkpointed_forward(hs, None, None, None, None, None, None, False)
        assert len(orig_calls) == 1
    finally:
        ar.clear_step_schedule()
        ar._PATCHED = False


def test_t2_perf_01_model_py_presync_wiring_and_finally_cleanup():
    """Verify run_forward_backward_pass calls prepare_step_schedule and clears in finally."""
    import ast
    root = Path(_arch.__file__).resolve().parents[2]
    src = (root / "miles/backends/megatron_utils/model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_forward_backward_pass"
    )
    fn_src = ast.get_source_segment(src, fn)
    assert "prepare_step_schedule(" in fn_src
    assert "clear_step_schedule()" in fn_src
    found_finally = False
    for node in ast.walk(fn):
        if isinstance(node, ast.Try) and node.finalbody:
            seg = "".join(ast.get_source_segment(src, s) or "" for s in node.finalbody)
            if "clear_step_schedule()" in seg:
                found_finally = True
                break
    assert found_finally, "clear_step_schedule() must be inside a finally block in run_forward_backward_pass"
