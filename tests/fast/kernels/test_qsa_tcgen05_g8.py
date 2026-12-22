"""CPU dispatch + Stage-2A sm_103a GPU precision parity tests for K5: QSA tcgen05 G=8 (Qwen4-35B).

Covers:
  - P1-K5-01: Mandatory launcher-hit assertions for all 5 QSA tcgen05 kernels (fwd, dq, dkdv default/v3/splitq)
    so missing optional .so backends fail loudly instead of silently falling back to default, plus real
    Split-Q tile-split & partial-reduction verification (`d_counters[1] >= 1`, `d_counters[2] >= 2`).
  - P2-K5-01: Explicit boundary matrix covering T=0, T=1, all mod-8 tail remainders (0..7),
    3-stage pipeline wraparound (n_iters=0/1/2/3/4), trailing pad rows past cu_seqlens[-1],
    persistent multi-CTA reuse (>148 tiles), and Split-Q max-partials cap unsplit fallback.
"""

from __future__ import annotations

import ctypes
import math
import os
import types
from pathlib import Path

import pytest
import torch

from miles.kernels import _arch


def _sm103a_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


def _strict_gpu_acceptance() -> bool:
    return os.environ.get("MILES_STRICT_GPU_ACCEPTANCE", "0").strip().lower() in ("1", "true", "yes", "on")


def _require_or_skip(cond: bool, msg: str) -> None:
    if not cond:
        if _strict_gpu_acceptance():
            pytest.fail(f"[STRICT-GPU-ACCEPTANCE] {msg}")
        pytest.skip(msg)


def test_k5_qsa_sources_registered_and_support_g6_g8_g12():
    """All 5 QSA tcgen05 .cu sources are in _arch.KERNEL_CU_SOURCES and accept G in {6, 8, 12}."""
    root = Path(_arch.__file__).resolve().parent
    qsa_files = (
        ("lib_qsa_fwd.so", "attention/qsa/cuda/qsa_fwd_tcgen05.cu", "(G != 6 && G != 8 && G != 12)"),
        ("lib_qsa_dq.so", "attention/qsa/cuda/qsa_bwd_dq.cu", "launch_dq_impl<8>"),
        ("lib_qsa_dkdv.so", "attention/qsa/cuda/qsa_bwd_dkdv.cu", "launch_dkdv_impl<8, 8>"),
        ("lib_qsa_dkdv_v3.so", "attention/qsa/cuda/qsa_bwd_dkdv_v3.cu", "launch_dkdv_v3_impl<8, 8>"),
        ("lib_qsa_dkdv_splitq.so", "attention/qsa/cuda/qsa_bwd_dkdv_splitq.cu", "launch_dkdv_splitq_impl<8, 8>"),
    )
    for so_name, rel_cu, needle in qsa_files:
        assert _arch.KERNEL_CU_SOURCES[so_name] == rel_cu
        src = (root / rel_cu).read_text(encoding="utf-8")
        assert needle in src, f"Missing {needle!r} in {rel_cu}"


def test_k5_block_attention_hw_supported_and_dispatch_all_5_kernels_g8(monkeypatch):
    """CPU dispatch test: _hw_supported accepts G in {6, 8, 12} (rejects G=4), and all 5 QSA launchers
    (fwd, dq, dkdv default, dkdv v3, dkdv splitq with tb_step=8) dispatch accurately on G=8."""
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import QSABlockIndex

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 3))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    T = 32
    idx_stub = QSABlockIndex(
        query_tile=16,
        key_tile=16,
        ratio=4,
        q_offsets=torch.tensor([0, 2, 4], dtype=torch.int32),
        q_key_start=torch.tensor([0, 4, 0, 4], dtype=torch.int32),
        q_bits=torch.tensor([0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF], dtype=torch.int32),
        q_order=torch.tensor([0, 1], dtype=torch.int32),
        k_offsets=torch.tensor([0, 32], dtype=torch.int32),
        k_query=torch.arange(32, dtype=torch.int32),
        k_bits=torch.ones(32, dtype=torch.int32),
        k_order=torch.tensor([0], dtype=torch.int32),
        block_start=torch.arange(0, 32, 4, dtype=torch.int32),
        block_len=torch.full((8,), 4, dtype=torch.int32),
        last_key=torch.arange(32, dtype=torch.int32),
    )

    for g, hkv in ((6, 2), (8, 2), (8, 1), (12, 2)):
        q = torch.zeros((T, g * hkv, 256), dtype=torch.bfloat16)
        k = torch.zeros((T, hkv, 256), dtype=torch.bfloat16)
        v = torch.zeros((T, hkv, 256), dtype=torch.bfloat16)
        assert ba._hw_supported(q, k, v, idx_stub, g) is True

    # Unsupported group G=4 must remain False
    q4 = torch.zeros((T, 8, 256), dtype=torch.bfloat16)
    k4 = torch.zeros((T, 2, 256), dtype=torch.bfloat16)
    v4 = torch.zeros((T, 2, 256), dtype=torch.bfloat16)
    assert ba._hw_supported(q4, k4, v4, idx_stub, 4) is False

    calls = []

    def _fake_fwd(*args):
        calls.append(("fwd", args[-6], args[-5], args[-4], args[-3]))
        return 0

    def _fake_dq(*args):
        calls.append(("dq", args[-6], args[-5], args[-4], args[-2]))
        return 0

    def _fake_dkdv(*args):
        calls.append(("dkdv_default", args[-6], args[-5], args[-3], args[-2]))
        return 0

    def _fake_dkdv_v3(*args):
        calls.append(("dkdv_v3", args[-6], args[-5], args[-3], args[-2]))
        return 0

    def _fake_dkdv_splitq(*args):
        # args[-10] = HQ, args[-9] = G, args[-5] = chunk_q
        calls.append(("dkdv_splitq", args[-10], args[-9], args[-5]))
        return 0

    monkeypatch.setattr(ba, "_load_hw_kernels", lambda: (_fake_fwd, _fake_dq, _fake_dkdv))
    monkeypatch.setattr(ba, "_load_dkdv_v3_kernel", lambda: None)
    monkeypatch.setattr(ba, "_load_dkdv_splitq_kernel", lambda: None)

    q8 = torch.zeros((T, 16, 256), dtype=torch.bfloat16)
    k8 = torch.zeros((T, 2, 256), dtype=torch.bfloat16)
    v8 = torch.zeros((T, 2, 256), dtype=torch.bfloat16)
    do8 = torch.zeros((T, 16, 256), dtype=torch.bfloat16)
    lse8 = torch.zeros((T, 16), dtype=torch.float32)
    dl8 = torch.zeros((T, 16), dtype=torch.float32)

    ba._forward(q8, k8, v8, idx_stub, scale=256**-0.5)
    ba._backward_dq(q8, k8, v8, do8, lse8, dl8, idx_stub, scale=256**-0.5)
    ba._backward_dkdv(q8, k8, v8, do8, lse8, dl8, idx_stub, scale=256**-0.5)

    # Now enable v3
    monkeypatch.setattr(ba, "_load_dkdv_v3_kernel", lambda: _fake_dkdv_v3)
    ba._backward_dkdv(q8, k8, v8, do8, lse8, dl8, idx_stub, scale=256**-0.5)

    # Now enable splitq (total_edges=32 > chunk_q=16, tb_step=8)
    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q_CHUNK", "16")
    monkeypatch.setattr(ba, "_load_dkdv_splitq_kernel", lambda: _fake_dkdv_splitq)
    monkeypatch.setattr(
        ba,
        "_get_splitq_scratch",
        lambda dev, hkv, mp, mt, ms: {
            "d_counters": torch.zeros(3, dtype=torch.int32),
            "task_buf": torch.zeros((4, max(mt, 4)), dtype=torch.int32),
            "split_buf": torch.zeros((3, max(ms, 4)), dtype=torch.int32),
            "dk_part": torch.zeros((hkv, 2, 2, 2), dtype=torch.float32),
            "dv_part": torch.zeros((hkv, 2, 2, 2), dtype=torch.float32),
        },
    )
    ba._backward_dkdv(q8, k8, v8, do8, lse8, dl8, idx_stub, scale=256**-0.5)

    assert calls == [
        ("fwd", 16, 2, 8, 16),
        ("dq", 16, 8, 16, 2),
        ("dkdv_default", 16, 8, 2, 16),
        ("dkdv_v3", 16, 8, 2, 16),
        ("dkdv_splitq", 16, 8, 16),
    ]

    # Verify block_index.py enables 128-row tiles (query_tile=16) for G=8
    bi_src = (Path(_arch.__file__).resolve().parent / "attention/qsa/block_index.py").read_text(encoding="utf-8")
    assert "group in (6, 8, 12)" in bi_src


def _build_sparse_blocks(cu_seqlens: torch.Tensor, T: int, K_sel: int, ratio: int, device: torch.device) -> torch.Tensor:
    blocks = torch.full((T, K_sel), -1, device=device, dtype=torch.int32)
    block_off = 0
    for s_idx in range(cu_seqlens.numel() - 1):
        s0, s1 = int(cu_seqlens[s_idx]), int(cu_seqlens[s_idx + 1])
        seq_len = s1 - s0
        for pos in range(seq_len):
            n_whole = pos // ratio
            if n_whole > 0:
                k_take = min(n_whole, K_sel)
                perm = torch.randperm(n_whole, device=device, dtype=torch.int32)[:k_take]
                blocks[s0 + pos, :k_take] = block_off + perm
        block_off += (seq_len + ratio - 1) // ratio
    return blocks


def _run_qsa_hw_vs_triton_strict(
    monkeypatch,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    blocks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    dkdv_mode: str,
    splitq_chunk: int = 64,
    splitq_max_partials: int = 2048,
    expect_split: bool = False,
):
    """Run Triton ref vs CUDA tcgen05 while strictly asserting all target launchers executed (P1-K5-01)."""
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import build_qsa_block_index

    T, hq, D = q.shape
    hkv = k.shape[1]
    scale = D ** -0.5

    # 1. Pure Triton reference
    monkeypatch.setattr(ba, "_load_hw_kernels", lambda: None)
    idx_ref = build_qsa_block_index(blocks, cu_seqlens, compress_ratio=4, num_heads=hq, num_kv_heads=hkv)
    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    out_ref = ba.qsa_block_attention(q_ref, k_ref, v_ref, idx_ref, scale)
    out_ref.backward(do)

    # 2. CUDA tcgen05 with mandatory launcher load + hit-count instrumentation
    monkeypatch.undo()
    monkeypatch.setenv("MILES_QSA_DKDV_V3", "1" if dkdv_mode == "v3" else "0")
    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q", "1" if dkdv_mode == "splitq" else "0")
    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q_CHUNK", str(splitq_chunk))
    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q_MAX_PARTIALS", str(splitq_max_partials))
    monkeypatch.setitem(ba._DKDV_V3_STATE, "loaded", False)
    monkeypatch.setitem(ba._SPLITQ_STATE, "loaded", False)

    hw = ba._load_hw_kernels()
    assert hw is not None, "lib_qsa_{fwd,dq,dkdv}.so failed to load on sm_103a"
    v3_fn = ba._load_dkdv_v3_kernel() if dkdv_mode == "v3" else None
    splitq_fn = ba._load_dkdv_splitq_kernel() if dkdv_mode == "splitq" else None
    if dkdv_mode == "v3":
        assert v3_fn is not None, "P1-K5-01: lib_qsa_dkdv_v3.so must load when dkdv_mode='v3' (no silent fallback!)"
    if dkdv_mode == "splitq":
        assert splitq_fn is not None, "P1-K5-01: lib_qsa_dkdv_splitq.so must load when dkdv_mode='splitq' (no silent fallback!)"

    hits = {"fwd": 0, "dq": 0, "dkdv_default": 0, "dkdv_v3": 0, "dkdv_splitq": 0}

    def _wrap(name, fn):
        def _inner(*args):
            hits[name] += 1
            return fn(*args)
        return _inner

    monkeypatch.setattr(
        ba,
        "_load_hw_kernels",
        lambda: (_wrap("fwd", hw[0]), _wrap("dq", hw[1]), _wrap("dkdv_default", hw[2])),
    )
    monkeypatch.setattr(ba, "_load_dkdv_v3_kernel", lambda: (_wrap("dkdv_v3", v3_fn) if v3_fn is not None else None))
    monkeypatch.setattr(
        ba, "_load_dkdv_splitq_kernel", lambda: (_wrap("dkdv_splitq", splitq_fn) if splitq_fn is not None else None)
    )

    idx_hw = build_qsa_block_index(blocks, cu_seqlens, compress_ratio=4, num_heads=hq, num_kv_heads=hkv)
    if hq // hkv == 8:
        assert idx_hw.query_tile == 16
    q_hw = q.clone().requires_grad_(True)
    k_hw = k.clone().requires_grad_(True)
    v_hw = v.clone().requires_grad_(True)
    out_hw = ba.qsa_block_attention(q_hw, k_hw, v_hw, idx_hw, scale)
    out_hw.backward(do)

    if T > 0:
        assert hits["fwd"] == 1, f"Expected launch_fwd hit, got {hits}"
        assert hits["dq"] == 1, f"Expected launch_dq hit, got {hits}"
        if dkdv_mode == "default":
            assert hits["dkdv_default"] == 1 and hits["dkdv_v3"] == 0 and hits["dkdv_splitq"] == 0, hits
        elif dkdv_mode == "v3":
            assert hits["dkdv_v3"] == 1 and hits["dkdv_default"] == 0 and hits["dkdv_splitq"] == 0, hits
        elif dkdv_mode == "splitq":
            if expect_split:
                assert hits["dkdv_splitq"] == 1 and hits["dkdv_default"] == 0 and hits["dkdv_v3"] == 0, hits
                dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
                stream_id = int(torch.cuda.current_stream(q.device).cuda_stream)
                sb = ba._SPLITQ_SCRATCH[(dev_idx, stream_id)]
                n_tasks, n_split, n_part = sb["d_counters"].tolist()
                assert n_split >= 1 and n_part >= 2 and n_tasks > idx_hw.k_order.numel(), (
                    f"P1-K5-01: splitq did not execute real tile split + reduction: "
                    f"n_tasks={n_tasks}, n_split={n_split}, n_part={n_part}, n_tiles={idx_hw.k_order.numel()}"
                )

    torch.testing.assert_close(out_hw.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_hw.grad.float(), q_ref.grad.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_hw.grad.float(), k_ref.grad.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(v_hw.grad.float(), v_ref.grad.float(), atol=4e-2, rtol=3e-2)


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("hq,hkv", ((16, 2), (8, 1), (24, 2), (12, 2)))
@pytest.mark.parametrize("dkdv_mode", ("default", "v3", "splitq"))
def test_gpu_k5_qsa_tcgen05_g8_vs_triton_parity(monkeypatch, hq, hkv, dkdv_mode):
    """P1-K5-01: End-to-end sm_103a GPU precision parity + mandatory 5-kernel hit & real Split-Q reduction checks."""
    from miles.kernels.attention.qsa import block_attention as ba

    _require_or_skip(ba.hw_kernels_available(), "QSA sm_103a .so libraries not built yet")

    torch.manual_seed(500 + hq * 10 + hkv)
    cu_seqlens = torch.tensor([0, 37, 173, 321], device="cuda", dtype=torch.int32)
    T, D = int(cu_seqlens[-1].item()), 256
    blocks = _build_sparse_blocks(cu_seqlens, T, K_sel=24, ratio=4, device=torch.device("cuda"))
    q = torch.randn((T, hq, D), device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn((T, hkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn((T, hkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    do = torch.randn((T, hq, D), device="cuda", dtype=torch.bfloat16) * 0.3

    _run_qsa_hw_vs_triton_strict(
        monkeypatch,
        q=q,
        k=k,
        v=v,
        do=do,
        blocks=blocks,
        cu_seqlens=cu_seqlens,
        dkdv_mode=dkdv_mode,
        splitq_chunk=64,
        expect_split=(dkdv_mode == "splitq"),
    )


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
def test_gpu_k5_qsa_tcgen05_g8_boundary_matrix(monkeypatch):
    """P2-K5-01: Explicit boundary matrix on G=8 (Hq=16, Hkv=2):
      1. T=0 empty batch
      2. T=1 single token (tail-only causal block, n_iters=1)
      3. All mod-8 tail remainders (0..7) + 3-stage wraparound (n_iters=0/1/2/3/4) + trailing pad rows past cu[-1]
      4. Split-Q max-partials cap fallback (unsplit path inside splitq kernel)
      5. Persistent multi-CTA reuse (>148 tiles for qsa_fwd_tcgen05)
    """
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import build_qsa_block_index

    _require_or_skip(ba.hw_kernels_available(), "QSA sm_103a .so libraries not built yet")

    hq, hkv, D = 16, 2, 256
    dev = torch.device("cuda")

    # 1. T=0 empty input
    q0 = torch.empty((0, hq, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    k0 = torch.empty((0, hkv, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    v0 = torch.empty((0, hkv, D), device=dev, dtype=torch.bfloat16, requires_grad=True)
    b0 = torch.empty((0, 4), device=dev, dtype=torch.int32)
    cu0 = torch.tensor([0], device=dev, dtype=torch.int32)
    idx0 = build_qsa_block_index(b0, cu0, compress_ratio=4, num_heads=hq, num_kv_heads=hkv)
    o0 = ba.qsa_block_attention(q0, k0, v0, idx0, D ** -0.5)
    assert o0.shape == (0, hq, D)
    o0.sum().backward()
    assert q0.grad.shape == (0, hq, D) and k0.grad.shape == (0, hkv, D) and v0.grad.shape == (0, hkv, D)

    # 2. T=1 single token across default + v3
    torch.manual_seed(601)
    cu1 = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    b1 = torch.full((1, 4), -1, device=dev, dtype=torch.int32)
    q1 = torch.randn((1, hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    k1 = torch.randn((1, hkv, D), device=dev, dtype=torch.bfloat16) * 0.3
    v1 = torch.randn((1, hkv, D), device=dev, dtype=torch.bfloat16) * 0.3
    do1 = torch.randn((1, hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    for mode in ("default", "v3"):
        _run_qsa_hw_vs_triton_strict(
            monkeypatch, q=q1, k=k1, v=v1, do=do1, blocks=b1, cu_seqlens=cu1, dkdv_mode=mode
        )

    # 3. Mod-8 tail remainders (0..7) + n_iters=0/1/2/3/4 stage wraparound + trailing pad rows past cu[-1]
    # Sequence lengths: 1,2,3,4,5,6,7,8 (remainders 1..7 & 0), 9, 17, 25, 33 (n_iters=2/3/4/5) + 5 trailing pad rows
    lens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 25, 33]
    cu_list = [0]
    for ln in lens:
        cu_list.append(cu_list[-1] + ln)
    cu_edge = torch.tensor(cu_list, device=dev, dtype=torch.int32)
    T_edge = cu_list[-1] + 5  # 5 trailing pad rows outside cu_seqlens[-1]
    torch.manual_seed(602)
    b_edge = _build_sparse_blocks(cu_edge, T_edge, K_sel=16, ratio=4, device=dev)
    q_e = torch.randn((T_edge, hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    k_e = torch.randn((T_edge, hkv, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_e = torch.randn((T_edge, hkv, D), device=dev, dtype=torch.bfloat16) * 0.3
    do_e = torch.randn((T_edge, hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    for mode in ("default", "v3"):
        _run_qsa_hw_vs_triton_strict(
            monkeypatch, q=q_e, k=k_e, v=v_e, do=do_e, blocks=b_edge, cu_seqlens=cu_edge, dkdv_mode=mode
        )

    # 4. Split-Q partial-budget cap fallback (max_partials=2 triggers unsplit fallback on extra hot tiles)
    _run_qsa_hw_vs_triton_strict(
        monkeypatch,
        q=q_e,
        k=k_e,
        v=v_e,
        do=do_e,
        blocks=b_edge,
        cu_seqlens=cu_edge,
        dkdv_mode="splitq",
        splitq_chunk=16,
        splitq_max_partials=2,
        expect_split=False,
    )

    # 5. Persistent multi-CTA reuse on qsa_fwd_tcgen05 (T=2500 -> n_q_tiles=157 -> 314 tiles > 148 SMs)
    torch.manual_seed(603)
    cu_long = torch.tensor([0, 900, 1750, 2500], device=dev, dtype=torch.int32)
    T_long = 2500
    b_long = _build_sparse_blocks(cu_long, T_long, K_sel=32, ratio=4, device=dev)
    q_l = torch.randn((T_long, hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_l = torch.randn((T_long, hkv, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_l = torch.randn((T_long, hkv, D), device=dev, dtype=torch.bfloat16) * 0.25
    do_l = torch.randn((T_long, hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    _run_qsa_hw_vs_triton_strict(
        monkeypatch,
        q=q_l,
        k=k_l,
        v=v_l,
        do=do_l,
        blocks=b_long,
        cu_seqlens=cu_long,
        dkdv_mode="splitq",
        splitq_chunk=64,
        expect_split=True,
    )


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
def test_gpu_k5_qsa_splitq_direct_launcher_budget_exhaustion(monkeypatch):
    """P2-CODE-01: Direct launch_dkdv_splitq invocation bypassing Python chunk_q clamp.

    Verifies that under tight max_partials with >=2 hot K-tiles:
      1. Unconstrained (max_partials=2048): splits multiple hot tiles (n_split >= 2, n_part >= 4).
      2. Budget-exhausted (cap < unconstrained n_part): BOTH split tasks (task_part >= 0) AND unsplit
         fallback tasks (task_part == -1) execute simultaneously in the same kernel launch, with exact dK/dV parity.
      3. Extreme cap (max_partials=1): all hot tiles take unsplit fallback (n_split == 0, all task_part == -1).
    """
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import build_qsa_block_index

    _require_or_skip(ba.hw_kernels_available(), "QSA sm_103a .so libraries not built yet")

    dev = torch.device("cuda")
    torch.manual_seed(777)
    hq, hkv, group, D = 16, 2, 8, 256
    scale = D ** -0.5
    cu = torch.tensor([0, 256, 512], device=dev, dtype=torch.int32)
    T = int(cu[-1].item())

    # Bias early blocks so >=2 K-tiles accumulate high Q-edge density (>128 edges)
    blocks = torch.full((T, 32), -1, device=dev, dtype=torch.int32)
    block_off = 0
    for s_idx in range(cu.numel() - 1):
        s0, s1 = int(cu[s_idx]), int(cu[s_idx + 1])
        seq_len = s1 - s0
        for pos in range(seq_len):
            n_whole = pos // 4
            if n_whole > 0:
                k_take = min(n_whole, 32)
                hot = min(8, k_take)
                sel = list(range(hot))
                if k_take > hot and n_whole > hot:
                    rem = torch.randperm(n_whole - hot, device=dev)[: k_take - hot] + hot
                    sel.extend(rem.tolist())
                blocks[s0 + pos, : len(sel)] = block_off + torch.tensor(sel, device=dev, dtype=torch.int32)
        block_off += (seq_len + 3) // 4

    q = torch.randn((T, hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn((T, hkv, D), device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn((T, hkv, D), device=dev, dtype=torch.bfloat16) * 0.25
    do = torch.randn((T, hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    idx = build_qsa_block_index(blocks, cu, compress_ratio=4, num_heads=hq, num_kv_heads=hkv)

    # Pure Triton reference
    monkeypatch.setattr(ba, "_load_hw_kernels", lambda: None)
    q_r, k_r, v_r = q.clone().requires_grad_(True), k.clone().requires_grad_(True), v.clone().requires_grad_(True)
    o_r = ba.qsa_block_attention(q_r, k_r, v_r, idx, scale)
    o_r.backward(do)
    dk_ref, dv_ref = k_r.grad.detach().float(), v_r.grad.detach().float()
    o_ref, lse_ref = ba._forward(q, k, v, idx, scale)
    delta_ref = (o_ref.float() * do.float()).sum(dim=-1).contiguous()
    monkeypatch.undo()

    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q", "1")
    monkeypatch.setitem(ba._SPLITQ_STATE, "loaded", False)
    splitq_fn = ba._load_dkdv_splitq_kernel()
    assert splitq_fn is not None, "lib_qsa_dkdv_splitq.so must load on sm_103a"

    q_c, do_c, lse_c, dl_c = q.contiguous(), do.contiguous(), lse_ref.contiguous(), delta_ref.contiguous()
    n_tiles = idx.k_order.numel()
    total_edges = idx.k_query.numel()
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

    def _run_direct(chunk_q: int, max_partials: int):
        grad_k, grad_v = torch.zeros_like(k), torch.zeros_like(v)
        extra = total_edges // max(1, chunk_q)
        max_tasks = n_tiles + extra + 16
        max_split_tiles = min(n_tiles, extra + 16)
        alloc_partials = max(max_partials, 1)
        d_counters = torch.zeros(3, dtype=torch.int32, device=dev)
        task_buf = torch.full((4, max_tasks), -99, dtype=torch.int32, device=dev)
        split_buf = torch.empty((3, max_split_tiles), dtype=torch.int32, device=dev)
        k_rows = idx.key_tile * idx.ratio  # 16 * 4 = 64 rows per K-tile
        dk_part = torch.empty((hkv, alloc_partials, k_rows, D), dtype=torch.float32, device=dev)
        dv_part = torch.empty((hkv, alloc_partials, k_rows, D), dtype=torch.float32, device=dev)
        rc = splitq_fn(
            q_c.data_ptr(), do_c.data_ptr(), k.data_ptr(), v.data_ptr(),
            idx.k_offsets.data_ptr(), idx.k_query.data_ptr(), idx.k_bits.data_ptr(), idx.k_order.data_ptr(),
            idx.block_start.data_ptr(), idx.block_len.data_ptr(), idx.last_key.data_ptr(),
            lse_c.data_ptr(), dl_c.data_ptr(), grad_k.data_ptr(), grad_v.data_ptr(),
            d_counters.data_ptr(),
            task_buf[0].data_ptr(), task_buf[1].data_ptr(), task_buf[2].data_ptr(), task_buf[3].data_ptr(),
            split_buf[0].data_ptr(), split_buf[1].data_ptr(), split_buf[2].data_ptr(),
            dk_part.data_ptr(), dv_part.data_ptr(),
            k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad_k.stride(0), grad_k.stride(1), grad_v.stride(0), grad_v.stride(1),
            idx.block_start.numel(), q_c.shape[0], k.shape[0],
            float(scale * (1.0 / math.log(2.0))), float(scale),
            hq, group, n_tiles, hkv, idx.key_tile,
            chunk_q, max_partials, max_tasks, max_split_tiles,
            stream_ptr,
        )
        torch.cuda.synchronize()
        assert rc == 0, f"launch_dkdv_splitq rc={rc}"
        n_tasks, n_split, n_part = d_counters.tolist()
        task_parts = task_buf[3, :n_tasks].tolist()
        assert torch.isfinite(grad_k).all() and torch.isfinite(grad_v).all()
        torch.testing.assert_close(grad_k.float(), dk_ref, atol=4e-2, rtol=3e-2)
        torch.testing.assert_close(grad_v.float(), dv_ref, atol=4e-2, rtol=3e-2)
        return n_tasks, n_split, n_part, task_parts

    # 1. Unconstrained split
    n_tasks_a, n_split_a, n_part_a, tp_a = _run_direct(chunk_q=32, max_partials=2048)
    assert n_split_a >= 2 and n_part_a >= 4 and n_tasks_a > n_tiles

    # 2. Mixed budget exhaustion: BOTH split (task_part >= 0) AND unsplit fallback (task_part == -1) present
    cap_mid = max(2, min(4, n_part_a - 2))
    n_tasks_b, n_split_b, n_part_b, tp_b = _run_direct(chunk_q=32, max_partials=cap_mid)
    assert n_split_b >= 1 and n_part_b <= cap_mid and n_part_b < n_part_a
    assert any(p >= 0 for p in tp_b) and any(p == -1 for p in tp_b), (
        f"Expected mixed split (>=0) and unsplit fallback (-1) tasks, got {tp_b[:32]}"
    )

    # 3. Extreme cap (max_partials=1): all tasks unsplit (task_part == -1)
    n_tasks_c, n_split_c, n_part_c, tp_c = _run_direct(chunk_q=32, max_partials=1)
    assert n_split_c == 0 and n_part_c == 0 and n_tasks_c == n_tiles
    assert all(p == -1 for p in tp_c)
