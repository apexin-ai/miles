"""CPU dispatch + Stage-2A sm_103a GPU precision parity tests for K5: QSA tcgen05 G=8 (Qwen4-35B)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from miles.kernels import _arch


def _sm103a_available() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)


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


def test_k5_block_attention_hw_supported_and_dispatch_g8_g6_g12(monkeypatch):
    """CPU dispatch test: _hw_supported accepts G in {6, 8, 12} (rejects G=4), and fwd/dq/dkdv dispatch on G=8."""
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import QSABlockIndex

    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 3))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: types.SimpleNamespace(cuda_stream=0))

    # Construct 16B-aligned CPU tensors (contiguous [T, H, 256] BF16)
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

    # Verify fwd, dq, dkdv all hit the CUDA HW path for G=8 (Hq=16, Hkv=2, T_q=16 -> 16*8=128)
    calls = []

    def _fake_fwd(*args):
        # args: ... HQ, KVH, G, T_q, n_tiles, stream
        calls.append(("fwd", args[-6], args[-5], args[-4], args[-3]))
        return 0

    def _fake_dq(*args):
        # args: ... HQ, G, T_q, n_q_tiles, kv_heads, stream
        calls.append(("dq", args[-6], args[-5], args[-4], args[-2]))
        return 0

    def _fake_dkdv(*args):
        # args: ... HQ, G, n_tiles, kv_heads, key_tile, stream
        calls.append(("dkdv", args[-6], args[-5], args[-3], args[-2]))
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

    assert calls == [
        ("fwd", 16, 2, 8, 16),
        ("dq", 16, 8, 16, 2),
        ("dkdv", 16, 8, 2, 16),
    ]

    # Verify block_index.py enables 128-row tiles (query_tile=16) for G=8
    bi_src = (Path(_arch.__file__).resolve().parent / "attention/qsa/block_index.py").read_text(encoding="utf-8")
    assert "group in (6, 8, 12)" in bi_src


@pytest.mark.skipif(not _sm103a_available(), reason="Requires sm_103a B300 GPU")
@pytest.mark.parametrize("hq,hkv", ((16, 2), (8, 1), (24, 2), (12, 2)))
@pytest.mark.parametrize("dkdv_mode", ("default", "v3", "splitq"))
def test_gpu_k5_qsa_tcgen05_g8_vs_triton_parity(monkeypatch, hq, hkv, dkdv_mode):
    """End-to-end sm_103a GPU precision parity: QSA tcgen05 (fwd+dq+dkdv) vs Triton reference on G=8 (TP1/TP2) & G=6/12."""
    from miles.kernels.attention.qsa import block_attention as ba
    from miles.kernels.attention.qsa.block_index import build_qsa_block_index

    if not ba.hw_kernels_available():
        pytest.skip("QSA sm_103a .so libraries not built yet")

    torch.manual_seed(500 + hq * 10 + hkv)
    # Packed 3-sequence varlen batch covering partial tail blocks, multi-query-tile & multi-key-tile boundaries
    cu_seqlens = torch.tensor([0, 37, 173, 321], device="cuda", dtype=torch.int32)
    T = int(cu_seqlens[-1].item())
    D = 256
    ratio = 4
    n_blocks = sum((int(cu_seqlens[i + 1] - cu_seqlens[i]) + ratio - 1) // ratio for i in range(cu_seqlens.numel() - 1))

    # Build valid sparse block selections (mix of dense early tokens and sparse later tokens)
    K_sel = 24
    blocks = torch.full((T, K_sel), -1, device="cuda", dtype=torch.int32)
    block_off = 0
    for s_idx in range(cu_seqlens.numel() - 1):
        s0, s1 = int(cu_seqlens[s_idx]), int(cu_seqlens[s_idx + 1])
        seq_len = s1 - s0
        for pos in range(seq_len):
            n_whole = pos // ratio
            if n_whole > 0:
                k_take = min(n_whole, K_sel)
                perm = torch.randperm(n_whole, device="cuda", dtype=torch.int32)[:k_take]
                blocks[s0 + pos, :k_take] = block_off + perm
        block_off += (seq_len + ratio - 1) // ratio
    assert block_off == n_blocks

    q = torch.randn((T, hq, D), device="cuda", dtype=torch.bfloat16) * 0.3
    k = torch.randn((T, hkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    v = torch.randn((T, hkv, D), device="cuda", dtype=torch.bfloat16) * 0.3
    do = torch.randn((T, hq, D), device="cuda", dtype=torch.bfloat16) * 0.3
    scale = D ** -0.5

    # --- 1. Reference: pure Triton (force HW disabled) ---
    monkeypatch.setattr(ba, "_load_hw_kernels", lambda: None)
    idx_ref = build_qsa_block_index(blocks, cu_seqlens, compress_ratio=ratio, num_heads=hq, num_kv_heads=hkv)
    q_ref = q.clone().requires_grad_(True)
    k_ref = k.clone().requires_grad_(True)
    v_ref = v.clone().requires_grad_(True)
    out_ref = ba.qsa_block_attention(q_ref, k_ref, v_ref, idx_ref, scale)
    out_ref.backward(do)

    # --- 2. CUDA tcgen05 (fwd + dq + selected dkdv backend) ---
    monkeypatch.undo()
    monkeypatch.setenv("MILES_QSA_DKDV_V3", "1" if dkdv_mode == "v3" else "0")
    monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q", "1" if dkdv_mode == "splitq" else "0")
    if dkdv_mode == "splitq":
        monkeypatch.setenv("MILES_QSA_DKDV_SPLIT_Q_CHUNK", "64")
    monkeypatch.setitem(ba._DKDV_V3_STATE, "loaded", False)
    monkeypatch.setitem(ba._SPLITQ_STATE, "loaded", False)

    idx_hw = build_qsa_block_index(blocks, cu_seqlens, compress_ratio=ratio, num_heads=hq, num_kv_heads=hkv)
    if hq // hkv == 8:
        assert idx_hw.query_tile == 16
    q_hw = q.clone().requires_grad_(True)
    k_hw = k.clone().requires_grad_(True)
    v_hw = v.clone().requires_grad_(True)
    out_hw = ba.qsa_block_attention(q_hw, k_hw, v_hw, idx_hw, scale)
    out_hw.backward(do)

    torch.testing.assert_close(out_hw.float(), out_ref.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(q_hw.grad.float(), q_ref.grad.float(), atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_hw.grad.float(), k_ref.grad.float(), atol=4e-2, rtol=3e-2)
    torch.testing.assert_close(v_hw.grad.float(), v_ref.grad.float(), atol=4e-2, rtol=3e-2)
