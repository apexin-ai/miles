"""0-GPU unit tests for Stage-1 audit fixes (P1-1, P2-1..P2-5) on Qwen3.8 perf branch."""

from __future__ import annotations

import ast
import importlib
import sys
import types
from pathlib import Path

import pytest
import torch


def _scatter_reference(decoder_input, token_positions, image_embeddings, *, tp_rank=0, sequence_parallel=False, window_start=None):
    pos = token_positions.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    if window_start is not None:
        pos = pos - int(window_start)
    if sequence_parallel:
        pos = pos - int(tp_rank) * decoder_input.shape[0]
    mask = (pos >= 0) & (pos < decoder_input.shape[0])
    out = decoder_input.clone()
    if mask.any():
        idx = torch.nonzero(mask, as_tuple=False).flatten()
        out[pos[idx], 0] = image_embeddings[idx].to(out.dtype)
    return out + image_embeddings.sum().to(out.dtype) * 0


def test_p1_1_vision_py_keeps_image_positions_on_cpu():
    """vision.py must NOT move image_positions to GPU via _to_device."""
    vision_path = Path(__file__).resolve().parents[3] / "miles_plugins/models/qwen3_8_next/vision.py"
    src = vision_path.read_text()
    tree = ast.parse(src)
    assigns = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "image_positions":
                    assigns.append(ast.get_source_segment(src, node.value))
    assert assigns, "Expected image_positions assignment in vision.py"
    for expr in assigns:
        assert "_to_device" not in expr, f"image_positions must stay on CPU, got: {expr}"
        assert "ids_host" in expr


def test_p1_1_and_p2_4_scatter_cpu_parity_and_0d_2d_and_mtp():
    """Verify CPU scatter_image_embeddings parity, MTPImageEmbedding CPU positions, and 0D/2D token_positions."""
    from miles_plugins.models.qwen3_8_next.vision_inputs import scatter_image_embeddings
    from miles_plugins.models.qwen3_8_next.vision_mtp import MTPImageEmbedding

    torch.manual_seed(0)
    # 1. Basic + SP partial + SP empty + zero imgs + CP window + no_dec_grad
    cases = [
        dict(S=8, pos=torch.tensor([1, 4, 6]), tp_rank=0, sp=False, ws=None, dec_grad=True),
        dict(S=4, pos=torch.tensor([1, 4, 6]), tp_rank=1, sp=True, ws=None, dec_grad=True),
        dict(S=4, pos=torch.tensor([0, 1]), tp_rank=1, sp=True, ws=None, dec_grad=True),
        dict(S=6, pos=torch.tensor([], dtype=torch.long), tp_rank=0, sp=False, ws=None, dec_grad=True),
        dict(S=4, pos=torch.tensor([2, 5, 7]), tp_rank=0, sp=False, ws=4, dec_grad=True),
        dict(S=6, pos=torch.tensor([0, 3]), tp_rank=0, sp=False, ws=None, dec_grad=False),
        # [P2-4] 0D scalar and 2D token_positions
        dict(S=6, pos=torch.tensor(2), tp_rank=0, sp=False, ws=None, dec_grad=True),
        dict(S=6, pos=torch.tensor([[1, 4]]), tp_rank=0, sp=False, ws=None, dec_grad=True),
    ]
    for c in cases:
        n_img = c["pos"].numel()
        dec1 = torch.randn(c["S"], 1, 8, requires_grad=c["dec_grad"])
        emb1 = torch.randn(n_img, 8, requires_grad=True)
        dec2 = dec1.detach().clone().requires_grad_(c["dec_grad"])
        emb2 = emb1.detach().clone().requires_grad_(True)

        out1 = scatter_image_embeddings(
            dec1, c["pos"], emb1, tp_rank=c["tp_rank"], sequence_parallel=c["sp"], window_start=c["ws"]
        )
        out2 = _scatter_reference(
            dec2, c["pos"], emb2, tp_rank=c["tp_rank"], sequence_parallel=c["sp"], window_start=c["ws"]
        )
        assert torch.equal(out1, out2)
        grad_out = torch.randn_like(out1)
        out1.backward(grad_out)
        out2.backward(grad_out)
        assert torch.equal(emb1.grad, emb2.grad)
        if c["dec_grad"]:
            assert torch.equal(dec1.grad, dec2.grad)

    # 2. MTPImageEmbedding keeps shifted image_positions on CPU and produces exact shifted scatter
    dec = torch.randn(8, 1, 8, requires_grad=True)
    emb = torch.randn(2, 8, requires_grad=True)
    img_pos_cpu = torch.tensor([2, 5], dtype=torch.long)
    assert img_pos_cpu.device.type == "cpu"
    mtp = MTPImageEmbedding(
        embedding=lambda input_ids, position_ids: dec,
        image_positions=img_pos_cpu,
        image_embeddings=emb,
        tp_rank=0,
        sequence_parallel=False,
    )
    out_mtp = mtp(input_ids=None, position_ids=None)
    assert torch.equal(out_mtp[1, 0], emb[0])
    assert torch.equal(out_mtp[4, 0], emb[1])
    assert torch.equal(out_mtp[2, 0], dec[2, 0])


def test_p1_1_scatter_cuda_branch_pins_memory_and_uses_non_blocking(monkeypatch):
    """Simulate CUDA device path on 0-GPU host to verify pin_memory() + non_blocking=True."""
    from miles_plugins.models.qwen3_8_next import vision_inputs as vi

    pin_calls = []
    to_calls = []

    class _FakeCudaTensor:
        def __init__(self, inner: torch.Tensor):
            self._inner = inner
            self.device = types.SimpleNamespace(type="cuda")
            self.dtype = inner.dtype
            self.ndim = inner.ndim
            self.shape = inner.shape

        def clone(self):
            return _FakeCudaTensor(self._inner.clone())

        def __getitem__(self, item):
            sub = self._inner[item]
            return _FakeCudaTensor(sub)

        def index_copy_(self, dim, index, source):
            self._inner.index_copy_(dim, index, source._inner if isinstance(source, _FakeCudaTensor) else source)
            return self

        def index_select(self, dim, index):
            return _FakeCudaTensor(self._inner.index_select(dim, index))

        def to(self, *args, **kwargs):
            return self

        def sum(self):
            return self._inner.sum()

        def __add__(self, other):
            return self._inner + other

    orig_pin = torch.Tensor.pin_memory
    orig_to = torch.Tensor.to

    def _spy_pin(self, *args, **kwargs):
        pin_calls.append(tuple(self.tolist()))
        return self

    def _spy_to(self, *args, **kwargs):
        dev = kwargs.get("device")
        if getattr(dev, "type", None) == "cuda":
            to_calls.append((tuple(self.tolist()), kwargs.get("non_blocking")))
            return self
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: False)
    monkeypatch.setattr(torch.Tensor, "pin_memory", _spy_pin)
    monkeypatch.setattr(torch.Tensor, "to", _spy_to)

    dec = _FakeCudaTensor(torch.zeros(6, 1, 4))
    emb = _FakeCudaTensor(torch.ones(2, 4))
    out = vi.scatter_image_embeddings(dec, torch.tensor([1, 4]), emb)

    assert len(pin_calls) == 2, f"Expected dst_cpu & src_cpu pinned, got {pin_calls}"
    assert to_calls == [((1, 4), True), ((0, 1), True)], f"Unexpected H2D calls: {to_calls}"
    assert torch.all(out[1, 0] == 1) and torch.all(out[4, 0] == 1) and torch.all(out[0, 0] == 0)


def test_p2_1_and_p2_2_swiglu_zero_width_and_grad_enabled_guards(monkeypatch):
    """Verify y.shape[-1]==0 returns None (no ZeroDivisionError) and grad-enabled requires_grad falls back."""
    from miles.kernels.moe_swiglu import moe_weighted_swiglu_cuda as sw

    called = {"n": 0}

    class _DummyLib:
        def __getattr__(self, name):
            def _fn(*args, **kwargs):
                called["n"] += 1
                return 0
            return _fn

    monkeypatch.setattr(sw, "_get_lib", lambda: _DummyLib())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    # [P2-1] shape[-1] == 0 must return None cleanly across all 4 wrappers (no ZeroDivisionError)
    y0 = torch.empty((4, 0), dtype=torch.bfloat16)
    g0 = torch.empty((4, 0), dtype=torch.bfloat16)
    w0 = torch.ones((4,), dtype=torch.float32)
    y0_3d = torch.empty((4, 1, 0), dtype=torch.bfloat16)
    g0_3d = torch.empty((4, 1, 0), dtype=torch.bfloat16)

    assert sw.fast_weighted_swiglu_fwd(y0, w0) is None
    assert sw.fast_weighted_swiglu_bwd(g0, y0, w0) is None
    assert sw.fast_swiglu_fwd(y0_3d) is None
    assert sw.fast_swiglu_bwd(g0_3d, y0_3d) is None
    assert called["n"] == 0

    # [P2-2] grad_enabled + requires_grad must return None so external callers keep autograd graph
    y_req = torch.randn((4, 16), dtype=torch.bfloat16, requires_grad=True)
    y_no = torch.randn((4, 16), dtype=torch.bfloat16, requires_grad=False)
    g_req = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=True)
    g_no = torch.randn((4, 8), dtype=torch.bfloat16, requires_grad=False)
    w_req = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    w_no = torch.ones((4,), dtype=torch.float32, requires_grad=False)

    with torch.enable_grad():
        assert sw.fast_swiglu_fwd(y_req) is None
        assert sw.fast_weighted_swiglu_fwd(y_req, w_no) is None
        assert sw.fast_weighted_swiglu_fwd(y_no, w_req) is None
        assert sw.fast_swiglu_bwd(g_req, y_no) is None
        assert sw.fast_weighted_swiglu_bwd(g_no, y_req, w_no) is None
    assert called["n"] == 0


def test_p2_3_gdn_kernel_unwraps_only_torchdynamo_orig_callable(monkeypatch):
    """gdn_kernel('fla') must unwrap _torchdynamo_orig_callable, NOT arbitrary __wrapped__ decorators."""
    from miles_plugins.models import linear_attn as la

    def _raw_inner(*args, **kwargs):
        return "raw"

    def _dispatch_wrapper(*args, **kwargs):
        return "dispatched"

    _dispatch_wrapper.__wrapped__ = _raw_inner  # e.g. @functools.wraps / @dispatch (NO _torchdynamo_orig_callable)

    def _dynamo_disabled(*args, **kwargs):
        return "dynamo_disabled"

    _dynamo_disabled._torchdynamo_orig_callable = _dispatch_wrapper
    _dynamo_disabled.__wrapped__ = _raw_inner

    fake_mod = types.SimpleNamespace(chunk_gated_delta_rule=_dynamo_disabled)
    monkeypatch.setitem(sys.modules, "fla", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fla.ops", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "fla.ops.gated_delta_rule", fake_mod)

    monkeypatch.setenv("MILES_GDN_BYPASS_DYNAMO", "1")
    assert la.gdn_kernel("fla") is _dispatch_wrapper

    # When only __wrapped__ exists (no _torchdynamo_orig_callable), must NOT strip it
    fake_mod.chunk_gated_delta_rule = _dispatch_wrapper
    assert la.gdn_kernel("fla") is _dispatch_wrapper

    # When bypass disabled, returns outer callable untouched
    fake_mod.chunk_gated_delta_rule = _dynamo_disabled
    monkeypatch.setenv("MILES_GDN_BYPASS_DYNAMO", "0")
    assert la.gdn_kernel("fla") is _dynamo_disabled


def test_p2_5_hc_fallback_dtype_and_cuda_wrapper_dtype_assert():
    """Verify hc_fused_v2 fallback casts dz2 to mm_dtype and hc_fused_cuda asserts dz2.dtype == mm_in.dtype."""
    from miles.kernels.hyper_connection import hc_fused_cuda as hcu

    # Check source contains .to(mm_dtype) on the saved_z2 non-CUDA fallback
    v2_path = Path(__file__).resolve().parents[3] / "miles/kernels/hyper_connection/hc_fused_v2.py"
    src = v2_path.read_text()
    assert "dz2 = (((dmixed.float() / n).repeat(1, n) * mm_in) * g * (1.0 - g)).to(mm_dtype)" in src

    # Runtime dtype mismatch assertion in norm_and_mix_bwd & mix_bwd_only
    z2 = torch.zeros((2, 16), dtype=torch.bfloat16)
    x2d = torch.zeros((2, 16), dtype=torch.bfloat16)
    w = torch.zeros((16,), dtype=torch.bfloat16)
    rstd = torch.ones((2,), dtype=torch.float32)
    dmixed = torch.zeros((2, 4), dtype=torch.bfloat16)
    mm_in_bf16 = torch.zeros((2, 16), dtype=torch.bfloat16)
    dz2_f32 = torch.zeros((2, 16), dtype=torch.float32)

    with pytest.raises(AssertionError, match="dz2.dtype"):
        hcu.norm_and_mix_bwd(z2, x2d, w, rstd, dmixed, mm_in_bf16, dz2_f32, 2)
    with pytest.raises(AssertionError, match="dz2.dtype"):
        hcu.mix_bwd_only(z2, mm_in_bf16, dmixed, dz2_f32, 2)
