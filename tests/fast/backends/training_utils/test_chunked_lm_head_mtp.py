"""CPU + GPU numerical parity tests for K3: chunked_lm_head + MTP (main loss, MTP loss, and gradients)."""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.training_utils.loss.hub import chunked_lm_head as clh
from miles.kernels.softmax import token_log_softmax as tls


class _MTPLossAutoScaler(torch.autograd.Function):
    """Minimal replica of Megatron's MTPLossAutoScaler for CPU/GPU parity tests."""

    main_loss_backward_scale = torch.tensor(1.0)

    @staticmethod
    def forward(ctx, output: torch.Tensor, mtp_loss: torch.Tensor):
        ctx.save_for_backward(mtp_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (mtp_loss,) = ctx.saved_tensors
        scale = _MTPLossAutoScaler.main_loss_backward_scale.to(mtp_loss.device, mtp_loss.dtype)
        return grad_output, torch.ones_like(mtp_loss) * scale


def _cpu_row_statistics(logits, rows, targets, *, vocab, temperature=1.0, with_entropy=False):
    sel = logits.index_select(0, rows).float()[:, : vocab.n_unpadded]
    logit_max = sel.max(dim=-1).values
    d = (sel - logit_max.unsqueeze(-1)) / temperature
    exp_d = torch.exp(d)
    sum_exp = exp_d.sum(dim=-1)
    sum_exp_logit = (exp_d * d).sum(dim=-1) if with_entropy else None
    local_t = targets - vocab.start
    in_shard = (local_t >= 0) & (local_t < vocab.n_unpadded)
    safe_t = local_t.clamp(0, max(vocab.n_unpadded - 1, 0))
    tlog = d.gather(1, safe_t.unsqueeze(-1)).squeeze(-1)
    tlog = torch.where(in_shard, tlog, torch.zeros_like(tlog))
    return tls.ShardStats(logit_max=logit_max, sum_exp=sum_exp, sum_exp_logit=sum_exp_logit, target_logit=tlog)


def _cpu_write_logits_grad(
    logits, out, *, rows, targets, stats, grad_log_probs, grad_entropy, vocab, temperature=1.0
):
    sel = logits.index_select(0, rows).float()
    d = (sel[:, : vocab.n_unpadded] - stats.logit_max.unsqueeze(-1)) / temperature
    probs = torch.exp(d - stats.log_sum_exp.unsqueeze(-1))
    g_lp = grad_log_probs.float().unsqueeze(-1)
    grad = -g_lp * probs
    local_t = targets - vocab.start
    in_shard = (local_t >= 0) & (local_t < vocab.n_unpadded)
    idx = torch.nonzero(in_shard, as_tuple=False).flatten()
    if idx.numel() > 0:
        grad[idx, local_t[idx]] += grad_log_probs.float()[idx]
    grad = grad / temperature
    full_grad = torch.zeros_like(sel)
    full_grad[:, : vocab.n_unpadded] = grad
    out.index_copy_(0, rows, full_grad.to(out.dtype))


class _DummyOutputLayer(nn.Module):
    def __init__(self, hidden_size: int, vocab_size: int, dtype=torch.float32, device="cpu"):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, hidden_size, dtype=dtype, device=device) * 0.05)
        self.bias = None
        self.sequence_parallel = False
        self.gradient_accumulation_fusion = False
        self.tp_group = None

    def forward(self, hidden_states, weight=None, runtime_gather_output=None):
        w = weight if weight is not None else self.weight
        return F.linear(hidden_states, w, self.bias), None


@pytest.mark.parametrize("mtp_detach_heads", (True, False))
@pytest.mark.parametrize("T,chunk_size", ((24, 7), (16, 16), (24, 1024)))
def test_k3_chunked_lm_head_plus_mtp_cpu_exact_parity(monkeypatch, mtp_detach_heads, T, chunk_size):
    """Chunked main LM head + chunked MTP CE match unchunked main loss, MTP loss, and ALL parameter gradients."""
    monkeypatch.setattr(tls, "row_statistics", _cpu_row_statistics)
    monkeypatch.setattr(tls, "write_logits_grad", _cpu_write_logits_grad)
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD", "1")
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "1")
    monkeypatch.setattr(clh, "get_chunk_size", lambda: chunk_size)
    monkeypatch.setattr("miles.backends.training_utils.parallel.get_parallel_state", lambda: types.SimpleNamespace(tp=types.SimpleNamespace(group=None)))

    torch.manual_seed(123 + T + chunk_size + int(mtp_detach_heads))
    H, V = 32, 64
    h_main_base = torch.randn(T, 1, H, dtype=torch.float32)
    h_mtp_base = torch.randn(T, 1, H, dtype=torch.float32)
    input_ids = torch.randint(0, V, (1, T), dtype=torch.long)
    # Prompt tokens [0..T//3) masked out, response tokens [T//3..T-1) scored
    resp_rows = torch.arange(T // 3, T - 1, dtype=torch.long)
    main_targets = input_ids[0, resp_rows + 1]
    mtp_labels = torch.roll(input_ids, shifts=-2, dims=-1)
    mtp_mask = torch.zeros((1, T), dtype=torch.float32)
    mtp_mask[0, T // 3 : T - 2] = 1.0
    mtp_scale = 0.2

    out_ref = _DummyOutputLayer(H, V)
    out_chk = _DummyOutputLayer(H, V)
    out_chk.weight.data.copy_(out_ref.weight.data)

    # --- Reference (unchunked main + unchunked MTP) ---
    h_main_ref = h_main_base.clone().requires_grad_(True)
    h_mtp_ref = h_mtp_base.clone().requires_grad_(True)
    w_mtp_ref = out_ref.weight.detach() if mtp_detach_heads else out_ref.weight
    mtp_logits_ref, _ = out_ref(h_mtp_ref, weight=w_mtp_ref)
    mtp_ce_ref = F.cross_entropy(mtp_logits_ref.squeeze(1), mtp_labels.squeeze(0), reduction="none").unsqueeze(0)
    mtp_loss_ref = (mtp_ce_ref * mtp_mask).sum() * mtp_scale / mtp_mask.sum().clamp(min=1)
    h_main_ref_scaled = _MTPLossAutoScaler.apply(h_main_ref, mtp_loss_ref)
    main_logits_ref, _ = out_ref(h_main_ref_scaled)
    main_lp_ref = F.log_softmax(main_logits_ref.squeeze(1)[resp_rows], dim=-1).gather(
        1, main_targets.unsqueeze(-1)
    ).squeeze(-1)
    main_loss_ref = (-main_lp_ref).mean()
    main_loss_ref.backward()

    # --- Chunked (chunked main LM head + chunked MTP CE) ---
    h_main_chk = h_main_base.clone().requires_grad_(True)
    h_mtp_chk = h_mtp_base.clone().requires_grad_(True)
    w_mtp_chk = out_chk.weight.detach() if mtp_detach_heads else out_chk.weight
    mtp_ce_chk = clh.chunked_mtp_ce(out_chk, h_mtp_chk, w_mtp_chk, False, mtp_labels, tp_group=None)
    mtp_loss_chk = (mtp_ce_chk * mtp_mask).sum() * mtp_scale / mtp_mask.sum().clamp(min=1)
    h_main_chk_scaled = _MTPLossAutoScaler.apply(h_main_chk, mtp_loss_chk)
    deferred = clh.capture_hidden_for_chunked_lm_head(
        hidden_states=h_main_chk_scaled,
        output_layer=out_chk,
        output_weight=None,
    )
    main_lp_chk, _ = clh.chunked_lm_head_fused_log_probs(deferred, resp_rows, main_targets, tp_group=None)
    main_loss_chk = (-main_lp_chk).mean()
    main_loss_chk.backward()

    torch.testing.assert_close(mtp_ce_chk, mtp_ce_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mtp_loss_chk, mtp_loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(main_loss_chk, main_loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_main_chk.grad, h_main_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_mtp_chk.grad, h_mtp_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_chk.weight.grad, out_ref.weight.grad, atol=1e-5, rtol=1e-5)


def test_k3_allow_mtp_default_off_and_install_hook(monkeypatch):
    """MILES_CHUNKED_LM_HEAD_ALLOW_MTP defaults OFF (zero 125B change); opt-in hooks _q38_checkpointed_mtp_ce."""
    import sys

    monkeypatch.delenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", raising=False)
    assert clh.allow_mtp() is False
    assert clh.is_mtp_enabled() is False

    # Verify model.py gates MTP chunked_lm_head behind MILES_CHUNKED_LM_HEAD_ALLOW_MTP
    model_src = (Path(__file__).resolve().parents[4] / "miles/backends/megatron_utils/model.py").read_text(
        encoding="utf-8"
    )
    assert 'MILES_CHUNKED_LM_HEAD_ALLOW_MTP' in model_src
    assert 'maybe_install_chunked_mtp_ce()' in model_src

    # Verify maybe_install_chunked_mtp_ce hooks Patch 0008 cleanly
    called_orig = []
    def _orig_mtp_ce(*args):
        called_orig.append(args)
        return "orig"

    fake_mtp = types.ModuleType("megatron.core.transformer.multi_token_prediction")
    fake_mtp._q38_checkpointed_mtp_ce = _orig_mtp_ce
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", types.ModuleType("megatron.core"))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", types.ModuleType("megatron.core.transformer"))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.multi_token_prediction", fake_mtp)

    monkeypatch.setattr(clh, "_MTP_CE_INSTALLED", False)
    assert clh.maybe_install_chunked_mtp_ce() is False  # default OFF

    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "1")
    assert clh.maybe_install_chunked_mtp_ce() is True
    assert fake_mtp._q38_checkpointed_mtp_ce is not _orig_mtp_ce
    # runtime_gather_output=True falls back cleanly to original
    res = fake_mtp._q38_checkpointed_mtp_ce(
        _DummyOutputLayer(8, 16), torch.zeros(4, 1, 8), None, True, torch.zeros(1, 4, dtype=torch.long), None
    )
    assert res == "orig" and len(called_orig) == 1
    monkeypatch.setattr(clh, "_MTP_CE_INSTALLED", False)
    monkeypatch.setattr(clh, "_MTP_CE_FALLBACK_HIT", False)


def test_k3_k4_adaptive_recompute_chunked_mtp_fail_closed_gate(monkeypatch):
    """P1-KREV-01: adaptive_recompute must keep full-logits reserve unless main head is active,
    Patch 0008 hook is installed, and no MTP fallback occurred."""
    import sys
    from miles.kernels import adaptive_recompute as ar

    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD", "1")
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "1")
    monkeypatch.setattr(clh, "_MTP_CE_INSTALLED", False)
    monkeypatch.setattr(clh, "_MTP_CE_FALLBACK_HIT", False)
    monkeypatch.setattr(clh, "_MAIN_HEAD_CHUNKED_ACTIVE", False)

    # 1. Env flags ON, Patch 0008 missing -> maybe_install returns False and adaptive_recompute stays fail-closed
    fake_mtp_no_patch = types.ModuleType("megatron.core.transformer.multi_token_prediction")
    monkeypatch.setitem(sys.modules, "megatron", types.ModuleType("megatron"))
    monkeypatch.setitem(sys.modules, "megatron.core", types.ModuleType("megatron.core"))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer", types.ModuleType("megatron.core.transformer"))
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.multi_token_prediction", fake_mtp_no_patch)

    assert clh.maybe_install_chunked_mtp_ce() is False
    with clh.chunked_lm_head_runtime_scope(True):
        assert clh.is_chunked_mtp_runtime_active() is False
        assert ar._chunked_lm_head_mtp_active() is False

    # 2. Patch 0008 present & installed, but main head ineligible (runtime_scope(False)) -> fail-closed
    fake_mtp_ok = types.ModuleType("megatron.core.transformer.multi_token_prediction")
    fake_mtp_ok._q38_checkpointed_mtp_ce = lambda *a: "orig"
    monkeypatch.setitem(sys.modules, "megatron.core.transformer.multi_token_prediction", fake_mtp_ok)
    assert clh.maybe_install_chunked_mtp_ce() is True
    with clh.chunked_lm_head_runtime_scope(False):
        assert clh.is_chunked_mtp_runtime_active() is False
        assert ar._chunked_lm_head_mtp_active() is False

    # 3. Both main head active & Patch 0008 installed & no fallback -> active!
    with clh.chunked_lm_head_runtime_scope(True):
        assert clh.is_chunked_mtp_runtime_active() is True
        assert ar._chunked_lm_head_mtp_active() is True

        # 4. Runtime fallback triggered (e.g. runtime_gather_output=True) -> immediately fail-closed!
        out = fake_mtp_ok._q38_checkpointed_mtp_ce(
            _DummyOutputLayer(8, 16), torch.zeros(4, 1, 8), None, True, torch.zeros(1, 4, dtype=torch.long), None
        )
        assert out == "orig"
        assert clh.is_chunked_mtp_runtime_active() is False
        assert ar._chunked_lm_head_mtp_active() is False

    # 5. Outside scope -> always False
    assert clh.is_chunked_mtp_runtime_active() is False
    assert ar._chunked_lm_head_mtp_active() is False
    monkeypatch.setattr(clh, "_MTP_CE_INSTALLED", False)
    monkeypatch.setattr(clh, "_MTP_CE_FALLBACK_HIT", False)


@pytest.mark.parametrize("mtp_detach_heads", (True, False))
def test_k3_zero_supervised_tokens_packed_boundary_and_main_grad(monkeypatch, mtp_detach_heads):
    """Edge cases: zero supervised tokens (empty resp_rows + zero mtp_mask), packed boundary, and main_grad fusion."""
    import sys

    monkeypatch.setattr(tls, "row_statistics", _cpu_row_statistics)
    monkeypatch.setattr(tls, "write_logits_grad", _cpu_write_logits_grad)
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD", "1")
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "1")
    monkeypatch.setattr(clh, "get_chunk_size", lambda: 6)
    monkeypatch.setattr("miles.backends.training_utils.parallel.get_parallel_state", lambda: types.SimpleNamespace(tp=types.SimpleNamespace(group=None)))

    # 1. Zero supervised tokens: empty resp_rows and all-zero mtp_mask -> finite zero loss and zero grads
    T, H, V = 16, 16, 32
    out_z = _DummyOutputLayer(H, V)
    h_main_z = torch.randn(T, 1, H, requires_grad=True)
    h_mtp_z = torch.randn(T, 1, H, requires_grad=True)
    w_mtp_z = out_z.weight.detach() if mtp_detach_heads else out_z.weight
    mtp_labels = torch.randint(0, V, (1, T), dtype=torch.long)
    mtp_ce_z = clh.chunked_mtp_ce(out_z, h_mtp_z, w_mtp_z, False, mtp_labels, tp_group=None)
    mtp_loss_z = (mtp_ce_z * torch.zeros((1, T))).sum()
    h_main_z_s = _MTPLossAutoScaler.apply(h_main_z, mtp_loss_z)
    deferred_z = clh.capture_hidden_for_chunked_lm_head(
        hidden_states=h_main_z_s, output_layer=out_z, output_weight=None
    )
    empty_rows = torch.empty((0,), dtype=torch.long)
    empty_targets = torch.empty((0,), dtype=torch.long)
    lp_z, _ = clh.chunked_lm_head_fused_log_probs(deferred_z, empty_rows, empty_targets, tp_group=None)
    assert lp_z.numel() == 0
    (lp_z.sum() + (h_main_z_s * 0).sum()).backward()
    assert torch.all(h_main_z.grad == 0)
    assert torch.all(h_mtp_z.grad == 0)
    if out_z.weight.grad is not None:
        assert torch.all(out_z.weight.grad == 0)

    # 2. Packed two-sequence boundary + gradient_accumulation_fusion=True main_grad parity
    fake_wgrad = types.ModuleType("fused_weight_gradient_mlp_cuda")
    fake_wgrad.wgrad_gemm_accum_fp32 = lambda h_c, dlogits_c, main_grad: main_grad.addmm_(dlogits_c.t(), h_c)
    monkeypatch.setitem(sys.modules, "fused_weight_gradient_mlp_cuda", fake_wgrad)

    torch.manual_seed(999 + int(mtp_detach_heads))
    h_main_b = torch.randn(T, 1, H)
    h_mtp_b = torch.randn(T, 1, H)
    input_ids = torch.randint(0, V, (1, T), dtype=torch.long)
    # Two packed sequences [0..8) and [8..16); boundary positions 7 and 15 masked out
    resp_rows = torch.tensor([2, 3, 4, 5, 6, 10, 11, 12, 13, 14], dtype=torch.long)
    main_targets = input_ids[0, resp_rows + 1]
    mtp_mask = torch.zeros((1, T))
    mtp_mask[0, [2, 3, 4, 5, 10, 11, 12, 13]] = 1.0

    out_ref = _DummyOutputLayer(H, V)
    out_chk = _DummyOutputLayer(H, V)
    out_chk.weight.data.copy_(out_ref.weight.data)
    out_chk.gradient_accumulation_fusion = True
    out_chk.weight.main_grad = torch.zeros_like(out_chk.weight)
    out_chk.weight.grad_added_to_main_grad = False

    h_m_ref = h_main_b.clone().requires_grad_(True)
    h_p_ref = h_mtp_b.clone().requires_grad_(True)
    w_p_ref = out_ref.weight.detach() if mtp_detach_heads else out_ref.weight
    mtp_logits_r, _ = out_ref(h_p_ref, weight=w_p_ref)
    mtp_ce_r = F.cross_entropy(mtp_logits_r.squeeze(1), mtp_labels.squeeze(0), reduction="none").unsqueeze(0)
    mtp_loss_r = (mtp_ce_r * mtp_mask).sum() * 0.2 / mtp_mask.sum()
    h_m_ref_s = _MTPLossAutoScaler.apply(h_m_ref, mtp_loss_r)
    main_logits_r, _ = out_ref(h_m_ref_s)
    main_lp_r = F.log_softmax(main_logits_r.squeeze(1)[resp_rows], dim=-1).gather(1, main_targets.unsqueeze(-1)).squeeze(-1)
    (-main_lp_r).mean().backward()

    h_m_chk = h_main_b.clone().requires_grad_(True)
    h_p_chk = h_mtp_b.clone().requires_grad_(True)
    w_p_chk = out_chk.weight.detach() if mtp_detach_heads else out_chk.weight
    mtp_ce_c = clh.chunked_mtp_ce(out_chk, h_p_chk, w_p_chk, False, mtp_labels, tp_group=None)
    mtp_loss_c = (mtp_ce_c * mtp_mask).sum() * 0.2 / mtp_mask.sum()
    h_m_chk_s = _MTPLossAutoScaler.apply(h_m_chk, mtp_loss_c)
    deferred_c = clh.capture_hidden_for_chunked_lm_head(
        hidden_states=h_m_chk_s, output_layer=out_chk, output_weight=None
    )
    main_lp_c, _ = clh.chunked_lm_head_fused_log_probs(deferred_c, resp_rows, main_targets, tp_group=None)
    (-main_lp_c).mean().backward()

    assert out_chk.weight.grad_added_to_main_grad is True
    torch.testing.assert_close(out_chk.weight.main_grad, out_ref.weight.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_m_chk.grad, h_m_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_p_chk.grad, h_p_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.parametrize("mtp_detach_heads", (True, False))
def test_gpu_k3_chunked_lm_head_plus_mtp_cuda_parity(monkeypatch, mtp_detach_heads):
    """Real Triton + CUDA parity test of chunked_lm_head + chunked_mtp_ce vs unchunked reference."""
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD", "1")
    monkeypatch.setenv("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "1")
    monkeypatch.setattr(clh, "get_chunk_size", lambda: 1024)
    monkeypatch.setattr("miles.backends.training_utils.parallel.get_parallel_state", lambda: types.SimpleNamespace(tp=types.SimpleNamespace(group=None)))

    torch.manual_seed(777 + int(mtp_detach_heads))
    T, H, V = 2500, 2048, 4096
    h_main_base = torch.randn(T, 1, H, device="cuda", dtype=torch.bfloat16)
    h_mtp_base = torch.randn(T, 1, H, device="cuda", dtype=torch.bfloat16)
    input_ids = torch.randint(0, V, (1, T), device="cuda", dtype=torch.long)
    resp_rows = torch.arange(500, T - 1, device="cuda", dtype=torch.long)
    main_targets = input_ids[0, resp_rows + 1]
    mtp_labels = torch.roll(input_ids, shifts=-2, dims=-1)
    mtp_mask = torch.zeros((1, T), device="cuda", dtype=torch.float32)
    mtp_mask[0, 500 : T - 2] = 1.0

    out_ref = _DummyOutputLayer(H, V, dtype=torch.bfloat16, device="cuda")
    out_chk = _DummyOutputLayer(H, V, dtype=torch.bfloat16, device="cuda")
    out_chk.weight.data.copy_(out_ref.weight.data)

    h_main_ref = h_main_base.clone().requires_grad_(True)
    h_mtp_ref = h_mtp_base.clone().requires_grad_(True)
    w_mtp_ref = out_ref.weight.detach() if mtp_detach_heads else out_ref.weight
    mtp_logits_ref, _ = out_ref(h_mtp_ref, weight=w_mtp_ref)
    mtp_ce_ref = F.cross_entropy(mtp_logits_ref.squeeze(1).float(), mtp_labels.squeeze(0), reduction="none").unsqueeze(0)
    mtp_loss_ref = (mtp_ce_ref * mtp_mask).sum() * 0.2 / mtp_mask.sum()
    h_main_ref_s = _MTPLossAutoScaler.apply(h_main_ref, mtp_loss_ref)
    main_logits_ref, _ = out_ref(h_main_ref_s)
    main_lp_ref = F.log_softmax(main_logits_ref.squeeze(1)[resp_rows].float(), dim=-1).gather(
        1, main_targets.unsqueeze(-1)
    ).squeeze(-1)
    main_loss_ref = (-main_lp_ref).mean()
    main_loss_ref.backward()

    h_main_chk = h_main_base.clone().requires_grad_(True)
    h_mtp_chk = h_mtp_base.clone().requires_grad_(True)
    w_mtp_chk = out_chk.weight.detach() if mtp_detach_heads else out_chk.weight
    mtp_ce_chk = clh.chunked_mtp_ce(out_chk, h_mtp_chk, w_mtp_chk, False, mtp_labels, tp_group=None)
    mtp_loss_chk = (mtp_ce_chk * mtp_mask).sum() * 0.2 / mtp_mask.sum()
    h_main_chk_s = _MTPLossAutoScaler.apply(h_main_chk, mtp_loss_chk)
    deferred = clh.capture_hidden_for_chunked_lm_head(
        hidden_states=h_main_chk_s, output_layer=out_chk, output_weight=None
    )
    main_lp_chk, _ = clh.chunked_lm_head_fused_log_probs(deferred, resp_rows, main_targets, tp_group=None)
    main_loss_chk = (-main_lp_chk).mean()
    main_loss_chk.backward()

    torch.testing.assert_close(mtp_loss_chk, mtp_loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(main_loss_chk, main_loss_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(h_main_chk.grad.float(), h_main_ref.grad.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(h_mtp_chk.grad.float(), h_mtp_ref.grad.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_chk.weight.grad.float(), out_ref.weight.grad.float(), atol=2e-2, rtol=2e-2)


def test_model_output_layer_guard_accepts_linear_cross_entropy_module():
    """Megatron 0.19+ GPTModel instantiates LinearCrossEntropyModule(ColumnParallelLinear) as output_layer."""
    from pathlib import Path

    model_src = (
        Path(__file__).resolve().parents[4] / "miles" / "backends" / "megatron_utils" / "model.py"
    ).read_text(encoding="utf-8")
    assert 'type(_out_layer).__name__ in ("ColumnParallelLinear", "LinearCrossEntropyModule")' in model_src
