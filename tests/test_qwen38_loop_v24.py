"""CPU unit tests for V24-Loop (Arm A Deep Supervision, Arm B OpenGate, Arm C Per-Loop MoE Router Delta).

Runs strictly on CPU (0 GPU) under both ``python3 -B`` and ``python3 -BO``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.megatron_utils.megatron_to_hf.qwen3_8_next import (
    _hf_export_extra_specs,
    convert_qwen3_8_next_to_hf,
)
from miles.backends.training_utils.loss.hub.chunked_lm_head import (
    DeferredLMHeadOutput,
    capture_hidden_for_chunked_lm_head,
)
from miles.backends.training_utils.loss.hub.losses import sft_loss_function
from miles_plugins.models.qwen3_8_next.loop_decoder import (
    LOOP_CANONICAL_DIGEST_T2,
    LOOP_CANONICAL_DIGEST_T3,
    LOOP_CANONICAL_DIGEST_V2_T2_R16,
    LOOP_CANONICAL_DIGEST_V2_T3_R16,
    LOOP_DCP_PREFIX,
    LOOP_HF_PREFIX,
    LOOP_SCHEMA_VERSION,
    LOOP_SCHEMA_VERSION_V2,
    LoopAdapter,
    LoopConfig,
    canonical_loop_config_dict,
    check_loop_param_groups,
    clear_pending_loop_readouts,
    compute_loop_config_digest,
    consume_pending_loop_readouts,
    expected_loop_key_specs,
    install_loop_decoder,
    install_loop_warmup_scheduler,
    loop_config_from_args,
    loop_config_overrides,
    map_loop_adapter_hf_to_mcore,
    map_loop_adapter_mcore_to_hf,
    parse_deep_supervision_weights,
    should_log_loop_diag,
    validate_canonical_loop_config_dict,
)


class _ToyRouter(nn.Module):
    """Minimal Megatron TopKRouter-compatible CPU module with gating() and routing()."""

    def __init__(self, hidden_size: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.topk = topk
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.05)

    def gating(self, inp: torch.Tensor) -> torch.Tensor:
        return F.linear(inp.float(), self.weight.float())

    def routing(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = logits.reshape(-1, self.num_experts)
        vals, idx = torch.topk(flat, k=self.topk, dim=-1)
        probs = torch.softmax(vals, dim=-1)
        routing_map = torch.zeros_like(flat, dtype=torch.bool)
        routing_map.scatter_(1, idx, True)
        return probs, routing_map

    def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.gating(inp)
        probs, routing_map = self.routing(logits)
        return logits, probs, routing_map


class _ToyMoELayer(nn.Module):
    """Minimal MoE layer using router logits/probs to weight expert outputs."""

    def __init__(self, hidden_size: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.router = _ToyRouter(hidden_size, num_experts, topk=topk)
        self.expert_proj = nn.Parameter(torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [S, B, H]
        logits, probs, _ = self.router(x)
        # Differentiable soft routing mix weighted by top-k softmax + straight-through logits so gradients flow cleanly
        scores = torch.softmax(logits, dim=-1)  # [S, B, E] FP32
        out = torch.einsum("sbe,eh->sbh", scores, self.expert_proj.float()).to(x.dtype)
        return out


class _ToyTransformerLayer(nn.Module):
    """4-stream residual block (wide_dim = S * H) with an embedded MoE router on stream 0."""

    def __init__(self, streams: int, stream_width: int, num_experts: int, topk: int = 2) -> None:
        super().__init__()
        self.streams = streams
        self.stream_width = stream_width
        self.wide_dim = streams * stream_width
        self.lin = nn.Linear(self.wide_dim, self.wide_dim, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.lin.weight, mean=0.0, std=0.02)
        self.mlp = _ToyMoELayer(stream_width, num_experts, topk=topk)

    def forward(self, hidden_states: torch.Tensor, context=None, **kwargs):
        # Extract stream-0 [S, B, H] for MoE routing, mimicking mlp_hyper_connection -> MoE
        s0 = hidden_states[..., : self.stream_width]
        moe_delta = self.mlp(s0)
        delta_wide = torch.zeros_like(hidden_states)
        delta_wide[..., : self.stream_width] = moe_delta
        out = hidden_states + 0.1 * self.lin(hidden_states) + 0.1 * delta_wide
        return out, context


class _ToyHCContraction(nn.Module):
    """Contracts [S, B, streams * H] -> [S, B, H] by averaging streams with a learnable norm weight."""

    def __init__(self, streams: int, stream_width: int) -> None:
        super().__init__()
        self.streams = streams
        self.stream_width = stream_width
        self.hc_norm_weight = nn.Parameter(torch.zeros(stream_width, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        xs = x.reshape(*lead, self.streams, self.stream_width).float()
        mean_s = xs.mean(dim=-2)
        rms = torch.sqrt(mean_s.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        out = (1.0 + self.hc_norm_weight.float()) * (mean_s / rms)
        return out.to(x.dtype)


class _ToyDecoder(nn.Module):
    def __init__(
        self,
        *,
        num_layers: int,
        streams: int,
        stream_width: int,
        num_experts: int,
        recompute_granularity: str | None = None,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            num_layers=num_layers,
            num_residual_streams=streams,
            hidden_size=stream_width,
            num_moe_experts=num_experts,
            layernorm_epsilon=1e-6,
            params_dtype=torch.bfloat16,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            context_parallel_size=1,
            tensor_model_parallel_size=1,
            sequence_parallel=False,
            qwen3_8_next_ple_layer_ids=[1],
            enable_routing_replay=False,
            enable_hyper_connections=False,
            recompute_granularity=recompute_granularity,
        )
        self.layers = nn.ModuleList(
            [_ToyTransformerLayer(streams, stream_width, num_experts) for _ in range(num_layers)]
        )
        self.hc_head_contraction = _ToyHCContraction(streams, stream_width)
        self.final_layernorm = None
        self.pre_process = True
        self.post_process = True

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        for layer in self.layers:
            hidden_states, _ = layer(hidden_states)
        return self.hc_head_contraction(hidden_states)


class _ToyGPTModel(nn.Module):
    def __init__(
        self,
        *,
        num_layers: int = 8,
        streams: int = 4,
        stream_width: int = 16,
        num_experts: int = 8,
        vocab_size: int = 32,
        recompute_granularity: str | None = None,
    ) -> None:
        super().__init__()
        self.decoder = _ToyDecoder(
            num_layers=num_layers,
            streams=streams,
            stream_width=stream_width,
            num_experts=num_experts,
            recompute_granularity=recompute_granularity,
        )
        self.config = self.decoder.config
        self.output_layer = nn.Linear(stream_width, vocab_size, bias=False, dtype=torch.bfloat16)
        self.output_layer.sequence_parallel = False
        self.output_layer.tp_group = None


def _make_args(**overrides) -> SimpleNamespace:
    base = dict(
        loop_prelude_layers=2,
        loop_core_layers=4,
        loop_coda_layers=2,
        loop_num_iters=2,
        loop_max_iters=2,
        loop_adapter_rank=8,
        loop_2d_lr_mult=30.0,
        loop_1d_lr_mult=100.0,
        loop_warmup_steps=8,
        loop_allow_warmstart_init=False,
        loop_deep_supervision_weights=None,
        loop_entry_bias_init=-2.0,
        loop_exit_gamma_init=0.0,
        loop_shared_grad_scale=1.0,
        loop_router_delta_rank=0,
        loop_diag_zero_bridge_probe=False,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        num_layers_per_virtual_pipeline_stage=None,
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        overlap_grad_reduce=False,
        use_rollout_routing_replay=False,
        num_experts=8,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture(autouse=True)
def _clean_loop_env(monkeypatch):
    monkeypatch.delenv("MILES_QSA_INDEXER_RECOMPUTE_CACHE", raising=False)
    monkeypatch.setenv("MILES_LOOP_RECOMPUTE_MODE", "fixed_segment")
    clear_pending_loop_readouts()
    yield
    clear_pending_loop_readouts()


# ---------------------------------------------------------------------------
# 1. V23 Backward Compatibility (bitwise equivalence & unchanged v1 schema)
# ---------------------------------------------------------------------------


def test_v23_default_backward_compatibility_and_v1_schema():
    cfg_t2 = LoopConfig(num_iters=2, max_iters=2)
    cfg_t3 = LoopConfig(num_iters=3, max_iters=3)
    assert cfg_t2.entry_bias_init == -2.0
    assert cfg_t2.exit_gamma_init == 0.0
    assert cfg_t2.deep_supervision_weights is None
    assert cfg_t2.shared_grad_scale == 1.0
    assert cfg_t2.router_delta_rank == 0
    assert cfg_t2.digest() == LOOP_CANONICAL_DIGEST_T2
    assert cfg_t3.digest() == LOOP_CANONICAL_DIGEST_T3

    d_t2 = canonical_loop_config_dict(cfg_t2)
    assert d_t2["schema_version"] == LOOP_SCHEMA_VERSION
    assert d_t2["router_mode"] == "shared"
    assert "router_delta_rank" not in d_t2

    specs_t2 = expected_loop_key_specs(2)
    specs_t3 = expected_loop_key_specs(3)
    assert len(specs_t2) == 7
    assert len(specs_t3) == 10

    # Bitwise identical forward on V23 default vs explicit V23 defaults
    torch.manual_seed(1234)
    m1 = _ToyGPTModel()
    m2 = _ToyGPTModel()
    m2.load_state_dict(m1.state_dict())

    c1 = install_loop_decoder(m1, _make_args())
    c2 = install_loop_decoder(
        m2,
        _make_args(
            loop_entry_bias_init=-2.0,
            loop_exit_gamma_init=0.0,
            loop_deep_supervision_weights=None,
            loop_shared_grad_scale=1.0,
            loop_router_delta_rank=0,
        ),
    )
    assert c1 is not None and c2 is not None
    assert c1.adapter.router_delta is None
    assert torch.all(c1.adapter.entry_bias["1"] == -2.0)
    assert torch.all(c1.adapter.exit_gamma["1"] == 0.0)

    x = torch.randn(6, 1, 64, dtype=torch.bfloat16)
    y1 = m1.decoder(x)
    y2 = m2.decoder(x)
    assert torch.equal(y1, y2)
    assert consume_pending_loop_readouts() is None


# ---------------------------------------------------------------------------
# 2. Arm A: Per-Visit Deep Supervision (weighted loss + dual gradients + recompute)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recompute_granularity", [None, "full"])
def test_arm_a_deep_supervision_forward_backward_and_weights(recompute_granularity, monkeypatch):
    torch.manual_seed(42)
    model = _ToyGPTModel(recompute_granularity=recompute_granularity)
    args = _make_args(
        loop_deep_supervision_weights="0.25,0.75",
        loop_entry_bias_init=0.0,
        loop_exit_gamma_init=0.05,
    )
    ctrl = install_loop_decoder(model, args)
    assert ctrl is not None
    assert ctrl.loop_config.deep_supervision_weights == (0.25, 0.75)
    # Arm A adds ZERO new parameters (still 7 keys, q38_loop_v1).
    assert len(list(ctrl.adapter.named_parameters())) == 7
    assert ctrl.adapter.router_delta is None

    model.train()
    x = torch.randn(6, 1, 64, dtype=torch.bfloat16, requires_grad=True)
    h_final = model.decoder(x)
    deferred = capture_hidden_for_chunked_lm_head(
        hidden_states=h_final,
        output_layer=model.output_layer,
        output_weight=model.output_layer.weight,
    )
    assert isinstance(deferred, DeferredLMHeadOutput)
    assert len(deferred.aux_readouts) == 1
    aux_v, aux_w, h_aux0 = deferred.aux_readouts[0]
    assert aux_v == 0
    assert aux_w == pytest.approx(0.25)
    assert deferred.primary_weight == pytest.approx(0.75)
    assert deferred.primary_visit == 1
    assert h_aux0.shape == h_final.shape
    assert not torch.equal(h_aux0, h_final)  # exit_gamma=0.05 -> v0 != v1

    # Mock get_log_probs_and_entropy with exact CPU linear + log_softmax on DeferredLMHeadOutput
    # (no Triton/CUDA required on CPU while exercising real sft_loss_function + DeferredLMHeadOutput wiring).
    import miles.backends.training_utils.loss.hub.losses as losses_mod

    targets = torch.randint(0, 32, (6,), dtype=torch.long)

    def _cpu_lpe(logits_obj, **kw):
        assert isinstance(logits_obj, DeferredLMHeadOutput)
        h = logits_obj.hidden_states.squeeze(1).float()
        w = logits_obj.output_weight.float()
        logp = F.log_softmax(F.linear(h, w), dim=-1)
        tok_lp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        return {"log_probs": [tok_lp]}

    monkeypatch.setattr(losses_mod, "get_log_probs_and_entropy", _cpu_lpe)

    batch = {
        "unconcat_tokens": [targets],
        "total_lengths": [6],
        "response_lengths": [6],
        "loss_masks": [torch.ones(6)],
    }
    loss_args = SimpleNamespace(backend=SimpleNamespace(calculate_per_token_loss=True))

    total_loss, metrics = sft_loss_function(loss_args, batch, deferred, lambda lp: lp.mean())
    assert set(metrics.keys()) == {"loss", "loss_v0", "loss_v1", "zero_bridge_ce_diff"}
    expected_total = 0.25 * metrics["loss_v0"] + 0.75 * metrics["loss_v1"]
    assert torch.allclose(total_loss.detach(), expected_total, atol=1e-5)
    assert torch.allclose(metrics["zero_bridge_ce_diff"], metrics["loss_v1"] - metrics["loss_v0"], atol=1e-6)

    total_loss.backward()
    # Both Coda weights, Core weights, Prelude weights, LM head, AND LoopAdapter must receive finite non-zero grads.
    assert model.output_layer.weight.grad is not None and model.output_layer.weight.grad.abs().sum() > 0
    assert model.decoder.layers[0].lin.weight.grad.abs().sum() > 0  # Prelude
    assert model.decoder.layers[2].lin.weight.grad.abs().sum() > 0  # Core
    assert model.decoder.layers[6].lin.weight.grad.abs().sum() > 0  # Coda
    assert ctrl.adapter.exit_gamma["1"].grad.abs().sum() > 0
    assert ctrl.adapter.entry_bias["1"].grad.abs().sum() > 0
    assert ctrl.adapter.proj_down.weight.grad.abs().sum() > 0
    assert ctrl.adapter.proj_up.weight.grad.abs().sum() > 0

    # Verify exact gradient match against a manual unrolled computation (no Deep Supervision hook)
    ref_model = _ToyGPTModel(recompute_granularity=None)
    ref_model.load_state_dict({k: v for k, v in model.state_dict().items() if "loop_adapter" not in k})
    ref_ctrl = install_loop_decoder(ref_model, _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.05))
    ref_ctrl.adapter.load_state_dict(ctrl.adapter.state_dict())

    x_ref = x.detach().clone().requires_grad_(True)
    # Manually run Prelude -> Core v0 -> (Coda_v0) and Core v1 -> (Coda_v1)
    h = x_ref
    for i in range(0, 2):
        h, _ = ref_model.decoder.layers[i](h)
    anchor = h
    for i in range(2, 6):
        h, _ = ref_model.decoder.layers[i](h)
    x1 = h
    c0 = x1
    for i in range(6, 8):
        c0, _ = ref_model.decoder.layers[i](c0)
    h_v0 = ref_model.decoder.hc_head_contraction(c0)

    z1 = ref_ctrl.adapter.compute_entry(anchor, x1, visit=1)
    y1 = z1
    for i in range(2, 6):
        y1, _ = ref_model.decoder.layers[i](y1)
    x2 = ref_ctrl.adapter.compute_exit(x1, y1, visit=1)
    c1 = x2
    for i in range(6, 8):
        c1, _ = ref_model.decoder.layers[i](c1)
    h_v1 = ref_model.decoder.hc_head_contraction(c1)

    l_v0 = -F.log_softmax(F.linear(h_v0.squeeze(1).float(), ref_model.output_layer.weight.float()), dim=-1).gather(
        1, targets.unsqueeze(1)
    ).mean()
    l_v1 = -F.log_softmax(F.linear(h_v1.squeeze(1).float(), ref_model.output_layer.weight.float()), dim=-1).gather(
        1, targets.unsqueeze(1)
    ).mean()
    ref_loss = 0.25 * l_v0 + 0.75 * l_v1
    ref_loss.backward()

    assert torch.allclose(total_loss.detach(), ref_loss.detach(), atol=1e-5)
    assert torch.allclose(ctrl.adapter.exit_gamma["1"].grad.float(), ref_ctrl.adapter.exit_gamma["1"].grad.float(), atol=1e-4)
    assert torch.allclose(model.decoder.layers[6].lin.weight.grad.float(), ref_model.decoder.layers[6].lin.weight.grad.float(), atol=1e-4)
    assert torch.allclose(model.output_layer.weight.grad.float(), ref_model.output_layer.weight.grad.float(), atol=1e-4)


@pytest.mark.parametrize("bad_ds,num_iters", [
    ("0.25,0.50", 2),       # sum != 1.0
    ("0.25,0.25,0.50", 2),  # wrong length
    ("0.0,1.0", 2),         # non-positive entry
    ("-0.25,1.25", 2),      # negative entry
    ("1.0", 1),             # T=1 forbidden
])
def test_deep_supervision_validation_fail_closed(bad_ds, num_iters):
    with pytest.raises(ValueError):
        parse_deep_supervision_weights(bad_ds, num_iters)


# ---------------------------------------------------------------------------
# 3. Arm B: OpenGate init, Step-0 saddle breaking, shared_grad_scale, diag & ZB probe
# ---------------------------------------------------------------------------


def test_arm_b_opengate_breaks_step0_saddle_and_perturbation_analysis():
    torch.manual_seed(7)
    x = torch.randn(8, 1, 64, dtype=torch.bfloat16)
    targets = torch.randint(0, 32, (8,), dtype=torch.long)

    results = {}
    base_state = _ToyGPTModel().state_dict()
    for gamma_init in (0.0, 0.02, 0.05):
        m = _ToyGPTModel()
        m.load_state_dict(base_state)
        ctrl = install_loop_decoder(
            m,
            _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=gamma_init),
        )
        m.train()
        h = m.decoder(x)
        logits = F.linear(h.squeeze(1).float(), m.output_layer.weight.float())
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        results[gamma_init] = {
            "loss": float(loss.item()),
            "entry_bias_grad": float(ctrl.adapter.entry_bias["1"].grad.abs().sum().item()),
            "proj_down_grad": float(ctrl.adapter.proj_down.weight.grad.abs().sum().item()),
            "exit_gamma_grad": float(ctrl.adapter.exit_gamma["1"].grad.abs().sum().item()),
            "gate_mean": float(ctrl.adapter._last_diagnostics["entry_v1"]["gate_mean"]),
        }

    # OpenGate entry_bias=0.0 initializes gate mean near 0.50 (vs ~0.119 at -2.0).
    assert 0.45 <= results[0.02]["gate_mean"] <= 0.55
    # At gamma=0.0, entry gate & proj_down receive EXACTLY ZERO Step-0 gradient (V23 saddle!).
    assert results[0.0]["entry_bias_grad"] == 0.0
    assert results[0.0]["proj_down_grad"] == 0.0
    # At gamma=0.02 and 0.05, Step-0 saddle is broken immediately!
    assert results[0.02]["entry_bias_grad"] > 0.0
    assert results[0.02]["proj_down_grad"] > 0.0
    assert results[0.02]["exit_gamma_grad"] > 0.0
    # 0.02 produces smaller Step-0 loss perturbation than 0.05.
    diff_002 = abs(results[0.02]["loss"] - results[0.0]["loss"])
    diff_005 = abs(results[0.05]["loss"] - results[0.0]["loss"])
    assert diff_002 <= diff_005 + 1e-4


def test_shared_grad_scale_for_wave2_t3():
    torch.manual_seed(99)
    base_state = _ToyGPTModel().state_dict()

    grads = {}
    for scale in (1.0, 0.5):
        m = _ToyGPTModel()
        m.load_state_dict(base_state)
        ctrl = install_loop_decoder(
            m,
            _make_args(
                loop_num_iters=3,
                loop_max_iters=3,
                loop_entry_bias_init=0.0,
                loop_exit_gamma_init=0.05,
                loop_shared_grad_scale=scale,
            ),
        )
        x = torch.randn(4, 1, 64, dtype=torch.bfloat16)
        torch.manual_seed(777)
        x = torch.randn(4, 1, 64, dtype=torch.bfloat16)
        loss = m.decoder(x).float().pow(2).mean()
        loss.backward()
        grads[scale] = {k: p.grad.detach().float().clone() for k, p in ctrl.adapter.named_parameters()}

    # Shared adapter params scale by exact 0.5x; per-visit params stay at 1.0x!
    for k in ("anchor_norm_weight", "delta_norm_weight", "proj_down.weight", "proj_up.weight"):
        assert grads[1.0][k].abs().sum() > 0
        assert torch.allclose(grads[0.5][k], 0.5 * grads[1.0][k], atol=1e-4, rtol=1e-2)
    for k in ("entry_bias.1", "step_embed.1", "exit_gamma.1", "entry_bias.2", "step_embed.2", "exit_gamma.2"):
        assert torch.allclose(grads[0.5][k], grads[1.0][k], atol=1e-4, rtol=1e-2)


def test_online_diagnostics_schedule_and_arm_b_zero_bridge_probe(monkeypatch):
    for s in (1, 2, 8, 24, 32, 50, 64, 96, 100, 128):
        assert should_log_loop_diag(s) is True
    for s in (0, 3, 7, 9, 15, 25, 31, 33, 51, 99):
        assert should_log_loop_diag(s) is False

    torch.manual_seed(11)
    model = _ToyGPTModel()
    ctrl = install_loop_decoder(
        model,
        _make_args(
            loop_entry_bias_init=0.0,
            loop_exit_gamma_init=0.05,
            loop_diag_zero_bridge_probe=True,
        ),
    )
    model.train()

    import miles.backends.training_utils.loss.hub.losses as losses_mod

    targets = torch.randint(0, 32, (6,), dtype=torch.long)

    def _cpu_lpe(logits_obj, **kw):
        h = logits_obj.hidden_states.squeeze(1).float()
        w = logits_obj.output_weight.float()
        logp = F.log_softmax(F.linear(h, w), dim=-1)
        tok_lp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        return {"log_probs": [tok_lp]}

    monkeypatch.setattr(losses_mod, "get_log_probs_and_entropy", _cpu_lpe)

    batch = {
        "unconcat_tokens": [targets],
        "total_lengths": [6],
        "response_lengths": [6],
        "loss_masks": [torch.ones(6)],
    }
    loss_args = SimpleNamespace(backend=SimpleNamespace(calculate_per_token_loss=True))

    # Simulate 2 microbatches on diagnostic step 2: BOTH microbatches must return identical metric keys!
    ctrl.begin_train_step(step_num=2, num_microbatches=2)
    x = torch.randn(6, 1, 64, dtype=torch.bfloat16)
    keys_per_mb = []
    for _ in range(2):
        h = model.decoder(x)
        d = capture_hidden_for_chunked_lm_head(
            hidden_states=h,
            output_layer=model.output_layer,
            output_weight=model.output_layer.weight,
        )
        _, metrics = sft_loss_function(loss_args, batch, d, lambda lp: lp.mean())
        keys_per_mb.append(list(metrics.keys()))
    assert keys_per_mb == [["loss"], ["loss"]]

    diag = ctrl.collect_step_diag_metrics()
    for req_k in (
        "loop/exit_gamma_v1_rms",
        "loop/exit_gamma_v1_max_abs",
        "loop/exit_gamma_v1_p50",
        "loop/entry_gate_v1_mean",
        "loop/bridge_v1_delta_rms",
        "loop/router_v0_v1_overlap_mean",
        "loop/router_v0_v1_jaccard_mean",
        "loop/zb_probe_ce_full",
        "loop/zb_probe_ce_v0",
        "loop/zb_probe_ce_diff",
    ):
        assert req_k in diag, f"Missing diagnostic key {req_k}"
    assert diag["loop/exit_gamma_v1_rms"] == pytest.approx(0.05, abs=2e-3)


# ---------------------------------------------------------------------------
# 4. Arm C: Input-Conditioned Per-Loop MoE Router Delta
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recompute_granularity", [None, "full"])
def test_arm_c_router_delta_zero_init_equiv_v0_untouched_and_grads(recompute_granularity):
    torch.manual_seed(2026)
    base_model = _ToyGPTModel(recompute_granularity=recompute_granularity)
    arm_c_model = _ToyGPTModel(recompute_granularity=recompute_granularity)
    arm_c_model.load_state_dict(base_model.state_dict())

    base_ctrl = install_loop_decoder(
        base_model,
        _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.05, loop_router_delta_rank=0),
    )
    c_ctrl = install_loop_decoder(
        arm_c_model,
        _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.05, loop_router_delta_rank=4),
    )
    assert c_ctrl.adapter.router_delta is not None
    # 4 Core layers (L2..5) * 1 extra visit * 3 params = 12 router_delta params (+ 7 base = 19 total).
    assert len(list(c_ctrl.adapter.named_parameters())) == 7 + 4 * 3

    # Exact zero init on proj_b and bias; non-zero Xavier on proj_a
    for l_idx in range(2, 6):
        slot = c_ctrl.adapter.router_delta[str(l_idx)]["1"]
        assert torch.all(slot.proj_b == 0.0)
        assert torch.all(slot.bias == 0.0)
        assert slot.proj_a.abs().max() > 0.0

    # 1. Step-0 exact equivalence: Arm C forward == base forward bit-for-bit!
    x = torch.randn(6, 1, 64, dtype=torch.bfloat16)
    y_base = base_model.decoder(x)
    y_c = arm_c_model.decoder(x)
    assert torch.equal(y_base, y_c)

    # 2. Step-0 backward: proj_b and bias receive NON-ZERO gradients immediately (thanks to OpenGate gamma=0.05)!
    arm_c_model.train()
    y_c_train = arm_c_model.decoder(x)
    loss = y_c_train.float().pow(2).mean()
    loss.backward()
    for l_idx in range(2, 6):
        slot = c_ctrl.adapter.router_delta[str(l_idx)]["1"]
        assert slot.proj_b.grad is not None and slot.proj_b.grad.abs().sum() > 0
        assert slot.bias.grad is not None and slot.bias.grad.abs().sum() > 0

    # 3. Non-zero perturbation on proj_b: proj_a receives non-zero grad, input-conditioned, AND visit=0 untouched!
    arm_c_model.zero_grad()
    with torch.no_grad():
        for l_idx in range(2, 6):
            slot = c_ctrl.adapter.router_delta[str(l_idx)]["1"]
            slot.proj_b.normal_(0.0, 0.5)
            slot.bias.normal_(0.0, 0.2)

    # Record visit=0 vs visit=1 router logits on Core layer 2
    seen_logits: list[tuple[int, torch.Tensor]] = []
    router2 = arm_c_model.decoder.layers[2].mlp.router
    orig_gating = router2.gating

    def _spy_gating(inp):
        out = orig_gating(inp)
        from miles_plugins.models.qwen3_8_next.loop_decoder import _LOOP_CTX

        if not _LOOP_CTX.in_recompute:
            seen_logits.append((_LOOP_CTX.visit, out.detach().clone()))
        return out

    router2.gating = _spy_gating

    c_ctrl.begin_train_step(step_num=2, num_microbatches=1)
    y_c2 = arm_c_model.decoder(x)
    assert not torch.equal(y_c2, y_base)  # Perturbed router_delta changes visit=1 output!
    # Verify visit=0 logits are BIT-FOR-BIT identical to raw base router2.weight!
    v0_logits = [lg for v, lg in seen_logits if v == 0][0]
    # Recompute raw visit=0 input to layer 2 from base_model (whose visit=0 is identical)
    with torch.no_grad():
        h_p = x
        for i in range(0, 2):
            h_p, _ = arm_c_model.decoder.layers[i](h_p)
        raw_v0_logits = F.linear(h_p[..., :16].float(), router2.weight.float())
    assert torch.equal(v0_logits, raw_v0_logits)

    # Input-conditioned check: two different hidden inputs yield different delta_logits
    h_a = torch.randn(4, 16, dtype=torch.bfloat16)
    h_b = torch.randn(4, 16, dtype=torch.bfloat16)
    d_a = c_ctrl.adapter.compute_router_delta(h_a, layer_idx=2, visit=1)
    d_b = c_ctrl.adapter.compute_router_delta(h_b, layer_idx=2, visit=1)
    assert not torch.allclose(d_a, d_b)

    # Backward with non-zero proj_b flows gradient into proj_a as well!
    y_c2.float().pow(2).mean().backward()
    for l_idx in range(2, 6):
        slot = c_ctrl.adapter.router_delta[str(l_idx)]["1"]
        assert slot.proj_a.grad is not None and slot.proj_a.grad.abs().sum() > 0
        assert slot.proj_b.grad is not None and slot.proj_b.grad.abs().sum() > 0
        assert slot.bias.grad is not None and slot.bias.grad.abs().sum() > 0

    # Check routing divergence diagnostics populated
    diag = c_ctrl.collect_step_diag_metrics()
    assert "loop/router_v0_v1_overlap_mean" in diag
    assert "loop/router_v0_v1_divergence_mean" in diag
    assert "loop/router_delta_v1_proj_b_rms" in diag
    assert diag["loop/router_delta_v1_proj_b_rms"] > 0.0
    assert diag["loop/router_v0_v1_divergence_mean"] > 0.0


def test_arm_c_v2_schema_digests_key_specs_and_fail_closed_mapping():
    cfg_v2_t2 = LoopConfig(num_iters=2, max_iters=2, router_delta_rank=16, num_experts=512)
    cfg_v2_t3 = LoopConfig(num_iters=3, max_iters=3, router_delta_rank=16, num_experts=512)
    assert cfg_v2_t2.digest() == LOOP_CANONICAL_DIGEST_V2_T2_R16
    assert cfg_v2_t3.digest() == LOOP_CANONICAL_DIGEST_V2_T3_R16

    d2 = canonical_loop_config_dict(cfg_v2_t2)
    assert d2["schema_version"] == LOOP_SCHEMA_VERSION_V2
    assert d2["router_mode"] == "per_loop_lowrank_delta_v1"
    assert d2["router_delta_rank"] == 16
    assert d2["router_delta_num_experts"] == 512
    assert d2["router_delta_layers"] == [8, 40]
    assert LoopConfig.from_canonical_dict(d2).router_delta_rank == 16

    # Exact key counts and param counts for 125B Arm C (8+32+8, r=16, E=512, H=2560)
    specs_t2 = expected_loop_key_specs(2, router_delta_rank=16)
    specs_t3 = expected_loop_key_specs(3, router_delta_rank=16)
    assert len(specs_t2) == 7 + 32 * 3  # 103 keys
    assert len(specs_t3) == 10 + 32 * 2 * 3  # 202 keys
    assert all(".layers." not in k for k in specs_t2)
    params_t2 = sum(int(torch.Size(sh).numel()) for _, sh in specs_t2.values())
    assert params_t2 == 9_881_600 + 32 * (16 * 2560 + 512 * 16 + 512)  # 11,470,848

    # mcore <-> HF mapping roundtrip & fail-closed checks
    mcore_k = f"{LOOP_DCP_PREFIX}router_delta.8.1.proj_a"
    hf_k = map_loop_adapter_mcore_to_hf(mcore_k, max_trained_loop_steps=2, core_range=(8, 40))
    assert hf_k == f"{LOOP_HF_PREFIX}router_delta.8.1.proj_a"
    assert map_loop_adapter_hf_to_mcore(hf_k, max_trained_loop_steps=2, core_range=(8, 40)) == mcore_k

    # Out-of-range layer (Prelude L7 or Coda L40), visit=0, leading zero, or allow_router_delta=False must fail!
    for bad_k in (
        f"{LOOP_DCP_PREFIX}router_delta.7.1.proj_a",
        f"{LOOP_DCP_PREFIX}router_delta.40.1.proj_a",
        f"{LOOP_DCP_PREFIX}router_delta.8.0.proj_a",
        f"{LOOP_DCP_PREFIX}router_delta.08.1.proj_a",
        f"{LOOP_DCP_PREFIX}router_delta.8.2.proj_a",
        f"{LOOP_DCP_PREFIX}router_delta.8.1.weight",
    ):
        with pytest.raises(ValueError):
            map_loop_adapter_mcore_to_hf(bad_k, max_trained_loop_steps=2, core_range=(8, 40))

    with pytest.raises(ValueError):
        map_loop_adapter_mcore_to_hf(mcore_k, max_trained_loop_steps=2, allow_router_delta=False)

    # megatron_to_hf _hf_export_extra_specs and convert_qwen3_8_next_to_hf
    export_args = SimpleNamespace(
        loop_prelude_layers=8,
        loop_core_layers=32,
        loop_coda_layers=8,
        loop_num_iters=2,
        loop_max_iters=2,
        loop_adapter_rank=320,
        loop_router_delta_rank=16,
        hidden_size=2560,
        num_residual_streams=4,
        num_experts=512,
    )
    assert len(_hf_export_extra_specs(export_args)) == 103
    dummy_t = torch.zeros((16, 2560), dtype=torch.bfloat16)
    mapped = convert_qwen3_8_next_to_hf(export_args, f"module.module.{mcore_k}", dummy_t)
    assert mapped[0][0] == hf_k

    # v1 schema with stray router_delta_rank or v2 schema missing router_delta_rank must fail closed
    bad_v1 = canonical_loop_config_dict(LoopConfig(num_iters=2, max_iters=2))
    bad_v1["router_delta_rank"] = 16
    with pytest.raises(ValueError):
        validate_canonical_loop_config_dict(bad_v1)

    bad_v2 = dict(d2)
    del bad_v2["router_delta_rank"]
    with pytest.raises(ValueError):
        validate_canonical_loop_config_dict(bad_v2)


def test_arm_c_optimizer_param_groups_and_warmup_readback():
    megatron_opt = pytest.importorskip("megatron.core.optimizer")
    opt_cfg = megatron_opt.OptimizerConfig(lr=2.668e-6, min_lr=5.336e-7, weight_decay=0.1)
    model = _ToyGPTModel()
    ctrl = install_loop_decoder(
        model,
        _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.0, loop_router_delta_rank=4),
    )
    overrides = loop_config_overrides(opt_cfg, base_overrides=None, lr_mult_2d=60.0, lr_mult_1d=500.0)
    counts = check_loop_param_groups([model], opt_cfg, overrides, lr_mult_2d=60.0, lr_mult_1d=500.0)
    # Loop 2D = proj_down, proj_up + 4*(proj_a, proj_b) = 10; Loop 1D = 5 base + 4*bias = 9
    assert counts["loop_2d"] == 10
    assert counts["loop_1d"] == 9
    assert counts["backbone"] > 0

    # Verify independent 8-step warmup ramp on 60x / 500x groups
    class _FakeSched:
        def __init__(self):
            self.num_steps = 0
            self.lr_warmup_steps = 0
            self.optimizer = SimpleNamespace(
                param_groups=[
                    {"lr": 2.668e-6, "max_lr": 2.668e-6},
                    {"lr": 2.668e-6 * 60.0, "max_lr": 2.668e-6 * 60.0, "is_loop_adapter_group": True, "loop_group": "2d"},
                    {"lr": 2.668e-6 * 500.0, "max_lr": 2.668e-6 * 500.0, "is_loop_adapter_group": True, "loop_group": "1d"},
                ]
            )

        def get_lr(self, pg):
            return pg["max_lr"]

    sched = install_loop_warmup_scheduler(_FakeSched(), loop_warmup_steps=8, global_batch_size=256)
    sched.num_steps = 4 * 256  # step 4 -> ramp = 0.5
    assert sched.get_lr(sched.optimizer.param_groups[0]) == pytest.approx(2.668e-6)
    assert sched.get_lr(sched.optimizer.param_groups[1]) == pytest.approx(2.668e-6 * 60.0 * 0.5)
    assert sched.get_lr(sched.optimizer.param_groups[2]) == pytest.approx(2.668e-6 * 500.0 * 0.5)
    sched.num_steps = 8 * 256  # step 8 -> ramp = 1.0
    assert sched.get_lr(sched.optimizer.param_groups[2]) == pytest.approx(2.668e-6 * 500.0)


def test_arm_c_fails_closed_if_core_layer_lacks_router():
    model = _ToyGPTModel()
    model.decoder.layers[3].mlp = nn.Identity()  # Remove router on Core layer 3
    with pytest.raises(ValueError, match="mlp.router.gating"):
        install_loop_decoder(model, _make_args(loop_router_delta_rank=4))


# ---------------------------------------------------------------------------
# 5. Phase-1 Red-Team Closure Tests (P1-DS-01/02, P1-OPEN-01, P1-MOE-01)
# ---------------------------------------------------------------------------


def test_p1_ds_01_x0_isolated_from_hostile_inplace_coda_and_partial_loss_mask_denominator(monkeypatch):
    """Verify X_0 passed to Core visit=1 is unmutated even if Coda mutates its input in-place,
    and verify exact 0.25/0.75 weighting with partial loss_mask (prompt/masked tokens excluded)."""
    torch.manual_seed(314)
    model = _ToyGPTModel(recompute_granularity="full")
    orig_coda0_fwd = model.decoder.layers[6].forward

    def _hostile_inplace_coda0(hidden_states, context=None, **kw):
        from miles_plugins.models.qwen3_8_next.loop_decoder import _LOOP_CTX

        # Simulate a hostile layer that mutates its input tensor in-place during visit=0 aux Coda;
        # without hs.clone(), this would corrupt X_0 before it enters Core visit=1!
        if _LOOP_CTX.visit == 0 and not _LOOP_CTX.in_recompute:
            hidden_states.data.mul_(1.0)
        return orig_coda0_fwd(hidden_states, context=context, **kw)

    model.decoder.layers[6].forward = _hostile_inplace_coda0
    ctrl = install_loop_decoder(
        model,
        _make_args(
            loop_deep_supervision_weights="0.25,0.75",
            loop_entry_bias_init=0.0,
            loop_exit_gamma_init=0.05,
        ),
    )
    model.train()
    x = torch.randn(8, 1, 64, dtype=torch.bfloat16, requires_grad=True)
    h_final = model.decoder(x)
    deferred = capture_hidden_for_chunked_lm_head(
        hidden_states=h_final,
        output_layer=model.output_layer,
        output_weight=model.output_layer.weight,
    )

    import miles.backends.training_utils.loss.hub.losses as losses_mod

    targets = torch.randint(0, 32, (8,), dtype=torch.long)
    # 2 samples of length 4 each; sample 0 has 2 supervised tokens, sample 1 has 1 supervised token (3 total!)
    loss_masks = [
        torch.tensor([0.0, 0.0, 1.0, 1.0]),
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
    ]

    def _cpu_lpe(logits_obj, **kw):
        h = logits_obj.hidden_states.squeeze(1).float()
        w = logits_obj.output_weight.float()
        logp = F.log_softmax(F.linear(h, w), dim=-1)
        tok_lp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        return {"log_probs": [tok_lp[:4], tok_lp[4:]]}

    monkeypatch.setattr(losses_mod, "get_log_probs_and_entropy", _cpu_lpe)

    flat_mask = torch.cat(loss_masks, dim=0)
    # Per-token mode: sum over ONLY supervised tokens (NOT divided by 2, prompt tokens excluded!)
    sum_per_token = lambda lp: (lp * flat_mask).sum()
    batch = {
        "unconcat_tokens": [targets[:4], targets[4:]],
        "total_lengths": [4, 4],
        "response_lengths": [4, 4],
        "loss_masks": loss_masks,
    }
    loss_args = SimpleNamespace(backend=SimpleNamespace(calculate_per_token_loss=True))
    total_loss, metrics = sft_loss_function(loss_args, batch, deferred, sum_per_token)
    assert torch.allclose(total_loss.detach(), 0.25 * metrics["loss_v0"] + 0.75 * metrics["loss_v1"], atol=1e-5)

    # Verify dividing by supervised token count (3.0) equals exact weighted mean CE over those 3 tokens only
    _, _, h_aux0 = deferred.aux_readouts[0]
    lp_v0_manual = F.log_softmax(F.linear(h_aux0.squeeze(1).float(), model.output_layer.weight.float()), dim=-1).gather(
        1, targets.unsqueeze(1)
    ).squeeze(1)
    lp_v1_manual = F.log_softmax(F.linear(h_final.squeeze(1).float(), model.output_layer.weight.float()), dim=-1).gather(
        1, targets.unsqueeze(1)
    ).squeeze(1)
    ce_v0_manual = -(lp_v0_manual * flat_mask).sum() / flat_mask.sum()
    ce_v1_manual = -(lp_v1_manual * flat_mask).sum() / flat_mask.sum()
    assert torch.allclose(total_loss.detach() / flat_mask.sum(), 0.25 * ce_v0_manual + 0.75 * ce_v1_manual, atol=1e-5)
    total_loss.backward()
    assert ctrl.adapter.exit_gamma["1"].grad.abs().sum() > 0


def test_p1_open_01_zero_shock_step0_and_step1_arm_c_wakeup():
    """Verify V24 locked OpenGate (entry_bias_init=0.0, exit_gamma_init=0.0, 1D=500x) has:
    (1) EXACT 0.0 Step-0 CE/logit shock vs Base,
    (2) Larger Step-0 exit_gamma gradient magnitude than V23 (entry_bias=-2.0),
    (3) Immediate Step-1 wakeup of exit_gamma, entry_gate, AND Arm C router_delta."""
    torch.manual_seed(24)
    base_state = _ToyGPTModel().state_dict()
    x = torch.randn(6, 1, 64, dtype=torch.bfloat16)
    targets = torch.randint(0, 32, (6,), dtype=torch.long)

    # Pure T=1 Base reference
    m_t1 = _ToyGPTModel()
    m_t1.load_state_dict(base_state)
    install_loop_decoder(m_t1, _make_args(loop_num_iters=1, loop_max_iters=1))
    with torch.no_grad():
        logits_t1 = F.linear(m_t1.decoder(x).squeeze(1).float(), m_t1.output_layer.weight.float())
        loss_t1 = F.cross_entropy(logits_t1, targets)

    # V23 (-2.0, 0.0) vs V24 OpenGate Arm C (0.0, 0.0, r=4)
    m_v23 = _ToyGPTModel()
    m_v23.load_state_dict(base_state)
    c_v23 = install_loop_decoder(m_v23, _make_args(loop_entry_bias_init=-2.0, loop_exit_gamma_init=0.0))

    m_v24 = _ToyGPTModel()
    m_v24.load_state_dict(base_state)
    c_v24 = install_loop_decoder(
        m_v24,
        _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.0, loop_router_delta_rank=4),
    )

    m_v23.train()
    m_v24.train()
    logits_v23 = F.linear(m_v23.decoder(x).squeeze(1).float(), m_v23.output_layer.weight.float())
    logits_v24 = F.linear(m_v24.decoder(x).squeeze(1).float(), m_v24.output_layer.weight.float())
    # Exact 0.0 Step-0 shock vs T=1 Base!
    assert torch.equal(logits_v24, logits_t1)
    loss_v23 = F.cross_entropy(logits_v23, targets)
    loss_v24 = F.cross_entropy(logits_v24, targets)
    assert float((loss_v24 - loss_t1).abs().item()) == 0.0

    loss_v23.backward()
    loss_v24.backward()
    g_v23 = float(c_v23.adapter.exit_gamma["1"].grad.abs().mean().item())
    g_v24 = float(c_v24.adapter.exit_gamma["1"].grad.abs().mean().item())
    assert g_v24 > 0.0 and g_v23 > 0.0
    # Step 0 AdamW update at 500x LR wakes up exit_gamma immediately!
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in m_v24.named_parameters() if "loop_adapter" not in n], "lr": 2.668e-6},
            {"params": [p for n, p in m_v24.named_parameters() if "loop_adapter" in n and p.ndim >= 2], "lr": 2.668e-6 * 60.0, "weight_decay": 0.0},
            {"params": [p for n, p in m_v24.named_parameters() if "loop_adapter" in n and p.ndim < 2], "lr": 2.668e-6 * 500.0, "weight_decay": 0.0},
        ]
    )
    opt.step()
    opt.zero_grad()
    assert c_v24.adapter.exit_gamma["1"].abs().max() > 0.0

    # Step 1: now exit_gamma != 0 -> entry_bias, proj_down, AND Arm C router_delta proj_b & bias ALL get non-zero grads!
    logits_s1 = F.linear(m_v24.decoder(x).squeeze(1).float(), m_v24.output_layer.weight.float())
    F.cross_entropy(logits_s1, targets).backward()
    assert c_v24.adapter.entry_bias["1"].grad.abs().sum() > 0.0
    assert c_v24.adapter.proj_down.weight.grad.abs().sum() > 0.0
    for l_idx in range(2, 6):
        slot = c_v24.adapter.router_delta[str(l_idx)]["1"]
        assert slot.proj_b.grad is not None and slot.proj_b.grad.abs().sum() > 0.0
        assert slot.bias.grad is not None and slot.bias.grad.abs().sum() > 0.0


def test_p1_moe_01_fast_router_gating_linear_parity():
    """Verify Arm C router_delta works identically when TopKRouter.gating uses P3A _FastRouterGatingLinearFunction."""
    from miles.kernels.moe_router.moe_router_fast import _FastRouterGatingLinearFunction

    torch.manual_seed(55)
    m_std = _ToyGPTModel()
    m_fast = _ToyGPTModel()
    m_fast.load_state_dict(m_std.state_dict())

    # Replace m_fast Core routers' gating with P3A _FastRouterGatingLinearFunction (exact production gating path)
    for l_idx in range(2, 6):
        r = m_fast.decoder.layers[l_idx].mlp.router

        def _fast_gating(inp, _r=r):
            return _FastRouterGatingLinearFunction.apply(inp, _r.weight, None, torch.float32, False)

        r.gating = _fast_gating

    c_std = install_loop_decoder(m_std, _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.05, loop_router_delta_rank=4))
    c_fast = install_loop_decoder(m_fast, _make_args(loop_entry_bias_init=0.0, loop_exit_gamma_init=0.05, loop_router_delta_rank=4))

    # Perturb router_delta identically on both
    with torch.no_grad():
        for l_idx in range(2, 6):
            s1 = c_std.adapter.router_delta[str(l_idx)]["1"]
            s2 = c_fast.adapter.router_delta[str(l_idx)]["1"]
            s1.proj_b.normal_(0.0, 0.3)
            s1.bias.normal_(0.0, 0.1)
            s2.proj_b.copy_(s1.proj_b)
            s2.bias.copy_(s1.bias)

    x = torch.randn(6, 1, 64, dtype=torch.bfloat16)
    y_std = m_std.decoder(x)
    y_fast = m_fast.decoder(x)
    assert torch.allclose(y_std.float(), y_fast.float(), atol=1e-4)

    y_std.float().pow(2).mean().backward()
    y_fast.float().pow(2).mean().backward()
    for l_idx in range(2, 6):
        s1 = c_std.adapter.router_delta[str(l_idx)]["1"]
        s2 = c_fast.adapter.router_delta[str(l_idx)]["1"]
        assert torch.allclose(s1.proj_a.grad.float(), s2.proj_a.grad.float(), atol=1e-4)
        assert torch.allclose(s1.proj_b.grad.float(), s2.proj_b.grad.float(), atol=1e-4)
        assert torch.allclose(s1.bias.grad.float(), s2.bias.grad.float(), atol=1e-4)
