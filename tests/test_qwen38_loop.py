"""Comprehensive 0-GPU CPU unit test matrix for Qwen3.8-125B 8+32+8 Loop Transformer.

Must pass under both ``python3 -B -m pytest`` and ``python3 -BO -m pytest``.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import sys
import types
from argparse import ArgumentParser, Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file

# Older Qwen3.8 SGLang containers (e.g. zhoujunwei-dev-310) predate DeepSeek V4.1's chat_encoding module;
# provide an inert placeholder ONLY if absent so unrelated miles.utils.args.runtime imports succeed.
try:
    import sglang.srt.entrypoints.openai as _sglang_openai

    if not hasattr(_sglang_openai, "chat_encoding"):
        _stub = types.ModuleType("sglang.srt.entrypoints.openai.chat_encoding")
        sys.modules.setdefault("sglang.srt.entrypoints.openai.chat_encoding", _stub)
        _sglang_openai.chat_encoding = _stub
except Exception:
    pass

from miles.backends.megatron_utils.megatron_to_hf import qwen3_8_next as m2h_q38
from miles.backends.training_utils.weight_update import hf_passthrough
from miles.kernels import adaptive_recompute
from miles.utils.args.configs.custom_megatron_plugins import Qwen38LoopMegatronPluginsConfig
from miles.utils.flops_utils import model_flops_from_hf_config
from miles_plugins.models.qwen3_8_next.loop_decoder import (
    FORBIDDEN_INDEXER_CACHE_ENV,
    LOOP_CANONICAL_DIGEST_T2,
    LOOP_CANONICAL_DIGEST_T3,
    LOOP_DCP_PREFIX,
    LOOP_HF_PREFIX,
    RECOMPUTE_MODE_ENV,
    LoopAdapter,
    LoopConfig,
    LoopDecoderController,
    _LOOP_CTX,
    assert_loop_env_invariants,
    build_pre_shard_param_groups,
    canonical_loop_config_dict,
    canonical_loop_config_json,
    check_loop_param_groups,
    compute_loop_config_digest,
    expected_loop_key_specs,
    install_loop_decoder,
    install_loop_warmup_scheduler,
    loop_config_from_args,
    loop_config_overrides,
    loop_ctx_scope,
    map_loop_adapter_hf_to_mcore,
    map_loop_adapter_mcore_to_hf,
    validate_canonical_loop_config_dict,
    validate_ple_layer_ids,
    verify_optimizer_param_partition,
    verify_pre_shard_param_groups,
)
from miles_plugins.models.qwen3_8_next.ops.indexer_monitor import IndexerRecallMonitor, summarize_dir


# ---------------------------------------------------------------------------
# Helpers: tiny 2+4+2 model & unrolled T-copy reference
# ---------------------------------------------------------------------------


class _TinyLayer(nn.Module):
    """Lightweight deterministic residual block operating on 4-stream flat [S, B, W]."""

    def __init__(self, wide_dim: int, layer_idx: int, *, mutate_input_inplace: bool = False):
        super().__init__()
        self.layer_number = layer_idx + 1
        self.layer_idx = layer_idx
        self.mutate_input_inplace = mutate_input_inplace
        self.w1 = nn.Linear(wide_dim, wide_dim // 2, bias=False)
        self.w2 = nn.Linear(wide_dim // 2, wide_dim, bias=False)
        self.norm_w = nn.Parameter(torch.zeros(wide_dim))

    def forward(self, hidden_states, context=None, **kwargs):
        if self.mutate_input_inplace:
            hidden_states.mul_(0.5)
        x = hidden_states.float()
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        xn = (1.0 + self.norm_w.float()) * x / rms
        delta = self.w2(torch.nn.functional.silu(self.w1(xn.to(self.w1.weight.dtype))))
        out = (hidden_states.float() + 0.25 * delta.float()).to(hidden_states.dtype)
        return out, context


class _TinyDecoder(nn.Module):
    """Minimal decoder mimicking Megatron TransformerBlock interface for CPU parity tests."""

    def __init__(
        self,
        num_layers: int,
        wide_dim: int,
        *,
        dtype: torch.dtype = torch.float32,
        recompute_granularity: str | None = None,
        ple_layer_ids: list[int] | None = None,
        mutate_layer_idx: int | None = None,
    ):
        super().__init__()
        self.pre_process = True
        self.post_process = True
        self.config = SimpleNamespace(
            num_layers=num_layers,
            hidden_size=wide_dim // 4,
            num_residual_streams=4,
            layernorm_epsilon=1e-6,
            params_dtype=dtype,
            sequence_parallel=False,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            context_parallel_size=1,
            recompute_granularity=recompute_granularity,
            qwen3_8_next_ple_layer_ids=[1] if ple_layer_ids is None else ple_layer_ids,
            enable_hyper_connections=False,
            enable_routing_replay=False,
        )
        self.layers = nn.ModuleList(
            [
                _TinyLayer(wide_dim, i, mutate_input_inplace=(mutate_layer_idx == i)).to(dtype=dtype)
                for i in range(num_layers)
            ]
        )

    def _checkpointed_forward(
        self,
        hidden_states,
        attention_mask=None,
        context=None,
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        use_inner_quantization_context=False,
        padding_mask=None,
        input_ids=None,
    ):
        for layer in self.layers:
            hidden_states, context = layer(hidden_states=hidden_states, context=context)
        return hidden_states

    def forward(self, hidden_states, attention_mask=None, context=None, **kwargs):
        if self.config.recompute_granularity == "full" and self.training:
            return self._checkpointed_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=None,
                rotary_pos_emb=None,
                attention_bias=None,
                packed_seq_params=None,
            )
        for layer in self.layers:
            hidden_states, context = layer(hidden_states=hidden_states, context=context)
        return hidden_states


class _TinyModel(nn.Module):
    def __init__(
        self,
        num_layers: int = 8,
        wide_dim: int = 32,
        *,
        dtype: torch.dtype = torch.float32,
        recompute_granularity: str | None = None,
        ple_layer_ids: list[int] | None = None,
        overlap_grad_reduce: bool = False,
        mutate_layer_idx: int | None = None,
    ):
        super().__init__()
        self.decoder = _TinyDecoder(
            num_layers,
            wide_dim,
            dtype=dtype,
            recompute_granularity=recompute_granularity,
            ple_layer_ids=ple_layer_ids,
            mutate_layer_idx=mutate_layer_idx,
        )
        self.config = self.decoder.config
        self.ddp_config = SimpleNamespace(overlap_grad_reduce=overlap_grad_reduce)
        self.readout = nn.Linear(wide_dim, wide_dim // 2, bias=False).to(dtype=dtype)

    def forward(self, hidden_states):
        h = self.decoder(hidden_states)
        return self.readout(h)


def _loop_args(
    *,
    prelude: int = 2,
    core: int = 4,
    coda: int = 2,
    num_iters: int = 2,
    max_iters: int = 2,
    rank: int = 8,
    overlap_grad_reduce: bool = False,
    routing_replay: bool = False,
    pp: int = 1,
    vpp: int | None = None,
    cp: int = 1,
):
    return SimpleNamespace(
        loop_prelude_layers=prelude,
        loop_core_layers=core,
        loop_coda_layers=coda,
        loop_num_iters=num_iters,
        loop_max_iters=max_iters,
        loop_adapter_rank=rank,
        loop_2d_lr_mult=30.0,
        loop_1d_lr_mult=100.0,
        loop_warmup_steps=8,
        loop_allow_warmstart_init=False,
        pipeline_model_parallel_size=pp,
        virtual_pipeline_model_parallel_size=vpp,
        num_layers_per_virtual_pipeline_stage=None if vpp in (None, 1) else 2,
        context_parallel_size=cp,
        overlap_grad_reduce=overlap_grad_reduce,
        use_rollout_routing_replay=routing_replay,
        backend=SimpleNamespace(
            overlap_grad_reduce=overlap_grad_reduce,
            use_rollout_routing_replay=routing_replay,
        ),
    )


def _reference_adapter_entry(adapter: LoopAdapter, anchor: torch.Tensor, x_prev: torch.Tensor, visit: int) -> torch.Tensor:
    s, c = adapter.streams, adapter.stream_width
    a_f = anchor.float()
    x_f = x_prev.float()
    a_s = a_f.reshape(*a_f.shape[:-1], s, c)
    wa = adapter.anchor_norm_weight.float().reshape(s, c)
    a_n = ((1.0 + wa) * a_s / torch.sqrt(a_s.pow(2).mean(dim=-1, keepdim=True) + adapter.epsilon)).reshape_as(a_f)

    diff = x_f - a_f
    d_s = diff.reshape(*diff.shape[:-1], s, c)
    wd = adapter.delta_norm_weight.float().reshape(s, c)
    d_n = ((1.0 + wd) * d_s / torch.sqrt(d_s.pow(2).mean(dim=-1, keepdim=True) + adapter.epsilon)).reshape_as(diff)

    ad = torch.cat([a_n, d_n], dim=-1)
    h = torch.nn.functional.silu(torch.nn.functional.linear(ad, adapter.proj_down.weight.float()))
    g = torch.sigmoid(torch.nn.functional.linear(h, adapter.proj_up.weight.float()) + adapter.entry_bias[str(visit)].float())
    z = (a_f + g * d_n) + adapter.step_embed[str(visit)].float()
    return z.to(adapter.boundary_dtype)


def _reference_adapter_exit(adapter: LoopAdapter, x_prev: torch.Tensor, y: torch.Tensor, visit: int) -> torch.Tensor:
    xp = x_prev.float()
    yf = y.float()
    gamma = adapter.exit_gamma[str(visit)].float()
    return (xp + gamma * (yf - xp)).to(adapter.boundary_dtype)


def _unrolled_reference_forward_and_grads(
    base_model: _TinyModel,
    loop_cfg: LoopConfig,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    detach_at_visit: int | None = None,
    drop_visit: int | None = None,
) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
    """Manually unroll T independent copies of Core layers, run forward/backward, and sum Core grads."""
    p0, p1 = loop_cfg.prelude_range
    c0, c1 = loop_cfg.core_range
    d0, d1 = loop_cfg.coda_range
    t_steps = loop_cfg.num_iters

    prelude = nn.ModuleList([copy.deepcopy(base_model.decoder.layers[i]) for i in range(p0, p1)])
    core_copies = nn.ModuleList(
        [nn.ModuleList([copy.deepcopy(base_model.decoder.layers[i]) for i in range(c0, c1)]) for _ in range(t_steps)]
    )
    coda = nn.ModuleList([copy.deepcopy(base_model.decoder.layers[i]) for i in range(d0, d1)])
    adapter = copy.deepcopy(base_model.decoder.loop_adapter) if hasattr(base_model.decoder, "loop_adapter") else None
    readout = copy.deepcopy(base_model.readout)

    all_modules = [prelude, core_copies, coda, readout] + ([adapter] if adapter is not None else [])
    for m in all_modules:
        m.zero_grad(set_to_none=True)

    outputs = []
    for x, target in batches:
        h = x
        for layer in prelude:
            h, _ = layer(h)
        anchor = h
        x_cur = anchor
        for layer in core_copies[0]:
            x_cur, _ = layer(x_cur)
        for v in range(1, t_steps):
            if drop_visit == v:
                continue
            assert adapter is not None
            x_in = x_cur.detach() if detach_at_visit == v else x_cur
            z = _reference_adapter_entry(adapter, anchor, x_in, v)
            y = z
            for layer in core_copies[v]:
                y, _ = layer(y)
            x_cur = _reference_adapter_exit(adapter, x_in, y, v)
        h_out = x_cur
        for layer in coda:
            h_out, _ = layer(h_out)
        logits = readout(h_out)
        outputs.append(logits.detach().clone())
        loss = (logits.float() - target.float()).pow(2).mean() / len(batches)
        loss.backward()

    grads: dict[str, torch.Tensor] = {}
    for idx_off, layer in enumerate(prelude):
        for n, p in layer.named_parameters():
            grads[f"decoder.layers.{p0 + idx_off}.{n}"] = p.grad.detach().clone()
    for idx_off in range(c1 - c0):
        for n, _ in core_copies[0][idx_off].named_parameters():
            summed = sum(
                dict(core_copies[v][idx_off].named_parameters())[n].grad.float()
                for v in range(t_steps)
                if dict(core_copies[v][idx_off].named_parameters())[n].grad is not None
            )
            grads[f"decoder.layers.{c0 + idx_off}.{n}"] = summed.to(
                dict(core_copies[0][idx_off].named_parameters())[n].dtype
            )
    for idx_off, layer in enumerate(coda):
        for n, p in layer.named_parameters():
            grads[f"decoder.layers.{d0 + idx_off}.{n}"] = p.grad.detach().clone()
    for n, p in readout.named_parameters():
        grads[f"readout.{n}"] = p.grad.detach().clone()
    if adapter is not None:
        for n, p in adapter.named_parameters():
            grads[f"decoder.loop_adapter.{n}"] = (
                p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
            )
    return outputs, grads


# ---------------------------------------------------------------------------
# 1. Canonical loop_config digest & exact key / param table
# ---------------------------------------------------------------------------


def test_canonical_loop_config_digests_and_exact_key_specs():
    d2 = canonical_loop_config_dict(default_loop_steps=2, max_trained_loop_steps=2)
    d3 = canonical_loop_config_dict(default_loop_steps=3, max_trained_loop_steps=3)

    assert compute_loop_config_digest(d2) == LOOP_CANONICAL_DIGEST_T2
    assert compute_loop_config_digest(d3) == LOOP_CANONICAL_DIGEST_T3
    assert compute_loop_config_digest(default_loop_steps=2, max_trained_loop_steps=2) == LOOP_CANONICAL_DIGEST_T2
    assert compute_loop_config_digest(default_loop_steps=3, max_trained_loop_steps=3) == LOOP_CANONICAL_DIGEST_T3

    raw2 = canonical_loop_config_json(d2)
    assert not raw2.endswith("\n")
    assert ": " not in raw2 and ", " not in raw2
    assert LoopConfig.from_canonical_dict(d2).digest() == LOOP_CANONICAL_DIGEST_T2
    assert LoopConfig.from_canonical_dict(d3).digest() == LOOP_CANONICAL_DIGEST_T3

    # Exact key counts and parameter totals: T=2 (7 keys / 9,881,600), T=3 (10 keys / 9,912,320).
    specs_t2 = expected_loop_key_specs(2, LOOP_HF_PREFIX)
    specs_t3 = expected_loop_key_specs(3, LOOP_HF_PREFIX)
    assert len(specs_t2) == 7
    assert len(specs_t3) == 10
    assert sum(math.prod(shape) for _, shape in specs_t2.values()) == 9_881_600
    assert sum(math.prod(shape) for _, shape in specs_t3.values()) == 9_912_320
    assert all(".layers." not in k for k in specs_t3)
    assert all(not k.endswith(".bias") for k in specs_t3)
    assert expected_loop_key_specs(1, LOOP_HF_PREFIX) == {}

    # Strict schema validation rejects unknown keys, bool-as-int, and bad spans.
    bad_extra = dict(d2, unknown_field=1)
    with pytest.raises(ValueError, match="extra"):
        validate_canonical_loop_config_dict(bad_extra)
    bad_bool = dict(d2, rank=True)
    with pytest.raises(ValueError, match="positive int"):
        validate_canonical_loop_config_dict(bad_bool)
    bad_steps = dict(d2, default_loop_steps=3, max_trained_loop_steps=2)
    with pytest.raises(ValueError, match="default_loop_steps"):
        validate_canonical_loop_config_dict(bad_steps)


# ---------------------------------------------------------------------------
# 2. Tiny 2+4+2 T=1 bitwise equivalence (forward + gradients)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_iters", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_t1_bitwise_equivalent_to_original_forward_and_gradients(max_iters, dtype, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    torch.manual_seed(11)
    baseline = _TinyModel(num_layers=8, wide_dim=32, dtype=dtype)
    looped = copy.deepcopy(baseline)
    ctrl = install_loop_decoder(looped, _loop_args(num_iters=1, max_iters=max_iters))
    assert ctrl is not None
    if max_iters == 1:
        assert not hasattr(looped.decoder, "loop_adapter")
    else:
        assert hasattr(looped.decoder, "loop_adapter")

    x = torch.randn(7, 1, 32, dtype=dtype)
    target = torch.randn(7, 1, 16, dtype=dtype)

    out_base = baseline(x)
    (out_base.float() - target.float()).pow(2).mean().backward()

    out_loop = looped(x)
    (out_loop.float() - target.float()).pow(2).mean().backward()

    assert (out_base - out_loop).abs().max().item() == 0.0
    base_params = dict(baseline.named_parameters())
    loop_params = dict(looped.named_parameters())
    for name, bp in base_params.items():
        lp = loop_params[name]
        assert lp.grad is not None
        assert (bp.grad - lp.grad).abs().max().item() == 0.0, name
    if max_iters == 2:
        for _, p in looped.decoder.loop_adapter.named_parameters():
            assert p.grad is None


# ---------------------------------------------------------------------------
# 3. Strict zero bridge gamma=0 Step 0 equivalence, analytical dL/dgamma, and 1-step wakeup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_iters", [2, 3])
def test_zero_bridge_step0_equivalence_analytical_dgamma_and_step1_wakeup(num_iters, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    torch.manual_seed(23)
    base_t1 = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32)
    model = copy.deepcopy(base_t1)
    ctrl = install_loop_decoder(model, _loop_args(num_iters=num_iters, max_iters=num_iters))
    assert ctrl is not None
    adapter = model.decoder.loop_adapter

    # Verify independent deterministic RNG initialization.
    torch.manual_seed(99999)
    adapter_check = LoopAdapter(ctrl.loop_config)
    for k, p in adapter.named_parameters():
        assert torch.equal(p, dict(adapter_check.named_parameters())[k]), k
    for v in range(1, num_iters):
        assert torch.count_nonzero(adapter.exit_gamma[str(v)]) == 0
        assert torch.count_nonzero(adapter.step_embed[str(v)]) == 0
        assert torch.all(adapter.entry_bias[str(v)] == -2.0)

    x = torch.randn(9, 1, 32, dtype=torch.float32)
    target = torch.randn(9, 1, 16, dtype=torch.float32)

    # Capture analytical inputs (X_prev and Y) for each extra visit.
    with torch.no_grad():
        h = x
        for i in range(2):
            h, _ = model.decoder.layers[i](h)
        anchor = h
        x1 = anchor
        for i in range(2, 6):
            x1, _ = model.decoder.layers[i](x1)
        y_by_visit = {}
        for v in range(1, num_iters):
            z = adapter.compute_entry(anchor, x1, visit=v)
            y = z
            for i in range(2, 6):
                y, _ = model.decoder.layers[i](y)
            y_by_visit[v] = y

    # Compute dL/dX_T at Coda entry when X_T == X_1 (since gamma == 0).
    x1_probe = x1.detach().clone().requires_grad_(True)
    hc = x1_probe
    for i in range(6, 8):
        hc, _ = model.decoder.layers[i](hc)
    logits_probe = model.readout(hc)
    loss_probe = (logits_probe - target).pow(2).mean()
    loss_probe.backward()
    dL_dXT = x1_probe.grad.detach()

    # Step 0 forward/backward on looped model: exact match with T=1 and analytical dL/dgamma.
    out_t1 = base_t1(x)
    out_loop = model(x)
    assert (out_t1 - out_loop).abs().max().item() == 0.0

    loss = (out_loop - target).pow(2).mean()
    loss.backward()

    for v in range(1, num_iters):
        g_param = adapter.exit_gamma[str(v)]
        assert g_param.grad is not None and torch.isfinite(g_param.grad).all()
        expected_dgamma = (dL_dXT.float() * (y_by_visit[v].float() - x1.float())).sum(dim=(0, 1))
        torch.testing.assert_close(g_param.grad, expected_dgamma, rtol=1e-5, atol=1e-5)
        assert g_param.grad.abs().max().item() > 1e-6

    # Perform 1 optimizer update step -> gamma becomes non-zero.
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    opt.step()
    opt.zero_grad(set_to_none=True)

    # Step 1: proj_down, proj_up, entry_bias, step_embed, anchor_norm, delta_norm MUST all get non-zero grads!
    out_step1 = model(x)
    ((out_step1 - target).pow(2).mean()).backward()
    for name, p in adapter.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().max().item() > 0.0, f"Step 1 parameter {name} stayed at zero grad"

    # Diagnostics snapshot sanity.
    diag = ctrl.get_diagnostics()
    assert "exit_gamma_quantiles" in diag
    assert "entry_v1" in diag["adapter"] and "exit_v1" in diag["adapter"]


# ---------------------------------------------------------------------------
# 4. Non-zero gate positive control + dropped visit / detach / corrupted anchor negative controls
# ---------------------------------------------------------------------------


def test_positive_control_and_negative_controls_drop_visit_detach_corrupt_anchor(monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    torch.manual_seed(31)
    base_t1 = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32)
    model = copy.deepcopy(base_t1)
    ctrl = install_loop_decoder(model, _loop_args(num_iters=3, max_iters=3))
    assert ctrl is not None
    with torch.no_grad():
        model.decoder.loop_adapter.exit_gamma["1"].fill_(0.35)
        model.decoder.loop_adapter.exit_gamma["2"].fill_(-0.25)

    x = torch.randn(10, 1, 32)
    target = torch.randn(10, 1, 16)

    # Positive control: non-zero gamma strictly separates T=3 output from T=1 and records full schedule.
    ctrl.reset_diagnostics()
    out_t1 = base_t1(x)
    out_t3 = model(x)
    assert (out_t3 - out_t1).abs().max().item() > 1e-3
    assert ctrl.last_plan is not None
    assert len(ctrl.last_plan.visit_schedule) == 2 + 4 * 3 + 2
    assert ctrl.physical_forward_calls[(2, 0)] == 1
    assert ctrl.physical_forward_calls[(2, 1)] == 1
    assert ctrl.physical_forward_calls[(2, 2)] == 1

    # Compute exact shared-weight grads for comparison against negative controls.
    model.zero_grad(set_to_none=True)
    ((out_t3 - target).pow(2).mean()).backward()
    true_grads = {n: p.grad.detach().clone() for n, p in model.named_parameters()}

    # Negative control 1: dropping visit 2 changes logits AND grads.
    dropped_outs, dropped_grads = _unrolled_reference_forward_and_grads(
        model, ctrl.loop_config, [(x, target)], drop_visit=2
    )
    assert (dropped_outs[0] - out_t3.detach()).abs().max().item() > 1e-3
    assert (dropped_grads["decoder.layers.2.w1.weight"] - true_grads["decoder.layers.2.w1.weight"]).abs().max().item() > 1e-4

    # Negative control 2: implicit detach at visit 2 breaks gradients into visit 1 adapter & earlier core!
    _, detached_grads = _unrolled_reference_forward_and_grads(
        model, ctrl.loop_config, [(x, target)], detach_at_visit=2
    )
    assert (
        detached_grads["decoder.loop_adapter.exit_gamma.1"] - true_grads["decoder.loop_adapter.exit_gamma.1"]
    ).abs().max().item() > 1e-4

    # Negative control 3: in-place anchor corruption inside Core layer 2 is caught (changes output / breaks autograd).
    corrupt_model = copy.deepcopy(base_t1)
    corrupt_model.decoder.layers[2].mutate_input_inplace = True
    install_loop_decoder(corrupt_model, _loop_args(num_iters=2, max_iters=2))
    with torch.no_grad():
        corrupt_model.decoder.loop_adapter.exit_gamma["1"].fill_(0.35)
    with pytest.raises(RuntimeError, match="inplace|modified"):
        corrupt_out = corrupt_model(x)
        ((corrupt_out - target).pow(2).mean()).backward()


# ---------------------------------------------------------------------------
# 5. Unrolled T-copy reference vs shared-weight (no-recompute & fixed_segment two-level recompute)
#    across multiple microbatches with alternating short/long sequences + RNG preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_iters", [2, 3])
def test_unrolled_reference_grad_parity_no_recompute_and_fixed_segment_multi_microbatch(num_iters, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")
    # Confirm fixed_segment works independently even when adaptive_recompute is explicitly disabled!
    monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE", "0")

    torch.manual_seed(42)
    base_no_recomp = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity=None)
    ctrl_no = install_loop_decoder(base_no_recomp, _loop_args(num_iters=num_iters, max_iters=num_iters))
    assert ctrl_no is not None
    with torch.no_grad():
        for v in range(1, num_iters):
            base_no_recomp.decoder.loop_adapter.exit_gamma[str(v)].fill_(0.2 * v)
            base_no_recomp.decoder.loop_adapter.step_embed[str(v)].uniform_(-0.05, 0.05)

    # Clone identical weights into a recompute-enabled model (fixed_segment two-level checkpointing).
    recomp_model = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
    ctrl_re = install_loop_decoder(recomp_model, _loop_args(num_iters=num_iters, max_iters=num_iters))
    assert ctrl_re is not None
    recomp_model.load_state_dict(base_no_recomp.state_dict())

    # Alternating short and long microbatches!
    batches = [
        (torch.randn(5, 1, 32), torch.randn(5, 1, 16)),
        (torch.randn(19, 1, 32), torch.randn(19, 1, 16)),
        (torch.randn(7, 1, 32), torch.randn(7, 1, 16)),
        (torch.randn(15, 1, 32), torch.randn(15, 1, 16)),
    ]

    ref_outs, ref_grads = _unrolled_reference_forward_and_grads(base_no_recomp, ctrl_no.loop_config, batches)

    # Shared-weight WITHOUT recompute.
    base_no_recomp.zero_grad(set_to_none=True)
    ctrl_no.reset_diagnostics()
    for x, target in batches:
        out = base_no_recomp(x)
        loss = (out.float() - target.float()).pow(2).mean() / len(batches)
        loss.backward()
    for name, p in base_no_recomp.named_parameters():
        torch.testing.assert_close(p.grad, ref_grads[name], rtol=1e-5, atol=1e-5, msg=f"no-recomp mismatch on {name}")
    assert ctrl_no.recompute_forward_calls == {}

    # Shared-weight WITH fixed_segment two-level hierarchical recompute.
    # Also verify adaptive_recompute.prepare_step_schedule yields loop_fixed_segment without cursor/DP sync.
    sched_info = adaptive_recompute.prepare_step_schedule(None, len(batches), [recomp_model], None)
    assert sched_info == {"mode": "loop_fixed_segment"}
    assert adaptive_recompute._STEP_CTX is None

    recomp_model.zero_grad(set_to_none=True)
    ctrl_re.reset_diagnostics()
    re_outs = []
    for x, target in batches:
        out = recomp_model(x)
        re_outs.append(out.detach().clone())
        loss = (out.float() - target.float()).pow(2).mean() / len(batches)
        loss.backward()

    for ro, eo in zip(re_outs, ref_outs, strict=True):
        torch.testing.assert_close(ro, eo, rtol=1e-5, atol=1e-5)

    for name, p in recomp_model.named_parameters():
        torch.testing.assert_close(
            p.grad, ref_grads[name], rtol=1e-5, atol=1e-5, msg=f"fixed_segment recompute mismatch on {name}"
        )

    # Verify exact logical vs recompute forward call counts across the 4 microbatches.
    # Logical calls: exactly 1 per microbatch per (layer, visit).
    assert ctrl_re.physical_forward_calls[(0, 0)] == len(batches)
    for v in range(num_iters):
        assert ctrl_re.physical_forward_calls[(2, v)] == len(batches)
    # Recompute calls: > 0 (outer recompute + inner per-layer recompute) for every layer & visit!
    assert ctrl_re.recompute_forward_calls[(2, 0)] == 2 * len(batches)
    assert ctrl_re.recompute_forward_calls[(2, num_iters - 1)] == 2 * len(batches)


def test_indexer_monitor_tracks_layer_visit_and_skips_recompute_deterministically(tmp_path, monkeypatch):
    from miles_plugins.models.qwen3_8_next.ops import indexer_monitor

    monkeypatch.setattr(indexer_monitor, "BUCKETS", ((8, 1 << 62, "all"),))
    cu = torch.tensor([0, 32], dtype=torch.int32)
    blocks = torch.full((32, 4), -1, dtype=torch.int32)
    blocks[:, 0] = 0
    query = torch.randn(32, 4, 8)
    key = torch.randn(32, 2, 8)

    mon = IndexerRecallMonitor(every=1, out_dir=str(tmp_path), rows=4)
    # Logical forward visit=0 -> recorded.
    with loop_ctx_scope(active=True, in_recompute=False, visit=0):
        r0 = mon.maybe_record(12, query, key, blocks, cu, 4, 8**-0.5, 2)
    # Logical forward visit=1 -> recorded separately with visit=1, call=0.
    with loop_ctx_scope(active=True, in_recompute=False, visit=1):
        r1 = mon.maybe_record(12, query, key, blocks, cu, 4, 8**-0.5, 2)
    # Recompute pass (in_recompute=True) -> deterministically skipped without incrementing call count!
    with loop_ctx_scope(active=True, in_recompute=True, visit=1):
        r_skip = mon.maybe_record(12, query, key, blocks, cu, 4, 8**-0.5, 2)
    # Next logical visit=1 -> call == 1 (proving recompute did NOT increment counter).
    with loop_ctx_scope(active=True, in_recompute=False, visit=1):
        r1_next = mon.maybe_record(12, query, key, blocks, cu, 4, 8**-0.5, 2)

    assert r0 is not None and r0["visit"] == 0 and r0["call"] == 0
    assert r1 is not None and r1["visit"] == 1 and r1["call"] == 0
    assert r_skip is None
    assert r1_next is not None and r1_next["visit"] == 1 and r1_next["call"] == 1
    lines = summarize_dir(str(tmp_path), baseline_records=1)
    assert any("layer 12 (visit 0)" in line for line in lines)
    assert any("layer 12 (visit 1)" in line for line in lines)


# ---------------------------------------------------------------------------
# 6. Fail-closed environment, PLE, parallelism, NO-F8, routing replay, QSA guard negative tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", ["0", "1", ""])
def test_forbidden_indexer_recompute_cache_env_rejected_everywhere(bad_val, monkeypatch):
    monkeypatch.setenv(FORBIDDEN_INDEXER_CACHE_ENV, bad_val)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    with pytest.raises(RuntimeError, match=FORBIDDEN_INDEXER_CACHE_ENV):
        assert_loop_env_invariants()

    model = _TinyModel(num_layers=8, wide_dim=32)
    with pytest.raises(RuntimeError, match=FORBIDDEN_INDEXER_CACHE_ENV):
        install_loop_decoder(model, _loop_args(num_iters=2, max_iters=2))

    # Also verify Qwen38NextAttention.forward rejects the env var whenever _LOOP_CTX.active!
    from miles_plugins.models.qwen3_8_next.ops.attention import Qwen38NextAttention

    fake_attn = Qwen38NextAttention.__new__(Qwen38NextAttention)
    with loop_ctx_scope(active=True, in_recompute=False, visit=0):
        with pytest.raises(RuntimeError, match=FORBIDDEN_INDEXER_CACHE_ENV):
            fake_attn.forward(torch.zeros(4, 1, 8))


@pytest.mark.parametrize("bad_mode", ["", "0", "adaptive", "flat", "selective"])
def test_disallowed_loop_recompute_mode_rejected(bad_mode, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, bad_mode)
    with pytest.raises(RuntimeError, match=RECOMPUTE_MODE_ENV):
        assert_loop_env_invariants()


@pytest.mark.parametrize("bad_ple", [[], [0], [9], [-1], [1, 2], None])
def test_bad_ple_layer_ids_rejected(bad_ple, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    with pytest.raises(ValueError, match="ple_layer_ids"):
        validate_ple_layer_ids(bad_ple, one_based=False, prelude_layers=8)

    model = _TinyModel(num_layers=8, wide_dim=32, ple_layer_ids=bad_ple)
    if bad_ple is None:
        model.decoder.config.qwen3_8_next_ple_layer_ids = None
    with pytest.raises(ValueError, match="ple_layer_ids"):
        install_loop_decoder(model, _loop_args(num_iters=2, max_iters=2))


def test_startup_invariants_reject_overlap_grad_reduce_pp_vpp_cp_replay_and_double_install(monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    # overlap_grad_reduce=True on ddp_config -> rejected
    m_ovl = _TinyModel(num_layers=8, wide_dim=32, overlap_grad_reduce=True)
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        install_loop_decoder(m_ovl, _loop_args(num_iters=2, max_iters=2))

    # overlap_grad_reduce=True on args -> rejected
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        install_loop_decoder(_TinyModel(num_layers=8, wide_dim=32), _loop_args(overlap_grad_reduce=True))

    # PP=2, VPP=2, CP=2, routing_replay=True -> all rejected
    with pytest.raises(ValueError, match="PP == 1"):
        install_loop_decoder(_TinyModel(num_layers=8, wide_dim=32), _loop_args(pp=2))
    with pytest.raises(ValueError, match="VPP"):
        install_loop_decoder(_TinyModel(num_layers=8, wide_dim=32), _loop_args(vpp=2))
    with pytest.raises(ValueError, match="CP == 1"):
        install_loop_decoder(_TinyModel(num_layers=8, wide_dim=32), _loop_args(cp=2))
    with pytest.raises(ValueError, match="routing replay"):
        install_loop_decoder(_TinyModel(num_layers=8, wide_dim=32), _loop_args(routing_replay=True))

    # Double install on the same model -> rejected
    m_ok = _TinyModel(num_layers=8, wide_dim=32)
    install_loop_decoder(m_ok, _loop_args(num_iters=2, max_iters=2))
    with pytest.raises(RuntimeError, match="more than once"):
        install_loop_decoder(m_ok, _loop_args(num_iters=2, max_iters=2))


# ---------------------------------------------------------------------------
# 7. Optimizer param groups (including vision override returning None) & 8-step ramp
# ---------------------------------------------------------------------------


def test_optimizer_param_groups_when_vision_returns_none_and_independent_8step_ramp(tmp_path, monkeypatch):
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    from megatron.core.optimizer import OptimizerConfig, _get_param_groups
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from miles.backends.megatron_utils import model as model_mod

    for fn_name in ("get_data_parallel_rank", "get_tensor_model_parallel_rank", "get_pipeline_model_parallel_rank"):
        monkeypatch.setattr(model_mod.mpu, fn_name, lambda: 0)

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        m = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32)
        install_loop_decoder(m, _loop_args(num_iters=2, max_iters=2))
        chunks = [m]

        base_lr, min_lr, wd = 2.668e-6, 5.336e-7, 0.1
        opt_cfg = OptimizerConfig(lr=base_lr, min_lr=min_lr, weight_decay=wd)

        # Simulate _qwen38_vision_config_overrides returning None (default vision multipliers / non-vision).
        vis_args = SimpleNamespace(
            custom_model_provider_path=None,
            qwen38_vit_lr_mult=1.0,
            qwen38_vit_wd_mult=1.0,
            qwen38_vision_trainable="projector",
            loop_2d_lr_mult=30.0,
            loop_1d_lr_mult=100.0,
            loop_warmup_steps=8,
        )
        vis_override = model_mod._qwen38_vision_config_overrides(vis_args, opt_cfg, chunks)
        assert vis_override is None

        merged = model_mod._merge_loop_config_overrides(vis_args, opt_cfg, chunks, vis_override)
        assert merged is not None
        counts = check_loop_param_groups(chunks, opt_cfg, merged, lr_mult_2d=30.0, lr_mult_1d=100.0)
        assert counts["loop_2d"] == 2  # proj_down.weight, proj_up.weight
        assert counts["loop_1d"] == 5  # anchor_norm, delta_norm, entry_bias.1, step_embed.1, exit_gamma.1

        groups = _get_param_groups(chunks, opt_cfg, merged)
        optimizer = torch.optim.AdamW([dict(g) for g in groups if g["params"]], lr=base_lr)
        partition = verify_optimizer_param_partition(chunks, optimizer)
        assert partition["grouped"] == partition["trainable"]

        # Verify wd_mult=0.0 for all loop params and backbone 1D params, wd_mult=1.0 for backbone 2D params.
        by_param = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        for name, p in m.named_parameters():
            g = by_param[id(p)]
            if "loop_adapter" in name:
                assert g["wd_mult"] == 0.0, name
                if p.ndim >= 2:
                    assert g["lr_mult"] == 30.0 and g["max_lr"] == pytest.approx(base_lr * 30.0)
                else:
                    assert g["lr_mult"] == 100.0 and g["max_lr"] == pytest.approx(base_lr * 100.0)
            else:
                assert g["lr_mult"] == 1.0
                assert g["wd_mult"] == (0.0 if p.ndim == 1 or name.endswith(".bias") else 1.0)

        # Verify independent 8-step ramp min(k/8, 1) while backbone keeps warmup=2!
        gbs = 256
        scheduler = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=base_lr,
            min_lr=min_lr,
            lr_warmup_steps=2 * gbs,
            lr_decay_steps=960 * gbs,
            lr_decay_style="cosine",
            start_wd=wd,
            end_wd=wd,
            wd_incr_steps=960 * gbs,
            wd_incr_style="constant",
        )
        install_loop_warmup_scheduler(
            scheduler,
            loop_warmup_steps=8,
            global_batch_size=gbs,
        )

        # Step through k = 1..12 updates.
        g_backbone = next(g for g in optimizer.param_groups if g["lr_mult"] == 1.0 and g["wd_mult"] == 1.0)
        g_2d = next(g for g in optimizer.param_groups if g["lr_mult"] == 30.0)
        g_1d = next(g for g in optimizer.param_groups if g["lr_mult"] == 100.0)

        for k in range(1, 13):
            scheduler.step(gbs)
            ramp = min(k / 8.0, 1.0)
            if k == 1:
                assert g_backbone["lr"] == pytest.approx(0.5 * base_lr, rel=1e-12)
            elif k == 2:
                assert g_backbone["lr"] == pytest.approx(base_lr, rel=1e-12)
            assert g_2d["lr"] == pytest.approx(g_backbone["lr"] * 30.0 * ramp, rel=1e-12), k
            assert g_1d["lr"] == pytest.approx(g_backbone["lr"] * 100.0 * ramp, rel=1e-12), k
            assert g_2d["weight_decay"] == 0.0 and g_1d["weight_decay"] == 0.0
            assert g_backbone["weight_decay"] == pytest.approx(wd)

        # Verify state_dict / load_state_dict resume reproduces exact ramp at step 5.
        scheduler.num_steps = 0
        scheduler.step(5 * gbs)
        saved_state = scheduler.state_dict()
        lr_2d_at_5 = g_2d["lr"]
        lr_bb_at_5 = g_backbone["lr"]

        resumed = OptimizerParamScheduler(
            optimizer,
            init_lr=0.0,
            max_lr=base_lr,
            min_lr=min_lr,
            lr_warmup_steps=2 * gbs,
            lr_decay_steps=960 * gbs,
            lr_decay_style="cosine",
            start_wd=wd,
            end_wd=wd,
            wd_incr_steps=960 * gbs,
            wd_incr_style="constant",
        )
        install_loop_warmup_scheduler(
            resumed, loop_warmup_steps=8, global_batch_size=gbs
        )
        resumed.load_state_dict(saved_state)
        assert g_backbone["lr"] == pytest.approx(lr_bb_at_5, rel=1e-12)
        assert g_2d["lr"] == pytest.approx(lr_2d_at_5, rel=1e-12)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 8. mbridge bidirectional mapping + warmstart/resume fail-closed + megatron_to_hf + hf_passthrough
# ---------------------------------------------------------------------------


def test_megatron_to_hf_loop_adapter_mapping_and_not_in_passthrough():
    args_t2 = SimpleNamespace(enable_mtp_training=True, loop_prelude_layers=8, loop_max_iters=2, loop_adapter_rank=320)
    args_t3 = SimpleNamespace(enable_mtp_training=True, loop_prelude_layers=8, loop_max_iters=3, loop_adapter_rank=320)

    # Loop adapter keys must NEVER enter passthrough groups!
    pt = hf_passthrough.hf_export_passthrough("qwen4_exp", args_t2)
    assert pt is not None
    assert "loop_adapter" not in pt.groups
    assert len(pt.expected_extra_specs) == 7

    pt3 = hf_passthrough.hf_export_passthrough("qwen4_exp", args_t3)
    assert pt3 is not None and len(pt3.expected_extra_specs) == 10

    # Bidirectional exact mapping for all 10 keys.
    for hf_key, (_, shape) in pt3.expected_extra_specs.items():
        mcore_key = map_loop_adapter_hf_to_mcore(hf_key, max_trained_loop_steps=3)
        assert mcore_key.startswith(LOOP_DCP_PREFIX)
        assert map_loop_adapter_mcore_to_hf(mcore_key, max_trained_loop_steps=3) == hf_key
        pairs = m2h_q38.convert_qwen3_8_next_to_hf(args_t3, "module.module." + mcore_key, torch.zeros(1))
        assert pairs == [(hf_key, pairs[0][1])]

    # Negative mappings: .layers., bias, visit=0, out-of-range visit, unknown key.
    for bad in (
        "module.module.decoder.layers.0.loop_adapter.anchor_norm_weight",
        "module.module.decoder.loop_adapter.proj_down.bias",
        "module.module.decoder.loop_adapter.entry_bias.0",
        "module.module.decoder.loop_adapter.entry_bias.3",
        "module.module.decoder.loop_adapter.b_in.1",
    ):
        with pytest.raises(ValueError):
            m2h_q38.convert_qwen3_8_next_to_hf(args_t3, bad, torch.zeros(1))


def test_mbridge_load_weights_warmstart_vs_strict_resume(tmp_path):
    pytest.importorskip("mbridge")
    from miles_plugins.mbridge.qwen3_8_next import Qwen38NextBridge

    loop_cfg = LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, num_iters=2, max_iters=2, streams=4, stream_width=8, rank=4, param_dtype="bf16")
    wide = loop_cfg.wide_dim

    def _make_model():
        m = nn.Module()
        m.decoder = nn.Module()
        m.decoder.layers = nn.ModuleList()
        m.decoder.hc_head_contraction = nn.Module()
        m.decoder.hc_head_contraction.hc_norm_weight = nn.Parameter(torch.zeros(wide, dtype=torch.bfloat16))
        m.decoder.loop_adapter = LoopAdapter(loop_cfg)
        return m

    def _make_bridge():
        b = Qwen38NextBridge.__new__(Qwen38NextBridge)
        b.hf_config = SimpleNamespace(hidden_size=8, head_dim=2, num_attention_heads=4, num_key_value_heads=2, num_experts=0)
        b.config = SimpleNamespace(gated_linear_unit=True)
        b.make_vocab_size_divisible_by = None
        return b

    base_hc_key = "model.language_model.hyper_connection_mixer.hc_norm.weight"
    base_hc_tensor = torch.full((wide,), 3.5, dtype=torch.bfloat16)

    dist.init_process_group("gloo", init_method=(tmp_path / "gloo_mb").as_uri(), rank=0, world_size=1)
    try:
        mpu = SimpleNamespace(
            tp_rank=0, etp_rank=0, tp_size=1, etp_size=1, ep_size=1, tp_group=dist.group.WORLD, etp_group=dist.group.WORLD
        )

        # Case 1: Base HF dir (no loop_config) + warmstart=False -> FAIL-CLOSED!
        base_dir = tmp_path / "base_hf"
        base_dir.mkdir()
        save_file({base_hc_key: base_hc_tensor}, str(base_dir / "model.safetensors"))
        (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": {}}))

        b = _make_bridge()
        b.mpu = mpu
        with pytest.raises(ValueError, match="loop-allow-warmstart-init"):
            b.load_weights([_make_model()], str(base_dir), memory_efficient=True, loop_allow_warmstart_init=False)

        # Case 2: Base HF dir + warmstart=True -> loads Base strictly + deterministic LoopAdapter init!
        m_ws = _make_model()
        with torch.no_grad():
            m_ws.decoder.loop_adapter.exit_gamma["1"].fill_(9.0)
        b = _make_bridge()
        b.mpu = mpu
        b.load_weights([m_ws], str(base_dir), memory_efficient=True, loop_allow_warmstart_init=True)
        assert torch.equal(m_ws.decoder.hc_head_contraction.hc_norm_weight, base_hc_tensor)
        assert torch.count_nonzero(m_ws.decoder.loop_adapter.exit_gamma["1"]) == 0
        assert torch.all(m_ws.decoder.loop_adapter.entry_bias["1"] == -2.0)

        # Case 3: Loop HF dir (has loop_config) with all 7 loop keys -> loads Loop weights verbatim!
        loop_dir = tmp_path / "loop_hf"
        loop_dir.mkdir()
        loop_tensors = {base_hc_key: base_hc_tensor}
        ref_adapter = LoopAdapter(loop_cfg)
        with torch.no_grad():
            ref_adapter.exit_gamma["1"].fill_(0.75)
        for k, p in ref_adapter.named_parameters():
            loop_tensors[f"{LOOP_HF_PREFIX}{k}"] = p.detach().clone()
        save_file(loop_tensors, str(loop_dir / "model.safetensors"))
        (loop_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen4_exp", "text_config": {"loop_config": loop_cfg.to_canonical_dict()}})
        )
        m_res = _make_model()
        b = _make_bridge()
        b.mpu = mpu
        b.load_weights([m_res], str(loop_dir), memory_efficient=True, loop_allow_warmstart_init=False)
        assert torch.all(m_res.decoder.loop_adapter.exit_gamma["1"] == 0.75)

        # Case 4: Loop HF dir missing 1 key -> FAIL-CLOSED even when loop_allow_warmstart_init=True!
        bad_loop_dir = tmp_path / "bad_loop_hf"
        bad_loop_dir.mkdir()
        incomplete = {k: v for k, v in loop_tensors.items() if not k.endswith("exit_gamma.1")}
        save_file(incomplete, str(bad_loop_dir / "model.safetensors"))
        (bad_loop_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen4_exp", "text_config": {"loop_config": loop_cfg.to_canonical_dict()}})
        )
        b = _make_bridge()
        b.mpu = mpu
        with pytest.raises(KeyError, match="exit_gamma.1"):
            b.load_weights([_make_model()], str(bad_loop_dir), memory_efficient=True, loop_allow_warmstart_init=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("max_iters,expected_count", [(2, 7), (3, 10)])
def test_hf_passthrough_exact_extra_specs_positive_and_negative(tmp_path, max_iters, expected_count):
    wide, rank = 32, 4
    extra_specs = expected_loop_key_specs(max_iters, LOOP_HF_PREFIX, wide_dim=wide, rank=rank, dtype="BF16")
    assert len(extra_specs) == expected_count

    lm_embed = "model.language_model.embed_tokens.weight"
    ple_shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    base_dir = tmp_path / f"base_t{max_iters}"
    base_dir.mkdir()
    base_tensors = {
        lm_embed: torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        ple_shard: torch.full((2, 4), 2.0, dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / hf_passthrough.INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(base_tensors, "model-00001-of-00001.safetensors")})
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))

    groups = {
        "ple_table": hf_passthrough.PassthroughGroup(
            r"model\.language_model\.layers\.\d+\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight"
        )
    }
    pt = hf_passthrough.ExportPassthrough("qwen4_exp", groups, expected_extra_specs=extra_specs)

    def _write_raw(export_dir: Path, tensors: dict[str, torch.Tensor]):
        export_dir.mkdir()
        save_file(tensors, str(export_dir / "model-00001.safetensors"))
        (export_dir / hf_passthrough.INDEX).write_text(
            json.dumps({"metadata": {}, "weight_map": dict.fromkeys(tensors, "model-00001.safetensors")})
        )

    good_extra = {k: torch.zeros(shape, dtype=torch.bfloat16) for k, (_, shape) in extra_specs.items()}
    good_raw = {lm_embed: torch.full((4, 4), 3.0, dtype=torch.bfloat16), **good_extra}

    # Positive: exact 7 / 10 extra keys + valid common keys -> PASS both complete_hf_export and verify_export!
    exp_ok = tmp_path / f"exp_ok_t{max_iters}"
    _write_raw(exp_ok, good_raw)
    receipt = hf_passthrough.complete_hf_export(exp_ok, base_dir, pt)
    assert receipt["expected_extra_keys"] == sorted(extra_specs)
    report = hf_passthrough.verify_export(exp_ok, base_dir, expected_extra_specs=extra_specs)
    assert report["keys"] == len(base_tensors) + expected_count
    assert report["extra_keys"] == expected_count

    # Negative 1: missing 1 Loop key -> FAIL!
    exp_miss = tmp_path / f"exp_miss_t{max_iters}"
    missing_one = {k: v for k, v in good_raw.items() if not k.endswith("exit_gamma.1")}
    _write_raw(exp_miss, missing_one)
    with pytest.raises(hf_passthrough.ExportIncomplete, match="expected extra keys were not exported"):
        hf_passthrough.complete_hf_export(exp_miss, base_dir, pt)

    # Negative 2: 1 unexpected extra key -> FAIL!
    exp_extra = tmp_path / f"exp_extra_t{max_iters}"
    _write_raw(exp_extra, {**good_raw, f"{LOOP_HF_PREFIX}rogue_weight": torch.zeros(wide, dtype=torch.bfloat16)})
    with pytest.raises(hf_passthrough.ExportIncomplete, match="not in the base checkpoint"):
        hf_passthrough.complete_hf_export(exp_extra, base_dir, pt)

    # Negative 3: wrong shape on Loop key -> FAIL!
    exp_shape = tmp_path / f"exp_shape_t{max_iters}"
    bad_shape = dict(good_raw)
    bad_shape[f"{LOOP_HF_PREFIX}exit_gamma.1"] = torch.zeros((wide + 1,), dtype=torch.bfloat16)
    _write_raw(exp_shape, bad_shape)
    with pytest.raises(hf_passthrough.ExportIncomplete, match="differ from the base in dtype or shape"):
        hf_passthrough.complete_hf_export(exp_shape, base_dir, pt)

    # Negative 4: wrong dtype on Loop key -> FAIL!
    exp_dtype = tmp_path / f"exp_dtype_t{max_iters}"
    bad_dtype = dict(good_raw)
    bad_dtype[f"{LOOP_HF_PREFIX}exit_gamma.1"] = torch.zeros((wide,), dtype=torch.float32)
    _write_raw(exp_dtype, bad_dtype)
    with pytest.raises(hf_passthrough.ExportIncomplete, match="differ from the base in dtype or shape"):
        hf_passthrough.complete_hf_export(exp_dtype, base_dir, pt)

    # Negative 5: wrong shape on a COMMON base key while extra keys are non-empty -> MUST STILL FAIL!
    exp_common = tmp_path / f"exp_common_t{max_iters}"
    bad_common = dict(good_raw)
    bad_common[lm_embed] = torch.zeros((4, 8), dtype=torch.bfloat16)
    _write_raw(exp_common, bad_common)
    with pytest.raises(hf_passthrough.ExportIncomplete, match="differ from the base in dtype or shape"):
        hf_passthrough.complete_hf_export(exp_common, base_dir, pt)


# ---------------------------------------------------------------------------
# 9. FLOPs accounting & CLI argument defaults
# ---------------------------------------------------------------------------


def test_flops_utils_loop_config_single_exit_and_recompute():
    base_text = {
        "model_type": "qwen4_exp_text",
        "hidden_size": 2560,
        "num_hidden_layers": 48,
        "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
        "full_attention_interval": 4,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "ple_layer_ids": [2],
        "ple_embed_dim": 2560,
        "ple_conv_kernel_size": 4,
        "vocab_size": 248320,
    }
    f_base = model_flops_from_hf_config({"model_type": "qwen4_exp", "text_config": base_text})
    f_t2 = model_flops_from_hf_config(
        {
            "model_type": "qwen4_exp",
            "text_config": base_text | {"loop_config": canonical_loop_config_dict(default_loop_steps=2, max_trained_loop_steps=2)},
        }
    )
    f_t3 = model_flops_from_hf_config(
        {
            "model_type": "qwen4_exp",
            "text_config": base_text | {"loop_config": canonical_loop_config_dict(default_loop_steps=3, max_trained_loop_steps=3)},
        }
    )

    assert f_base.effective_num_layers == 48
    assert f_t2.effective_num_layers == 80
    assert f_t3.effective_num_layers == 112
    assert f_t2.lm_head == f_base.lm_head  # single exit: LM head counted once!
    assert f_t2.loop_adapter_per_token == pytest.approx(6.0 * 10240 * 320)
    assert f_t3.loop_adapter_per_token == pytest.approx(2.0 * 6.0 * 10240 * 320)

    # Exact extra core FLOPs: T=2 adds 32 core layers + 1 adapter visit over T=1.
    core_per_tok = sum(f_base.layers[i].per_token for i in range(8, 40))
    assert f_t2.per_token - f_base.per_token == pytest.approx(core_per_tok + f_t2.loop_adapter_per_token)
    assert f_t3.per_token - f_t2.per_token == pytest.approx(core_per_tok + f_t2.loop_adapter_per_token)

    # Recompute layers accounting increases train_flops by exact recomputed forward pass cost.
    t_no_recomp = f_t2.train_flops([4096])
    t_recomp_80 = f_t2.train_flops([4096], recompute_layers=80)
    assert t_recomp_80 == pytest.approx(t_no_recomp + f_t2.recompute_fwd_flops([4096]))


def test_cli_arguments_registered_with_expected_defaults():
    parser = ArgumentParser()
    Qwen38LoopMegatronPluginsConfig.add_arguments(parser)
    ns = parser.parse_args([])
    assert ns.loop_prelude_layers == 0
    assert ns.loop_core_layers == 0
    assert ns.loop_coda_layers == 0
    assert ns.loop_num_iters == 1
    assert ns.loop_max_iters == 1
    assert ns.loop_adapter_rank == 320
    assert ns.loop_2d_lr_mult == 30.0
    assert ns.loop_1d_lr_mult == 100.0
    assert ns.loop_warmup_steps == 8
    assert ns.loop_allow_warmstart_init is False
    assert loop_config_from_args(ns) is None

    # Verify Qwen38LoopMegatronPluginsConfig is inherited by TrainerConfig and AllConfig in runtime.py.
    runtime_src = (Path(__file__).resolve().parents[1] / "miles/utils/args/runtime.py").read_text()
    tree = ast.parse(runtime_src)
    classes = {
        node.name: [base.id for base in node.bases if isinstance(base, ast.Name)]
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }
    for cls_name in ("TrainerConfig", "AllConfig", "OrchestratorConfig"):
        assert "Qwen38LoopMegatronPluginsConfig" in classes[cls_name], cls_name


def test_tp_rng_tracker_preserved_across_fixed_segment_recompute(monkeypatch):
    """Verify outer/inner recompute restores TP RNG tracker state during replay and restores external state after."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    from miles_plugins.models.qwen3_8_next import loop_decoder as ld

    class _FakeTracker:
        def __init__(self):
            self.states_ = {"model-parallel-rng": torch.tensor([10], dtype=torch.int64)}

        def get_states(self):
            return self.states_

        def set_states(self, states):
            self.states_ = states

        def fork(self):
            return contextlib.nullcontext()

    import contextlib

    fake_tracker = _FakeTracker()
    monkeypatch.setattr(ld, "_get_tp_rng_tracker", lambda *, required=False: fake_tracker)

    torch.manual_seed(77)
    m = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
    install_loop_decoder(m, _loop_args(num_iters=2, max_iters=2))
    with torch.no_grad():
        m.decoder.loop_adapter.exit_gamma["1"].fill_(0.25)

    seen_in_layer = []
    orig_l2 = m.decoder.layers[2].forward

    def _recording_l2(hidden_states, context=None, **kwargs):
        seen_in_layer.append((_LOOP_CTX.in_recompute, _LOOP_CTX.visit, int(fake_tracker.states_["model-parallel-rng"].item())))
        fake_tracker.states_["model-parallel-rng"] = fake_tracker.states_["model-parallel-rng"] + 1
        return orig_l2(hidden_states, context=context, **kwargs)

    m.decoder.layers[2].forward = _recording_l2

    x = torch.randn(6, 1, 32)
    target = torch.randn(6, 1, 16)
    out = m(x)
    # Simulate external RNG state advancing after forward before backward starts.
    fake_tracker.states_["model-parallel-rng"] = torch.tensor([999], dtype=torch.int64)
    ((out - target).pow(2).mean()).backward()

    # External state after backward MUST be restored to 999!
    assert int(fake_tracker.states_["model-parallel-rng"].item()) == 999
    # For visit=0 and visit=1, recompute passes MUST see the exact same initial tracker counter as forward!
    fwd_v0 = [s for rec, v, s in seen_in_layer if not rec and v == 0]
    rec_v0 = [s for rec, v, s in seen_in_layer if rec and v == 0]
    fwd_v1 = [s for rec, v, s in seen_in_layer if not rec and v == 1]
    rec_v1 = [s for rec, v, s in seen_in_layer if rec and v == 1]
    assert len(fwd_v0) == 1 and len(rec_v0) == 2 and all(s == fwd_v0[0] for s in rec_v0)
    assert len(fwd_v1) == 1 and len(rec_v1) == 2 and all(s == fwd_v1[0] for s in rec_v1)


# ---------------------------------------------------------------------------
# 10. R2-FIX Red-Team Regression Matrix (P0-1, P0-3, P0-5, P1-1, P1-2, P1-3, P2-1/2/3)
# ---------------------------------------------------------------------------


def test_r2_p0_1_complete_hf_export_explicit_expected_extra_specs_and_loop_config_args(tmp_path):
    """P0-1: complete_hf_export accepts explicit expected_extra_specs, checks consistency, and _hf_export_extra_specs supports loop_config."""
    # _hf_export_extra_specs from loop_config dict (exact 7 / 10 keys)
    for steps, want_n in ((2, 7), (3, 10)):
        args_lc = SimpleNamespace(
            enable_mtp_training=True,
            loop_config=canonical_loop_config_dict(default_loop_steps=steps, max_trained_loop_steps=steps),
        )
        pt_lc = hf_passthrough.hf_export_passthrough("qwen4_exp", args_lc)
        assert pt_lc is not None and len(pt_lc.expected_extra_specs) == want_n

    wide, rank = 32, 4
    specs_t2 = expected_loop_key_specs(2, LOOP_HF_PREFIX, wide_dim=wide, rank=rank, dtype="BF16")
    specs_t3 = expected_loop_key_specs(3, LOOP_HF_PREFIX, wide_dim=wide, rank=rank, dtype="BF16")

    lm_embed = "model.language_model.embed_tokens.weight"
    ple_shard = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    base_tensors = {
        lm_embed: torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        ple_shard: torch.full((2, 4), 2.0, dtype=torch.bfloat16),
    }
    save_file(base_tensors, str(base_dir / "model-00001-of-00001.safetensors"))
    (base_dir / hf_passthrough.INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(base_tensors, "model-00001-of-00001.safetensors")})
    )
    (base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))

    # Caller pattern from qwen38-loop-training/_serial_export.py: passthrough built with only enable_mtp_training,
    # then expected_extra_specs passed explicitly to complete_hf_export.
    pt_empty_extra = hf_passthrough.hf_export_passthrough("qwen4_exp", Namespace(enable_mtp_training=True))
    assert pt_empty_extra is not None and pt_empty_extra.expected_extra_specs == {}

    good_raw = {
        lm_embed: torch.full((4, 4), 3.0, dtype=torch.bfloat16),
        **{k: torch.zeros(shape, dtype=torch.bfloat16) for k, (_, shape) in specs_t2.items()},
    }
    exp_dir = tmp_path / "exp_explicit"
    exp_dir.mkdir()
    save_file(good_raw, str(exp_dir / "model-00001.safetensors"))
    (exp_dir / hf_passthrough.INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(good_raw, "model-00001.safetensors")})
    )
    receipt = hf_passthrough.complete_hf_export(exp_dir, base_dir, pt_empty_extra, expected_extra_specs=specs_t2)
    assert receipt["expected_extra_keys"] == sorted(specs_t2)
    report = hf_passthrough.verify_export(exp_dir, base_dir, expected_extra_specs=specs_t2)
    assert report["extra_keys"] == 7

    # Conflicting passthrough.expected_extra_specs vs explicit expected_extra_specs MUST fail closed.
    pt_t3 = hf_passthrough.ExportPassthrough("qwen4_exp", pt_empty_extra.groups, expected_extra_specs=specs_t3)
    exp_conflict = tmp_path / "exp_conflict"
    exp_conflict.mkdir()
    save_file(good_raw, str(exp_conflict / "model-00001.safetensors"))
    (exp_conflict / hf_passthrough.INDEX).write_text(
        json.dumps({"metadata": {}, "weight_map": dict.fromkeys(good_raw, "model-00001.safetensors")})
    )
    with pytest.raises(hf_passthrough.ExportIncomplete, match="does not match passthrough.expected_extra_specs"):
        hf_passthrough.complete_hf_export(exp_conflict, base_dir, pt_t3, expected_extra_specs=specs_t2)


def test_r2_p0_3_strict_canonical_parser_and_mbridge_fail_closed(tmp_path):
    """P0-3: strict canonical loop_config parser rejects non-canonical fields; mbridge enforces source keys, Base completeness, and Loop digest."""
    d2 = canonical_loop_config_dict(default_loop_steps=2, max_trained_loop_steps=2)
    for bad_patch in (
        {"model_type": "other"},
        {"model_type": "qwen4_moe"},
        {"epsilon": "1e-2"},
        {"epsilon": "1e-5"},
        {"param_dtype": "fp32"},
        {"param_dtype": "fp16"},
        {"default_loop_steps": 1, "max_trained_loop_steps": 2},
        {"default_loop_steps": 2, "max_trained_loop_steps": 3},
        {"default_loop_steps": 1, "max_trained_loop_steps": 1},
    ):
        with pytest.raises(ValueError):
            validate_canonical_loop_config_dict(dict(d2, **bad_patch))

    pytest.importorskip("mbridge")
    from miles_plugins.mbridge.qwen3_8_next import Qwen38NextBridge

    loop_cfg = LoopConfig(
        prelude_layers=2, core_layers=4, coda_layers=2, num_iters=2, max_iters=2, streams=4, stream_width=8, rank=4, param_dtype="bf16"
    )
    wide = loop_cfg.wide_dim
    base_hc_key = "model.language_model.hyper_connection_mixer.hc_norm.weight"
    base_hc_tensor = torch.full((wide,), 2.0, dtype=torch.bfloat16)

    def _make_model():
        m = nn.Module()
        m.decoder = nn.Module()
        m.decoder.layers = nn.ModuleList()
        m.decoder.hc_head_contraction = nn.Module()
        m.decoder.hc_head_contraction.hc_norm_weight = nn.Parameter(torch.zeros(wide, dtype=torch.bfloat16))
        m.decoder.loop_adapter = LoopAdapter(loop_cfg)
        return m

    def _make_bridge(mpu):
        b = Qwen38NextBridge.__new__(Qwen38NextBridge)
        b.hf_config = SimpleNamespace(hidden_size=8, head_dim=2, num_attention_heads=4, num_key_value_heads=2, num_experts=0)
        b.config = SimpleNamespace(gated_linear_unit=True)
        b.make_vocab_size_divisible_by = None
        b.mpu = mpu
        return b

    dist.init_process_group("gloo", init_method=(tmp_path / "gloo_p03").as_uri(), rank=0, world_size=1)
    try:
        mpu = SimpleNamespace(
            tp_rank=0, etp_rank=0, tp_size=1, etp_size=1, ep_size=1, tp_group=dist.group.WORLD, etp_group=dist.group.WORLD
        )

        # 1) Source key inventory unavailable (no safetensors/index) -> FAIL-CLOSED!
        empty_dir = tmp_path / "empty_ckpt"
        empty_dir.mkdir()
        (empty_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": {}}))
        with pytest.raises(ValueError, match="Cannot verify source HF checkpoint key inventory"):
            _make_bridge(mpu).load_weights([_make_model()], str(empty_dir), memory_efficient=True, loop_allow_warmstart_init=True)

        # 2) Base warmstart with ANY residual/rogue loop_adapter key -> FAIL-CLOSED!
        rogue_dir = tmp_path / "base_rogue_loop"
        rogue_dir.mkdir()
        save_file(
            {base_hc_key: base_hc_tensor, f"{LOOP_HF_PREFIX}exit_gamma.9": torch.zeros(wide, dtype=torch.bfloat16)},
            str(rogue_dir / "model.safetensors"),
        )
        (rogue_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": {}}))
        with pytest.raises(ValueError, match="residual loop_adapter"):
            _make_bridge(mpu).load_weights([_make_model()], str(rogue_dir), memory_efficient=True, loop_allow_warmstart_init=True)

        # 3) Base warmstart missing an expected Base key -> FAIL-CLOSED!
        miss_base_dir = tmp_path / "base_missing_key"
        miss_base_dir.mkdir()
        save_file({"other.unrelated.weight": torch.zeros(1, dtype=torch.bfloat16)}, str(miss_base_dir / "model.safetensors"))
        (miss_base_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_exp", "text_config": {}}))
        with pytest.raises(KeyError, match="missing .* required non-loop"):
            _make_bridge(mpu).load_weights([_make_model()], str(miss_base_dir), memory_efficient=True, loop_allow_warmstart_init=True)

        # 4) Loop resume with mismatched canonical digest (same max_iters/wide_dim/rank, different layer split!) -> FAIL-CLOSED!
        wrong_split_cfg = LoopConfig(
            prelude_layers=3, core_layers=3, coda_layers=2, num_iters=2, max_iters=2, streams=4, stream_width=8, rank=4, param_dtype="bf16"
        )
        bad_digest_dir = tmp_path / "loop_wrong_digest"
        bad_digest_dir.mkdir()
        ref_adapter = LoopAdapter(loop_cfg)
        loop_tensors = {base_hc_key: base_hc_tensor, **{f"{LOOP_HF_PREFIX}{k}": p.detach().clone() for k, p in ref_adapter.named_parameters()}}
        save_file(loop_tensors, str(bad_digest_dir / "model.safetensors"))
        (bad_digest_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen4_exp", "text_config": {"loop_config": wrong_split_cfg.to_canonical_dict()}})
        )
        with pytest.raises(ValueError, match="digest"):
            _make_bridge(mpu).load_weights([_make_model()], str(bad_digest_dir), memory_efficient=True, loop_allow_warmstart_init=False)
    finally:
        dist.destroy_process_group()


def test_r2_p0_5_async_ckpt_never_unknown_ram_allow(monkeypatch):
    """P0-5: _should_fallback_to_sync MUST fail closed to synchronous save when host RAM is unknown."""
    from miles.backends.megatron_utils import async_ckpt

    monkeypatch.delenv("MILES_ASYNC_SAVE_FORCE_SYNC", raising=False)
    monkeypatch.setattr(async_ckpt, "get_available_host_ram_bytes", lambda: None)

    fb, reason = async_ckpt._should_fallback_to_sync([], node_snapshot_bytes=1 << 40, node_gpu_bytes=1 << 36)
    assert fb is True
    assert "unknown_ram_allow" not in reason
    assert "unknown_ram_fallback_sync" in reason

    # Even empty buckets on a rank with unreadable RAM must vote for sync fallback!
    fb_empty, reason_empty = async_ckpt._should_fallback_to_sync([], node_snapshot_bytes=0, node_gpu_bytes=0)
    assert fb_empty is True
    assert "unknown_ram_fallback_sync" in reason_empty


def test_r2_p1_1_t1_bypass_no_recursion_both_install_orders_with_adaptive_recompute(monkeypatch):
    """P1-1: T=1 bypass never recurses regardless of adaptive_recompute vs install_loop_decoder install order."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")
    monkeypatch.setenv("MILES_ADAPTIVE_RECOMPUTE", "1")

    # Local stand-in TransformerBlock class so we can patch/restore cleanly without mutating global MCore.
    class _MockTB(_TinyDecoder):
        def __init__(self):
            super().__init__(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
            self.num_layers_per_pipeline_rank = 8

        def _get_layer(self, idx):
            return self.layers[idx]

    orig_cls_ckpt = _MockTB._checkpointed_forward

    def _fake_adaptive_wrapper(self, hidden_states, attention_mask, context, context_mask, rotary_pos_emb, attention_bias, packed_seq_params, use_inner_quantization_context=False, padding_mask=None, extract_layer_indices=None, layer_offset=0, input_ids=None):
        loop_ctrl = getattr(self, "_loop_decoder_controller", None)
        if loop_ctrl is not None:
            if loop_ctrl.loop_config.num_iters == 1:
                return orig_cls_ckpt(
                    self, hidden_states, attention_mask, context, context_mask,
                    rotary_pos_emb, attention_bias, packed_seq_params,
                    use_inner_quantization_context, padding_mask=padding_mask, input_ids=input_ids,
                )
            return loop_ctrl._checkpointed_forward(
                hidden_states=hidden_states, attention_mask=attention_mask, context=context,
                context_mask=context_mask, rotary_pos_emb=rotary_pos_emb, attention_bias=attention_bias,
                packed_seq_params=packed_seq_params, use_inner_quantization_context=use_inner_quantization_context,
                padding_mask=padding_mask, input_ids=input_ids,
            )
        return orig_cls_ckpt(self, hidden_states)

    _fake_adaptive_wrapper._adaptive_recompute_orig_checkpointed_forward = orig_cls_ckpt
    _fake_adaptive_wrapper._is_adaptive_recompute_wrapper = True

    torch.manual_seed(101)
    x = torch.randn(6, 1, 32)
    ref_dec = _MockTB()
    ref_out = ref_dec(x)

    # Order A: adaptive_recompute installed FIRST, then install_loop_decoder (T=1).
    _MockTB._checkpointed_forward = _fake_adaptive_wrapper
    try:
        dec_a = copy.deepcopy(ref_dec)
        m_a = SimpleNamespace(decoder=dec_a, config=dec_a.config, ddp_config=SimpleNamespace(overlap_grad_reduce=False))
        install_loop_decoder(m_a, _loop_args(num_iters=1, max_iters=1))
        out_a = dec_a(x)
        assert (out_a - ref_out).abs().max().item() == 0.0
    finally:
        _MockTB._checkpointed_forward = orig_cls_ckpt

    # Order B: install_loop_decoder (T=1) FIRST, then adaptive_recompute installed on class.
    dec_b = copy.deepcopy(ref_dec)
    m_b = SimpleNamespace(decoder=dec_b, config=dec_b.config, ddp_config=SimpleNamespace(overlap_grad_reduce=False))
    install_loop_decoder(m_b, _loop_args(num_iters=1, max_iters=1))
    _MockTB._checkpointed_forward = _fake_adaptive_wrapper
    try:
        out_b = dec_b(x)
        assert (out_b - ref_out).abs().max().item() == 0.0
    finally:
        _MockTB._checkpointed_forward = orig_cls_ckpt


def test_r2_p1_2_early_stop_fallback_and_tp_gt_1_rng_tracker_fail_closed(monkeypatch):
    """P1-2: missing early_stop kwarg uses set_checkpoint_early_stop(False) or fails closed; TP>1 without tracker fails closed."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    from miles_plugins.models.qwen3_8_next import loop_decoder as ld

    # 1) Checkpoint without early_stop kwarg + WITH set_checkpoint_early_stop -> uses context manager cleanly.
    real_ckpt = torch.utils.checkpoint.checkpoint
    seen_flags = []

    def _old_sig_ckpt(fn, *args, use_reentrant=None, preserve_rng_state=True, context_fn=None):
        return real_ckpt(fn, *args, use_reentrant=use_reentrant, preserve_rng_state=preserve_rng_state, context_fn=context_fn)

    import contextlib

    @contextlib.contextmanager
    def _fake_setter(val: bool):
        seen_flags.append(val)
        yield

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _old_sig_ckpt)
    monkeypatch.setattr(torch.utils.checkpoint, "set_checkpoint_early_stop", _fake_setter, raising=False)
    res = ld._checkpoint_call(lambda t: t * 2.0, torch.ones(2, requires_grad=True), context_fn=lambda: (contextlib.nullcontext(), contextlib.nullcontext()))
    assert torch.equal(res, torch.full((2,), 2.0))
    assert seen_flags == [False]

    # 2) Checkpoint without early_stop kwarg AND without set_checkpoint_early_stop -> FAIL-CLOSED!
    monkeypatch.delattr(torch.utils.checkpoint, "set_checkpoint_early_stop", raising=False)
    with pytest.raises(RuntimeError, match="early_stop"):
        ld._assert_checkpoint_early_stop_capable()
    with pytest.raises(RuntimeError, match="early_stop"):
        ld._checkpoint_call(lambda t: t, torch.ones(2, requires_grad=True), context_fn=lambda: (contextlib.nullcontext(), contextlib.nullcontext()))

    # Restore real checkpoint before TP>1 checks.
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", real_ckpt)

    # 3) TP > 1 with unavailable TP RNG tracker -> FAIL-CLOSED!
    m_tp = _TinyModel(num_layers=8, wide_dim=32, recompute_granularity="full")
    m_tp.config.tensor_model_parallel_size = 4
    monkeypatch.setattr(ld, "_get_tp_rng_tracker", lambda *, required=False: (_ for _ in ()).throw(RuntimeError("TP RNG unavailable")) if required else None)
    with pytest.raises(RuntimeError, match="TP RNG unavailable"):
        install_loop_decoder(m_tp, _loop_args(num_iters=2, max_iters=2))


def test_r2_p1_3_strict_partition_check_and_explicit_group_marker_no_multiplier_collision(tmp_path, monkeypatch):
    """P1-3: verify_optimizer_param_partition rejects empty/foreign/missing/duplicate; warmup ramp ignores non-loop groups sharing lr_mult."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler

    m = _TinyModel(num_layers=8, wide_dim=32)
    install_loop_decoder(m, _loop_args(num_iters=2, max_iters=2))
    all_params = [p for p in m.parameters() if p.requires_grad]

    # Empty param groups MUST fail!
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_optimizer_param_partition([m], SimpleNamespace(param_groups=[]))
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_optimizer_param_partition([m], SimpleNamespace(param_groups=[{"params": []}]))

    # Foreign tensor MUST fail!
    foreign_p = nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="foreign"):
        verify_optimizer_param_partition([m], SimpleNamespace(param_groups=[{"params": [foreign_p]}]))
    with pytest.raises(ValueError, match="foreign"):
        verify_optimizer_param_partition([m], SimpleNamespace(param_groups=[{"params": all_params + [foreign_p]}]))

    # Missing 1 trainable param MUST fail!
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_optimizer_param_partition([m], SimpleNamespace(param_groups=[{"params": all_params[:-1]}]))

    # Duplicate param MUST fail!
    with pytest.raises(ValueError, match="multiple optimizer param groups"):
        verify_optimizer_param_partition(
            [m], SimpleNamespace(param_groups=[{"params": all_params}, {"params": [all_params[0]]}])
        )

    # DistributedOptimizer via model_param_group_index_map: exact coverage passes, missing fails.
    dist_opt_ok = SimpleNamespace(model_param_group_index_map={p: (0, i) for i, p in enumerate(all_params)})
    assert verify_optimizer_param_partition([m], dist_opt_ok)["grouped"] == len(all_params)
    dist_opt_miss = SimpleNamespace(model_param_group_index_map={p: (0, i) for i, p in enumerate(all_params[:-1])})
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_optimizer_param_partition([m], dist_opt_miss)

    # Explicit unique group marker: a non-loop group sharing (wd_mult=0.0, lr_mult=30.0) MUST NOT get 8-step ramp!
    base_lr, min_lr = 1e-4, 1e-5
    p_nonloop = nn.Parameter(torch.zeros(4))
    p_loop = nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW(
        [
            {"params": [p_nonloop], "lr": base_lr * 30.0, "max_lr": base_lr * 30.0, "min_lr": min_lr * 30.0, "lr_mult": 30.0, "wd_mult": 0.0},
            {"params": [p_loop], "lr": base_lr * 30.0, "max_lr": base_lr * 30.0, "min_lr": min_lr * 30.0, "lr_mult": 30.0, "wd_mult": 0.0, "is_loop_adapter_group": True, "loop_group": "2d"},
        ]
    )
    sched = OptimizerParamScheduler(
        opt,
        init_lr=0.0,
        max_lr=base_lr,
        min_lr=min_lr,
        lr_warmup_steps=2,
        lr_decay_steps=100,
        lr_decay_style="cosine",
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=100,
        wd_incr_style="constant",
    )
    install_loop_warmup_scheduler(sched, loop_warmup_steps=8, global_batch_size=1)
    sched.step(2)  # k = 2: backbone warmup finished -> non-loop gets 100% (base_lr*30), loop gets 2/8!
    assert opt.param_groups[0]["lr"] == pytest.approx(base_lr * 30.0, rel=1e-12)
    assert opt.param_groups[1]["lr"] == pytest.approx(base_lr * 30.0 * (2.0 / 8.0), rel=1e-12)

    # Simulate checkpoint load stripping custom keys from optimizer param_groups -> load_state_dict re-stamps by index!
    saved = sched.state_dict()
    opt.param_groups[1].pop("is_loop_adapter_group")
    opt.param_groups[1].pop("loop_group")
    sched.num_steps = 0
    sched.load_state_dict(saved)
    assert opt.param_groups[0]["lr"] == pytest.approx(base_lr * 30.0, rel=1e-12)
    assert opt.param_groups[1]["lr"] == pytest.approx(base_lr * 30.0 * (2.0 / 8.0), rel=1e-12)


def test_r2_p2_rng_isolation_inference_mode_and_flops_trainer_wiring(monkeypatch):
    """P2-1: LoopAdapter.__init__ isolates global CPU RNG; P2-2: inference_mode safe; P2-3: FLOPs wired from trainer args."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    # P2-1: Global CPU RNG state untouched by LoopAdapter construction.
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state()
    cfg = LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, num_iters=2, max_iters=2, streams=4, stream_width=8, rank=4)
    _ = LoopAdapter(cfg)
    rng_after = torch.get_rng_state()
    assert torch.equal(rng_before, rng_after)

    # P2-2: torch.inference_mode() works cleanly without version counter error.
    m = _TinyModel(num_layers=8, wide_dim=32)
    install_loop_decoder(m, _loop_args(num_iters=3, max_iters=3))
    m.eval()
    with torch.inference_mode():
        out = m(torch.randn(5, 1, 32))
    assert out.shape == (5, 1, 16) and torch.isfinite(out).all()

    # P2-3: FLOPs trainer-args expansion + breakdown + layers_block_type guard on qwen4_exp.
    from miles.utils.flops_utils import loop_config_from_trainer_args

    base_hf = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "layer_types": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
            "layers_block_type": ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)],
            "full_attention_interval": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "hc_count": 4,
            "hc_lowrank": 320,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "vocab_size": 248320,
        },
    }
    trainer_args_t2 = SimpleNamespace(
        loop_prelude_layers=8, loop_core_layers=32, loop_coda_layers=8, loop_num_iters=2, loop_max_iters=2, loop_adapter_rank=320
    )
    lc = loop_config_from_trainer_args(trainer_args_t2, base_hf)
    f_t2 = model_flops_from_hf_config(base_hf, loop_config=lc)
    assert f_t2.effective_num_layers == 80
    bd = f_t2.breakdown([4096], recompute_layers=80, recompute_passes_per_layer=2)
    assert bd["recompute_fwd_flops"] == pytest.approx(2.0 * f_t2.recompute_fwd_flops([4096]))
    assert bd["total_train_flops"] == pytest.approx(bd["algorithmic_train_flops"] + bd["recompute_fwd_flops"])


# ---------------------------------------------------------------------------
# R3 Final Precision Fixes: P1-3 (P0) DP=8 Sharding + Padding-Only Rank, P0-5 Finite Pod Cgroup Unreadable Current
# ---------------------------------------------------------------------------


class _CpuCudaTypeParameter(nn.Parameter):
    """CPU tensor reporting ``torch.cuda.FloatTensor`` to exercise Megatron DistributedOptimizer slicing on 0-GPU."""

    def type(self, dtype=None, non_blocking=False, **kwargs):
        if dtype is None:
            return "torch.cuda.FloatTensor"
        return super().type(dtype, non_blocking=non_blocking, **kwargs)


class _Dp8LoopModel(nn.Module):
    """Small model with 128-element params across backbone decay, backbone 1D no-decay, loop_2d, and loop_1d."""

    def __init__(self, *, num_params: int = 8):
        super().__init__()
        self.backbone_w0 = _CpuCudaTypeParameter(torch.randn(16, 8, dtype=torch.float32))
        self.backbone_bias0 = _CpuCudaTypeParameter(torch.randn(128, dtype=torch.float32))
        self.loop_adapter = nn.Module()
        self.loop_adapter.h_in_up = _CpuCudaTypeParameter(torch.randn(16, 8, dtype=torch.float32))
        self.loop_adapter.norm_weight = _CpuCudaTypeParameter(torch.randn(128, dtype=torch.float32))
        self.backbone_w1 = _CpuCudaTypeParameter(torch.randn(16, 8, dtype=torch.float32))
        if num_params >= 8:
            self.backbone_bias1 = _CpuCudaTypeParameter(torch.randn(128, dtype=torch.float32))
            self.loop_adapter.h_in_down = _CpuCudaTypeParameter(torch.randn(16, 8, dtype=torch.float32))
            self.loop_adapter.alpha_res = _CpuCudaTypeParameter(torch.randn(128, dtype=torch.float32))


def _build_real_megatron_dist_opt_for_rank(
    model: nn.Module,
    pre_groups: list[dict],
    *,
    dp_size: int,
    dp_rank: int,
    config,
    padded_bucket_numel: int | None = None,
):
    """Run real Megatron DistributedOptimizer range/group/shard builders on CPU for a given DP rank."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, Range

    ordered_params = [p for p in model.parameters() if p.requires_grad]
    param_world_index_map = {}
    offset = 0
    for p in ordered_params:
        n = p.numel()
        param_world_index_map[p] = (offset, offset + n, 0)
        offset += n

    total_numel = padded_bucket_numel if padded_bucket_numel is not None else offset
    assert total_numel >= offset and total_numel % dp_size == 0
    chunk = total_numel // dp_size
    gbuf_world_range = Range(dp_rank * chunk, (dp_rank + 1) * chunk)

    param_range_map = DistributedOptimizer._build_model_gbuf_param_range_map(
        param_world_index_map,
        gbuf_world_range,
        bucket_offset=0,
    )
    gbuf_ranges = [
        {
            torch.float32: [
                {
                    "param_map": param_range_map,
                    "gbuf_world": gbuf_world_range,
                    "gbuf_world_in_bucket": gbuf_world_range,
                    "gbuf_local": Range(0, chunk),
                }
            ]
        }
    ]
    model_param_gbuf_map = DistributedOptimizer._build_model_param_gbuf_map(gbuf_ranges)
    # Deep-copy group dicts (preserving parameter tensor identity) so each rank gets an independent orig_group.
    rank_param_groups = [{**g, "params": list(g["params"])} for g in pre_groups]
    _, opt_group_ranges = DistributedOptimizer._build_optimizer_group_ranges(rank_param_groups, gbuf_ranges)
    (
        model_float16_groups,
        model_fp32_groups,
        shard_float16_groups,
        shard_fp32_groups,
        shard_fp32_from_float16_groups,
        model_param_group_index_map,
    ) = DistributedOptimizer._build_model_and_main_param_groups(
        gbuf_ranges,
        model_param_gbuf_map,
        opt_group_ranges,
        config,
    )
    inner_param_groups = [gr["orig_group"] for gr in opt_group_ranges]
    inner_opt = SimpleNamespace(param_groups=inner_param_groups)
    return SimpleNamespace(
        is_stub_optimizer=False,
        buffers=[SimpleNamespace(params=list(ordered_params))],
        gbuf_ranges=gbuf_ranges,
        model_param_gbuf_map=model_param_gbuf_map,
        opt_group_ranges=opt_group_ranges,
        model_float16_groups=model_float16_groups,
        model_fp32_groups=model_fp32_groups,
        shard_float16_groups=shard_float16_groups,
        shard_fp32_groups=shard_fp32_groups,
        shard_fp32_from_float16_groups=shard_fp32_from_float16_groups,
        model_param_group_index_map=model_param_group_index_map,
        optimizer=inner_opt,
        param_groups=inner_param_groups,
    )


def test_r3_p0_3_distributed_optimizer_dp8_sharding_and_padding_only_rank(monkeypatch):
    """P1-3 (P0): two-stage pre-shard + post-shard gbuf ownership check passes on real Megatron DP=1/2/8 & padding-only ranks."""
    from megatron.core.optimizer import OptimizerConfig
    from miles.backends.megatron_utils import model as model_mod

    opt_cfg = OptimizerConfig(
        optimizer="adam",
        lr=1e-4,
        min_lr=1e-5,
        weight_decay=0.1,
        use_distributed_optimizer=True,
    )

    # 1) 8 params x 128 elems across backbone decay / backbone 1D / loop 2D / loop 1D
    m8 = _Dp8LoopModel(num_params=8)
    overrides = loop_config_overrides(opt_cfg, lr_mult_2d=30.0, lr_mult_1d=100.0)
    pre_groups = build_pre_shard_param_groups([m8], opt_cfg, overrides)
    pre_summary = verify_pre_shard_param_groups([m8], pre_groups)
    assert pre_summary["trainable"] == 8 and pre_summary["grouped"] == 8

    # Pre-shard negative checks: empty list, empty group, extra empty group, foreign, duplicate, missing, loop misassignment
    with pytest.raises(ValueError, match="Empty pre-shard param_groups"):
        verify_pre_shard_param_groups([m8], [])
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_pre_shard_param_groups([m8], [{"params": []}])
    with pytest.raises(ValueError, match="Empty pre-shard optimizer param group"):
        verify_pre_shard_param_groups([m8], pre_groups + [{"params": []}])
    foreign_p = nn.Parameter(torch.zeros(4))
    with pytest.raises(ValueError, match="foreign"):
        verify_pre_shard_param_groups([m8], pre_groups + [{"params": [foreign_p]}])
    with pytest.raises(ValueError, match="multiple optimizer param groups"):
        verify_pre_shard_param_groups([m8], pre_groups + [{"params": [m8.backbone_w0]}])
    trimmed = [{**g, "params": list(g["params"])} for g in pre_groups]
    trimmed[0]["params"].pop()
    with pytest.raises(ValueError, match="missing from optimizer"):
        verify_pre_shard_param_groups([m8], trimmed)
    swapped = [{**g, "params": list(g["params"])} for g in pre_groups]
    loop_2d_g = next(g for g in swapped if g.get("loop_group") == "2d")
    bb_g = next(g for g in swapped if not g.get("is_loop_adapter_group"))
    lp = loop_2d_g["params"].pop()
    bb_g["params"].append(lp)
    with pytest.raises(ValueError, match="invalid optimizer group metadata"):
        verify_pre_shard_param_groups([m8], swapped)

    # 2) Real Megatron DistributedOptimizer sharding for DP=1, DP=2, DP=8
    all_m8_ids = {id(p) for p in m8.parameters() if p.requires_grad}
    for dp_size, expected_per_rank in ((1, 8), (2, 4), (8, 1)):
        union_owned: set[int] = set()
        for dp_rank in range(dp_size):
            dist_opt = _build_real_megatron_dist_opt_for_rank(
                m8, pre_groups, dp_size=dp_size, dp_rank=dp_rank, config=opt_cfg
            )
            chained = SimpleNamespace(chained_optimizers=[dist_opt], param_groups=dist_opt.param_groups)
            res = verify_optimizer_param_partition([m8], chained, pre_shard_param_groups=pre_groups)
            assert res == {"trainable": 8, "owned": expected_per_rank, "grouped": expected_per_rank, "sharded": True}
            union_owned.update(id(p) for p in dist_opt.model_param_group_index_map)
        assert union_owned == all_m8_ids

    # 3) DP=8 with padding-only ranks (5 params x 128 = 640 elems padded to 1024 -> ranks 5, 6, 7 own 0 params!)
    m5 = _Dp8LoopModel(num_params=5)
    pre_groups_5 = build_pre_shard_param_groups([m5], opt_cfg, overrides)
    verify_pre_shard_param_groups([m5], pre_groups_5)
    union_5: set[int] = set()
    for dp_rank in range(8):
        dist_opt = _build_real_megatron_dist_opt_for_rank(
            m5, pre_groups_5, dp_size=8, dp_rank=dp_rank, config=opt_cfg, padded_bucket_numel=1024
        )
        res = verify_optimizer_param_partition([m5], dist_opt, pre_shard_param_groups=pre_groups_5)
        expected_owned = 1 if dp_rank < 5 else 0
        assert res == {"trainable": 5, "owned": expected_owned, "grouped": expected_owned, "sharded": True}
        union_5.update(id(p) for p in dist_opt.model_param_group_index_map)
    assert union_5 == {id(p) for p in m5.parameters() if p.requires_grad}

    # 4) Post-shard negative cases on DP=8 rank 2 (owns loop_adapter.h_in_up)
    dist_r2 = _build_real_megatron_dist_opt_for_rank(m8, pre_groups, dp_size=8, dp_rank=2, config=opt_cfg)
    owned_p = next(iter(dist_r2.model_param_group_index_map))

    # 4a. Missing rank-owned param from model_param_group_index_map -> MUST fail!
    bad_miss = copy.copy(dist_r2)
    bad_miss.model_param_group_index_map = {}
    with pytest.raises(ValueError, match="rank-owned trainable parameter\\(s\\) missing"):
        verify_optimizer_param_partition([m8], bad_miss, pre_shard_param_groups=pre_groups)

    # 4b. Wrong group_index (assign loop_2d param to a backbone group) -> MUST fail!
    bad_gidx = copy.copy(dist_r2)
    cur_g, cur_ord = dist_r2.model_param_group_index_map[owned_p]
    wrong_g = next(i for i, g in enumerate(dist_r2.param_groups) if i != cur_g)
    bad_gidx.model_param_group_index_map = {owned_p: (wrong_g, 0)}
    with pytest.raises(ValueError, match="group_index mismatch"):
        verify_optimizer_param_partition([m8], bad_gidx, pre_shard_param_groups=pre_groups)

    # 4c. Consistent corruption where BOTH index_map and opt_group_ranges move loop param to wrong group -> MUST fail!
    bad_both = copy.copy(dist_r2)
    bad_both.model_param_group_index_map = {owned_p: (wrong_g, 0)}
    new_ogr = [{**gr, "params": []} for gr in dist_r2.opt_group_ranges]
    new_ogr[wrong_g]["params"] = [owned_p]
    new_pg = [{**g, "params": []} for g in dist_r2.param_groups]
    new_pg[wrong_g]["params"] = [owned_p.detach().view(-1)]
    bad_both.opt_group_ranges = new_ogr
    bad_both.param_groups = new_pg
    bad_both.optimizer = SimpleNamespace(param_groups=new_pg)
    with pytest.raises(ValueError, match="mismatched post-shard group|invalid optimizer group metadata"):
        verify_optimizer_param_partition([m8], bad_both, pre_shard_param_groups=pre_groups)

    # 4d. Foreign param in index_map -> MUST fail!
    bad_foreign = copy.copy(dist_r2)
    bad_foreign.model_param_group_index_map = {**dist_r2.model_param_group_index_map, foreign_p: (0, 9)}
    with pytest.raises(ValueError, match="foreign"):
        verify_optimizer_param_partition([m8], bad_foreign, pre_shard_param_groups=pre_groups)

    # 4e. Unowned peer-rank param in index_map -> MUST fail!
    bad_unowned = copy.copy(dist_r2)
    bad_unowned.model_param_group_index_map = {**dist_r2.model_param_group_index_map, m8.backbone_w0: (0, 1)}
    with pytest.raises(ValueError, match="not owned by this rank"):
        verify_optimizer_param_partition([m8], bad_unowned, pre_shard_param_groups=pre_groups)

    # 4f. Duplicate param across two chained DistributedOptimizers -> MUST fail!
    dup_chained = SimpleNamespace(chained_optimizers=[dist_r2, dist_r2], param_groups=dist_r2.param_groups)
    with pytest.raises(ValueError, match="appears in multiple optimizer groups"):
        verify_optimizer_param_partition([m8], dup_chained, pre_shard_param_groups=pre_groups)

    # 4g. Empty gbuf_ranges (0 buckets) -> MUST fail!
    bad_empty_gbuf = copy.copy(dist_r2)
    bad_empty_gbuf.gbuf_ranges = []
    bad_empty_gbuf.model_param_gbuf_map = {}
    bad_empty_gbuf.model_param_group_index_map = {}
    with pytest.raises(ValueError, match="empty gbuf_ranges"):
        verify_optimizer_param_partition([m8], bad_empty_gbuf, pre_shard_param_groups=pre_groups)

    # 5) Real training entry point: setup_model_and_optimizer across ALL 8 DP ranks (including padding-only ranks!)
    import contextlib

    class _FakeBackend:
        def __init__(self):
            self.optimizer = "adam"
            self.lr = 1e-4
            self.min_lr = 1e-5
            self.weight_decay = 0.1
            self.use_distributed_optimizer = True
            self.use_gloo_process_groups = False
            self.optimizer_cpu_offload = False
            self.optimizer_offload_fraction = 0.0
            self.global_batch_size = 1
            self.train_iters = 100
            self.lr_decay_iters = 100
            self.lr_wsd_decay_iters = None
            self.lr_warmup_fraction = None
            self.lr_warmup_iters = 2
            self.lr_warmup_init = 0.0
            self.lr_decay_style = "cosine"
            self.start_weight_decay = 0.1
            self.end_weight_decay = 0.1
            self.weight_decay_incr_style = "constant"
            self.use_checkpoint_opt_param_scheduler = False
            self.override_opt_param_scheduler = False
            self.lr_wsd_decay_style = None
            self.moe_use_upcycling = False

        @contextlib.contextmanager
        def mutable(self):
            yield

    class _FakeTrainerArgs(SimpleNamespace):
        pass

    fake_args = _FakeTrainerArgs(
        backend=_FakeBackend(),
        debug_disable_optimizer=False,
        stream_optimizer_state_to_disk=False,
        custom_model_provider_path=None,
        qwen38_vit_lr_mult=1.0,
        qwen38_vit_wd_mult=1.0,
        qwen38_vision_load_from_scope=None,
        qwen38_vision_lazy="off",
        qwen38_vision_trainable="full",
        loop_prelude_layers=2,
        loop_max_iters=2,
        loop_2d_lr_mult=30.0,
        loop_1d_lr_mult=100.0,
        loop_warmup_steps=8,
        num_rollout=100,
        rollout_batch_size=1,
        n_samples_per_prompt=1,
        lora_rank=0,
    )

    monkeypatch.setattr(model_mod, "TrainerConfig", (model_mod.TrainerConfig, _FakeTrainerArgs))
    monkeypatch.setattr(model_mod, "is_multi_lora_enabled", lambda _a: False)
    monkeypatch.setattr(model_mod, "is_lora_enabled", lambda _a: False)
    monkeypatch.setattr(model_mod, "get_model_provider_func", lambda _a, _r: (lambda **_kw: None))
    monkeypatch.setattr(model_mod.grad_ready_check, "install", lambda _m: None)
    monkeypatch.setattr(model_mod.f8_guard, "install", lambda _m: None)
    monkeypatch.setattr(model_mod.ddp_trace, "install", lambda _m: None)
    monkeypatch.setattr(model_mod.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(model_mod.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(model_mod.mpu, "get_pipeline_model_parallel_rank", lambda: 0)

    for dp_rank in range(8):
        m_entry = _Dp8LoopModel(num_params=5)
        monkeypatch.setattr(model_mod, "get_model", lambda *_a, **_kw: [m_entry])

        def _fake_get_megatron_opt(config, model_chunks, use_gloo_process_groups=False, config_overrides=None):
            pgs = build_pre_shard_param_groups(model_chunks, config, config_overrides)
            dopt = _build_real_megatron_dist_opt_for_rank(
                model_chunks[0], pgs, dp_size=8, dp_rank=dp_rank, config=config, padded_bucket_numel=1024
            )
            return SimpleNamespace(chained_optimizers=[dopt], param_groups=dopt.param_groups)

        monkeypatch.setattr(model_mod, "get_megatron_optimizer", _fake_get_megatron_opt)
        _, opt_out, sched_out = model_mod.setup_model_and_optimizer(fake_args)
        assert opt_out is not None and sched_out is not None
        assert getattr(sched_out, "_loop_warmup_installed", False) is True
        # Verify 8-step ramp fires strictly on Loop groups even on padding-only ranks 5, 6, 7!
        sched_out.step(2)
        for g in opt_out.param_groups:
            if g.get("loop_group") == "2d":
                assert g["lr"] == pytest.approx(1e-4 * 30.0 * (2.0 / 8.0), rel=1e-12)
            elif g.get("loop_group") == "1d":
                assert g["lr"] == pytest.approx(1e-4 * 100.0 * (2.0 / 8.0), rel=1e-12)
            else:
                assert g["lr"] == pytest.approx(1e-4, rel=1e-12)

    # Corrupted sharded optimizer inside setup_model_and_optimizer MUST fail closed!
    m_bad = _Dp8LoopModel(num_params=8)
    monkeypatch.setattr(model_mod, "get_model", lambda *_a, **_kw: [m_bad])

    def _corrupted_get_megatron_opt(config, model_chunks, use_gloo_process_groups=False, config_overrides=None):
        pgs = build_pre_shard_param_groups(model_chunks, config, config_overrides)
        dopt = _build_real_megatron_dist_opt_for_rank(
            model_chunks[0], pgs, dp_size=8, dp_rank=2, config=config
        )
        dopt.model_param_group_index_map = {}  # drop owned param!
        return SimpleNamespace(chained_optimizers=[dopt], param_groups=dopt.param_groups)

    monkeypatch.setattr(model_mod, "get_megatron_optimizer", _corrupted_get_megatron_opt)
    with pytest.raises(ValueError, match="rank-owned trainable parameter\\(s\\) missing"):
        model_mod.setup_model_and_optimizer(fake_args)


def test_r3_p0_5_finite_pod_cgroup_unreadable_current_forces_sync_over_4tib_host(tmp_path, monkeypatch):
    """P0-5: host=4TiB + finite Pod cgroup limit + unreadable/missing memory.current MUST fail closed to sync save."""
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from miles.backends.megatron_utils import async_ckpt

    host_4tib_kib = 4 * 1024 * 1024 * 1024  # 4 TiB in KiB
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {host_4tib_kib} kB\nMemAvailable:   {host_4tib_kib} kB\n", encoding="utf-8")

    proc_cgroup = tmp_path / "cgroup"
    proc_cgroup.write_text(
        "0::/kubepods.slice/kubepods-burstable-podxyz.slice/cri-containerd-0.scope\n"
        "1:memory:/kubepods/burstable/podxyz/ctr0\n",
        encoding="utf-8",
    )

    cg_v2_root = tmp_path / "cg_v2"
    pod_v2_dir = cg_v2_root / "kubepods.slice" / "kubepods-burstable-podxyz.slice"
    ctr_v2_dir = pod_v2_dir / "cri-containerd-0.scope"
    ctr_v2_dir.mkdir(parents=True)
    # Finite Pod limit (200 GiB), but memory.current is MISSING!
    pod_limit = 200 * (1 << 30)
    (pod_v2_dir / "memory.max").write_text(f"{pod_limit}\n", encoding="utf-8")
    (ctr_v2_dir / "memory.max").write_text("max\n", encoding="utf-8")
    cg_v1_missing = tmp_path / "cg_v1_absent"

    orig_get_avail = async_ckpt.get_available_host_ram_bytes

    # 1) Missing memory.current with finite Pod memory.max -> MUST return None (NOT 4 TiB!)
    avail = orig_get_avail(
        proc_cgroup=proc_cgroup,
        cgroup_v2_root=cg_v2_root,
        cgroup_v1_memory_root=cg_v1_missing,
        meminfo=meminfo,
    )
    assert avail is None

    # 2) _should_fallback_to_sync with 1 TiB snapshot MUST vote sync fallback!
    monkeypatch.setattr(async_ckpt, "get_available_host_ram_bytes", lambda: avail)
    fb, reason = async_ckpt._should_fallback_to_sync([], node_snapshot_bytes=1 << 40, node_gpu_bytes=0)
    assert fb is True and "unknown_ram" in reason

    # 3) ThreadedAsyncCaller.schedule_async_call MUST choose sync_fallback (NOT async_thread)!
    called = []
    caller = async_ckpt.ThreadedAsyncCaller()
    req = AsyncRequest(lambda *a, **kw: called.append("sync"), (0, [], None), [])
    caller.schedule_async_call(req)
    assert caller.last_mode == "sync_fallback"
    assert called == ["sync"]

    # 4) Malformed / unreadable memory.current with finite memory.high -> MUST also return None!
    (pod_v2_dir / "memory.max").write_text("max\n", encoding="utf-8")
    (pod_v2_dir / "memory.high").write_text(f"{pod_limit}\n", encoding="utf-8")
    (pod_v2_dir / "memory.current").write_text("not_a_number\n", encoding="utf-8")
    assert (
        orig_get_avail(
            proc_cgroup=proc_cgroup,
            cgroup_v2_root=cg_v2_root,
            cgroup_v1_memory_root=cg_v1_missing,
            meminfo=meminfo,
        )
        is None
    )

    # 5) Readable memory.current leaving only 1 byte -> returns 1 byte -> sync fallback!
    (pod_v2_dir / "memory.current").write_text(f"{pod_limit - 1}\n", encoding="utf-8")
    avail_1b = orig_get_avail(
        proc_cgroup=proc_cgroup,
        cgroup_v2_root=cg_v2_root,
        cgroup_v1_memory_root=cg_v1_missing,
        meminfo=meminfo,
    )
    assert avail_1b == 1
    monkeypatch.setattr(async_ckpt, "get_available_host_ram_bytes", lambda: avail_1b)
    fb_1b, _ = async_ckpt._should_fallback_to_sync([], node_snapshot_bytes=1 << 40, node_gpu_bytes=0)
    assert fb_1b is True

    # 6) Control: unlimited cgroup (memory.max=max, no memory.high) -> observes 4 TiB host MemAvailable
    (pod_v2_dir / "memory.high").unlink()
    (pod_v2_dir / "memory.current").unlink()
    avail_4t = orig_get_avail(
        proc_cgroup=proc_cgroup,
        cgroup_v2_root=cg_v2_root,
        cgroup_v1_memory_root=cg_v1_missing,
        meminfo=meminfo,
    )
    assert avail_4t == host_4tib_kib * 1024

    # 7) OSError/PermissionError when reading an existing memory.current (works even as root!) -> MUST return None!
    (pod_v2_dir / "memory.max").write_text(f"{pod_limit}\n", encoding="utf-8")
    (pod_v2_dir / "memory.current").write_text("12345\n", encoding="utf-8")
    orig_read_text = Path.read_text

    def _raise_on_current(self, *a, **kw):
        if self == pod_v2_dir / "memory.current":
            raise PermissionError("simulated unreadable memory.current")
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", _raise_on_current)
    assert (
        orig_get_avail(
            proc_cgroup=proc_cgroup,
            cgroup_v2_root=cg_v2_root,
            cgroup_v1_memory_root=cg_v1_missing,
            meminfo=meminfo,
        )
        is None
    )
    monkeypatch.setattr(Path, "read_text", orig_read_text)

    # 8) Multi-rank dist.all_reduce(MAX) vote: peer rank with unreadable Pod memory.current forces ALL ranks to sync!
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")

    def _fake_all_gather_obj(out, obj):
        out[0] = (obj[0], 1 << 40, 0)
        out[1] = (obj[0], 1 << 40, 0)

    def _fake_all_reduce(tensor, op=None):
        # Peer rank 0 voted 1 (sync) due to finite Pod limit + unreadable memory.current; MAX turns rank 1's 0 into 1!
        tensor.fill_(1)

    monkeypatch.setattr(dist, "all_gather_object", _fake_all_gather_obj)
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)
    monkeypatch.setattr(async_ckpt, "get_available_host_ram_bytes", lambda: host_4tib_kib * 1024)
    called_peer = []
    caller_peer = async_ckpt.ThreadedAsyncCaller()
    req_peer = AsyncRequest(lambda *a, **kw: called_peer.append("sync_peer"), (1, [], None), [])
    caller_peer.schedule_async_call(req_peer)
    assert caller_peer.last_mode == "sync_fallback"
    assert called_peer == ["sync_peer"]

    # 9) Cgroup v1: finite memory.limit_in_bytes + missing memory.usage_in_bytes -> MUST return None!
    cg_v1_root = tmp_path / "cg_v1"
    pod_v1_dir = cg_v1_root / "kubepods" / "burstable" / "podxyz"
    (pod_v1_dir / "ctr0").mkdir(parents=True)
    (pod_v1_dir / "memory.limit_in_bytes").write_text(f"{pod_limit}\n", encoding="utf-8")
    assert (
        orig_get_avail(
            proc_cgroup=proc_cgroup,
            cgroup_v2_root=tmp_path / "cg_v2_absent",
            cgroup_v1_memory_root=cg_v1_root,
            meminfo=meminfo,
        )
        is None
    )


# ---------------------------------------------------------------------------
# SMOKEFIX: Reentrant checkpoint immunity to 512E MoE routing shape jitter (190853 vs 190846)
# ---------------------------------------------------------------------------


class _JitterMoELayer(nn.Module):
    """Simulates a 512E MoE layer whose internal routed token count jitters between forward ([100, D]) and recompute ([97, D])."""

    def __init__(self, wide_dim: int, expert_dim: int = 16):
        super().__init__()
        self.proj_in = nn.Linear(wide_dim, expert_dim, bias=False)
        self.expert_fc1 = nn.Linear(expert_dim, expert_dim, bias=False)
        self.expert_fc2 = nn.Linear(expert_dim, wide_dim, bias=False)
        self.call_count = 0
        self.seen_in_recompute: list[tuple[bool, int, int]] = []

    def forward(self, hidden_states, context=None, **kwargs):
        self.call_count += 1
        # Forward sees 100 routed tokens; recompute sees 97 routed tokens (mirrors 190853 vs 190846 on 32xB300!).
        n_routed = 97 if _LOOP_CTX.in_recompute else 100
        self.seen_in_recompute.append((bool(_LOOP_CTX.in_recompute), int(_LOOP_CTX.visit), n_routed))

        # Project hidden_states -> [S, B, expert_dim], gather dynamic n_routed tokens through expert MLP, scatter back.
        flat = self.proj_in(hidden_states).reshape(-1, self.expert_fc1.in_features)
        idx = torch.arange(n_routed, device=flat.device) % flat.shape[0]
        routed = flat.index_select(0, idx)  # saved tensor shape: [100, 16] in fwd vs [97, 16] in recompute!
        expert_out = torch.nn.functional.silu(self.expert_fc1(routed))
        # Aggregate back into [S, B, wide_dim] cleanly with autograd flowing through expert_fc1/expert_fc2/proj_in.
        agg = expert_out.mean(dim=0, keepdim=True)
        delta = self.expert_fc2(agg).view(1, 1, -1)
        return hidden_states + 0.05 * delta, context


def test_smokefix_reentrant_checkpoint_immune_to_moe_routing_shape_jitter_and_cuda_dispatch(tmp_path, monkeypatch):
    """SMOKEFIX: fixed_segment reentrant checkpoint survives MoE routed-token shape jitter ([100, 16] vs [97, 16])."""
    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    from miles_plugins.models.qwen3_8_next import loop_decoder as ld

    # 1) Positive reproduction of the exact bug under use_reentrant=False: MUST raise CheckpointError!
    jitter_probe = _JitterMoELayer(wide_dim=32, expert_dim=16)
    x_probe = torch.randn(8, 1, 32, requires_grad=True)
    step_flag = {"recomp": False}

    def _probe_fn(hs):
        in_rec = step_flag["recomp"]
        step_flag["recomp"] = True
        with loop_ctx_scope(active=True, in_recompute=in_rec, visit=1):
            out, _ = jitter_probe(hs)
            return out

    y_probe = torch.utils.checkpoint.checkpoint(_probe_fn, x_probe, use_reentrant=False)
    with pytest.raises(torch.utils.checkpoint.CheckpointError, match="different metadata"):
        y_probe.pow(2).mean().backward()

    # 2) Same dynamic-shape MoE layer inside Loop fixed_segment (reentrant) MUST pass for T=2 and T=3
    #    at BOTH Step 0 (exit_gamma == 0, exact analytical dL/dgamma + synchronous Core recompute) and Step 1 (gamma != 0)!
    for num_iters in (2, 3):
        torch.manual_seed(404 + num_iters)
        model = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
        # Replace Core layer 3 with dynamic-routing _JitterMoELayer.
        jitter_layer = _JitterMoELayer(wide_dim=32, expert_dim=16)
        model.decoder.layers[3] = jitter_layer
        ctrl = install_loop_decoder(model, _loop_args(num_iters=num_iters, max_iters=num_iters))
        assert ctrl is not None

        # Also hook an IndexerRecallMonitor call on layer 3 to prove in_recompute=True prevents double-counting!
        from miles_plugins.models.qwen3_8_next.ops import indexer_monitor

        monkeypatch.setattr(indexer_monitor, "BUCKETS", ((8, 1 << 62, "all"),))
        mon = IndexerRecallMonitor(every=1, out_dir=str(tmp_path / f"mon_t{num_iters}"), rows=4)
        q_t = torch.randn(32, 4, 8)
        k_t = torch.randn(32, 2, 8)
        blk_t = torch.full((32, 4), -1, dtype=torch.int32)
        blk_t[:, 0] = 0
        cu_t = torch.tensor([0, 32], dtype=torch.int32)
        orig_jitter_fwd = jitter_layer.forward
        mon_recorded = []

        def _wrapped_jitter_fwd(hidden_states, context=None, _orig=orig_jitter_fwd, _mon=mon, _rec=mon_recorded, **kw):
            r = _mon.maybe_record(3, q_t, k_t, blk_t, cu_t, 4, 8**-0.5, 2)
            if r is not None:
                _rec.append((r["visit"], r["call"]))
            return _orig(hidden_states, context=context, **kw)

        jitter_layer.forward = _wrapped_jitter_fwd

        # Step 0: exit_gamma == 0 -> NO CheckpointError, Core STILL recomputes synchronously, dL/dgamma is finite & non-zero!
        x = torch.randn(8, 1, 32)
        target = torch.randn(8, 1, 16)
        ctrl.reset_diagnostics()
        out0 = model(x)
        ((out0 - target).pow(2).mean()).backward()

        for v in range(num_iters):
            assert ctrl.physical_forward_calls[(3, v)] == 1
            assert ctrl.recompute_forward_calls.get((3, v), 0) >= 1
        # Monitor MUST have recorded EXACTLY 1 call per visit (0..num_iters-1), zero recompute duplicates!
        assert sorted(mon_recorded) == [(v, 0) for v in range(num_iters)]
        # Verify forward saw n_routed=100 while recompute saw n_routed=97 (no CheckpointError!).
        assert any((not rec) and n == 100 for rec, _v, n in jitter_layer.seen_in_recompute)
        assert any(rec and n == 97 for rec, _v, n in jitter_layer.seen_in_recompute)

        for v in range(1, num_iters):
            g_param = model.decoder.loop_adapter.exit_gamma[str(v)]
            assert g_param.grad is not None and torch.isfinite(g_param.grad).all()
            assert g_param.grad.abs().max().item() > 0.0

        # Step 1: non-zero exit_gamma -> NO CheckpointError, all adapter & jitter expert grads finite & non-zero!
        with torch.no_grad():
            for v in range(1, num_iters):
                model.decoder.loop_adapter.exit_gamma[str(v)].fill_(0.25)
        model.zero_grad(set_to_none=True)
        out1 = model(x)
        ((out1 - target).pow(2).mean()).backward()
        for name, p in model.decoder.loop_adapter.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().max().item() > 0.0, name
        for name, p in jitter_layer.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name

    # 3) Verify startup succeeds even if torch.utils.checkpoint.checkpoint lacks early_stop (no longer needed for reentrant),
    #    while TP > 1 with missing TP RNG tracker STILL fails closed!
    real_ckpt = torch.utils.checkpoint.checkpoint

    def _no_early_stop_ckpt(fn, *args, use_reentrant=True, preserve_rng_state=True):
        return real_ckpt(fn, *args, use_reentrant=use_reentrant, preserve_rng_state=preserve_rng_state)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", _no_early_stop_ckpt)
    monkeypatch.delattr(torch.utils.checkpoint, "set_checkpoint_early_stop", raising=False)
    m_ok = _TinyModel(num_layers=8, wide_dim=32, recompute_granularity="full")
    ctrl_ok = install_loop_decoder(m_ok, _loop_args(num_iters=2, max_iters=2))
    assert ctrl_ok is not None
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", real_ckpt)

    # 4) Verify CUDA path dispatches to Megatron native tensor_parallel.checkpoint(fn, distribute_saved_activations=False, *args)
    dispatched = []

    def _fake_tp_ckpt(fn, distribute_saved_activations, *args):
        dispatched.append((distribute_saved_activations, len(args)))
        return real_ckpt(fn, *args, use_reentrant=True, preserve_rng_state=True)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    monkeypatch.setattr(ld, "_get_megatron_tp_checkpoint", lambda: _fake_tp_ckpt)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    fake_t = torch.randn(4, 8).as_subclass(_FakeCudaTensor).requires_grad_(True)
    plan = ld.build_microbatch_loop_plan(ctrl_ok.loop_config, recompute_mode="fixed_segment", inner_checkpoint=True)
    seg = plan.segments[2]
    out_cuda = ld._reentrant_checkpoint_call(lambda t: t * 3.0, fake_t, seg=seg, plan=plan, tp_size=1, is_inner=False)
    out_cuda.sum().backward()
    assert dispatched == [(False, 1)]
    assert fake_t.grad is not None and torch.allclose(fake_t.grad, torch.full((4, 8), 3.0))


def test_smokefix_r2_nested_reentrant_ple_batch_isolation_and_non_loop_fifo(monkeypatch):
    """SMOKEFIX-R2: real Megatron CheckpointFunction nested recompute uses _scoped_ple_batch (FIFO stays empty); non-Loop preserves FIFO."""
    import contextlib
    from megatron.core.tensor_parallel import random as tp_random
    from miles_plugins.models.qwen3_8_next.hyper_connection import Qwen38NextPLEHyperConnection
    from miles_plugins.models.qwen3_8_next.ops import ple as ple_mod

    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    # Drive REAL Megatron CheckpointFunction (real _set_checkpointing / is_checkpointing) on CPU.
    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: ())
    monkeypatch.setattr(tp_random, "_set_all_rng_states", lambda *a: None)
    monkeypatch.setattr(tp_random, "_fork_rng", contextlib.nullcontext)
    monkeypatch.setattr(
        torch.utils.checkpoint,
        "checkpoint",
        lambda fn, *args, **kw: tp_random.checkpoint(fn, False, *args),
    )

    ple_hc = Qwen38NextPLEHyperConnection.__new__(Qwen38NextPLEHyperConnection)

    torch.manual_seed(512)
    model = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
    ctrl = install_loop_decoder(model, _loop_args(num_iters=2, max_iters=2))
    assert ctrl is not None

    # Instrument Prelude layer 1 to invoke the REAL Qwen38NextPLEHyperConnection._resolve_ple_batch.
    orig_l1 = model.decoder.layers[1].forward
    l1_events: list[tuple[bool, bool, bool, int, Any]] = []

    def _ple_l1_forward(hidden_states, context=None, **kwargs):
        resolved = ple_hc._resolve_ple_batch()
        assert resolved is not None, "PLE batch must never be None inside Loop Prelude L1"
        ngram_ids, _cu = resolved
        assert ngram_ids.shape[0] == hidden_states.shape[0], (
            f"PLE batch seq mismatch: ngram_ids={tuple(ngram_ids.shape)} vs hidden_states={tuple(hidden_states.shape)}"
        )
        l1_events.append(
            (
                bool(tp_random.is_checkpointing()),
                bool(torch.is_grad_enabled()),
                bool(_LOOP_CTX.in_recompute),
                int(hidden_states.shape[0]),
                resolved,
            )
        )
        # Ensure PLE FIFO is NEVER populated while _LOOP_CTX.active!
        assert getattr(ple_hc, "_ple_recompute_fifo", []) == []
        return orig_l1(hidden_states, context=context, **kwargs)

    model.decoder.layers[1].forward = _ple_l1_forward

    # (a) Consecutive variable-length microbatches (5, 9, 7): all forwards first, clear side channel, then backwards!
    var_batches = []
    var_outs = []
    for tag, seq_len in ((101, 5), (102, 9), (103, 7)):
        b_obj = (torch.full((seq_len, 1, 2), tag, dtype=torch.int64), torch.tensor([0, seq_len], dtype=torch.int32))
        var_batches.append((seq_len, b_obj))
        ple_mod._state.batch = b_obj
        out = model(torch.randn(seq_len, 1, 32))
        var_outs.append(out)
    # Overwrite side channel with None before ANY backward runs (simulating 1F1B / cleared side channel).
    ple_mod._state.batch = None

    for (seq_len, b_obj), out in zip(var_batches, var_outs):
        before_idx = len(l1_events)
        out.pow(2).mean().backward()
        bwd_events = l1_events[before_idx:]
        # Nested double reentrant checkpointing triggers BOTH inner no_grad AND inner grad recompute calls!
        assert any((is_ckpt and not grad_en and in_rec) for is_ckpt, grad_en, in_rec, _s, _b in bwd_events)
        assert any((is_ckpt and grad_en and in_rec) for is_ckpt, grad_en, in_rec, _s, _b in bwd_events)
        for _is_ckpt, _grad_en, in_rec, seen_seq, seen_b in bwd_events:
            assert in_rec is True
            assert seen_seq == seq_len
            assert seen_b is b_obj
    assert getattr(ple_hc, "_ple_recompute_fifo", []) == []

    # (b) Consecutive SAME-LENGTH microbatches with DISTINCT n-gram IDs (must never silently reuse previous batch!)
    l1_events.clear()
    same_len = 8
    b_first = (torch.full((same_len, 1, 2), 1111, dtype=torch.int64), torch.tensor([0, same_len], dtype=torch.int32))
    b_second = (torch.full((same_len, 1, 2), 2222, dtype=torch.int64), torch.tensor([0, same_len], dtype=torch.int32))

    ple_mod._state.batch = b_first
    out_first = model(torch.randn(same_len, 1, 32))
    ple_mod._state.batch = b_second
    out_second = model(torch.randn(same_len, 1, 32))
    # Leave side channel pointing to b_second while running b_first backward!
    b1_start = len(l1_events)
    out_first.pow(2).mean().backward()
    b1_events = l1_events[b1_start:]
    assert len(b1_events) >= 2
    assert all(seen_b is b_first and int(seen_b[0][0, 0, 0].item()) == 1111 for *_r, seen_b in b1_events)

    ple_mod._state.batch = None
    b2_start = len(l1_events)
    out_second.pow(2).mean().backward()
    b2_events = l1_events[b2_start:]
    assert len(b2_events) >= 2
    assert all(seen_b is b_second and int(seen_b[0][0, 0, 0].item()) == 2222 for *_r, seen_b in b2_events)
    assert getattr(ple_hc, "_ple_recompute_fifo", []) == []

    # (c) Non-Loop (_LOOP_CTX.active == False): original FIFO enqueue on checkpointed forward and FIFO pop on backward!
    assert _LOOP_CTX.active is False
    ple_hc_nonloop = Qwen38NextPLEHyperConnection.__new__(Qwen38NextPLEHyperConnection)
    nonloop_seen: list[tuple[bool, Any]] = []
    w = nn.Parameter(torch.ones(4, 4))

    def _nonloop_layer(hs):
        b = ple_hc_nonloop._resolve_ple_batch()
        nonloop_seen.append((bool(torch.is_grad_enabled()), b))
        return hs @ w

    b_nl_0 = (torch.full((5, 1, 2), 10, dtype=torch.int64), torch.tensor([0, 5], dtype=torch.int32))
    b_nl_1 = (torch.full((9, 1, 2), 20, dtype=torch.int64), torch.tensor([0, 9], dtype=torch.int32))

    ple_mod._state.batch = b_nl_0
    o0 = tp_random.checkpoint(_nonloop_layer, False, torch.randn(5, 4, requires_grad=True))
    ple_mod._state.batch = b_nl_1
    o1 = tp_random.checkpoint(_nonloop_layer, False, torch.randn(9, 4, requires_grad=True))
    assert ple_hc_nonloop._ple_recompute_fifo == [b_nl_0, b_nl_1]

    # Clear side channel; backward pops strictly in FIFO order [b_nl_0, b_nl_1].
    ple_mod._state.batch = None
    o0.sum().backward()
    assert nonloop_seen[-1] == (True, b_nl_0)
    assert ple_hc_nonloop._ple_recompute_fifo == [b_nl_1]
    o1.sum().backward()
    assert nonloop_seen[-1] == (True, b_nl_1)
    assert ple_hc_nonloop._ple_recompute_fifo == []


def test_t1_bypass_fix_ple_fifo_delayed_recompute_and_t2_unchanged(monkeypatch):
    """T1-BYPASS-FIX: T=1 bypass_t1 keeps _LOOP_CTX.active=False so native CheckpointFunction PLE FIFO enqueues/pops cleanly; T=2 stays FIFO-free."""
    import contextlib
    from megatron.core.tensor_parallel import random as tp_random
    from miles_plugins.models.qwen3_8_next.hyper_connection import Qwen38NextPLEHyperConnection
    from miles_plugins.models.qwen3_8_next.ops import ple as ple_mod

    monkeypatch.delenv(FORBIDDEN_INDEXER_CACHE_ENV, raising=False)
    monkeypatch.setenv(RECOMPUTE_MODE_ENV, "fixed_segment")

    # Drive REAL Megatron CheckpointFunction (real _set_checkpointing / is_checkpointing) on CPU.
    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: ())
    monkeypatch.setattr(tp_random, "_set_all_rng_states", lambda *a: None)
    monkeypatch.setattr(tp_random, "_fork_rng", contextlib.nullcontext)
    monkeypatch.setattr(
        torch.utils.checkpoint,
        "checkpoint",
        lambda fn, *args, **kw: tp_random.checkpoint(fn, False, *args),
    )

    # --- Part A: T=1 LoopDecoderController(num_iters=1) bypassing to native Megatron CheckpointFunction ---
    torch.manual_seed(601)
    m_t1 = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
    ple_hc_t1 = Qwen38NextPLEHyperConnection.__new__(Qwen38NextPLEHyperConnection)
    orig_t1_l1 = m_t1.decoder.layers[1].forward
    t1_seen: list[tuple[bool, bool, bool, Any]] = []

    def _t1_l1_forward(hidden_states, context=None, **kwargs):
        resolved = ple_hc_t1._resolve_ple_batch()
        t1_seen.append(
            (
                bool(_LOOP_CTX.active),
                bool(tp_random.is_checkpointing()),
                bool(torch.is_grad_enabled()),
                resolved,
            )
        )
        return orig_t1_l1(hidden_states, context=context, **kwargs)

    m_t1.decoder.layers[1].forward = _t1_l1_forward

    # Wire native Megatron CheckpointFunction inside original _checkpointed_forward (simulating real TransformerBlock).
    def _native_t1_ckpt_fwd(hidden_states, attention_mask=None, context=None, **kwargs):
        h = hidden_states
        for layer in m_t1.decoder.layers:
            def _run_l(inp, _layer=layer):
                out_h, _ = _layer(inp, context=None)
                return out_h

            h = tp_random.checkpoint(_run_l, False, h)
        return h

    m_t1.decoder._checkpointed_forward = _native_t1_ckpt_fwd
    m_t1.decoder.forward = lambda hidden_states, attention_mask=None, context=None, **kwargs: (
        m_t1.decoder._checkpointed_forward(hidden_states, attention_mask, context, None, None, None, None)
    )

    ctrl_t1 = install_loop_decoder(m_t1, _loop_args(num_iters=1, max_iters=1))
    assert ctrl_t1 is not None

    b_t1_0 = (torch.full((6, 1, 2), 701, dtype=torch.int64), torch.tensor([0, 6], dtype=torch.int32))
    b_t1_1 = (torch.full((10, 1, 2), 702, dtype=torch.int64), torch.tensor([0, 10], dtype=torch.int32))

    # Forward both microbatches (T=1 bypass -> _LOOP_CTX.active=False -> real PLE FIFO enqueues [b_t1_0, b_t1_1])!
    ple_mod._state.batch = b_t1_0
    out_t1_0 = m_t1(torch.randn(6, 1, 32, requires_grad=True))
    ple_mod._state.batch = b_t1_1
    out_t1_1 = m_t1(torch.randn(10, 1, 32, requires_grad=True))
    assert ple_hc_t1._ple_recompute_fifo == [b_t1_0, b_t1_1]
    assert all((not act) and is_ckpt and (not grad_en) for act, is_ckpt, grad_en, _b in t1_seen)

    # Clear side channel, then run delayed backward: FIFO pops b_t1_0 then b_t1_1 with ZERO RuntimeError!
    ple_mod._state.batch = None
    bwd0_start = len(t1_seen)
    out_t1_0.pow(2).mean().backward()
    assert t1_seen[bwd0_start:] == [(False, True, True, b_t1_0)]
    assert ple_hc_t1._ple_recompute_fifo == [b_t1_1]

    bwd1_start = len(t1_seen)
    out_t1_1.pow(2).mean().backward()
    assert t1_seen[bwd1_start:] == [(False, True, True, b_t1_1)]
    assert ple_hc_t1._ple_recompute_fifo == []

    # --- Part B: T=2 stays unaffected (_LOOP_CTX.active=True, _scoped_ple_batch restores exact batch, FIFO stays empty) ---
    torch.manual_seed(602)
    m_t2 = _TinyModel(num_layers=8, wide_dim=32, dtype=torch.float32, recompute_granularity="full")
    ple_hc_t2 = Qwen38NextPLEHyperConnection.__new__(Qwen38NextPLEHyperConnection)
    orig_t2_l1 = m_t2.decoder.layers[1].forward
    t2_seen: list[tuple[bool, bool, Any]] = []

    def _t2_l1_forward(hidden_states, context=None, **kwargs):
        resolved = ple_hc_t2._resolve_ple_batch()
        t2_seen.append((bool(_LOOP_CTX.active), bool(_LOOP_CTX.in_recompute), resolved))
        assert getattr(ple_hc_t2, "_ple_recompute_fifo", []) == []
        return orig_t2_l1(hidden_states, context=context, **kwargs)

    m_t2.decoder.layers[1].forward = _t2_l1_forward
    ctrl_t2 = install_loop_decoder(m_t2, _loop_args(num_iters=2, max_iters=2))
    assert ctrl_t2 is not None

    b_t2 = (torch.full((7, 1, 2), 801, dtype=torch.int64), torch.tensor([0, 7], dtype=torch.int32))
    ple_mod._state.batch = b_t2
    out_t2 = m_t2(torch.randn(7, 1, 32))
    ple_mod._state.batch = None
    out_t2.pow(2).mean().backward()
    assert any((act and (not rec) and b is b_t2) for act, rec, b in t2_seen)
    assert any((act and rec and b is b_t2) for act, rec, b in t2_seen)
    assert getattr(ple_hc_t2, "_ple_recompute_fifo", []) == []
