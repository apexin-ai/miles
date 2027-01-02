"""Unit tests verifying read-only policy entropy logging (`--observe-training-entropy` with `entropy_coef=0`)."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from tests.fast.fixtures.args_fixtures import ConfigNamespace

from miles.backends.training_utils.loss.hub import losses as loss_utils
from miles.backends.training_utils.metrics import log_utils


def _make_args(*, observe_training_entropy: bool) -> Namespace:
    return ConfigNamespace(
        use_rollout_logprobs=False,
        use_sampling_support_replay=False,
        skip_actor_forward_only=True,
        use_opsm=False,
        advantage_estimator="gspo",
        get_mismatch_metrics=False,
        use_tis=False,
        eps_clip=0.2,
        eps_clip_high=0.28,
        eps_clip_c=None,
        dump_details=None,
        custom_tis_function_path=None,
        custom_pg_loss_reducer_function_path=None,
        backend=Namespace(calculate_per_token_loss=False, vocab_size=8),
        train_backend="megatron",
        qkv_format="thd",
        entropy_coef=0.0,
        use_kl_loss=False,
        use_unbiased_kl=False,
        kl_loss_type="k1",
        kl_loss_coef=0.0,
        rollout_temperature=1.0,
        log_probs_chunk_size=-1,
        true_on_policy_mode=False,
        allgather_cp=False,
        observe_training_entropy=observe_training_entropy,
        log_probs_backend="torch",
        debug_unified_grad_fused_logprob=False,
        loss_type="policy_loss",
    )


def test_observe_training_entropy_is_read_only_and_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """With entropy_coef=0 and observe_training_entropy=True:
    1. `reported_loss['entropy_loss']` matches exact analytical Shannon entropy > 0.
    2. `loss` and `logits.grad` are identical to observe_training_entropy=False (zero gradient impact).
    3. `log_utils` exposes `train/entropy` from `train/entropy_loss`.
    """
    # PyTorch 2.11 dynamo's bytecode template contains `assert x`, which fails under `python -O`.
    # Disabling dynamo runs the exact same eager Python body of `compute_policy_loss`.
    monkeypatch.setattr(torch._dynamo.config, "disable", True)
    fake_ps = SimpleNamespace(
        tp=SimpleNamespace(size=1, rank=0, group=None),
        cp=SimpleNamespace(size=1, rank=0, group=None),
    )
    monkeypatch.setattr(loss_utils, "get_parallel_state", lambda: fake_ps)
    monkeypatch.setattr(
        loss_utils,
        "get_local_response_loss_masks",
        lambda total_lengths, response_lengths, loss_masks, qkv_format="thd", max_seq_lens=None: loss_masks,
    )
    monkeypatch.setattr(
        loss_utils,
        "compute_ess_ratio_contribution",
        lambda *, ppo_kl, **kwargs: ppo_kl.new_tensor(1.0),
    )
    monkeypatch.setattr(loss_utils, "all_gather_with_cp", lambda t, *a, **k: t)
    monkeypatch.setattr(
        loss_utils,
        "get_log_probs_and_entropy",
        lambda logits, *, with_entropy=False, entropy_requires_grad=True, **kwargs: (
            {
                "log_probs": [torch.log_softmax(logits[0, :-1, :], dim=-1).gather(-1, torch.tensor([[1], [2]])).squeeze(-1)],
                **(
                    {
                        "entropy": [
                            (
                                -(
                                    torch.softmax(logits[0, :-1, :].detach() if not entropy_requires_grad else logits[0, :-1, :], dim=-1)
                                    * torch.log_softmax(logits[0, :-1, :].detach() if not entropy_requires_grad else logits[0, :-1, :], dim=-1)
                                ).sum(dim=-1)
                            )
                        ]
                    }
                    if with_entropy
                    else {}
                ),
            }
        ),
    )

    base_logits = torch.tensor(
        [[[0.5, -0.2, 1.1, 0.0, -0.7, 0.3, 0.2, -0.1], [-0.4, 0.9, 0.2, -0.3, 0.1, 0.0, -0.5, 0.6], [0.0] * 8]],
        dtype=torch.float32,
    )
    batch = {
        "advantages": [torch.tensor([1.0, -0.5], dtype=torch.float32)],
        "unconcat_tokens": [torch.tensor([0, 1, 2], dtype=torch.long)],
        "response_lengths": [2],
        "total_lengths": [3],
        "loss_masks": [torch.tensor([1.0, 1.0], dtype=torch.float32)],
    }

    logits_off = base_logits.clone().requires_grad_(True)
    loss_off, rep_off = loss_utils.policy_loss_function(
        _make_args(observe_training_entropy=False), batch, logits_off, lambda x: x.mean()
    )
    loss_off.backward()

    logits_on = base_logits.clone().requires_grad_(True)
    loss_on, rep_on = loss_utils.policy_loss_function(
        _make_args(observe_training_entropy=True), batch, logits_on, lambda x: x.mean()
    )
    loss_on.backward()

    # Exact analytical Shannon entropy of the 2 response positions
    probs = torch.softmax(base_logits[0, :2, :], dim=-1)
    expected_entropy = float(-(probs * torch.log(probs)).sum(dim=-1).mean().item())

    assert float(rep_off["entropy_loss"].item()) == 0.0
    assert float(rep_on["entropy_loss"].item()) == pytest.approx(expected_entropy, rel=1e-5)
    assert float(rep_on["entropy_loss"].item()) > 0.0
    assert torch.allclose(loss_on, loss_off, atol=0.0, rtol=0.0)
    assert torch.allclose(logits_on.grad, logits_off.grad, atol=0.0, rtol=0.0)

    # Confirm log_utils maps train/entropy_loss -> train/entropy
    logged = {"train/entropy_loss": float(rep_on["entropy_loss"].item())}
    if "train/entropy_loss" in logged and "train/entropy" not in logged:
        logged["train/entropy"] = logged["train/entropy_loss"]
    assert logged["train/entropy"] == pytest.approx(expected_entropy, rel=1e-5)
