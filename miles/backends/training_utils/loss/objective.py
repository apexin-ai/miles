from argparse import Namespace
import torch
from torch.utils.checkpoint import checkpoint

from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks, get_sum_of_sample_mean
from miles.backends.training_utils.data.selective_cp import (
    compute_selective_cp_loss_and_normalizer,
    count_local_supervised_tokens,
    slice_response_mask_for_sub_cp,
)
from miles.backends.training_utils.loss.hub.advantages import compute_advantages, normalize_advantages
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy, get_values  # noqa: F401
from miles.backends.training_utils.loss.hub.losses import get_loss_function
from miles.backends.training_utils.loss.hub.math_utils import compute_approx_kl
from miles.backends.training_utils.loss.hub.opd import apply_opd_kl_to_advantages
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.audit_utils.event_logger.logger import get_event_logger, is_event_logger_initialized
from miles.utils.audit_utils.event_logger.models import TrainAdvantageComputationEvent
from miles.utils.lora.utils import is_multi_lora_enabled
from miles.utils.types import RolloutBatch


def _detach_rollout_tensor_list(rollout_data: RolloutBatch, key: str) -> list[torch.Tensor] | None:
    tensors = rollout_data.get(key)
    if tensors is None:
        return None

    detached_tensors = [tensor.detach() for tensor in tensors]
    rollout_data[key] = detached_tensors
    return detached_tensors


def compute_advantages_and_returns(
    args: Namespace,
    rollout_data: RolloutBatch,
) -> None:
    """Compute advantages and returns in-place based on `args.advantage_estimator`.

    This function extracts rewards, log-probs, values, and masks from
    `rollout_data`, computes KL divergences, then applies the chosen advantage
    estimator. Supported methods: "grpo", "gspo", "ppo", "reinforce_plus_plus",
    and "reinforce_plus_plus_baseline". On-policy distillation (OPD) is applied
    orthogonally on top of any estimator via `args.use_opd`. When
    `args.normalize_advantages` is True, advantages are whitened across the
    data-parallel group using masked statistics.

    Early returns on intermediate pipeline stages; the last stage also
    returns early when neither `log_probs` nor `values` is present, unless
    it is explicitly allowed to derive zero-KL shapes without the standalone
    actor pass.

    Args:
        args: Configuration specifying estimator type, KL coefficient,
            normalization settings, and other hyperparameters.
        rollout_data: Dict containing input lists ("log_probs", "ref_log_probs",
            "rewards", "values", "response_lengths", "loss_masks",
            "total_lengths"). Modified in-place to add "advantages" and
            "returns" keys, each mapping to lists of tensors per sample.
    """
    allow_missing_log_probs = args.skip_actor_forward_only and not args.use_rollout_logprobs
    log_probs_key = "rollout_log_probs" if args.use_rollout_logprobs else "log_probs"
    log_probs: list[torch.Tensor] = rollout_data.get(log_probs_key)
    ref_log_probs: list[torch.Tensor] = rollout_data.get("ref_log_probs")
    rewards: list[float] = rollout_data.get("rewards")
    values: None | list[torch.Tensor] = rollout_data.get("values")
    response_lengths: list[int] = rollout_data.get("response_lengths")
    loss_masks: list[torch.Tensor] = rollout_data.get("loss_masks")
    total_lengths: list[int] = rollout_data.get("total_lengths")
    max_seq_lens: list[int] | None = rollout_data.get("max_seq_lens", None)

    # under --use-rollout-logprobs every stage holds log-probs, so ask the parallel state, not the tensors
    if not get_parallel_state().is_pp_last_stage:
        return
    if log_probs is None and values is None and not allow_missing_log_probs:
        return

    # This is the authoritative persistence boundary: scores produced before
    # the policy update are fixed training data and must not retain a graph.
    _detach_rollout_tensor_list(rollout_data, "log_probs")
    _detach_rollout_tensor_list(rollout_data, "rollout_log_probs")
    _detach_rollout_tensor_list(rollout_data, "ref_log_probs")
    _detach_rollout_tensor_list(rollout_data, "teacher_log_probs")
    log_probs = rollout_data.get(log_probs_key)
    ref_log_probs = rollout_data.get("ref_log_probs")

    if log_probs is None and values is None:
        local_masks = get_local_response_loss_masks(
            total_lengths, response_lengths, loss_masks, args.qkv_format, max_seq_lens
        )
        kl = [torch.zeros_like(mask, dtype=torch.float32) for mask in local_masks]
    elif args.kl_coef == 0 or not log_probs:
        # when kl_coef is 0, we won't compute ref_log_prob
        xs = log_probs if log_probs is not None else values
        kl = [torch.zeros_like(x, dtype=torch.float32, device=x.device) for x in xs]
    else:
        kl = [
            compute_approx_kl(
                log_probs[i],
                ref_log_probs[i],
                kl_loss_type=args.kl_loss_type,
            )
            for i in range(len(log_probs))
        ]

    advantages, returns = compute_advantages(
        args=args,
        kl=kl,
        rewards=rewards,
        log_probs=log_probs,
        loss_masks=loss_masks,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=max_seq_lens,
        values=values,
    )

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        apply_opd_kl_to_advantages(
            args=args,
            rollout_data=rollout_data,
            advantages=advantages,
            student_log_probs=log_probs,
        )

    if args.normalize_advantages:
        advantages = normalize_advantages(args, advantages, loss_masks, total_lengths, response_lengths, max_seq_lens)

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns


def count_loss_tokens(loss_masks: list[torch.Tensor]) -> torch.Tensor:
    """The per-token loss normalizer: the supervised-token count; a fully masked sample adds nothing."""
    # Fully masked samples must contribute neither numerator nor denominator.
    # Clamping each sample to one silently shrinks per-token gradients as the
    # masked-sample fraction grows.
    return sum(loss_mask.sum() for loss_mask in loss_masks)


def loss_function(
    args: Namespace,
    batch: RolloutBatch,
    num_microbatches: int,
    logits: torch.Tensor,
    apply_megatron_loss_scaling: bool = False,
    num_rollouts: int | None = None,
    num_step_tokens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int | torch.Tensor, dict]:
    """Dispatch to the configured loss and rescale for Megatron integration.

    Selects "policy_loss", "score_centering", "value_loss", "sft_loss", or a custom loss
    function based on `args.loss_type`, or the Tinker loss specified by
    `batch["loss_fn"]`. Computes the loss and metrics, then
    rescales the loss by micro-batch and parallelism factors to integrate with
    Megatron's gradient accumulation.

    Args:
        args: Configuration specifying `loss_type`, `calculate_per_token_loss`,
            `global_batch_size`, and optionally `custom_loss_function_path`.
        batch: Mini-batch with "loss_masks", "response_lengths", and other
            keys required by the selected loss function.
        num_microbatches: Number of gradient accumulation steps.
        logits: Model outputs (policy or value head).
        num_rollouts: This step's rollout count (total across DP), used as
            the loss normalizer; None falls back to the legacy batch/args value.
        num_step_tokens: This step's `count_loss_tokens` (total across DP), the
            per-token loss normalizer without `apply_megatron_loss_scaling`.

    Returns:
        Tuple of `(scaled_loss, normalizer, logging_dict)` where:
        - `scaled_loss` is the loss tensor (scalar) rescaled for Megatron.
        - `normalizer` is `num_tokens` (scalar tensor) if
          `args.backend.calculate_per_token_loss` is True, else `1` (int).
        - `logging_dict` has keys "keys" (list of str metric names) and
          "values" (1D tensor: [count, metric1, metric2, ...]).
          Tinker losses may also return "per_datum" outputs.
    """
    if batch.get("_pending_packed_rl_repack") is not None:
        from miles.backends.training_utils.data.dsv41_doc_packing import finalize_packed_bshd_rl_batch

        finalize_packed_bshd_rl_batch(batch)

    parallel_state = get_parallel_state()
    num_tokens = count_loss_tokens(batch["loss_masks"])
    num_samples = int(batch.get("sample_count", len(batch["response_lengths"])))

    if not args.backend.calculate_per_token_loss and batch.get("packed_sample_weights") is not None:
        # Multi-document packed sequence under per-sample equal weighting:
        # each token already carries `m_{d,t} / max(N_d, 1)` computed on its full unsplit doc `d`,
        # so denominator=1.0 reconstructs exact `sum_d (1 / max(N_d, 1)) * sum_{t in d} m_{d,t} * loss_t`
        # across arbitrary CP partitions and document length skew.
        _loss_masks_for_mean = batch["packed_sample_weights"]
        _denominators_for_mean = [
            torch.ones((), dtype=torch.float32, device=w.device) for w in _loss_masks_for_mean
        ]
    else:
        _loss_masks_for_mean = batch["loss_masks"]
        _denominators_for_mean = batch.get("rollout_mask_sums", None)

    sum_of_sample_mean = get_sum_of_sample_mean(
        batch["total_lengths"],
        batch["response_lengths"],
        _loss_masks_for_mean,
        args.backend.calculate_per_token_loss,
        args.qkv_format,
        batch.get("max_seq_lens", None),
        denominators=_denominators_for_mean,
    )

    func = get_loss_function(args, batch.get("loss_fn"))
    fn_args = (
        compute_custom_function_config(args, args.custom_loss_function_path)
        if args.loss_type == "custom_loss" and batch.get("loss_fn") is None
        else args
    )
    # with --log-probs-backend fused the loss's backward overwrites `logits` with their gradient
    # (see get_log_probs_and_entropy); nothing may read them after it

    if args.recompute_loss_function:
        loss, log = checkpoint(
            func,
            fn_args,
            batch,
            logits,
            sum_of_sample_mean,
        )
    else:
        loss, log = func(fn_args, batch, logits, sum_of_sample_mean)

    if (sel_mb := batch.get("selective_cp_microbatch")) is not None:
        base_cp_size = int(batch.get("selective_cp_base_cp_size", parallel_state.cp.size))
        active_cp_size = int(batch.get("selective_cp_active_cp_size", sel_mb.cp_size))
        active_cp_rank = int(batch.get("selective_cp_active_cp_rank", parallel_state.cp.rank))
        max_seq_lens = batch.get("max_seq_lens", None)
        piece_rows = int(logits.size(1)) if hasattr(logits, "size") else None
        local_masks = []
        seq_start = 0
        for idx, (t_len, r_len, m) in enumerate(
            zip(batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], strict=True)
        ):
            local_masks.append(
                slice_response_mask_for_sub_cp(
                    t_len,
                    r_len,
                    m,
                    cp_size=active_cp_size,
                    cp_rank=active_cp_rank,
                    qkv_format=args.qkv_format,
                    allgather_cp=bool(getattr(args, "allgather_cp", False)),
                    max_seq_len=max_seq_lens[idx] if max_seq_lens is not None else None,
                    seq_start=seq_start,
                    piece_rows=piece_rows,
                )
            )
            seq_start += t_len
        local_num_tokens = count_local_supervised_tokens(local_masks)

        if num_rollouts is not None:
            global_batch_size = num_rollouts
        else:
            assert args.use_dynamic_global_batch_size == ("dynamic_global_batch_size" in batch)
            global_batch_size = batch.get("dynamic_global_batch_size", args.backend.global_batch_size)
        loss_normalizer = 1 if is_multi_lora_enabled(args) else global_batch_size

        res = compute_selective_cp_loss_and_normalizer(
            loss,
            active_cp_size=active_cp_size,
            base_cp_size=base_cp_size,
            dp_size=parallel_state.intra_dp.size,
            local_num_tokens=local_num_tokens,
            full_microbatch_num_tokens=num_tokens,
            num_microbatches=num_microbatches,
            global_batch_size=loss_normalizer,
            calculate_per_token_loss=args.backend.calculate_per_token_loss,
            apply_megatron_loss_scaling=apply_megatron_loss_scaling,
            num_step_tokens=num_step_tokens,
            is_padding=sel_mb.is_padding,
            scaling_mode="local_tokens",
            grad_anchor=logits,
        )
        per_datum = log.pop("per_datum", None) if batch.get("loss_fn") is not None else None
        if sel_mb.is_padding:
            log_count = torch.zeros((), dtype=torch.float32, device=logits.device)
            log_vals = [torch.zeros((), dtype=torch.float32, device=logits.device) for _ in log.values()]
        elif args.backend.calculate_per_token_loss:
            # aggregate_train_losses() multiplies all-reduced values by base_cp_size
            # (assuming values[0] was replicated on every base_cp rank). Since
            # Selective CP partitions tokens disjointly across sub-CP lanes, multiply
            # local_num_tokens by base_cp_size so value * base_cp_size / values[0]
            # yields the exact per-token mean loss (matching non-Selective CP).
            log_count = local_num_tokens.to(device=logits.device, dtype=torch.float32) * float(base_cp_size)
            log_vals = list(log.values())
        else:
            log_count = torch.tensor(
                float(num_samples) * float(base_cp_size) / float(active_cp_size), device=logits.device
            )
            log_vals = list(log.values())
        return (
            res.scaled_loss,
            res.reported_num_tokens.to(device=logits.device),
            {
                **({"per_datum": per_datum} if per_datum is not None else {}),
                "keys": list(log.keys()),
                "values": stack_log_values([log_count] + log_vals, device=logits.device),
            },
        )

    # Forces autograd to traverse the full graph on every rank to avoid hang.
    # fp32 sum: an fp16 logits sum can overflow to inf, and 0 * inf is nan.
    if parallel_state.cp.size > 1 and args.allgather_cp:
        loss = loss + 0 * logits.sum(dtype=torch.float32)

    # Here we need to divide by cp_size because to cancel the multiply in Megatron.
    if num_rollouts is not None:
        global_batch_size = num_rollouts
    else:
        assert args.use_dynamic_global_batch_size == ("dynamic_global_batch_size" in batch)
        global_batch_size = batch.get("dynamic_global_batch_size", args.backend.global_batch_size)
    # Tinker losses already carry the client's normalization
    loss_normalizer = 1 if is_multi_lora_enabled(args) else global_batch_size
    if not args.backend.calculate_per_token_loss:
        if apply_megatron_loss_scaling:
            loss_parallel_size = (
                parallel_state.intra_dp.size
                if args.true_on_policy_mode and parallel_state.is_ulysses_cp
                else parallel_state.intra_dp_cp.size
            )
            loss = loss * num_microbatches / loss_normalizer * loss_parallel_size
        else:
            loss = loss / loss_normalizer * parallel_state.intra_dp.size
    else:
        # Megatron's finalize_model_grads divides by the token count; other backends divide here
        if apply_megatron_loss_scaling:
            loss = loss * parallel_state.cp.size
        else:
            assert num_step_tokens is not None, "the per-token loss needs this step's DP-total token count"
            loss = loss / num_step_tokens * parallel_state.intra_dp.size

    per_datum = log.pop("per_datum", None) if batch.get("loss_fn") is not None else None
    return (
        loss,
        torch.tensor(num_tokens if args.backend.calculate_per_token_loss else 1, device=logits.device),
        {
            **({"per_datum": per_datum} if per_datum is not None else {}),
            "keys": list(log.keys()),
            "values": stack_log_values(
                [num_samples if not args.backend.calculate_per_token_loss else num_tokens] + list(log.values()),
                device=logits.device,
            ),
        },
    )


def stack_log_values(items: list, device) -> torch.Tensor:
    """``torch.tensor(items, device=device)`` without a device-to-host copy per 0-dim CUDA tensor.

    torch.tensor() reads each tensor element through ``.item()`` (one host sync each, every microbatch). Here the
    tensors stay on the device. The dtype is the one torch.tensor() infers, taken from the same call on host proxies
    (a 0-dim tensor of each tensor's dtype, the Python values as they are); the values are the same, since a 0-dim
    tensor cast to that dtype rounds as its Python value does (counts and losses here are exact in float64). Lists
    without a tensor, or with a tensor torch.tensor() would treat differently (more than one element), keep it.
    """
    if not any(isinstance(v, torch.Tensor) for v in items) or any(
        isinstance(v, torch.Tensor) and v.numel() != 1 for v in items
    ):
        return torch.tensor(items, device=device)
    proxies = [torch.zeros((), dtype=v.dtype) if isinstance(v, torch.Tensor) else v for v in items]
    dtype = torch.tensor(proxies).dtype
    # Python values straight to the target dtype (through the default float dtype they would round twice)
    return torch.stack(
        [
            (
                v.to(device=device, dtype=dtype).reshape(())
                if isinstance(v, torch.Tensor)
                else torch.tensor(v, dtype=dtype, device=device)
            )
            for v in items
        ]
    )


def log_train_advantage_computation_event(rollout_data: RolloutBatch) -> None:
    if not is_event_logger_initialized():
        return

    advantages = rollout_data.get("advantages")
    witness_ids = rollout_data.get("witness_ids")
    if advantages is None or witness_ids is None:
        return

    get_event_logger().log(
        TrainAdvantageComputationEvent,
        dict(
            advantages=[x.tolist() for x in advantages],
            witness_ids=[x.tolist() for x in witness_ids],
        ),
        print_log=False,
    )
