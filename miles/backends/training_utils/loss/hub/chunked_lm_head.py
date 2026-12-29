"""P20B: Chunked LM-Head + Fused SFT Log-Probs (MILES_CHUNKED_LM_HEAD=1).

Eliminates the 30.3 GiB [T, V/TP] BF16 logits peak on T=262,144 (peak logits <= 3.8 GiB at
chunk_size=32768) and skips LM-head GEMM (fwd + dgrad + wgrad) on all unscored prompt rows.
100% mathematically equivalent to ColumnParallelLinear + fused_log_probs_and_entropy, with
exact Megatron FP32 main_grad accumulation and DDP grad_added_to_main_grad hook support.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

from miles.backends.training_utils.loss.hub.fused_log_probs import (
    _FusedOptions,
    _combine_over_tp,
    _contiguous_or_none,
    _vocab_range,
)
from miles.kernels.softmax import token_log_softmax as kernels


def is_enabled() -> bool:
    return os.environ.get("MILES_CHUNKED_LM_HEAD", "1") == "1"


def allow_mtp() -> bool:
    """Opt-in gate allowing chunked_lm_head (+ chunked MTP CE) when MTP training is enabled.

    Default OFF ("0") to guarantee 100% zero behavior change on Qwen3.8 125B.
    Set ``MILES_CHUNKED_LM_HEAD_ALLOW_MTP=1`` to enable for Qwen4-35B TP1/EP8 & TP2/EP8.
    """
    return os.environ.get("MILES_CHUNKED_LM_HEAD_ALLOW_MTP", "0").strip().lower() in ("1", "true", "yes", "on")


def is_mtp_enabled() -> bool:
    return is_enabled() and allow_mtp()


def get_chunk_size() -> int:
    return max(1024, int(os.environ.get("MILES_CHUNKED_LM_HEAD_CHUNK", "16384")))


@dataclass
class DeferredLMHeadOutput:
    """Lightweight carrier returned by GPTModel._postprocess when output_processor is set."""

    hidden_states: Tensor  # [T/TP, 1, H] (SP) or [T, 1, H] (non-SP)
    output_layer: torch.nn.Module
    output_weight: Tensor | None
    sequence_parallel: bool
    tp_group: dist.ProcessGroup | None
    total_tokens: int
    vocab_local: int
    aux_readouts: tuple[tuple[int, float, Tensor], ...] = ()
    primary_weight: float = 1.0
    primary_visit: int | None = None
    zero_bridge_probe_hidden: Tensor | None = None

    @property
    def device(self) -> torch.device:
        return self.hidden_states.device

    @property
    def dtype(self) -> torch.dtype:
        return self.hidden_states.dtype

    @property
    def shape(self) -> torch.Size:
        return torch.Size([1, self.total_tokens, self.vocab_local])

    def sum(self, dtype=None) -> Tensor:
        w = self.output_weight if self.output_weight is not None else self.output_layer.weight
        total = self.hidden_states.sum(dtype=dtype) + w.sum(dtype=dtype)
        for _, _, aux_h in self.aux_readouts:
            total = total + aux_h.sum(dtype=dtype)
        return total


_LOGGED = False


def capture_hidden_for_chunked_lm_head(
    *,
    hidden_states: Tensor,
    output_layer: torch.nn.Module,
    output_weight: Tensor | None,
    labels=None,
    runtime_gather_output=None,
    config=None,
    **kwargs,
):
    """GPTModel._postprocess output_processor hook for chunked LM-head + fused SFT loss."""
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        print(
            f"[CHUNKED-LM-HEAD] Active (chunk_size={get_chunk_size()}, sp={getattr(output_layer, 'sequence_parallel', False)}) (pid={os.getpid()})",
            flush=True,
        )
    weight = output_weight if output_weight is not None else output_layer.weight
    sp = bool(getattr(output_layer, "sequence_parallel", False))
    tp_group = getattr(output_layer, "tp_group", None)
    if tp_group is None and dist.is_initialized():
        from miles.backends.training_utils.parallel import get_parallel_state
        tp_group = get_parallel_state().tp.group
    tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1
    # hidden_states is [S_local, B=1, H]
    assert hidden_states.dim() == 3 and hidden_states.size(1) == 1, (
        f"chunked_lm_head expects thd [S, 1, H], got {tuple(hidden_states.shape)}"
    )
    total_tokens = int(hidden_states.size(0)) * (tp_size if sp else 1)
    vocab_local = int(weight.size(0))

    aux_readouts: tuple[tuple[int, float, Tensor], ...] = ()
    primary_weight = 1.0
    primary_visit: int | None = None
    zero_bridge_probe_hidden: Tensor | None = None
    try:
        from miles_plugins.models.qwen3_8_next.loop_decoder import consume_pending_loop_readouts

        pending = consume_pending_loop_readouts()
        if pending is not None:
            aux_readouts = pending.aux_readouts
            primary_weight = float(pending.primary_weight)
            primary_visit = pending.primary_visit
            zero_bridge_probe_hidden = pending.zero_bridge_probe_hidden
    except ImportError:
        pass

    return DeferredLMHeadOutput(
        hidden_states=hidden_states,
        output_layer=output_layer,
        output_weight=weight,
        sequence_parallel=sp,
        tp_group=tp_group,
        total_tokens=total_tokens,
        vocab_local=vocab_local,
        aux_readouts=aux_readouts,
        primary_weight=primary_weight,
        primary_visit=primary_visit,
        zero_bridge_probe_hidden=zero_bridge_probe_hidden,
    )


class _ChunkedLMHeadFusedLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        rows: Tensor,
        targets: Tensor,
        options: _FusedOptions,
        sequence_parallel: bool,
        gradient_accumulation_fusion: bool,
        chunk_size: int,
    ):
        tp_group = options.tp_group
        tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1

        # 1. Gather hidden states from SP if needed ([T, H] BF16 <= 1.25 GiB at T=262k)
        h_in = hidden_states.squeeze(1).contiguous()  # [T/TP, H] or [T, H]
        if sequence_parallel and tp_size > 1:
            T_full = h_in.size(0) * tp_size
            h_full = torch.empty((T_full, h_in.size(1)), dtype=h_in.dtype, device=h_in.device)
            dist.all_gather_into_tensor(h_full, h_in, group=tp_group)
        else:
            T_full = h_in.size(0)
            h_full = h_in

        # 2. Extract only scored response rows ([R, H] <= 1.25 GiB)
        R = int(rows.numel())
        if R == 0:
            empty = torch.empty((0,), dtype=torch.float32, device=h_in.device)
            ctx.T_full = T_full
            ctx.R = 0
            ctx.hidden_shape = hidden_states.shape
            ctx.sequence_parallel = sequence_parallel
            ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
            ctx.has_bias = bias is not None
            ctx.options = options
            ctx.chunk_size = chunk_size
            ctx.main_grad = getattr(weight, "main_grad", None) if gradient_accumulation_fusion else None
            ctx.save_for_backward(weight)
            return empty, empty

        # Extract only scored response rows (zero host sync)
        h_resp = h_full.index_select(0, rows)
        del h_full

        # 3. Chunked LM-head forward + per-chunk row statistics (peak logits <= 3.8 GiB)
        lmax_parts = []
        sexp_parts = []
        sexl_parts = [] if options.with_entropy else None
        tlog_parts = []

        # If R <= chunk_size, save logits directly to avoid recompute in backward!
        saved_logits = None
        for s in range(0, R, chunk_size):
            e = min(s + chunk_size, R)
            h_c = h_resp[s:e]
            logits_c = F.linear(h_c, weight, bias)  # [chunk, V_local] BF16
            local_rows = torch.arange(e - s, device=h_c.device, dtype=torch.long)
            shard = kernels.row_statistics(
                logits_c,
                local_rows,
                targets[s:e],
                vocab=options.vocab,
                temperature=options.temperature,
                with_entropy=options.with_entropy,
            )
            lmax_parts.append(shard.logit_max)
            sexp_parts.append(shard.sum_exp)
            if options.with_entropy:
                sexl_parts.append(shard.sum_exp_logit)
            tlog_parts.append(shard.target_logit)
            if R <= chunk_size:
                saved_logits = logits_c
            else:
                del logits_c

        full_shard = kernels.ShardStats(
            logit_max=torch.cat(lmax_parts, dim=0) if len(lmax_parts) > 1 else lmax_parts[0],
            sum_exp=torch.cat(sexp_parts, dim=0) if len(sexp_parts) > 1 else sexp_parts[0],
            sum_exp_logit=(
                (torch.cat(sexl_parts, dim=0) if len(sexl_parts) > 1 else sexl_parts[0])
                if options.with_entropy
                else None
            ),
            target_logit=torch.cat(tlog_parts, dim=0) if len(tlog_parts) > 1 else tlog_parts[0],
        )
        in_shard = (targets >= options.vocab.start) & (targets < options.vocab.start + options.vocab.n_unpadded)
        stats = _combine_over_tp(full_shard, in_shard, tp_group, options.temperature).as_softmax_stats()

        log_probs = stats.target_logit - stats.log_sum_exp
        entropy = stats.log_sum_exp - stats.expected_mean_logit if options.with_entropy else log_probs.new_empty(0)
        if not options.entropy_requires_grad:
            ctx.mark_non_differentiable(entropy)
            stats = stats._replace(expected_mean_logit=None)

        ctx.T_full = T_full
        ctx.R = R
        ctx.hidden_shape = hidden_states.shape
        ctx.sequence_parallel = sequence_parallel
        ctx.gradient_accumulation_fusion = gradient_accumulation_fusion
        ctx.has_bias = bias is not None
        ctx.options = options
        ctx.chunk_size = chunk_size
        ctx.main_grad = getattr(weight, "main_grad", None) if gradient_accumulation_fusion else None
        ctx.has_saved_logits = saved_logits is not None
        to_save = [h_resp, weight, rows, targets, stats.logit_max, stats.log_sum_exp, stats.target_logit]
        if stats.expected_mean_logit is not None:
            to_save.append(stats.expected_mean_logit)
        if bias is not None:
            to_save.append(bias)
        if saved_logits is not None:
            to_save.append(saved_logits)
        ctx.save_for_backward(*to_save)
        return log_probs, entropy

    @staticmethod
    def backward(ctx, grad_log_probs: Tensor, grad_entropy: Tensor):
        options: _FusedOptions = ctx.options
        tp_group = options.tp_group
        tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1

        if ctx.R == 0:
            (weight,) = ctx.saved_tensors
            dh = torch.zeros(ctx.hidden_shape, dtype=weight.dtype, device=weight.device)
            # P0-08: force zeroed dummy wgrad on R==0 so autograd never adds uninitialized memory to weight.grad
            if not ctx.needs_input_grad[1]:
                dw = None
            else:
                dw = _finalize_dummy_wgrad(
                    weight, ctx.gradient_accumulation_fusion, ctx.main_grad, weight.dtype, force_zero=True
                )
            db = (
                torch.zeros((weight.size(0),), dtype=weight.dtype, device=weight.device)
                if (ctx.has_bias and ctx.needs_input_grad[2])
                else None
            )
            return dh, dw, db, None, None, None, None, None, None

        saved = list(ctx.saved_tensors)
        h_resp = saved.pop(0)
        weight = saved.pop(0)
        rows = saved.pop(0)
        targets = saved.pop(0)
        s_lmax = saved.pop(0)
        s_lse = saved.pop(0)
        s_tlog = saved.pop(0)
        s_emean = saved.pop(0) if options.entropy_requires_grad else None
        bias = saved.pop(0) if ctx.has_bias else None
        saved_logits = saved.pop(0) if ctx.has_saved_logits else None

        if ctx.gradient_accumulation_fusion and ctx.main_grad is not None:
            weight.main_grad = ctx.main_grad

        grad_lp = _contiguous_or_none(grad_log_probs)
        grad_ent = _contiguous_or_none(grad_entropy) if options.entropy_requires_grad else None

        R = ctx.R
        chunk_size = ctx.chunk_size
        dh_resp = torch.empty_like(h_resp)
        need_wgrad = bool(ctx.needs_input_grad[1])
        need_bgrad = bool(ctx.has_bias and ctx.needs_input_grad[2])
        dw_accum = None if (not need_wgrad or ctx.gradient_accumulation_fusion) else torch.zeros_like(weight)
        db_accum = torch.zeros((weight.size(0),), dtype=torch.float32, device=weight.device) if need_bgrad else None

        wgrad_fn = None
        if need_wgrad and ctx.gradient_accumulation_fusion:
            import fused_weight_gradient_mlp_cuda
            if weight.main_grad.dtype == torch.float32:
                wgrad_fn = fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32
            elif weight.main_grad.dtype in (torch.float16, torch.bfloat16):
                wgrad_fn = fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp16
            else:
                raise RuntimeError(f"Unsupported main_grad dtype: {weight.main_grad.dtype}")

        for s in range(0, R, chunk_size):
            e = min(s + chunk_size, R)
            h_c = h_resp[s:e].contiguous()
            if saved_logits is not None and s == 0 and e == R:
                logits_c = saved_logits
                saved_logits = None
            else:
                logits_c = F.linear(h_c, weight, bias)
            local_rows = torch.arange(e - s, device=h_c.device, dtype=torch.long)
            chunk_stats = kernels.SoftmaxStats(
                s_lmax[s:e],
                s_lse[s:e],
                s_tlog[s:e],
                s_emean[s:e] if s_emean is not None else None,
            )
            # Write dlogits in-place into logits_c!
            kernels.write_logits_grad(
                logits_c,
                logits_c,
                rows=local_rows,
                targets=targets[s:e],
                stats=chunk_stats,
                grad_log_probs=grad_lp[s:e] if grad_lp is not None else None,
                grad_entropy=grad_ent[s:e] if grad_ent is not None else None,
                vocab=options.vocab,
                temperature=options.temperature,
            )
            # dgrad: [chunk, V_local] @ [V_local, H] -> [chunk, H]
            torch.matmul(logits_c, weight, out=dh_resp[s:e])
            # wgrad: accumulate directly into weight.main_grad (FP32) or dw_accum
            if need_wgrad:
                if wgrad_fn is not None:
                    wgrad_fn(h_c, logits_c, weight.main_grad)
                else:
                    dw_accum.addmm_(logits_c.t(), h_c)
            if db_accum is not None:
                db_accum.add_(logits_c.sum(dim=0, dtype=torch.float32))
            del logits_c

        # Free h_resp before allocating dh_full to minimize peak HBM
        H_dim = h_resp.size(1)
        h_dtype = h_resp.dtype
        h_device = h_resp.device
        del h_resp

        # Scatter dh_resp back into [T_full, H]
        dh_full = torch.zeros((ctx.T_full, H_dim), dtype=h_dtype, device=h_device)
        dh_full.index_add_(0, rows, dh_resp)
        del dh_resp

        # TP communication on dhidden
        if ctx.sequence_parallel and tp_size > 1:
            sub_dh = torch.empty(
                (ctx.T_full // tp_size, H_dim),
                dtype=h_dtype,
                device=h_device,
            )
            dist.reduce_scatter_tensor(sub_dh, dh_full, group=tp_group)
            del dh_full
            dh_out = sub_dh.unsqueeze(1)
        else:
            if tp_size > 1:
                dist.all_reduce(dh_full, group=tp_group)
            dh_out = dh_full.unsqueeze(1)

        if not need_wgrad:
            dw_out = None
        elif ctx.gradient_accumulation_fusion:
            dw_out = _finalize_dummy_wgrad(weight, True, ctx.main_grad, h_dtype)
        else:
            dw_out = dw_accum
        db_out = db_accum.to(weight.dtype) if db_accum is not None else None

        return dh_out, dw_out, db_out, None, None, None, None, None, None


def _finalize_dummy_wgrad(
    weight: Tensor, grad_accum_fusion: bool, main_grad, dtype: torch.dtype, *, force_zero: bool = False
):
    if not grad_accum_fusion:
        return torch.zeros_like(weight)
    if hasattr(weight, "grad_added_to_main_grad"):
        zero = force_zero or bool(getattr(weight, "zero_out_wgrad", False))
        try:
            from megatron.core.extensions.transformer_engine import get_dummy_wgrad
            grad_weight = get_dummy_wgrad(list(weight.main_grad.shape), dtype, zero=zero)
        except Exception:
            # P0-08: never return uninitialized torch.empty() in fallback
            grad_weight = torch.zeros(weight.main_grad.shape, dtype=dtype, device=weight.device)
        weight.grad_added_to_main_grad = True
        return grad_weight
    return None


def chunked_lm_head_fused_log_probs(
    deferred: DeferredLMHeadOutput,
    rows: Tensor,
    targets: Tensor,
    *,
    tp_group: dist.ProcessGroup | None,
    vocab_size: int | None = None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
) -> tuple[Tensor, Tensor | None]:
    weight = deferred.output_weight if deferred.output_weight is not None else deferred.output_layer.weight
    bias = getattr(deferred.output_layer, "bias", None)
    if getattr(deferred.output_layer, "skip_bias_add", False):
        bias = None
    grad_accum_fusion = bool(getattr(deferred.output_layer, "gradient_accumulation_fusion", False)) and hasattr(
        weight, "main_grad"
    )
    # Build dummy [1, V_local] view metadata for _vocab_range
    start = (
        dist.get_rank(tp_group) * deferred.vocab_local
        if (tp_group is not None and dist.is_initialized())
        else 0
    )
    n_unpadded = (
        deferred.vocab_local
        if vocab_size is None
        else min(max(vocab_size - start, 0), deferred.vocab_local)
    )
    options = _FusedOptions(
        tp_group=tp_group,
        vocab=kernels.VocabRange(start, n_unpadded),
        temperature=float(temperature) if temperature > 0 else 1.0,
        with_entropy=with_entropy,
        entropy_requires_grad=with_entropy and entropy_requires_grad,
        inplace_backward=True,
    )
    log_probs, entropy = _ChunkedLMHeadFusedLogProbs.apply(
        deferred.hidden_states,
        weight,
        bias,
        rows.long(),
        targets.long(),
        options,
        deferred.sequence_parallel,
        grad_accum_fusion,
        get_chunk_size(),
    )
    return log_probs, (entropy if with_entropy else None)


_MTP_CE_INSTALLED = False
_MTP_CE_LOGGED = False
_MTP_CE_MISSING_LOGGED = False
_MTP_CE_FALLBACK_HIT = False
_MTP_CE_FALLBACK_LOGGED = False
_MAIN_HEAD_CHUNKED_ACTIVE = False


@contextmanager
def chunked_lm_head_runtime_scope(main_active: bool):
    """Track whether the active ``model()`` forward installed chunked main LM head."""
    global _MAIN_HEAD_CHUNKED_ACTIVE
    prev = _MAIN_HEAD_CHUNKED_ACTIVE
    _MAIN_HEAD_CHUNKED_ACTIVE = bool(main_active)
    try:
        yield
    finally:
        _MAIN_HEAD_CHUNKED_ACTIVE = prev


def is_chunked_mtp_runtime_active() -> bool:
    """True iff chunked main LM head is active in the current forward, Patch 0008 MTP CE hook is
    installed, and no unchunked MTP fallback has occurred (P1-KREV-01 fail-closed gate)."""
    return (
        is_mtp_enabled()
        and _MAIN_HEAD_CHUNKED_ACTIVE
        and _MTP_CE_INSTALLED
        and not _MTP_CE_FALLBACK_HIT
    )


def chunked_mtp_ce(
    output_layer: torch.nn.Module,
    hidden: Tensor,
    output_weight: Tensor | None,
    runtime_gather_output,
    labels: Tensor,
    tp_group: dist.ProcessGroup | None,
    *,
    fallback_fn=None,
) -> Tensor:
    """Chunked vocab-parallel cross-entropy for Megatron MTP layers (replaces full [T, V/TP] logits).

    Matches ``_q38_checkpointed_mtp_ce`` (Patch 0008) mathematically: computes fp32 per-token CE
    ``[1, T]`` over Megatron's padded vocab (``vocab_size=None``) in chunks of ``get_chunk_size()``
    tokens, cutting TP=1 T=191K peak MTP logits from 88.4 GiB down to <= 7.6 GiB (and TP=2 from
    44.2 GiB to <= 3.8 GiB). Properly preserves ``mtp_detach_heads=True`` (detached ``output_weight``
    skips wgrad) and ``mtp_detach_heads=False`` (accumulates wgrad into ``weight.main_grad`` when
    ``gradient_accumulation_fusion=True``).
    """
    global _MTP_CE_LOGGED, _MTP_CE_FALLBACK_HIT, _MTP_CE_FALLBACK_LOGGED
    weight = output_weight if output_weight is not None else output_layer.weight
    sp = bool(getattr(output_layer, "sequence_parallel", False))
    tp_size = dist.get_world_size(tp_group) if (tp_group is not None and dist.is_initialized()) else 1
    can_chunk = (
        not runtime_gather_output
        and hidden.dim() == 3
        and hidden.size(1) == 1
        and labels.dim() == 2
        and labels.size(0) == 1
        and labels.size(1) == int(hidden.size(0)) * (tp_size if sp else 1)
    )
    if not can_chunk:
        if fallback_fn is not None:
            _MTP_CE_FALLBACK_HIT = True
            if not _MTP_CE_FALLBACK_LOGGED:
                _MTP_CE_FALLBACK_LOGGED = True
                print(
                    f"[CHUNKED-MTP-CE] Fallback to unchunked MTP CE (runtime_gather_output={runtime_gather_output}, "
                    f"hidden={tuple(hidden.shape)}, labels={tuple(labels.shape)}); keeping full-logits reserve "
                    f"(pid={os.getpid()})",
                    flush=True,
                )
            return fallback_fn(output_layer, hidden, output_weight, runtime_gather_output, labels, tp_group)
        raise ValueError(
            f"chunked_mtp_ce requires thd B=1 vocab-parallel inputs, got hidden={tuple(hidden.shape)}, "
            f"labels={tuple(labels.shape)}, runtime_gather_output={runtime_gather_output}"
        )

    total_tokens = int(labels.size(1))
    if not _MTP_CE_LOGGED:
        _MTP_CE_LOGGED = True
        print(
            f"[CHUNKED-MTP-CE] Active (chunk_size={get_chunk_size()}, sp={sp}, tp={tp_size}) (pid={os.getpid()})",
            flush=True,
        )
    deferred = DeferredLMHeadOutput(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=weight,
        sequence_parallel=sp,
        tp_group=tp_group,
        total_tokens=total_tokens,
        vocab_local=int(weight.size(0)),
    )
    rows = torch.arange(total_tokens, device=hidden.device, dtype=torch.long)
    targets = labels.transpose(0, 1).reshape(-1)
    log_probs, _ = chunked_lm_head_fused_log_probs(
        deferred,
        rows,
        targets,
        tp_group=tp_group,
        vocab_size=None,
        temperature=1.0,
        with_entropy=False,
    )
    return (-log_probs).view(total_tokens, 1).transpose(0, 1).contiguous()


def maybe_install_chunked_mtp_ce() -> bool:
    """Hook Megatron Patch 0008's ``_q38_checkpointed_mtp_ce`` to use chunked MTP CE when opted in."""
    global _MTP_CE_INSTALLED, _MTP_CE_MISSING_LOGGED
    if _MTP_CE_INSTALLED or not is_mtp_enabled():
        return _MTP_CE_INSTALLED
    try:
        import megatron.core.transformer.multi_token_prediction as mtp_mod
    except Exception:
        if not _MTP_CE_MISSING_LOGGED:
            _MTP_CE_MISSING_LOGGED = True
            print(
                f"[CHUNKED-MTP-CE] Cannot import megatron multi_token_prediction; keeping full-logits reserve "
                f"(pid={os.getpid()})",
                flush=True,
            )
        return False
    orig_fn = getattr(mtp_mod, "_q38_checkpointed_mtp_ce", None)
    if orig_fn is None:
        if not _MTP_CE_MISSING_LOGGED:
            _MTP_CE_MISSING_LOGGED = True
            print(
                f"[CHUNKED-MTP-CE] Patch 0008 _q38_checkpointed_mtp_ce missing; keeping full-logits reserve "
                f"(pid={os.getpid()})",
                flush=True,
            )
        return False

    def _chunked_wrapper(output_layer, hidden, output_weight, runtime_gather_output, labels, tp_group):
        if is_mtp_enabled():
            return chunked_mtp_ce(
                output_layer,
                hidden,
                output_weight,
                runtime_gather_output,
                labels,
                tp_group,
                fallback_fn=orig_fn,
            )
        return orig_fn(output_layer, hidden, output_weight, runtime_gather_output, labels, tp_group)

    _chunked_wrapper._miles_orig = orig_fn
    mtp_mod._q38_checkpointed_mtp_ce = _chunked_wrapper
    _MTP_CE_INSTALLED = True
    return True
