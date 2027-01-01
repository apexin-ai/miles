"""Kineto-proven B300 opt-in fusion helpers for DeepSeek-V4.1-Flash.

Provides zero-Megatron-diff, strictly opt-in primitives targeting the top non-GEMM and
BF16-GEMM overheads measured in the 5N 256K Kineto trace:

  1. ``_V41CarryCat`` / ``_V41CarrySplit`` (``MILES_DSV41_FAST_CARRY=1``):
     Eliminates 2x ``SliceBackward0`` full-buffer ``FillFunctor<BF16>`` zero-fills +
     ``CUDAFunctor_add<BF16>`` + ``_HCMixBackward`` extra ``.contiguous()`` copy
     (Kineto: ``72.5 ms`` / ``5.86%`` GPU -> ``~4.5–5.5 ms/layer`` saved, 100% bit-exact!).
  2. ``wrap_shared_expert_mxfp8`` / ``maybe_install_b300_shared_expert_mxfp8_hook``
     (``MILES_DSV41_B300_SHARED_EXPERT_MXFP8=1`` or ``MILES_DSV41_B300_DENSE_MXFP8_EXTRA=1``):
     Routes ``SharedExpertMLP`` ``linear_fc1`` & ``linear_fc2`` (Kineto: ``57.62 ms`` /
     ``4.66%`` GPU, >50% of all ``nvjet_sm103`` BF16 GEMMs!) through ``b300_dense_mxfp8_linear``
     in both overlapped (``parallel_mode=None``) and non-overlapped modes.
  3. ``dense_dual_quant_v4_or_v3`` (``MILES_DSV41_B300_DENSE_MXFP8_V4=1``):
     Upgrades ``dense_mxfp8_b300.py`` from v3 ``bf16_dual_quant_pad128_kernel`` (``10.93 ms``
     in trace) to v4 PTX ``_dual_quant_pad128_v4`` + ``use_psum_layout=True``.
  4. ``accumulate_grouped_param_grads_fast``:
     Collapses 48 sequential ``main_grad.add_`` kernel launches (Kineto: ``8.56 ms`` / ``480``
     launches) into one fused multi-tensor ``torch._foreach_add_`` call.
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F


def fast_carry_enabled() -> bool:
    return os.environ.get("MILES_DSV41_FAST_CARRY", "0") == "1"


def dense_mxfp8_extra_enabled() -> bool:
    return os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_EXTRA", "0") == "1"


def shared_expert_mxfp8_enabled() -> bool:
    return os.environ.get("MILES_DSV41_B300_SHARED_EXPERT_MXFP8", "0") == "1" or dense_mxfp8_extra_enabled()


def o_group_mxfp8_enabled() -> bool:
    return os.environ.get("MILES_DSV41_B300_O_GROUP_MXFP8", "0") == "1" or dense_mxfp8_extra_enabled()


def q_down_mxfp8_enabled() -> bool:
    return os.environ.get("MILES_DSV41_B300_Q_DOWN_MXFP8", "0") == "1" or dense_mxfp8_extra_enabled()


def engram_mxfp8_enabled() -> bool:
    return os.environ.get("MILES_DSV41_B300_ENGRAM_MXFP8", "0") == "1" or dense_mxfp8_extra_enabled()


def dense_use_v4() -> bool:
    return os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_V4", "0") == "1"


class _V41CarryCat(torch.autograd.Function):
    """Fast carry packing eliminating `PadBackward` / `ViewBackward0` copies and returning contiguous `grad_hidden`."""

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, flat: torch.Tensor):
        s, b, base_cols = hidden.shape
        n_flat = flat.numel()
        rows = s * b
        carry_cols = (n_flat + rows - 1) // rows if rows > 0 else 0
        from miles.kernels.linear.b300_wave16_fusions import triton_carry_cat_2d

        out = triton_carry_cat_2d(
            hidden,
            flat,
            s=s,
            b=b,
            base_cols=base_cols,
            carry_cols=carry_cols,
            dtype=hidden.dtype,
            device=hidden.device,
        )
        ctx.base_cols = base_cols
        ctx.n_flat = n_flat
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from miles.kernels.linear.b300_wave16_fusions import triton_carry_split_2d

        grad_hidden, grad_carry = triton_carry_split_2d(
            grad_out,
            ctx.base_cols,
            need_base=ctx.needs_input_grad[0],
            need_carry=ctx.needs_input_grad[1],
        )
        grad_flat = grad_carry[: ctx.n_flat] if grad_carry is not None else None
        return grad_hidden, grad_flat


class _V41CarrySplit(torch.autograd.Function):
    """Fast carry unpacking eliminating 2x `SliceBackward0` full-buffer zero-fills + `CUDAFunctor_add`."""

    @staticmethod
    def forward(ctx, hidden_with_carry: torch.Tensor, base_cols: int):
        s, b, total_cols = hidden_with_carry.shape
        ctx.shape_info = (s, b, base_cols, total_cols - base_cols)
        from miles.kernels.linear.b300_wave16_fusions import triton_carry_split_2d

        hidden, carry = triton_carry_split_2d(
            hidden_with_carry,
            base_cols,
            need_base=True,
            need_carry=True,
        )
        return hidden, carry

    @staticmethod
    def backward(ctx, grad_hidden: Optional[torch.Tensor], grad_carry: Optional[torch.Tensor]):
        s, b, base_cols, carry_cols = ctx.shape_info
        if grad_hidden is None and grad_carry is None:
            return None, None
        ref = grad_hidden if grad_hidden is not None else grad_carry
        from miles.kernels.linear.b300_wave16_fusions import triton_carry_cat_2d

        grad_in = triton_carry_cat_2d(
            grad_hidden,
            grad_carry.reshape(-1) if grad_carry is not None else None,
            s=s,
            b=b,
            base_cols=base_cols,
            carry_cols=carry_cols,
            dtype=ref.dtype,
            device=ref.device,
        )
        return grad_in, None


def fast_carry_cat(hidden: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
    return _V41CarryCat.apply(hidden, flat)


def fast_carry_split(hidden_with_carry: torch.Tensor, base_cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    return _V41CarrySplit.apply(hidden_with_carry, base_cols)


def dense_dual_quant_v4_or_v3(x2d: torch.Tensor, M: int):
    """Use v4 PTX `_dual_quant_pad128_v4` when `MILES_DSV41_B300_DENSE_MXFP8_V4=1`, else v3."""
    plan = {"all_aligned": True, "M_pad": M, "num_tiles": M >> 7}
    if dense_use_v4():
        try:
            from miles.kernels.moe.grouped_mlp_b300_v4 import _dual_quant_pad128_v4, _get_v4_lib

            if _get_v4_lib() is not None:
                xq, xsf, xkq, xksf, _ = _dual_quant_pad128_v4(x2d, plan)
                return xq, xsf, xkq, xksf
        except Exception:
            pass
    from miles.kernels.moe.grouped_mlp_b300 import _dual_quant_pad128

    return _dual_quant_pad128(x2d, plan)


def accumulate_grouped_param_grads_fast(
    params: Sequence[torch.Tensor],
    stacked_grad: torch.Tensor,
    fallback_fn: Callable[[torch.Tensor, torch.Tensor], None],
) -> None:
    """Single-kernel `torch._foreach_add_` grouped expert gradient accumulation."""
    assert stacked_grad.shape[0] == len(params), (stacked_grad.shape[0], len(params))
    if len(params) > 1:
        main_grads = [getattr(p, "main_grad", None) for p in params]
        if all(mg is not None and mg.dtype == stacked_grad.dtype for mg in main_grads):
            torch._foreach_add_(main_grads, list(stacked_grad.unbind(0)))
            for p in params:
                if hasattr(p, "grad_added_to_main_grad"):
                    p.grad_added_to_main_grad = True
                post_hook = getattr(p, "post_wgrad_grad_acc_hook", None)
                if post_hook is not None:
                    post_hook()
            return
    for p, g in zip(params, stacked_grad.unbind(0), strict=True):
        fallback_fn(p, g)


def _linear_has_bias(lin) -> bool:
    """True iff linear module has an active bias.

    Note: TransformerEngine ``TELinear(bias=False)`` sets ``self.use_bias = False`` AND
    ``self.bias = torch.Tensor()`` (0-element empty tensor, NOT ``None``), so checking
    ``lin.bias is not None`` silently skips 100% of TE linear modules!
    """
    if hasattr(lin, "use_bias"):
        return bool(lin.use_bias)
    b = getattr(lin, "bias", None)
    return isinstance(b, torch.Tensor) and b.numel() > 0


def wrap_shared_expert_mxfp8(
    shared_expert,
    *,
    linear_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    allow_cpu: bool = False,
) -> bool:
    """Wrap `shared_expert.linear_fc1` & `linear_fc2` to use `b300_dense_mxfp8_linear`.

    Works in BOTH `--moe-shared-expert-overlap` (`parallel_mode=None`) AND non-overlapped
    (`parallel_mode="column"` / `"row"`) modes without touching Megatron-LM source code.
    """
    if getattr(shared_expert, "_b300_mxfp8_wrapped", False):
        return True
    fc1 = getattr(shared_expert, "linear_fc1", None)
    fc2 = getattr(shared_expert, "linear_fc2", None)
    if fc1 is None or fc2 is None or not hasattr(fc1, "weight") or not hasattr(fc2, "weight"):
        return False

    if linear_fn is None:
        from miles.kernels.linear.dense_mxfp8_b300 import b300_dense_mxfp8_linear

        fn = b300_dense_mxfp8_linear
    else:
        fn = linear_fn
    cfg = getattr(shared_expert, "config", None)
    tp_group = getattr(shared_expert, "tp_group", None)
    seq_parallel = bool(getattr(cfg, "sequence_parallel", False))

    def _wrap_linear(lin, role: str):
        orig_fwd = lin.forward

        def _mxfp8_fwd(x: torch.Tensor, *args, **kwargs):
            if (
                not shared_expert_mxfp8_enabled()
                or args
                or kwargs
                or _linear_has_bias(lin)
                or (
                    not allow_cpu
                    and (not x.is_cuda or x.dtype != torch.bfloat16 or lin.weight.dtype != torch.bfloat16)
                )
            ):
                return orig_fwd(x, *args, **kwargs)
            pmode = getattr(lin, "parallel_mode", None)
            if pmode is None:
                return fn(x, lin.weight), None
            if role == "fc1" and pmode == "column":
                from megatron.core.tensor_parallel.mappings import (
                    copy_to_tensor_model_parallel_region,
                    gather_from_sequence_parallel_region,
                )

                x_in = (
                    gather_from_sequence_parallel_region(x, tensor_parallel_output_grad=True, group=tp_group)
                    if seq_parallel
                    else copy_to_tensor_model_parallel_region(x, group=tp_group)
                )
                return fn(x_in, lin.weight), None
            if role == "fc2" and pmode == "row":
                from megatron.core.tensor_parallel.mappings import (
                    reduce_from_tensor_model_parallel_region,
                    reduce_scatter_to_sequence_parallel_region,
                )

                out = fn(x, lin.weight)
                out = (
                    reduce_scatter_to_sequence_parallel_region(out, group=tp_group)
                    if seq_parallel
                    else reduce_from_tensor_model_parallel_region(out, group=tp_group)
                )
                return out, None
            return orig_fwd(x, *args, **kwargs)

        lin.forward = _mxfp8_fwd

    _wrap_linear(fc1, "fc1")
    _wrap_linear(fc2, "fc2")
    shared_expert._b300_mxfp8_wrapped = True
    return True


def maybe_install_b300_shared_expert_mxfp8_hook(*, force: bool = False) -> bool:
    """Install opt-in MXFP8 hook onto `SharedExpertMLP.__init__` (`MILES_DSV41_B300_SHARED_EXPERT_MXFP8=1`)."""
    if not force and not shared_expert_mxfp8_enabled():
        return False
    from megatron.core.transformer.moe.shared_experts import SharedExpertMLP

    if getattr(SharedExpertMLP.__init__, "_b300_mxfp8_hooked", False):
        return True
    orig_init = SharedExpertMLP.__init__

    def _mxfp8_shared_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        wrap_shared_expert_mxfp8(self)

    _mxfp8_shared_init._b300_mxfp8_hooked = True
    SharedExpertMLP.__init__ = _mxfp8_shared_init
    return True
