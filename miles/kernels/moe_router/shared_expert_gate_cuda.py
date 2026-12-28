"""P11C: 128-bit Vectorized Fused Shared-Expert Scalar Gate Multiply (MILES_SHARED_EXPERT_GATE_CUDA=1).

Replaces PyTorch non-vectorized elementwise_kernel<128,4> + MulBackward0 + reduce_kernel on
SharedExpertMLP `output = output * gate_score` ([T, 2560] * [T, 1] bf16), in both standard
forward() and overlapped get_output() paths. Strict IEEE FP32 accumulation.
"""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so, resolve_kernel_so

_LIB = None
_LIB_TRIED = False
_INSTALLED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_shared_expert_gate_cuda.so"
_LOCAL_CU = Path(__file__).resolve().parent / "shared_expert_gate_cuda.cu"
SUPPORTED_C = (2048, 2560)
_REQ_SYMS = (
    "launch_shared_gate_mul_fwd_c2560_bf16",
    "launch_shared_gate_mul_bwd_c2560_bf16",
    "launch_shared_gate_mul_add_fwd_c2560_bf16",
    "launch_shared_gate_mul_fwd_c2048_bf16",
    "launch_shared_gate_mul_bwd_c2048_bf16",
    "launch_shared_gate_mul_add_fwd_c2048_bf16",
)


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_SHARED_EXPERT_GATE_CUDA", "1") == "1" and resolve_kernel_so(_LOCAL_SO) is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(_LOCAL_SO, cu_source_path=_LOCAL_CU, required_symbols=_REQ_SYMS, tag="SHARED-EXPERT-GATE-CUDA")
        if lib is not None:
            for c in SUPPORTED_C:
                fwd_fn = getattr(lib, f"launch_shared_gate_mul_fwd_c{c}_bf16")
                fwd_fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ]
                fwd_fn.restype = ctypes.c_int
                bwd_fn = getattr(lib, f"launch_shared_gate_mul_bwd_c{c}_bf16")
                bwd_fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ]
                bwd_fn.restype = ctypes.c_int
                add_fn = getattr(lib, f"launch_shared_gate_mul_add_fwd_c{c}_bf16")
                add_fn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                ]
                add_fn.restype = ctypes.c_int
            _LIB = lib
    return _LIB


class _FusedSharedExpertGateMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, gate_score: torch.Tensor) -> torch.Tensor:
        x_c = x.contiguous()
        g_c = gate_score.contiguous()
        c_dim = int(x_c.shape[-1])
        T = x_c.numel() // c_dim
        lib = _get_lib()
        y = None
        if T > 0 and c_dim in SUPPORTED_C and lib is not None and (x_c.data_ptr() & 15) == 0:
            cand = torch.empty_like(x_c)
            if (cand.data_ptr() & 15) == 0:
                stream = torch.cuda.current_stream(x_c.device).cuda_stream
                fn = getattr(lib, f"launch_shared_gate_mul_fwd_c{c_dim}_bf16")
                rc = fn(
                    x_c.data_ptr(), g_c.data_ptr(), cand.data_ptr(), int(T), ctypes.c_void_p(stream),
                )
                if rc == 0:
                    y = cand
        if y is None:
            y = (x_c.float() * g_c.float()).to(dtype=x_c.dtype) if T > 0 else torch.empty_like(x_c)
        ctx.save_for_backward(x_c, g_c)
        ctx.g_shape = gate_score.shape
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        dy_c = dy.to(dtype=torch.bfloat16).contiguous() if (dy.dtype != torch.bfloat16 or not dy.is_contiguous()) else dy
        c_dim = int(dy_c.shape[-1])
        T = dy_c.numel() // c_dim
        lib = _get_lib()
        if (
            T > 0
            and c_dim in SUPPORTED_C
            and lib is not None
            and (dy_c.data_ptr() & 15) == 0
            and (x_c.data_ptr() & 15) == 0
        ):
            dx = torch.empty_like(dy_c)
            dg = torch.empty(ctx.g_shape, dtype=g_c.dtype, device=g_c.device)
            if (dx.data_ptr() & 15) == 0:
                stream = torch.cuda.current_stream(dy_c.device).cuda_stream
                fn = getattr(lib, f"launch_shared_gate_mul_bwd_c{c_dim}_bf16")
                rc = fn(
                    dy_c.data_ptr(), x_c.data_ptr(), g_c.data_ptr(),
                    dx.data_ptr(), dg.data_ptr(), int(T), ctypes.c_void_p(stream),
                )
                if rc == 0:
                    return dx.to(dtype=x_c.dtype), dg
        dx = (dy.float() * g_c.float()).to(dtype=x_c.dtype)
        dg = (dy.float() * x_c.float()).sum(dim=-1, keepdim=True).view(ctx.g_shape).to(dtype=g_c.dtype)
        return dx, dg


@torch.compiler.disable
def fused_shared_gate_mul(x: torch.Tensor, gate_score: torch.Tensor) -> torch.Tensor:
    if (
        x.is_cuda
        and gate_score.is_cuda
        and x.dtype == torch.bfloat16
        and gate_score.dtype == torch.bfloat16
        and x.shape[-1] in SUPPORTED_C
        and gate_score.shape[-1] == 1
        and x.shape[:-1] == gate_score.shape[:-1]
    ):
        return _FusedSharedExpertGateMul.apply(x, gate_score)
    return x * gate_score




class _DeferredSharedGate:
    __slots__ = ("x", "gate_score")
    def __init__(self, x: torch.Tensor, gate_score: torch.Tensor):
        self.x = x
        self.gate_score = gate_score


class _FusedSharedExpertGateMulAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, moe_out: torch.Tensor, x: torch.Tensor, gate_score: torch.Tensor) -> torch.Tensor:
        m_c = moe_out.contiguous()
        x_c = x.contiguous()
        g_c = gate_score.contiguous()
        c_dim = int(x_c.shape[-1])
        T = x_c.numel() // c_dim
        lib = _get_lib()
        y = None
        if T > 0 and c_dim in SUPPORTED_C and lib is not None and (m_c.data_ptr() & 15) == 0 and (x_c.data_ptr() & 15) == 0:
            cand = torch.empty_like(m_c)
            if (cand.data_ptr() & 15) == 0:
                stream = torch.cuda.current_stream(x_c.device).cuda_stream
                fn = getattr(lib, f"launch_shared_gate_mul_add_fwd_c{c_dim}_bf16")
                rc = fn(
                    m_c.data_ptr(), x_c.data_ptr(), g_c.data_ptr(), cand.data_ptr(), int(T), ctypes.c_void_p(stream),
                )
                if rc == 0:
                    y = cand
        if y is None:
            y = (m_c + (x_c.float() * g_c.float()).to(dtype=x_c.dtype)) if T > 0 else torch.empty_like(m_c)
        ctx.save_for_backward(x_c, g_c)
        ctx.g_shape = gate_score.shape
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, g_c = ctx.saved_tensors
        cur = torch.cuda.current_stream(x_c.device)
        x_c.record_stream(cur)
        g_c.record_stream(cur)
        dy_c = dy.to(dtype=torch.bfloat16).contiguous() if (dy.dtype != torch.bfloat16 or not dy.is_contiguous()) else dy
        c_dim = int(dy_c.shape[-1])
        T = dy_c.numel() // c_dim
        lib = _get_lib()
        if (
            T > 0
            and c_dim in SUPPORTED_C
            and lib is not None
            and (dy_c.data_ptr() & 15) == 0
            and (x_c.data_ptr() & 15) == 0
        ):
            dx = torch.empty_like(dy_c)
            dg = torch.empty(ctx.g_shape, dtype=g_c.dtype, device=g_c.device)
            if (dx.data_ptr() & 15) == 0:
                fn = getattr(lib, f"launch_shared_gate_mul_bwd_c{c_dim}_bf16")
                rc = fn(
                    dy_c.data_ptr(), x_c.data_ptr(), g_c.data_ptr(),
                    dx.data_ptr(), dg.data_ptr(), int(T), ctypes.c_void_p(cur.cuda_stream),
                )
                if rc == 0:
                    return dy, dx.to(dtype=x_c.dtype), dg
        # P0-01: gate_score is already post-sigmoid; never apply sigmoid twice!
        dx = (dy.float() * g_c.float()).to(dtype=x_c.dtype)
        dg = (dy.float() * x_c.float()).sum(dim=-1, keepdim=True)
        return dy, dx, dg.view(ctx.g_shape).to(dtype=g_c.dtype)


@torch.compiler.disable
def fused_shared_gate_mul_add(moe_out: torch.Tensor, x: torch.Tensor, gate_score: torch.Tensor) -> torch.Tensor:
    if (
        moe_out.is_cuda
        and x.is_cuda
        and gate_score.is_cuda
        and moe_out.dtype == torch.bfloat16
        and x.dtype == torch.bfloat16
        and gate_score.dtype == torch.bfloat16
        and x.shape[-1] in SUPPORTED_C
        and moe_out.shape == x.shape
        and gate_score.shape[-1] == 1
        and x.shape[:-1] == gate_score.shape[:-1]
    ):
        return _FusedSharedExpertGateMulAdd.apply(moe_out, x, gate_score)
    return moe_out + (x * gate_score)


def maybe_install() -> bool:
    """Hook SharedExpertMLP.forward and SharedExpertMLP.get_output when MILES_SHARED_EXPERT_GATE_CUDA=1."""
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    try:
        from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
        from megatron.core.transformer.moe.moe_layer import MoELayer
        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher, MoEFlexTokenDispatcher
        from megatron.core.transformer.mlp import MLP
    except Exception as exc:
        print(f"[SHARED-EXPERT-GATE-CUDA] Install failed: {exc!r}", flush=True)
        return False
    if _get_lib() is None:
        return False

    orig_forward = SharedExpertMLP.forward
    orig_get_output = SharedExpertMLP.get_output
    orig_postprocess = MoELayer.postprocess
    orig_combine_postprocess = MoEAlltoAllTokenDispatcher.combine_postprocess
    orig_flex_combine_postprocess = MoEFlexTokenDispatcher.combine_postprocess

    def _fast_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output, output_bias = MLP.forward(self, hidden_states)
        if output_bias is not None:
            output = output + output_bias
        if self.use_shared_expert_gate:
            logits = torch.nn.functional.linear(hidden_states, self.gate_weight)
            gate_score = torch.nn.functional.sigmoid(logits)
            output = fused_shared_gate_mul(output, gate_score)
        return output

    def _fast_get_output(self):
        cur = torch.cuda.current_stream()
        cur.wait_stream(self.stream)
        out_x = self.cached_output
        if out_x is not None:
            out_x.record_stream(cur)
        if self.use_shared_expert_gate:
            assert self.gate_score is not None
            gs = self.gate_score
            gs.record_stream(cur)
            out = _DeferredSharedGate(out_x, gs)
            self.gate_score = None
        else:
            out = out_x
        self.cached_output = None
        return out

    def _fast_combine_postprocess(self, hidden_states: torch.Tensor):
        se = self.shared_experts
        if se is None:
            return orig_combine_postprocess(self, hidden_states)
        self.shared_experts = None
        try:
            output = orig_combine_postprocess(self, hidden_states)
        finally:
            self.shared_experts = se
        sh = se.get_output()
        if isinstance(sh, _DeferredSharedGate):
            return fused_shared_gate_mul_add(output, sh.x, sh.gate_score)
        output += sh
        return output

    def _fast_postprocess(self, output: torch.Tensor, shared_expert_output):
        if isinstance(shared_expert_output, _DeferredSharedGate):
            output = orig_postprocess(self, output, None)
            return fused_shared_gate_mul_add(output, shared_expert_output.x, shared_expert_output.gate_score)
        return orig_postprocess(self, output, shared_expert_output)

    # Preserve overlap_state_check decorator on get_output if present
    SharedExpertMLP.forward = _fast_forward
    MoELayer.postprocess = _fast_postprocess
    def _fast_flex_combine_postprocess(self, hidden_states: torch.Tensor):
        se = self.shared_experts
        if se is None:
            return orig_flex_combine_postprocess(self, hidden_states)
        self._comm_manager.release_router_probs()
        se.linear_fc2_forward(hidden_states)
        se.post_forward_comm()
        sh = se.get_output()
        if isinstance(sh, _DeferredSharedGate):
            out = fused_shared_gate_mul_add(hidden_states, sh.x, sh.gate_score)
            return out.view(self.hidden_shape)
        hidden_states += sh
        return hidden_states.view(self.hidden_shape)

    MoEAlltoAllTokenDispatcher.combine_postprocess = _fast_combine_postprocess
    MoEFlexTokenDispatcher.combine_postprocess = _fast_flex_combine_postprocess
    if hasattr(orig_get_output, "__wrapped__"):
        # Re-apply overlap_state_check by wrapping inner only if needed; simplest: inspect & keep state update
        from megatron.core.transformer.moe.shared_experts import overlap_state_check, SharedExpertState
        SharedExpertMLP.get_output = overlap_state_check(
            SharedExpertState.POST_FORWARD_COMM_DONE, SharedExpertState.IDLE
        )(_fast_get_output)
    else:
        SharedExpertMLP.get_output = _fast_get_output

    _INSTALLED = True
    print(f"[SHARED-EXPERT-GATE-CUDA] Installed sm_103a 128-bit SharedExpert gate mul (pid={os.getpid()})", flush=True)
    return True
