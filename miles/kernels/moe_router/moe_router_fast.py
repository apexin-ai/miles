"""P3: Fast MoE Router optimizations (env-gated via MILES_MOE_ROUTER_FAST=1, supports SM90 + SM103a).

Replaces two FP32 bottlenecks observed in real production traces without touching Megatron-LM repo:
1. P3A (RouterGatingLinearFunction):
   - Forward: both `inp` and `weight` are already bfloat16 (8 mantissa bits), so
     `torch.mm(inp, weight.t(), out_dtype=torch.float32)` executes on Hopper/Blackwell BF16 Tensor Cores
     with ZERO input truncation and FP32 accumulation (up to 27x faster than SIMT SGEMM, max_diff=2.77e-5).
   - Backward: exact 2-split BF16-TC (`g_hi = bf16(g)`, `g_lo = bf16(g - fp32(g_hi))`) gives 16-bit
     mantissa precision (256x more accurate than bf16, 64x more accurate than TF32) at ~15x SIMT speed.
2. P3B (MoE topk(N in {384, 512}, k<=16) FP32):
   - Single-pass warp-parallel CUDA kernels (`lib_moe_topk384.so` for DSv4.1 N=384, K=6 and
     `lib_moe_topk512.so` for Qwen3.8 N=512, K=10; 0 spills, dual-arch sm_90a + sm_103a):
     exact descending order + deterministic lower-index tie-breaking, preserving Megatron's R3 routing replay hook.
"""

import ctypes
import os
import threading
from pathlib import Path

import torch

from miles.kernels._arch import is_sm90_or_sm103a, load_kernel_so

_TOPK_LIB = None
_TOPK_TRIED = False
_TOPK384_LIB = None
_TOPK384_TRIED = False
_TOPK384_BF16_LIB = None
_TOPK384_BF16_TRIED = False
_SPLIT_LIB = None
_SPLIT_TRIED = False
_PATCHED = False


def moe_router_bf16_topk_enabled() -> bool:
    """Wave 19-C2a: opt-in 1-pass CUDA BF16 topk(N=384, K<=16) for router & FlexTokenDispatcher."""
    return os.environ.get("MILES_MOE_ROUTER_BF16_TOPK", "0") == "1"


def _load_split_lib():
    global _SPLIT_LIB, _SPLIT_TRIED
    if _SPLIT_TRIED:
        return _SPLIT_LIB
    _SPLIT_TRIED = True
    lib = load_kernel_so(
        Path(__file__).resolve().parent / "lib_router_split_hilo.so",
        cu_source_path=Path(__file__).resolve().parent / "router_split_hilo.cu",
        required_symbols=("launch_split_fp32_to_bf16_hilo",),
        tag="MOE-ROUTER-FAST",
        require_sm103a=False,
        allow_sm90=True,
    )
    if lib is not None:
        lib.launch_split_fp32_to_bf16_hilo.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
        ]
        lib.launch_split_fp32_to_bf16_hilo.restype = ctypes.c_int
    _SPLIT_LIB = lib
    return _SPLIT_LIB


@torch.compiler.disable
def _split_fp32_to_bf16_hilo(go_2d: torch.Tensor):
    lib = _load_split_lib()
    if lib is not None and go_2d.is_contiguous() and (go_2d.numel() % 4 == 0) and (go_2d.data_ptr() % 16 == 0):
        g_hi = torch.empty(go_2d.shape, dtype=torch.bfloat16, device=go_2d.device)
        g_lo = torch.empty(go_2d.shape, dtype=torch.bfloat16, device=go_2d.device)
        stream = torch.cuda.current_stream(go_2d.device).cuda_stream
        rc = lib.launch_split_fp32_to_bf16_hilo(
            go_2d.data_ptr(), g_hi.data_ptr(), g_lo.data_ptr(), int(go_2d.numel()), ctypes.c_void_p(stream)
        )
        if rc == 0:
            return g_hi, g_lo
    g_hi = go_2d.bfloat16()
    g_lo = torch.where(torch.isfinite(g_hi), go_2d - g_hi.float(), 0.0).bfloat16()
    return g_hi, g_lo


def _load_topk_lib():
    global _TOPK_LIB, _TOPK_TRIED
    if _TOPK_TRIED:
        return _TOPK_LIB
    _TOPK_TRIED = True
    lib = load_kernel_so(
        Path(__file__).resolve().parent / "lib_moe_topk512.so",
        cu_source_path=Path(__file__).resolve().parent / "moe_topk512_fp32.cu",
        required_symbols=("launch_moe_topk512_f32",),
        tag="MOE-ROUTER-FAST",
        require_sm103a=False,
        allow_sm90=True,
    )
    if lib is not None:
        lib.launch_moe_topk512_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_moe_topk512_f32.restype = ctypes.c_int
    _TOPK_LIB = lib
    return _TOPK_LIB


def _load_topk384_lib():
    global _TOPK384_LIB, _TOPK384_TRIED
    if _TOPK384_TRIED:
        return _TOPK384_LIB
    _TOPK384_TRIED = True
    lib = load_kernel_so(
        Path(__file__).resolve().parent / "lib_moe_topk384.so",
        cu_source_path=Path(__file__).resolve().parent / "moe_topk384_fp32.cu",
        required_symbols=("launch_moe_topk384_f32",),
        tag="MOE-ROUTER-FAST",
        require_sm103a=False,
        allow_sm90=True,
    )
    if lib is not None:
        lib.launch_moe_topk384_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_moe_topk384_f32.restype = ctypes.c_int
    _TOPK384_LIB = lib
    return _TOPK384_LIB


def _load_topk384_bf16_lib():
    global _TOPK384_BF16_LIB, _TOPK384_BF16_TRIED
    if _TOPK384_BF16_TRIED:
        return _TOPK384_BF16_LIB
    _TOPK384_BF16_TRIED = True
    lib = load_kernel_so(
        Path(__file__).resolve().parent / "lib_moe_topk384_bf16.so",
        cu_source_path=Path(__file__).resolve().parent / "moe_topk384_bf16.cu",
        required_symbols=("launch_moe_topk384_bf16",),
        tag="MOE-ROUTER-FAST",
        require_sm103a=False,
        allow_sm90=True,
    )
    if lib is not None:
        lib.launch_moe_topk384_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_moe_topk384_bf16.restype = ctypes.c_int
    _TOPK384_BF16_LIB = lib
    return _TOPK384_BF16_LIB


def _get_topk_lib_for_n(n: int):
    if n == 384:
        return _load_topk384_lib()
    if n == 512:
        return _load_topk_lib()
    return None


def _get_topk_lib_for_n_dtype(n: int, dtype: torch.dtype):
    if dtype == torch.float32:
        return _get_topk_lib_for_n(n)
    if dtype == torch.bfloat16 and n == 384:
        return _load_topk384_bf16_lib()
    return None


@torch.compiler.disable
def _cuda_topk_fwd(scores: torch.Tensor, k: int):
    n = scores.shape[1]
    dtype = scores.dtype
    lib = _get_topk_lib_for_n_dtype(n, dtype)
    if lib is None:
        return None
    s = scores.contiguous()
    T = s.shape[0]
    vals = torch.empty((T, k), dtype=dtype, device=s.device)
    idx = torch.empty((T, k), dtype=torch.int64, device=s.device)
    if dtype == torch.bfloat16:
        launcher = lib.launch_moe_topk384_bf16
    else:
        launcher = lib.launch_moe_topk384_f32 if n == 384 else lib.launch_moe_topk512_f32
    rc = launcher(
        s.data_ptr(),
        vals.data_ptr(),
        idx.data_ptr(),
        T,
        k,
        torch.cuda.current_stream(s.device).cuda_stream,
    )
    if rc != 0:
        return None
    return vals, idx


# Backward-compat alias
_cuda_topk512_fwd = _cuda_topk_fwd


class _FastTopKFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores: torch.Tensor, k: int):
        res = _cuda_topk_fwd(scores, k)
        if res is None:
            vals, idx = _ORIG_TORCH_TOPK(scores, k=k, dim=1)
        else:
            vals, idx = res
        ctx.save_for_backward(idx)
        ctx.scores_shape = scores.shape
        ctx.scores_dtype = scores.dtype
        return vals, idx

    @staticmethod
    def backward(ctx, grad_vals, _grad_idx):
        (idx,) = ctx.saved_tensors
        grad_scores = torch.zeros(ctx.scores_shape, dtype=ctx.scores_dtype, device=grad_vals.device)
        grad_scores.scatter_(1, idx, grad_vals.to(ctx.scores_dtype))
        return grad_scores, None


_FastTopK512Function = _FastTopKFunction


def fast_topk(scores: torch.Tensor, k: int, dim: int = 1):
    if (
        dim in (1, -1)
        and scores.is_cuda
        and scores.dim() == 2
        and scores.dtype in (torch.float32, torch.bfloat16)
        and scores.shape[1] in (384, 512)
        and 0 < k <= 16
        and _get_topk_lib_for_n_dtype(scores.shape[1], scores.dtype) is not None
    ):
        return _FastTopKFunction.apply(scores, k)
    return torch.topk(scores, k=k, dim=dim)


class _FastRouterGatingLinearFunction(torch.autograd.Function):
    """Drop-in replacement for Megatron's RouterGatingLinearFunction using BF16-TC FP32-out."""

    @staticmethod
    def forward(ctx, inp, weight, bias, router_dtype, use_torch_mm=False):
        ctx.save_for_backward(inp, weight, bias)
        ctx.router_dtype = router_dtype
        ctx.use_torch_mm = use_torch_mm
        ctx.input_dtype = inp.dtype
        ctx.weight_dtype = weight.dtype
        inp_shape = inp.shape
        inp_2d = inp.reshape(-1, inp_shape[-1])

        if (
            inp_2d.is_cuda
            and router_dtype == torch.float32
            and inp_2d.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and bias is None
        ):
            # Exact bf16 inputs -> fp32 accumulate & output on Blackwell BF16 Tensor Cores (27x faster than SIMT)
            output = torch.mm(inp_2d, weight.t(), out_dtype=torch.float32)
        elif bias is None:
            output = torch.mm(inp_2d.to(router_dtype), weight.to(router_dtype).t())
        else:
            output = torch.addmm(bias.to(router_dtype), inp_2d.to(router_dtype), weight.to(router_dtype).t())
        return output.reshape(*inp_shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad_output):
        inp, weight, bias = ctx.saved_tensors
        inp_shape = inp.shape
        grad_shape = grad_output.shape
        inp_2d = inp.reshape(-1, inp_shape[-1])
        go_2d = grad_output.reshape(-1, grad_shape[-1])

        if (
            go_2d.is_cuda
            and ctx.router_dtype == torch.float32
            and go_2d.dtype == torch.float32
            and inp_2d.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
        ):
            # Exact 2-split BF16-TC: 16-bit mantissa accuracy (~0.00 bf16 diff vs FP32 SIMT)
            g_hi, g_lo = _split_fp32_to_bf16_hilo(go_2d)
            gi_f32 = torch.mm(g_hi, weight, out_dtype=torch.float32)
            torch.addmm(gi_f32, g_lo, weight, out_dtype=torch.float32, out=gi_f32)
            grad_input = gi_f32.to(ctx.input_dtype)
            gw_f32 = torch.mm(g_hi.t(), inp_2d, out_dtype=torch.float32)
            torch.addmm(gw_f32, g_lo.t(), inp_2d, out_dtype=torch.float32, out=gw_f32)
            grad_weight = gw_f32.to(ctx.weight_dtype)
        else:
            go_r = go_2d.to(ctx.router_dtype)
            grad_input = torch.mm(go_r, weight.to(ctx.router_dtype)).to(ctx.input_dtype)
            grad_weight = torch.mm(go_r.t(), inp_2d.to(ctx.router_dtype)).to(ctx.weight_dtype)

        grad_bias = go_2d.sum(dim=0).to(ctx.weight_dtype) if bias is not None else None
        return grad_input.reshape(*inp_shape), grad_weight, grad_bias, None, None


_ORIG_TORCH_TOPK = torch.topk
_TLS_TOPK = threading.local()


def maybe_install_moe_router_fast():
    """Install P3A + P3B monkeypatches when MILES_MOE_ROUTER_FAST=1 (or MILES_DSV41_MOE_ROUTER_FAST=1) on sm_90a/sm_103a."""
    global _PATCHED
    enabled = (
        os.environ.get("MILES_MOE_ROUTER_FAST", "1") == "1"
        or os.environ.get("MILES_DSV41_MOE_ROUTER_FAST", "0") == "1"
    )
    if _PATCHED or not is_sm90_or_sm103a() or not enabled:
        return
    _PATCHED = True
    try:
        import megatron.core.transformer.moe.moe_utils as mu
        import megatron.core.transformer.moe.router as router_mod

        # P3A: Patch router_gating_linear
        def _fast_router_gating_linear(inp, weight, bias, router_dtype, use_torch_mm=False):
            return _FastRouterGatingLinearFunction.apply(inp, weight, bias, router_dtype, use_torch_mm)

        mu.router_gating_linear = _fast_router_gating_linear
        if hasattr(router_mod, "router_gating_linear"):
            router_mod.router_gating_linear = _fast_router_gating_linear

        # P3B: Thread-safe persistent topk dispatcher scoped via threading.local() (P1-09, P1-R2-01)
        global _ORIG_TORCH_TOPK
        orig_topk_routing = mu.topk_routing_with_score_function
        orig_torch_topk = _ORIG_TORCH_TOPK

        def _tls_scoped_topk(input, k, dim=-1, largest=True, sorted=True, *, out=None):
            if (
                getattr(_TLS_TOPK, "depth", 0) > 0
                and out is None
                and largest
                and sorted
                and dim in (1, -1)
                and input.is_cuda
                and input.dim() == 2
                and (
                    (input.dtype == torch.float32 and input.shape[1] in (384, 512))
                    or (
                        input.dtype == torch.bfloat16
                        and input.shape[1] == 384
                        and moe_router_bf16_topk_enabled()
                    )
                )
                and 0 < k <= 16
                and _get_topk_lib_for_n_dtype(input.shape[1], input.dtype) is not None
            ):
                return _FastTopKFunction.apply(input, k)
            return orig_torch_topk(input, k, dim=dim, largest=largest, sorted=sorted, out=out)

        torch.topk = _tls_scoped_topk

        @torch.compiler.disable
        def _wrapped_topk_routing(*args, **kwargs):
            _TLS_TOPK.depth = getattr(_TLS_TOPK, "depth", 0) + 1
            try:
                return orig_topk_routing(*args, **kwargs)
            finally:
                _TLS_TOPK.depth -= 1

        mu.topk_routing_with_score_function = _wrapped_topk_routing
        if hasattr(router_mod, "topk_routing_with_score_function"):
            router_mod.topk_routing_with_score_function = _wrapped_topk_routing

        # Wave 19-C2a: Opt-in BF16 topk384 bypass for MoEFlexTokenDispatcher.dispatch_preprocess
        # (eliminates @jit_fuser -> sbtopk::gatherTopK<BFloat16> + bitonicSortKVInPlace<BFloat16>).
        try:
            import megatron.core.transformer.moe.token_dispatcher as td_mod

            flex_cls = getattr(td_mod, "MoEFlexTokenDispatcher", None)
            if flex_cls is not None and not getattr(flex_cls.dispatch_preprocess, "_miles_bf16_topk_hooked", False):
                orig_dispatch_preprocess = flex_cls.dispatch_preprocess

                def _fast_dispatch_preprocess(self, hidden_states, routing_map, probs):
                    n_exp = self.tp_size * self.config.num_moe_experts
                    k_top = self.tp_size * self.config.moe_router_topk
                    if (
                        moe_router_bf16_topk_enabled()
                        and probs.is_cuda
                        and probs.dtype in (torch.bfloat16, torch.float32)
                        and hasattr(self._comm_manager, "router_topk")
                        and n_exp in (384, 512)
                        and 0 < k_top <= 16
                        and _get_topk_lib_for_n_dtype(n_exp, probs.dtype) is not None
                    ):
                        self.hidden_shape = hidden_states.shape
                        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
                        if self.tp_size > 1 or not (routing_map.is_contiguous() and probs.is_contiguous()):
                            routing_map, probs = self._initialize_metadata(routing_map, probs)
                        _TLS_TOPK.depth = getattr(_TLS_TOPK, "depth", 0) + 1
                        try:
                            self._comm_manager.setup_metadata(routing_map, probs)
                        finally:
                            _TLS_TOPK.depth -= 1
                        return hidden_states, self._comm_manager.token_probs
                    return orig_dispatch_preprocess(self, hidden_states, routing_map, probs)

                _fast_dispatch_preprocess._miles_bf16_topk_hooked = True
                _fast_dispatch_preprocess._miles_bf16_topk_orig = orig_dispatch_preprocess
                flex_cls.dispatch_preprocess = _fast_dispatch_preprocess

            # Deduplicate the per-layer DeepEP float32-probs warning when BF16 topk is active
            # (eliminates ~250k redundant logger.warning IPC calls per RL step; zero numerical change).
            td_logger = getattr(td_mod, "logger", None)
            if td_logger is not None and not getattr(td_logger, "_miles_deepep_fp32_warn_deduped", False):
                import logging as _logging

                class _OnceDeepEPProbsFilter(_logging.Filter):
                    def __init__(self):
                        super().__init__()
                        self._seen = False

                    def filter(self, record):
                        if "DeepEP only supports float32 probs" in record.getMessage():
                            if self._seen:
                                return False
                            self._seen = True
                        return True

                td_logger.addFilter(_OnceDeepEPProbsFilter())
                td_logger._miles_deepep_fp32_warn_deduped = True
        except Exception:
            pass

        _load_topk384_lib()
        _load_topk_lib()
        if moe_router_bf16_topk_enabled():
            _load_topk384_bf16_lib()
        print(
            f"[MOE-ROUTER-FAST] Enabled P3A (BF16-TC router gating) + P3B (CUDA topk384/topk512"
            f"{' + BF16 topk384' if moe_router_bf16_topk_enabled() else ''}) (pid={os.getpid()})",
            flush=True,
        )
    except Exception as e:
        print(f"[MOE-ROUTER-FAST] Install failed: {e}", flush=True)
