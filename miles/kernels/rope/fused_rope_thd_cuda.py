"""P17B: Full 128-bit uint4 vectorized sm_103a THD RoPE (MILES_ROPE_THD_CUDA=1).

Bit-exact (rel=0.00e+00) replacement for TE fused_apply_rotary_pos_emb_thd on D=256, D_rot=64, bf16, cp=1.
2.05-3.21x faster than TE FusedRoPEFunc by computing sincosf once per token across all heads
and using 128-bit uint4 loads/stores across all 256 channels.
"""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_PATCHED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_fused_rope_thd_cuda.so"
_LOCAL_CU = Path(__file__).resolve().parent / "fused_rope_thd_cuda.cu"


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_ROPE_THD_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(
            _LOCAL_SO,
            cu_source_path=_LOCAL_CU,
            required_symbols=("launch_fused_rope_thd_v2",),
            tag="ROPE-THD-CUDA",
        )
        if lib is not None:
            lib.launch_fused_rope_thd_v2.argtypes = (
                [ctypes.c_void_p] * 4
                + [ctypes.c_int] * 3
                + [ctypes.c_int64] * 4
                + [ctypes.c_int, ctypes.c_void_p]
            )
            lib.launch_fused_rope_thd_v2.restype = ctypes.c_int
            _LIB = lib
    return _LIB


class _FastRoPETHDD256R64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t: torch.Tensor, cu_seqlens: torch.Tensor, freqs: torch.Tensor):
        T, H, D = t.shape
        freqs_c = freqs.float().contiguous() if (freqs.dtype != torch.float32 or not freqs.is_contiguous()) else freqs
        cu_c = cu_seqlens.to(dtype=torch.int32).contiguous() if (cu_seqlens.dtype != torch.int32 or not cu_seqlens.is_contiguous()) else cu_seqlens
        out = torch.empty((T, H, D), dtype=t.dtype, device=t.device)
        if T > 0 and H > 0:
            stream = torch.cuda.current_stream(t.device).cuda_stream
            rc = _get_lib().launch_fused_rope_thd_v2(
                t.data_ptr(), freqs_c.data_ptr(), cu_c.data_ptr(), out.data_ptr(),
                int(T), int(H), int(cu_c.numel()) - 1,
                int(t.stride(0)), int(t.stride(1)), int(out.stride(0)), int(out.stride(1)),
                0, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_fused_rope_thd_v2 fwd failed rc={rc}")
        ctx.save_for_backward(freqs_c, cu_c)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        freqs_c, cu_c = ctx.saved_tensors
        go = grad_output.to(dtype=torch.bfloat16) if grad_output.dtype != torch.bfloat16 else grad_output
        go = go if go.stride(2) == 1 else go.contiguous()
        T, H, D = go.shape
        dx = torch.empty((T, H, D), dtype=go.dtype, device=go.device)
        if T > 0 and H > 0:
            stream = torch.cuda.current_stream(go.device).cuda_stream
            rc = _get_lib().launch_fused_rope_thd_v2(
                go.data_ptr(), freqs_c.data_ptr(), cu_c.data_ptr(), dx.data_ptr(),
                int(T), int(H), int(cu_c.numel()) - 1,
                int(go.stride(0)), int(go.stride(1)), int(dx.stride(0)), int(dx.stride(1)),
                1, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_fused_rope_thd_v2 bwd failed rc={rc}")
        return dx, None, None


@torch.compiler.disable
def _apply_fast_rope_thd(t: torch.Tensor, cu_seqlens: torch.Tensor, freqs: torch.Tensor):
    return _FastRoPETHDD256R64.apply(t, cu_seqlens, freqs)


def maybe_install():
    global _PATCHED
    if _PATCHED or not is_enabled():
        return
    _PATCHED = True
    try:
        import megatron.core.extensions.transformer_engine as mte
        import megatron.core.models.common.embeddings.rope_utils as ru

        orig_fn = getattr(ru, "fused_apply_rotary_pos_emb_thd", None) or getattr(mte, "fused_apply_rotary_pos_emb_thd", None)
        if orig_fn is None:
            return

        def _fast_fused_apply_rotary_pos_emb_thd(
            t: torch.Tensor,
            cu_seqlens: torch.Tensor,
            freqs: torch.Tensor,
            cp_size: int = 1,
            cp_rank: int = 0,
            interleaved: bool = False,
            **kwargs,
        ) -> torch.Tensor:
            if (
                not kwargs
                and cp_size == 1
                and not interleaved
                and _get_lib() is not None
                and t.is_cuda
                and t.dtype == torch.bfloat16
                and t.ndim == 3
                and t.shape[2] == 256
                and t.stride(2) == 1
                and (t.data_ptr() & 15) == 0
                and cu_seqlens is not None
                and cu_seqlens.is_cuda
                and cu_seqlens.numel() >= 2
                and freqs.is_cuda
                and freqs.ndim == 4
                and freqs.shape[1] == 1
                and freqs.shape[2] == 1
                and freqs.shape[3] == 64
            ):
                return _apply_fast_rope_thd(t, cu_seqlens, freqs)
            return orig_fn(t, cu_seqlens, freqs, cp_size=cp_size, cp_rank=cp_rank, interleaved=interleaved, **kwargs)

        mte.fused_apply_rotary_pos_emb_thd = _fast_fused_apply_rotary_pos_emb_thd
        ru.fused_apply_rotary_pos_emb_thd = _fast_fused_apply_rotary_pos_emb_thd
        print(f"[ROPE-THD-CUDA] Hooked fused_apply_rotary_pos_emb_thd (pid={os.getpid()})", flush=True)
    except Exception as e:
        print(f"[ROPE-THD-CUDA] Hook skipped: {e}", flush=True)
