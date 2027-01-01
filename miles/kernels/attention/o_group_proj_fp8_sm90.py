"""SM90a Fused Inverse-RoPE + DeepGEMM Blockwise FP8 `o_group_proj` for DeepSeek-V4.1.

Replaces the 671 MB `torch.cat((o[..., :-64], apply_rotary_emb(o[..., -64:].clone(), inverse=True)))`
+ BF16 `GroupedMatmul` (`torch.einsum`) in `DeepSeekV41Attention` (when `n_local_groups == 1`, TP=8)
with a single read-only CUDA inverse-RoPE + FP8 quant kernel + DeepGEMM FP8 NT GEMM (fwd + dgrad + wgrad).
Leaves `o` completely untouched so DSA backward's `delta = sum(o * do)` stays exact.

Toggle via environment variable:
    MILES_DSV41_O_GROUP_FP8_SM90=1
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import torch

try:
    import deep_gemm
except ImportError:
    deep_gemm = None

from miles.kernels._arch import is_sm90

_LIB: Optional[ctypes.CDLL] = None
_LIB_TRIED = False
_CU_PATH = Path(__file__).resolve().parent / "o_group_proj_fp8_sm90.cu"
_LOCAL_SO = Path(__file__).resolve().parent / "lib_o_group_proj_fp8_sm90.so"


def is_enabled() -> bool:
    return (
        deep_gemm is not None
        and is_sm90()
        and os.environ.get("MILES_DSV41_O_GROUP_FP8_SM90", "0") == "1"
    )


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not is_sm90() or not _CU_PATH.is_file():
        return None
    sha16 = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("CUDA_CACHE_PATH", "/tmp/miles_sm90_cache")) / "o_group_proj_fp8_sm90" / sha16
    so_path = _LOCAL_SO if _LOCAL_SO.is_file() else (cache_dir / "lib_o_group_proj_fp8_sm90.so")
    if not so_path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_so = tempfile.mkstemp(prefix=".lib_o_group_proj_fp8_sm90.", suffix=".so", dir=str(cache_dir))
        os.close(fd)
        try:
            subprocess.check_call(
                ["nvcc", "-O3", "-arch=sm_90a", "--shared", "-Xcompiler", "-fPIC", str(_CU_PATH), "-o", tmp_so],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            os.chmod(tmp_so, 0o444)
            os.replace(tmp_so, so_path)
        except Exception as exc:
            try:
                os.unlink(tmp_so)
            except OSError:
                pass
            print(f"[O-GROUP-FP8-SM90] nvcc compile failed ({exc}); falling back", flush=True)
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.launch_inv_rope_quant.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.launch_inv_rope_quant.restype = ctypes.c_int
    lib.launch_fwd_rope_tail64_inplace.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.launch_fwd_rope_tail64_inplace.restype = ctypes.c_int
    lib.launch_quant_row_col_2d.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_quant_row_col_2d.restype = ctypes.c_int
    lib.launch_quant_weight_2d_block128.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.launch_quant_weight_2d_block128.restype = ctypes.c_int
    _LIB = lib
    return _LIB


class _FusedInvRopeOGroupFP8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o: torch.Tensor, weight: torch.Tensor, freqs_cis: torch.Tensor, save_for_bwd: bool):
        lib = _compile_or_load_lib()
        assert lib is not None
        B, S_loc, H_loc, D_loc = o.shape
        K_loc = H_loc * D_loc
        M = B * S_loc
        R_loc = weight.shape[0]
        assert D_loc == 512 and freqs_cis.shape[-1] == 32 and (M % 128 == 0) and (K_loc % 128 == 0) and (R_loc % 128 == 0)

        f_real = torch.view_as_real(freqs_cis.contiguous()).contiguous()
        if B > 1 and f_real.shape[0] == S_loc:
            f_real = f_real.unsqueeze(0).expand(B, S_loc, 32, 2).contiguous().view(M, 32, 2)

        aligned_M = deep_gemm.get_tma_aligned_size(M, 4)
        row_fp8 = torch.empty((M, K_loc), device=o.device, dtype=torch.float8_e4m3fn)
        row_sf_buf = torch.empty((K_loc // 128, aligned_M), device=o.device, dtype=torch.float32)
        row_sf = row_sf_buf[:, :M].T

        need_grad = save_for_bwd and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1])
        if need_grad:
            col_fp8 = torch.empty((K_loc, M), device=o.device, dtype=torch.float8_e4m3fn)
            col_sf_buf = torch.empty((M // 128, K_loc), device=o.device, dtype=torch.float32)
            col_sf = col_sf_buf.T
        else:
            col_fp8, col_sf_buf, col_sf = row_fp8, row_sf_buf, None

        st = torch.cuda.current_stream(o.device).cuda_stream
        rc = lib.launch_inv_rope_quant(
            o.contiguous().data_ptr(),
            f_real.data_ptr(),
            row_fp8.data_ptr(),
            row_sf_buf.data_ptr(),
            col_fp8.data_ptr(),
            col_sf_buf.data_ptr(),
            M,
            K_loc,
            aligned_M,
            1 if need_grad else 0,
            ctypes.c_void_p(st),
        )
        assert rc == 0

        w_fp8 = torch.empty((R_loc, K_loc), device=o.device, dtype=torch.float8_e4m3fn)
        w_sf = torch.empty((R_loc // 128, K_loc // 128), device=o.device, dtype=torch.float32)
        wT_fp8 = torch.empty((K_loc, R_loc), device=o.device, dtype=torch.float8_e4m3fn) if need_grad else w_fp8
        wT_sf = torch.empty((K_loc // 128, R_loc // 128), device=o.device, dtype=torch.float32) if need_grad else w_sf
        rc = lib.launch_quant_weight_2d_block128(
            weight.contiguous().data_ptr(),
            w_fp8.data_ptr(),
            w_sf.data_ptr(),
            wT_fp8.data_ptr(),
            wT_sf.data_ptr(),
            R_loc,
            K_loc,
            1 if need_grad else 0,
            ctypes.c_void_p(st),
        )
        assert rc == 0

        out = torch.empty((M, R_loc), device=o.device, dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((row_fp8, row_sf), (w_fp8, w_sf), out)
        if need_grad:
            ctx.save_for_backward(col_fp8, col_sf, wT_fp8, wT_sf, f_real)
            ctx.shape = (B, S_loc, H_loc, D_loc)
        return out.view(B, S_loc, 1, R_loc)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        lib = _compile_or_load_lib()
        assert lib is not None
        col_fp8, col_sf, wT_fp8, wT_sf, f_real = ctx.saved_tensors
        B, S_loc, H_loc, D_loc = ctx.shape
        M, R_loc, K_loc = B * S_loc, grad_out.shape[-1], H_loc * D_loc
        dy = grad_out.contiguous().view(M, R_loc)
        aligned_M = deep_gemm.get_tma_aligned_size(M, 4)

        dy_row_fp8 = torch.empty((M, R_loc), device=dy.device, dtype=torch.float8_e4m3fn)
        dy_row_sf_buf = torch.empty((R_loc // 128, aligned_M), device=dy.device, dtype=torch.float32)
        dy_row_sf = dy_row_sf_buf[:, :M].T
        dy_col_fp8 = torch.empty((R_loc, M), device=dy.device, dtype=torch.float8_e4m3fn)
        dy_col_sf_buf = torch.empty((M // 128, R_loc), device=dy.device, dtype=torch.float32)
        dy_col_sf = dy_col_sf_buf.T

        st = torch.cuda.current_stream(dy.device).cuda_stream
        rc = lib.launch_quant_row_col_2d(
            dy.data_ptr(),
            dy_row_fp8.data_ptr(),
            dy_row_sf_buf.data_ptr(),
            dy_col_fp8.data_ptr(),
            dy_col_sf_buf.data_ptr(),
            M,
            R_loc,
            aligned_M,
            ctypes.c_void_p(st),
        )
        assert rc == 0

        dx = torch.empty((M, K_loc), device=dy.device, dtype=torch.bfloat16)
        deep_gemm.fp8_gemm_nt((dy_row_fp8, dy_row_sf), (wT_fp8, wT_sf), dx)
        rc = lib.launch_fwd_rope_tail64_inplace(dx.data_ptr(), f_real.data_ptr(), M, H_loc, ctypes.c_void_p(st))
        assert rc == 0

        dw = torch.zeros((R_loc, K_loc), device=dy.device, dtype=torch.float32)
        deep_gemm.fp8_gemm_nt((dy_col_fp8, dy_col_sf), (col_fp8, col_sf), dw, c=dw, recipe=(1, 1, 128))
        return dx.view(B, S_loc, H_loc, D_loc), dw.to(torch.bfloat16), None, None


def fused_inv_rope_o_group_proj_fp8_sm90(
    o: torch.Tensor,
    weight: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> torch.Tensor:
    """Fused inverse-RoPE (trailing 64 dims) + DeepGEMM FP8 o_group_proj for n_local_groups=1."""
    return _FusedInvRopeOGroupFP8Fn.apply(o, weight, freqs_cis, torch.is_grad_enabled())
