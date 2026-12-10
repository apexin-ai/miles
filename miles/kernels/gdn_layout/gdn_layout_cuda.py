"""P8D: High-bandwidth 128-bit CUDA layout ops for Head-Sharded GDN (MILES_GDN_LAYOUT_CUDA=1)."""

import ctypes
import os
from pathlib import Path

import torch

from miles.kernels._arch import is_sm103a, load_kernel_so

_LIB = None
_LIB_TRIED = False
_LOCAL_SO = Path(__file__).resolve().parent / "lib_gdn_layout_cuda.so"
_LOCAL_CU = Path(__file__).resolve().parent / "gdn_layout_cuda.cu"
_REQ_SYMS = (
    "launch_gdn_split_qkv_bf16",
    "launch_gdn_merge_dqkv_bf16",
    "launch_gdn_extract_slice_bf16",
    "launch_gdn_pack_inproj_bwd_bf16",
)


def is_enabled() -> bool:
    return is_sm103a() and os.environ.get("MILES_GDN_LAYOUT_CUDA", "1") == "1" and _get_lib() is not None


def _get_lib():
    global _LIB, _LIB_TRIED
    if not _LIB_TRIED:
        _LIB_TRIED = True
        lib = load_kernel_so(_LOCAL_SO, cu_source_path=_LOCAL_CU, required_symbols=_REQ_SYMS, tag="GDN-LAYOUT-CUDA")
        if lib is None:
            return None
        lib.launch_gdn_split_qkv_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdn_split_qkv_bf16.restype = ctypes.c_int

        lib.launch_gdn_merge_dqkv_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdn_merge_dqkv_bf16.restype = ctypes.c_int

        lib.launch_gdn_extract_slice_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.launch_gdn_extract_slice_bf16.restype = ctypes.c_int

        lib.launch_gdn_pack_inproj_bwd_bf16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_gdn_pack_inproj_bwd_bf16.restype = ctypes.c_int

        _LIB = lib

    return _LIB


class _FastGDNSplitQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed: torch.Tensor, gl: int, hk: int, hl: int, hv: int):
        batch, seq_len, _ = mixed.shape
        T = batch * seq_len
        gv = (hl // gl) * hv
        mixed_c = mixed.contiguous()
        q = torch.empty((batch, seq_len, gl, hk), dtype=mixed_c.dtype, device=mixed_c.device)
        k = torch.empty((batch, seq_len, gl, hk), dtype=mixed_c.dtype, device=mixed_c.device)
        v = torch.empty((batch, seq_len, hl, hv), dtype=mixed_c.dtype, device=mixed_c.device)
        if T > 0:
            stream = torch.cuda.current_stream(mixed_c.device).cuda_stream
            rc = _get_lib().launch_gdn_split_qkv_bf16(
                mixed_c.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                int(T), int(gl), int(hk), int(gv), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_split_qkv_bf16 failed rc={rc}")
        ctx.gl, ctx.hk, ctx.gv = gl, hk, gv
        ctx.mixed_shape = mixed.shape
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        gl, hk, gv = ctx.gl, ctx.hk, ctx.gv
        batch, seq_len, _ = ctx.mixed_shape
        T = batch * seq_len
        dev = dq.device if dq is not None else (dk.device if dk is not None else dv.device)
        dt = dq.dtype if dq is not None else (dk.dtype if dk is not None else dv.dtype)
        if dq is None:
            dq = torch.zeros((batch, seq_len, gl, hk), dtype=dt, device=dev)
        else:
            dq = dq.contiguous()
        if dk is None:
            dk = torch.zeros((batch, seq_len, gl, hk), dtype=dt, device=dev)
        else:
            dk = dk.contiguous()
        if dv is None:
            dv = torch.zeros((batch, seq_len, gl, gv), dtype=dt, device=dev)
        else:
            dv = dv.contiguous()
        dmixed = torch.empty(ctx.mixed_shape, dtype=dt, device=dev)
        if T > 0:
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = _get_lib().launch_gdn_merge_dqkv_bf16(
                dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), dmixed.data_ptr(),
                int(T), int(gl), int(hk), int(gv), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_merge_dqkv_bf16 failed rc={rc}")
        return dmixed, None, None, None, None


class _FastGDNInProjSplit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out: torch.Tensor, qkv_w: int, gate_w: int, beta_w: int, decay_w: int, pad_w: int):
        batch, seq_len, total_w = out.shape
        T = batch * seq_len
        out_c = out.contiguous()
        # Keep qkv, beta, decay as zero-copy views; extract contiguous gate at 6.5 TB/s so gate.reshape is 0-cost!
        qkv = out_c.narrow(-1, 0, qkv_w)
        beta = out_c.narrow(-1, qkv_w + gate_w, beta_w)
        decay = out_c.narrow(-1, qkv_w + gate_w + beta_w, decay_w)
        gate = torch.empty((batch, seq_len, gate_w), dtype=out_c.dtype, device=out_c.device)
        if T > 0:
            stream = torch.cuda.current_stream(out_c.device).cuda_stream
            rc = _get_lib().launch_gdn_extract_slice_bf16(
                out_c.data_ptr(), gate.data_ptr(),
                int(T), int(total_w), int(qkv_w), int(gate_w), ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_extract_slice_bf16 failed rc={rc}")
        ctx.dims = (qkv_w, gate_w, beta_w, decay_w, pad_w)
        ctx.out_shape = out_c.shape
        return qkv, gate, beta, decay

    @staticmethod
    def backward(ctx, dqkv, dgate, dbeta, ddecay):
        qkv_w, gate_w, beta_w, decay_w, pad_w = ctx.dims
        batch, seq_len, total_w = ctx.out_shape
        T = batch * seq_len
        ref = dqkv if dqkv is not None else (dgate if dgate is not None else dbeta)
        dev, dt = ref.device, ref.dtype
        if dqkv is None:
            dqkv = torch.zeros((batch, seq_len, qkv_w), dtype=dt, device=dev)
        else:
            dqkv = dqkv.contiguous()
        if dgate is None:
            dgate = torch.zeros((batch, seq_len, gate_w), dtype=dt, device=dev)
        else:
            dgate = dgate.contiguous()
        if dbeta is None:
            dbeta = torch.zeros((batch, seq_len, beta_w), dtype=dt, device=dev)
        else:
            dbeta = dbeta.contiguous()
        if ddecay is None:
            ddecay = torch.zeros((batch, seq_len, decay_w), dtype=dt, device=dev)
        else:
            ddecay = ddecay.contiguous()
        dout = torch.empty(ctx.out_shape, dtype=dt, device=dev)
        if T > 0:
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = _get_lib().launch_gdn_pack_inproj_bwd_bf16(
                dqkv.data_ptr(), dgate.data_ptr(), dbeta.data_ptr(), ddecay.data_ptr(),
                dout.data_ptr(),
                int(T), int(qkv_w), int(gate_w), int(beta_w), int(decay_w), int(pad_w),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_gdn_pack_inproj_bwd_bf16 failed rc={rc}")
        return dout, None, None, None, None, None


def fast_split_qkv(mixed: torch.Tensor, gl: int, hk: int, hl: int, hv: int):
    gv = (hl // gl) * hv
    if (
        is_enabled()
        and mixed.is_cuda
        and mixed.dtype == torch.bfloat16
        and (hk % 8) == 0
        and (gv % 8) == 0
        and (mixed.data_ptr() % 16) == 0
    ):
        return _FastGDNSplitQKV.apply(mixed, gl, hk, hl, hv)
    return None


def fast_inproj_split(out: torch.Tensor, widths: tuple[int, int, int, int], pad_w: int):
    qkv_w, gate_w, beta_w, decay_w = widths
    total_w = qkv_w + gate_w + beta_w + decay_w + pad_w
    if (
        is_enabled()
        and out.is_cuda
        and out.dtype == torch.bfloat16
        and (qkv_w % 8) == 0
        and (gate_w % 8) == 0
        and (total_w % 8) == 0
        and (out.data_ptr() % 16) == 0
    ):
        return _FastGDNInProjSplit.apply(out, qkv_w, gate_w, beta_w, decay_w, pad_w)
    return None
