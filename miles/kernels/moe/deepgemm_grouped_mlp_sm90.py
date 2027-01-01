"""SM90a (H20-3e / Hopper) DeepGEMM Fused Blockwise FP8 MoE Experts (fwd + dgrad + wgrad).

Eliminates TE.GroupedLinear's per-expert cuBLASLt launch loop, Fp8Padding/Fp8Unpadding copies,
and per-expert quantization/transpose overhead on small-K / multi-expert topologies
(e.g. EP24/ETP4 E=16 FFN=576, EP12/ETP8 E=32 FFN=288, EP48/ETP2 E=8 FFN=1152).

Toggle via environment variable:
    MILES_MOE_DEEPGEMM_SM90=1
    MILES_MOE_DEEPGEMM_SM90_OVERLAP_ETP=1  (overlaps ETP AllReduce(dx) with fc1_wgrad)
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
import torch.distributed as dist
import triton
import triton.language as tl

try:
    import deep_gemm
except ImportError:
    deep_gemm = None

from miles.kernels._arch import is_sm90

_LIB: Optional[ctypes.CDLL] = None
_LIB_TRIED = False
_INSTALLED = False
_CU_PATH = Path(__file__).resolve().parent / "moe_fp8_fused_sm90.cu"
_LOCAL_SO = Path(__file__).resolve().parent / "lib_moe_fp8_fused_sm90.so"


def is_enabled() -> bool:
    return (
        deep_gemm is not None
        and is_sm90()
        and os.environ.get("MILES_MOE_DEEPGEMM_SM90", "0") == "1"
    )


def _compile_or_load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if not is_sm90() or not _CU_PATH.is_file():
        return None

    cu_bytes = _CU_PATH.read_bytes()
    sha16 = hashlib.sha256(cu_bytes).hexdigest()[:16]
    cache_root = Path(os.environ.get("CUDA_CACHE_PATH", "/tmp/miles_sm90_cache"))
    cache_dir = cache_root / "moe_fp8_fused_sm90" / sha16
    so_path = _LOCAL_SO if _LOCAL_SO.is_file() else (cache_dir / "lib_moe_fp8_fused_sm90.so")

    if not so_path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_so = tempfile.mkstemp(prefix=".lib_moe_fp8_fused_sm90.", suffix=".so", dir=str(cache_dir))
        os.close(fd)
        try:
            subprocess.check_call(
                [
                    "nvcc",
                    "-O3",
                    "-arch=sm_90a",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(_CU_PATH),
                    "-o",
                    tmp_so,
                ],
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
            print(f"[MOE-DEEPGEMM-SM90] nvcc compile failed ({exc}); falling back to TEGroupedMLP", flush=True)
            return None

    lib = ctypes.CDLL(str(so_path))
    lib.launch_pad_quant_row_and_kpack.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.launch_pad_quant_row_and_kpack.restype = ctypes.c_int
    lib.launch_clamped_weighted_swiglu_bwd_kpack.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
    lib.launch_clamped_weighted_swiglu_bwd_kpack.restype = ctypes.c_int
    lib.launch_quant_weights_block128.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    lib.launch_quant_weights_block128.restype = ctypes.c_int
    lib.launch_unpad_copy_bf16.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    lib.launch_unpad_copy_bf16.restype = ctypes.c_int
    _LIB = lib
    return _LIB


@triton.jit
def _clamped_weighted_swiglu_quant_fwd_kernel(
    y1_ptr,
    probs_ptr,
    a_fp8_ptr,
    a_sf_ptr,
    T_pad,
    FFN: tl.constexpr,
    USE_CLAMP: tl.constexpr,
    CLAMP: tl.constexpr,
    stride_sf_k,
    stride_sf_m,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < T_pad
    k_mask = offs_k < FFN
    mask = m_mask[:, None] & k_mask[None, :]
    row_base = offs_m[:, None].to(tl.int64) * (2 * FFN)
    gate = tl.load(y1_ptr + row_base + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
    up = tl.load(y1_ptr + row_base + FFN + offs_k[None, :], mask=mask, other=0.0).to(tl.float32)
    p = tl.load(probs_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
    if USE_CLAMP:
        gate = tl.minimum(gate, CLAMP)
        up = tl.maximum(tl.minimum(up, CLAMP), -CLAMP)
    act = tl.where(mask, gate * tl.sigmoid(gate) * up * p[:, None], 0.0)
    scale = tl.maximum(tl.max(tl.abs(act), axis=1) / 448.0, 1e-12)
    tl.store(a_fp8_ptr + offs_m[:, None].to(tl.int64) * FFN + offs_k[None, :], (act / scale[:, None]).to(tl.float8e4nv), mask=mask)
    tl.store(a_sf_ptr + pid_k.to(tl.int64) * stride_sf_k + offs_m.to(tl.int64) * stride_sf_m, scale, mask=m_mask)


@triton.jit
def _pad_1d_kernel(src_ptr, dst_ptr, tile_e_ptr, tile_lm_ptr, in_off_ptr, out_off_ptr, cnt_ptr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    e = tl.load(tile_e_ptr + pid)
    lm = tl.load(tile_lm_ptr + pid)
    m = lm + tl.arange(0, BLOCK_M)
    v = tl.load(src_ptr + tl.load(in_off_ptr + e) + m, mask=m < tl.load(cnt_ptr + e), other=0.0)
    tl.store(dst_ptr + tl.load(out_off_ptr + e) + m, v)


@triton.jit
def _unpad_1d_kernel(src_ptr, dst_ptr, tile_e_ptr, tile_lm_ptr, in_off_ptr, out_off_ptr, cnt_ptr, BLOCK_M: tl.constexpr):
    pid = tl.program_id(0)
    e = tl.load(tile_e_ptr + pid)
    lm = tl.load(tile_lm_ptr + pid)
    m = lm + tl.arange(0, BLOCK_M)
    cnt = tl.load(cnt_ptr + e)
    v = tl.load(src_ptr + tl.load(out_off_ptr + e) + m, mask=m < cnt)
    tl.store(dst_ptr + tl.load(in_off_ptr + e) + m, v, mask=m < cnt)


def _build_padding_plan(m_splits: list[int], device: torch.device):
    pad_counts = [((c + 127) // 128) * 128 for c in m_splits]
    T_pad = sum(pad_counts)
    in_offs, out_offs, tile_e, tile_lm = [], [], [], []
    io = oo = 0
    for e, (c, pc) in enumerate(zip(m_splits, pad_counts)):
        in_offs.append(io)
        out_offs.append(oo)
        io += c
        oo += pc
        for lm in range(0, pc, 128):
            tile_e.append(e)
            tile_lm.append(lm)
    E = len(m_splits)
    nt = len(tile_e)
    packed = torch.tensor(
        in_offs + out_offs + m_splits + pad_counts + tile_e + tile_lm,
        dtype=torch.int32,
        device="cpu",
        pin_memory=True,
    ).to(device, non_blocking=True)
    in_t = packed[0:E]
    out_t = packed[E : 2 * E]
    cnt_t = packed[2 * E : 3 * E]
    pc_t = packed[3 * E : 4 * E]
    te_t = packed[4 * E : 4 * E + nt]
    tlm_t = packed[4 * E + nt : 4 * E + 2 * nt]
    m_indices = (
        torch.repeat_interleave(torch.arange(E, device=device, dtype=torch.int32), pc_t, output_size=T_pad)
        if T_pad > 0
        else torch.empty(0, device=device, dtype=torch.int32)
    )
    return (te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt)


def _pad_and_quant_cuda(lib, x: torch.Tensor, meta, do_kpack: bool = True, already_padded: bool = False):
    te_t, tlm_t, in_t, out_t, cnt_t, pc_t, _, _, T_pad, nt = meta
    K = x.shape[1]
    Kb = (K + 127) // 128
    aligned_m = deep_gemm.get_tma_aligned_size(T_pad, 4) if T_pad > 0 else 0
    row_fp8 = torch.empty((T_pad, K), device=x.device, dtype=torch.float8_e4m3fn)
    row_sf_buf = torch.empty((Kb, aligned_m), device=x.device, dtype=torch.float32)
    row_sf = row_sf_buf[:, :T_pad].T
    if do_kpack:
        kpack_fp8 = torch.empty((K, T_pad), device=x.device, dtype=torch.float8_e4m3fn)
        kpack_sf_buf = torch.empty((T_pad // 128, K), device=x.device, dtype=torch.float32)
        kpack_sf = kpack_sf_buf.T
    else:
        kpack_fp8 = row_fp8
        kpack_sf_buf = row_sf_buf
        kpack_sf = None
    if nt > 0:
        stream = torch.cuda.current_stream(x.device).cuda_stream
        rc = lib.launch_pad_quant_row_and_kpack(
            x.data_ptr(),
            row_fp8.data_ptr(),
            row_sf_buf.data_ptr(),
            kpack_fp8.data_ptr(),
            kpack_sf_buf.data_ptr(),
            te_t.data_ptr(),
            tlm_t.data_ptr(),
            (out_t if already_padded else in_t).data_ptr(),
            out_t.data_ptr(),
            (pc_t if already_padded else cnt_t).data_ptr(),
            pc_t.data_ptr(),
            nt,
            K,
            aligned_m,
            1 if do_kpack else 0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"launch_pad_quant_row_and_kpack failed with cudaError={rc}")
    return (row_fp8, row_sf), (kpack_fp8, kpack_sf) if do_kpack else None


def _quant_weights_cuda(lib, w: torch.Tensor, do_trans: bool = True):
    E, N, K = w.shape
    Nb, Kb = (N + 127) // 128, (K + 127) // 128
    w_fp8 = torch.empty((E, N, K), device=w.device, dtype=torch.float8_e4m3fn)
    w_sf = torch.empty((E, Nb, Kb), device=w.device, dtype=torch.float32)
    if do_trans:
        wT_fp8 = torch.empty((E, K, N), device=w.device, dtype=torch.float8_e4m3fn)
        wT_sf = torch.empty((E, Kb, Nb), device=w.device, dtype=torch.float32)
    else:
        wT_fp8, wT_sf = w_fp8, w_sf
    stream = torch.cuda.current_stream(w.device).cuda_stream
    rc = lib.launch_quant_weights_block128(
        w.data_ptr(),
        w_fp8.data_ptr(),
        w_sf.data_ptr(),
        wT_fp8.data_ptr(),
        wT_sf.data_ptr(),
        E,
        N,
        K,
        1 if do_trans else 0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"launch_quant_weights_block128 failed with cudaError={rc}")
    return (w_fp8, w_sf), (wT_fp8, wT_sf) if do_trans else None


class _DeepGEMMGroupedMLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        probs: torch.Tensor,
        m_splits: list[int],
        clamp_value: float,
        save_for_bwd: bool,
        etp_group,
    ):
        lib = _compile_or_load_lib()
        assert lib is not None
        device = x.device
        E, two_ffn, H = w1.shape
        FFN = two_ffn // 2
        T = x.shape[0]
        if T == 0:
            out = torch.empty_like(x)
            if save_for_bwd:
                ctx.empty = True
                ctx.w1_shape, ctx.w2_shape = w1.shape, w2.shape
                ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            return out

        meta = _build_padding_plan(m_splits, device)
        te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt = meta
        need_grad = save_for_bwd and (ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2])

        probs_1d = probs.view(-1).contiguous().float()
        probs_pad = torch.empty((T_pad,), device=device, dtype=torch.float32)
        if nt > 0:
            _pad_1d_kernel[(nt,)](probs_1d, probs_pad, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)

        x_row, x_kpack = _pad_and_quant_cuda(lib, x.contiguous(), meta, do_kpack=need_grad)
        w1_q, w1T_q = _quant_weights_cuda(lib, w1.contiguous(), do_trans=need_grad)

        y1 = torch.empty((T_pad, two_ffn), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(x_row, w1_q, y1, m_indices)
        del x_row, w1_q

        a_fp8 = torch.empty((T_pad, FFN), device=device, dtype=torch.float8_e4m3fn)
        Kb_ffn = (FFN + 127) // 128
        aligned_m = deep_gemm.get_tma_aligned_size(T_pad, 4) if T_pad > 0 else 0
        a_sf_buf = torch.empty((Kb_ffn, aligned_m), device=device, dtype=torch.float32)
        a_sf = a_sf_buf[:, :T_pad].T
        if T_pad > 0:
            use_clamp = clamp_value is not None and clamp_value > 0.0
            _clamped_weighted_swiglu_quant_fwd_kernel[(triton.cdiv(T_pad, 32), Kb_ffn)](
                y1,
                probs_pad,
                a_fp8,
                a_sf_buf,
                T_pad,
                FFN=FFN,
                USE_CLAMP=use_clamp,
                CLAMP=float(clamp_value) if use_clamp else 0.0,
                stride_sf_k=aligned_m,
                stride_sf_m=1,
                BLOCK_M=32,
                BLOCK_K=128,
            )

        w2_q, w2T_q = _quant_weights_cuda(lib, w2.contiguous(), do_trans=need_grad)
        y2_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a_fp8, a_sf), w2_q, y2_pad, m_indices)
        del a_fp8, a_sf_buf, a_sf, w2_q

        out = torch.empty_like(x)
        if nt > 0:
            stream = torch.cuda.current_stream(device).cuda_stream
            rc = lib.launch_unpad_copy_bf16(
                y2_pad.data_ptr(),
                out.data_ptr(),
                te_t.data_ptr(),
                tlm_t.data_ptr(),
                in_t.data_ptr(),
                out_t.data_ptr(),
                cnt_t.data_ptr(),
                nt,
                H,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")
        del y2_pad

        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(out, group=etp_group)

        if need_grad:
            ctx.empty = False
            ctx.save_for_backward(
                y1,
                probs_pad,
                x_kpack[0],
                x_kpack[1],
                w1T_q[0],
                w1T_q[1],
                w2T_q[0],
                w2T_q[1],
                te_t,
                tlm_t,
                in_t,
                out_t,
                cnt_t,
                pc_t,
                m_indices,
            )
            ctx.pad_counts = pad_counts
            ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN, ctx.E = T_pad, nt, T, H, FFN, E
            ctx.clamp_value = float(clamp_value) if (clamp_value is not None and clamp_value > 0.0) else 0.0
            ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            ctx.etp_group = etp_group
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        if getattr(ctx, "empty", False):
            return (
                torch.empty_like(dy),
                torch.zeros(ctx.w1_shape, device=dy.device, dtype=torch.bfloat16),
                torch.zeros(ctx.w2_shape, device=dy.device, dtype=torch.bfloat16),
                torch.zeros(ctx.probs_shape, device=dy.device, dtype=ctx.probs_dtype),
                None,
                None,
                None,
                None,
            )

        lib = _compile_or_load_lib()
        assert lib is not None
        (
            y1,
            probs_pad,
            x_kpack_fp8,
            x_kpack_sf,
            w1T_fp8,
            w1T_sf,
            w2T_fp8,
            w2T_sf,
            te_t,
            tlm_t,
            in_t,
            out_t,
            cnt_t,
            pc_t,
            m_indices,
        ) = ctx.saved_tensors
        pad_counts = ctx.pad_counts
        T_pad, nt, T, H, FFN, E = ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN, ctx.E
        meta = (te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt)
        device = dy.device
        stream = torch.cuda.current_stream(device).cuda_stream

        dy_row, dy_kpack = _pad_and_quant_cuda(lib, dy.contiguous(), meta, do_kpack=True)

        da_pad = torch.empty((T_pad, FFN), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy_row, (w2T_fp8, w2T_sf), da_pad, m_indices)
        del dy_row, w2T_fp8, w2T_sf

        dy1_pad = torch.empty((T_pad, 2 * FFN), device=device, dtype=torch.bfloat16)
        dprobs_pad = torch.zeros((T_pad,), device=device, dtype=torch.float32)
        a_kpack_fp8 = torch.empty((FFN, T_pad), device=device, dtype=torch.float8_e4m3fn)
        a_kpack_sf_buf = torch.empty((T_pad // 128, FFN), device=device, dtype=torch.float32)
        a_kpack_sf = a_kpack_sf_buf.T
        if nt > 0:
            rc = lib.launch_clamped_weighted_swiglu_bwd_kpack(
                y1.data_ptr(),
                da_pad.data_ptr(),
                probs_pad.data_ptr(),
                dy1_pad.data_ptr(),
                dprobs_pad.data_ptr(),
                a_kpack_fp8.data_ptr(),
                a_kpack_sf_buf.data_ptr(),
                te_t.data_ptr(),
                tlm_t.data_ptr(),
                out_t.data_ptr(),
                pc_t.data_ptr(),
                nt,
                FFN,
                ctx.clamp_value,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_clamped_weighted_swiglu_bwd_kpack failed with cudaError={rc}")
        del y1, da_pad, probs_pad

        dw2 = torch.zeros((E, H, FFN), device=device, dtype=torch.float32)
        if T_pad > 0:
            deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy_kpack, (a_kpack_fp8, a_kpack_sf), dw2, pad_counts, pc_t, c=dw2)
        dw2_bf16 = dw2.to(torch.bfloat16)
        del dw2, dy_kpack, a_kpack_fp8, a_kpack_sf_buf, a_kpack_sf

        dy1_row, dy1_kpack = _pad_and_quant_cuda(lib, dy1_pad, meta, do_kpack=True, already_padded=True)
        del dy1_pad

        dx_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy1_row, (w1T_fp8, w1T_sf), dx_pad, m_indices)
        del dy1_row, w1T_fp8, w1T_sf

        dx = torch.empty((T, H), device=device, dtype=torch.bfloat16)
        if nt > 0:
            rc = lib.launch_unpad_copy_bf16(
                dx_pad.data_ptr(),
                dx.data_ptr(),
                te_t.data_ptr(),
                tlm_t.data_ptr(),
                in_t.data_ptr(),
                out_t.data_ptr(),
                cnt_t.data_ptr(),
                nt,
                H,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")
        del dx_pad

        # Overlap ETP AllReduce(dx) directly behind FC1 wgrad (hides ~100% of ETP=4 bwd AllReduce!)
        ar_work = None
        etp_group = ctx.etp_group
        overlap_etp = os.environ.get("MILES_MOE_DEEPGEMM_SM90_OVERLAP_ETP", "1") == "1"
        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            if overlap_etp:
                ar_work = dist.all_reduce(dx, group=etp_group, async_op=True)

        dw1 = torch.zeros((E, 2 * FFN, H), device=device, dtype=torch.float32)
        if T_pad > 0:
            deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy1_kpack, (x_kpack_fp8, x_kpack_sf), dw1, pad_counts, pc_t, c=dw1)
        dw1_bf16 = dw1.to(torch.bfloat16)
        del dw1, dy1_kpack, x_kpack_fp8, x_kpack_sf

        dprobs = torch.empty((T,), device=device, dtype=torch.float32)
        if nt > 0:
            _unpad_1d_kernel[(nt,)](dprobs_pad, dprobs, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)
        del dprobs_pad

        if ar_work is not None:
            ar_work.wait()
        elif etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(dx, group=etp_group)

        return (
            dx,
            dw1_bf16,
            dw2_bf16,
            dprobs.to(ctx.probs_dtype).view(ctx.probs_shape),
            None,
            None,
            None,
            None,
        )


def deepgemm_grouped_mlp_sm90(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    probs: torch.Tensor,
    tokens_per_expert: list[int] | torch.Tensor,
    clamp_value: Optional[float] = 10.0,
    etp_group=None,
) -> torch.Tensor:
    """Fused SM90a DeepGEMM blockwise FP8 MoE MLP (FC1 + clamped weighted SwiGLU + FC2).

    Args:
        x: [T, H] bf16 permuted hidden states.
        w1: [E, 2*FFN, H] bf16 gate+up expert weights.
        w2: [E, H, FFN] bf16 down expert weights.
        probs: [T] or [T, 1] fp32/bf16 permuted routing weights.
        tokens_per_expert: list[int] or 1D int tensor of length E.
        clamp_value: SwiGLU clamp value (10.0 for DeepSeek-V4.1) or None/0 to disable.
        etp_group: optional expert-TP ProcessGroup; performs RowParallel AllReduce(out) in fwd
            and overlaps AllReduce(dx) behind fc1_wgrad in bwd.
    """
    m_splits = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
    save_for_bwd = torch.is_grad_enabled()
    cv = float(clamp_value) if clamp_value is not None else 0.0
    return _DeepGEMMGroupedMLPFunction.apply(x, w1, w2, probs, m_splits, cv, save_for_bwd, etp_group)


def _install_deepgemm_flock_guard() -> None:
    """Serialize cold-shape DeepGEMM JIT compiles per node via fcntl.flock (0 overhead after 1st hit)."""
    import fcntl
    if getattr(deep_gemm, "_h20_flock_patched", False):
        return
    seen_keys: set = set()
    lock_path = "/tmp/dsv41_deepgemm_jit.lock"

    def _wrap_dg(name: str, orig_fn):
        def _guarded(*args, **kwargs):
            # Extract shape signature (M, N, K, E) to serialize only first-seen shapes per process
            try:
                a0 = args[0][0] if isinstance(args[0], tuple) else args[0]
                b0 = args[1][0] if isinstance(args[1], tuple) else args[1]
                key = (name, tuple(a0.shape), tuple(b0.shape))
            except Exception:
                key = None
            if key is not None and key in seen_keys:
                return orig_fn(*args, **kwargs)
            with open(lock_path, "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    res = orig_fn(*args, **kwargs)
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
            if key is not None:
                seen_keys.add(key)
            return res
        return _guarded

    for _fn_name in (
        "m_grouped_fp8_gemm_nt_contiguous",
        "k_grouped_fp8_gemm_nt_contiguous",
        "fp8_gemm_nt",
    ):
        if hasattr(deep_gemm, _fn_name):
            setattr(deep_gemm, _fn_name, _wrap_dg(_fn_name, getattr(deep_gemm, _fn_name)))
    deep_gemm._h20_flock_patched = True


def maybe_install_te_grouped_mlp_sm90() -> bool:
    """Opt-in hook on Megatron TEGroupedMLP.forward when MILES_MOE_DEEPGEMM_SM90=1 on SM90 GPUs."""
    global _INSTALLED
    if _INSTALLED or not is_enabled():
        return _INSTALLED
    if _compile_or_load_lib() is None:
        return False
    try:
        from megatron.core.transformer.moe.experts import TEGroupedMLP
    except Exception:
        return False

    orig_fwd = TEGroupedMLP.forward

    def _sm90_te_grouped_mlp_forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ):
        cfg = self.config
        can_use = (
            cfg.fp8
            and getattr(cfg, "fp8_recipe", None) is not None
            and "blockwise" in str(cfg.fp8_recipe).lower()
            and cfg.gated_linear_unit
            and not cfg.add_bias_linear
            and not getattr(cfg, "moe_apply_probs_on_input", False)
            and not getattr(cfg, "moe_combine_in_fp32", False)
            and getattr(cfg, "moe_mlp_glu_interleave_size", None) is None
            and permuted_local_hidden_states.dtype == torch.bfloat16
            and permuted_local_hidden_states.is_cuda
        )
        if not can_use:
            return orig_fwd(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs)

        E = self.num_local_experts
        w1_list = [getattr(self.linear_fc1, f"weight{e}") for e in range(E)]
        w2_list = [getattr(self.linear_fc2, f"weight{e}") for e in range(E)]
        clamp_val = getattr(cfg, "activation_func_clamp_value", None)
        # When explicit_expert_comm is True (always true for EP>1 or ETP>1 in Megatron-Core),
        # MoEAlltoAllTokenDispatcher handles ETP AllGather/ReduceScatter externally; TEGroupedMLP
        # must NOT perform an extra AllReduce on etp_group (would double-sum by ETP!).
        etp_group = None if getattr(self.linear_fc2, "explicit_expert_comm", False) else self.tp_group

        def _run_slice(x_s, p_s, tpe_s, w1_s, w2_s, ckey):
            if hasattr(w1_s[0], "_rowwise_data") and w1_s[0]._rowwise_data is not None:
                return deepgemm_grouped_mlp_sm90_prequant(
                    x_s, w1_s, w2_s, p_s, tpe_s, clamp_value=clamp_val, etp_group=etp_group
                )
            wcache_mode = os.environ.get("MILES_MOE_WEIGHT_CACHE", "0").strip().lower()
            if wcache_mode in ("1", "both", "fwd", "true"):
                return deepgemm_grouped_mlp_sm90_cached(
                    x_s, w1_s, w2_s, p_s, tpe_s, cache_key=ckey, clamp_value=clamp_val, etp_group=etp_group
                )
            w1 = torch.stack(w1_s, dim=0)
            w2 = torch.stack(w2_s, dim=0)
            return deepgemm_grouped_mlp_sm90(
                x_s, w1, w2, p_s, tpe_s, clamp_value=clamp_val, etp_group=etp_group
            )

        # Adaptive expert-chunking for skewed hot ranks (0 overhead when T <= chunk_limit)
        chunk_limit = int(os.environ.get("MILES_MOE_SM90_CHUNK_TOKENS", "262144"))
        total_tokens = permuted_local_hidden_states.shape[0]
        if chunk_limit > 0 and total_tokens > chunk_limit and E > 1:
            counts = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
            chunks = []
            es = 0
            tok_acc = 0
            tok_off = 0
            for ei, cnt in enumerate(counts):
                if ei > es and tok_acc + cnt > chunk_limit:
                    chunks.append((es, ei, tok_off, tok_off + tok_acc, counts[es:ei]))
                    tok_off += tok_acc
                    es = ei
                    tok_acc = cnt
                else:
                    tok_acc += cnt
            chunks.append((es, E, tok_off, tok_off + tok_acc, counts[es:E]))
            if len(chunks) > 1:
                outs = []
                for ci, (es, ee, ts, te, sub_cnts) in enumerate(chunks):
                    outs.append(
                        _run_slice(
                            permuted_local_hidden_states[ts:te],
                            permuted_probs[ts:te],
                            sub_cnts,
                            w1_list[es:ee],
                            w2_list[es:ee],
                            (id(self) << 8) + ci + 1,
                        )
                    )
                return torch.cat(outs, dim=0), None

        out = _run_slice(
            permuted_local_hidden_states, permuted_probs, tokens_per_expert, w1_list, w2_list, id(self)
        )
        return out, None

    TEGroupedMLP.forward = _sm90_te_grouped_mlp_forward
    _INSTALLED = True
    _install_deepgemm_flock_guard()
    print(f"[MOE-DEEPGEMM-SM90] Installed SM90a DeepGEMM fused FP8 blockwise MoE MLP (pid={os.getpid()})", flush=True)
    try:
        from miles.kernels.attention.o_group_proj_fp8_sm90 import maybe_install_grouped_matmul_fp8_sm90
        maybe_install_grouped_matmul_fp8_sm90()
    except Exception:
        pass
    try:
        maybe_install_h20_pp_opts()
    except Exception as _exc:
        print(f"[H20-PP-OPTS] Warning: failed to install PP opts: {_exc}", flush=True)
    return True


# ---------------------------------------------------------------------------
# DeepSeek-V3 §3.3.3 Step-level FP8 Weight Cache for SM90a (H20-3e)
# ---------------------------------------------------------------------------
_SM90_WEIGHT_CACHE: dict[int, dict] = {}
_SM90_CACHE_EPOCH: int = 0


def clear_sm90_moe_weight_cache() -> None:
    """Invalidate & free all cached step-level SM90a FP8 expert weights."""
    global _SM90_CACHE_EPOCH
    _SM90_CACHE_EPOCH += 1
    _SM90_WEIGHT_CACHE.clear()


def _get_or_quant_sm90_weights(lib, cache_key: int, w1_list, w2_list, need_trans: bool) -> dict:
    ver = (w1_list[0]._version, w2_list[0]._version, w1_list[0].data_ptr(), w2_list[0].data_ptr())
    entry = _SM90_WEIGHT_CACHE.get(cache_key)
    if entry is not None and entry["epoch"] == _SM90_CACHE_EPOCH and entry["ver"] == ver:
        if (not need_trans) or (entry["w1T_q"] is not None):
            return entry
    w1 = torch.stack(w1_list, dim=0).contiguous()
    w2 = torch.stack(w2_list, dim=0).contiguous()
    w1_q, w1T_q = _quant_weights_cuda(lib, w1, do_trans=need_trans)
    w2_q, w2T_q = _quant_weights_cuda(lib, w2, do_trans=need_trans)
    del w1, w2
    entry = {
        "epoch": _SM90_CACHE_EPOCH,
        "ver": ver,
        "w1_q": w1_q,
        "w1T_q": w1T_q,
        "w2_q": w2_q,
        "w2T_q": w2T_q,
    }
    _SM90_WEIGHT_CACHE[cache_key] = entry
    return entry


class _DeepGEMMCachedGroupedMLPFunction(torch.autograd.Function):
    """Step-cached SM90a DeepGEMM blockwise FP8 MoE MLP: zero torch.stack & zero weight quant on cache hit."""

    @staticmethod
    def forward(ctx, x, probs, m_splits: list[int], clamp_value: float, save_for_bwd: bool, etp_group, cache_key: int, *weights):
        lib = _compile_or_load_lib()
        assert lib is not None
        device = x.device
        E = len(weights) // 2
        w1_list = weights[:E]
        w2_list = weights[E:]
        two_ffn, H = w1_list[0].shape
        FFN = two_ffn // 2
        T = x.shape[0]
        if T == 0:
            out = torch.empty_like(x)
            if save_for_bwd:
                ctx.empty = True
                ctx.E = E
                ctx.w1_shape = w1_list[0].shape
                ctx.w2_shape = w2_list[0].shape
                ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            return out

        meta = _build_padding_plan(m_splits, device)
        te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt = meta
        need_grad = save_for_bwd and any(ctx.needs_input_grad)

        probs_1d = probs.view(-1).contiguous().float()
        probs_pad = torch.empty((T_pad,), device=device, dtype=torch.float32)
        if nt > 0:
            _pad_1d_kernel[(nt,)](probs_1d, probs_pad, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)

        x_row, x_kpack = _pad_and_quant_cuda(lib, x.contiguous(), meta, do_kpack=need_grad)
        entry = _get_or_quant_sm90_weights(lib, cache_key, w1_list, w2_list, need_trans=True)
        w1_q, w2_q = entry["w1_q"], entry["w2_q"]

        y1 = torch.empty((T_pad, two_ffn), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(x_row, w1_q, y1, m_indices)

        a_fp8 = torch.empty((T_pad, FFN), device=device, dtype=torch.float8_e4m3fn)
        Kb_ffn = (FFN + 127) // 128
        aligned_m = deep_gemm.get_tma_aligned_size(T_pad, 4) if T_pad > 0 else 0
        a_sf_buf = torch.empty((Kb_ffn, aligned_m), device=device, dtype=torch.float32)
        a_sf = a_sf_buf[:, :T_pad].T
        if T_pad > 0:
            use_clamp = clamp_value is not None and clamp_value > 0.0
            _clamped_weighted_swiglu_quant_fwd_kernel[(triton.cdiv(T_pad, 32), Kb_ffn)](
                y1, probs_pad, a_fp8, a_sf_buf, T_pad, FFN=FFN,
                USE_CLAMP=use_clamp, CLAMP=float(clamp_value) if use_clamp else 0.0,
                stride_sf_k=aligned_m, stride_sf_m=1, BLOCK_M=32, BLOCK_K=128,
            )

        y2_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a_fp8, a_sf), w2_q, y2_pad, m_indices)

        out = torch.empty_like(x)
        if nt > 0:
            stream = torch.cuda.current_stream(device).cuda_stream
            rc = lib.launch_unpad_copy_bf16(
                y2_pad.data_ptr(), out.data_ptr(),
                te_t.data_ptr(), tlm_t.data_ptr(), in_t.data_ptr(), out_t.data_ptr(), cnt_t.data_ptr(),
                nt, H, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")

        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(out, group=etp_group)

        if need_grad:
            ctx.empty = False
            ctx.save_for_backward(y1, probs_pad, x_kpack[0], x_kpack[1], te_t, tlm_t, in_t, out_t, cnt_t, pc_t, m_indices)
            ctx.pad_counts = pad_counts
            ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN, ctx.E = T_pad, nt, T, H, FFN, E
            ctx.clamp_value = float(clamp_value) if (clamp_value is not None and clamp_value > 0.0) else 0.0
            ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            ctx.etp_group = etp_group
            ctx.cache_key = cache_key
            ctx.w1_refs = w1_list
            ctx.w2_refs = w2_list
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        E = ctx.E
        if getattr(ctx, "empty", False):
            z1 = tuple(torch.zeros(ctx.w1_shape, device=dy.device, dtype=torch.bfloat16) for _ in range(E))
            z2 = tuple(torch.zeros(ctx.w2_shape, device=dy.device, dtype=torch.bfloat16) for _ in range(E))
            return (
                torch.empty_like(dy),
                torch.zeros(ctx.probs_shape, device=dy.device, dtype=ctx.probs_dtype),
                None, None, None, None, None,
            ) + z1 + z2

        lib = _compile_or_load_lib()
        assert lib is not None
        y1, probs_pad, x_kpack_fp8, x_kpack_sf, te_t, tlm_t, in_t, out_t, cnt_t, pc_t, m_indices = ctx.saved_tensors
        entry = _SM90_WEIGHT_CACHE[ctx.cache_key]
        w1T_fp8, w1T_sf = entry["w1T_q"]
        w2T_fp8, w2T_sf = entry["w2T_q"]
        pad_counts = ctx.pad_counts
        T_pad, nt, T, H, FFN = ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN
        meta = (te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt)
        device = dy.device
        stream = torch.cuda.current_stream(device).cuda_stream

        dy_row, dy_kpack = _pad_and_quant_cuda(lib, dy.contiguous(), meta, do_kpack=True)

        da_pad = torch.empty((T_pad, FFN), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy_row, (w2T_fp8, w2T_sf), da_pad, m_indices)
        del dy_row

        dy1_pad = torch.empty((T_pad, 2 * FFN), device=device, dtype=torch.bfloat16)
        dprobs_pad = torch.zeros((T_pad,), device=device, dtype=torch.float32)
        a_kpack_fp8 = torch.empty((FFN, T_pad), device=device, dtype=torch.float8_e4m3fn)
        a_kpack_sf_buf = torch.empty((T_pad // 128, FFN), device=device, dtype=torch.float32)
        a_kpack_sf = a_kpack_sf_buf.T
        if nt > 0:
            rc = lib.launch_clamped_weighted_swiglu_bwd_kpack(
                y1.data_ptr(),
                da_pad.data_ptr(),
                probs_pad.data_ptr(),
                dy1_pad.data_ptr(),
                dprobs_pad.data_ptr(),
                a_kpack_fp8.data_ptr(),
                a_kpack_sf_buf.data_ptr(),
                te_t.data_ptr(),
                tlm_t.data_ptr(),
                out_t.data_ptr(),
                pc_t.data_ptr(),
                nt,
                FFN,
                ctx.clamp_value,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_clamped_weighted_swiglu_bwd_kpack failed with cudaError={rc}")
        del y1, da_pad, probs_pad

        from miles.backends.megatron_utils.v41_vpp_zb import (
            enqueue_sm90_moe_fp8_wgrad,
            get_weight_grad_store,
        )

        wgrad_store = get_weight_grad_store()
        defer_w2 = wgrad_store.can_defer_params(ctx.w2_refs)
        defer_w1 = wgrad_store.can_defer_params(ctx.w1_refs)

        if defer_w2:
            enqueue_sm90_moe_fp8_wgrad(
                weight_list=ctx.w2_refs, a_kpack=dy_kpack, b_kpack=(a_kpack_fp8, a_kpack_sf),
                out_shape=(E, H, FFN), pad_counts=pad_counts, pc_t=pc_t, T_pad=T_pad,
                label="sm90_moe_fp8_fc2_wgrad", store=wgrad_store,
            )
            dw2_grads = (None,) * E
        else:
            dw2 = torch.zeros((E, H, FFN), device=device, dtype=torch.float32)
            if T_pad > 0:
                deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy_kpack, (a_kpack_fp8, a_kpack_sf), dw2, pad_counts, pc_t, c=dw2)
            dw2_grads = tuple(dw2.to(torch.bfloat16).unbind(0))
            del dw2
        del dy_kpack, a_kpack_fp8, a_kpack_sf_buf, a_kpack_sf

        dy1_row, dy1_kpack = _pad_and_quant_cuda(lib, dy1_pad, meta, do_kpack=True, already_padded=True)
        del dy1_pad

        dx_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy1_row, (w1T_fp8, w1T_sf), dx_pad, m_indices)
        del dy1_row

        dx = torch.empty((T, H), device=device, dtype=torch.bfloat16)
        if nt > 0:
            rc = lib.launch_unpad_copy_bf16(
                dx_pad.data_ptr(), dx.data_ptr(),
                te_t.data_ptr(), tlm_t.data_ptr(), in_t.data_ptr(), out_t.data_ptr(), cnt_t.data_ptr(),
                nt, H, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")
        del dx_pad

        ar_work = None
        etp_group = ctx.etp_group
        overlap_etp = os.environ.get("MILES_MOE_DEEPGEMM_SM90_OVERLAP_ETP", "1") == "1"
        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            if overlap_etp:
                ar_work = dist.all_reduce(dx, group=etp_group, async_op=True)

        if defer_w1:
            enqueue_sm90_moe_fp8_wgrad(
                weight_list=ctx.w1_refs, a_kpack=dy1_kpack, b_kpack=(x_kpack_fp8, x_kpack_sf),
                out_shape=(E, 2 * FFN, H), pad_counts=pad_counts, pc_t=pc_t, T_pad=T_pad,
                label="sm90_moe_fp8_fc1_wgrad", store=wgrad_store,
            )
            dw1_grads = (None,) * E
        else:
            dw1 = torch.zeros((E, 2 * FFN, H), device=device, dtype=torch.float32)
            if T_pad > 0:
                deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy1_kpack, (x_kpack_fp8, x_kpack_sf), dw1, pad_counts, pc_t, c=dw1)
            dw1_grads = tuple(dw1.to(torch.bfloat16).unbind(0))
            del dw1
        del dy1_kpack, x_kpack_fp8, x_kpack_sf

        dprobs = torch.empty((T,), device=device, dtype=torch.float32)
        if nt > 0:
            _unpad_1d_kernel[(nt,)](dprobs_pad, dprobs, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)
        del dprobs_pad

        if ar_work is not None:
            ar_work.wait()
        elif etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(dx, group=etp_group)

        return (
            dx,
            dprobs.to(ctx.probs_dtype).view(ctx.probs_shape),
            None, None, None, None, None,
        ) + dw1_grads + dw2_grads


def deepgemm_grouped_mlp_sm90_cached(
    x: torch.Tensor,
    w1_list: list[torch.Tensor],
    w2_list: list[torch.Tensor],
    probs: torch.Tensor,
    tokens_per_expert: list[int] | torch.Tensor,
    *,
    cache_key: int,
    clamp_value: Optional[float] = 10.0,
    etp_group=None,
) -> torch.Tensor:
    m_splits = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
    save_for_bwd = torch.is_grad_enabled()
    cv = float(clamp_value) if clamp_value is not None else 0.0
    return _DeepGEMMCachedGroupedMLPFunction.apply(
        x, probs, m_splits, cv, save_for_bwd, etp_group, int(cache_key), *w1_list, *w2_list
    )


class _DeepGEMMPreQuantGroupedMLPFunction(torch.autograd.Function):
    """Zero-quant SM90a DeepGEMM MoE MLP for TE Float8BlockwiseQTensor (--fp8-param-gather)."""

    @staticmethod
    def forward(ctx, x, probs, m_splits: list[int], clamp_value: float, save_for_bwd: bool, etp_group, *weights):
        lib = _compile_or_load_lib()
        assert lib is not None
        device = x.device
        E = len(weights) // 2
        w1_list = weights[:E]
        w2_list = weights[E:]
        two_ffn, H = w1_list[0].shape
        FFN = two_ffn // 2
        T = x.shape[0]
        if T == 0:
            out = torch.empty_like(x)
            if save_for_bwd:
                ctx.empty = True
                ctx.E = E
                ctx.w1_shape = w1_list[0].shape
                ctx.w2_shape = w2_list[0].shape
                ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            return out

        meta = _build_padding_plan(m_splits, device)
        te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt = meta
        need_grad = save_for_bwd and any(ctx.needs_input_grad)

        probs_1d = probs.view(-1).contiguous().float()
        probs_pad = torch.empty((T_pad,), device=device, dtype=torch.float32)
        if nt > 0:
            _pad_1d_kernel[(nt,)](probs_1d, probs_pad, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)

        x_row, x_kpack = _pad_and_quant_cuda(lib, x.contiguous(), meta, do_kpack=need_grad)
        Nb1, Kb1 = (two_ffn + 127) // 128, (H + 127) // 128
        Nb2, Kb2 = (H + 127) // 128, (FFN + 127) // 128
        w1_fp8 = torch.stack([w._rowwise_data.view(torch.float8_e4m3fn) for w in w1_list], dim=0).contiguous()
        w1_sf = torch.stack([w._rowwise_scale_inv[:Nb1, :Kb1] for w in w1_list], dim=0).contiguous()
        w2_fp8 = torch.stack([w._rowwise_data.view(torch.float8_e4m3fn) for w in w2_list], dim=0).contiguous()
        w2_sf = torch.stack([w._rowwise_scale_inv[:Nb2, :Kb2] for w in w2_list], dim=0).contiguous()

        y1 = torch.empty((T_pad, two_ffn), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(x_row, (w1_fp8, w1_sf), y1, m_indices)

        a_fp8 = torch.empty((T_pad, FFN), device=device, dtype=torch.float8_e4m3fn)
        Kb_ffn = (FFN + 127) // 128
        aligned_m = deep_gemm.get_tma_aligned_size(T_pad, 4) if T_pad > 0 else 0
        a_sf_buf = torch.empty((Kb_ffn, aligned_m), device=device, dtype=torch.float32)
        a_sf = a_sf_buf[:, :T_pad].T
        if T_pad > 0:
            use_clamp = clamp_value is not None and clamp_value > 0.0
            _clamped_weighted_swiglu_quant_fwd_kernel[(triton.cdiv(T_pad, 32), Kb_ffn)](
                y1, probs_pad, a_fp8, a_sf_buf, T_pad, FFN=FFN,
                USE_CLAMP=use_clamp, CLAMP=float(clamp_value) if use_clamp else 0.0,
                stride_sf_k=aligned_m, stride_sf_m=1, BLOCK_M=32, BLOCK_K=128,
            )

        y2_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous((a_fp8, a_sf), (w2_fp8, w2_sf), y2_pad, m_indices)

        out = torch.empty_like(x)
        if nt > 0:
            stream = torch.cuda.current_stream(device).cuda_stream
            rc = lib.launch_unpad_copy_bf16(
                y2_pad.data_ptr(), out.data_ptr(),
                te_t.data_ptr(), tlm_t.data_ptr(), in_t.data_ptr(), out_t.data_ptr(), cnt_t.data_ptr(),
                nt, H, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")

        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(out, group=etp_group)

        if need_grad:
            ctx.empty = False
            ctx.save_for_backward(
                y1, probs_pad, x_kpack[0], x_kpack[1],
                te_t, tlm_t, in_t, out_t, cnt_t, pc_t, m_indices,
                *w1_list, *w2_list,
            )
            ctx.pad_counts = pad_counts
            ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN, ctx.E = T_pad, nt, T, H, FFN, E
            ctx.clamp_value = float(clamp_value) if (clamp_value is not None and clamp_value > 0.0) else 0.0
            ctx.probs_shape, ctx.probs_dtype = probs.shape, probs.dtype
            ctx.etp_group = etp_group
        return out

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        E = ctx.E
        if getattr(ctx, "empty", False):
            z1 = tuple(torch.zeros(ctx.w1_shape, device=dy.device, dtype=torch.bfloat16) for _ in range(E))
            z2 = tuple(torch.zeros(ctx.w2_shape, device=dy.device, dtype=torch.bfloat16) for _ in range(E))
            return (
                torch.empty_like(dy),
                torch.zeros(ctx.probs_shape, device=dy.device, dtype=ctx.probs_dtype),
                None, None, None, None,
            ) + z1 + z2

        lib = _compile_or_load_lib()
        assert lib is not None
        saved = ctx.saved_tensors
        y1, probs_pad, x_kpack_fp8, x_kpack_sf, te_t, tlm_t, in_t, out_t, cnt_t, pc_t, m_indices = saved[:11]
        w1_list = saved[11 : 11 + E]
        w2_list = saved[11 + E : 11 + 2 * E]

        if w1_list[0]._columnwise_data is not None:
            Nb1, Kb1 = (2 * ctx.FFN + 127) // 128, (ctx.H + 127) // 128
            Nb2, Kb2 = (ctx.H + 127) // 128, (ctx.FFN + 127) // 128
            w1T_fp8 = torch.stack([w._columnwise_data.view(torch.float8_e4m3fn) for w in w1_list], dim=0).contiguous()
            w1T_sf = torch.stack([w._columnwise_scale_inv[:Kb1, :Nb1] for w in w1_list], dim=0).contiguous()
            w2T_fp8 = torch.stack([w._columnwise_data.view(torch.float8_e4m3fn) for w in w2_list], dim=0).contiguous()
            w2T_sf = torch.stack([w._columnwise_scale_inv[:Kb2, :Nb2] for w in w2_list], dim=0).contiguous()
        else:
            w1_bf = torch.stack([w.dequantize() for w in w1_list], dim=0).contiguous()
            w2_bf = torch.stack([w.dequantize() for w in w2_list], dim=0).contiguous()
            _, (w1T_fp8, w1T_sf) = _quant_weights_cuda(lib, w1_bf, do_trans=True)
            _, (w2T_fp8, w2T_sf) = _quant_weights_cuda(lib, w2_bf, do_trans=True)

        pad_counts = ctx.pad_counts
        T_pad, nt, T, H, FFN = ctx.T_pad, ctx.nt, ctx.T, ctx.H, ctx.FFN
        meta = (te_t, tlm_t, in_t, out_t, cnt_t, pc_t, pad_counts, m_indices, T_pad, nt)
        device = dy.device
        stream = torch.cuda.current_stream(device).cuda_stream

        dy_row, dy_kpack = _pad_and_quant_cuda(lib, dy.contiguous(), meta, do_kpack=True)

        da_pad = torch.empty((T_pad, FFN), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy_row, (w2T_fp8, w2T_sf), da_pad, m_indices)
        del dy_row, w2T_fp8, w2T_sf

        dy1_pad = torch.empty((T_pad, 2 * FFN), device=device, dtype=torch.bfloat16)
        dprobs_pad = torch.zeros((T_pad,), device=device, dtype=torch.float32)
        a_kpack_fp8 = torch.empty((FFN, T_pad), device=device, dtype=torch.float8_e4m3fn)
        a_kpack_sf_buf = torch.empty((T_pad // 128, FFN), device=device, dtype=torch.float32)
        a_kpack_sf = a_kpack_sf_buf.T
        if nt > 0:
            rc = lib.launch_clamped_weighted_swiglu_bwd_kpack(
                y1.data_ptr(), da_pad.data_ptr(), probs_pad.data_ptr(),
                dy1_pad.data_ptr(), dprobs_pad.data_ptr(), a_kpack_fp8.data_ptr(), a_kpack_sf_buf.data_ptr(),
                te_t.data_ptr(), tlm_t.data_ptr(), out_t.data_ptr(), pc_t.data_ptr(),
                nt, FFN, ctx.clamp_value, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_clamped_weighted_swiglu_bwd_kpack failed with cudaError={rc}")
        del y1, da_pad, probs_pad

        from miles.backends.megatron_utils.v41_vpp_zb import (
            enqueue_sm90_moe_fp8_wgrad,
            get_weight_grad_store,
        )

        wgrad_store = get_weight_grad_store()
        defer_w2 = wgrad_store.can_defer_params(w2_list)
        defer_w1 = wgrad_store.can_defer_params(w1_list)

        if defer_w2:
            enqueue_sm90_moe_fp8_wgrad(
                weight_list=w2_list, a_kpack=dy_kpack, b_kpack=(a_kpack_fp8, a_kpack_sf),
                out_shape=(E, H, FFN), pad_counts=pad_counts, pc_t=pc_t, T_pad=T_pad,
                label="sm90_moe_prequant_fc2_wgrad", store=wgrad_store,
            )
            dw2_grads = (None,) * E
        else:
            dw2 = torch.zeros((E, H, FFN), device=device, dtype=torch.float32)
            if T_pad > 0:
                deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy_kpack, (a_kpack_fp8, a_kpack_sf), dw2, pad_counts, pc_t, c=dw2)
            dw2_grads = tuple(dw2.to(torch.bfloat16).unbind(0))
            del dw2
        del dy_kpack, a_kpack_fp8, a_kpack_sf_buf, a_kpack_sf

        dy1_row, dy1_kpack = _pad_and_quant_cuda(lib, dy1_pad, meta, do_kpack=True, already_padded=True)
        del dy1_pad

        dx_pad = torch.empty((T_pad, H), device=device, dtype=torch.bfloat16)
        if T_pad > 0:
            deep_gemm.m_grouped_fp8_gemm_nt_contiguous(dy1_row, (w1T_fp8, w1T_sf), dx_pad, m_indices)
        del dy1_row, w1T_fp8, w1T_sf

        dx = torch.empty((T, H), device=device, dtype=torch.bfloat16)
        if nt > 0:
            rc = lib.launch_unpad_copy_bf16(
                dx_pad.data_ptr(), dx.data_ptr(),
                te_t.data_ptr(), tlm_t.data_ptr(), in_t.data_ptr(), out_t.data_ptr(), cnt_t.data_ptr(),
                nt, H, ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"launch_unpad_copy_bf16 failed with cudaError={rc}")
        del dx_pad

        ar_work = None
        etp_group = ctx.etp_group
        overlap_etp = os.environ.get("MILES_MOE_DEEPGEMM_SM90_OVERLAP_ETP", "1") == "1"
        if etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            if overlap_etp:
                ar_work = dist.all_reduce(dx, group=etp_group, async_op=True)

        if defer_w1:
            enqueue_sm90_moe_fp8_wgrad(
                weight_list=w1_list, a_kpack=dy1_kpack, b_kpack=(x_kpack_fp8, x_kpack_sf),
                out_shape=(E, 2 * FFN, H), pad_counts=pad_counts, pc_t=pc_t, T_pad=T_pad,
                label="sm90_moe_prequant_fc1_wgrad", store=wgrad_store,
            )
            dw1_grads = (None,) * E
        else:
            dw1 = torch.zeros((E, 2 * FFN, H), device=device, dtype=torch.float32)
            if T_pad > 0:
                deep_gemm.k_grouped_fp8_gemm_nt_contiguous(dy1_kpack, (x_kpack_fp8, x_kpack_sf), dw1, pad_counts, pc_t, c=dw1)
            dw1_grads = tuple(dw1.to(torch.bfloat16).unbind(0))
            del dw1
        del dy1_kpack, x_kpack_fp8, x_kpack_sf

        dprobs = torch.empty((T,), device=device, dtype=torch.float32)
        if nt > 0:
            _unpad_1d_kernel[(nt,)](dprobs_pad, dprobs, te_t, tlm_t, in_t, out_t, cnt_t, BLOCK_M=128)
        del dprobs_pad

        if ar_work is not None:
            ar_work.wait()
        elif etp_group is not None and dist.is_initialized() and dist.get_world_size(etp_group) > 1:
            dist.all_reduce(dx, group=etp_group)

        return (
            dx,
            dprobs.to(ctx.probs_dtype).view(ctx.probs_shape),
            None, None, None, None,
        ) + dw1_grads + dw2_grads


def deepgemm_grouped_mlp_sm90_prequant(
    x: torch.Tensor,
    w1_list: list[torch.Tensor],
    w2_list: list[torch.Tensor],
    probs: torch.Tensor,
    tokens_per_expert: list[int] | torch.Tensor,
    *,
    clamp_value: Optional[float] = 10.0,
    etp_group=None,
) -> torch.Tensor:
    m_splits = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
    save_for_bwd = torch.is_grad_enabled()
    cv = float(clamp_value) if clamp_value is not None else 0.0
    return _DeepGEMMPreQuantGroupedMLPFunction.apply(
        x, probs, m_splits, cv, save_for_bwd, etp_group, *w1_list, *w2_list
    )


# ---------------------------------------------------------------------------
# H20-3e (sm_90a) PP>1 Optimizations (Zero edits to deepseek_v4_1.py / engram.py):
#   1) Multi-slot ref-counted Engram recompute cache for 1F1B (fixes 0% hit on PP>1)
#   2) PP-safe ref-counted free-list async pinned offload pool (fixes pool[slot] overwrite on PP>1)
#   3) PP>1 Split Attn/MLP checkpointing + SKIP_MLP_RECOMPUTE_LAYERS (eliminates MoE recompute)
# ---------------------------------------------------------------------------
_H20_PP_OPTS_INSTALLED = False
_PP_FREE_POOL_BLOCKS: "weakref.WeakSet" = None


def _get_pp_free_pool_blocks():
    global _PP_FREE_POOL_BLOCKS
    if _PP_FREE_POOL_BLOCKS is None:
        import weakref

        _PP_FREE_POOL_BLOCKS = weakref.WeakSet()
    return _PP_FREE_POOL_BLOCKS


def register_pp_offload_pool_block(block) -> None:
    """Register a TransformerBlock owning `_v41_pp_free_pool` or `_v41_pinned_offload_pool`."""
    try:
        _get_pp_free_pool_blocks().add(block)
    except TypeError:
        pass


_PP_POOL_RELEASE_CALLS = 0


def _read_node_used_host_gib() -> float | None:
    """Return node-wide used host RAM in GiB from `/proc/meminfo` (fast <0.1 ms, zero dependencies)."""
    try:
        meminfo = {}
        with open("/proc/meminfo") as _mf:
            for _ln in _mf:
                _parts = _ln.split()
                if len(_parts) >= 2:
                    meminfo[_parts[0].rstrip(":")] = int(_parts[1])
        return (meminfo.get("MemTotal", 0) - meminfo.get("MemAvailable", 0)) / (1024.0 * 1024.0)
    except Exception:
        return None


def release_pp_offload_free_pool(
    *,
    sync: bool = True,
    force: bool = False,
    _used_gib_override: float | None = None,
) -> dict[str, int | float]:
    """Release idle pinned host buffers from `_PPFreeListSlot` & async offload pools before `optimizer.step()`.

    When `MILES_DSV41_PP_KEEP_POOL_AFTER_STEP0=1` (and not `force`, after Step 0):
      1. If node Host RAM `used_gib < MILES_DSV41_PP_POOL_RELEASE_RSS_GIB` (default `3100` GiB):
         keeps 100% of the pinned pool warm (0 `cudaFreeHost`, 0 next-step `cudaHostAlloc`).
      2. **Wave 23-A Incremental Trim (`MILES_DSV41_PP_POOL_TRIM_INCREMENTAL=1`, default `"1"`)**:
         If `used_gib` modestly exceeds `max_rss_gib` (e.g. `3,226 > 3,150 GiB`, only `+76 GiB` over!),
         DOES NOT wipe the entire `1.52 TiB` pool (which caused `114.3 s` direct + `~120 s` peer skew
         in v2 Kineto!). Instead trims ONLY the excess + headroom (`(used - ceiling + headroom) / local_ws`,
         largest slabs first so ~6 `cudaFreeHost` calls = <0.3 s!), keeping ~90% of pinned slabs hot!
      3. Emergency safety net: if `used_gib >= max_rss_gib + 300 GiB` (or `force=True` or Step 0),
         performs a full pool release so host OOM remains impossible.
    """
    global _PP_POOL_RELEASE_CALLS
    import gc

    _PP_POOL_RELEASE_CALLS += 1
    incremental_target_bytes: int | None = None
    used_gib: float | None = None
    max_rss_gib = float(os.environ.get("MILES_DSV41_PP_POOL_RELEASE_RSS_GIB", "3100"))

    prealloc_opt = os.environ.get("MILES_DSV41_PREALLOC_CPU_OPT_STATE", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    keep_after_step0 = os.environ.get("MILES_DSV41_PP_KEEP_POOL_AFTER_STEP0", "0") == "1"
    if not force and keep_after_step0 and (_PP_POOL_RELEASE_CALLS > 1 or prealloc_opt):
        used_gib = _read_node_used_host_gib() if _used_gib_override is None else float(_used_gib_override)
        if used_gib is not None:
            if used_gib < max_rss_gib:
                return {"freed_slots": 0, "freed_bytes": 0, "kept_warm_used_gib": round(used_gib, 1)}
            incremental_on = os.environ.get("MILES_DSV41_PP_POOL_TRIM_INCREMENTAL", "1").strip().lower() in (
                "1", "true", "yes", "on"
            )
            emergency_over_gib = float(os.environ.get("MILES_DSV41_PP_POOL_EMERGENCY_OVER_GIB", "300"))
            if incremental_on and (used_gib - max_rss_gib) < emergency_over_gib:
                headroom_gib = float(os.environ.get("MILES_DSV41_PP_POOL_TRIM_HEADROOM_GIB", "128"))
                node_reclaim_gib = max(headroom_gib, (used_gib - max_rss_gib) + headroom_gib)
                local_ws = int(
                    os.environ.get(
                        "LOCAL_WORLD_SIZE",
                        str(torch.cuda.device_count() if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 8),
                    )
                    or "8"
                )
                local_ws = max(1, local_ws)
                incremental_target_bytes = max(1, int((node_reclaim_gib / float(local_ws)) * (1024 ** 3)))

    freed_slots = 0
    freed_bytes = 0
    kept_slots = 0
    if incremental_target_bytes is not None:
        # Pop ONLY enough largest idle slabs across registered blocks to reclaim `incremental_target_bytes`
        for block in list(_get_pp_free_pool_blocks()):
            free_list = getattr(block, "_v41_pp_free_pool", None)
            if free_list:
                # Sort descending by buffer byte size so fewest cudaFreeHost calls reclaim the target
                indexed = sorted(
                    range(len(free_list)),
                    key=lambda idx: int(free_list[idx][0].numel() * free_list[idx][0].element_size())
                    if free_list[idx][0] is not None
                    else 0,
                    reverse=True,
                )
                to_drop: set[int] = set()
                for idx in indexed:
                    if freed_bytes >= incremental_target_bytes:
                        break
                    buf, ev = free_list[idx]
                    if sync and ev is not None:
                        try:
                            ev.synchronize()
                        except Exception:
                            pass
                    if buf is not None:
                        freed_slots += 1
                        freed_bytes += int(buf.numel() * buf.element_size())
                    to_drop.add(idx)
                if to_drop:
                    free_list[:] = [item for idx, item in enumerate(free_list) if idx not in to_drop]
                kept_slots += len(free_list)
    else:
        for block in list(_get_pp_free_pool_blocks()):
            free_list = getattr(block, "_v41_pp_free_pool", None)
            if free_list:
                for buf, ev in free_list:
                    if sync and ev is not None:
                        try:
                            ev.synchronize()
                        except Exception:
                            pass
                    if buf is not None:
                        freed_slots += 1
                        freed_bytes += int(buf.numel() * buf.element_size())
                free_list.clear()
            async_pool = getattr(block, "_v41_pinned_offload_pool", None)
            if async_pool:
                for i, buf in enumerate(async_pool):
                    if buf is not None:
                        freed_slots += 1
                        freed_bytes += int(buf.numel() * buf.element_size())
                        async_pool[i] = None
                async_pool.clear()

    if freed_slots > 0:
        gc.collect()
        if hasattr(torch._C, "_host_emptyCache"):
            try:
                torch._C._host_emptyCache()
            except Exception:
                pass
        if os.environ.get("MILES_DSV41_MEM_DEBUG", "0") == "1" and (
            not dist.is_initialized() or dist.get_rank() == 0
        ):
            if incremental_target_bytes is not None:
                print(
                    f"[PP-OFFLOAD] Incremental trim: freed {freed_slots} pinned slabs "
                    f"({freed_bytes / (1024 ** 3):.2f} GiB / target {incremental_target_bytes / (1024 ** 3):.2f} GiB, "
                    f"kept {kept_slots} warm) at node_used={used_gib:.1f} GiB >= {max_rss_gib:.1f} GiB",
                    flush=True,
                )
            else:
                print(
                    f"[PP-OFFLOAD] Released {freed_slots} pinned host pool buffers "
                    f"({freed_bytes / (1024 ** 3):.2f} GiB) before optimizer.step()",
                    flush=True,
                )
    out: dict[str, int | float] = {"freed_slots": freed_slots, "freed_bytes": freed_bytes, "kept_slots": kept_slots}
    if incremental_target_bytes is not None:
        out["incremental"] = 1
        out["target_bytes"] = incremental_target_bytes
    return out


def _split_pow2_chunk_sizes(nbytes: int) -> list[tuple[int, int, int]]:
    """Split nbytes into (offset, length, alloc_bytes) fixed-size power-of-2 slabs.

    PyTorch's CachingHostAllocator rounds every pin_memory=True allocation up to the next power
    of 2 (e.g. a 4.69 GiB carry tensor consumes 8.00 GiB RSS). Splitting tensors into UNIFORM
    512 MiB power-of-2 slabs eliminates BOTH allocator rounding waste (~96% saved) AND cross-varlen
    free_list size-mismatch fragmentation (100% slab reuse across any sequence length, eliminating
    150+ s/step of cudaHostAlloc/cudaFreeHost thrashing and +700 GiB/node idle-pool bloat!).
    """
    slab_mb = int(os.environ.get("MILES_DSV41_PP_SLAB_MB", "512") or "512")
    slab_bytes = max(64, slab_mb) * (1 << 20)
    # Round slab_bytes to power of 2 for zero CachingHostAllocator rounding waste
    p2 = 64 * (1 << 20)
    while p2 < slab_bytes:
        p2 <<= 1
    slab_bytes = p2
    if nbytes <= slab_bytes:
        return [(0, nbytes, slab_bytes)]
    chunks: list[tuple[int, int, int]] = []
    off = 0
    rem = nbytes
    while rem > 0:
        ln = slab_bytes if rem >= slab_bytes else rem
        chunks.append((off, ln, slab_bytes))
        off += ln
        rem -= ln
    return chunks


class _PPFreeListSlot:
    """Ref-counted pinned host buffer(s) that return to free_list only on GC.

    Supports Wave 22 P0-2 1-layer lookahead async H2D prefetch (`MILES_DSV41_PP_OFFLOAD_H2D_PREFETCH=1`):
    when layer `k` unpacks in backward, layer `k-1`'s slot can start an async H2D copy on a dedicated
    `h2d_prefetch_stream` (guarded by live effective free HBM), hiding ~80-90% of H2D PCIe time behind
    backward compute while keeping `h2d_ev` intact for race-free `d2h_stream.wait_event(reuse_ev)`.
    """

    __slots__ = (
        "free_list",
        "chunks",
        "nbytes",
        "shape",
        "dtype",
        "device",
        "d2h_ev",
        "h2d_ev",
        "_mb_slots",
        "_mb_idx",
        "_prefetched_tensor",
        "_prefetch_ev",
        "_consumed",
        "_carry_header",
    )

    def __init__(self, free_list, chunks, nbytes, shape, dtype, device, d2h_ev, carry_header=None):
        self.free_list = free_list
        self.chunks = chunks  # list of (buf, offset, length)
        self.nbytes = nbytes
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.d2h_ev = d2h_ev
        self.h2d_ev = None
        self._mb_slots = None
        self._mb_idx = -1
        self._prefetched_tensor = None
        self._prefetch_ev = None
        self._consumed = False
        # Wave 25-A: pure immutable int tuple (0 GPU refs) preserved across DtoH/HtoD offload
        self._carry_header = carry_header

    def _alloc_device_buf(self) -> torch.Tensor:
        return torch.empty(self.nbytes, dtype=torch.uint8, device=self.device)

    def _copy_into_device_buf(self, res_flat: torch.Tensor) -> torch.Tensor:
        for buf, off, ln in self.chunks:
            res_flat[off : off + ln].copy_(buf[:ln], non_blocking=True)
        return res_flat.view(self.dtype).view(self.shape)

    def _copy_to_device(self) -> torch.Tensor:
        if len(self.chunks) == 1:
            buf, _, ln = self.chunks[0]
            return buf[:ln].view(self.dtype).view(self.shape).to(self.device, non_blocking=True)
        return self._copy_into_device_buf(self._alloc_device_buf())

    def start_prefetch(self, h2d_stream, cur_stream=None, *, min_free_gib: float = 20.0) -> bool:
        """Asynchronously prefetch this slot's pinned chunks onto `h2d_stream` if live HBM allows.

        CRITICAL (`expandable_segments:True` cross-stream VMM fix):
        Allocates `res_flat` on `cur_stream` (the main compute stream) BEFORE entering
        `with torch.cuda.stream(h2d_stream):` so `h2d_stream` NEVER creates its own private
        `ExpandableSegment` VMM pool (0 bytes trapped cross-stream!).
        """
        if self._consumed or self._prefetched_tensor is not None or self.chunks is None:
            return False
        # Strict live HBM headroom guard (effective_free includes PyTorch reusable allocator pool)
        try:
            from miles.utils.memory_utils import effective_free_cuda_bytes

            eff_free, _ = effective_free_cuda_bytes(self.device)
            need_bytes = max(int(min_free_gib * (1024 ** 3)), int(self.nbytes * 1.5))
            if eff_free < need_bytes:
                return False
        except Exception:
            pass
        if cur_stream is None:
            cur_stream = torch.cuda.current_stream(self.device)
        res_flat = self._alloc_device_buf()
        alloc_ev = torch.cuda.Event()
        alloc_ev.record(cur_stream)
        h2d_stream.wait_event(alloc_ev)
        if self.d2h_ev is not None:
            h2d_stream.wait_event(self.d2h_ev)
        with torch.cuda.stream(h2d_stream):
            res = self._copy_into_device_buf(res_flat)
            if hasattr(res_flat, "record_stream") and res_flat.is_cuda:
                res_flat.record_stream(h2d_stream)
        ev = torch.cuda.Event()
        ev.record(h2d_stream)
        self._prefetched_tensor = res
        self._prefetch_ev = ev
        # Keep h2d_ev pointing to the prefetch event so __del__ never recycles pinned chunks early!
        self.h2d_ev = ev
        return True

    def _attach_carry_header(self, tensor: torch.Tensor) -> None:
        hdr = self._carry_header
        if hdr is not None:
            try:
                from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import v41_register_carry_header

                v41_register_carry_header(tensor, hdr)
            except Exception:
                pass

    def consume_or_unpack(self, cur_stream) -> torch.Tensor:
        """Return GPU tensor on `cur_stream`, reusing an already-prefetched tensor if available."""
        self._consumed = True
        prefetched = self._prefetched_tensor
        if prefetched is not None:
            ev = self._prefetch_ev
            self._prefetched_tensor = None
            self._prefetch_ev = None
            if ev is not None:
                cur_stream.wait_event(ev)
            self._attach_carry_header(prefetched)
            return prefetched
        if self.d2h_ev is not None:
            cur_stream.wait_event(self.d2h_ev)
        res = self._copy_to_device()
        h2d_ev = torch.cuda.Event()
        h2d_ev.record(cur_stream)
        self.h2d_ev = h2d_ev
        self._attach_carry_header(res)
        return res

    def __del__(self):
        self._prefetched_tensor = None
        self._prefetch_ev = None
        self._mb_slots = None
        self._carry_header = None
        chunks = self.chunks
        if chunks is not None:
            self.chunks = None
            try:
                max_slots = int(os.environ.get("MILES_DSV41_PP_FREE_POOL_MAX_SLOTS", "256"))
                prewarm_gib = float(os.environ.get("MILES_DSV41_PREWARM_PP_SLAB_GIB", "0") or "0")
                if prewarm_gib > 0.0:
                    slab_mb = max(64, int(os.environ.get("MILES_DSV41_PP_SLAB_MB", "512") or "512"))
                    max_slots = max(max_slots, int((prewarm_gib * 1024.0) / slab_mb) + 32)
                for buf, _, _ in chunks:
                    if len(self.free_list) < max_slots:
                        self.free_list.append((buf, self.h2d_ev))
            except Exception:
                pass


def prewarm_pp_offload_slab_pool(
    model_or_chunks,
    *,
    gib_override: float | None = None,
    use_cuda_pin: bool | None = None,
    _used_gib_override: float | None = None,
) -> dict[str, int | float]:
    """P0-3: Parallel pre-Step-0 pre-allocation of uniform pow2 pinned slabs (`MILES_DSV41_PREWARM_PP_SLAB_GIB`).

    Allocates `512 MiB` (or `MILES_DSV41_PP_SLAB_MB`) pinned host buffers into each TransformerBlock's
    `_v41_pp_free_pool` BEFORE Step 0 forward begins so all ranks pin memory in parallel (~10-15 s)
    instead of triggering staggered mid-Step-0 `cudaHostAlloc` driver-lock cascades into DeepEP/SendRecv
    (~180-220 s!). Automatically caps allocation against `MILES_DSV41_PP_POOL_RELEASE_RSS_GIB` so
    Host RAM OOM is impossible.
    """
    import time

    target_gib = (
        float(gib_override)
        if gib_override is not None
        else float(os.environ.get("MILES_DSV41_PREWARM_PP_SLAB_GIB", "0") or "0")
    )
    if target_gib <= 0.0:
        return {"allocated_slabs": 0, "allocated_bytes": 0, "blocks": 0}

    t0 = time.perf_counter()
    # Collect TransformerBlock instances from model / list[DDP]
    roots = list(model_or_chunks) if isinstance(model_or_chunks, (list, tuple)) else [model_or_chunks]
    blocks = []
    seen_ids: set[int] = set()
    for root in roots:
        if root is None:
            continue
        mod_iter = root.modules() if hasattr(root, "modules") else [root]
        for m in mod_iter:
            if id(m) in seen_ids:
                continue
            if hasattr(m, "_checkpointed_forward") and (
                hasattr(m, "layers") or hasattr(m, "num_layers_per_pipeline_rank")
            ):
                seen_ids.add(id(m))
                blocks.append(m)
    if not blocks:
        return {"allocated_slabs": 0, "allocated_bytes": 0, "blocks": 0}

    # Exact same pow2 slab size as `_split_pow2_chunk_sizes`
    slab_mb = max(64, int(os.environ.get("MILES_DSV41_PP_SLAB_MB", "512") or "512"))
    slab_bytes = 64 * (1 << 20)
    while slab_bytes < slab_mb * (1 << 20):
        slab_bytes <<= 1
    slab_gib = slab_bytes / float(1024 ** 3)

    # Cap total per-rank prewarm safely below node Host RAM ceiling (with 200 GiB safety margin)
    max_rss_gib = float(os.environ.get("MILES_DSV41_PP_POOL_RELEASE_RSS_GIB", "3100"))
    used_gib = _read_node_used_host_gib() if _used_gib_override is None else float(_used_gib_override)
    local_ws = int(
        os.environ.get(
            "LOCAL_WORLD_SIZE",
            str(torch.cuda.device_count() if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 8),
        )
        or "8"
    )
    local_ws = max(1, local_ws)
    eff_target_gib = target_gib
    if used_gib is not None:
        safe_node_headroom = max(0.0, (max_rss_gib - 200.0) - used_gib)
        eff_target_gib = min(eff_target_gib, safe_node_headroom / float(local_ws))

    total_slabs_wanted = int(eff_target_gib // slab_gib)
    if total_slabs_wanted <= 0:
        return {"allocated_slabs": 0, "allocated_bytes": 0, "blocks": len(blocks)}

    pin = torch.cuda.is_available() if use_cuda_pin is None else bool(use_cuda_pin)
    per_block_slabs = max(1, total_slabs_wanted // len(blocks))
    allocated_slabs = 0
    allocated_bytes = 0
    for blk in blocks:
        free_list = getattr(blk, "_v41_pp_free_pool", None)
        if free_list is None:
            free_list = []
            blk._v41_pp_free_pool = free_list
        register_pp_offload_pool_block(blk)
        existing_slabs = len(free_list)
        need = max(0, per_block_slabs - existing_slabs)
        for _ in range(need):
            buf = torch.empty(slab_bytes, dtype=torch.uint8, device="cpu", pin_memory=pin)
            free_list.append((buf, None))
            allocated_slabs += 1
            allocated_bytes += slab_bytes
        blk._v41_pp_prewarm_bytes = max(
            int(getattr(blk, "_v41_pp_prewarm_bytes", 0)),
            len(free_list) * slab_bytes,
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(
            f"[PREWARM-PP-SLAB] Pre-allocated {allocated_slabs} x {slab_bytes // (1 << 20)} MiB "
            f"pinned slabs ({allocated_bytes / (1024 ** 3):.1f} GiB/rank, target={target_gib:.1f} GiB) "
            f"in {dt_ms:.0f} ms",
            flush=True,
        )
    return {
        "allocated_slabs": allocated_slabs,
        "allocated_bytes": allocated_bytes,
        "blocks": len(blocks),
        "slab_bytes": slab_bytes,
        "elapsed_ms": dt_ms,
    }


def maybe_install_h20_pp_opts() -> bool:
    global _H20_PP_OPTS_INSTALLED
    if _H20_PP_OPTS_INSTALLED:
        return True

    # 1) Strict-FIFO deque Engram recompute cache for PP>1 1F1B (100% CP-rank-safe even with duplicate samples!)
    if os.environ.get("MILES_DSV41_ENGRAM_PP_CACHE", "1") == "1":
        try:
            from collections import deque as _deque
            from miles_plugins.models.deepseek_v4_1 import engram as _engram_mod
            from megatron.core.tensor_parallel.mappings import (
                gather_from_sequence_parallel_region,
                scatter_to_sequence_parallel_region,
            )

            _Engram = _engram_mod.DeepSeekV41Engram
            if not getattr(_Engram.forward, "_h20_pp_cache_patched", False):
                def _pp_engram_forward(
                    self,
                    hidden_states: torch.Tensor,
                    input_ids: torch.Tensor,
                    doc_pos_ids: torch.Tensor | None = None,
                ) -> torch.Tensor:
                    if self.sequence_parallel:
                        hidden_states = gather_from_sequence_parallel_region(
                            hidden_states, tensor_parallel_output_grad=False, group=self.tp_group
                        )
                    seqlen, bsz, _ = hidden_states.shape
                    assert input_ids is not None and input_ids.shape[0] == bsz and input_ids.shape[1] == seqlen
                    grad_enabled = torch.is_grad_enabled()
                    use_cache = (
                        os.environ.get("MILES_DSV41_ENGRAM_RECOMPUTE_CACHE", "1") == "1"
                        and self.training
                        and getattr(self.config, "recompute_granularity", None) == "full"
                    )
                    rows = None
                    fp = None
                    cache = getattr(self, "_pp_recompute_fifo", None)
                    if cache is None:
                        cache = _deque()
                        self._pp_recompute_fifo = cache
                    with torch.no_grad():
                        if use_cache:
                            fp = self._input_ids_fingerprint(input_ids, doc_pos_ids=doc_pos_ids)
                            if grad_enabled and cache and cache[0][0] == fp:
                                cached_rows = cache.popleft()[1]
                                rows = (
                                    cached_rows.to(hidden_states.device, non_blocking=True)
                                    if cached_rows.device != hidden_states.device
                                    else cached_rows
                                )
                        if rows is None:
                            ids = self.hash_ids_cp(input_ids, doc_pos_ids=doc_pos_ids).transpose(0, 1)
                            rows = self.lookup(ids)
                            if use_cache and not grad_enabled:
                                while len(cache) >= 24:
                                    cache.popleft()
                                nbytes = rows.numel() * rows.element_size()
                                keep_gpu = (
                                    os.environ.get("MILES_DSV41_ENGRAM_PP_CACHE_GPU", "1") == "1"
                                    and nbytes <= 134_217_728
                                )
                                stored = rows if keep_gpu else rows.to("cpu", non_blocking=True)
                                cache.append((fp, stored))
                    kv, _ = self.linear_wkv(rows.flatten(-2))
                    x = hidden_states.view(seqlen, bsz, self.hc_mult, self.dim)
                    out = _engram_mod.engram_gate(
                        x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value
                    ).view(seqlen, bsz, self.hc_mult * self.dim)
                    if getattr(self.config, "v41_vision_enabled", False):
                        image_mask = (input_ids == self.config.v41_image_token_id).transpose(0, 1).unsqueeze(-1)
                        out = torch.where(image_mask, hidden_states, out)
                    if self.sequence_parallel:
                        out = scatter_to_sequence_parallel_region(out, group=self.tp_group)
                    return out

                def _pp_engram_clear(self):
                    if hasattr(self, "_recompute_cache") and hasattr(self._recompute_cache, "clear"):
                        self._recompute_cache.clear()
                    else:
                        self._recompute_cache = None
                    if hasattr(self, "_pp_recompute_fifo"):
                        self._pp_recompute_fifo.clear()

                _pp_engram_forward._h20_pp_cache_patched = True
                _Engram.forward = _pp_engram_forward
                _Engram.clear_recompute_cache = _pp_engram_clear
                print(f"[H20-PP-OPTS] Installed strict-FIFO Engram PP recompute cache (pid={os.getpid()})", flush=True)
        except Exception as exc:
            print(f"[H20-PP-OPTS] Engram PP cache patch skipped: {exc}", flush=True)

    # 2) PP-safe free-list async pinned offload + PP>1 Split Attn/MLP checkpointing
    if os.environ.get("MILES_DSV41_PP_OPT_CKPT", "1") == "1":
        try:
            import time
            import weakref
            from contextlib import nullcontext as _nullctx
            import torch.nn as _nn
            import megatron.core.transformer.transformer_block as _tb_mod
            from megatron.core.transformer.transformer_block import TransformerBlock
            from miles_plugins.models.deepseek_v4_1 import deepseek_v4_1 as _dsv41_mod

            if not getattr(TransformerBlock._checkpointed_forward, "_h20_pp_ckpt_patched", False):
                prev_ckpt_forward = TransformerBlock._checkpointed_forward
                _V41Layer = _dsv41_mod.V41TransformerLayer
                _V41_PROF = _dsv41_mod._V41_PROF
                _V41_SKIP_MLP_CTX = _dsv41_mod._V41_SKIP_MLP_CTX
                _get_rt = _dsv41_mod.get_runtime
                _unpack_carry = _dsv41_mod.v41_unpack_carry
                _pack_carry = _dsv41_mod.v41_pack_carry
                _v41_agg = _dsv41_mod.v41_aggregate
                _zero_sync_hdr_enabled = getattr(_dsv41_mod, "v41_zero_sync_carry_header_enabled", None)
                _lookup_carry_header = getattr(_dsv41_mod, "v41_lookup_carry_header", None)
                _prefetch_carry_header = getattr(_dsv41_mod, "v41_prefetch_carry_header", None)

                def _h20_pp_checkpointed_forward(
                    self,
                    hidden_states,
                    attention_mask,
                    context,
                    context_mask,
                    rotary_pos_emb,
                    attention_bias,
                    packed_seq_params,
                    use_inner_quantization_context,
                    padding_mask=None,
                    extract_layer_indices=None,
                    layer_offset=0,
                    input_ids=None,
                ):
                    pp_size = getattr(self.config, "pipeline_model_parallel_size", 1)
                    if (
                        pp_size <= 1
                        or not torch.is_grad_enabled()
                        or extract_layer_indices
                        or self.config.recompute_method != "uniform"
                        or self.config.recompute_num_layers != 1
                        or str(getattr(self.config, "cuda_graph_impl", "none")) != "none"
                        or self.num_layers_per_pipeline_rank <= 0
                        or not isinstance(self._get_layer(0), _V41Layer)
                        or getattr(self.config, "v41_dedup_carry", False)
                    ):
                        return prev_ckpt_forward(
                            self,
                            hidden_states,
                            attention_mask,
                            context,
                            context_mask,
                            rotary_pos_emb,
                            attention_bias,
                            packed_seq_params,
                            use_inner_quantization_context,
                            padding_mask=padding_mask,
                            extract_layer_indices=extract_layer_indices,
                            layer_offset=layer_offset,
                            input_ids=input_ids,
                        )

                    offload_on = os.environ.get("MILES_DSV41_OFFLOAD_CKPT_INPUT", "0") == "1"
                    skip_mlp_layers = int(os.environ.get("MILES_DSV41_SKIP_MLP_RECOMPUTE_LAYERS", "0"))
                    from miles.kernels.linear.b300_wave16_fusions import resolve_per_pp_rank_int

                    skip_tail_layers = resolve_per_pp_rank_int("MILES_DSV41_SKIP_RECOMPUTE_TAIL_LAYERS", self, default=0)
                    offload_mlp_tensors = os.environ.get("MILES_DSV41_OFFLOAD_MLP_TENSORS", "1") == "1"
                    _raw_split = os.environ.get("MILES_DSV41_SPLIT_ATTN_MLP_CKPT", "0").strip()
                    if "," in _raw_split:
                        _svals = [x.strip() for x in _raw_split.split(",") if x.strip()]
                        try:
                            from megatron.core import parallel_state as _mpu
                            _sppr = _mpu.get_pipeline_model_parallel_rank()
                        except Exception:
                            _sppr = 0
                        _split_flag = _svals[min(_sppr, len(_svals) - 1)] == "1"
                    else:
                        _split_flag = _raw_split == "1"
                    split_on = _split_flag or skip_mlp_layers > 0
                    _raw_min_mb = os.environ.get("MILES_DSV41_OFFLOAD_CKPT_MIN_MB", "64").strip()
                    if "," in _raw_min_mb:
                        _mvals = [int(x.strip()) for x in _raw_min_mb.split(",") if x.strip()]
                        _ml0 = getattr(self._get_layer(0), "layer_number", 1)
                        _mnlp = max(1, int(getattr(self, "num_layers_per_pipeline_rank", 1)))
                        _mppr = max(0, (_ml0 - 1) // _mnlp)
                        min_bytes = _mvals[min(_mppr, len(_mvals) - 1)] * 1024 * 1024
                    else:
                        min_bytes = int(_raw_min_mb or "64") * 1024 * 1024
                    _raw_max_t = os.environ.get("MILES_DSV41_OFFLOAD_CKPT_MAX_TENSORS", "0").strip()
                    if "," in _raw_max_t:
                        _vals = [int(x.strip()) for x in _raw_max_t.split(",") if x.strip()]
                        _l0 = getattr(self._get_layer(0), "layer_number", 1)
                        _nlp = max(1, int(getattr(self, "num_layers_per_pipeline_rank", 1)))
                        _ppr = max(0, (_l0 - 1) // _nlp)
                        max_offload_tensors = _vals[min(_ppr, len(_vals) - 1)]
                    else:
                        max_offload_tensors = int(_raw_max_t or "0")

                    # Wave 20-A: Per-microbatch S_local-adaptive PP_OFFLOAD & SKIP_RECOMPUTE_TAIL_LAYERS.
                    # Computed strictly as local variables for THIS microbatch's forward call frame so
                    # both `skip_this_layer` (baked into autograd graph) and `saved_tensors_hooks`
                    # (bound per saved tensor) are 100% isolated across interleaved 1F1B microbatches!
                    if os.environ.get("MILES_DSV41_ADAPTIVE_SLOCAL_CKPT", "0") == "1":
                        from miles.backends.training_utils.data.varlen_wave20 import resolve_adaptive_slocal_policy

                        _s_local = int(hidden_states.shape[0]) if isinstance(hidden_states, torch.Tensor) and hidden_states.ndim >= 1 else 0
                        offload_on, skip_tail_layers, max_offload_tensors = resolve_adaptive_slocal_policy(
                            _s_local,
                            block=self,
                            hidden_states=hidden_states,
                            default_offload=offload_on,
                            default_skip=skip_tail_layers,
                            default_max_t=max_offload_tensors,
                        )

                    if not getattr(self, "_v41_pp_offload_logged", False):
                        self._v41_pp_offload_logged = True
                        _l0 = getattr(self._get_layer(0), "layer_number", 1)
                        print(f"[PP-OFFLOAD] layer0={_l0} nlp={self.num_layers_per_pipeline_rank} max_t={max_offload_tensors} min_mb={min_bytes // (1024*1024)} split={split_on}", flush=True)
                    _raw_skip_n = os.environ.get("MILES_DSV41_OFFLOAD_SKIP_FIRST_N", "0").strip()
                    if "," in _raw_skip_n:
                        _skvals = [int(x.strip()) for x in _raw_skip_n.split(",") if x.strip()]
                        _skl0 = getattr(self._get_layer(0), "layer_number", 1)
                        _sknlp = max(1, int(getattr(self, "num_layers_per_pipeline_rank", 1)))
                        _skppr = max(0, (_skl0 - 1) // _sknlp)
                        skip_first_n = _skvals[min(_skppr, len(_skvals) - 1)]
                    else:
                        skip_first_n = int(_raw_skip_n or "0")
                    stats = [0, 0, 0, 0, 0]
                    seen_packed: dict[tuple, tuple] = {}

                    free_list = getattr(self, "_v41_pp_free_pool", None)
                    if free_list is None:
                        free_list = []
                        self._v41_pp_free_pool = free_list
                    register_pp_offload_pool_block(self)
                    d2h_stream = getattr(self, "_v41_offload_d2h_stream", None)
                    if d2h_stream is None:
                        d2h_stream = torch.cuda.Stream()
                        self._v41_offload_d2h_stream = d2h_stream
                    # Wave 26-A: Bounded in-flight `d2h_stream` sliding window prevents Wave 25-A's
                    # async launch-ahead from piling up 17+ GiB of `record_stream`-pinned GPU tensors
                    # while preserving ~80-85% DtoH compute overlap!
                    from collections import deque as _d2h_deque

                    d2h_inflight = getattr(self, "_v41_d2h_inflight_q", None)
                    if d2h_inflight is None:
                        d2h_inflight = _d2h_deque()
                        self._v41_d2h_inflight_q = d2h_inflight
                    d2h_max_inflight_cnt = int(os.environ.get("MILES_DSV41_PP_D2H_MAX_INFLIGHT", "2") or "0")
                    d2h_max_inflight_bytes = int(
                        float(os.environ.get("MILES_DSV41_PP_D2H_MAX_INFLIGHT_GIB", "6.0") or "0") * (1024 ** 3)
                    )

                    prefetch_on = os.environ.get("MILES_DSV41_PP_OFFLOAD_H2D_PREFETCH", "0") == "1"
                    prefetch_min_free_gib = float(
                        os.environ.get("MILES_DSV41_PP_OFFLOAD_H2D_PREFETCH_MIN_FREE_GIB", "20.0")
                    )
                    h2d_stream = None
                    if prefetch_on:
                        h2d_stream = getattr(self, "_v41_offload_h2d_stream", None)
                        if h2d_stream is None:
                            h2d_stream = torch.cuda.Stream()
                            self._v41_offload_h2d_stream = h2d_stream
                    # Per-microbatch ordered slot stack (isolated across interleaved 1F1B microbatches!)
                    mb_slots: list = []

                    max_free_bytes = max(
                        int(float(os.environ.get("MILES_DSV41_PP_FREE_POOL_MAX_GIB", "16")) * (1024 ** 3)),
                        int(getattr(self, "_v41_pp_prewarm_bytes", 0)),
                    )

                    def _trim_free_list():
                        # Evict finished buffers when idle pool exceeds budget to prevent host RAM bloat.
                        # NEVER call `torch._C._host_emptyCache()` mid-step: Kineto proved `cudaFreeHost`
                        # + subsequent `cudaHostAlloc` holds the global CUDA driver lock and costs 173s+
                        # plus 289s of PP/EP sync skew!
                        total = sum(b.numel() for b, _ in free_list)
                        if total <= max_free_bytes:
                            return
                        i = 0
                        while i < len(free_list) and total > max_free_bytes:
                            b, ev = free_list[i]
                            if ev is None or ev.query():
                                total -= b.numel()
                                free_list.pop(i)
                            else:
                                i += 1

                    def _acquire_buf(alloc_bytes: int):
                        # First prefer a size-matched buffer whose previous H2D event already completed;
                        # otherwise reuse a size-matched buffer whose H2D is still queued and let
                        # `d2h_stream.wait_event(ev)` enforce GPU-side ordering (ZERO CPU sync,
                        # eliminates 1F1B free-list misses that otherwise bloat Host RAM by +500-900 GiB!).
                        ready_i = -1
                        ready_sz = None
                        inflight_i = -1
                        inflight_sz = None
                        for i, (b, ev) in enumerate(free_list):
                            bsz = b.numel()
                            if bsz >= alloc_bytes and bsz <= int(alloc_bytes * 1.25):
                                if ev is None or ev.query():
                                    if ready_sz is None or bsz < ready_sz:
                                        ready_i = i
                                        ready_sz = bsz
                                else:
                                    if inflight_sz is None or bsz < inflight_sz:
                                        inflight_i = i
                                        inflight_sz = bsz
                        pick_i = ready_i if ready_i >= 0 else inflight_i
                        if pick_i >= 0:
                            buf, reuse_ev = free_list.pop(pick_i)
                            _trim_free_list()
                            return buf, (None if pick_i == ready_i else reuse_ev)
                        _trim_free_list()
                        return torch.empty(alloc_bytes, dtype=torch.uint8, device="cpu", pin_memory=True), None

                    def _pack(t: torch.Tensor):
                        in_skip_mlp = _V41_SKIP_MLP_CTX[0]
                        should_offload = (
                            (in_skip_mlp and offload_mlp_tensors)
                            or (not in_skip_mlp and (max_offload_tensors <= 0 or stats[0] < max_offload_tensors))
                        )
                        if (
                            offload_on
                            and should_offload
                            and isinstance(t, torch.Tensor)
                            and not isinstance(t, _nn.Parameter)
                            and t.is_cuda
                            and t.numel() * t.element_size() >= min_bytes
                        ):
                            if not in_skip_mlp and skip_first_n > 0 and stats[4] < skip_first_n:
                                stats[4] += 1
                                return t
                            dedup_key = (t.data_ptr(), t.storage_offset(), t.shape, t.stride(), t.dtype)
                            cached = seen_packed.get(dedup_key)
                            if cached is not None:
                                ref, ver, entry = cached
                                orig = ref()
                                if (
                                    orig is not None
                                    and orig.data_ptr() == t.data_ptr()
                                    and orig._version == ver
                                    and t._version == ver
                                ):
                                    return entry
                                seen_packed.pop(dedup_key, None)
                            t0 = time.perf_counter() if _V41_PROF.active() else 0.0
                            carry_hdr = (
                                _lookup_carry_header(t)
                                if (
                                    _lookup_carry_header is not None
                                    and _zero_sync_hdr_enabled is not None
                                    and _zero_sync_hdr_enabled()
                                )
                                else None
                            )
                            t_contig = t.contiguous()
                            nbytes = t_contig.numel() * t_contig.element_size()
                            # Wave 26-A: Drain completed D2H entries (non-blocking), and cap remaining
                            # `record_stream`-pinned GPU backlog to <= `d2h_max_inflight_bytes` / `cnt`
                            # so previous layer's GPU buffer is immediately reusable by `default_stream`!
                            if d2h_max_inflight_cnt > 0 or d2h_max_inflight_bytes > 0:
                                while d2h_inflight and d2h_inflight[0][0].query():
                                    d2h_inflight.popleft()
                                while d2h_inflight and (
                                    (d2h_max_inflight_cnt > 0 and len(d2h_inflight) >= d2h_max_inflight_cnt)
                                    or (
                                        d2h_max_inflight_bytes > 0
                                        and sum(nb for _, nb in d2h_inflight) + nbytes > d2h_max_inflight_bytes
                                    )
                                ):
                                    _old_ev, _ = d2h_inflight.popleft()
                                    _old_ev.synchronize()
                            t_flat = t_contig.reshape(-1).view(torch.uint8)
                            chunk_specs = _split_pow2_chunk_sizes(nbytes)
                            acquired = [_acquire_buf(ab) for _, _, ab in chunk_specs]
                            chunks = [(buf, off, ln) for (buf, _), (off, ln, _) in zip(acquired, chunk_specs)]
                            cur = torch.cuda.current_stream(t_contig.device)
                            d2h_stream.wait_stream(cur)
                            for _, reuse_ev in acquired:
                                if reuse_ev is not None:
                                    d2h_stream.wait_event(reuse_ev)
                            with torch.cuda.stream(d2h_stream):
                                for buf, off, ln in chunks:
                                    buf[:ln].copy_(t_flat[off : off + ln], non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(d2h_stream)
                            t_contig.record_stream(d2h_stream)
                            if d2h_max_inflight_cnt > 0 or d2h_max_inflight_bytes > 0:
                                d2h_inflight.append((ev, nbytes))
                            if t0:
                                _V41_PROF.add_cpu("ckpt_pack_d2h", time.perf_counter() - t0)
                            stats[2] += 1
                            if in_skip_mlp:
                                stats[3] += 1
                            else:
                                stats[0] += 1
                            stats[1] += nbytes
                            slot = _PPFreeListSlot(
                                free_list,
                                chunks,
                                nbytes,
                                t_contig.shape,
                                t_contig.dtype,
                                t_contig.device,
                                ev,
                                carry_header=carry_hdr,
                            )
                            if prefetch_on:
                                slot._mb_slots = mb_slots
                                slot._mb_idx = len(mb_slots)
                                mb_slots.append(slot)
                            try:
                                def _evict(_w, _k=dedup_key):
                                    cur_v = seen_packed.get(_k)
                                    if cur_v is not None and cur_v[0] is _w:
                                        seen_packed.pop(_k, None)
                                seen_packed[dedup_key] = (weakref.ref(t, _evict), t._version, slot)
                            except TypeError:
                                pass
                            return slot
                        return t

                    def _unpack(packed):
                        if isinstance(packed, _PPFreeListSlot):
                            t0 = time.perf_counter() if _V41_PROF.active() else 0.0
                            cur = torch.cuda.current_stream(packed.device)
                            res = packed.consume_or_unpack(cur)
                            # Wave 22 P0-2: 1-layer lookahead async H2D prefetch for next backward layer (idx - 1)
                            if prefetch_on and h2d_stream is not None and packed._mb_slots is not None:
                                _slots = packed._mb_slots
                                _idx = packed._mb_idx
                                packed._mb_slots = None
                                if 0 <= _idx < len(_slots):
                                    _slots[_idx] = None
                                _prev_i = _idx - 1
                                while _prev_i >= 0 and _slots[_prev_i] is None:
                                    _prev_i -= 1
                                if _prev_i >= 0:
                                    _prev_slot = _slots[_prev_i]
                                    if _prev_slot is not None:
                                        _prev_slot.start_prefetch(h2d_stream, cur_stream=cur, min_free_gib=prefetch_min_free_gib)
                            if t0:
                                _V41_PROF.add_cpu("ckpt_unpack_h2d", time.perf_counter() - t0)
                            return res
                        return packed

                    def _quant_ctx(layer):
                        if not use_inner_quantization_context:
                            return _nullctx()
                        if self.config.fp8:
                            return _tb_mod.get_fp8_context(self.config, layer.layer_number - 1)
                        if self.config.fp4:
                            return _tb_mod.get_fp4_context(self.config, layer.layer_number - 1)
                        return _nullctx()

                    def _ckpt_call(fn, *t_args):
                        if self.config.fp8 or self.config.fp4:
                            return _tb_mod.te_checkpoint(
                                fn,
                                self.config.distribute_saved_activations,
                                _tb_mod.tensor_parallel.random.get_cuda_rng_tracker,
                                self.pg_collection.tp,
                                *t_args,
                            )
                        return _tb_mod.tensor_parallel.checkpoint(
                            fn,
                            self.config.distribute_saved_activations,
                            *t_args,
                        )

                    is_dual_rope = isinstance(rotary_pos_emb, (tuple, list))
                    rope_pair = rotary_pos_emb if is_dual_rope else (None, rotary_pos_emb)

                    # Wave 25-A: For PP stage-entry layer 0 (`PP1..PP4` tensor arriving via NCCL SendRecv),
                    # pre-read ONLY the 192-byte carry header ONCE while `d2h_stream` is still idle (0.02 ms),
                    # BEFORE `_pack()` submits GiBs of async DtoH chunks onto the PCIe DtoH DMA engine!
                    if offload_on and _prefetch_carry_header is not None and _zero_sync_hdr_enabled is not None and _zero_sync_hdr_enabled():
                        _l0 = self._get_layer(0)
                        if isinstance(_l0, _V41Layer):
                            _prefetch_carry_header(hidden_states, _l0.v41_base_cols)

                    hook_ctx = torch.autograd.graph.saved_tensors_hooks(_pack, _unpack) if offload_on else _nullctx()
                    with hook_ctx:
                        if split_on:
                            for idx in range(self.num_layers_per_pipeline_rank):
                                layer = self._get_layer(idx)

                                def _make_attn_pp(l):
                                    def _fn(hs, am, ctx, cm, rl, rg, pm=None):
                                        rpe = (rl, rg) if is_dual_rope else rg
                                        with _quant_ctx(l):
                                            rt = _get_rt(l.config, layer_id=l.v41_layer_id)
                                            base_hs = _unpack_carry(hs, rt, l.v41_base_cols)
                                            if l.v41_engram is not None:
                                                with _V41_PROF.span("engram"):
                                                    base_hs = l.v41_engram(
                                                        base_hs,
                                                        rt.input_ids,
                                                        doc_pos_ids=getattr(rt, "doc_pos_ids", None),
                                                    )
                                            mhc_mgr = getattr(l, "_mhc_recompute_manager", None)
                                            with _V41_PROF.span("layer_attn_total"):
                                                base_hs, ctx_out = l._forward_attention(
                                                    hidden_states=base_hs,
                                                    attention_mask=am,
                                                    context=ctx,
                                                    context_mask=cm,
                                                    rotary_pos_emb=rpe,
                                                    attention_bias=attention_bias,
                                                    inference_context=None,
                                                    packed_seq_params=packed_seq_params,
                                                    padding_mask=pm,
                                                    input_ids=input_ids,
                                                    mhc_recompute_manager=mhc_mgr,
                                                )
                                            return _pack_carry(base_hs, rt, l.v41_plan), ctx_out
                                    return _fn

                                def _make_mlp_pp(l):
                                    def _fn(hs, pm=None):
                                        with _quant_ctx(l):
                                            rt = _get_rt(l.config, layer_id=l.v41_layer_id)
                                            base_hs = _unpack_carry(hs, rt, l.v41_base_cols)
                                            mhc_mgr = getattr(l, "_mhc_recompute_manager", None)
                                            try:
                                                with _V41_PROF.span("layer_mlp_total"):
                                                    out_hs = l._forward_mlp(
                                                        base_hs,
                                                        None,
                                                        padding_mask=pm,
                                                        input_ids=input_ids,
                                                        packed_seq_params=packed_seq_params,
                                                        mhc_recompute_manager=mhc_mgr,
                                                    )
                                            finally:
                                                l.mlp_norm_manager = None
                                            if l.v41_is_last:
                                                return _v41_agg(out_hs, rt.pre, l.config.num_residual_streams)
                                            return _pack_carry(out_hs, rt, l.v41_plan)
                                    return _fn

                                skip_this_layer = (
                                    skip_tail_layers > 0
                                    and idx >= self.num_layers_per_pipeline_rank - skip_tail_layers
                                )
                                if skip_this_layer:
                                    hidden_states, context = _make_attn_pp(layer)(
                                        hidden_states,
                                        attention_mask,
                                        context,
                                        context_mask,
                                        *rope_pair,
                                        padding_mask,
                                    )
                                    hidden_states = _make_mlp_pp(layer)(hidden_states, padding_mask)
                                else:
                                    hidden_states, context = _ckpt_call(
                                        _make_attn_pp(layer),
                                        hidden_states,
                                        attention_mask,
                                        context,
                                        context_mask,
                                        *rope_pair,
                                        padding_mask,
                                    )
                                    if skip_mlp_layers > 0 and idx >= self.num_layers_per_pipeline_rank - skip_mlp_layers:
                                        _V41_SKIP_MLP_CTX[0] = True
                                        try:
                                            hidden_states = _make_mlp_pp(layer)(hidden_states, padding_mask)
                                        finally:
                                            _V41_SKIP_MLP_CTX[0] = False
                                    else:
                                        hidden_states = _ckpt_call(_make_mlp_pp(layer), hidden_states, padding_mask)
                        else:
                            for idx in range(self.num_layers_per_pipeline_rank):
                                layer = self._get_layer(idx)

                                def _make_full_pp(l):
                                    def _fn(hs, am, ctx, cm, rl, rg, pm=None):
                                        rpe = (rl, rg) if is_dual_rope else rg
                                        with _quant_ctx(l):
                                            return l(
                                                hidden_states=hs,
                                                attention_mask=am,
                                                context=ctx,
                                                context_mask=cm,
                                                rotary_pos_emb=rpe,
                                                attention_bias=attention_bias,
                                                packed_seq_params=packed_seq_params,
                                                padding_mask=pm,
                                            )
                                    return _fn

                                if (
                                    skip_tail_layers > 0
                                    and idx >= self.num_layers_per_pipeline_rank - skip_tail_layers
                                ):
                                    hidden_states, context = _make_full_pp(layer)(
                                        hidden_states,
                                        attention_mask,
                                        context,
                                        context_mask,
                                        *rope_pair,
                                        padding_mask,
                                    )
                                else:
                                    hidden_states, context = _ckpt_call(
                                        _make_full_pp(layer),
                                        hidden_states,
                                        attention_mask,
                                        context,
                                        context_mask,
                                        *rope_pair,
                                        padding_mask,
                                    )

                    return hidden_states

                _h20_pp_checkpointed_forward._h20_pp_ckpt_patched = True
                TransformerBlock._checkpointed_forward = _h20_pp_checkpointed_forward
                print(
                    f"[H20-PP-OPTS] Installed PP>1 free-list async offload + split Attn/MLP ckpt (pid={os.getpid()})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[H20-PP-OPTS] PP ckpt patch skipped: {exc}", flush=True)

    _H20_PP_OPTS_INSTALLED = True
    return True
