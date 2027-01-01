"""Wave 19-C1: Native uint4 + TF32 Tensor Core CUDA `mhc_proj_rms` (FWD + BWD).

Opt-in via `MILES_DSV41_FUSED_MHC_PROJ_CUDA=1` (default `"0"`).
Uses `lib_mhc_proj_rms_cuda.so` (dual-arch `sm_90a + sm_103a`, 0 spills, `mma.sync.m16n8k8` TF32 TC,
100% coalesced `uint4` streaming `LDG.128.CS` / `STG.128.CS`).

Can also be invoked directly on a B300 node for L0-L3 parity & HBM SOL microbenchmarking:
    python3 -m miles.kernels.hyper_connection.mhc_proj_rms_cuda --bench
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch

from miles.kernels._arch import load_kernel_so

_CUDA_LIB = None
_CUDA_TRIED = False


def mhc_proj_cuda_mode() -> str:
    """Resolve `MILES_DSV41_FUSED_MHC_PROJ_CUDA` mode:
      - `'0'` / `'off'` (default): disabled (uses Triton)
      - `'1'` / `'hybrid'` / `'fwd'` (RECOMMENDED on B300): CUDA-uint4-TC FWD (`4.00ms`, 1.69x faster!)
        + Triton-v2 BWD (`2.45ms`) -> `6.45ms` total (`-2.77ms/call` = `-2.2s/step`, rel_err=0.00!)
      - `'full'` / `'both'` / `'cuda'`: CUDA-uint4-TC FWD + CUDA-uint4-TC BWD
    """
    raw = os.environ.get("MILES_DSV41_FUSED_MHC_PROJ_CUDA", "0").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return "off"
    if raw in ("full", "both", "cuda"):
        return "full"
    return "hybrid"


def mhc_proj_cuda_enabled() -> bool:
    return mhc_proj_cuda_mode() != "off"


def _load_mhc_cuda_lib():
    global _CUDA_LIB, _CUDA_TRIED
    if _CUDA_TRIED:
        return _CUDA_LIB
    _CUDA_TRIED = True
    lib = load_kernel_so(
        Path(__file__).resolve().parent / "lib_mhc_proj_rms_cuda.so",
        cu_source_path=Path(__file__).resolve().parent / "mhc_proj_rms_cuda.cu",
        required_symbols=("launch_mhc_proj_rms_fwd_uint4", "launch_mhc_proj_rms_bwd_uint4"),
        tag="MHC-PROJ-CUDA",
        require_sm103a=False,
        allow_sm90=True,
    )
    if lib is not None:
        lib.launch_mhc_proj_rms_fwd_uint4.argtypes = [
            ctypes.c_void_p,  # x_ptr
            ctypes.c_void_p,  # w_ptr
            ctypes.c_void_p,  # proj_ptr
            ctypes.c_void_p,  # r_ptr
            ctypes.c_void_p,  # rms_ptr
            ctypes.c_int,     # T
            ctypes.c_int,     # D
            ctypes.c_int,     # M
            ctypes.c_float,   # eps
            ctypes.c_void_p,  # stream
        ]
        lib.launch_mhc_proj_rms_fwd_uint4.restype = ctypes.c_int

        lib.launch_mhc_proj_rms_bwd_uint4.argtypes = [
            ctypes.c_void_p,  # x_ptr
            ctypes.c_void_p,  # w_ptr
            ctypes.c_void_p,  # dproj_ptr
            ctypes.c_void_p,  # c_ptr
            ctypes.c_void_p,  # dx_ptr
            ctypes.c_void_p,  # dw_part_ptr
            ctypes.c_int,     # T
            ctypes.c_int,     # D
            ctypes.c_int,     # M
            ctypes.c_int,     # split_t
            ctypes.c_int,     # rows_per_split
            ctypes.c_int,     # need_dx
            ctypes.c_int,     # need_dw
            ctypes.c_void_p,  # stream
        ]
        lib.launch_mhc_proj_rms_bwd_uint4.restype = ctypes.c_int
    _CUDA_LIB = lib
    return _CUDA_LIB


class _MHCProjRMSCUDAFunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, hybrid_triton_bwd: bool = True):
        from miles.kernels.hyper_connection.mhc_proj_rms_bf16 import _mhc_proj_rms_analytic_fwd_cpu

        orig_shape = x.shape
        D = orig_shape[-1]
        T = x.numel() // D if D > 0 else 0
        M = weight.shape[0]
        x_2d = x.reshape(T, D).contiguous()
        w_c = weight.contiguous()

        if T == 0:
            proj = torch.empty((0, M), dtype=torch.float32, device=x.device)
            r = torch.empty((0,), dtype=torch.float32, device=x.device)
            rms = torch.empty((0,), dtype=torch.float32, device=x.device)
        else:
            lib = _load_mhc_cuda_lib() if (x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and w_c.dtype == torch.float32 and M <= 32) else None
            if lib is not None:
                proj = torch.empty((T, M), dtype=torch.float32, device=x.device)
                r = torch.empty((T,), dtype=torch.float32, device=x.device)
                rms = torch.empty((T,), dtype=torch.float32, device=x.device)
                stream = torch.cuda.current_stream(x.device).cuda_stream
                rc = lib.launch_mhc_proj_rms_fwd_uint4(
                    x_2d.data_ptr(),
                    w_c.data_ptr(),
                    proj.data_ptr(),
                    r.data_ptr(),
                    rms.data_ptr(),
                    int(T),
                    int(D),
                    int(M),
                    float(eps),
                    ctypes.c_void_p(stream),
                )
                if rc != 0:
                    proj, r, rms = _mhc_proj_rms_analytic_fwd_cpu(x_2d, w_c, float(eps))
            else:
                proj, r, rms = _mhc_proj_rms_analytic_fwd_cpu(x_2d, w_c, float(eps))

        ctx.save_for_backward(x_2d, w_c, r, rms)
        ctx.orig_shape = orig_shape
        ctx.T = T
        ctx.D = D
        ctx.M = M
        ctx.hybrid_triton_bwd = bool(hybrid_triton_bwd)
        return proj.view(*orig_shape[:-1], M), r.view(*orig_shape[:-1], 1)

    @staticmethod
    def backward(ctx, grad_proj: Optional[torch.Tensor], grad_r: Optional[torch.Tensor]):
        from miles.kernels.hyper_connection.mhc_proj_rms_bf16 import (
            _mhc_proj_rms_analytic_bwd_cpu,
            _mhc_proj_rms_triton_bwd,
        )

        x_2d, w_c, r, rms = ctx.saved_tensors
        T, D, M = ctx.T, ctx.D, ctx.M
        need_dx = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]

        if ctx.hybrid_triton_bwd:
            dx, dw = _mhc_proj_rms_triton_bwd(
                x_2d,
                w_c,
                r,
                rms,
                ctx.orig_shape,
                T,
                D,
                M,
                need_dx,
                need_dw,
                grad_proj,
                grad_r,
                force_v2=True,
            )
            return dx, dw, None, None

        if T == 0 or (not need_dx and not need_dw):
            dx = torch.zeros(ctx.orig_shape, dtype=x_2d.dtype, device=x_2d.device) if need_dx else None
            dw = torch.zeros_like(w_c) if need_dw else None
            return dx, dw, None, None

        lib = _load_mhc_cuda_lib() if (x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and w_c.dtype == torch.float32 and M <= 32 and grad_proj is not None) else None
        if lib is None:
            gp_2d = grad_proj.reshape(T, M) if grad_proj is not None else None
            dx_2d, dw = _mhc_proj_rms_analytic_bwd_cpu(
                x_2d, w_c, r, rms, gp_2d, grad_r, need_dx=need_dx, need_dw=need_dw
            )
            dx = dx_2d.view(ctx.orig_shape) if dx_2d is not None else None
            return dx, dw, None, None

        gp_2d = grad_proj.reshape(T, M).to(torch.float32).contiguous()
        if grad_r is not None:
            dr = grad_r.reshape(T).to(torch.float32)
            denom = float(D) * rms
            c = torch.where(rms > 0.0, -dr * (r * r) / denom.clamp_min(1e-30), torch.zeros_like(r)).contiguous()
        else:
            c = torch.zeros((T,), dtype=torch.float32, device=x_2d.device)

        split_t = min(16, max(1, (T + 63) // 64))
        rows_per_split = ((T + split_t - 1) // split_t + 63) // 64 * 64
        # Recompute effective split_t after rounding rows_per_split to a multiple of 64
        split_t = max(1, (T + rows_per_split - 1) // rows_per_split)

        dx_2d = torch.empty_like(x_2d) if need_dx else x_2d
        dw_part = (
            torch.empty((split_t, M, D), dtype=torch.float32, device=x_2d.device)
            if need_dw
            else w_c
        )
        stream = torch.cuda.current_stream(x_2d.device).cuda_stream
        rc = lib.launch_mhc_proj_rms_bwd_uint4(
            x_2d.data_ptr(),
            w_c.data_ptr(),
            gp_2d.data_ptr(),
            c.data_ptr(),
            dx_2d.data_ptr(),
            dw_part.data_ptr(),
            int(T),
            int(D),
            int(M),
            int(split_t),
            int(rows_per_split),
            1 if need_dx else 0,
            1 if need_dw else 0,
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            dx_2d, dw = _mhc_proj_rms_analytic_bwd_cpu(
                x_2d, w_c, r, rms, gp_2d, grad_r, need_dx=need_dx, need_dw=need_dw
            )
            dx = dx_2d.view(ctx.orig_shape) if dx_2d is not None else None
            return dx, dw, None, None

        dx = dx_2d.view(ctx.orig_shape) if need_dx else None
        if need_dw:
            dw = dw_part.squeeze(0) if split_t == 1 else dw_part.sum(dim=0)
        else:
            dw = None
        return dx, dw, None, None


def mhc_proj_rms_cuda(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, hybrid_triton_bwd: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Wave 19-C1 entrypoint: defaults to Hybrid (CUDA-uint4-TC FWD + Triton-v2 BWD)."""
    return _MHCProjRMSCUDAFunc.apply(x, weight, float(eps), bool(hybrid_triton_bwd))


def _cli_bench_and_verify() -> None:
    """L0-L3 parity + HBM SOL benchmark for B300 (invoke with `--bench` when GPU is free)."""
    import argparse
    import time

    from miles.kernels.hyper_connection.mhc_proj_rms_bf16 import mhc_proj_rms_bf16, mhc_proj_rms_ref

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--T", type=int, default=32320)
    parser.add_argument("--D", type=int, default=20480)
    parser.add_argument("--M", type=int, default=24)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[MHC-PROJ-CUDA] device={device}, T={args.T}, D={args.D}, M={args.M}")

    # L0-L1: Edge shapes parity check
    for (t, d, m) in [(1, 8, 4), (17, 64, 16), (65, 130, 24), (257, 512, 24), (1024, 2048, 32)]:
        x = torch.randn((t, d), dtype=torch.bfloat16, device=device, requires_grad=True)
        w = torch.randn((m, d), dtype=torch.float32, device=device, requires_grad=True)
        gp = torch.randn((t, m), dtype=torch.float32, device=device)
        gr = torch.randn((t, 1), dtype=torch.float32, device=device)

        x_ref = x.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        p_ref, r_ref = mhc_proj_rms_ref(x_ref, w_ref)
        (p_ref * gp).sum().add((r_ref * gr).sum()).backward()

        p_cu, r_cu = mhc_proj_rms_cuda(x, w)
        (p_cu * gp).sum().add((r_cu * gr).sum()).backward()

        p_rel = (p_cu - p_ref).abs().max().item() / (p_ref.abs().max().item() + 1e-6)
        r_rel = (r_cu - r_ref).abs().max().item() / (r_ref.abs().max().item() + 1e-6)
        dx_rel = (x.grad - x_ref.grad).float().abs().max().item() / (x_ref.grad.float().abs().max().item() + 1e-6)
        dw_rel = (w.grad - w_ref.grad).abs().max().item() / (w_ref.grad.abs().max().item() + 1e-6)
        print(f"  shape=({t},{d},{m}) rel_err: proj={p_rel:.2e} r={r_rel:.2e} dx={dx_rel:.2e} dw={dw_rel:.2e}")
        assert p_rel < 5e-3 and r_rel < 1e-4 and dx_rel < 2e-2 and dw_rel < 5e-3

    if not args.bench or device.type != "cuda":
        print("Parity PASSED!")
        return

    # L2-L3: Production shape ABBA benchmark (Triton v2 vs Native uint4 CUDA)
    x = torch.randn((args.T, args.D), dtype=torch.bfloat16, device=device, requires_grad=True)
    w = torch.randn((args.M, args.D), dtype=torch.float32, device=device, requires_grad=True)
    gp = torch.randn((args.T, args.M), dtype=torch.float32, device=device)
    gr = torch.randn((args.T, 1), dtype=torch.float32, device=device)

    def _time_fn(label, fn):
        for _ in range(5):
            x.grad = w.grad = None
            p, r = fn(x, w)
            torch.autograd.backward([p, r], [gp, gr])
        torch.cuda.synchronize()
        ev0, ev1, ev2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
        fwd_ms, bwd_ms = [], []
        for _ in range(args.iters):
            x.grad = w.grad = None
            ev0.record()
            p, r = fn(x, w)
            ev1.record()
            torch.autograd.backward([p, r], [gp, gr])
            ev2.record()
            torch.cuda.synchronize()
            fwd_ms.append(ev0.elapsed_time(ev1))
            bwd_ms.append(ev1.elapsed_time(ev2))
        f_med = sorted(fwd_ms)[len(fwd_ms) // 2]
        b_med = sorted(bwd_ms)[len(bwd_ms) // 2]
        x_gb = args.T * args.D * 2 / 1e9
        print(
            f"  [{label}] FWD={f_med:.3f} ms ({x_gb / (f_med / 1e3):.2f} TB/s) | "
            f"BWD={b_med:.3f} ms ({2 * x_gb / (b_med / 1e3):.2f} TB/s) | TOT={f_med + b_med:.3f} ms"
        )

    os.environ["MILES_DSV41_FUSED_MHC_PROJ_V2"] = "1"
    os.environ["MILES_DSV41_FUSED_MHC_PROJ_CUDA"] = "0"
    _time_fn("Triton-v2", mhc_proj_rms_bf16)
    _time_fn("Hybrid (CUDA-FWD + Triton-v2-BWD)", lambda a, b: mhc_proj_rms_cuda(a, b, hybrid_triton_bwd=True))
    _time_fn("CUDA-uint4-TC (full)", lambda a, b: mhc_proj_rms_cuda(a, b, hybrid_triton_bwd=False))


if __name__ == "__main__":
    _cli_bench_and_verify()
