"""P1B: Optimized Hyper-Connection Fused V2 kernels (MILES_HC_FUSED_V2=1).

Builds on `_HCMixInjectFused` (`--qwen38-hc-fused`) with 5 zero-precision-loss reductions:
1. Forward saves `h_post` ([T, 4], ~64 KB) and `a` ([T, R=320], ~5 MB):
   - Eliminates `a = _linear(mm_in, w_down)` TF32 GEMM from backward completely.
   - Eliminates `winj` ([4, 10240]) reload & `u = normed @ winj^T` recomputation from backward:
     `du = dh_post * h_post * (1.0 - 0.5 * h_post) / n` (2 us).
2. Fuses backward `_fused_norm_inject` + `_fused_mix_bwd` into a single `BLOCK_T`-amortized
   `_fused_norm_and_mix_bwd_kernel[(cdiv(T, bt), n)]` that reads `x2d`, `weight` (once per bt tokens),
   `rstd`, `z2`, `dmixed` ONCE and writes both `mm_in` and `dz2`.
3. Merges `dw_down = dz1^T @ mm_in` and `dw_inject = du^T @ mm_in` into ONE GEMM reading `mm_in` once.
4. Merges `p = dz1 @ w_down` and `du @ w_inject` into ONE GEMM, eliminating `winj` & `du` from `_fused_norm_bwd`.
5. Amortizes weight loads across `BLOCK_T` tokens in forward `_fused_norm_inject_v2` & `_fused_gate_mean_v2`,
   and fixes `_combine_fwd_v2` to read `y[t]` once across all N streams instead of N times.
"""

import torch
import triton
import triton.language as tl

from miles.kernels.hyper_connection.hc import (
    _FUSED_NUM_WARPS,
    _FUSED_SMALL_BLOCK,
    _bwd_block_t,
    _fused_norm_bwd_kernel,
    _fused_norm_inject_kernel,
    _fused_silu_bwd_kernel,
    _fused_silu_kernel,
    _linear,
    _mm,
    _small_grid,
    _tf32_scope,
)
from miles.kernels.norm.grouped_rmsnorm import block_c


@triton.jit(do_not_specialize=["T"])
def _combine_fwd_v2_kernel(
    res_ptr,    # bf16 [T, n*C]
    y_ptr,      # bf16 [T, C]
    hpost_ptr,  # fp32 [T, n]
    out_ptr,    # res dtype [T, n*C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Reads y[t] ONCE and updates all N residual streams."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    y = tl.load(y_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        r = tl.load(res_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(hpost_ptr + t * N + c)
        tl.store(out_ptr + base + offs, (r + a * y).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _fused_norm_inject_v2_kernel(
    x_ptr,      # x dtype [T, n*C]
    w_ptr,      # norm weight [n*C]
    winj_ptr,   # inject weight [n, n*C] (HAS_INJECT)
    mm_ptr,     # out [T, n*C]
    rstd_ptr,   # out fp32 [T, n]
    upart_ptr,  # out fp32 [T, n, n] (HAS_INJECT): partial dot per stream c
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    ROUND_BF16: tl.constexpr,
):
    """Amortizes w_c and wj_c loads across BLOCK_T tokens per CTA."""
    tb = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_INJECT:
        js = tl.arange(0, BLOCK_N)
        jmask = js < N
        wj = tl.load(
            winj_ptr + js[:, None] * (N * C) + c * C + offs[None, :],
            mask=jmask[:, None] & mask[None, :],
            other=0.0,
        )
        if ROUND_BF16:
            wj = wj.to(tl.bfloat16)
    for i in range(BLOCK_T):
        t = tb * BLOCK_T + i
        if t < T:
            base = t * (N * C) + c * C
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            var = tl.sum(x * x, axis=0) / C
            rstd = 1.0 / tl.sqrt(var + EPS)
            tl.store(rstd_ptr + t * N + c, rstd)
            normed = x * rstd * (1.0 + w)
            tl.store(mm_ptr + base + offs, normed.to(mm_ptr.dtype.element_ty), mask=mask)
            if HAS_INJECT:
                nrm_j = normed.to(tl.bfloat16).to(tl.float32) if ROUND_BF16 else normed
                u_c = tl.sum(wj.to(tl.float32) * nrm_j[None, :], axis=1)
                tl.store(upart_ptr + (t * N + c) * N + js, u_c, mask=jmask)


@triton.jit(do_not_specialize=["T"])
def _fused_norm_and_mix_bwd_kernel(
    z2_ptr,     # fp32 [T, n*C]
    x_ptr,      # bf16 [T, n*C]
    w_ptr,      # [n*C]
    rstd_ptr,   # fp32 [T, n]
    dmixed_ptr, # [T, C]
    mm_ptr,     # out [T, n*C]: normed (for dw_down/dw_inject)
    dz2_ptr,    # out [T, n*C]: d of up projection
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Single-pass backward norm recompute + mix_bwd (amortizes w_c across BLOCK_T tokens, zero winj read)."""
    tb = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    for i in range(BLOCK_T):
        t = tb * BLOCK_T + i
        if t < T:
            base = t * (N * C) + c * C
            x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + t * N + c)
            normed = x * rstd * (1.0 + w)
            tl.store(mm_ptr + base + offs, normed.to(mm_ptr.dtype.element_ty), mask=mask)
            dm = tl.load(dmixed_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32) / N
            g = tl.sigmoid(tl.load(z2_ptr + base + offs, mask=mask, other=0.0))
            dz2 = (dm * normed) * g * (1.0 - g)
            tl.store(dz2_ptr + base + offs, dz2.to(dz2_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _fused_gate_mean_v2_kernel(
    z2_ptr,     # fp32 [T, n*C]
    x_ptr,      # bf16 [T, n*C]
    w_ptr,      # [n*C]
    rstd_ptr,   # fp32 [T, n]
    out_ptr,    # x dtype [T, C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + t * N + c)
        w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
        normed = x * rstd * (1.0 + w)
        g = tl.sigmoid(tl.load(z2_ptr + base + offs, mask=mask, other=0.0))
        acc += g * normed
    acc = acc / N
    tl.store(out_ptr + t * C + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)



@triton.jit(do_not_specialize=["T"])
def _fused_silu_and_hpost_kernel(
    au_ptr,      # fp32 [T, K_stride]
    a_ptr,       # fp32 [T, R]
    s1_ptr,      # mm_dtype [T, R]
    hpost_ptr,   # fp32 [T, N]
    T,
    R: tl.constexpr,
    N: tl.constexpr,
    K_STRIDE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs_r = tl.arange(0, BLOCK_R)
    mask_r = offs_r < R
    a = tl.load(au_ptr + t * K_STRIDE + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    tl.store(a_ptr + t * R + offs_r, a, mask=mask_r)
    z1 = a / N
    s1 = z1 * tl.sigmoid(z1)
    tl.store(s1_ptr + t * R + offs_r, s1.to(s1_ptr.dtype.element_ty), mask=mask_r)

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    u = tl.load(au_ptr + t * K_STRIDE + R + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    hp = 2.0 * tl.sigmoid(u / N)
    tl.store(hpost_ptr + t * N + offs_n, hp, mask=mask_n)


@triton.jit(do_not_specialize=["T"])
def _fused_silu_bwd_and_du_kernel(
    ds1_ptr,     # fp32 [T, R]
    a_ptr,       # fp32 [T, R]
    dhpost_ptr,  # fp32 [T, N]
    hpost_ptr,   # fp32 [T, N]
    out_ptr,     # mm_dtype [T, K_OUT] (zero-padded for cols >= R + N)
    T,
    R: tl.constexpr,
    N: tl.constexpr,
    K_OUT: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_K)
    mask_k = offs < K_OUT
    is_r = offs < R
    is_n = (offs >= R) & (offs < R + N)

    a = tl.load(a_ptr + t * R + offs, mask=is_r, other=0.0).to(tl.float32)
    ds1 = tl.load(ds1_ptr + t * R + offs, mask=is_r, other=0.0).to(tl.float32)
    z1 = a / N
    sig = tl.sigmoid(z1)
    dz1 = ds1 * sig * (1.0 + z1 * (1.0 - sig)) / N

    n_idx = offs - R
    hp = tl.load(hpost_ptr + t * N + n_idx, mask=is_n, other=0.0).to(tl.float32)
    dhp = tl.load(dhpost_ptr + t * N + n_idx, mask=is_n, other=0.0).to(tl.float32)
    du = (dhp * hp * (1.0 - 0.5 * hp)) / N

    val = tl.where(is_r, dz1, tl.where(is_n, du, 0.0))
    tl.store(out_ptr + t * K_OUT + offs, val.to(out_ptr.dtype.element_ty), mask=mask_k)


def _build_hc_w_both_bf16(w_down: torch.Tensor, w_inject: torch.Tensor) -> torch.Tensor:
    """Stateless [K_pad, W] bf16 cat([w_down, w_inject, zeros]) padded to multiple of 16 for sm_103a TensorCore."""
    R, W = w_down.shape
    N = w_inject.shape[0]
    K = R + N
    K_pad = ((K + 15) // 16) * 16
    w_both = torch.zeros(K_pad, W, dtype=torch.bfloat16, device=w_down.device)
    w_both[:R].copy_(w_down)
    w_both[R:K].copy_(w_inject)
    return w_both


class _HCMixInjectFusedV2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d, weight, w_down, w_up, w_inject, n, eps, precision="fp32", res_slot=None, save_z2=False):
        T, W = x2d.shape
        C = W // n
        R = w_down.shape[0]
        dev = x2d.device
        bf16 = precision == "bf16"
        mm_dtype = torch.bfloat16 if bf16 else torch.float32
        has_inject = w_inject is not None
        weight = weight.contiguous()
        if has_inject:
            w_inject = w_inject.contiguous()

        mm_in = torch.empty(T, W, dtype=mm_dtype, device=dev)
        rstd = torch.empty(T, n, dtype=torch.float32, device=dev)
        h_post = torch.empty(T, n, dtype=torch.float32, device=dev) if has_inject else None
        from miles.kernels.hyper_connection import hc_fused_cuda as _hc_cu
        use_cu = _hc_cu.can_use_n4_c2560(x2d, n, C, bf16) and weight.dtype == torch.bfloat16 and (not has_inject or w_inject.dtype == torch.bfloat16)

        # Fuse u = mm_in @ w_inject^T into the w_down GEMM when use_cu (eliminates w_inject L2 traffic from norm!)
        fuse_inject_gemm = has_inject and use_cu and T > 0

        if T > 0:
            if use_cu:
                _hc_cu.norm_inject_fwd(
                    x2d, weight, w_inject, mm_in, rstd, h_post, T, eps,
                    has_inject and not fuse_inject_gemm,
                )
            else:
                _fused_norm_inject_kernel[(T,)](
                    x2d, weight, w_inject if has_inject else weight, mm_in, rstd, h_post if has_inject else rstd, T,
                    N=n, C=C, EPS=eps, BLOCK_C=block_c(C), BLOCK_N=triton.next_power_of_2(n),
                    HAS_INJECT=has_inject, ROUND_BF16=bf16, LOAD_RSTD=False, num_warps=_FUSED_NUM_WARPS,
                )
        if h_post is None:
            h_post = x2d.new_empty(0, dtype=torch.float32)

        save_z2 = bool(save_z2) and (0 < T <= 65536)

        with _tf32_scope(precision):
            if fuse_inject_gemm:
                if bf16:
                    w_both_fwd = _build_hc_w_both_bf16(w_down, w_inject)
                    a_u = _linear(mm_in, w_both_fwd, precision)
                    del w_both_fwd
                else:
                    w_both_f32 = torch.cat([w_down, w_inject], dim=0).float()
                    a_u = torch.nn.functional.linear(mm_in, w_both_f32)
                    del w_both_f32
                if not save_z2:
                    del mm_in
                a = torch.empty(T, R, dtype=torch.float32, device=dev)
                s1 = torch.empty(T, R, dtype=mm_dtype, device=dev)
                _fused_silu_and_hpost_kernel[(T,)](
                    a_u, a, s1, h_post, T,
                    R=R, N=n, K_STRIDE=a_u.shape[1],
                    BLOCK_R=triton.next_power_of_2(R),
                    BLOCK_N=triton.next_power_of_2(n),
                    num_warps=4,
                )
                del a_u
            else:
                a = _linear(mm_in, w_down, precision)
                if not save_z2:
                    del mm_in
                s1 = torch.empty(a.shape, dtype=mm_dtype, device=dev)
                if a.numel() > 0:
                    _fused_silu_kernel[_small_grid(a.numel())](a, s1, a.numel(), N=n, BLOCK=_FUSED_SMALL_BLOCK)
            z2 = _linear(s1, w_up, precision)

        mixed = torch.empty(T, C, dtype=x2d.dtype, device=dev)
        if T > 0:
            if use_cu:
                _hc_cu.gate_mean_fwd(z2, x2d, weight, rstd, mixed, T)
            else:
                _fused_gate_mean_v2_kernel[(T,)](
                    z2, x2d, weight, rstd, mixed, T, N=n, C=C, BLOCK_C=block_c(C), num_warps=_FUSED_NUM_WARPS,
                )
        if save_z2:
            ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, h_post, a, mm_in, s1, z2)
            ctx.saved_z2 = True
        else:
            del s1
            ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, h_post, a)
            ctx.saved_z2 = False
        ctx.n, ctx.eps, ctx.precision = n, eps, precision
        ctx.res_slot = res_slot
        return mixed, h_post

    @staticmethod
    def backward(ctx, dmixed, dh_post):
        if getattr(ctx, "saved_z2", False):
            x2d, weight, w_down, w_up, w_inject, rstd, h_post, a, mm_in, s1, z2 = ctx.saved_tensors
            saved_z2 = True
        else:
            x2d, weight, w_down, w_up, w_inject, rstd, h_post, a = ctx.saved_tensors
            saved_z2 = False
        n, eps, precision = ctx.n, ctx.eps, ctx.precision
        T, W = x2d.shape
        C = W // n
        R = w_down.shape[0]
        dev = x2d.device
        bf16 = precision == "bf16"
        mm_dtype = torch.bfloat16 if bf16 else torch.float32
        has_inject = w_inject is not None and dh_post is not None and dh_post.numel() > 0
        bn = triton.next_power_of_2(n)
        bt = _bwd_block_t(T, n)
        dmixed = dmixed.contiguous()

        from miles.kernels.hyper_connection import hc_fused_cuda as _hc_cu
        use_cu = _hc_cu.can_use_n4_c2560(x2d, n, C, bf16) and weight.dtype == torch.bfloat16 and dmixed.dtype == torch.bfloat16

        with _tf32_scope(precision):
            if saved_z2:
                w_up_f32 = None if bf16 else w_up.float()
                if T > 0 and use_cu:
                    dz2 = torch.empty(T, W, dtype=mm_dtype, device=dev)
                    _hc_cu.mix_bwd_only(z2, mm_in, dmixed, dz2, T)
                elif T > 0:
                    g = torch.sigmoid(z2)
                    dz2 = (((dmixed.float() / n).repeat(1, n) * mm_in) * g * (1.0 - g)).to(mm_dtype)
                else:
                    dz2 = torch.empty(0, W, dtype=mm_dtype, device=dev)
            else:
                s1 = torch.empty(a.shape, dtype=mm_dtype, device=dev)
                if a.numel() > 0:
                    _fused_silu_kernel[_small_grid(a.numel())](a, s1, a.numel(), N=n, BLOCK=_FUSED_SMALL_BLOCK)
                if bf16:
                    z2 = _linear(s1, w_up, precision)
                else:
                    w_up_f32 = w_up.float()
                    z2 = torch.nn.functional.linear(s1, w_up_f32)

                mm_in = torch.empty(T, W, dtype=mm_dtype, device=dev)
                dz2 = torch.empty(T, W, dtype=mm_dtype, device=dev)
                if T > 0:
                    if use_cu:
                        _hc_cu.norm_and_mix_bwd(z2, x2d, weight, rstd, dmixed, mm_in, dz2, T)
                    else:
                        _fused_norm_and_mix_bwd_kernel[(triton.cdiv(T, bt), n)](
                            z2, x2d, weight, rstd, dmixed, mm_in, dz2, T,
                            N=n, C=C, BLOCK_C=block_c(C), BLOCK_T=bt, num_warps=_FUSED_NUM_WARPS,
                        )

            dw_up = _mm(dz2.t(), s1, precision)
            ds1 = _mm(dz2, w_up, precision) if bf16 else (dz2 @ w_up_f32)
            if not bf16:
                del w_up_f32
            del dz2, s1

            if has_inject:
                K = R + n
                K_out = ((K + 15) // 16) * 16 if bf16 else K
                dz1_du = torch.empty(T, K_out, dtype=mm_dtype, device=dev)
                if T > 0:
                    _fused_silu_bwd_and_du_kernel[(T,)](
                        ds1, a, dh_post.contiguous(), h_post, dz1_du, T,
                        R=R, N=n, K_OUT=K_out, BLOCK_K=triton.next_power_of_2(K_out),
                        num_warps=4,
                    )
                del ds1
                dw_both = _mm(dz1_du.t(), mm_in, precision)
                dw_down = dw_both[:R]
                dw_inject = dw_both[R:K].to(w_inject.dtype)
                if bf16:
                    w_both = _build_hc_w_both_bf16(w_down, w_inject)
                    p = _mm(dz1_du, w_both, precision)
                    del dz1_du, dw_both, w_both
                else:
                    w_both = torch.cat([w_down, w_inject], dim=0)
                    p = _mm(dz1_du, w_both, precision)
                    del dz1_du, dw_both, w_both
            else:
                dz1 = torch.empty(a.shape, dtype=mm_dtype, device=dev)
                if a.numel() > 0:
                    _fused_silu_bwd_kernel[_small_grid(a.numel())](ds1, a, dz1, a.numel(), N=n, BLOCK=_FUSED_SMALL_BLOCK)
                del ds1
                dw_down = _mm(dz1.t(), mm_in, precision)
                p = _mm(dz1, w_down, precision)
                dw_inject = None
                del dz1
        del mm_in

        dx = torch.empty_like(x2d)
        use_cu_v2 = use_cu and __import__("os").environ.get("MILES_HC_NORM_BWD_V2", "1") == "1"
        bt_eff = _hc_cu.norm_bwd_v2_block_t(T) if (use_cu_v2 and T > 0) else bt
        dw_part = torch.empty(triton.cdiv(T, bt_eff), W, dtype=torch.float32, device=dev)
        dout_res = None
        if ctx.res_slot is not None:
            dout_res = ctx.res_slot.get("dout")
            ctx.res_slot["dout"] = None
        can_fuse_res = (
            dout_res is not None
            and use_cu_v2
            and dout_res.is_cuda
            and dout_res.dtype == torch.bfloat16
            and dout_res.shape == x2d.shape
            and dout_res.is_contiguous()
        )
        if T > 0:
            if use_cu:
                _hc_cu.norm_bwd(
                    z2, p, x2d, weight, rstd, dmixed, dx, dw_part, T, bt_eff,
                    use_v2=use_cu_v2, dout_res=(dout_res if can_fuse_res else None),
                )
            else:
                _fused_norm_bwd_kernel[(triton.cdiv(T, bt), n)](
                    z2, p, x2d, weight, rstd, dmixed, weight, rstd,
                    dx, dw_part, T, N=n, C=C, BLOCK_C=block_c(C), BLOCK_N=bn, BLOCK_T=bt,
                    HAS_INJECT=False, ROUND_BF16=bf16, num_warps=_FUSED_NUM_WARPS,
                )
        if dout_res is not None and not can_fuse_res:
            dx = dx + dout_res
        dweight = dw_part.sum(dim=0).to(weight.dtype)
        return (
            dx,
            dweight,
            dw_down.to(w_down.dtype),
            dw_up.to(w_up.dtype),
            dw_inject,
            None,
            None,
            None,
            None,
            None,
        )
