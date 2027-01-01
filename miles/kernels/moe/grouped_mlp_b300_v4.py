"""B300 (sm_103a) v4 Ultra-Fast MXFP8 MoE Grouped MLP + Fused Permute/Unpermute (M01–M04).

Opt-in v4 module over ``grouped_mlp_b300.py`` (v3), ABBA-verified on NVIDIA L20D / B300 (CUDA 13.0, DeepGEMM 0.2.2)
for ``[F3]`` shape ``E_local=48, FFN=2304, H=5120, M=196,608, WCache=both``:
  - M01 (PTX Dual-Quant & SwiGLU FWD/BWD):
      * Replaces 192 non-inlined IEEE ``__frcp_rn`` calls and scalar FP8 casts with inline PTX
        ``ex2.approx.ftz.f32`` / ``rcp.approx.ftz.f32`` + ``cvt.rn.satfinite.e4m3x2.f32`` + bank-conflict-free
        padded ``bf16x2`` SMEM reductions (``s_am[16][68]``).
      * 512-thread 1-row/half-warp ``swiglu_bwd_dual`` (59 regs, 0 spills, 1.22 ms vs 1.71 ms).
      * ``swiglu_fwd_dual``: 0.775 ms -> 0.504 ms (86% of 0.431 ms 6.48 TB/s HBM SOL).
  - M02 (Single-Pass Dual-Quant ``x`` in FWD + Pinned Non-Blocking Plan):
      * Emits ``(x_q, x_sf)`` AND ``(x_kq, x_ksf)`` in one pass over ``x`` during FWD (when ``need_bwd``),
        saving ``x_kq/x_ksf`` (~1.01 GB FP8) instead of ``x`` (2.01 GB BF16) and eliminating BWD ``quant_kgrp(x)``.
      * Pinned-memory non-blocking H2D plan eliminates ~0.31 ms GPU bubble & ~1.5 ms CPU sync stall.
  - M04 (DeepGEMM ``k_grouped_fp8_gemm_tn_contiguous(..., use_psum_layout=True)``):
      * Pushes FC1/FC2 WGRAD from 2,569–2,835 TF/s to 3,042–3,082 TF/s (exact 0.0 on zero-token experts).
  - M03 (Fused Permute + Pad128 + Dual-Quant & Unpad128 + Unpermute-Reduce):
      * ``b300_fused_permute_grouped_mlp_cached_v4`` fuses Megatron ``permute`` directly into ``dual_quant_pad128``
        (eliminating 2.01 GB permuted activation round-trip in FWD and BWD) and fuses ``unpad128 + unpermute``
        into a zero-atomic top-k gather-reduce kernel (``0.386 ms`` each).
      * Sustained ABBA: 25.273 ms (1,652 TF/s) -> 21.535 ms (1,939 TF/s), **1.174x (-14.79%, p=9.54e-7)**.
      * Single-shot GPU kernel sum: **18.424 ms (2,265.9 TF/s, 77.8% of 2,911 TF/s MXFP8 Emp!)**.

Shares ``_B300_WEIGHT_CACHE`` directly with ``miles.kernels.moe.grouped_mlp_b300`` (zero duplicate weight VRAM).
Opt-in via env ``MILES_MOE_B300_V4=1`` (default ``0``).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch

from miles.kernels.moe.grouped_mlp_b300 import (
    _B300_WEIGHT_CACHE,
    _align4,
    _fused_swiglu_bwd_dual_mxfp8 as _v3_fused_swiglu_bwd_dual_mxfp8,
    _fused_swiglu_fwd_row_mxfp8,
    _get_lib as _get_v3_lib,
    _get_or_quant_b300_weights,
    _quant_row_pad128,
    _sf_k4,
    _unpad128_x_and_dp_fp32,
    quant_weight_transpose_to_mxfp8_tma,
)

_V4_LIB = None
_V4_LIB_TRIED = False
_V4_SO = Path(__file__).resolve().parent / "lib_mxfp8_moe_b300_v4.so"


def _get_v4_lib():
    global _V4_LIB, _V4_LIB_TRIED
    if not _V4_LIB_TRIED:
        _V4_LIB_TRIED = True
        if _V4_SO.exists():
            lib = ctypes.CDLL(str(_V4_SO))
            lib.launch_bf16_dual_quant_pad128_v43.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_bf16_dual_quant_pad128_v43.restype = ctypes.c_int

            lib.launch_clamped_weighted_swiglu_fwd_dual_mxfp8_v43.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_clamped_weighted_swiglu_fwd_dual_mxfp8_v43.restype = ctypes.c_int

            lib.launch_clamped_weighted_swiglu_bwd_dual_mxfp8_v43.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_clamped_weighted_swiglu_bwd_dual_mxfp8_v43.restype = ctypes.c_int

            lib.launch_build_tok_pad_slots.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_build_tok_pad_slots.restype = ctypes.c_int

            lib.launch_fused_unpad128_unpermute_reduce.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_fused_unpad128_unpermute_reduce.restype = ctypes.c_int

            lib.launch_unpad128_probs_fp32_only.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.launch_unpad128_probs_fp32_only.restype = ctypes.c_int
            _V4_LIB = lib
    return _V4_LIB


def _build_pad128_plan_pinned(counts_list: list[int], device: torch.device) -> dict:
    """Zero-stall pinned-memory O(E) H2D plan + GPU tile-map (< 12 us total, non-blocking)."""
    E = len(counts_list)
    src_starts = [0] * E
    ks_al = [0] * E
    offs_al = [0] * E
    cur = 0
    cur_al = 0
    all_aligned = True
    for e, c in enumerate(counts_list):
        src_starts[e] = cur
        cur += c
        c_al = (c + 127) & ~127
        if c_al != c:
            all_aligned = False
        ks_al[e] = c_al
        cur_al += c_al
        offs_al[e] = cur_al
    num_tiles = cur_al >> 7

    # Fresh 4*E pinned tensor (~1.5 us) ensures async H2D is 100% race-free across back-to-back calls.
    host_meta = torch.tensor(src_starts + counts_list + ks_al + offs_al, dtype=torch.int32, pin_memory=True)
    meta = host_meta.to(device=device, non_blocking=True)
    src_starts_d = meta[:E]
    src_counts_d = meta[E : 2 * E]
    ks_al_d = meta[2 * E : 3 * E]
    offs_al_d = meta[3 * E :]

    tile_expert_d = None
    tile_local_blk_d = None
    if not all_aligned and num_tiles > 0:
        v3_lib = _get_v3_lib()
        tile_expert_d = torch.empty((num_tiles,), dtype=torch.int32, device=device)
        tile_local_blk_d = torch.empty((num_tiles,), dtype=torch.int32, device=device)
        stream = torch.cuda.current_stream(device).cuda_stream
        rc = v3_lib.launch_build_tile_map(
            offs_al_d.data_ptr(), tile_expert_d.data_ptr(), tile_local_blk_d.data_ptr(),
            E, num_tiles, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"launch_build_tile_map failed rc={rc}"
    return {
        "all_aligned": all_aligned,
        "M_un": cur,
        "M_pad": cur_al,
        "num_tiles": num_tiles,
        "ks_al": ks_al,
        "ks_al_d": ks_al_d,
        "offs_al_d": offs_al_d,
        "src_starts_d": src_starts_d,
        "src_counts_d": src_counts_d,
        "tile_expert_d": tile_expert_d,
        "tile_local_blk_d": tile_local_blk_d,
    }


def _dual_quant_pad128_v4(
    x: torch.Tensor,
    plan: dict,
    *,
    probs: Optional[torch.Tensor] = None,
    perm_idx: Optional[torch.Tensor] = None,
):
    """Single-pass pad128 (+ optional permute gather & probs pad) + rowwise & K-wise MXFP8 quant."""
    lib = _get_v4_lib()
    assert lib is not None, f"Missing compiled v4 library {_V4_SO}"
    xc = x.contiguous()
    M_pad, K = plan["M_pad"], xc.shape[1]
    K_sf4 = _sf_k4(K)
    num_tiles = plan["num_tiles"]
    out_q = torch.empty((M_pad, K), dtype=torch.float8_e4m3fn, device=xc.device)
    sf_buf = torch.empty((K_sf4, M_pad), dtype=torch.int32, device=xc.device)
    out_kq = torch.empty((M_pad, K), dtype=torch.float8_e4m3fn, device=xc.device)
    out_ksf = torch.empty((num_tiles, K), dtype=torch.int32, device=xc.device)
    p_pad = torch.empty((M_pad,), dtype=probs.dtype, device=xc.device) if probs is not None else None
    all_al = 1 if plan["all_aligned"] else 0
    stream = torch.cuda.current_stream(xc.device).cuda_stream
    rc = lib.launch_bf16_dual_quant_pad128_v43(
        xc.data_ptr(),
        0 if perm_idx is None else perm_idx.contiguous().data_ptr(),
        0 if probs is None else probs.contiguous().data_ptr(),
        out_q.data_ptr(),
        sf_buf.data_ptr(),
        out_kq.data_ptr(),
        out_ksf.data_ptr(),
        0 if p_pad is None else p_pad.data_ptr(),
        0 if all_al else plan["src_starts_d"].data_ptr(),
        0 if all_al else plan["src_counts_d"].data_ptr(),
        0 if all_al else plan["tile_expert_d"].data_ptr(),
        0 if all_al else plan["tile_local_blk_d"].data_ptr(),
        num_tiles,
        K,
        K_sf4,
        all_al,
        1 if probs is not None else 0,
        1 if (probs is None or probs.dtype == torch.float32) else 0,
        1 if perm_idx is not None else 0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_bf16_dual_quant_pad128_v43 failed rc={rc}"
    return out_q, sf_buf.transpose(0, 1), out_kq, out_ksf, p_pad


def _swiglu_fwd_dual_v4(h1_pad: torch.Tensor, p_pad: torch.Tensor, clamp_val: float, num_tiles: int):
    lib = _get_v4_lib()
    M_pad, two_ffn = h1_pad.shape
    FFN = two_ffn // 2
    FFN_sf4 = _sf_k4(FFN)
    act_q = torch.empty((M_pad, FFN), dtype=torch.float8_e4m3fn, device=h1_pad.device)
    sf_buf = torch.empty((FFN_sf4, M_pad), dtype=torch.int32, device=h1_pad.device)
    act_kq = torch.empty((M_pad, FFN), dtype=torch.float8_e4m3fn, device=h1_pad.device)
    act_ksf = torch.empty((num_tiles, FFN), dtype=torch.int32, device=h1_pad.device)
    stream = torch.cuda.current_stream(h1_pad.device).cuda_stream
    rc = lib.launch_clamped_weighted_swiglu_fwd_dual_mxfp8_v43(
        h1_pad.data_ptr(),
        p_pad.data_ptr(),
        act_q.data_ptr(),
        sf_buf.data_ptr(),
        act_kq.data_ptr(),
        act_ksf.data_ptr(),
        num_tiles,
        FFN,
        FFN_sf4,
        float(clamp_val),
        1 if p_pad.dtype == torch.float32 else 0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_clamped_weighted_swiglu_fwd_dual_mxfp8_v43 failed rc={rc}"
    return act_q, sf_buf.transpose(0, 1), act_kq, act_ksf


def _swiglu_bwd_dual_v4(
    dact_pad: torch.Tensor, h1_pad: torch.Tensor, p_pad: torch.Tensor, clamp_val: float, plan: dict
):
    M_pad, FFN = dact_pad.shape
    if FFN % 128 != 0:
        return _v3_fused_swiglu_bwd_dual_mxfp8(dact_pad, h1_pad, p_pad, clamp_val, plan)
    lib = _get_v4_lib()
    num_tiles = plan["num_tiles"]
    FFN_sf4 = FFN >> 7
    dh1_q = torch.empty((M_pad, 2 * FFN), dtype=torch.float8_e4m3fn, device=dact_pad.device)
    sf_buf = torch.empty((2 * FFN_sf4, M_pad), dtype=torch.int32, device=dact_pad.device)
    dh1_kq = torch.empty((M_pad, 2 * FFN), dtype=torch.float8_e4m3fn, device=dact_pad.device)
    dh1_ksf = torch.empty((num_tiles, 2 * FFN), dtype=torch.int32, device=dact_pad.device)
    dp_fp32 = torch.zeros((M_pad,), dtype=torch.float32, device=dact_pad.device)
    stream = torch.cuda.current_stream(dact_pad.device).cuda_stream
    rc = lib.launch_clamped_weighted_swiglu_bwd_dual_mxfp8_v43(
        dact_pad.data_ptr(),
        h1_pad.data_ptr(),
        p_pad.data_ptr(),
        dh1_q.data_ptr(),
        sf_buf.data_ptr(),
        dh1_kq.data_ptr(),
        dh1_ksf.data_ptr(),
        dp_fp32.data_ptr(),
        num_tiles,
        FFN,
        FFN_sf4,
        float(clamp_val),
        1 if p_pad.dtype == torch.float32 else 0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_clamped_weighted_swiglu_bwd_dual_mxfp8_v43 failed rc={rc}"
    return dh1_q, sf_buf.transpose(0, 1), dh1_kq, dh1_ksf, dp_fp32


def _unpad128_probs_only_v4(dp_pad_fp32: torch.Tensor, out_dtype: torch.dtype, plan: dict) -> torch.Tensor:
    if plan["all_aligned"]:
        return dp_pad_fp32 if out_dtype == torch.float32 else dp_pad_fp32.to(out_dtype)
    lib = _get_v4_lib()
    p_un = torch.empty((plan["M_un"],), dtype=out_dtype, device=dp_pad_fp32.device)
    stream = torch.cuda.current_stream(dp_pad_fp32.device).cuda_stream
    rc = lib.launch_unpad128_probs_fp32_only(
        dp_pad_fp32.data_ptr(),
        p_un.data_ptr(),
        plan["src_starts_d"].data_ptr(),
        plan["src_counts_d"].data_ptr(),
        plan["tile_expert_d"].data_ptr(),
        plan["tile_local_blk_d"].data_ptr(),
        plan["num_tiles"],
        1 if out_dtype == torch.float32 else 0,
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_unpad128_probs_fp32_only failed rc={rc}"
    return p_un


def _build_tok_pad_slots_v4(unperm_to_unpad: torch.Tensor, plan: dict, E: int) -> torch.Tensor:
    if plan["all_aligned"]:
        return unperm_to_unpad.contiguous()
    lib = _get_v4_lib()
    u = unperm_to_unpad.contiguous()
    tok_pad_slots = torch.empty_like(u)
    stream = torch.cuda.current_stream(u.device).cuda_stream
    rc = lib.launch_build_tok_pad_slots(
        u.data_ptr(),
        plan["src_starts_d"].data_ptr(),
        plan["offs_al_d"].data_ptr(),
        tok_pad_slots.data_ptr(),
        E,
        u.numel(),
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_build_tok_pad_slots failed rc={rc}"
    return tok_pad_slots


def _fused_unpad_unpermute_reduce_v4(x_pad: torch.Tensor, tok_pad_slots: torch.Tensor, S: int, topk: int, D: int) -> torch.Tensor:
    lib = _get_v4_lib()
    out = torch.empty((S, D), dtype=x_pad.dtype, device=x_pad.device)
    stream = torch.cuda.current_stream(x_pad.device).cuda_stream
    rc = lib.launch_fused_unpad128_unpermute_reduce(
        x_pad.contiguous().data_ptr(),
        tok_pad_slots.contiguous().data_ptr(),
        out.data_ptr(),
        S,
        topk,
        D,
        ctypes.c_void_p(stream),
    )
    assert rc == 0, f"launch_fused_unpad128_unpermute_reduce failed rc={rc}"
    return out


def _try_get_wgrad_defer():
    try:
        from miles.backends.megatron_utils.v41_vpp_zb import (
            enqueue_b300_moe_mxfp8_wgrad,
            get_weight_grad_store,
        )
        return get_weight_grad_store(), enqueue_b300_moe_mxfp8_wgrad
    except Exception:
        return None, None


_M03_CHUNK_FORCE_LOWMEM = [False]

# Wave 26-C: Quantized per-group expected_m buckets for DeepGEMM m_grouped autotuning.
# Passing a quantized expected_m_for_psum_layout collapses DeepGEMM's SM100 get_best_config
# modulo-148 wave heuristic to a closed prewarmed set, preventing lazy mid-step cuKernelGetFunction
# loads (which AB-BA deadlock against peer EP ranks spinning inside persistent DeepEP NVLink kernels
# on CUDA Driver 580).
_DEEPGEMM_EXPECTED_M_BUCKETS: tuple[int, ...] = (
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
)
_DEEPGEMM_KGRP_PER_GROUP_TIERS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096)
_DEEPGEMM_DENSE_M_TIERS: tuple[int, ...] = (
    128, 256, 384, 512, 640, 768, 896, 1024,
    1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096,
    5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384,
)


def _quantize_expected_m(m_pad: int, num_groups: int) -> int:
    """Snap mean per-group token count ceil(m_pad / num_groups) to a closed power-of-2 bucket."""
    g = max(1, int(num_groups))
    avg_m = max(1, (int(m_pad) + g - 1) // g)
    for b in _DEEPGEMM_EXPECTED_M_BUCKETS:
        if avg_m <= b:
            return b
    return _DEEPGEMM_EXPECTED_M_BUCKETS[-1]


_M_GROUPED_SUPPORTS_EXP_M: dict[int, bool] = {}


def _m_grouped_accepts_expected_m(fn) -> bool:
    fid = id(fn)
    cached = _M_GROUPED_SUPPORTS_EXP_M.get(fid)
    if cached is not None:
        return cached
    import inspect

    try:
        sig = inspect.signature(fn)
        ok = "expected_m_for_psum_layout" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (ValueError, TypeError):
        ok = True
    _M_GROUPED_SUPPORTS_EXP_M[fid] = ok
    return ok


def _call_m_grouped_nt(
    deep_gemm_mod,
    a: tuple[torch.Tensor, torch.Tensor],
    b: tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    offs_al: torch.Tensor,
    num_groups: int,
    m_pad: int,
    recipe: tuple[int, int, int] = (1, 1, 32),
) -> None:
    """Invoke m_grouped_fp8_gemm_nt_contiguous with quantized expected_m_for_psum_layout."""
    fn = deep_gemm_mod.m_grouped_fp8_gemm_nt_contiguous
    quant_on = os.environ.get("MILES_MOE_B300_V4_QUANTIZE_EXPECTED_M", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    if quant_on and _m_grouped_accepts_expected_m(fn):
        exp_m = _quantize_expected_m(m_pad, num_groups)
        fn(a, b, out, offs_al, recipe=recipe, use_psum_layout=True, expected_m_for_psum_layout=exp_m)
    else:
        fn(a, b, out, offs_al, recipe=recipe, use_psum_layout=True)


def _fixed_divisor_chunk_ks(E: int, max_chunks: Optional[int] = None) -> list[int]:
    """Return allowed chunk counts K > 1 dividing E (shared by runtime chunking and eager prewarm)."""
    if E <= 1:
        return []
    cap = (
        int(max_chunks)
        if max_chunks is not None
        else int(os.environ.get("MILES_MOE_B300_V4_MAX_CHUNKS", "4") or "4")
    )
    cap = max(2, cap)
    divs = [d for d in range(2, min(E, cap) + 1) if E % d == 0]
    if not divs:
        divs = [E]
    return divs


def _enumerate_fixed_divisor_group_sizes(
    E: int, chunk_mpad: int, max_chunks: Optional[int] = None
) -> list[int]:
    """Enumerate the exact closed set of kNumGroups values reachable for E local experts."""
    sizes = {int(E)}
    if int(chunk_mpad) > 0 and int(E) > 1:
        for k in _fixed_divisor_chunk_ks(int(E), max_chunks=max_chunks):
            sizes.add(int(E) // k)
    return sorted(sizes, reverse=True)


def _should_use_v4_lowmem(M_pad: int) -> bool:
    """Auto-engage bit-exact low-peak-VRAM mode when `M_pad >= MILES_MOE_B300_V4_LOWMEM_MPAD` (default 524288).

    At 1M (`M_pad ~ 1.5M`), avoids holding `x_kq` (7.14 GiB) and `act_kq` (3.21 GiB) across the
    `out_pad` (14.28 GiB) allocation in FWD, slashing FWD peak from 40.69 GiB -> 30.34 GiB (-10.35 GiB)
    and saved-for-backward VRAM from 23.20 GiB -> 12.85 GiB (-10.35 GiB/layer) with 0.00 ms impact
    on smaller sequences (`M_pad < 524288`, e.g. 256K). Set env to `0` to disable.
    """
    if _M03_CHUNK_FORCE_LOWMEM[0]:
        return True
    thr = int(os.environ.get("MILES_MOE_B300_V4_LOWMEM_MPAD", "524288") or "0")
    return thr > 0 and M_pad >= thr


def _partition_expert_chunks(counts_list: list[int], chunk_mpad: int) -> list[tuple[int, int, int, int]]:
    """Wave 26-B (Fixed-Divisor): Partition E experts into K equal exact-divisor groups.

    DeepGEMM compiles `kNumGroups` as a C++ template parameter in `sm100_fp8_fp4_gemm_1d1d_impl`.
    Greedy variable-size partitioning produces ~13+ random `kNumGroups` values (11,13,14,15,17,19...)
    x 6 grouped GEMMs = ~76+ on-the-fly nvcc CUBIN compilations in Step 0. Partitioning by exact
    divisors of E (e.g. for E=48: chunk_E in {24, 16, 12, 8, 6}) guarantees EVERY chunk has the
    exact same `kNumGroups = E // K` matching `_enumerate_fixed_divisor_group_sizes`, collapsing
    the JIT space to a tiny closed prewarmed set forever (0 recompilations across any sequence
    length or routing distribution!).
    """
    E = len(counts_list)
    if E <= 1:
        return [(0, E, 0, sum(int(c) for c in counts_list))]
    pads = [((int(c) + 127) // 128) * 128 if int(c) > 0 else 0 for c in counts_list]
    total_mpad = sum(pads)
    if chunk_mpad <= 0 or total_mpad <= chunk_mpad:
        return [(0, E, 0, sum(int(c) for c in counts_list))]

    min_k = max(2, (total_mpad + chunk_mpad - 1) // chunk_mpad)
    divisors = _fixed_divisor_chunk_ks(E)
    skew_cap = int(chunk_mpad * 1.35)
    chosen_k = None
    for k in divisors:
        if k < min_k:
            continue
        g = E // k
        max_grp = max(sum(pads[i * g : (i + 1) * g]) for i in range(k))
        chosen_k = k
        if max_grp <= skew_cap:
            break
    if chosen_k is None:
        chosen_k = divisors[-1] if divisors else min(E, min_k)

    g = E // chosen_k
    chunks: list[tuple[int, int, int, int]] = []
    tok0 = 0
    for i in range(chosen_k):
        e0 = i * g
        e1 = e0 + g
        tok_c = sum(int(c) for c in counts_list[e0:e1])
        chunks.append((e0, e1, tok0, tok0 + tok_c))
        tok0 += tok_c
    return chunks


class _B300MXFP8CachedV4Func(torch.autograd.Function):
    """Drop-in v4 Step-Cached MXFP8 MoE Grouped MLP (M01 + M02 + M04)."""

    @staticmethod
    def forward(ctx, x, probs, counts_list: list[int], clamp_val: float, cache_key: int, cache_trans: bool, *weights):
        import deep_gemm

        E = len(weights) // 2
        w1_list = weights[:E]
        w2_list = weights[E:]
        M, H = x.shape
        two_ffn = w1_list[0].shape[0]
        FFN = two_ffn // 2
        if M == 0:
            ctx.plan = None
            ctx.E = E
            ctx.w1_shape = w1_list[0].shape
            ctx.w2_shape = w2_list[0].shape
            ctx.w_dtype = w1_list[0].dtype
            ctx.save_for_backward(x, probs)
            return x.new_empty((0, H))

        entry = _get_or_quant_b300_weights(cache_key, w1_list, w2_list, cache_trans=cache_trans)
        is_cached = bool(entry.get("cached", False))
        effective_cache_trans = bool(cache_trans) and is_cached and ("w1t_q" in entry)
        plan = _build_pad128_plan_pinned(counts_list, x.device)
        M_pad = plan["M_pad"]
        offs_al = plan["offs_al_d"]
        recipe = (1, 1, 32)
        need_bwd = any(ctx.needs_input_grad)

        if not need_bwd:
            xq, xsf, p_pad = _quant_row_pad128(x, probs, plan)
            h1_pad = torch.empty((M_pad, two_ffn), dtype=torch.bfloat16, device=x.device)
            _call_m_grouped_nt(
                deep_gemm, (xq, xsf), (entry["w1q"], entry["w1sf"]), h1_pad, offs_al, E, M_pad, recipe=recipe
            )
            del xq, xsf
            if not is_cached:
                entry.pop("w1q", None)
                entry.pop("w1sf", None)
            act_q, act_sf = _fused_swiglu_fwd_row_mxfp8(h1_pad, p_pad, clamp_val, plan["num_tiles"])
            del h1_pad, p_pad
            out_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=x.device)
            _call_m_grouped_nt(
                deep_gemm, (act_q, act_sf), (entry["w2q"], entry["w2sf"]), out_pad, offs_al, E, M_pad, recipe=recipe
            )
            del act_q, act_sf, entry
            out, _ = _unpad128_x_and_dp_fp32(out_pad, None, None, plan)
            del out_pad
            ctx.plan = None
            return out

        # Single-pass pad128 + dual quant of x (+ pad128 probs); saves compact x_kq/x_ksf (~50% VRAM vs BF16 x!)
        low_mem = _should_use_v4_lowmem(M_pad)
        xq, xsf, x_kq, x_ksf, p_pad = _dual_quant_pad128_v4(x, plan, probs=probs)
        h1_pad = torch.empty((M_pad, two_ffn), dtype=torch.bfloat16, device=x.device)
        _call_m_grouped_nt(
            deep_gemm, (xq, xsf), (entry["w1q"], entry["w1sf"]), h1_pad, offs_al, E, M_pad, recipe=recipe
        )
        del xq, xsf
        if not is_cached:
            entry.pop("w1q", None)
            entry.pop("w1sf", None)

        if low_mem:
            act_q, act_sf = _fused_swiglu_fwd_row_mxfp8(h1_pad, p_pad, clamp_val, plan["num_tiles"])
            act_kq = act_ksf = None
        else:
            act_q, act_sf, act_kq, act_ksf = _swiglu_fwd_dual_v4(h1_pad, p_pad, clamp_val, plan["num_tiles"])

        out_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=x.device)
        _call_m_grouped_nt(
            deep_gemm, (act_q, act_sf), (entry["w2q"], entry["w2sf"]), out_pad, offs_al, E, M_pad, recipe=recipe
        )
        del act_q, act_sf, entry

        out, _ = _unpad128_x_and_dp_fp32(out_pad, None, None, plan)
        del out_pad

        if low_mem:
            ctx.save_for_backward(x_kq, x_ksf, p_pad, h1_pad)
        else:
            ctx.save_for_backward(x_kq, x_ksf, p_pad, h1_pad, act_kq, act_ksf)
        ctx.low_mem = low_mem
        ctx.H = H
        ctx.plan = plan
        ctx.clamp_val = clamp_val
        ctx.prob_dtype = probs.dtype
        ctx.cache_key = cache_key
        ctx.cache_trans = effective_cache_trans
        ctx.E = E
        ctx.two_ffn = two_ffn
        ctx.FFN = FFN
        ctx.w_dtype = w1_list[0].dtype
        ctx.w1_list = None if effective_cache_trans else w1_list
        ctx.w2_list = None if effective_cache_trans else w2_list
        ctx.w1_refs = w1_list
        ctx.w2_refs = w2_list
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        import deep_gemm

        E = ctx.E
        if ctx.plan is None:
            x, probs = ctx.saved_tensors
            z1 = tuple(torch.zeros(ctx.w1_shape, dtype=ctx.w_dtype, device=x.device) for _ in range(E))
            z2 = tuple(torch.zeros(ctx.w2_shape, dtype=ctx.w_dtype, device=x.device) for _ in range(E))
            return (torch.zeros_like(x), torch.zeros_like(probs), None, None, None, None) + z1 + z2

        low_mem = bool(getattr(ctx, "low_mem", False))
        if low_mem:
            x_kq, x_ksf, p_pad, h1_pad = ctx.saved_tensors
            act_kq = act_ksf = None
        else:
            x_kq, x_ksf, p_pad, h1_pad, act_kq, act_ksf = ctx.saved_tensors
        dev = x_kq.device
        plan = ctx.plan
        M_pad, H = plan["M_pad"], ctx.H
        two_ffn, FFN = ctx.two_ffn, ctx.FFN
        offs_al = plan["offs_al_d"]
        ks_al = plan["ks_al"]
        ks_al_d = plan["ks_al_d"]
        recipe = (1, 1, 32)

        entry = _B300_WEIGHT_CACHE.get(ctx.cache_key)
        if ctx.cache_trans and entry is not None and "w2t_q" in entry:
            w2t_q, w2t_sf = entry["w2t_q"], entry["w2t_sf"]
            w1t_q, w1t_sf = entry["w1t_q"], entry["w1t_sf"]
            own_wt = False
        else:
            w2 = torch.stack(ctx.w2_list, dim=0)
            w2t_q, w2t_sf = quant_weight_transpose_to_mxfp8_tma(w2)
            del w2
            w1t_q = w1t_sf = None
            own_wt = True

        dy_q, dy_sf, dy_kq, dy_ksf, _ = _dual_quant_pad128_v4(grad_out, plan)

        dact_pad = torch.empty((M_pad, FFN), dtype=torch.bfloat16, device=dev)
        _call_m_grouped_nt(
            deep_gemm, (dy_q, dy_sf), (w2t_q, w2t_sf), dact_pad, offs_al, E, M_pad, recipe=recipe
        )
        del dy_q, dy_sf
        if own_wt:
            del w2t_q, w2t_sf

        if low_mem:
            _aq_tmp, _asf_tmp, act_kq, act_ksf = _swiglu_fwd_dual_v4(
                h1_pad, p_pad, ctx.clamp_val, plan["num_tiles"]
            )
            del _aq_tmp, _asf_tmp

        wgrad_store, enqueue_fn = _try_get_wgrad_defer()
        defer_w2 = wgrad_store is not None and wgrad_store.can_defer_params(ctx.w2_refs)
        defer_w1 = wgrad_store is not None and wgrad_store.can_defer_params(ctx.w1_refs)

        if defer_w2:
            enqueue_fn(
                weight_list=ctx.w2_refs, a_kq=dy_kq, a_ksf=dy_ksf, b_kq=act_kq, b_ksf=act_ksf,
                out_shape=(E, H, FFN), w_dtype=ctx.w_dtype, ks_al=ks_al, ks_al_d=ks_al_d,
                offs_al=offs_al, use_psum_layout=True,
                label="b300_moe_mxfp8_fc2_wgrad", store=wgrad_store,
            )
            dw2_grads = (None,) * E
        else:
            dw2 = torch.empty((E, H, FFN), dtype=ctx.w_dtype, device=dev)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dy_kq, dy_ksf), (act_kq, act_ksf), dw2, ks_al, offs_al, recipe=recipe, use_psum_layout=True
            )
            from miles.kernels.linear.b300_wave16_fusions import try_direct_main_grad_accum

            dw2_grads = (None,) * E if try_direct_main_grad_accum(ctx.w2_refs, dw2) else tuple(dw2.unbind(0))
        del dy_kq, dy_ksf, act_kq, act_ksf

        dh1_q, dh1_sf, dh1_kq, dh1_ksf, dp_pad_fp32 = _swiglu_bwd_dual_v4(
            dact_pad, h1_pad, p_pad, ctx.clamp_val, plan
        )
        del dact_pad, h1_pad, p_pad

        if defer_w1:
            enqueue_fn(
                weight_list=ctx.w1_refs, a_kq=dh1_kq, a_ksf=dh1_ksf, b_kq=x_kq, b_ksf=x_ksf,
                out_shape=(E, two_ffn, H), w_dtype=ctx.w_dtype, ks_al=ks_al, ks_al_d=ks_al_d,
                offs_al=offs_al, use_psum_layout=True,
                label="b300_moe_mxfp8_fc1_wgrad", store=wgrad_store,
            )
            dw1_grads = (None,) * E
        else:
            dw1 = torch.empty((E, two_ffn, H), dtype=ctx.w_dtype, device=dev)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dh1_kq, dh1_ksf), (x_kq, x_ksf), dw1, ks_al, offs_al, recipe=recipe, use_psum_layout=True
            )
            from miles.kernels.linear.b300_wave16_fusions import try_direct_main_grad_accum

            dw1_grads = (None,) * E if try_direct_main_grad_accum(ctx.w1_refs, dw1) else tuple(dw1.unbind(0))
        del dh1_kq, dh1_ksf, x_kq, x_ksf

        if own_wt:
            w1 = torch.stack(ctx.w1_list, dim=0)
            w1t_q, w1t_sf = quant_weight_transpose_to_mxfp8_tma(w1)
            del w1

        dx_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=dev)
        _call_m_grouped_nt(
            deep_gemm, (dh1_q, dh1_sf), (w1t_q, w1t_sf), dx_pad, offs_al, E, M_pad, recipe=recipe
        )
        del dh1_q, dh1_sf
        if own_wt:
            del w1t_q, w1t_sf

        dx, dp = _unpad128_x_and_dp_fp32(dx_pad, dp_pad_fp32, ctx.prob_dtype, plan)
        return (dx, dp, None, None, None, None) + dw1_grads + dw2_grads


class _B300MXFP8FusedPermMoEV4Func(torch.autograd.Function):
    """M03 Fused Permute + Pad128 + Dual-Quant + MoE + Unpad128 + Unpermute-Reduce."""

    @staticmethod
    def forward(
        ctx,
        h_unperm: torch.Tensor,
        perm_idx: torch.Tensor,
        unperm_to_unpad: torch.Tensor,
        probs_perm: torch.Tensor,
        counts_list: list[int],
        clamp_val: float,
        cache_key: int,
        cache_trans: bool,
        *weights,
    ):
        import deep_gemm

        E = len(weights) // 2
        w1_list = weights[:E]
        w2_list = weights[E:]
        S, H = h_unperm.shape
        topk = unperm_to_unpad.shape[1]
        two_ffn = w1_list[0].shape[0]
        FFN = two_ffn // 2
        M_un = perm_idx.shape[0]
        if M_un == 0:
            ctx.plan = None
            ctx.E = E
            ctx.w1_shape = w1_list[0].shape
            ctx.w2_shape = w2_list[0].shape
            ctx.w_dtype = w1_list[0].dtype
            ctx.save_for_backward(h_unperm, probs_perm)
            return torch.zeros((S, H), dtype=h_unperm.dtype, device=h_unperm.device)

        entry = _get_or_quant_b300_weights(cache_key, w1_list, w2_list, cache_trans=cache_trans)
        is_cached = bool(entry.get("cached", False))
        effective_cache_trans = bool(cache_trans) and is_cached and ("w1t_q" in entry)
        plan = _build_pad128_plan_pinned(counts_list, h_unperm.device)
        M_pad = plan["M_pad"]
        offs_al = plan["offs_al_d"]
        recipe = (1, 1, 32)
        need_bwd = any(ctx.needs_input_grad)

        tok_pad_slots = _build_tok_pad_slots_v4(unperm_to_unpad, plan, E)
        low_mem = need_bwd and _should_use_v4_lowmem(M_pad)

        # Fused permute gather + pad128 + dual quant directly from unpermuted [S, H]
        xq, xsf, x_kq, x_ksf, p_pad = _dual_quant_pad128_v4(
            h_unperm, plan, probs=probs_perm, perm_idx=perm_idx
        )
        if (not need_bwd) or low_mem:
            # In low_mem mode, h_unperm [S, H] is 4-6x smaller than x_kq [M_pad, H] (1.22 GiB vs 7.14 GiB at 1M!)
            # and is already live in the autograd graph; drop x_kq BEFORE allocating h1_pad & out_pad!
            del x_kq, x_ksf
            x_kq = x_ksf = None
        h1_pad = torch.empty((M_pad, two_ffn), dtype=torch.bfloat16, device=h_unperm.device)
        _call_m_grouped_nt(
            deep_gemm, (xq, xsf), (entry["w1q"], entry["w1sf"]), h1_pad, offs_al, E, M_pad, recipe=recipe
        )
        del xq, xsf
        if not is_cached:
            entry.pop("w1q", None)
            entry.pop("w1sf", None)

        if not need_bwd:
            act_q, act_sf = _fused_swiglu_fwd_row_mxfp8(h1_pad, p_pad, clamp_val, plan["num_tiles"])
            del h1_pad, p_pad
            out_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=h_unperm.device)
            _call_m_grouped_nt(
                deep_gemm, (act_q, act_sf), (entry["w2q"], entry["w2sf"]), out_pad, offs_al, E, M_pad, recipe=recipe
            )
            del act_q, act_sf, entry
            out_unperm = _fused_unpad_unpermute_reduce_v4(out_pad, tok_pad_slots, S, topk, H)
            del out_pad, tok_pad_slots
            ctx.plan = None
            return out_unperm

        if low_mem:
            # Skip act_kq (3.21 GiB at 1M) during FWD; recompute bit-identically in BWD after dy_q is freed!
            act_q, act_sf = _fused_swiglu_fwd_row_mxfp8(h1_pad, p_pad, clamp_val, plan["num_tiles"])
            act_kq = act_ksf = None
        else:
            act_q, act_sf, act_kq, act_ksf = _swiglu_fwd_dual_v4(h1_pad, p_pad, clamp_val, plan["num_tiles"])

        out_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=h_unperm.device)
        _call_m_grouped_nt(
            deep_gemm, (act_q, act_sf), (entry["w2q"], entry["w2sf"]), out_pad, offs_al, E, M_pad, recipe=recipe
        )
        del act_q, act_sf, entry

        out_unperm = _fused_unpad_unpermute_reduce_v4(out_pad, tok_pad_slots, S, topk, H)
        del out_pad

        if low_mem:
            ctx.save_for_backward(h_unperm, perm_idx, tok_pad_slots, p_pad, h1_pad)
        else:
            ctx.save_for_backward(perm_idx, tok_pad_slots, x_kq, x_ksf, p_pad, h1_pad, act_kq, act_ksf)
        ctx.low_mem = low_mem
        ctx.S = S
        ctx.H = H
        ctx.topk = topk
        ctx.plan = plan
        ctx.clamp_val = clamp_val
        ctx.prob_dtype = probs_perm.dtype
        ctx.cache_key = cache_key
        ctx.cache_trans = effective_cache_trans
        ctx.E = E
        ctx.two_ffn = two_ffn
        ctx.FFN = FFN
        ctx.w_dtype = w1_list[0].dtype
        ctx.w1_list = None if effective_cache_trans else w1_list
        ctx.w2_list = None if effective_cache_trans else w2_list
        ctx.w1_refs = w1_list
        ctx.w2_refs = w2_list
        return out_unperm

    @staticmethod
    def backward(ctx, grad_out_unperm: torch.Tensor):
        import deep_gemm

        E = ctx.E
        if ctx.plan is None:
            h_unperm, probs_perm = ctx.saved_tensors
            z1 = tuple(torch.zeros(ctx.w1_shape, dtype=ctx.w_dtype, device=h_unperm.device) for _ in range(E))
            z2 = tuple(torch.zeros(ctx.w2_shape, dtype=ctx.w_dtype, device=h_unperm.device) for _ in range(E))
            return (torch.zeros_like(h_unperm), None, None, torch.zeros_like(probs_perm), None, None, None, None) + z1 + z2

        low_mem = bool(getattr(ctx, "low_mem", False))
        if low_mem:
            h_unperm, perm_idx, tok_pad_slots, p_pad, h1_pad = ctx.saved_tensors
            x_kq = x_ksf = act_kq = act_ksf = None
            dev = h1_pad.device
        else:
            perm_idx, tok_pad_slots, x_kq, x_ksf, p_pad, h1_pad, act_kq, act_ksf = ctx.saved_tensors
            h_unperm = None
            dev = x_kq.device
        plan = ctx.plan
        S, H, topk = ctx.S, ctx.H, ctx.topk
        M_pad = plan["M_pad"]
        two_ffn, FFN = ctx.two_ffn, ctx.FFN
        offs_al = plan["offs_al_d"]
        ks_al = plan["ks_al"]
        ks_al_d = plan["ks_al_d"]
        recipe = (1, 1, 32)

        entry = _B300_WEIGHT_CACHE.get(ctx.cache_key)
        if ctx.cache_trans and entry is not None and "w2t_q" in entry:
            w2t_q, w2t_sf = entry["w2t_q"], entry["w2t_sf"]
            w1t_q, w1t_sf = entry["w1t_q"], entry["w1t_sf"]
            own_wt = False
        else:
            w2 = torch.stack(ctx.w2_list, dim=0)
            w2t_q, w2t_sf = quant_weight_transpose_to_mxfp8_tma(w2)
            del w2
            w1t_q = w1t_sf = None
            own_wt = True

        # Fused unpermute-bwd (gather) + pad128 + dual quant directly from unpermuted grad_out [S, H]!
        dy_q, dy_sf, dy_kq, dy_ksf, _ = _dual_quant_pad128_v4(grad_out_unperm, plan, perm_idx=perm_idx)

        dact_pad = torch.empty((M_pad, FFN), dtype=torch.bfloat16, device=dev)
        _call_m_grouped_nt(
            deep_gemm, (dy_q, dy_sf), (w2t_q, w2t_sf), dact_pad, offs_al, E, M_pad, recipe=recipe
        )
        del dy_q, dy_sf
        if own_wt:
            del w2t_q, w2t_sf

        if low_mem:
            _aq_tmp, _asf_tmp, act_kq, act_ksf = _swiglu_fwd_dual_v4(
                h1_pad, p_pad, ctx.clamp_val, plan["num_tiles"]
            )
            del _aq_tmp, _asf_tmp

        wgrad_store, enqueue_fn = _try_get_wgrad_defer()
        defer_w2 = wgrad_store is not None and wgrad_store.can_defer_params(ctx.w2_refs)
        defer_w1 = wgrad_store is not None and wgrad_store.can_defer_params(ctx.w1_refs)

        if defer_w2:
            enqueue_fn(
                weight_list=ctx.w2_refs, a_kq=dy_kq, a_ksf=dy_ksf, b_kq=act_kq, b_ksf=act_ksf,
                out_shape=(E, H, FFN), w_dtype=ctx.w_dtype, ks_al=ks_al, ks_al_d=ks_al_d,
                offs_al=offs_al, use_psum_layout=True,
                label="b300_moe_mxfp8_fc2_wgrad", store=wgrad_store,
            )
            dw2_grads = (None,) * E
        else:
            dw2 = torch.empty((E, H, FFN), dtype=ctx.w_dtype, device=dev)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dy_kq, dy_ksf), (act_kq, act_ksf), dw2, ks_al, offs_al, recipe=recipe, use_psum_layout=True
            )
            from miles.kernels.linear.b300_wave16_fusions import try_direct_main_grad_accum

            dw2_grads = (None,) * E if try_direct_main_grad_accum(ctx.w2_refs, dw2) else tuple(dw2.unbind(0))
        del dy_kq, dy_ksf, act_kq, act_ksf

        dh1_q, dh1_sf, dh1_kq, dh1_ksf, dp_pad_fp32 = _swiglu_bwd_dual_v4(
            dact_pad, h1_pad, p_pad, ctx.clamp_val, plan
        )
        del dact_pad, h1_pad, p_pad

        if low_mem:
            # Recompute x_kq/x_ksf AFTER h1_pad & dact_pad (-19.27 GiB) are freed!
            _xq_tmp, _xsf_tmp, x_kq, x_ksf, _ = _dual_quant_pad128_v4(
                h_unperm, plan, perm_idx=perm_idx
            )
            del _xq_tmp, _xsf_tmp

        if defer_w1:
            enqueue_fn(
                weight_list=ctx.w1_refs, a_kq=dh1_kq, a_ksf=dh1_ksf, b_kq=x_kq, b_ksf=x_ksf,
                out_shape=(E, two_ffn, H), w_dtype=ctx.w_dtype, ks_al=ks_al, ks_al_d=ks_al_d,
                offs_al=offs_al, use_psum_layout=True,
                label="b300_moe_mxfp8_fc1_wgrad", store=wgrad_store,
            )
            dw1_grads = (None,) * E
        else:
            dw1 = torch.empty((E, two_ffn, H), dtype=ctx.w_dtype, device=dev)
            deep_gemm.k_grouped_fp8_gemm_tn_contiguous(
                (dh1_kq, dh1_ksf), (x_kq, x_ksf), dw1, ks_al, offs_al, recipe=recipe, use_psum_layout=True
            )
            from miles.kernels.linear.b300_wave16_fusions import try_direct_main_grad_accum

            dw1_grads = (None,) * E if try_direct_main_grad_accum(ctx.w1_refs, dw1) else tuple(dw1.unbind(0))
        del dh1_kq, dh1_ksf, x_kq, x_ksf

        if own_wt:
            w1 = torch.stack(ctx.w1_list, dim=0)
            w1t_q, w1t_sf = quant_weight_transpose_to_mxfp8_tma(w1)
            del w1

        dx_pad = torch.empty((M_pad, H), dtype=torch.bfloat16, device=dev)
        _call_m_grouped_nt(
            deep_gemm, (dh1_q, dh1_sf), (w1t_q, w1t_sf), dx_pad, offs_al, E, M_pad, recipe=recipe
        )
        del dh1_q, dh1_sf
        if own_wt:
            del w1t_q, w1t_sf

        dh_unperm = _fused_unpad_unpermute_reduce_v4(dx_pad, tok_pad_slots, S, topk, H)
        del dx_pad
        dp_un = _unpad128_probs_only_v4(dp_pad_fp32, ctx.prob_dtype, plan)
        return (dh_unperm, None, None, dp_un, None, None, None, None) + dw1_grads + dw2_grads


def b300_grouped_mlp_cached_v4(
    x: torch.Tensor,
    w1_list: list[torch.Tensor],
    w2_list: list[torch.Tensor],
    probs: torch.Tensor,
    tokens_per_expert: torch.Tensor,
    *,
    cache_key: int,
    cache_trans: bool = True,
    clamp_val: float = 10.0,
    counts_list: Optional[list[int]] = None,
) -> torch.Tensor:
    """Drop-in v4 Step-Cached MXFP8 MoE Grouped MLP (M01+M02+M04)."""
    if counts_list is None:
        counts_list = tokens_per_expert.tolist()
    return _B300MXFP8CachedV4Func.apply(
        x, probs, counts_list, float(clamp_val), int(cache_key), bool(cache_trans), *w1_list, *w2_list
    )


def b300_fused_permute_grouped_mlp_cached_v4(
    h_unperm: torch.Tensor,
    perm_idx: torch.Tensor,
    unperm_to_unpad: torch.Tensor,
    probs_perm: torch.Tensor,
    w1_list: list[torch.Tensor],
    w2_list: list[torch.Tensor],
    tokens_per_expert: torch.Tensor,
    *,
    cache_key: int,
    cache_trans: bool = True,
    clamp_val: float = 10.0,
    counts_list: Optional[list[int]] = None,
) -> torch.Tensor:
    """M03 Fused Permute + Pad128 + Dual-Quant + MoE + Unpad128 + Unpermute-Reduce.

    Args:
      h_unperm: ``[S, H]`` BF16 unpermuted token activations (output of EP All-to-All / input to permute).
      perm_idx: ``[M]`` int32 mapping each permuted expert-grouped slot ``u`` -> source token row in ``[0, S)``.
      unperm_to_unpad: ``[S, topk_max]`` int32 mapping ``(tok, k)`` -> unpadded slot ``u`` in ``[0, M)``, or ``-1``.
      probs_perm: ``[M]`` FP32/BF16 routing weights aligned with ``perm_idx``.
    """
    if counts_list is None:
        counts_list = tokens_per_expert.tolist()
    chunk_mpad = int(os.environ.get("MILES_MOE_B300_V4_CHUNK_MPAD", "0") or "0")
    if chunk_mpad > 0 and len(counts_list) > 1:
        total_mpad = sum(((int(c) + 127) // 128) * 128 for c in counts_list if int(c) > 0)
        if total_mpad > chunk_mpad:
            chunks = _partition_expert_chunks(counts_list, chunk_mpad)
            if len(chunks) > 1:
                # Wave 26-B: Split E experts into ~3 contiguous groups inside M03 so EVERY monolithic
                # MoE allocation (`out_pad`, `dx_pad`, `dy_q`, `dact_pad`, `h1_pad`) shrinks 3x
                # (14.28 GiB -> 4.76 GiB!), eliminating 100% of ExpandableSegment cuMemUnmap storms
                # with ZERO fallback out of M03 and preserving `low_mem` (-10.35 GiB)!
                prev_force = _M03_CHUNK_FORCE_LOWMEM[0]
                _M03_CHUNK_FORCE_LOWMEM[0] = prev_force or _should_use_v4_lowmem(total_mpad)
                try:
                    out_total = None
                    base_ck = int(cache_key)
                    for e0, e1, tok0, tok1 in chunks:
                        perm_c = perm_idx[tok0:tok1]
                        probs_c = probs_perm[tok0:tok1]
                        mask_c = (unperm_to_unpad >= tok0) & (unperm_to_unpad < tok1)
                        u_c = torch.where(mask_c, unperm_to_unpad - tok0, -1).to(torch.int32)
                        ck_c = (base_ck << 16) ^ (e0 << 8) ^ e1
                        out_c = _B300MXFP8FusedPermMoEV4Func.apply(
                            h_unperm,
                            perm_c,
                            u_c,
                            probs_c,
                            counts_list[e0:e1],
                            float(clamp_val),
                            ck_c,
                            bool(cache_trans),
                            *w1_list[e0:e1],
                            *w2_list[e0:e1],
                        )
                        out_total = out_c if out_total is None else (out_total + out_c)
                    return out_total
                finally:
                    _M03_CHUNK_FORCE_LOWMEM[0] = prev_force
    return _B300MXFP8FusedPermMoEV4Func.apply(
        h_unperm,
        perm_idx,
        unperm_to_unpad,
        probs_perm,
        counts_list,
        float(clamp_val),
        int(cache_key),
        bool(cache_trans),
        *w1_list,
        *w2_list,
    )


# ---------------------------------------------------------------------------
# Wave 26-C: Lockstep Eager DeepGEMM CUBIN Prewarm (Kills CUDA 580 AB-BA Deadlock)
# ---------------------------------------------------------------------------

_DENSE_SKIP_NAME_TOKENS: tuple[str, ...] = (
    "embedding",
    "word_embeddings",
    "output_layer",
    "lm_head",
    "router",
    "engram_table",
    "weight_scale",
    ".experts.linear_fc",
    ".local_experts.",
)


def _extract_model_deepgemm_shapes(
    model_or_chunks,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """Extract unique MoE (E_local, H, FFN) and dense MXFP8 (N, K) shapes from any Megatron model.

    100% architecture- and topology-agnostic (zero hardcoded shapes).
    """
    if model_or_chunks is None:
        return [], []
    if isinstance(model_or_chunks, (list, tuple)):
        chunks = list(model_or_chunks)
    else:
        chunks = [model_or_chunks]

    moe_specs: set[tuple[int, int, int]] = set()
    dense_shapes: set[tuple[int, int]] = set()

    for root in chunks:
        if root is None:
            continue
        mod = root
        seen_ids: set[int] = set()
        while hasattr(mod, "module") and id(mod.module) not in seen_ids:
            seen_ids.add(id(mod))
            mod = mod.module

        if hasattr(mod, "modules"):
            for sub in mod.modules():
                # Case 1: TEGroupedMLP / Megatron GroupedMLP (`weight0`..`weight{E-1}`)
                E = int(getattr(sub, "num_local_experts", 0) or 0)
                fc1 = getattr(sub, "linear_fc1", None)
                fc2 = getattr(sub, "linear_fc2", None)
                if E > 0 and fc1 is not None and fc2 is not None and hasattr(fc1, "weight0") and hasattr(fc2, "weight0"):
                    w1 = fc1.weight0
                    w2 = fc2.weight0
                    if w1.ndim == 2 and w2.ndim == 2 and w1.shape[0] % 2 == 0:
                        two_ffn, H = int(w1.shape[0]), int(w1.shape[1])
                        FFN = two_ffn // 2
                        if H >= 32 and FFN >= 32 and H % 32 == 0 and FFN % 32 == 0:
                            moe_specs.add((E, H, FFN))
                    continue

                # Case 2: SequentialMLP (`local_experts[e].linear_fc1.weight`)
                loc_exps = getattr(sub, "local_experts", None)
                if loc_exps is not None and len(loc_exps) > 0:
                    e0 = loc_exps[0]
                    e_fc1 = getattr(e0, "linear_fc1", None)
                    w1 = getattr(e_fc1, "weight", None) if e_fc1 is not None else None
                    if w1 is not None and w1.ndim == 2 and w1.shape[0] % 2 == 0:
                        two_ffn, H = int(w1.shape[0]), int(w1.shape[1])
                        FFN = two_ffn // 2
                        if H >= 32 and FFN >= 32 and H % 32 == 0 and FFN % 32 == 0:
                            moe_specs.add((len(loc_exps), H, FFN))

                # Case 3: Grouped attention projections (`linear_o_group_proj` split across `n_local_groups`)
                n_grp = int(getattr(sub, "n_local_groups", 0) or 0)
                o_proj = getattr(sub, "linear_o_group_proj", None)
                if (
                    n_grp > 1
                    and o_proj is not None
                    and getattr(o_proj, "ndim", 0) == 2
                    and o_proj.dtype == torch.bfloat16
                    and int(o_proj.shape[0]) % n_grp == 0
                ):
                    gn, gk = int(o_proj.shape[0]) // n_grp, int(o_proj.shape[1])
                    if gn >= 128 and gk >= 128 and gn % 32 == 0 and gk % 32 == 0 and max(gn, gk) <= 65536:
                        dense_shapes.add((gn, gk))

        if hasattr(mod, "named_parameters"):
            for pname, p in mod.named_parameters():
                if p is None or p.dtype != torch.bfloat16:
                    continue
                low_name = pname.lower()
                if any(tok in low_name for tok in _DENSE_SKIP_NAME_TOKENS):
                    continue
                if p.ndim == 2:
                    N, K = int(p.shape[0]), int(p.shape[1])
                    if N >= 128 and K >= 128 and N % 32 == 0 and K % 32 == 0 and max(N, K) <= 65536:
                        dense_shapes.add((N, K))
                elif p.ndim == 3 and "linear_o_group_proj" in low_name:
                    N, K = int(p.shape[1]), int(p.shape[2])
                    if N >= 128 and K >= 128 and N % 32 == 0 and K % 32 == 0 and max(N, K) <= 65536:
                        dense_shapes.add((N, K))

    return sorted(moe_specs), sorted(dense_shapes)


def _build_kgrp_ks_patterns(g: int, total_k_cap: int) -> list[list[int]]:
    """Build deterministic ks_al patterns spanning small-sum (mcast=2) and large-sum (mcast=1) tiers."""
    patterns: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    def _add(pat: list[int]) -> None:
        s = sum(pat)
        if s <= 0 or s > total_k_cap:
            return
        key = tuple(pat)
        if key not in seen:
            seen.add(key)
            patterns.append(pat)

    # Sparse small-sum patterns (trigger small-K stage/multicast configs, e.g. stages=5, mcast=2)
    for k_small in (128, 512, 2048):
        if k_small <= total_k_cap:
            _add([0] * (g - 1) + [k_small])

    # Uniform per-group patterns (trigger large-K configs, e.g. stages=6, mcast=1)
    for k_each in _DEEPGEMM_KGRP_PER_GROUP_TIERS:
        if g * k_each <= total_k_cap:
            _add([k_each] * g)

    return patterns


def _run_local_deepgemm_prewarm(
    moe_specs: list[tuple[int, int, int]],
    dense_shapes: list[tuple[int, int]],
    *,
    chunk_mpad: int,
    max_chunks: int,
    device: torch.device,
    deep_gemm_mod=None,
    include_dense: bool = True,
    dense_use_psum: bool = True,
) -> dict:
    """Eagerly load/compile all reachable DeepGEMM CUBINs into this process's KernelRuntimeCache."""
    if deep_gemm_mod is None:
        import deep_gemm as deep_gemm_mod

    stats = {
        "m_grouped_calls": 0,
        "k_grouped_calls": 0,
        "dense_nt_calls": 0,
        "dense_kgrp_calls": 0,
        "moe_specs": list(moe_specs),
        "dense_shapes": list(dense_shapes),
        "group_sizes": [],
    }
    recipe = (1, 1, 32)
    has_mgrp = hasattr(deep_gemm_mod, "m_grouped_fp8_gemm_nt_contiguous")
    has_kgrp = hasattr(deep_gemm_mod, "k_grouped_fp8_gemm_tn_contiguous")
    has_dense = hasattr(deep_gemm_mod, "fp8_gemm_nt")

    with torch.no_grad():
        # --- Phase A: MoE m_grouped_fp8_gemm_nt_contiguous ---
        if moe_specs and has_mgrp:
            all_g = sorted(
                {
                    g
                    for (E, _, _) in moe_specs
                    for g in _enumerate_fixed_divisor_group_sizes(E, chunk_mpad, max_chunks=max_chunks)
                },
                reverse=True,
            )
            stats["group_sizes"] = all_g
            max_g = max(all_g)
            max_dim = max(max(2 * FFN, H) for (_, H, FFN) in moe_specs)
            max_mpad = max(max_g * 128, _DEEPGEMM_EXPECTED_M_BUCKETS[-1])

            a_q_flat = torch.zeros(max_mpad * max_dim, dtype=torch.float8_e4m3fn, device=device)
            a_sf_flat = torch.zeros(_sf_k4(max_dim) * _align4(max_mpad), dtype=torch.int32, device=device)
            b_q_flat = torch.zeros(max_g * max_dim * max_dim, dtype=torch.float8_e4m3fn, device=device)
            b_sf_flat = torch.zeros(max_g * _sf_k4(max_dim) * _align4(max_dim), dtype=torch.int32, device=device)
            d_flat = torch.empty(max_mpad * max_dim, dtype=torch.bfloat16, device=device)

            try:
                for E, H, FFN in moe_specs:
                    group_sizes = _enumerate_fixed_divisor_group_sizes(E, chunk_mpad, max_chunks=max_chunks)
                    shapes_nk = ((2 * FFN, H), (H, FFN), (FFN, H), (H, 2 * FFN))
                    for g in group_sizes:
                        m_pad_buf = max(g * 128, _DEEPGEMM_EXPECTED_M_BUCKETS[-1])
                        offs_list = [128 * (i + 1) for i in range(g - 1)] + [m_pad_buf]
                        offs_al = torch.tensor(offs_list, dtype=torch.int32, device=device)
                        al_m = _align4(m_pad_buf)
                        for N, K in shapes_nk:
                            k_sf4 = _sf_k4(K)
                            al_n = _align4(N)
                            a_q = a_q_flat.narrow(0, 0, m_pad_buf * K).view(m_pad_buf, K)
                            a_sf = a_sf_flat.narrow(0, 0, k_sf4 * al_m).view(k_sf4, al_m).transpose(0, 1)[:m_pad_buf, :]
                            b_q = b_q_flat.narrow(0, 0, g * N * K).view(g, N, K)
                            b_sf = (
                                b_sf_flat.narrow(0, 0, g * k_sf4 * al_n)
                                .view(g, k_sf4, al_n)
                                .transpose(1, 2)[:, :N, :]
                            )
                            d_out = d_flat.narrow(0, 0, m_pad_buf * N).view(m_pad_buf, N)
                            for bucket in _DEEPGEMM_EXPECTED_M_BUCKETS:
                                deep_gemm_mod.m_grouped_fp8_gemm_nt_contiguous(
                                    (a_q, a_sf),
                                    (b_q, b_sf),
                                    d_out,
                                    offs_al,
                                    recipe=recipe,
                                    use_psum_layout=True,
                                    expected_m_for_psum_layout=bucket,
                                )
                                stats["m_grouped_calls"] += 1
            finally:
                del a_q_flat, a_sf_flat, b_q_flat, b_sf_flat, d_flat

        # --- Phase B: MoE k_grouped_fp8_gemm_tn_contiguous ---
        if moe_specs and has_kgrp:
            all_g = sorted(
                {
                    g
                    for (E, _, _) in moe_specs
                    for g in _enumerate_fixed_divisor_group_sizes(E, chunk_mpad, max_chunks=max_chunks)
                },
                reverse=True,
            )
            if not stats["group_sizes"]:
                stats["group_sizes"] = all_g
            max_g = max(all_g)
            max_dim = max(max(2 * FFN, H) for (_, H, FFN) in moe_specs)
            total_k_cap = max(max_g * 128, 65536)

            ak_flat = torch.zeros(total_k_cap * max_dim, dtype=torch.float8_e4m3fn, device=device)
            aksf_flat = torch.zeros((total_k_cap // 128) * max_dim, dtype=torch.int32, device=device)
            bk_flat = torch.zeros(total_k_cap * max_dim, dtype=torch.float8_e4m3fn, device=device)
            bksf_flat = torch.zeros((total_k_cap // 128) * max_dim, dtype=torch.int32, device=device)
            dw_flat = torch.empty(max_g * max_dim * max_dim, dtype=torch.bfloat16, device=device)

            try:
                for E, H, FFN in moe_specs:
                    group_sizes = _enumerate_fixed_divisor_group_sizes(E, chunk_mpad, max_chunks=max_chunks)
                    wgrad_mn = ((2 * FFN, H), (H, FFN))
                    for g in group_sizes:
                        for ks_al in _build_kgrp_ks_patterns(g, total_k_cap):
                            total_k = sum(ks_al)
                            num_tiles = total_k // 128
                            offs_list = []
                            acc = 0
                            for c in ks_al:
                                acc += c
                                offs_list.append(acc)
                            offs_al = torch.tensor(offs_list, dtype=torch.int32, device=device)
                            for M_w, N_w in wgrad_mn:
                                a_kq = ak_flat.narrow(0, 0, total_k * M_w).view(total_k, M_w)
                                a_ksf = aksf_flat.narrow(0, 0, num_tiles * M_w).view(num_tiles, M_w)
                                b_kq = bk_flat.narrow(0, 0, total_k * N_w).view(total_k, N_w)
                                b_ksf = bksf_flat.narrow(0, 0, num_tiles * N_w).view(num_tiles, N_w)
                                dw = dw_flat.narrow(0, 0, g * M_w * N_w).view(g, M_w, N_w)
                                deep_gemm_mod.k_grouped_fp8_gemm_tn_contiguous(
                                    (a_kq, a_ksf),
                                    (b_kq, b_ksf),
                                    dw,
                                    ks_al,
                                    offs_al,
                                    recipe=recipe,
                                    use_psum_layout=True,
                                )
                                stats["k_grouped_calls"] += 1
            finally:
                del ak_flat, aksf_flat, bk_flat, bksf_flat, dw_flat

        # --- Phase C: Dense MXFP8 fp8_gemm_nt + k_grouped (num_groups=1) ---
        if include_dense and dense_shapes and (has_dense or has_kgrp):
            nt_pairs = sorted({(N, K) for (N, K) in dense_shapes} | {(K, N) for (N, K) in dense_shapes})
            dense_elem_cap = 32768 * 8192  # <= 256 MiB FP8 / 512 MiB BF16
            max_w_elems = max(N * K for (N, K) in nt_pairs)
            max_ksf_elems = max(_sf_k4(K) * _align4(N) for (N, K) in nt_pairs)
            max_m_sf_elems = max(
                (
                    _sf_k4(K) * _align4(M_v)
                    for (N, K) in nt_pairs
                    for M_v in _DEEPGEMM_DENSE_M_TIERS
                    if M_v * max(N, K) <= dense_elem_cap
                ),
                default=1,
            )

            if has_dense:
                da_flat = torch.zeros(dense_elem_cap, dtype=torch.float8_e4m3fn, device=device)
                dasf_flat = torch.zeros(max_m_sf_elems, dtype=torch.int32, device=device)
                dw_q_flat = torch.zeros(max_w_elems, dtype=torch.float8_e4m3fn, device=device)
                dw_sf_flat = torch.zeros(max_ksf_elems, dtype=torch.int32, device=device)
                dy_flat = torch.empty(dense_elem_cap, dtype=torch.bfloat16, device=device)
                try:
                    for N, K in nt_pairs:
                        k_sf4 = _sf_k4(K)
                        al_n = _align4(N)
                        b_q = dw_q_flat.narrow(0, 0, N * K).view(N, K)
                        b_sf = dw_sf_flat.narrow(0, 0, k_sf4 * al_n).view(k_sf4, al_n).transpose(0, 1)[:N, :]
                        for M_v in _DEEPGEMM_DENSE_M_TIERS:
                            if M_v * max(N, K) > dense_elem_cap:
                                continue
                            al_m = _align4(M_v)
                            a_q = da_flat.narrow(0, 0, M_v * K).view(M_v, K)
                            a_sf = dasf_flat.narrow(0, 0, k_sf4 * al_m).view(k_sf4, al_m).transpose(0, 1)[:M_v, :]
                            y2d = dy_flat.narrow(0, 0, M_v * N).view(M_v, N)
                            deep_gemm_mod.fp8_gemm_nt((a_q, a_sf), (b_q, b_sf), y2d, recipe=recipe)
                            stats["dense_nt_calls"] += 1
                finally:
                    del da_flat, dasf_flat, dw_q_flat, dw_sf_flat, dy_flat

            if has_kgrp:
                dk_elem_cap = 65536 * 5120
                max_dw1 = max(N * K for (N, K) in dense_shapes)
                dak_flat = torch.zeros(dk_elem_cap, dtype=torch.float8_e4m3fn, device=device)
                daksf_flat = torch.zeros(max(1, dk_elem_cap // 128), dtype=torch.int32, device=device)
                dbk_flat = torch.zeros(dk_elem_cap, dtype=torch.float8_e4m3fn, device=device)
                dbksf_flat = torch.zeros(max(1, dk_elem_cap // 128), dtype=torch.int32, device=device)
                ddw_flat = torch.empty(max_dw1, dtype=torch.bfloat16, device=device)
                try:
                    for N, K in dense_shapes:
                        dw_1 = ddw_flat.narrow(0, 0, N * K).view(1, N, K)
                        for k_val in _DEEPGEMM_DENSE_M_TIERS:
                            if k_val * max(N, K) > dk_elem_cap:
                                continue
                            ntiles = k_val // 128
                            a_kq = dak_flat.narrow(0, 0, k_val * N).view(k_val, N)
                            a_ksf = daksf_flat.narrow(0, 0, ntiles * N).view(ntiles, N)
                            b_kq = dbk_flat.narrow(0, 0, k_val * K).view(k_val, K)
                            b_ksf = dbksf_flat.narrow(0, 0, ntiles * K).view(ntiles, K)
                            ks_d = torch.tensor([k_val], dtype=torch.int32, device=device)
                            deep_gemm_mod.k_grouped_fp8_gemm_tn_contiguous(
                                (a_kq, a_ksf),
                                (b_kq, b_ksf),
                                dw_1,
                                [k_val],
                                ks_d,
                                recipe=recipe,
                                use_psum_layout=dense_use_psum,
                            )
                            stats["dense_kgrp_calls"] += 1
                finally:
                    del dak_flat, daksf_flat, dbk_flat, dbksf_flat, ddw_flat

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return stats


def prewarm_b300_deepgemm_kernels(
    model_or_chunks,
    *,
    device: Optional[torch.device] = None,
    deep_gemm_mod=None,
) -> dict:
    """Lockstep eager DeepGEMM CUBIN prewarm before Step 0 (eliminates cuKernelGetFunction × DeepEP deadlock).

    Synchronizes all ranks via `torch.distributed.barrier()` in 2 node-friendly phases:
      - Phase 1: `local_rank == 0` compiles/loads all reachable CUBINs into the node-local disk cache once
        (zero 8-way nvcc CPU contention on cold cache).
      - Phase 2: `local_rank != 0` loads all CUBINs from the warm node-local disk cache into each process's
        in-memory `KernelRuntimeCache` (~0.4 s) BEFORE any persistent `DeepEP` NVLink kernel launches.
    """
    import time

    if os.environ.get("MILES_MOE_B300_V4_PREWARM_DEEPGEMM", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return {"enabled": False}

    if device is None:
        if not torch.cuda.is_available():
            return {"enabled": False, "reason": "no_cuda"}
        device = torch.device("cuda", torch.cuda.current_device())

    moe_specs, dense_shapes = _extract_model_deepgemm_shapes(model_or_chunks)
    chunk_mpad = int(os.environ.get("MILES_MOE_B300_V4_CHUNK_MPAD", "0") or "0")
    max_chunks = int(os.environ.get("MILES_MOE_B300_V4_MAX_CHUNKS", "4") or "4")
    include_dense = any(
        os.environ.get(k, "0").strip().lower() in ("1", "true", "yes", "on")
        for k in (
            "MILES_DSV41_B300_DENSE_MXFP8",
            "MILES_DSV41_B300_DENSE_MXFP8_EXTRA",
            "MILES_DSV41_B300_O_GROUP_MXFP8",
            "MILES_DSV41_B300_SHARED_EXPERT_MXFP8",
        )
    )
    dense_use_psum = (
        os.environ.get("MILES_MOE_B300_V4", "0").strip().lower() in ("1", "true", "yes", "on")
        or os.environ.get("MILES_DSV41_B300_DENSE_MXFP8_V4", "0").strip().lower() in ("1", "true", "yes", "on")
    )

    dist_mod = torch.distributed
    dist_init = bool(dist_mod.is_available() and dist_mod.is_initialized())
    if dist_init:
        if "LOCAL_RANK" in os.environ:
            local_rank = int(os.environ["LOCAL_RANK"])
        else:
            local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", "8") or "8")
            local_rank = dist_mod.get_rank() % max(1, local_ws)
    else:
        local_rank = 0

    t0 = time.perf_counter()
    stats: dict = {"enabled": True}

    def _do_local() -> dict:
        return _run_local_deepgemm_prewarm(
            moe_specs,
            dense_shapes,
            chunk_mpad=chunk_mpad,
            max_chunks=max_chunks,
            device=device,
            deep_gemm_mod=deep_gemm_mod,
            include_dense=include_dense,
            dense_use_psum=dense_use_psum,
        )

    if dist_init:
        dist_mod.barrier()
        if local_rank == 0:
            stats.update(_do_local())
        dist_mod.barrier()
        if local_rank != 0:
            stats.update(_do_local())
        dist_mod.barrier()
    else:
        stats.update(_do_local())

    elapsed = time.perf_counter() - t0
    stats["elapsed_s"] = elapsed
    stats["local_rank"] = local_rank
    if (not dist_init) or dist_mod.get_rank() == 0:
        print(
            f"[W26-C DeepGEMM Prewarm] done in {elapsed:.2f}s | "
            f"moe={moe_specs} g={stats.get('group_sizes', [])} "
            f"m_grp={stats.get('m_grouped_calls', 0)} k_grp={stats.get('k_grouped_calls', 0)} "
            f"dense_nt={stats.get('dense_nt_calls', 0)} dense_kgrp={stats.get('dense_kgrp_calls', 0)}",
            flush=True,
        )
    return stats
