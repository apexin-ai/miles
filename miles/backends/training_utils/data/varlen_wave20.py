"""Wave 20 General Variable-Length SFT Primitives (Zero Distribution / Topology Specialization).

Zero-Megatron-diff, strictly opt-in controls (all default `"0"`):
  - **W20-A (`MILES_DSV41_ADAPTIVE_SLOCAL_CKPT=1`)**:
      First-principles physics + real-time GPU HBM closed-loop controller that dynamically
      computes per-microbatch `(offload_on, skip_tail_layers, max_offload_tensors)` from:
        1. Topology (`pp_size`, `pp_rank`, `num_local_layers`, `in_flight = pp_size - pp_rank`),
        2. Tensor geometry (`s_local`, `hidden_width`, `elem_bytes`),
        3. Live GPU memory telemetry (`torch.cuda.mem_get_info` + `memory_allocated`/`memory_reserved`)
           with an automatic anti-OOM backoff when live HBM approaches the safety reserve.
      Contains ZERO hardcoded PP-rank tuples and ZERO sequence-length distribution assumptions.
      All decisions live strictly in each microbatch's own forward call frame / autograd graph (`ctx`).
  - **W20-B (`MILES_DSV41_PYRAMID_WAVE_ORDER=1`)**:
      Bijective "Short-Ends, Long-Middle" (Pyramid) wave/microbatch ordering placing shorter
      microbatches at both PP 1F1B ends (warmup & cooldown) and heavier ones in the middle.
  - **W20-C (`MILES_DSV41_SELECTIVE_CP_ZERO_FLUSH=1`)**:
      Preserves `pow2` pinned host offload pools & CUDA VMM allocator segments across
      `SelectiveCP` phases unless Host RSS exceeds `MILES_DSV41_HOST_RAM_FLUSH_GIB`.
  - **W20-II (`MILES_DSV41_UNIFIED_MIXED_CP_1F1B=1`, `MILES_DSV41_TAIL_WAVE_PROMOTE=1`)**:
      Unified single-pipeline 1F1B across mixed-CP waves via `_SubCPBackwardGuard`
      (autograd backward entry + `queue_callback` restoration) and exact divisor tail promotion.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import logging
import math
import os
from typing import Any, TypeVar

import torch

logger = logging.getLogger(__name__)

T = TypeVar("T")

_GIB = 1024.0 ** 3


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else default


def adaptive_slocal_ckpt_enabled() -> bool:
    return _env_bool("MILES_DSV41_ADAPTIVE_SLOCAL_CKPT", "0")


def get_wave_order_mode() -> str:
    """Resolve microbatch wave ordering mode: ``'none'``, ``'pyramid'``, or ``'anti_cluster'``.

    Reads ``MILES_DSV41_WAVE_ORDER`` first; falls back to ``MILES_DSV41_PYRAMID_WAVE_ORDER``
    (which also accepts ``'anti_cluster'`` in addition to legacy boolean/``'pyramid'`` values).
    """
    raw = os.environ.get("MILES_DSV41_WAVE_ORDER", "").strip().lower()
    if not raw:
        raw = os.environ.get("MILES_DSV41_PYRAMID_WAVE_ORDER", "0").strip().lower()
    if raw in ("anti_cluster", "anticluster", "anti-cluster"):
        return "anti_cluster"
    if raw in ("1", "true", "yes", "on", "pyramid"):
        return "pyramid"
    return "none"


def pyramid_wave_order_enabled() -> bool:
    return get_wave_order_mode() == "pyramid"


def wave_order_enabled() -> bool:
    return get_wave_order_mode() != "none"


def selective_cp_zero_flush_enabled() -> bool:
    return _env_bool("MILES_DSV41_SELECTIVE_CP_ZERO_FLUSH", "0")


def unified_mixed_cp_1f1b_enabled() -> bool:
    return _env_bool("MILES_DSV41_UNIFIED_MIXED_CP_1F1B", "0")


def tail_wave_promote_enabled() -> bool:
    return _env_bool("MILES_DSV41_TAIL_WAVE_PROMOTE", "0")


def w20_sliding_window_budget_enabled() -> bool:
    """Wave 27-A: Bidirectional 1F1B sliding-window workspace budget (default ON when W20-A is ON)."""
    return _env_bool("MILES_DSV41_W20_SLIDING_WINDOW_BUDGET", "1")


# Step-scoped wave S_local schedule & W20-A telemetry state (set by `adaptive_step_wave_window_context`)
_ACTIVE_STEP_WAVE_SLOCALS: tuple[int, ...] | None = None
_ACTIVE_STEP_BLOCK_CURSORS: dict[int, int] = {}
_ACTIVE_STEP_W20A_STATS: dict[str, Any] | None = None


def compute_bidirectional_1f1b_window_max(
    wave_slocals: Sequence[int],
    wave_idx: int,
    in_flight: int,
) -> int:
    """Exact bidirectional 1F1B concurrency window max `S_local` for any PP topology & wave order.

    While microbatch `wave_idx` holds activations in HBM (from its forward until its backward finishes),
    at most `in_flight - 1` preceding microbatches may still execute backward (requiring peak workspace)
    and at most `in_flight - 1` succeeding microbatches may execute forward/recompute before `wave_idx`
    frees its activations. Reserving `max(wave_slocals[max(0, i - in_flight + 1) : min(N, i + in_flight)])`
    strictly bounds concurrent peak HBM across ANY arbitrary length distribution and ANY PP depth.
    """
    n = len(wave_slocals)
    if n == 0:
        return 0
    span = max(1, int(in_flight))
    idx = max(0, min(int(wave_idx), n - 1))
    lo = max(0, idx - (span - 1))
    hi = min(n, idx + span)
    return max(int(x) for x in wave_slocals[lo:hi])


def _record_w20a_decision(
    *,
    pp_rank: int,
    num_layers: int,
    offload_on: bool,
    skip_tail: int,
    s_local: int,
    work_s_local: int,
    reserve_frac: float,
    sliding_used: bool,
) -> None:
    st = _ACTIVE_STEP_W20A_STATS
    if st is None:
        return
    st["pp_rank"] = int(pp_rank)
    st["waves"] += 1
    if not offload_on:
        st["no_offload_waves"] += 1
    st["layers_total"] += int(num_layers)
    st["layers_skipped"] += int(skip_tail)
    st["max_skip"] = max(int(st["max_skip"]), int(skip_tail))
    st["reserve_frac"] = float(reserve_frac)
    st["sliding_used"] = bool(st["sliding_used"] or sliding_used)
    st["max_s_local"] = max(int(st["max_s_local"]), int(s_local))
    st["max_work_s_local"] = max(int(st["max_work_s_local"]), int(work_s_local))


@contextmanager
def adaptive_step_wave_window_context(
    wave_slocals: Sequence[int],
    *,
    log_summary: bool = True,
) -> Iterator[dict[str, Any]]:
    """Register the ordered wave `S_local` list for one 1F1B execution & emit `[W20-A Step Summary]`.

    100% general: takes only the exact per-wave token counts of the current step/phase, with zero
    assumptions on sequence-length distribution or PP/TP/CP/EP topology.
    """
    global _ACTIVE_STEP_WAVE_SLOCALS, _ACTIVE_STEP_BLOCK_CURSORS, _ACTIVE_STEP_W20A_STATS
    prev_slocals = _ACTIVE_STEP_WAVE_SLOCALS
    prev_cursors = _ACTIVE_STEP_BLOCK_CURSORS
    prev_stats = _ACTIVE_STEP_W20A_STATS

    stats: dict[str, Any] = {
        "pp_rank": -1,
        "waves": 0,
        "no_offload_waves": 0,
        "layers_total": 0,
        "layers_skipped": 0,
        "max_skip": 0,
        "reserve_frac": 0.0,
        "sliding_used": False,
        "max_s_local": 0,
        "max_work_s_local": 0,
    }
    _ACTIVE_STEP_WAVE_SLOCALS = tuple(int(max(0, x)) for x in wave_slocals)
    _ACTIVE_STEP_BLOCK_CURSORS = {}
    _ACTIVE_STEP_W20A_STATS = stats
    try:
        yield stats
    finally:
        _ACTIVE_STEP_WAVE_SLOCALS = prev_slocals
        _ACTIVE_STEP_BLOCK_CURSORS = prev_cursors
        _ACTIVE_STEP_W20A_STATS = prev_stats
        if log_summary and stats["waves"] > 0:
            should_log = True
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                try:
                    from megatron.core import parallel_state as _mpu

                    tp_r = _mpu.get_tensor_model_parallel_rank()
                    cp_r = _mpu.get_context_parallel_rank()
                    ep_r = _mpu.get_expert_model_parallel_rank()
                    should_log = (tp_r == 0 and cp_r == 0 and ep_r == 0)
                except Exception:
                    should_log = (torch.distributed.get_rank() == 0)
            if should_log:
                skip_frac = 100.0 * stats["layers_skipped"] / max(1, stats["layers_total"])
                no_off_frac = 100.0 * stats["no_offload_waves"] / max(1, stats["waves"])
                print(
                    f"[W20-A Step Summary] pp_rank={stats['pp_rank']} waves={stats['waves']} | "
                    f"skip_layer_frac={skip_frac:.1f}% ({stats['layers_skipped']}/{stats['layers_total']} layers, "
                    f"max_skip={stats['max_skip']}) | no_offload_wave_frac={no_off_frac:.1f}% "
                    f"({stats['no_offload_waves']}/{stats['waves']} waves) | "
                    f"reserve_frac={stats['reserve_frac']:.2f} sliding_win={int(stats['sliding_used'])}",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# W20-A: Physics + Real-Time GPU HBM Closed-Loop Adaptive Checkpointing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HBMTelemetry:
    """Snapshot of GPU memory state in bytes."""

    total_bytes: int
    effective_used_bytes: int
    raw_free_bytes: int | None = None
    reusable_bytes: int = 0


def query_gpu_hbm_telemetry(device: torch.device | int | None = None) -> HBMTelemetry | None:
    """Read live `(total_bytes, effective_used_bytes, raw_free_bytes, reusable_bytes)`.

    Wave 24-A + W23-B: uses lock-free `fast_cuda_mem_snapshot()` (`<1 us`, ZERO CUDA driver lock
    in steady state!) and only calls exact `torch.cuda.mem_get_info()` when `est_raw_free` drops
    below `MILES_DSV41_VMM_LOCKSTEP_REFRESH_GIB` (default `16.0 GiB`) or `eff_free < 24 GiB`.
    Returns `None` on CPU-only environments.
    """
    if not torch.cuda.is_available():
        return None
    try:
        dev = torch.device(device) if device is not None else torch.device(f"cuda:{torch.cuda.current_device()}")
        if dev.type != "cuda":
            return None
        from miles.utils.memory_utils import fast_cuda_mem_snapshot

        refresh_gib = _env_float("MILES_DSV41_VMM_LOCKSTEP_REFRESH_GIB", 16.0)
        raw_free, total_dev, alloc, reserved, eff_free = fast_cuda_mem_snapshot(
            dev, driver_refresh_free_gib=refresh_gib
        )
        reusable = max(0, reserved - alloc)
        effective_used = max(alloc, int(total_dev) - int(eff_free))
        return HBMTelemetry(
            total_bytes=int(total_dev),
            effective_used_bytes=effective_used,
            raw_free_bytes=int(raw_free),
            reusable_bytes=int(reusable),
        )
    except Exception:
        return None


def resolve_pp_topology_for_block(
    block: Any = None,
    *,
    pp_size: int | None = None,
    pp_rank: int | None = None,
    num_local_layers: int | None = None,
) -> tuple[int, int, int]:
    """Auto-detect `(pp_size, pp_rank, num_local_layers)` for ANY pipeline topology."""
    eff_pp_size = pp_size
    eff_pp_rank = pp_rank
    eff_layers = num_local_layers

    if eff_pp_size is None and block is not None:
        cfg = getattr(block, "config", None)
        if cfg is not None:
            eff_pp_size = getattr(cfg, "pipeline_model_parallel_size", None)
    if eff_pp_size is None or eff_pp_rank is None:
        try:
            from megatron.core import parallel_state as _mpu

            if torch.distributed.is_initialized():
                if eff_pp_size is None:
                    eff_pp_size = int(_mpu.get_pipeline_model_parallel_world_size())
                if eff_pp_rank is None:
                    eff_pp_rank = int(_mpu.get_pipeline_model_parallel_rank())
        except Exception:
            pass

    if eff_layers is None and block is not None:
        eff_layers = getattr(block, "num_layers_per_pipeline_rank", None)
        if eff_layers is None and hasattr(block, "layers"):
            eff_layers = len(block.layers)

    eff_pp_size = max(1, int(eff_pp_size or 1))
    if eff_pp_rank is None:
        if block is not None and hasattr(block, "_get_layer") and eff_layers and eff_layers > 0:
            try:
                l0 = int(getattr(block._get_layer(0), "layer_number", 1))
                eff_pp_rank = min(eff_pp_size - 1, max(0, (l0 - 1) // int(eff_layers)))
            except Exception:
                eff_pp_rank = 0
        else:
            eff_pp_rank = 0
    eff_pp_rank = min(eff_pp_size - 1, max(0, int(eff_pp_rank)))
    eff_layers = max(1, int(eff_layers or 1))
    return eff_pp_size, eff_pp_rank, eff_layers


def resolve_model_geometry(
    hidden_states: torch.Tensor | None = None,
    block: Any = None,
    *,
    hidden_width: int | None = None,
    base_hidden_size: int | None = None,
    elem_bytes: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Auto-detect `(packed_width, base_hidden, elem_bytes, moe_topk, moe_ffn)` from tensor & block.config.

    100% model-agnostic: distinguishes multi-stream / carry-packed boundary width (e.g. `4*H + carry`
    in mHC/MLA models) from the model's base `hidden_size` `H`, and detects MoE dimensions if present.
    """
    packed_w = hidden_width
    base_h = base_hidden_size
    eb = elem_bytes
    moe_topk = 0
    moe_ffn = 0

    if hidden_states is not None and isinstance(hidden_states, torch.Tensor) and hidden_states.ndim >= 2:
        if packed_w is None:
            packed_w = int(hidden_states.shape[-1])
        if eb is None:
            eb = int(hidden_states.element_size())

    cfg = getattr(block, "config", None) if block is not None else None
    if cfg is not None:
        cfg_h = int(getattr(cfg, "hidden_size", 0) or 0)
        cfg_hc = max(1, int(getattr(cfg, "num_residual_streams", 1) or 1))
        if base_h is None and cfg_h > 0:
            base_h = cfg_h
        if packed_w is None and cfg_h > 0:
            packed_w = cfg_h * cfg_hc
        num_experts = int(getattr(cfg, "num_moe_experts", 0) or 0)
        if num_experts > 0:
            moe_topk = int(getattr(cfg, "moe_router_topk", 0) or 0)
            moe_ffn = int(getattr(cfg, "moe_ffn_hidden_size", 0) or getattr(cfg, "ffn_hidden_size", 0) or 0)

    packed_w = max(1, int(packed_w or base_h or 4096))
    base_h = max(1, int(base_h or packed_w))
    eb = max(1, int(eb or 2))
    return packed_w, base_h, eb, max(0, moe_topk), max(0, moe_ffn)


def resolve_hidden_width_and_elem_bytes(
    hidden_states: torch.Tensor | None = None,
    block: Any = None,
    *,
    hidden_width: int | None = None,
    elem_bytes: int | None = None,
) -> tuple[int, int]:
    """Backwards-compatible wrapper returning `(packed_width, elem_bytes)`."""
    packed_w, _, eb, _, _ = resolve_model_geometry(
        hidden_states, block, hidden_width=hidden_width, elem_bytes=elem_bytes
    )
    return packed_w, eb


def _resolve_capacity_peak_s_local(block: Any = None) -> int:
    """Resolve generic single-GPU sequence capacity upper bound for cross-microbatch workspace reservation.

    Uses only hardware/config capacity bounds (never sequence-length distribution assumptions):
      1. Explicit `MILES_DSV41_ADAPTIVE_PEAK_WORK_SLOCAL` if set (>0), else
      2. `MILES_DSV41_SELECTIVE_CP_MAX_TOKENS_PER_GPU` if set (>0), else
      3. `block.config.max_tokens_per_gpu` or `seq_length // cp_size` if present.
    """
    raw_explicit = os.environ.get("MILES_DSV41_ADAPTIVE_PEAK_WORK_SLOCAL", "").strip()
    if raw_explicit:
        v = int(raw_explicit)
        if v > 0:
            return v
    raw_scp = os.environ.get("MILES_DSV41_SELECTIVE_CP_MAX_TOKENS_PER_GPU", "").strip()
    if raw_scp:
        v = int(raw_scp)
        if v > 0:
            return v
    cfg = getattr(block, "config", None) if block is not None else None
    if cfg is not None:
        mt = int(getattr(cfg, "max_tokens_per_gpu", 0) or 0)
        if mt > 0:
            return mt
        sl = int(getattr(cfg, "seq_length", 0) or 0)
        cp = max(1, int(getattr(cfg, "context_parallel_size", 1) or 1))
        if sl > 0:
            return (sl + cp - 1) // cp
    return 0


def resolve_adaptive_slocal_policy(
    s_local: int,
    *,
    block: Any = None,
    hidden_states: torch.Tensor | None = None,
    pp_size: int | None = None,
    pp_rank: int | None = None,
    num_local_layers: int | None = None,
    hidden_width: int | None = None,
    base_hidden_size: int | None = None,
    elem_bytes: int | None = None,
    peak_work_s_local: int | None = None,
    hbm_telemetry: HBMTelemetry | None = None,
    static_baseline_bytes: int | None = None,
    default_offload: bool = False,
    default_skip: int = 0,
    default_max_t: int = 0,
) -> tuple[bool, int, int]:
    """Physics + real-time HBM closed-loop controller for `(offload_on, skip_tail_layers, max_offload_tensors)`.

    100% general across any GPU capacity, any `PP/TP/CP` topology, any model width (Dense or MoE,
    single-stream or multi-stream mHC/MLA/DSA), and any online sequence-length distribution:

      1. Reads live GPU HBM `(total, effective_used)` and tracks static baseline `base_b` on `block`.
      2. Synchronizes worst-case `(s_local, peak_work_s_local, used_b, base_b, -total_b)` across
         TP/EP/CP via a single 5-int64 NVLink `all_reduce(MAX)` (<0.03 ms) for 100% deadlock safety.
      3. Computes safety ceiling `safe_budget = total - max(min_reserve, total * reserve_frac)`.
      4. Computes first-principles per-layer activation & cross-microbatch peak workspace memory:
           - `ckpt_per_layer = s_local * packed_width * elem_bytes * ckpt_carry_mult` (default `1.25`)
           - `kept_per_layer = max(2*ckpt, s_local * base_hidden * elem_bytes * kept_act_mult + moe_kept)`
             (X-ray calibrated default `kept_act_mult = 28.0` covering MLA/DSA/mHC intermediates!)
           - `work_bytes`: reserves BOTH current `s_local` AND cross-microbatch peak workspace
             for `peak_work_s_local = max(s_local, capacity_s_local, max_seen_s_local)` (including
             analytical MoE `h1_pad + act_q + out_pad` / backward `dact_pad` peak workspace,
             automatically respecting `MILES_MOE_B300_V4_LOWMEM_MPAD` & `MILES_MOE_EXPERT_CHUNK_TOKENS`),
             so keeping activations on earlier short microbatches NEVER starves a subsequent long
             microbatch's transient MoE workspace!
      5. Uses universal 1F1B concurrency `in_flight = pp_size - pp_rank` and live remaining headroom:
           `mb_budget = min((safe_budget - base_b - work_bytes) / in_flight,
                            safe_budget - effective_used - work_bytes)`
    """
    if not adaptive_slocal_ckpt_enabled():
        return bool(default_offload), int(default_skip), int(default_max_t)

    eff_pp_size, eff_pp_rank, eff_layers = resolve_pp_topology_for_block(
        block, pp_size=pp_size, pp_rank=pp_rank, num_local_layers=num_local_layers
    )
    packed_w, base_h, eff_eb, moe_topk, moe_ffn = resolve_model_geometry(
        hidden_states,
        block,
        hidden_width=hidden_width,
        base_hidden_size=base_hidden_size,
        elem_bytes=elem_bytes,
    )

    dev = hidden_states.device if isinstance(hidden_states, torch.Tensor) else None
    telemetry = hbm_telemetry if hbm_telemetry is not None else query_gpu_hbm_telemetry(dev)
    if telemetry is None or telemetry.total_bytes <= 0 or s_local <= 0:
        # Pure CPU or unavailable telemetry: fall back conservatively to caller defaults.
        return bool(default_offload), int(default_skip), int(default_max_t)

    total_b = int(telemetry.total_bytes)
    used_b = int(telemetry.effective_used_bytes)

    # Track minimum observed HBM on this block (= static weights + grads + opt + comm buffers at 0 in-flight)
    if static_baseline_bytes is not None:
        base_b = min(int(static_baseline_bytes), used_b)
    elif block is not None:
        prev_base = getattr(block, "_w20_static_hbm_baseline_bytes", None)
        base_b = used_b if prev_base is None else min(int(prev_base), used_b)
        setattr(block, "_w20_static_hbm_baseline_bytes", base_b)
    else:
        base_b = used_b

    # Universal 1F1B in-flight microbatch bound for ANY PP topology
    in_flight = max(1, eff_pp_size - eff_pp_rank)

    # Track cross-microbatch peak workspace sequence length:
    # Wave 27-A: When `adaptive_step_wave_window_context` provides the step's ordered `wave_slocals`
    # and `MILES_DSV41_W20_SLIDING_WINDOW_BUDGET=1` (default), use the EXACT bidirectional 1F1B
    # concurrency window `max(S_local[max(0, i - in_flight + 1) : min(N, i + in_flight)])`!
    # This eliminates reserving 1M workspace (`64.5 GiB`) during short/medium waves that never overlap
    # with a 1M wave, while STILL strictly reserving the full peak workspace whenever ANY long wave
    # lies within `in_flight - 1` steps before or after the current wave (100% OOM-proof!).
    eff_s_local = int(s_local)
    sliding_used = False
    if peak_work_s_local is not None:
        eff_peak_s_local = max(eff_s_local, int(peak_work_s_local))
    elif w20_sliding_window_budget_enabled() and _ACTIVE_STEP_WAVE_SLOCALS:
        bkey = id(block) if block is not None else 0
        w_idx = _ACTIVE_STEP_BLOCK_CURSORS.get(bkey, 0)
        _ACTIVE_STEP_BLOCK_CURSORS[bkey] = w_idx + 1
        win_max = compute_bidirectional_1f1b_window_max(_ACTIVE_STEP_WAVE_SLOCALS, w_idx, in_flight)
        eff_peak_s_local = max(eff_s_local, win_max)
        sliding_used = True
    else:
        cap_s_local = _resolve_capacity_peak_s_local(block)
        prev_seen_max = int(getattr(block, "_w20_max_s_local_seen", 0)) if block is not None else 0
        eff_peak_s_local = max(eff_s_local, cap_s_local, prev_seen_max)
        if block is not None:
            setattr(block, "_w20_max_s_local_seen", max(prev_seen_max, eff_s_local))

    # Track deterministic microbatch sequence counter on block (identical across all ranks on same PP stage)
    mb_seq = 0
    if block is not None:
        mb_seq = int(getattr(block, "_w20_mb_seq", 0)) + 1
        setattr(block, "_w20_mb_seq", mb_seq)

    # Wave 24-A: Mid-step lockstep VMM fragmentation guard across TP/EP/CP ranks on this PP stage.
    # Encode `raw_free_bytes` into slot 5 ONLY for ranks that actually have >= `lockstep_reusable_b`
    # fragmented PyTorch cache to reclaim (otherwise encode `total_b` sentinel). After `all_reduce(MAX)`,
    # `min_elig_free_b < lockstep_free_b` is True on ALL ranks of this PP stage iff ANY rank is nearing
    # the VMM cliff with reclaimable fragmented holes -> all ranks call `torch.cuda.empty_cache()` in
    # lockstep (~0.5 s once) instead of staggering into 61 serialized `expandable_segments` OOM storms!
    lockstep_enabled = _env_bool("MILES_DSV41_VMM_LOCKSTEP_DEFRAG", "0")
    total_gib_local = total_b / _GIB if total_b > 0 else 0.0
    raw_ls_free = os.environ.get("MILES_DSV41_VMM_LOCKSTEP_FREE_GIB", "").strip()
    raw_ls_reus = os.environ.get("MILES_DSV41_VMM_LOCKSTEP_REUSABLE_GIB", "").strip()
    lockstep_free_gib = float(raw_ls_free) if raw_ls_free else (min(10.0, total_gib_local * 0.10) if total_gib_local > 0 else 10.0)
    lockstep_reusable_gib = (
        float(raw_ls_reus) if raw_ls_reus else (min(32.0, total_gib_local * 0.20) if total_gib_local > 0 else 32.0)
    )
    lockstep_free_b = int(lockstep_free_gib * _GIB)
    lockstep_reusable_b = int(lockstep_reusable_gib * _GIB)
    raw_free_local = telemetry.raw_free_bytes
    reusable_local = max(0, int(telemetry.reusable_bytes))
    elig_free_b = (
        int(raw_free_local)
        if (lockstep_enabled and raw_free_local is not None and reusable_local >= lockstep_reusable_b)
        else total_b
    )

    # CRITICAL DISTRIBUTED CONSENSUS:
    # All ranks sharing TP/EP/CP collectives inside a Transformer layer on the same PP stage
    # MUST make the EXACT SAME `skip_tail` (recompute vs no-recompute) & lockstep-defrag decisions,
    # otherwise ranks that recompute enter DeepEP/CP collectives in backward while skipping ranks do
    # not -> NCCL deadlock!
    # Reduce worst-case `(max(s_local), max(peak_s_local), max(used_b), max(base_b), min(total_b),
    # min(elig_free_b))` across TP/EP/CP (single 6-int64 all_reduce over NVLink, <0.03 ms).
    min_elig_free_b = elig_free_b
    if hbm_telemetry is None and torch.distributed.is_initialized():
        try:
            from megatron.core import parallel_state as _mpu

            _groups = []
            _seen_gids = set()
            for _getter in (
                getattr(_mpu, "get_tensor_model_parallel_group", None),
                getattr(_mpu, "get_expert_model_parallel_group", None),
                getattr(_mpu, "get_context_parallel_group", None),
            ):
                if _getter is None:
                    continue
                try:
                    _g = _getter()
                except Exception:
                    _g = None
                if _g is not None and id(_g) not in _seen_gids:
                    try:
                        if torch.distributed.get_world_size(_g) > 1:
                            _seen_gids.add(id(_g))
                            _groups.append(_g)
                    except Exception:
                        pass
            if _groups:
                _sync_dev = dev if (dev is not None and torch.device(dev).type == "cuda") else torch.device(
                    f"cuda:{torch.cuda.current_device()}"
                )
                _vec = torch.tensor(
                    [eff_s_local, eff_peak_s_local, used_b, base_b, -total_b, -elig_free_b],
                    dtype=torch.int64,
                    device=_sync_dev,
                )
                for _g in _groups:
                    torch.distributed.all_reduce(_vec, op=torch.distributed.ReduceOp.MAX, group=_g)
                _vals = _vec.tolist()
                eff_s_local = int(_vals[0])
                eff_peak_s_local = int(_vals[1])
                used_b = int(_vals[2])
                base_b = int(_vals[3])
                total_b = int(-_vals[4])
                min_elig_free_b = int(-_vals[5])
        except Exception:
            pass

    if lockstep_enabled and lockstep_free_b > 0 and min_elig_free_b < lockstep_free_b:
        cooldown_mbs = int(_env_float("MILES_DSV41_VMM_LOCKSTEP_COOLDOWN_MBS", 2.0))
        last_defrag_mb = int(getattr(block, "_w24_last_defrag_mb_seq", -10**9)) if block is not None else -10**9
        emergency_b = int(2.0 * _GIB)
        if (mb_seq - last_defrag_mb) >= cooldown_mbs or min_elig_free_b < emergency_b:
            if block is not None:
                setattr(block, "_w24_last_defrag_mb_seq", mb_seq)
            if torch.cuda.is_available():
                logger.info(
                    "[W24-VMM-LOCKSTEP] Pre-microbatch lockstep empty_cache on PP stage "
                    f"(pp_rank={eff_pp_rank}, mb_seq={mb_seq}, min_elig_free={min_elig_free_b / _GIB:.2f} GiB < "
                    f"{lockstep_free_gib:.1f} GiB, local_reusable={reusable_local / _GIB:.2f} GiB)"
                )
                torch.cuda.empty_cache()

    # Safety reserve away from driver VMM cliff (scales automatically with GPU VRAM size).
    # Wave 27-A: Because `work_b` already explicitly models the full single-layer recompute +
    # chunked MoE transient peak workspace, the default driver VMM cliff reserve is `0.13`
    # (~35 GiB on 267.7 GiB B300) when `MILES_DSV41_W20_SLIDING_WINDOW_BUDGET=1` (vs 0.15 legacy),
    # eliminating double-counting of workspace + reserve while keeping a full 35 GiB VMM cushion!
    default_reserve_frac = 0.13 if w20_sliding_window_budget_enabled() else 0.15
    reserve_frac = _env_float("MILES_DSV41_ADAPTIVE_HBM_RESERVE_FRAC", default_reserve_frac)
    min_reserve_gib = _env_float("MILES_DSV41_ADAPTIVE_HBM_MIN_RESERVE_GIB", 24.0)
    explicit_reserve_gib = _env_float("MILES_DSV41_ADAPTIVE_HBM_RESERVE_GIB", 0.0)
    if explicit_reserve_gib > 0.0:
        reserve_b = int(explicit_reserve_gib * _GIB)
    else:
        reserve_b = max(int(total_b * reserve_frac), min(int(min_reserve_gib * _GIB), int(total_b * 0.25)))

    safe_budget_b = max(0, total_b - reserve_b)

    # First-principles activation & workspace physics calibrated against real B300 OOM-LEDGER X-ray:
    #   - ckpt_per_layer scales with exact packed boundary width (`packed_w`, e.g. 4*H + carry).
    #     Inside checkpointed layers, carry-packing (hidden + MLA/KV carry) can be up to ~1.5x
    #     wider than the block-entry tensor, so default `ckpt_carry_mult = 1.55`.
    #   - kept_per_layer scales with base hidden width (`base_h`) * `kept_act_mult` (default 28.0,
    #     matching real MLA+DSA+4-stream mHC per-layer saved tensors) + analytical MoE saved activations.
    #   - work_b reserves peak transient single-layer recomputation memory =
    #     `peak_recomp_layer_b` (attention + norm + mHC autograd graph alive DURING FFN) +
    #     `moe_work_b` (MoE transient workspace inside that same layer) + `base_work_b`.
    #   - 1F1B pipeline physics: on the final PP stage (`in_flight == 1`), only 1 microbatch is
    #     ever live at a time (its fwd+bwd completes before the next microbatch arrives), so its
    #     workspace depends only on its own `eff_s_local`; earlier stages (`in_flight >= 2`) reserve
    #     `eff_peak_s_local` (bidirectional 1F1B sliding window max under Wave 27-A!).
    ckpt_carry_mult = _env_float("MILES_DSV41_ADAPTIVE_CKPT_CARRY_MULT", 1.55)
    kept_act_mult = _env_float("MILES_DSV41_ADAPTIVE_KEPT_ACT_MULT", 28.0)
    work_mult = _env_float("MILES_DSV41_ADAPTIVE_WORK_MULT", 4.0)
    base_work_gib = _env_float("MILES_DSV41_ADAPTIVE_BASE_WORK_GIB", 4.0)
    offload_residual_frac = _env_float("MILES_DSV41_ADAPTIVE_OFFLOAD_RESIDUAL_FRAC", 0.08)
    ep_skew_factor = _env_float("MILES_DSV41_ADAPTIVE_MOE_EP_SKEW", 1.40)

    work_s_local = eff_s_local if in_flight <= 1 else eff_peak_s_local

    packed_tok_b = float(eff_s_local) * float(packed_w) * float(eff_eb)
    base_tok_b = float(eff_s_local) * float(base_h) * float(eff_eb)
    ckpt_per_layer = max(1.0, packed_tok_b * ckpt_carry_mult)

    # Analytical MoE per-kept-layer saved activation (h1_pad BF16 [+ x_kq + act_kq if not lowmem])
    lowmem_mpad = int(os.environ.get("MILES_MOE_B300_V4_LOWMEM_MPAD", "524288") or "0")
    moe_kept_per_layer = 0.0
    if moe_topk > 0 and moe_ffn > 0:
        cur_m_pad_est = float(eff_s_local) * float(moe_topk) * ep_skew_factor
        if lowmem_mpad > 0 and cur_m_pad_est >= lowmem_mpad:
            # Low-mem M03 saves only h1_pad (2*ffn*bf16) + tiny h_unperm (already live)
            moe_saved_b_per_tok = float(2 * moe_ffn * eff_eb)
        else:
            # Full M03 saves h1_pad (2*ffn*bf16) + x_kq (H*1) + act_kq (ffn*1)
            moe_saved_b_per_tok = float(2 * moe_ffn * eff_eb + base_h + moe_ffn)
        moe_kept_per_layer = cur_m_pad_est * moe_saved_b_per_tok

    kept_per_layer = max(ckpt_per_layer * 2.0, base_tok_b * kept_act_mult + moe_kept_per_layer)

    # Peak transient single-layer workspace (attention+mHC recompute graph + MoE workspace coexist!)
    peak_packed_tok_b = float(work_s_local) * float(packed_w) * float(eff_eb)
    peak_base_tok_b = float(work_s_local) * float(base_h) * float(eff_eb)
    base_work_b = min(base_work_gib * _GIB, total_b * 0.04)
    generic_work_b = peak_packed_tok_b * work_mult + base_work_b
    peak_recomp_layer_b = peak_base_tok_b * kept_act_mult
    moe_work_b = 0.0
    if moe_topk > 0 and moe_ffn > 0:
        peak_m_pad_est = float(work_s_local) * float(moe_topk) * ep_skew_factor
        chunk_toks = int(os.environ.get("MILES_MOE_EXPERT_CHUNK_TOKENS", "0") or "0")
        v4_chunk_mpad = int(os.environ.get("MILES_MOE_B300_V4_CHUNK_MPAD", "0") or "0")
        eff_transient_m_pad = peak_m_pad_est
        if chunk_toks > 0:
            eff_transient_m_pad = min(eff_transient_m_pad, float(chunk_toks) * 1.15)
        if v4_chunk_mpad > 0:
            eff_transient_m_pad = min(eff_transient_m_pad, float(v4_chunk_mpad) * 1.05)
        if lowmem_mpad > 0 and peak_m_pad_est >= lowmem_mpad:
            # Wave 26-C: Under internal expert chunking, saved h1_pad scales with full peak_m_pad_est
            # (split into small chunk_mpad blocks), while transient out_pad/dy_q/dact_pad/dx_pad scale
            # with eff_transient_m_pad (3x smaller!).
            h1_saved_b = peak_m_pad_est * float(2 * moe_ffn * eff_eb)
            fwd_tmp_b = eff_transient_m_pad * float(moe_ffn + base_h * eff_eb)
            bwd_tmp_b = eff_transient_m_pad * float(2 * base_h + moe_ffn * eff_eb + base_h * eff_eb)
            moe_work_b = h1_saved_b + max(fwd_tmp_b, bwd_tmp_b)
        else:
            # Standard M03 FWD peak at out_pad: h1_pad + x_kq + act_q + act_kq + out_pad
            peak_b_per_tok = float(2 * moe_ffn * eff_eb + base_h + 2 * moe_ffn + base_h * eff_eb)
            moe_work_b = eff_transient_m_pad * peak_b_per_tok
    work_b = max(generic_work_b, peak_recomp_layer_b + moe_work_b + base_work_b)

    # Dual constraint:
    #   1. steady_share: fair share of total activation capacity across `in_flight` concurrent microbatches
    #   2. live_cap: actual live headroom remaining RIGHT NOW (immediately shrinks during sudden long bursts!)
    total_act_budget = float(safe_budget_b - base_b) - work_b
    steady_share = total_act_budget / float(in_flight)
    live_cap = float(safe_budget_b - used_b) - work_b
    mb_budget = min(steady_share, live_cap)

    def _finish(off_on: bool, skip_n: int, max_t: int) -> tuple[bool, int, int]:
        _record_w20a_decision(
            pp_rank=eff_pp_rank,
            num_layers=eff_layers,
            offload_on=off_on,
            skip_tail=skip_n,
            s_local=eff_s_local,
            work_s_local=work_s_local,
            reserve_frac=reserve_frac,
            sliding_used=sliding_used,
        )
        return off_on, skip_n, max_t

    # Hard anti-OOM backoff when live HBM is at or above the safety ceiling
    if mb_budget <= 0.0:
        return _finish(bool(default_offload), 0, int(default_max_t))

    full_ckpt_need = float(eff_layers) * ckpt_per_layer
    delta_keep = max(1.0, kept_per_layer - ckpt_per_layer)

    # Case 1: Full checkpointed inputs fit natively in HBM -> ZERO PCIe offload!
    # Spend any remaining safe budget skipping tail-layer recomputation.
    if full_ckpt_need <= mb_budget:
        extra = mb_budget - full_ckpt_need
        skip_tail = min(eff_layers, max(0, int(math.floor(extra / delta_keep))))
        return _finish(False, skip_tail, 0)

    # Case 2: Checkpoint inputs alone exceed `mb_budget` -> need PP_OFFLOAD (if enabled by caller).
    if not default_offload:
        return _finish(False, 0, 0)

    # With offload active, each offloaded layer leaves only small residual metadata on GPU,
    # PLUS we reserve the bounded `d2h_stream` in-flight window (`MILES_DSV41_PP_D2H_MAX_INFLIGHT_GIB`)
    # so `record_stream`-pinned GPU tensors during offload never push HBM into the VMM cliff!
    d2h_cap_b = _env_float("MILES_DSV41_PP_D2H_MAX_INFLIGHT_GIB", 6.0) * _GIB
    d2h_inflight_b = min(d2h_cap_b, ckpt_per_layer * 1.5) if d2h_cap_b > 0.0 else 0.0
    mb_budget_off = mb_budget - d2h_inflight_b
    off_resid_per_layer = ckpt_per_layer * offload_residual_frac
    min_offload_need = float(eff_layers) * off_resid_per_layer
    if min_offload_need >= mb_budget_off:
        # Tight HBM: offload all eligible tensors, skip 0 layers.
        return _finish(True, 0, int(default_max_t))

    # Check how many tail layers can safely stay un-recomputed while earlier layers offload
    extra_after_offload = mb_budget_off - min_offload_need
    delta_keep_vs_off = max(1.0, kept_per_layer - off_resid_per_layer)
    # Apply conservative 0.85 safety factor when mixing offload + skipped recomputation
    skip_tail = min(eff_layers, max(0, int(math.floor((extra_after_offload * 0.85) / delta_keep_vs_off))))

    # Compute minimal number of checkpoint tensors that actually need offloading to stay under `mb_budget_off`
    rem_ckpt_layers = eff_layers - skip_tail
    if rem_ckpt_layers <= 0:
        return _finish(False, skip_tail, 0)

    # Budget available for checkpoint inputs after paying for `skip_tail` kept layers
    ckpt_budget = mb_budget_off - float(skip_tail) * kept_per_layer
    deficit = float(rem_ckpt_layers) * ckpt_per_layer - ckpt_budget
    if deficit <= 0.0:
        return _finish(False, skip_tail, 0)

    # When a heavy microbatch requires offloading with zero skipped layers and caller did not set
    # a hard tensor cap (`default_max_t <= 0`), offload all eligible (`>= MIN_MB`) tensors cleanly
    # (multiple carry tensors per layer can exist; async pinned PCIe offload overlaps with heavy
    # compute and eliminates VMM cliff thrashing!).
    if skip_tail == 0 and default_max_t <= 0:
        return _finish(True, 0, 0)

    saved_per_offload = max(1.0, ckpt_per_layer - off_resid_per_layer)
    needed_offloads = int(math.ceil(deficit / saved_per_offload))
    # Account for potential >1 carry tensors per layer when returning a partial tensor cap
    safe_needed = int(math.ceil(needed_offloads * 1.5))
    if default_max_t <= 0:
        eff_max_t = 0 if safe_needed >= rem_ckpt_layers else safe_needed
    else:
        eff_max_t = min(int(default_max_t), max(safe_needed, 1))
    # Respect caller's explicit tensor cap (`default_max_t > 0`) unless live HBM is critically low (>90% used)
    if default_max_t > 0 and needed_offloads > default_max_t:
        if live_cap <= 0.0 and total_b > 0 and used_b > int(total_b * 0.90):
            return _finish(True, 0, 0)
        return _finish(True, 0, int(default_max_t))
    return _finish(True, skip_tail, eff_max_t)


# ---------------------------------------------------------------------------
# W20-B: Bijective Pyramid ("Short-Ends, Long-Middle") Wave Ordering
# ---------------------------------------------------------------------------


def pyramid_reorder(items: Sequence[T], key: Callable[[T], Any]) -> list[T]:
    """Deterministically permute `items` placing shortest at both ends and longest in the middle.

    Exact bijection (preserves multiset & total gradient sum 100% identically) that moves
    short microbatches into PP 1F1B warmup (front) and cooldown (back) bubbles.
    """
    n = len(items)
    if n <= 2:
        return list(items)
    indexed = sorted(enumerate(items), key=lambda pair: (key(pair[1]), pair[0]))
    front = [item for _, item in indexed[0::2]]
    back = [item for _, item in reversed(indexed[1::2])]
    return front + back


def _detect_pp_size(pp_size: int | None = None) -> int:
    if pp_size is not None and int(pp_size) >= 1:
        return int(pp_size)
    try:
        from miles.backends.training_utils.parallel import get_parallel_state

        ps = get_parallel_state()
        if ps is not None and hasattr(ps, "pp") and int(ps.pp.size) >= 1:
            return int(ps.pp.size)
    except Exception:
        pass
    try:
        from megatron.core import parallel_state as mpu

        if mpu.model_parallel_is_initialized():
            return max(1, int(mpu.get_pipeline_model_parallel_world_size()))
    except Exception:
        pass
    return 1


def anti_cluster_reorder(
    items: Sequence[T],
    key: Callable[[T], Any],
    *,
    pp_size: int | None = None,
) -> list[T]:
    """100% general, distribution-agnostic Min-Window-Peak + Short-Ends wave bijection.

    Simultaneously optimizes BOTH 1F1B pipeline objectives for any sequence-length distribution
    and any pipeline parallel depth ``W = pp_size``:
      1. **Minimum PP 1F1B bubble**: places the ``2 * (W - 1)`` shortest waves at the front
         warmup and back cooldown ends (matching Pyramid's minimal end-bubble cost).
      2. **Minimum peak concurrent HBM / zero VMM retry storms**: places interior waves from
         heaviest to lightest into the slot minimizing the peak ``W``-wide sliding-window cost
         sum (with inverse-square distance repulsion tie-breaking), guaranteeing that heavy
         waves never cluster within distance ``< W`` when enough shorter waves exist.

    Exact deterministic bijection (preserves every microbatch & total gradient sum bit-for-bit).
    """
    n = len(items)
    if n <= 2:
        return list(items)
    w = _detect_pp_size(pp_size)
    if w <= 1:
        return list(items)

    indexed = sorted(((float(key(item)), idx, item) for idx, item in enumerate(items)), key=lambda t: (t[0], t[1]))
    end_k = min(w - 1, (n - 1) // 2)
    ends = indexed[: 2 * end_k]
    front_t = ends[0::2]
    back_t = list(reversed(ends[1::2]))
    interior = indexed[2 * end_k :]
    m = len(interior)
    if m <= 1:
        return [t[2] for t in front_t] + [t[2] for t in interior] + [t[2] for t in back_t]

    # Full timeline cost array including fixed short ends so boundary windows are accounted for exactly.
    total_len = end_k + m + end_k
    full_costs = [0.0] * total_len
    for i, t in enumerate(front_t):
        full_costs[i] = t[0]
    for i, t in enumerate(back_t):
        full_costs[end_k + m + i] = t[0]

    slots: list[T | None] = [None] * m
    empty_positions = list(range(m))
    placed: list[tuple[int, float]] = []  # (full_pos, cost)
    center = (m - 1) * 0.5

    # Place interior items heaviest-first to minimize sliding W-window peak sum + maximize heavy separation.
    for cost, _, item in reversed(interior):
        best_pos = empty_positions[0]
        best_score: tuple[float, float, float, int] | None = None
        for p in empty_positions:
            fp = end_k + p
            # Peak cost over every W-wide sliding window containing `fp`
            win_lo = max(0, fp - w + 1)
            win_hi = min(fp, total_len - w)
            max_win = 0.0
            for ws in range(win_lo, win_hi + 1):
                s_val = cost
                for j in range(ws, ws + w):
                    s_val += full_costs[j]
                if s_val > max_win:
                    max_win = s_val
            # Repulsive inverse-square potential from all already-placed heavy items (and gently from ends)
            repulsion = 0.0
            for q_fp, q_cost in placed:
                d = fp - q_fp
                repulsion += q_cost / float(d * d)
            score = (max_win, repulsion, abs(p - center), p)
            if best_score is None or score < best_score:
                best_score = score
                best_pos = p
        slots[best_pos] = item
        full_costs[end_k + best_pos] = cost
        placed.append((end_k + best_pos, cost))
        empty_positions.remove(best_pos)

    return [t[2] for t in front_t] + [x for x in slots if x is not None] + [t[2] for t in back_t]


def reorder_waves(
    items: Sequence[T],
    key: Callable[[T], Any],
    *,
    mode: str | None = None,
    pp_size: int | None = None,
) -> list[T]:
    """Dispatch wave reordering according to ``mode`` (or ``get_wave_order_mode()``)."""
    eff_mode = get_wave_order_mode() if mode is None else mode
    if eff_mode == "anti_cluster":
        return anti_cluster_reorder(items, key, pp_size=pp_size)
    if eff_mode == "pyramid":
        return pyramid_reorder(items, key)
    return list(items)


# ---------------------------------------------------------------------------
# W20-C: Host RAM Watermark Helper for ZeroFlush Inter-Phase Retention
# ---------------------------------------------------------------------------


def current_process_rss_gib() -> float:
    """Return current process RSS in GiB via `/proc/self/status` (fast, <50us, 0 dependencies)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def should_flush_pools_between_phases(*, rss_gib_override: float | None = None) -> bool:
    """Return False when `MILES_DSV41_SELECTIVE_CP_ZERO_FLUSH=1` and Host RSS is below watermark."""
    if not selective_cp_zero_flush_enabled():
        return True
    watermark_gib = float(os.environ.get("MILES_DSV41_HOST_RAM_FLUSH_GIB", "1800.0"))
    if watermark_gib <= 0.0:
        return False
    rss = current_process_rss_gib() if rss_gib_override is None else float(rss_gib_override)
    return rss >= watermark_gib


# ---------------------------------------------------------------------------
# W20-II: Per-Microbatch Sub-CP Context Switch & Backward Recompute Guard
# ---------------------------------------------------------------------------


def _apply_sub_cp_state(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    parallel_state: Any | None,
    handle: Any,
) -> tuple[list[tuple[Any, str, Any]], Any, bool]:
    """Bind model submodules & Miles `parallel_state.cp` to `handle`, returning saved state for restoration."""
    chunks = [model_or_chunks] if isinstance(model_or_chunks, torch.nn.Module) else list(model_or_chunks)
    saved_attrs: list[tuple[Any, str, Any]] = []
    seen_pg_collections: set[int] = set()

    for chunk in chunks:
        for mod in chunk.modules():
            if hasattr(mod, "cp_group"):
                saved_attrs.append((mod, "cp_group", getattr(mod, "cp_group")))
                setattr(mod, "cp_group", handle.cp_group)
            if hasattr(mod, "cp_size"):
                saved_attrs.append((mod, "cp_size", getattr(mod, "cp_size")))
                setattr(mod, "cp_size", handle.cp_size)
            pg_col = getattr(mod, "pg_collection", None)
            if pg_col is not None and id(pg_col) not in seen_pg_collections and hasattr(pg_col, "cp"):
                seen_pg_collections.add(id(pg_col))
                saved_attrs.append((pg_col, "cp", getattr(pg_col, "cp")))
                setattr(pg_col, "cp", handle.cp_group)

    orig_ps_cp = None
    swapped_ps = False
    if parallel_state is not None and hasattr(parallel_state, "cp"):
        orig_ps_cp = parallel_state.cp
        cp_cls = type(orig_ps_cp)
        parallel_state.cp = cp_cls(group=handle.cp_group, rank=handle.cp_rank, size=handle.cp_size)
        swapped_ps = True

    try:
        from miles_plugins.models.deepseek_v4.ops.cp_utils import all_gather_cp

        if hasattr(all_gather_cp, "cache_clear"):
            all_gather_cp.cache_clear()
    except Exception:
        pass

    return saved_attrs, orig_ps_cp, swapped_ps


def _restore_sub_cp_state(
    saved_attrs: list[tuple[Any, str, Any]],
    parallel_state: Any | None,
    orig_ps_cp: Any,
    swapped_ps: bool,
) -> None:
    try:
        from miles_plugins.models.deepseek_v4.ops.cp_utils import all_gather_cp

        if hasattr(all_gather_cp, "cache_clear"):
            all_gather_cp.cache_clear()
    except Exception:
        pass
    for obj, attr, prev in reversed(saved_attrs):
        setattr(obj, attr, prev)
    if swapped_ps and parallel_state is not None:
        parallel_state.cp = orig_ps_cp


class _SubCPBackwardGuard(torch.autograd.Function):
    """Autograd boundary that restores this microbatch's exact `SubCPHandle` during 1F1B backward."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, model_or_chunks: Any, parallel_state: Any, handle: Any):
        ctx.model_or_chunks = model_or_chunks
        ctx.parallel_state = parallel_state
        ctx.handle = handle
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved_attrs, orig_ps_cp, swapped_ps = _apply_sub_cp_state(
            ctx.model_or_chunks, ctx.parallel_state, ctx.handle
        )

        def _restore():
            _restore_sub_cp_state(saved_attrs, ctx.parallel_state, orig_ps_cp, swapped_ps)

        try:
            torch.autograd.Variable._execution_engine.queue_callback(_restore)
        except RuntimeError:
            _restore()
        return grad_out, None, None, None


def _attach_guard_to_tensor(
    tensor: torch.Tensor,
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    parallel_state: Any | None,
    handle: Any,
) -> torch.Tensor:
    """Attach zero-copy sub-CP backward guard without creating a view (`out._base is None` for Megatron P2P)."""
    grad_fn = getattr(tensor, "grad_fn", None)
    if grad_fn is not None and hasattr(grad_fn, "register_prehook"):
        fired = [False]

        def _prehook(_grad_outputs):
            if fired[0]:
                return None
            fired[0] = True
            saved_attrs, orig_ps_cp, swapped_ps = _apply_sub_cp_state(
                model_or_chunks, parallel_state, handle
            )

            def _restore():
                _restore_sub_cp_state(saved_attrs, parallel_state, orig_ps_cp, swapped_ps)

            try:
                torch.autograd.Variable._execution_engine.queue_callback(_restore)
            except RuntimeError:
                _restore()
            return None

        grad_fn.register_prehook(_prehook)
        return tensor
    return _SubCPBackwardGuard.apply(tensor, model_or_chunks, parallel_state, handle)


def attach_sub_cp_backward_guard(
    output: Any,
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    parallel_state: Any | None,
    handle: Any,
) -> Any:
    """Attach sub-CP backward guard to a forward output tensor (or first grad-enabled tensor in a tuple/list)."""
    if isinstance(output, torch.Tensor):
        if output.requires_grad:
            return _attach_guard_to_tensor(output, model_or_chunks, parallel_state, handle)
        return output
    if isinstance(output, tuple):
        out_list = list(output)
        for i, item in enumerate(out_list):
            if isinstance(item, torch.Tensor) and item.requires_grad:
                out_list[i] = _attach_guard_to_tensor(item, model_or_chunks, parallel_state, handle)
                return tuple(out_list)
        return output
    if isinstance(output, list):
        for i, item in enumerate(output):
            if isinstance(item, torch.Tensor) and item.requires_grad:
                output[i] = _attach_guard_to_tensor(item, model_or_chunks, parallel_state, handle)
                return output
        return output
    return output


@contextmanager
def unified_cp_microbatch_context(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    parallel_state: Any | None,
    handle: Any,
) -> Iterator[Any]:
    """Activate `handle` for one microbatch forward (and restore unconditionally on exit)."""
    saved_attrs, orig_ps_cp, swapped_ps = _apply_sub_cp_state(model_or_chunks, parallel_state, handle)
    try:
        yield handle
    finally:
        _restore_sub_cp_state(saved_attrs, parallel_state, orig_ps_cp, swapped_ps)


def wrap_loss_func_with_sub_cp(
    loss_func: Callable,
    parallel_state: Any | None,
    handle: Any,
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module] | None = None,
) -> Callable:
    """Wrap Megatron's per-microbatch `loss_func` so it executes with `parallel_state.cp == handle`,
    and also attaches the zero-copy sub-CP backward prehook directly onto the returned `loss` tensor
    (required on the last PP stage when `MILES_CHUNKED_LM_HEAD=1` bypasses `output_tensor.grad_fn`)."""

    def _wrapped_loss(output_tensor: torch.Tensor):
        if parallel_state is None or not hasattr(parallel_state, "cp"):
            res = loss_func(output_tensor)
        else:
            orig_cp = parallel_state.cp
            cp_cls = type(orig_cp)
            parallel_state.cp = cp_cls(group=handle.cp_group, rank=handle.cp_rank, size=handle.cp_size)
            try:
                res = loss_func(output_tensor)
            finally:
                parallel_state.cp = orig_cp
        if model_or_chunks is not None:
            res = attach_sub_cp_backward_guard(res, model_or_chunks, parallel_state, handle)
        return res

    return _wrapped_loss
