import gc
import logging
import os
import time

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_GIB = 1024 ** 3
# Per-device cache of (total_bytes, non_torch_overhead_bytes, last_refresh_monotonic)
_CUDA_MEM_INFO_CACHE: dict[int, tuple[int, int, float]] = {}


def vmm_keep_alive_enabled() -> bool:
    """Wave 22 P0-1: gate unconditional empty_cache() on effective free HBM to stop cuMem* VMM thrashing."""
    return os.environ.get("MILES_DSV41_VMM_KEEP_ALIVE", "0").strip().lower() in ("1", "true", "yes", "on")


def _dev_index(device: torch.device | int | None) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device
    if isinstance(device, torch.device):
        return int(torch.cuda.current_device()) if device.index is None else int(device.index)
    return int(torch.cuda.current_device())


def fast_cuda_mem_snapshot(
    device: torch.device | int | None = None,
    *,
    force_driver_query: bool = False,
    driver_refresh_free_gib: float = 16.0,
) -> tuple[int, int, int, int, int]:
    """Return `(raw_free_dev, total_dev, allocated, reserved, effective_free)` in bytes.

    Wave 23-B + Wave 24-A (`MILES_DSV41_FAST_EFFECTIVE_FREE=1`, default `"1"`):
    `cudaMemGetInfo()` acquires a global CUDA driver lock (~28.8 ms avg, up to 192 ms under 8-rank
    contention -> 3.81 s/step in v2 Kineto!). We cache `(total_dev, non_torch_overhead)` per device
    and compute `est_raw_free = max(0, total_dev - non_torch_overhead - memory_reserved(dev))` and
    `est_eff_free = min(total_dev, est_raw_free + max(0, reserved - alloc))` via pure C++ atomics
    (<1 us, ZERO driver lock!).

    Automatically falls through to exact `torch.cuda.mem_get_info(dev)` on first call, when cache
    TTL expires (`MILES_DSV41_FAST_EFFECTIVE_FREE_REFRESH_S`, default 30 s), when `force_driver_query=True`,
    when `est_eff_free < 24 GiB`, OR when `est_raw_free < driver_refresh_free_gib` (default 16 GiB,
    guaranteeing exact driver free-memory visibility right before the VMM cliff!).
    """
    if not torch.cuda.is_available():
        return (0, 0, 0, 0, 0)
    dev = torch.cuda.current_device() if device is None else device
    dev_idx = _dev_index(dev)
    alloc = int(torch.cuda.memory_allocated(dev))
    reserved = int(torch.cuda.memory_reserved(dev))
    reusable = max(0, reserved - alloc)
    fast_on = (
        not force_driver_query
        and os.environ.get("MILES_DSV41_FAST_EFFECTIVE_FREE", "1").strip().lower() in ("1", "true", "yes", "on")
    )
    if fast_on and dev_idx in _CUDA_MEM_INFO_CACHE:
        total_cached, overhead_cached, ts_cached = _CUDA_MEM_INFO_CACHE[dev_idx]
        refresh_s = float(os.environ.get("MILES_DSV41_FAST_EFFECTIVE_FREE_REFRESH_S", "30.0"))
        now = time.monotonic()
        if (now - ts_cached) < refresh_s:
            est_raw_free = max(0, total_cached - overhead_cached - reserved)
            est_eff_free = min(total_cached, max(0, total_cached - overhead_cached - alloc))
            # Trust lock-free estimate only when BOTH effective free (>= 24 GiB) AND estimated
            # raw driver free (>= driver_refresh_free_gib) are comfortably above danger thresholds.
            if est_eff_free >= 24 * _GIB and (
                driver_refresh_free_gib <= 0.0 or est_raw_free >= int(driver_refresh_free_gib * _GIB)
            ):
                return (est_raw_free, total_cached, alloc, reserved, est_eff_free)

    free_dev, total_dev = torch.cuda.mem_get_info(dev)
    non_torch_overhead = max(0, int(total_dev) - int(free_dev) - reserved)
    _CUDA_MEM_INFO_CACHE[dev_idx] = (int(total_dev), non_torch_overhead, time.monotonic())
    eff_free = min(int(total_dev), int(free_dev) + reusable)
    return (int(free_dev), int(total_dev), alloc, reserved, eff_free)


def effective_free_cuda_bytes(
    device: torch.device | int | None = None,
    *,
    force_driver_query: bool = False,
) -> tuple[int, int]:
    """Return `(effective_free_bytes, total_bytes)` counting PyTorch's reusable allocator cache.

    Unlike raw `torch.cuda.mem_get_info()` (which only reports `total - reserved` and misreads
    100+ GiB of reusable PyTorch caching-allocator segments as "out of memory"), this returns
    `free_dev + max(0, reserved - allocated)`.
    """
    _, total_dev, _, _, eff_free = fast_cuda_mem_snapshot(
        device,
        force_driver_query=force_driver_query,
        driver_refresh_free_gib=0.0,
    )
    return (eff_free, total_dev)


_VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE = False


def mark_vmm_step0_raw_guard_done() -> None:
    """Wave 28-B: Retire the one-time Step-0 NCCL cudaMalloc raw-free guard on ALL ranks after Step 0.

    Prevents ranks whose Step-0 raw_free stayed >= 4 GiB from asymmetrically triggering a 180 GiB
    `empty_cache()` wipe on Step 1/2/3+ (which caused +9.16 s cuMemCreate/Map + +32 s DeepEP skew
    on PP3 in v8 Kineto).
    """
    global _VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE
    _VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE = True


def maybe_empty_cuda_cache(
    min_free_gib: float | None = None,
    *,
    clear_host_memory: bool = False,
    force: bool = False,
    sync_on_clear: bool = True,
) -> bool:
    """Watermark-gated CUDA cache flush (Wave 22 P0-1 + Wave 24-A VMM fragmentation guard).

    When `MILES_DSV41_VMM_KEEP_ALIVE=1` and `not force`, keeps VMM slabs hot whenever:
      1. `effective_free >= min_free_gib` (default 16.0 GiB, env `MILES_DSV41_VMM_KEEP_ALIVE_MIN_FREE_GIB`), AND
      2. **Wave 24-A Driver-Free Fragmentation Guard**: `raw_free_dev` has NOT been starved below
         `MILES_DSV41_VMM_MIN_DRIVER_FREE_GIB` (default `28.0` GiB, auto-capped to `20%` of GPU VRAM
         on smaller GPUs) while PyTorch holds `reusable = reserved - allocated >=
         MILES_DSV41_VMM_DEFRAG_MIN_REUSABLE_GIB` (default `48.0` GiB, auto-capped to `30%` VRAM).
         Under `expandable_segments:True`, `garbage_collection_threshold` cannot unmap fragmented
         20 MiB VMM holes inside `default_stream`'s giant segment because permanent weights live in it.
         Flushing ONCE in parallel at step boundary (~1.5 s) whenever `raw_free < 28 GiB` AND
         `reusable >= 48 GiB` completely eliminates mid-step serialized `expandable_segments` OOM
         retry storms (`183.58 s` in v3 Kineto)!

    Also enforces a one-time Step-0 raw CUDA driver free-memory guard (`raw_free < 4096 MiB`) for
    NCCL `reduce_scatter` initial `cudaMalloc` allocation.
    Returns True if cache was actually cleared, False if kept warm.
    """
    global _VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE
    if not force and vmm_keep_alive_enabled() and torch.cuda.is_available():
        thr_gib = (
            float(min_free_gib)
            if min_free_gib is not None
            else float(os.environ.get("MILES_DSV41_VMM_KEEP_ALIVE_MIN_FREE_GIB", "16.0"))
        )
        try:
            raw_env_df = os.environ.get("MILES_DSV41_VMM_MIN_DRIVER_FREE_GIB", "").strip()
            raw_env_mr = os.environ.get("MILES_DSV41_VMM_DEFRAG_MIN_REUSABLE_GIB", "").strip()
            refresh_probe_gib = (float(raw_env_df) + 4.0) if raw_env_df else 32.0
            raw_free, total_dev, alloc, reserved, eff_free = fast_cuda_mem_snapshot(
                driver_refresh_free_gib=max(16.0, refresh_probe_gib)
            )
            reusable = max(0, reserved - alloc)
            total_gib = total_dev / float(_GIB) if total_dev > 0 else 0.0
            min_driver_free_gib = (
                float(raw_env_df)
                if raw_env_df
                else 0.0
            )
            min_reusable_gib = (
                float(raw_env_mr)
                if raw_env_mr
                else (min(48.0, total_gib * 0.30) if total_gib > 0.0 else 48.0)
            )
            min_raw_bytes = int(float(os.environ.get("MILES_DSV41_VMM_KEEP_ALIVE_MIN_RAW_MIB", "4096")) * (1024 ** 2))
            driver_frag_defrag = (
                min_driver_free_gib > 0.0
                and int(raw_free) < int(min_driver_free_gib * _GIB)
                and reusable >= int(min_reusable_gib * _GIB)
            )
            if int(raw_free) < min_raw_bytes and not _VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE:
                _VMM_KEEP_ALIVE_FIRST_RAW_GUARD_DONE = True
            elif driver_frag_defrag:
                logger.info(
                    "[W24-VMM-DEFRAG] Step-boundary parallel VMM defrag: "
                    f"raw_free={raw_free / _GIB:.2f} GiB < {min_driver_free_gib:.1f} GiB, "
                    f"reusable={reusable / _GIB:.2f} GiB >= {min_reusable_gib:.1f} GiB "
                    f"(alloc={alloc / _GIB:.2f} GiB, reserved={reserved / _GIB:.2f} GiB)"
                )
            elif eff_free >= int(thr_gib * _GIB):
                return False
        except Exception:
            pass

    if sync_on_clear:
        torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    if clear_host_memory and hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()
    return True


def clear_memory(clear_host_memory: bool = False, *, force: bool = False) -> bool:
    return maybe_empty_cuda_cache(clear_host_memory=clear_host_memory, force=force)


def available_memory():
    device = torch.accelerator.current_device_index()
    free, total = torch.accelerator.get_memory_info(device)
    return {
        "gpu": str(device),
        "total_GB": _byte_to_gb(total),
        "free_GB": _byte_to_gb(free),
        "used_GB": _byte_to_gb(total - free),
        "allocated_GB": _byte_to_gb(torch.accelerator.memory_allocated(device)),
        "reserved_GB": _byte_to_gb(torch.accelerator.memory_reserved(device)),
    }


def _byte_to_gb(n: int):
    return round(n / (1024**3), 2)


def print_memory(msg, clear_before_print: bool = False):
    if clear_before_print:
        clear_memory()

    memory_info = available_memory()
    # Need to print for all ranks, b/c different rank can have different behaviors
    logger.info(
        f"[Rank {dist.get_rank()}] Memory-Usage {msg}{' (cleared before print)' if clear_before_print else ''}: {memory_info}"
    )
    return memory_info
