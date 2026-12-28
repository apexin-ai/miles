"""Fork-free, Host-RAM snapshot threaded async checkpointing for Megatron torch_dist under HDO.

Why Megatron's built-in TemporalAsyncCaller / PersistentAsyncCaller fail or stall under HDO:
  1. TemporalAsyncCaller uses ``mp.get_context('fork')`` (and FileSystemWriterAsync also forks worker
     subprocesses): ``fork()`` after CUDA + NCCL + InfiniBand/RDMA + pinned HDO Host RAM init causes
     ``MADV_DONTFORK`` segfaults, IB verbs corruption, and CoW page-fault storms.
  2. PersistentAsyncCaller uses ``spawn`` + ``mp.Queue`` pickling, copying tens of GiB of HDO CPU tensors
     through ``/dev/shm`` IPC and still invoking ``fork()`` inside ``write_preloaded_data_multiproc``.
  3. FileSystemWriterAsync._clone_if_needed does NOT clone contiguous CPU tensors, so live HDO fp32
     master weights / exp_avg / exp_avg_sq are aliased and mutated in-place by the next training step's
     ``cpu_optimizer.step()`` (silent checkpoint corruption).
  4. FileSystemWriterAsync.preload_tensors calls ``tensor.to("cpu", non_blocking=True)`` which triggers
     thousands of ``cudaHostAlloc`` pinned allocations (100+ seconds and permanently locked Host RAM).

This module provides:
  - ``snapshot_write_buckets_to_host_ram``: copies every GPU tensor via pageable D2H (zero cudaHostAlloc)
    and deep-copies every CPU tensor (HDO state) into fresh unpinned contiguous pageable Host RAM in
    parallel across buckets (~0.5-1.5s for 14-28 GiB/rank), with a fail-closed cgroup/host RAM guard.
  - ``write_preloaded_data_threaded``: writes all ``.distcp`` bucket files concurrently via an in-process
    ``ThreadPoolExecutor`` (zero ``fork()``, zero ``mp.Manager``), releasing each bucket's Host RAM
    immediately after ``os.fsync()``. Byte-for-byte identical ``.distcp`` format to Megatron.
  - ``ThreadedAsyncCaller`` & ``ForkFreeAsyncCallsQueue``: in-process background ``threading.Thread``
    with race-free ``blocking=True`` synchronization (join local thread BEFORE distributed all-reduce)
    and ``register_post_save_finalize_fn`` so ``custom_megatron_post_save_hook_path`` runs on rank 0
    only after ``.metadata`` and ``latest_checkpointed_iteration.txt`` are finalized.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import copy
import inspect
import io
import logging
import os
import queue
import socket
import threading
import time
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_INSTALLED = False
_ATEXIT_REGISTERED = False
_ORIGINAL_ASYNC_QUEUE = None
_ORIGINAL_FS_METHODS: Dict[str, Any] = {}
_INSTALL_LOCK = threading.Lock()


def is_explicitly_enabled() -> bool:
    """True iff ``MILES_FORKFREE_ASYNC_SAVE`` is explicitly opted in (1/true/yes/on)."""
    raw = os.environ.get("MILES_FORKFREE_ASYNC_SAVE", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def is_enabled(async_save_requested: bool = False) -> bool:
    """Whether fork-free threaded async checkpointing should be installed.

    Defaults ON when ``async_save`` is enabled (or explicitly forced via ``MILES_FORKFREE_ASYNC_SAVE=1``).
    Set ``MILES_FORKFREE_ASYNC_SAVE=0`` to disable completely.
    """
    raw = os.environ.get("MILES_FORKFREE_ASYNC_SAVE", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return bool(async_save_requested)


def should_preserve_async_save_without_persistent_worker(args: Any) -> bool:
    """Return True iff fork-free async save should keep ``args.async_save=True`` across Megatron validate_args.

    Megatron's ``validate_args()`` silently disables ``--async-save`` whenever ``--use-dist-ckpt`` is set
    without ``--use-persistent-ckpt-worker`` because Megatron's built-in ``TemporalAsyncCaller`` uses ``fork()``.
    When ``MILES_FORKFREE_ASYNC_SAVE=1`` is explicitly enabled, miles installs an in-process fork-free threaded
    writer that does NOT use ``PersistentAsyncCaller`` (avoiding spawn + /dev/shm pickling), so ``args.async_save``
    must remain True. Non-forkfree paths keep Megatron's original safety guard completely unchanged.
    """
    use_dist_ckpt = bool(
        getattr(args, "use_dist_ckpt", False)
        or (
            not getattr(args, "no_use_dist_ckpt", False)
            and getattr(args, "ckpt_format", None) in ("torch_dist", "zarr", "torch_dcp")
        )
    )
    return bool(
        use_dist_ckpt
        and getattr(args, "async_save", False)
        and not getattr(args, "use_persistent_ckpt_worker", False)
        and is_explicitly_enabled()
    )


def _dist_sync_device() -> torch.device:
    """Return the tensor device compatible with the default process group backend."""
    if dist.is_initialized():
        try:
            backend = str(dist.get_backend()).lower()
        except Exception:
            backend = ""
        if "gloo" in backend and "nccl" not in backend:
            return torch.device("cpu")
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


_CGROUP_V1_UNLIMITED_THRESHOLD = 1 << 60


def _parse_cgroup_paths(proc_cgroup: Path) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(v2_relpath, v1_mem_relpath)`` parsed from ``/proc/self/cgroup``."""
    v2_rel: Optional[str] = None
    v1_rel: Optional[str] = None
    try:
        text = proc_cgroup.read_text(encoding="utf-8")
    except OSError:
        return None, None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hier_id, controllers, rel = parts[0].strip(), parts[1].strip(), parts[2].strip()
        if not rel.startswith("/") or ".." in Path(rel).parts:
            continue
        if hier_id == "0" and controllers == "":
            v2_rel = rel
        elif "memory" in controllers.split(","):
            v1_rel = rel
    return v2_rel, v1_rel


def _walk_cgroup_ancestors(root: Path, rel: Optional[str]) -> List[Path]:
    """Return cgroup directories from leaf ``root / rel`` upward to ``root`` (inclusive)."""
    if rel is None or rel == "/":
        return [root]
    leaf = root / rel.lstrip("/")
    dirs: List[Path] = []
    cur = leaf
    while True:
        dirs.append(cur)
        if cur == root or cur == cur.parent:
            break
        cur = cur.parent
    return dirs


def _read_inactive_file_bytes(stat_path: Path, *, prefer_total: bool = False) -> int:
    if not stat_path.is_file():
        return 0
    inactive_file: Optional[int] = None
    total_inactive_file: Optional[int] = None
    try:
        for line in stat_path.read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(" ")
            v = v.strip()
            if not v.isdigit():
                continue
            if k == "total_inactive_file":
                total_inactive_file = int(v)
            elif k == "inactive_file":
                inactive_file = int(v)
    except OSError:
        return 0
    if prefer_total and total_inactive_file is not None:
        return total_inactive_file
    if inactive_file is not None:
        return inactive_file
    if total_inactive_file is not None:
        return total_inactive_file
    return 0


def get_available_host_ram_bytes(
    *,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_memory_root: Path = Path("/sys/fs/cgroup/memory"),
    meminfo: Path = Path("/proc/meminfo"),
) -> Optional[int]:
    """Best-effort available Host RAM in bytes (min of effective cgroup headroom and /proc/meminfo MemAvailable).

    Walks upward along ``/proc/self/cgroup`` through both cgroup v2 (``memory.max`` / ``memory.high`` /
    ``memory.current`` / ``memory.stat``) and cgroup v1 (``memory.limit_in_bytes`` / ``memory.usage_in_bytes`` /
    ``memory.stat``) hierarchies so privileged Kubernetes Pods (where ``/sys/fs/cgroup`` mounts the host root
    and the pod's memory limit lives on ``kubepods-burstable-pod<uid>.slice``) observe the real container limit
    rather than host RAM. ``memory.current`` includes reclaimable CPFS page cache (``inactive_file``), so usable
    headroom is ``limit - max(0, current - inactive_file)``.

    Fail-closed contract (P0-5): if any finite Pod/cgroup memory limit is detected along the cgroup hierarchy
    (or if a cgroup limit file exists but is unreadable/malformed), and the corresponding usage file
    (``memory.current`` / ``memory.usage_in_bytes``) is missing, unreadable, or malformed, this function MUST
    return ``None`` immediately instead of ignoring the Pod limit and falling back to host ``/proc/meminfo``.
    Returns ``None`` when neither ``/proc/meminfo`` nor any finite cgroup limit is readable (e.g. macOS).
    """
    candidates: List[int] = []

    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    fields = line.split()
                    if len(fields) >= 2 and fields[1].isdigit():
                        candidates.append(int(fields[1]) * 1024)
                    break
        except Exception:
            pass

    if proc_cgroup.is_file():
        try:
            proc_cgroup.read_text(encoding="utf-8")
        except OSError:
            return None
    v2_rel, v1_rel = _parse_cgroup_paths(proc_cgroup)

    # Cgroup v2: walk from process's cgroup leaf upward to cgroup_v2_root and take tightest limit.
    # Inspect finite limits FIRST; if a finite Pod limit exists but memory.current is unreadable, fail closed.
    if cgroup_v2_root.is_dir():
        for cg_dir in _walk_cgroup_ancestors(cgroup_v2_root, v2_rel):
            finite_limits: List[int] = []
            for lim_name in ("memory.max", "memory.high"):
                cg_lim = cg_dir / lim_name
                if not cg_lim.is_file():
                    continue
                try:
                    raw_lim = cg_lim.read_text(encoding="utf-8").strip()
                except OSError:
                    return None
                if raw_lim == "max":
                    continue
                if raw_lim.isdigit():
                    finite_limits.append(int(raw_lim))
                else:
                    return None
            if not finite_limits:
                continue
            cg_cur = cg_dir / "memory.current"
            if not cg_cur.is_file():
                return None
            try:
                raw_cur = cg_cur.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if not raw_cur.isdigit():
                return None
            cur_b = int(raw_cur)
            inactive_file = _read_inactive_file_bytes(cg_dir / "memory.stat", prefer_total=False)
            used_nonreclaim = max(0, cur_b - inactive_file)
            for lim_b in finite_limits:
                candidates.append(max(0, lim_b - used_nonreclaim))

    # Cgroup v1 fallback/compat: walk memory controller hierarchy upward to cgroup_v1_memory_root.
    # Inspect memory.limit_in_bytes FIRST; if a finite limit exists but usage_in_bytes is unreadable, fail closed.
    if cgroup_v1_memory_root.is_dir():
        for cg_dir in _walk_cgroup_ancestors(cgroup_v1_memory_root, v1_rel):
            cg_max = cg_dir / "memory.limit_in_bytes"
            if not cg_max.is_file():
                continue
            try:
                raw_max = cg_max.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if not raw_max.isdigit():
                return None
            limit_b = int(raw_max)
            if limit_b >= _CGROUP_V1_UNLIMITED_THRESHOLD:
                continue
            cg_cur = cg_dir / "memory.usage_in_bytes"
            if not cg_cur.is_file():
                return None
            try:
                raw_cur = cg_cur.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if not raw_cur.isdigit():
                return None
            cur_b = int(raw_cur)
            inactive_file = _read_inactive_file_bytes(cg_dir / "memory.stat", prefer_total=True)
            used_nonreclaim = max(0, cur_b - inactive_file)
            candidates.append(max(0, limit_b - used_nonreclaim))

    return min(candidates) if candidates else None


def estimate_write_buckets_breakdown(write_buckets: List[Any]) -> Tuple[int, int, int]:
    """Return ``(gpu_bytes, cpu_bytes, byteio_bytes)`` across all buckets in ``write_buckets``."""
    gpu_bytes = 0
    cpu_bytes = 0
    byteio_bytes = 0
    for _, _, (bytes_data, tensor_data) in write_buckets:
        for _, buf in bytes_data:
            if isinstance(buf, io.BytesIO):
                byteio_bytes += buf.getbuffer().nbytes
            elif isinstance(buf, (bytes, bytearray)):
                byteio_bytes += len(buf)
        for _, t in tensor_data:
            if isinstance(t, torch.Tensor):
                nbytes = int(t.numel()) * int(t.element_size())
                if t.is_cuda:
                    gpu_bytes += nbytes
                else:
                    cpu_bytes += nbytes
    return gpu_bytes, cpu_bytes, byteio_bytes


def estimate_write_buckets_bytes(write_buckets: List[Any]) -> int:
    """Estimate total bytes required to snapshot all tensors and byte buffers in ``write_buckets``."""
    gpu_b, cpu_b, bio_b = estimate_write_buckets_breakdown(write_buckets)
    return gpu_b + cpu_b + bio_b


def _clone_byte_payload(data: Any) -> Any:
    if isinstance(data, io.BytesIO):
        return io.BytesIO(data.getvalue())
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    return copy.deepcopy(data)


def _clone_cpu_tensor_pageable(tensor: torch.Tensor) -> torch.Tensor:
    """Always return a fresh, unpinned, contiguous pageable CPU tensor decoupled from HDO buffers."""
    t = tensor.detach()
    dst = torch.empty(t.shape, dtype=t.dtype, device="cpu")
    dst.copy_(t)
    return dst


def _copy_gpu_tensor_pageable(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a GPU tensor to ordinary pageable CPU memory (zero cudaHostAlloc pinned bloat)."""
    t = tensor.detach()
    dst = torch.empty(t.shape, dtype=t.dtype, device="cpu")
    dst.copy_(t, non_blocking=False)
    return dst


def snapshot_write_buckets_to_host_ram(
    write_buckets: List[Any],
    *,
    copy_workers: Optional[int] = None,
) -> List[Any]:
    """Snapshot all GPU and CPU tensors in ``write_buckets`` into fresh unpinned pageable Host RAM.

    - GPU tensors are staged on the caller thread using pageable D2H (no ``cudaHostAlloc``) and
      synchronized once at the end.
    - CPU tensors (HDO fp32 master params, exp_avg, exp_avg_sq) are deep-copied in parallel across
      buckets so the main training loop can safely mutate HDO buffers on the very next step with
      zero data races and zero ``fork()`` CoW faults.
    - ``BYTE_IO`` items are copied so shared buffers cannot mutate.
    """
    t0 = time.perf_counter()
    if copy_workers is None:
        copy_workers = int(os.environ.get("MILES_ASYNC_SAVE_COPY_WORKERS", "8"))
    copy_workers = max(1, min(copy_workers, 16))

    has_cuda_tensor = False
    gpu_bytes = 0
    cpu_bytes = 0

    # Pass 1: Stage GPU tensors on main thread (safe CUDA stream ordering) and copy BYTE_IO.
    # Collect CPU tensors for multi-threaded pageable memcpy.
    pre_buckets: List[Tuple[Any, Any, List[Any], List[Optional[Tuple[Any, torch.Tensor]]]]] = []
    cpu_jobs: List[Tuple[int, int, Any, torch.Tensor]] = []

    with torch.no_grad():
        for b_idx, bucket in enumerate(write_buckets):
            file_name, storage_key, (bytes_data, tensor_data) = bucket
            bytes_copy = [(item, _clone_byte_payload(buf)) for item, buf in bytes_data]
            out_tensors: List[Optional[Tuple[Any, torch.Tensor]]] = [None] * len(tensor_data)
            for t_idx, (item, ten) in enumerate(tensor_data):
                if ten.is_cuda:
                    has_cuda_tensor = True
                    gpu_bytes += int(ten.numel()) * int(ten.element_size())
                    out_tensors[t_idx] = (item, _copy_gpu_tensor_pageable(ten))
                else:
                    cpu_bytes += int(ten.numel()) * int(ten.element_size())
                    cpu_jobs.append((b_idx, t_idx, item, ten))
            pre_buckets.append((file_name, storage_key, bytes_copy, out_tensors))

        if has_cuda_tensor and torch.cuda.is_available():
            torch.cuda.synchronize()

        # Pass 2: Parallel CPU -> pageable CPU snapshot copy (PyTorch copy_ releases the GIL).
        if cpu_jobs:
            if copy_workers == 1 or len(cpu_jobs) == 1:
                for b_idx, t_idx, item, ten in cpu_jobs:
                    pre_buckets[b_idx][3][t_idx] = (item, _clone_cpu_tensor_pageable(ten))
            else:
                def _do_copy(job: Tuple[int, int, Any, torch.Tensor]) -> None:
                    b_idx, t_idx, item, ten = job
                    pre_buckets[b_idx][3][t_idx] = (item, _clone_cpu_tensor_pageable(ten))

                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(copy_workers, len(cpu_jobs)),
                    thread_name_prefix="miles-ckpt-snap",
                ) as pool:
                    for _ in pool.map(_do_copy, cpu_jobs):
                        pass

    staged = [
        (file_name, storage_key, (bytes_copy, out_tensors))
        for file_name, storage_key, bytes_copy, out_tensors in pre_buckets
    ]
    dt = time.perf_counter() - t0
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        logger.info(
            "ForkFreeAsyncSave snapshot complete: rank=%d gpu=%.2fGiB cpu=%.2fGiB time=%.3fs workers=%d",
            rank,
            gpu_bytes / float(1 << 30),
            cpu_bytes / float(1 << 30),
            dt,
            copy_workers,
        )
    return staged


def write_preloaded_data_threaded(
    transform_list: List[Any],
    use_msc: bool,
    rank: int,
    write_buckets: List[Any],
    results_queue: queue.Queue,
    *,
    use_fsync: bool = True,
    cancel_event: Optional[threading.Event] = None,
    allow_streaming_d2h: bool = False,
) -> None:
    """Write all preloaded CPU buckets to storage concurrently using in-process threads (ZERO fork).

    Produces byte-for-byte identical ``.distcp`` files and ``WriteResult`` lists as Megatron's
    ``FileSystemWriterAsync.write_preloaded_data_multiproc``. Releases each bucket's tensor
    references immediately after its file is closed and ``fsync``ed.

    When ``allow_streaming_d2h=True`` (used ONLY during synchronous RAM-guard fallback), any CUDA
    tensor is copied to pageable CPU RAM one tensor at a time under ``d2h_lock``, written to the
    stream, and immediately freed — keeping extra Host RAM at ``O(1 tensor)`` instead of staging
    all GPU model weights in Host RAM simultaneously (R3 fix).
    """
    from torch.distributed.checkpoint.filesystem import _write_item

    w_start = time.perf_counter()
    extra_kwargs: Dict[str, Any] = {}
    if "serialization_format" in inspect.signature(_write_item).parameters:
        from torch.distributed.checkpoint.filesystem import SerializationFormat

        extra_kwargs["serialization_format"] = SerializationFormat.TORCH_SAVE

    if use_msc:
        import multistorageclient as msc

        open_file = msc.open
    else:
        open_file = open

    d2h_lock = threading.Lock()
    if allow_streaming_d2h and torch.cuda.is_available():
        has_cuda = any(
            isinstance(t, torch.Tensor) and t.is_cuda
            for _, _, (_, tensor_data) in write_buckets
            for _, t in tensor_data
        )
        if has_cuda:
            torch.cuda.synchronize()

    # Mutate ``write_buckets`` in-place (no shallow copy!) so every bucket's CPU snapshot tensors
    # drop to refcount 0 and release Host RAM immediately after its file is closed and fsync'd.
    n_buckets = len(write_buckets)

    def _write_one_bucket(local_idx: int) -> Tuple[int, List[Any]]:
        bucket = write_buckets[local_idx]
        file_name, storage_key, (bytes_data, tensor_data) = bucket
        local_results: List[Any] = []
        try:
            with open_file(file_name, "wb") as stream:
                for write_item, data in bytes_data:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Async checkpoint save aborted")
                    local_results.append(
                        _write_item(*transform_list, stream, data, write_item, storage_key, **extra_kwargs)
                    )
                for write_item, tensor in tensor_data:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Async checkpoint save aborted")
                    if tensor.is_cuda:
                        if not allow_streaming_d2h:
                            raise AssertionError(
                                f"Expected CPU tensor in async writer, got {tensor.device}"
                            )
                        # Stream one GPU tensor at a time to pageable CPU RAM and free immediately (R3).
                        with d2h_lock, torch.no_grad():
                            cpu_tensor = _copy_gpu_tensor_pageable(tensor)
                            try:
                                local_results.append(
                                    _write_item(
                                        *transform_list, stream, cpu_tensor, write_item, storage_key, **extra_kwargs
                                    )
                                )
                            finally:
                                del cpu_tensor
                    else:
                        local_results.append(
                            _write_item(*transform_list, stream, tensor, write_item, storage_key, **extra_kwargs)
                        )
                if use_fsync:
                    if use_msc:
                        stream.fsync()
                    else:
                        os.fsync(stream.fileno())
            return local_idx, local_results
        finally:
            # Release Host RAM for this bucket immediately after fsync (P1-W2-01).
            write_buckets[local_idx] = None

    write_results_or_exc: Union[Dict[int, List[Any]], Exception] = {}
    try:
        if n_buckets == 1:
            idx, res = _write_one_bucket(0)
            write_results_or_exc[idx] = res
        elif n_buckets > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=n_buckets,
                thread_name_prefix=f"miles-ckpt-io-r{rank}",
            ) as pool:
                futures = [pool.submit(_write_one_bucket, i) for i in range(n_buckets)]
                for fut in concurrent.futures.as_completed(futures):
                    idx, res = fut.result()
                    write_results_or_exc[idx] = res
    except Exception as exc:  # noqa: BLE001
        logger.error("ForkFreeAsyncSave writer failed on rank %d: %s", rank, exc)
        write_results_or_exc = exc
    finally:
        write_buckets.clear()

    results_queue.put(write_results_or_exc)
    dt = time.perf_counter() - w_start
    if rank == 0:
        logger.info("ForkFreeAsyncSave background I/O finished: rank=%d time=%.2fs", rank, dt)


def _get_local_world_size() -> int:
    """Return local ranks per node for single-process / fallback node-RAM accounting (P0-W2-01)."""
    raw = os.environ.get("LOCAL_WORLD_SIZE", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return int(raw)
    if dist.is_initialized():
        ws = dist.get_world_size()
        if ws > 1 and torch.cuda.is_available():
            try:
                ndev = torch.cuda.device_count()
                if ndev > 0:
                    return min(ws, ndev)
            except Exception:
                pass
    return 1


def _should_fallback_to_sync(
    write_buckets: List[Any],
    *,
    node_snapshot_bytes: Optional[int] = None,
    node_gpu_bytes: Optional[int] = None,
) -> Tuple[bool, str]:
    """Fail-closed node-level Host RAM guard before taking an async snapshot (P0-W2-01 + R3 D2H staging).

    ``get_available_host_ram_bytes()`` reflects the whole host/Pod cgroup headroom, so ``est`` MUST
    represent the aggregate snapshot bytes of ALL ranks sharing this host PLUS CUDA pageable D2H /
    staging bounce buffer overhead (``node_gpu_bytes * d2h_staging_mult``).
    """
    if os.environ.get("MILES_ASYNC_SAVE_FORCE_SYNC", "0") == "1":
        return True, "MILES_ASYNC_SAVE_FORCE_SYNC=1"
    min_free_gib = float(os.environ.get("MILES_ASYNC_SAVE_MIN_FREE_GIB", "64.0"))
    headroom_mult = float(os.environ.get("MILES_ASYNC_SAVE_RAM_MULT", "1.25"))
    d2h_staging_mult = float(os.environ.get("MILES_ASYNC_SAVE_D2H_STAGING_MULT", "0.25"))
    avail = get_available_host_ram_bytes()
    if avail is None:
        return True, "unknown_ram_fallback_sync"
    if node_snapshot_bytes is None:
        local_gpu, local_cpu, local_bio = estimate_write_buckets_breakdown(write_buckets)
        local_ws = _get_local_world_size()
        est = (local_gpu + local_cpu + local_bio) * local_ws
        gpu_est = local_gpu * local_ws if node_gpu_bytes is None else int(node_gpu_bytes)
    else:
        est = int(node_snapshot_bytes)
        if node_gpu_bytes is None:
            local_gpu, _, _ = estimate_write_buckets_breakdown(write_buckets)
            gpu_est = local_gpu * _get_local_world_size()
        else:
            gpu_est = int(node_gpu_bytes)
    if est <= 0:
        return False, "zero_node_snapshot_bytes"
    d2h_staging = int(gpu_est * max(0.0, d2h_staging_mult))
    needed = int(est * headroom_mult) + d2h_staging + int(min_free_gib * (1 << 30))
    if avail < needed:
        return (
            True,
            f"avail_ram={avail / (1 << 30):.1f}GiB < needed={needed / (1 << 30):.1f}GiB "
            f"(node_snapshot={est / (1 << 30):.1f}GiB, node_gpu={gpu_est / (1 << 30):.1f}GiB, "
            f"d2h_staging={d2h_staging / (1 << 30):.1f}GiB, min_free={min_free_gib:.1f}GiB)",
        )
    return (
        False,
        f"avail_ram={avail / (1 << 30):.1f}GiB >= needed={needed / (1 << 30):.1f}GiB "
        f"(node_snapshot={est / (1 << 30):.1f}GiB, node_gpu={gpu_est / (1 << 30):.1f}GiB, "
        f"d2h_staging={d2h_staging / (1 << 30):.1f}GiB)",
    )


class ThreadedAsyncCaller:
    """Drop-in replacement for Megatron's AsyncCaller using an in-process background Thread (ZERO fork)."""

    def __init__(self) -> None:
        self._thread: Optional[threading.Thread] = None
        self._cancel_event: Optional[threading.Event] = None
        self._thread_exc: Optional[BaseException] = None
        self.start_time: Optional[float] = None
        self.last_mode: str = "idle"

    def sync_all_async_calls(self, is_alive: int) -> bool:
        if not dist.is_initialized():
            return is_alive == 0
        ten = torch.tensor([int(is_alive)], dtype=torch.int32, device=_dist_sync_device())
        dist.all_reduce(ten)
        return int(ten[0].item()) == 0

    def schedule_async_call(self, async_req) -> None:
        has_work = async_req.async_fn is not None
        async_fn_args = list(async_req.async_fn_args) if has_work else []
        raw_buckets = async_fn_args[1] if (has_work and len(async_fn_args) >= 2) else []
        local_gpu, local_cpu, local_bio = estimate_write_buckets_breakdown(raw_buckets) if has_work else (0, 0, 0)
        local_est = local_gpu + local_cpu + local_bio

        # P0-W2-01 & P0-W2-02: Every rank (including ranks with async_fn is None / empty buckets!)
        # MUST participate unconditionally in both node-RAM aggregation and the global fallback vote.
        node_est: Optional[int] = None
        node_gpu: Optional[int] = None
        use_dist = dist.is_initialized() and dist.get_world_size() > 1
        if use_dist:
            my_host = socket.gethostname()
            gathered: List[Optional[Tuple[str, int, int]]] = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, (my_host, int(local_est), int(local_gpu)))
            node_est = sum(int(tot) for item in gathered if item is not None for h, tot, _ in (item,) if h == my_host)
            node_gpu = sum(int(gb) for item in gathered if item is not None for h, _, gb in (item,) if h == my_host)

        local_fallback, reason = _should_fallback_to_sync(
            raw_buckets, node_snapshot_bytes=node_est, node_gpu_bytes=node_gpu
        )
        fallback_sync = local_fallback
        if use_dist:
            flag = torch.tensor([1 if fallback_sync else 0], dtype=torch.int32, device=_dist_sync_device())
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            if int(flag.item()) > 0 and not fallback_sync:
                fallback_sync = True
                reason = f"peer_rank_ram_guard ({reason})"

        rank = dist.get_rank() if dist.is_initialized() else 0
        chosen_mode = "noop" if not has_work else ("sync_fallback" if fallback_sync else "async_thread")
        if rank == 0 or local_fallback:
            # R3: Always flush decision telemetry BEFORE any allocation so diagnostics survive OOM/crash.
            print(
                f"[WAVE2-ASYNC-CKPT] schedule_decision rank={rank} mode={chosen_mode} {reason}",
                flush=True,
            )

        if not has_work:
            self.last_mode = "noop"
            return

        if fallback_sync:
            logger.warning(
                "ForkFreeAsyncSave rank=%d falling back to streaming synchronous write (%s)",
                rank,
                reason,
            )
            # R3: Stream GPU tensors one-by-one inside write_preloaded_data_threaded (O(1 tensor) peak RAM!)
            # instead of pre-allocating all GPU weights into Host RAM at once.
            kwargs = dict(async_req.async_fn_kwargs)
            sig = inspect.signature(async_req.async_fn)
            if "allow_streaming_d2h" in sig.parameters:
                kwargs["allow_streaming_d2h"] = True
                async_fn_args[1] = list(raw_buckets)
            else:
                # External/custom async_fn without streaming support: keep pageable D2H compatibility.
                staged_sync = []
                has_cuda = False
                with torch.no_grad():
                    for file_name, storage_key, (bytes_data, tensor_data) in raw_buckets:
                        t_out = []
                        for item, ten in tensor_data:
                            if ten.is_cuda:
                                has_cuda = True
                                t_out.append((item, _copy_gpu_tensor_pageable(ten)))
                            else:
                                t_out.append((item, ten.detach()))
                        staged_sync.append((file_name, storage_key, (bytes_data, t_out)))
                    if has_cuda and torch.cuda.is_available():
                        torch.cuda.synchronize()
                async_fn_args[1] = staged_sync
            async_req.async_fn(*async_fn_args, **kwargs)
            self._thread = None
            self.last_mode = "sync_fallback"
            return

        if async_req.preload_fn is not None:
            async_fn_args[1] = async_req.preload_fn()

        self._cancel_event = threading.Event()
        kwargs = dict(async_req.async_fn_kwargs)
        sig = inspect.signature(async_req.async_fn)
        if "cancel_event" in sig.parameters:
            kwargs["cancel_event"] = self._cancel_event

        self._thread_exc = None
        self.start_time = time.perf_counter()
        self.last_mode = "async_thread"

        def _run_async_fn() -> None:
            try:
                async_req.async_fn(*async_fn_args, **kwargs)
            except BaseException as exc:
                self._thread_exc = exc
                logger.exception("ForkFreeAsyncSave background thread failed")

        self._thread = threading.Thread(
            target=_run_async_fn,
            name=f"miles-async-ckpt-r{dist.get_rank() if dist.is_initialized() else 0}",
            daemon=False,
        )
        self._thread.start()

    def _raise_if_thread_failed(self, no_dist: bool) -> None:
        local_exc = self._thread_exc
        any_failed = local_exc is not None
        if not no_dist and dist.is_initialized():
            err_flag = torch.tensor([1 if any_failed else 0], dtype=torch.int32, device=_dist_sync_device())
            dist.all_reduce(err_flag, op=dist.ReduceOp.MAX)
            any_failed = int(err_flag.item()) > 0
        self._thread_exc = None
        if local_exc is not None:
            raise local_exc
        if any_failed:
            raise RuntimeError("ForkFreeAsyncSave background writer failed on a peer rank; aborting finalization")

    def is_current_async_call_done(self, blocking: bool = False, no_dist: bool = False) -> bool:
        if blocking:
            # Join local thread FIRST, then synchronize across all ranks so NO rank runs finalize_fns
            # while another rank's writer thread is still flushing .distcp files!
            self.close(abort=False)
            if not no_dist:
                self.sync_all_async_calls(0)
            self._raise_if_thread_failed(no_dist=no_dist)
            return True

        is_alive = int(self._thread is not None and self._thread.is_alive())
        is_done = (not is_alive) if no_dist else self.sync_all_async_calls(is_alive)
        if is_done:
            self.close(abort=False)
            self._raise_if_thread_failed(no_dist=no_dist)
        return is_done

    def close(self, abort: bool = False) -> None:
        if self._thread is not None:
            if abort and self._cancel_event is not None:
                self._cancel_event.set()
            self._thread.join()
            self._thread = None
            self._cancel_event = None
            self.start_time = None

    def __del__(self) -> None:
        try:
            self.close(abort=False)
        except Exception:
            pass


class ForkFreeAsyncCallsQueue:
    """Drop-in replacement for Megatron's AsyncCallsQueue using ThreadedAsyncCaller + post-save callbacks."""

    def __init__(self) -> None:
        from collections import deque

        self.async_calls = deque([])
        self.call_idx: int = -1
        self.persistent: bool = False
        self.persistent_caller = None
        self._post_finalize_fns: Dict[int, List[Callable[[], None]]] = {}

    def _get_async_caller(self) -> ThreadedAsyncCaller:
        return ThreadedAsyncCaller()

    def schedule_async_request(self, async_request) -> int:
        from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest, _ActiveAsyncRequest

        self.call_idx += 1
        async_caller = self._get_async_caller()
        if len(async_request._fields) != len(AsyncRequest._fields):
            async_request = AsyncRequest(**async_request._asdict())
        async_request = async_request.freeze()
        async_caller.schedule_async_call(async_request._replace(call_idx=self.call_idx, finalize_fns=[]))
        self.async_calls.append(_ActiveAsyncRequest(self.call_idx, async_caller, async_request))
        return self.call_idx

    def register_post_finalize_fn(self, fn: Callable[[], None]) -> bool:
        """Attach ``fn`` to run immediately after the latest queued async save finishes finalization.

        Returns True if attached to an active async save, or False if the queue is empty (caller
        should execute ``fn`` immediately).
        """
        if not self.async_calls:
            return False
        latest_idx = self.async_calls[-1].idx
        self._post_finalize_fns.setdefault(latest_idx, []).append(fn)
        return True

    def maybe_finalize_async_calls(self, blocking: bool = False, no_dist: bool = False) -> List[int]:
        call_idx_finalized: List[int] = []
        while self.async_calls:
            try:
                next_async_done = self.async_calls[0].async_caller.is_current_async_call_done(blocking, no_dist)
            except BaseException:
                # Fail closed: discard the failed save so finalize_fns (.metadata / latest_checkpointed_iteration.txt)
                # and post_save hooks NEVER run on a partial/failed distcp write.
                failed_item = self.async_calls.popleft()
                self._post_finalize_fns.pop(failed_item.idx, None)
                failed_item.async_caller.close(abort=True)
                raise
            if not next_async_done:
                break
            call_idx, _, async_request = self.async_calls.popleft()
            post_fns = self._post_finalize_fns.pop(call_idx, [])
            for finalize_fn in async_request.finalize_fns:
                finalize_fn()
            if not no_dist and dist.is_initialized():
                ten = torch.tensor([call_idx], dtype=torch.int32, device=_dist_sync_device())
                dist.all_reduce(ten, op=dist.ReduceOp.MAX)
                assert int(ten.item()) == call_idx, (
                    f"Unmatched async calls (local={call_idx}, max={int(ten.item())}). "
                    "Not all ranks are participating in async finalization."
                )
            for post_fn in post_fns:
                post_fn()
            call_idx_finalized.append(call_idx)
        return call_idx_finalized

    def get_num_unfinalized_calls(self) -> int:
        return len(self.async_calls)

    def close(self, abort: bool = False) -> None:
        if not abort:
            self.maybe_finalize_async_calls(blocking=True)
        else:
            while self.async_calls:
                _, caller, _ = self.async_calls.popleft()
                caller.close(abort=True)
            self._post_finalize_fns.clear()


def register_post_save_finalize_fn(fn: Callable[[], None]) -> bool:
    """Register ``fn`` on the active Megatron async save queue if an async save is pending.

    Returns True if deferred onto the pending async save, or False if no async save is pending.
    """
    try:
        import megatron.training.async_utils as mt_async
    except Exception:
        return False

    q = getattr(mt_async, "_async_calls_queue", None)
    if q is None or q.get_num_unfinalized_calls() == 0:
        return False
    if hasattr(q, "register_post_finalize_fn"):
        return q.register_post_finalize_fn(fn)
    # Fallback for vanilla Megatron AsyncCallsQueue: attach via side wrapper on finalize_fns list
    # (note: AsyncRequest.finalize_fns is a mutable list inside the NamedTuple even when frozen).
    q.async_calls[-1].async_request.finalize_fns.append(fn)
    return True


def install_forkfree_async_ckpt(*, force: bool = False) -> bool:
    """Install fork-free threaded async checkpointing into Megatron's FileSystemWriterAsync + async_utils.

    Idempotent and thread-safe. Safe to call on 0-GPU CPU environments as well as multi-node B300.
    """
    global _INSTALLED, _ORIGINAL_ASYNC_QUEUE
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        if not force and not is_enabled(async_save_requested=True):
            return False

        import megatron.core.dist_checkpointing.strategies.filesystem_async as fs_async
        import megatron.core.dist_checkpointing.strategies.torch as torch_strategy
        import megatron.training.async_utils as mt_async
        from torch.distributed.checkpoint.filesystem import DEFAULT_SUFFIX
        from torch.distributed.checkpoint.planner import WriteItemType

        _ORIGINAL_ASYNC_QUEUE = mt_async._async_calls_queue
        if _ORIGINAL_ASYNC_QUEUE is None or _ORIGINAL_ASYNC_QUEUE.get_num_unfinalized_calls() == 0:
            mt_async._async_calls_queue = ForkFreeAsyncCallsQueue()
        else:
            logger.warning("Cannot swap _async_calls_queue while unfinalized calls exist")
            return False

        _ORIGINAL_FS_METHODS["prepare_write_data"] = fs_async.FileSystemWriterAsync.prepare_write_data
        _ORIGINAL_FS_METHODS["get_save_function_and_args"] = fs_async.FileSystemWriterAsync.get_save_function_and_args
        _ORIGINAL_FS_METHODS["preload_tensors"] = fs_async.FileSystemWriterAsync.preload_tensors
        _ORIGINAL_FS_METHODS["init_persistent_async_worker"] = mt_async.init_persistent_async_worker
        _ORIGINAL_FS_METHODS["get_async_strategy"] = getattr(torch_strategy, "get_async_strategy", None)

        def _forkfree_prepare_write_data(self, plan, planner) -> None:
            storage_plan = plan.storage_data
            if self.separation_hint:
                assert self.thread_count > 1, "thread_count must be at least 2 if separation_hint is provided"
            bins = self.thread_count // 2 if self.separation_hint is not None else self.thread_count
            item_buckets = fs_async._split_by_size_and_type(bins, plan.items)

            file_count = 0

            def gen_file(prefix: str = "") -> str:
                nonlocal file_count
                name = f"{prefix}{storage_plan.prefix}{file_count}{DEFAULT_SUFFIX}"
                file_count += 1
                return name

            self.write_buckets = []
            for group_name, group_buckets in fs_async._split_by_separation_hint(
                item_buckets, self.separation_hint
            ).items():
                for bucket in group_buckets:
                    bytes_data = [
                        (item, planner.resolve_data(item))
                        for item in bucket
                        if item.type == WriteItemType.BYTE_IO
                    ]
                    tensor_data = [
                        (item, planner.resolve_data(item).detach())
                        for item in bucket
                        if item.type != WriteItemType.BYTE_IO
                    ]
                    if bytes_data or tensor_data:
                        file_name = gen_file(prefix=group_name)
                        self.write_buckets.append(
                            (os.path.join(self.checkpoint_dir, file_name), file_name, (bytes_data, tensor_data))
                        )

            if self.write_buckets:
                assert len(self.write_buckets) <= self.thread_count, (
                    len(self.write_buckets),
                    self.thread_count,
                )
                # Pure in-process queue: no mp.get_context("spawn").Manager() helper process!
                self.results_queue = queue.Queue(maxsize=1)
            else:
                self.results_queue = None

        def _forkfree_get_save_function_and_args(self):
            if not self.write_buckets:
                return None, None, []
            transform_list = [self.transforms] if hasattr(self, "transforms") else []
            rank = dist.get_rank() if dist.is_initialized() else 0
            return (
                partial(write_preloaded_data_threaded, transform_list, self.use_msc),
                partial(snapshot_write_buckets_to_host_ram, self.write_buckets),
                [rank, self.write_buckets, self.results_queue],
            )

        def _forkfree_preload_tensors(write_buckets, non_blocking: bool = True):
            # Always pageable snapshot (non_blocking ignored by design to prevent cudaHostAlloc).
            return snapshot_write_buckets_to_host_ram(write_buckets)

        def _forkfree_init_persistent_async_worker():
            # Keep ForkFreeAsyncCallsQueue instead of spawning a persistent mp worker.
            mt_async._async_calls_queue = ForkFreeAsyncCallsQueue()

        _forkfree_preload_tensors.miles_forkfree_async = True
        _forkfree_get_save_function_and_args.miles_forkfree_async = True

        fs_async.FileSystemWriterAsync.prepare_write_data = _forkfree_prepare_write_data
        fs_async.FileSystemWriterAsync.get_save_function_and_args = _forkfree_get_save_function_and_args
        fs_async.FileSystemWriterAsync.preload_tensors = staticmethod(_forkfree_preload_tensors)
        mt_async.init_persistent_async_worker = _forkfree_init_persistent_async_worker
        if _ORIGINAL_FS_METHODS["get_async_strategy"] is not None:
            _orig_get_async_strategy = _ORIGINAL_FS_METHODS["get_async_strategy"]

            def _forkfree_get_async_strategy(async_strategy: str = "mcore", module=None):
                # Force Megatron's mcore async strategy so our patched fork-free FileSystemWriterAsync
                # is used instead of nvidia_resiliency_ext's nvrx writer (whose save_args[1] is None).
                return _orig_get_async_strategy("mcore", module=module)

            _forkfree_get_async_strategy.miles_forkfree_async = True
            torch_strategy.get_async_strategy = _forkfree_get_async_strategy

        global _ATEXIT_REGISTERED
        if not _ATEXIT_REGISTERED:
            atexit.register(_drain_local_async_threads_on_exit)
            _ATEXIT_REGISTERED = True

        _INSTALLED = True
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            logger.info("[WAVE2-ASYNC-CKPT] Installed fork-free Host-RAM threaded async distcp writer (pid=%d)", os.getpid())
        return True


def _drain_local_async_threads_on_exit() -> None:
    """Last-resort process exit guard: join any local writer thread without invoking collective dist ops."""
    try:
        import megatron.training.async_utils as mt_async
    except Exception:
        return
    q = getattr(mt_async, "_async_calls_queue", None)
    if q is None or not hasattr(q, "async_calls"):
        return
    for item in list(q.async_calls):
        caller = getattr(item, "async_caller", None)
        if caller is not None and hasattr(caller, "close"):
            try:
                caller.close(abort=False)
            except Exception:
                pass
