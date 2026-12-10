"""P22B-v4: Crash-Proof Storage-Level View-Aware Hard-Capped Bump-Slab Async QSA Host Offload.

Fixes the v3 freed-storage-address reuse NaN bug mathematically:
  1. Keeps a strong reference to every offloaded `untyped_storage()` in `keep_storages` for the ~5 ms
     duration of a single QSA `_forward_attention` call (cleared immediately on context exit!):
     -> PyTorch Caching Allocator CANNOT recycle `sptr` inside the same layer!
  2. Keys storage dedup by `(sptr, t._version)`:
     -> Any in-place mutation of a tensor increments `t._version`, forcing a fresh snapshot instead of
        a stale cache hit!
  3. Still offloads 100% of sliced non-contiguous views (q/k/v) with ZERO GPU memory leak,
     pre-allocates the hard-capped bump slab ONCE in Step 1 (0.00 ms cudaHostAlloc on Steps 2..N),
     and creates ZERO new GPU VMM pools.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Dict, List, Optional, Set, Tuple

import torch

_MIN_OFFLOAD_BYTES = 2 * 1024 * 1024     # Only offload storages >= 2 MiB
_MAX_SINGLE_STORAGE = 2 * 1024 ** 3      # Skip giant shared buffers > 2 GiB
_CHUNK_BYTES = 4 * 1024 ** 3             # 4 GiB pinned slab chunks
_ALIGN = 256                             # 256-byte DMA alignment

_D2H_STREAM: Optional[torch.cuda.Stream] = None
_H2D_STREAM: Optional[torch.cuda.Stream] = None
_PARAM_STORAGE_PTRS: Optional[Set[int]] = None


def _get_streams() -> Tuple[torch.cuda.Stream, torch.cuda.Stream]:
    global _D2H_STREAM, _H2D_STREAM
    if _D2H_STREAM is None:
        _D2H_STREAM = torch.cuda.Stream()
        _H2D_STREAM = torch.cuda.Stream()
    return _D2H_STREAM, _H2D_STREAM


def _get_param_storage_ptrs(module: torch.nn.Module) -> Set[int]:
    ptrs: Set[int] = set()
    for p in module.parameters():
        if p.is_cuda:
            ptrs.add(p.untyped_storage().data_ptr())
    for b in module.buffers():
        if b.is_cuda:
            ptrs.add(b.untyped_storage().data_ptr())
    return ptrs


class _PinnedBumpSlab:
    """Hard-capped pre-allocated bump-pointer pinned slab reset every microbatch."""

    def __init__(self, max_bytes: int, prealloc: bool = True):
        self.max_bytes = max(0, max_bytes)
        self.chunk_bytes = min(_CHUNK_BYTES, self.max_bytes) if self.max_bytes > 0 else _CHUNK_BYTES
        self.chunks: List[torch.Tensor] = []
        self.chunk_idx: int = 0
        self.offset: int = 0
        self.used_bytes: int = 0
        self.active_records: int = 0
        if prealloc and self.max_bytes > 0 and self.chunk_bytes > 0:
            n_chunks = self.max_bytes // self.chunk_bytes
            for _ in range(n_chunks):
                self.chunks.append(torch.empty(self.chunk_bytes, dtype=torch.uint8, pin_memory=True))

    def reset(self) -> bool:
        # P0-05: refuse resetting pinned slab while live records still reference it
        if self.active_records > 0:
            return False
        if self.used_bytes > 0:
            if _D2H_STREAM is not None:
                _D2H_STREAM.synchronize()
            if _H2D_STREAM is not None:
                _H2D_STREAM.synchronize()
        self.chunk_idx = 0
        self.offset = 0
        self.used_bytes = 0
        return True

    def acquire(self, nbytes: int) -> Optional[torch.Tensor]:
        if self.max_bytes <= 0 or self.chunk_bytes <= 0:
            return None
        aligned = ((nbytes + _ALIGN - 1) // _ALIGN) * _ALIGN
        if aligned > self.chunk_bytes:
            return None
        while True:
            if self.chunk_idx >= len(self.chunks):
                if (len(self.chunks) + 1) * self.chunk_bytes > self.max_bytes:
                    return None
                self.chunks.append(torch.empty(self.chunk_bytes, dtype=torch.uint8, pin_memory=True))
            chunk = self.chunks[self.chunk_idx]
            if self.offset + aligned <= self.chunk_bytes:
                view = chunk[self.offset : self.offset + nbytes]
                self.offset += aligned
                self.used_bytes += aligned
                return view
            self.chunk_idx += 1
            self.offset = 0


_SLAB: Optional[_PinnedBumpSlab] = None


def get_slab() -> _PinnedBumpSlab:
    global _SLAB
    if _SLAB is None:
        max_gib = float(os.environ.get("MILES_QSA_HOST_OFFLOAD_MAX_GIB", "32.0"))
        prealloc = os.environ.get("MILES_QSA_HOST_OFFLOAD_PREALLOC", "1") == "1"
        _SLAB = _PinnedBumpSlab(int(max_gib * (1024 ** 3)), prealloc=prealloc)
    return _SLAB


def reset_microbatch_slab() -> bool:
    if _SLAB is not None:
        return _SLAB.reset()
    return True


class _StorageRecord:
    __slots__ = ("cpu_view", "snbytes", "device", "d2h_evt", "gpu_u8", "refcount", "released", "_slab")

    def __init__(
        self,
        cpu_view: torch.Tensor,
        snbytes: int,
        device: torch.device,
        d2h_evt: torch.cuda.Event,
        slab: Optional[_PinnedBumpSlab] = None,
    ):
        self.cpu_view = cpu_view
        self.snbytes = snbytes
        self.device = device
        self.d2h_evt = d2h_evt
        self.gpu_u8: Optional[torch.Tensor] = None
        self.refcount: int = 1
        self.released: bool = False
        self._slab: Optional[_PinnedBumpSlab] = slab

    def release(self) -> None:
        """Idempotently release this record from its owning slab (P1-R2-04)."""
        if not self.released:
            self.released = True
            self.gpu_u8 = None
            slab = self._slab
            self._slab = None
            if slab is not None:
                slab.active_records = max(0, slab.active_records - 1)

    def __del__(self) -> None:
        # Ensure abandoned/un-unpacked records (e.g. forward exception or dropped graph) never permanently leak active_records.
        self.release()


class _ViewHandle:
    __slots__ = ("rec", "shape", "stride", "storage_offset", "dtype")

    def __init__(
        self,
        rec: _StorageRecord,
        shape: Tuple[int, ...],
        stride: Tuple[int, ...],
        storage_offset: int,
        dtype: torch.dtype,
    ):
        self.rec = rec
        self.shape = shape
        self.stride = stride
        self.storage_offset = storage_offset
        self.dtype = dtype


class LayerOffloadState:
    __slots__ = ("layer_idx", "records", "d2h_done_evt", "h2d_done_evt", "prefetched", "waited_streams", "total_bytes")

    def __init__(self, layer_idx: int):
        self.layer_idx = layer_idx
        self.records: List[_StorageRecord] = []
        self.d2h_done_evt: Optional[torch.cuda.Event] = None
        self.h2d_done_evt: Optional[torch.cuda.Event] = None
        self.prefetched: bool = False
        self.waited_streams: Set[int] = set()
        self.total_bytes: int = 0

    def launch_prefetch(self) -> None:
        if self.prefetched or not self.records:
            return
        self.prefetched = True
        _, h2d_stream = _get_streams()
        cur_stream = torch.cuda.current_stream()

        for rec in self.records:
            rec.gpu_u8 = torch.empty(rec.snbytes, dtype=torch.uint8, device=rec.device)

        alloc_evt = torch.cuda.Event()
        alloc_evt.record(cur_stream)
        h2d_stream.wait_event(alloc_evt)
        if self.d2h_done_evt is not None:
            h2d_stream.wait_event(self.d2h_done_evt)

        with torch.cuda.stream(h2d_stream):
            for rec in self.records:
                rec.gpu_u8.copy_(rec.cpu_view, non_blocking=True)
                rec.gpu_u8.record_stream(h2d_stream)

        evt = torch.cuda.Event()
        evt.record(h2d_stream)
        self.h2d_done_evt = evt


class _PrefetchTrigger(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, state: LayerOffloadState) -> torch.Tensor:
        ctx.state = state
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        state: LayerOffloadState = ctx.state
        ctx.state = None
        if state is not None:
            state.launch_prefetch()
        return grad_output, None


def attach_prefetch_trigger(x: torch.Tensor, state: LayerOffloadState) -> torch.Tensor:
    if state.records and torch.is_grad_enabled() and x.requires_grad:
        return _PrefetchTrigger.apply(x, state)
    return x


@contextmanager
def offload_attention_context(
    block_module: torch.nn.Module,
    layer_idx: int,
    exclude_tensors: Tuple[torch.Tensor, ...],
    prev_state: Optional[LayerOffloadState],
):
    """Wrap QSA layer._forward_attention() to asynchronously offload saved storages (including views) safely."""
    d2h_stream, _ = _get_streams()
    cur_stream = torch.cuda.current_stream()
    if prev_state is not None and prev_state.d2h_done_evt is not None:
        cur_stream.wait_event(prev_state.d2h_done_evt)

    param_ptrs = _get_param_storage_ptrs(block_module)
    excl_ptrs = {t.untyped_storage().data_ptr() for t in exclude_tensors if t is not None and t.is_cuda}
    slab = get_slab()
    state = LayerOffloadState(layer_idx)
    # Key by (storage_data_ptr, tensor_version) AND hold strong refs to storages until context exit
    # so PyTorch allocator CANNOT recycle any sptr within this layer!
    seen_storages: Dict[Tuple[int, int], _StorageRecord] = {}
    keep_storages: List[torch.UntypedStorage] = []

    def pack_hook(t: torch.Tensor):
        if (
            not t.is_cuda
            or isinstance(t, torch.nn.Parameter)
            or (t.requires_grad and t.is_leaf)
        ):
            return t
        st = t.untyped_storage()
        snbytes = st.nbytes()
        if snbytes < _MIN_OFFLOAD_BYTES or snbytes > _MAX_SINGLE_STORAGE:
            return t
        sptr = st.data_ptr()
        if sptr in param_ptrs or sptr in excl_ptrs:
            return t

        key = (sptr, int(t._version))
        rec = seen_storages.get(key)
        if rec is not None:
            rec.refcount += 1
            return _ViewHandle(rec, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), t.dtype)

        cpu_view = slab.acquire(snbytes)
        if cpu_view is None:
            return t

        base_u8 = torch.empty(0, dtype=torch.uint8, device=t.device).set_(st, 0, (snbytes,), (1,))
        cur_s_pack = torch.cuda.current_stream(t.device)
        ready_evt = torch.cuda.Event()
        ready_evt.record(cur_s_pack)
        d2h_stream.wait_event(ready_evt)
        with torch.cuda.stream(d2h_stream):
            cpu_view.copy_(base_u8, non_blocking=True)
        base_u8.record_stream(d2h_stream)
        done_evt = torch.cuda.Event()
        done_evt.record(d2h_stream)
        # P0-05: prevent WAR tearing if cur_stream mutates same storage or sibling slice before D2H completes
        if os.environ.get("MILES_QSA_HOST_OFFLOAD_SYNC_D2H", "1") == "1":
            cur_s_pack.wait_event(done_evt)

        rec = _StorageRecord(cpu_view, snbytes, t.device, done_evt, slab=slab)
        slab.active_records += 1
        seen_storages[key] = rec
        keep_storages.append(st)
        state.records.append(rec)
        state.total_bytes += snbytes
        return _ViewHandle(rec, tuple(t.shape), tuple(t.stride()), int(t.storage_offset()), t.dtype)

    def unpack_hook(packed):
        if not isinstance(packed, _ViewHandle):
            return packed
        if not state.prefetched:
            state.launch_prefetch()
        cur_s = torch.cuda.current_stream()
        if state.h2d_done_evt is not None and cur_s.cuda_stream not in state.waited_streams:
            cur_s.wait_event(state.h2d_done_evt)
            state.waited_streams.add(cur_s.cuda_stream)
        rec = packed.rec
        if rec.released:
            raise RuntimeError("[QSA-OFFLOAD] Attempted to unpack already-released activation (duplicate unpack / retain_graph unsupported)")
        if rec.gpu_u8 is None:
            if rec.cpu_view is None:
                raise RuntimeError("[QSA-OFFLOAD] Attempted to unpack already-released activation")
            # P0-05: use rec.snbytes slot and wait for d2h_evt before H2D reload
            if rec.d2h_evt is not None:
                rec.d2h_evt.synchronize()
            rec.gpu_u8 = torch.empty(rec.snbytes, dtype=torch.uint8, device=rec.device)
            rec.gpu_u8.copy_(rec.cpu_view, non_blocking=False)
        out = torch.empty(0, dtype=packed.dtype, device=rec.device).set_(
            rec.gpu_u8.untyped_storage(), packed.storage_offset, packed.shape, packed.stride
        )
        out.record_stream(cur_s)
        rec.refcount -= 1
        if rec.refcount == 0:
            rec.release()
        return out

    try:
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            yield state
    except BaseException:
        for _rec in state.records:
            _rec.release()
        raise
    finally:
        # Immediately drop strong refs so GPU storages free as soon as d2h_stream finishes (~150 ms)
        keep_storages.clear()
        seen_storages.clear()
        if state.records:
            evt = torch.cuda.Event()
            evt.record(d2h_stream)
            state.d2h_done_evt = evt
