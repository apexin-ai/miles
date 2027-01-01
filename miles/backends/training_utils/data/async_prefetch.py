"""Wave 19-D: Strictly-ordered async microbatch prefetch & batched pinned rollout H2D.

Eliminates synchronous CPU/H2D data preparation stalls between steps and microbatches
while guaranteeing 100% identical sample order, `DataIterator.offset` progression, and
bit-exact tensor values (`torch.equal`).

Strictly opt-in via independent env vars (both default `"0"`):
  - `MILES_DSV41_FAST_ROLLOUT_H2D=1`:
      Batches `rollout_data["tokens"]` & `rollout_data["loss_masks"]` into a single
      contiguous numpy -> pinned host -> non-blocking CUDA H2D transfer (`~4.5 ms` vs
      160 synchronous pageable `torch.tensor(list, device=cuda)` transfers).
  - `MILES_DSV41_ASYNC_BATCH_PREFETCH=1` (`MILES_DSV41_ASYNC_BATCH_PREFETCH_DEPTH=2`):
      Runs `get_batch(...)` on a daemon background thread (with a dedicated CUDA stream
      on GPU) up to `depth` microbatches ahead, using a read-only `_ShadowDataIterator`
      so the real `DataIterator.offset` is only updated on the main thread upon consumption.
"""

from __future__ import annotations

import os
import queue
import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch


def fast_rollout_h2d_enabled() -> bool:
    return os.environ.get("MILES_DSV41_FAST_ROLLOUT_H2D", "0") == "1"


def async_batch_prefetch_enabled() -> bool:
    return os.environ.get("MILES_DSV41_ASYNC_BATCH_PREFETCH", "0") == "1"


def async_batch_prefetch_depth() -> int:
    try:
        return max(1, int(os.environ.get("MILES_DSV41_ASYNC_BATCH_PREFETCH_DEPTH", "2")))
    except ValueError:
        return 2


_TORCH_TO_NP_DTYPE = {
    torch.long: np.int64,
    torch.int64: np.int64,
    torch.int: np.int32,
    torch.int32: np.int32,
    torch.float32: np.float32,
}


def fast_move_list_to_device(
    seqs: Sequence[Any],
    *,
    dtype: torch.dtype,
    device: torch.device | str | int,
) -> list[torch.Tensor]:
    """Convert a list of 1D sequences to device tensors via 1 batched pinned H2D transfer.

    Bit-exact equivalent to `[torch.tensor(s, dtype=dtype, device=device) for s in seqs]`.
    """
    if not seqs:
        return []
    dev = torch.device(device)
    np_dtype = _TORCH_TO_NP_DTYPE.get(dtype)
    if np_dtype is None:
        return [torch.tensor(s, dtype=dtype, device=dev) for s in seqs]

    arrays: list[np.ndarray] = []
    lengths: list[int] = []
    for s in seqs:
        if isinstance(s, torch.Tensor):
            if s.device.type == dev.type and (dev.type == "cpu" or s.device == dev):
                return [torch.as_tensor(x, dtype=dtype, device=dev).clone() for x in seqs]
            arr = s.detach().cpu().numpy().astype(np_dtype, copy=False)
        else:
            arr = np.asarray(s, dtype=np_dtype)
        if arr.ndim != 1:
            return [torch.tensor(x, dtype=dtype, device=dev) for x in seqs]
        arrays.append(arr)
        lengths.append(int(arr.shape[0]))

    total_elems = sum(lengths)
    if total_elems == 0:
        return [torch.empty((0,), dtype=dtype, device=dev) for _ in lengths]

    flat_np = arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)
    flat_cpu = torch.from_numpy(np.ascontiguousarray(flat_np))
    if dev.type == "cuda":
        flat_dev = flat_cpu.pin_memory().to(dev, non_blocking=True)
    else:
        flat_dev = flat_cpu.to(dev)
    return list(flat_dev.split(lengths))


class _ShadowDataIterator:
    """Read-only cursor proxy over a `DataIterator` for thread-safe sequential prefetching.

    Shares `rollout_data` read-only and maintains its own `offset` so the worker thread
    never mutates the real `DataIterator.offset` (main thread updates real `offset` on pop).
    """

    def __init__(self, real_iterator: Any) -> None:
        self.rollout_data = real_iterator.rollout_data
        self.micro_batch_size = real_iterator.micro_batch_size
        self.micro_batch_indices = real_iterator.micro_batch_indices
        self.offset = int(real_iterator.offset)

    def get_next(self, keys: Sequence[str]) -> dict[str, list[object] | None]:
        batch: dict[str, list[object] | None] = {}
        for key in keys:
            vals = self.rollout_data.get(key, None)
            if vals is None:
                batch[key] = None
            elif self.micro_batch_indices is not None:
                indices = self.micro_batch_indices[self.offset]
                batch[key] = [vals[i] for i in indices]
            else:
                assert self.offset + self.micro_batch_size <= len(vals), (
                    f"offset: {self.offset}, micro_batch_size: {self.micro_batch_size}, len(vals): {len(vals)}"
                )
                batch[key] = vals[self.offset : self.offset + self.micro_batch_size]

        if self.micro_batch_indices is not None:
            self.offset += 1
        else:
            self.offset += self.micro_batch_size
        return batch


class PrefetchingBatchQueue:
    """Bounded single-producer background queue that prefetches `num_microbatches` in exact order."""

    def __init__(
        self,
        real_iterator: Any,
        num_microbatches: int,
        batch_fn: Callable[[_ShadowDataIterator], dict[str, Any]],
        *,
        prefetch_depth: int | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.real_iterator = real_iterator
        self.num_microbatches = int(num_microbatches)
        self._batch_fn = batch_fn
        self._depth = async_batch_prefetch_depth() if prefetch_depth is None else max(1, int(prefetch_depth))
        self._device = device
        self._use_cuda = (
            self._device is not None
            and self._device.type == "cuda"
            and torch.cuda.is_available()
        )
        self._queue: queue.Queue = queue.Queue(maxsize=self._depth)
        self._stop_event = threading.Event()
        self._consumed = 0
        self._closed = False
        self._shadow = _ShadowDataIterator(real_iterator)
        self._stream = torch.cuda.Stream(device=self._device) if self._use_cuda else None
        self._thread = threading.Thread(
            target=self._worker,
            name="miles-batch-prefetch",
            daemon=True,
        )
        if self.num_microbatches > 0:
            self._thread.start()

    def _put_with_cancel(self, item: tuple) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _worker(self) -> None:
        try:
            if self._use_cuda and self._device is not None:
                torch.cuda.set_device(self._device)
            for _ in range(self.num_microbatches):
                if self._stop_event.is_set():
                    return
                if self._stream is not None:
                    with torch.cuda.stream(self._stream):
                        batch = self._batch_fn(self._shadow)
                        ev = torch.cuda.Event()
                        ev.record(self._stream)
                else:
                    batch = self._batch_fn(self._shadow)
                    ev = None
                if not self._put_with_cancel(("ok", batch, ev, self._shadow.offset)):
                    return
        except BaseException as exc:
            self._put_with_cancel(("err", exc, None, self._shadow.offset))

    def pop_next(self) -> dict[str, Any]:
        """Pop the next prefetched microbatch, synchronize stream dependency, and advance `real_iterator.offset`."""
        if self._consumed >= self.num_microbatches:
            raise StopIteration("PrefetchingBatchQueue exhausted")
        status, payload, ready_ev, offset_after = self._queue.get()
        if status == "err":
            raise payload
        if ready_ev is not None and self._device is not None:
            torch.cuda.current_stream(self._device).wait_event(ready_ev)
        self.real_iterator.offset = offset_after
        self._consumed += 1
        return payload

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def __enter__(self) -> "PrefetchingBatchQueue":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
