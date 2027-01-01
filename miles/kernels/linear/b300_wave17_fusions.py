"""Wave 17 B300 SFT Ceiling Fusion Primitives (`MILES_DSV41_HDO_FAST_H2D` + Pinned Carry Header).

Eliminates the #1 remaining software bottleneck uncovered by the 138 MiB `v5` full-step Kineto
trace (`140.03s / 447.34 TF/s`):

  1. `maybe_install_hdo_fast_h2d_hook` (`MILES_DSV41_HDO_FAST_H2D=1|pin|staging`):
     In `v5` Kineto, `700` offloaded FP32 master parameters in `HybridDeviceOptimizer` were stored
     in UNPINNED pageable CPU memory (pre-`c12d105c` Megatron-LM `.float()` dropped `pin_memory`),
     causing **`7,404.7 ms` of synchronous Pageable `Memcpy HtoD` at `6.6 GB/s`** (`45.54 GiB`)
     inside `AdamW.step`'s post-hook — blocking ALL overlap with CPU AdamW (`3.78 s`).
     - Mode `pin` (or `1`): Converts any unpinned CPU master param in-place to `pin_memory=True`
       (`0 GiB` net extra Host RAM; replaces pageable pages with pinned pages) and enforces
       `_h2d_stream.synchronize()` before CPU optimizer steps and master refreshes (exact `c12d105c`
       ordering guarantee on ANY Megatron-LM version, ZERO Megatron-LM diff!).
       Turns `7,404.7 ms` blocking Pageable HtoD -> `~806 ms` async Pinned HtoD (`56.5 GB/s`),
       100% overlapped with the `3.78 s` CPU AdamW (`-6.6 to -7.4 s/step`!).
     - Mode `staging`: Uses a 2-slot double-buffered reusable pinned staging ring (`~300 MiB/rank`
       instead of pinning `45.5 GiB/rank`, ideal for Host-RAM-tight 5N 1M!). Copies each updated
       FP32 CPU master into a pinned BF16/FP32 staging slot and issues async Pinned HtoD on
       `_h2d_stream` (halving PCIe traffic to `22.77 GiB` when `gpu_param.dtype == bfloat16`!).
  2. `pack_carry_header_pinned`:
     Replaces `v41_pack_carry`'s `2,560` tiny Pageable HtoD transfers (`header[0]=...` +
     `torch.tensor(flat_meta, device=...)`) with a single reusable pinned 48-int32 host buffer.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

import torch


def hdo_fast_h2d_mode() -> str:
    """Return normalized mode: `'0'` (disabled), `'pin'`, `'staging'`, `'bf16_io'`, or `'fused_bf16'`."""
    raw = os.environ.get("MILES_DSV41_HDO_FAST_H2D", "0").strip().lower()
    if raw in ("0", "", "false", "off", "no"):
        return "0"
    if raw in ("fused_bf16", "fused", "avx512", "fused_adamw"):
        return "fused_bf16"
    if raw in ("bf16_io", "bf16", "bf16_both", "half_pcie"):
        return "bf16_io"
    if raw in ("staging", "stage", "ring"):
        return "staging"
    return "pin"


def hdo_ring_slots() -> int:
    """Number of pinned H2D staging slots (`MILES_DSV41_HDO_RING_SLOTS`, default 16 to eliminate mid-bucket stalls)."""
    return max(2, int(os.environ.get("MILES_DSV41_HDO_RING_SLOTS", "16")))


def _iter_hdo_cpu_params(hdo):
    for opt in getattr(hdo, "cpu_optimizers", ()):
        for group in opt.param_groups:
            for p in group["params"]:
                yield p


def _wait_hdo_h2d_stream(hdo) -> None:
    """Ensure any prior async H2D reads of CPU masters have completed before host writes."""
    wait_fn = getattr(hdo, "_wait_h2d_copies", None)
    if wait_fn is not None:
        wait_fn()
        return
    h2d_stream = getattr(hdo, "_h2d_stream", None)
    if h2d_stream is not None:
        h2d_stream.synchronize()


def pin_hdo_cpu_masters(hdo, *, allow_cpu_mock: bool = False) -> dict[str, int]:
    """Pin all unpinned CPU master parameters in `HybridDeviceOptimizer` in-place (0 net Host RAM).

    Preserves Python `Parameter` object identity (`p.data = pinned`) so `optimizer.state[p]`,
    `cpu_copys_map_gpu_param[p]`, and `param_to_fp32_param` remain 100% valid.
    """
    pinned_count = 0
    already_pinned = 0
    pinned_bytes = 0
    use_pin = torch.cuda.is_available() and not allow_cpu_mock

    _wait_hdo_h2d_stream(hdo)
    seen: set[int] = set()
    for p in _iter_hdo_cpu_params(hdo):
        if id(p) in seen or not isinstance(p, torch.Tensor) or p.is_cuda:
            continue
        seen.add(id(p))
        if p.is_pinned():
            already_pinned += 1
            continue
        if use_pin:
            buf = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True)
            buf.copy_(p.data)
            p.data = buf
        else:
            # Pure-CPU test path: clone buffer & mark mock attribute
            buf = torch.empty(p.shape, dtype=p.dtype, device="cpu")
            buf.copy_(p.data)
            p.data = buf
            p._wave17_mock_pinned = True
        pinned_count += 1
        pinned_bytes += int(p.numel() * p.element_size())

    if pinned_count > 0 and os.environ.get("MILES_DSV41_MEM_DEBUG", "0") == "1":
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[HDO-FAST-H2D] Pinned {pinned_count} CPU master params "
                f"({pinned_bytes / (1024 ** 3):.2f} GiB; {already_pinned} already pinned)",
                flush=True,
            )
    return {
        "pinned_count": pinned_count,
        "already_pinned": already_pinned,
        "pinned_bytes": pinned_bytes,
    }


class _PinnedH2DStagingRing:
    """Double-buffered reusable pinned host staging ring for zero-pin-bloat HDO copy-back."""

    def __init__(self, num_slots: int = 2, *, use_cuda_pin: Optional[bool] = None):
        self.num_slots = max(2, int(num_slots))
        self.use_cuda_pin = torch.cuda.is_available() if use_cuda_pin is None else bool(use_cuda_pin)
        self.slots: list[Optional[torch.Tensor]] = [None] * self.num_slots
        self.events: list[Optional[torch.cuda.Event]] = [None] * self.num_slots
        self.cursor: int = 0
        self.copies: int = 0
        self.bytes_transferred: int = 0

    def acquire_slot(self, gpu_param: torch.Tensor) -> tuple[int, torch.Tensor]:
        """Wait only for the oldest ring slot (non-blocking when num_slots >= bucket_size) and return staging view."""
        idx = self.cursor
        self.cursor = (self.cursor + 1) % self.num_slots
        ev = self.events[idx]
        if ev is not None:
            ev.synchronize()
            self.events[idx] = None

        dst_dtype = gpu_param.dtype
        nbytes = int(gpu_param.numel() * gpu_param.element_size())
        buf = self.slots[idx]
        if buf is None or buf.numel() < nbytes:
            alloc = max(nbytes, 16 * 1024 * 1024)
            buf = torch.empty(alloc, dtype=torch.uint8, device="cpu", pin_memory=self.use_cuda_pin)
            self.slots[idx] = buf

        stage_view = buf[:nbytes].view(dst_dtype).view(gpu_param.shape)
        return idx, stage_view

    def commit_slot_to_gpu(
        self, idx: int, stage_view: torch.Tensor, gpu_param: torch.Tensor, h2d_stream
    ) -> None:
        """Issue async pinned H2D from `stage_view` to `gpu_param` and record completion event."""
        nbytes = int(gpu_param.numel() * gpu_param.element_size())
        if gpu_param.is_cuda and h2d_stream is not None:
            with torch.cuda.stream(h2d_stream):
                gpu_param.data.copy_(stage_view, non_blocking=True)
            new_ev = torch.cuda.Event()
            new_ev.record(h2d_stream)
            self.events[idx] = new_ev
        else:
            gpu_param.data.copy_(stage_view)

        self.copies += 1
        self.bytes_transferred += nbytes

    def copy_param_to_gpu(self, cpu_param: torch.Tensor, gpu_param: torch.Tensor, h2d_stream) -> None:
        idx, stage_view = self.acquire_slot(gpu_param)
        stage_view.copy_(cpu_param.data)
        self.commit_slot_to_gpu(idx, stage_view, gpu_param, h2d_stream)

    def release(self) -> None:
        for i, ev in enumerate(self.events):
            if ev is not None:
                ev.synchronize()
                self.events[i] = None
        for i in range(self.num_slots):
            self.slots[i] = None


def install_hdo_staging_hook(
    hdo, *, use_cuda_pin: Optional[bool] = None, num_slots: Optional[int] = None
) -> _PinnedH2DStagingRing:
    """Replace each CPU sub-optimizer's copy-back post-hook with non-blocking pinned staging ring."""
    ring = getattr(hdo, "_wave17_h2d_staging_ring", None)
    if ring is not None:
        return ring
    slots = hdo_ring_slots() if num_slots is None else max(2, int(num_slots))
    ring = _PinnedH2DStagingRing(num_slots=slots, use_cuda_pin=use_cuda_pin)
    hdo._wave17_h2d_staging_ring = ring

    for cpu_opt in getattr(hdo, "cpu_optimizers", ()):
        # Clear Megatron's original pageable copy-back post-hook(s) on this CPU sub-optimizer
        post_hooks = getattr(cpu_opt, "_optimizer_step_post_hooks", None)
        if isinstance(post_hooks, dict):
            to_del = [
                hid
                for hid, hfn in post_hooks.items()
                if getattr(hfn, "__name__", "") == "param_copy_back_gpu_hook"
            ]
            for hid in to_del:
                post_hooks.pop(hid, None)

        def _make_staged_hook(_ring=ring, _hdo=hdo):
            def _staged_param_copy_back_gpu_hook(optimizer, args, kwargs):
                h2d_stream = getattr(_hdo, "_h2d_stream", None)
                if h2d_stream is not None and torch.cuda.is_available():
                    h2d_stream.wait_stream(torch.cuda.current_stream())
                for group in optimizer.param_groups:
                    for param in group["params"]:
                        gpu_param = _hdo.cpu_copys_map_gpu_param[param]
                        _ring.copy_param_to_gpu(param, gpu_param, h2d_stream)
                if h2d_stream is not None and torch.cuda.is_available():
                    h2d_stream.record_event().wait(torch.cuda.current_stream())

            _staged_param_copy_back_gpu_hook._wave17_staged = True
            return _staged_param_copy_back_gpu_hook

        cpu_opt.register_step_post_hook(_make_staged_hook())

    return ring


def install_hdo_bf16_io_hook(hdo, *, use_cuda_pin: Optional[bool] = None) -> dict:
    """Install Wave 18 BF16 D2H + BF16 H2D hooks on `HybridDeviceOptimizer` (`2x` less PCIe & `-540 GiB` Host RAM).

    - D2H: Transfers BF16 `decoupled_grad`/`grad` directly into pinned BF16 CPU buffers (22.77 GiB
      instead of 45.55 GiB, eliminating 807 GPU `direct_copy_cast<float>` kernels and halving pinned
      grad RAM). Right after `d2h_event.synchronize()` (in `cpu_opt` pre-hook), upcasts BF16->FP32
      into a reusable CPU scratch buffer (100% bit-exact FP32 AdamW math!).
    - H2D: Uses 2-slot double-buffered pinned BF16 staging ring (`_PinnedH2DStagingRing`, ~300 MiB/rank),
      halving H2D PCIe traffic to 22.77 GiB and eliminating 807 GPU `bfloat16_copy_kernel` casts +
      364 GiB/node pinned FP32 master RAM.
    - Fully compatible with both 1-param-per-optimizer and `MILES_HDO_FAST_BUCKETS=1` (64 buckets).
    """
    state = getattr(hdo, "_wave18_bf16_io_state", None)
    if state is not None:
        return state

    ring = install_hdo_staging_hook(hdo, use_cuda_pin=use_cuda_pin)
    pin_grads = bool(getattr(hdo, "pin_cpu_grads", True)) and (
        torch.cuda.is_available() if use_cuda_pin is None else bool(use_cuda_pin)
    )
    bf16_grad_bufs: dict[torch.Tensor, torch.Tensor] = {}
    bf16_grad_pending: dict[torch.Tensor, torch.Tensor] = {}
    fp32_scratch_slots: list[Optional[torch.Tensor]] = []
    stats = {"d2h_bf16_copies": 0, "d2h_bf16_bytes": 0}
    state = {
        "ring": ring,
        "bf16_grad_bufs": bf16_grad_bufs,
        "bf16_grad_pending": bf16_grad_pending,
        "fp32_scratch_slots": fp32_scratch_slots,
        "stats": stats,
    }
    hdo._wave18_bf16_io_state = state

    def _get_fp32_scratch(slot_idx: int, shape: torch.Size) -> torch.Tensor:
        numel = 1
        for d in shape:
            numel *= d
        while len(fp32_scratch_slots) <= slot_idx:
            fp32_scratch_slots.append(None)
        buf = fp32_scratch_slots[slot_idx]
        if buf is None or buf.numel() < numel:
            buf = torch.empty(numel, dtype=torch.float32, device="cpu")
            fp32_scratch_slots[slot_idx] = buf
        return buf[:numel].view(shape)

    def _bf16_set_sub_optimizer_grads():
        if getattr(hdo, "param_update_in_fp32", False):
            for param in getattr(hdo, "param_to_fp32_param", ()):
                if param in hdo.gpu_params_map_cpu_copy:
                    continue
                fp32_param = hdo.param_to_fp32_param[param]
                grad = getattr(param, "decoupled_grad", param.grad)
                if grad is not None:
                    fp32_param.grad = grad.to(fp32_param.dtype)
                    fp32_param.requires_grad = True
                else:
                    fp32_param.requires_grad = False

        for cpu_opt in getattr(hdo, "cpu_optimizers", ()):
            for group in cpu_opt.param_groups:
                for param in group["params"]:
                    gpu_param = hdo.cpu_copys_map_gpu_param[param]
                    grad = getattr(gpu_param, "decoupled_grad", gpu_param.grad)
                    if grad is None:
                        param.requires_grad = False
                        param.grad = None
                        bf16_grad_pending.pop(param, None)
                        continue
                    param.requires_grad = False
                    if grad.dtype == torch.bfloat16 and param.dtype == torch.float32:
                        buf = bf16_grad_bufs.get(param)
                        if buf is None or buf.shape != param.shape:
                            buf = torch.empty(
                                param.shape, dtype=torch.bfloat16, pin_memory=pin_grads, device="cpu"
                            )
                            bf16_grad_bufs[param] = buf
                        buf.copy_(grad, non_blocking=grad.is_cuda)
                        bf16_grad_pending[param] = buf
                        stats["d2h_bf16_copies"] += 1
                        stats["d2h_bf16_bytes"] += int(buf.numel() * buf.element_size())
                    else:
                        bf16_grad_pending.pop(param, None)
                        if param not in hdo.cpu_copy_map_grad:
                            hdo.cpu_copy_map_grad[param] = torch.empty(
                                param.shape, dtype=param.dtype, pin_memory=pin_grads, device="cpu"
                            )
                            param.grad = hdo.cpu_copy_map_grad[param]
                        hdo.cpu_copy_map_grad[param].data.copy_(grad, non_blocking=grad.is_cuda)
            d2h_stream = getattr(hdo, "_d2h_stream", None)
            if d2h_stream is not None and torch.cuda.is_available():
                hdo._cpu_optimizer_map_data_event[cpu_opt] = d2h_stream.record_event()

    hdo._set_sub_optimizer_grads = _bf16_set_sub_optimizer_grads

    for cpu_opt in getattr(hdo, "cpu_optimizers", ()):
        def _make_pre_hook(_pending=bf16_grad_pending):
            def _bf16_upcast_pre_hook(optimizer, args, kwargs):
                slot_idx = 0
                for group in optimizer.param_groups:
                    for param in group["params"]:
                        bf16_buf = _pending.pop(param, None)
                        if bf16_buf is not None:
                            scratch = _get_fp32_scratch(slot_idx, param.shape)
                            scratch.copy_(bf16_buf)
                            param.grad = scratch
                            slot_idx += 1

            _bf16_upcast_pre_hook._wave18_bf16_pre = True
            return _bf16_upcast_pre_hook

        cpu_opt.register_step_pre_hook(_make_pre_hook())

    return state


def maybe_install_hdo_fast_h2d_hook(*, force: bool = False) -> bool:
    """Install opt-in `MILES_DSV41_HDO_FAST_H2D` hook onto `HybridDeviceOptimizer` (zero Megatron diff)."""
    mode = hdo_fast_h2d_mode()
    if not force and mode == "0":
        return False
    try:
        from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
    except Exception:
        return False

    if getattr(HybridDeviceOptimizer.step, "_miles_wave17_hdo_hooked", False):
        return True

    orig_step = HybridDeviceOptimizer.step

    def _wave17_hdo_step(self, *args, **kwargs):
        cur_mode = hdo_fast_h2d_mode()
        if cur_mode == "pin":
            if not getattr(self, "_wave17_masters_pinned", False):
                pin_hdo_cpu_masters(self)
                self._wave17_masters_pinned = True
            # Guarantee previous step's async H2D completed before CPU AdamW overwrites masters
            _wait_hdo_h2d_stream(self)
        elif cur_mode == "fused_bf16":
            from miles.kernels.optimizer.fused_cpu_adamw import install_hdo_fused_cpu_adamw_hook

            install_hdo_fused_cpu_adamw_hook(self)
        elif cur_mode == "bf16_io":
            install_hdo_bf16_io_hook(self)
        elif cur_mode == "staging":
            install_hdo_staging_hook(self)
        return orig_step(self, *args, **kwargs)

    _wave17_hdo_step._miles_wave17_hdo_hooked = True
    _wave17_hdo_step._miles_wave17_orig = orig_step
    HybridDeviceOptimizer.step = _wave17_hdo_step

    # Also guard master-refresh methods on pre-c12d105c Megatron images
    for mname in ("update_fp32_param_by_new_param", "_update_fp32_params_by_new_state"):
        orig_m = getattr(HybridDeviceOptimizer, mname, None)
        if orig_m is not None and not getattr(orig_m, "_miles_wave17_hdo_guarded", False):

            def _make_guarded(_fn):
                def _guarded(self, *args, **kwargs):
                    if hdo_fast_h2d_mode() != "0":
                        _wait_hdo_h2d_stream(self)
                    return _fn(self, *args, **kwargs)

                _guarded._miles_wave17_hdo_guarded = True
                return _guarded

            setattr(HybridDeviceOptimizer, mname, _make_guarded(orig_m))

    return True


# ---------------------------------------------------------------------------
# 2. Pinned Reusable Carry Header Builder (eliminates 2,560 Pageable HtoD calls)
# ---------------------------------------------------------------------------

_PINNED_CARRY_HEADER_RING_SIZE = 64
_PINNED_CARRY_HEADER_CACHE: dict[int, tuple[torch.Tensor, list[int]]] = {}


def pack_carry_header_pinned(
    n_sections: int,
    flat_meta: Sequence[int],
    header_ints: int,
    device: torch.device,
) -> torch.Tensor:
    """Build `[header_ints]` int32 carry header via ONE reusable 64-slot pinned ring HtoD (0 pageable HtoD)."""
    if device.type != "cuda":
        header = torch.zeros(header_ints, dtype=torch.int32, device=device)
        header[0] = n_sections
        if flat_meta:
            header[1 : 1 + len(flat_meta)] = torch.tensor(flat_meta, dtype=torch.int32, device=device)
        return header

    entry = _PINNED_CARRY_HEADER_CACHE.get(header_ints)
    if entry is None:
        ring = torch.zeros(
            (_PINNED_CARRY_HEADER_RING_SIZE, header_ints),
            dtype=torch.int32,
            device="cpu",
            pin_memory=True,
        )
        entry = (ring, [0])
        _PINNED_CARRY_HEADER_CACHE[header_ints] = entry
    ring, cur_box = entry
    slot = cur_box[0]
    cur_box[0] = (slot + 1) % _PINNED_CARRY_HEADER_RING_SIZE
    host_buf = ring[slot]
    host_buf.zero_()
    host_buf[0] = n_sections
    for i, v in enumerate(flat_meta):
        host_buf[1 + i] = int(v)
    return host_buf.to(device, non_blocking=True)
