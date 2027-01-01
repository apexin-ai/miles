"""Wave 19A: Single-Pass Fused AVX-512 / OpenMP CPU AdamW for HybridDeviceOptimizer.

Eliminates ALL three bottlenecks exposed by the `v7` Kineto MRI scan of `Optimizer.step` (`9.18 s`):
  1. Pre-hook `bf16 -> fp32` grad scratch copy (`10 ms/bucket` = `~730 ms/step`)
  2. Post-hook `fp32 -> bf16` staging copy + `num_slots=2` `ev.synchronize()` stalls (`39 ms/bucket` = `~2.85 s/step`)
  3. 4-byte FP32 `m`/`v` DDR5 bloat (`3.64 TB/node` -> `1.82 TB/node` when `MILES_DSV41_CPU_ADAMW_STATE_DTYPE=bf16`,
     matching GPU `--exp-avg-dtype bf16` & freeing `-364 GiB/node` Host RAM!)

Compiles `fused_cpu_adamw_bf16.cpp` on-demand per host using `-O3 -fopenmp -march=native`
(atomic tmp+rename in `/tmp/miles_cpu_kernels/`, safe for 8 concurrent Ray ranks/node,
and portable across AVX-512BF16 / AVX-512F / non-AVX512 CPUs via `#ifdef` dispatch).

Controls (strictly opt-in, default `"0"`):
  - `MILES_DSV41_HDO_FAST_H2D=fused_bf16` (activates this single-pass fused CPU AdamW)
  - `MILES_DSV41_CPU_ADAMW_STATE_DTYPE=bf16|fp32` (default `"bf16"`)
  - `MILES_DSV41_HDO_RING_SLOTS=16` (default `"16"` non-blocking pinned H2D slots)
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import platform
import subprocess
import threading
from pathlib import Path
from typing import Optional

import torch

_CPP_SRC = Path(__file__).resolve().parent / "fused_cpu_adamw_bf16.cpp"
_LIB = None
_LIB_LOCK = threading.Lock()


def cpu_adamw_state_dtype() -> torch.dtype:
    raw = os.environ.get("MILES_DSV41_CPU_ADAMW_STATE_DTYPE", "bf16").strip().lower()
    if raw in ("fp32", "float32", "float", "f32"):
        return torch.float32
    return torch.bfloat16


def _cpu_isa_tag() -> str:
    tag = platform.machine() or "cpu"
    try:
        txt = Path("/proc/cpuinfo").read_text(errors="ignore")
        if "avx512_bf16" in txt:
            return f"{tag}_avx512bf16"
        if "avx512f" in txt:
            return f"{tag}_avx512f"
        if "avx2" in txt:
            return f"{tag}_avx2"
    except Exception:
        pass
    return f"{tag}_generic"


def get_fused_cpu_adamw_lib():
    """Compile (once per host/ISA, race-free) and load `fused_cpu_adamw_bf16.cpp`."""
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        src_bytes = _CPP_SRC.read_bytes()
        sha12 = hashlib.sha256(src_bytes).hexdigest()[:12]
        isa_tag = _cpu_isa_tag()
        cache_dir = Path(os.environ.get("MILES_CPU_KERNEL_CACHE", "/tmp/miles_cpu_kernels"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"lib_fused_cpu_adamw_{sha12}_{isa_tag}.so"

        if not so_path.exists():
            tmp_path = cache_dir / f".tmp_{os.getpid()}_{threading.get_ident()}_{so_path.name}"
            cmd = [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-fopenmp",
                "-march=native",
                "-shared",
                "-fPIC",
                str(_CPP_SRC),
                "-o",
                str(tmp_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                # Safe retry without -march=native in restricted/virtualized environments
                cmd_fb = [c for c in cmd if c != "-march=native"]
                res2 = subprocess.run(cmd_fb, capture_output=True, text=True)
                if res2.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile {_CPP_SRC}:\n{res.stderr}\nFallback:\n{res2.stderr}"
                    )
            os.replace(tmp_path, so_path)

        lib = ctypes.CDLL(str(so_path))
        lib.fused_cpu_adamw_isa_flags.argtypes = []
        lib.fused_cpu_adamw_isa_flags.restype = ctypes.c_int
        lib.fused_cpu_adamw_step.argtypes = [
            ctypes.c_void_p,  # p_ptr (fp32)
            ctypes.c_void_p,  # g_ptr (bf16/fp32)
            ctypes.c_void_p,  # m_ptr (bf16/fp32)
            ctypes.c_void_p,  # v_ptr (bf16/fp32)
            ctypes.c_void_p,  # out_ptr (bf16/fp32 or NULL)
            ctypes.c_int64,   # n
            ctypes.c_int,     # grad_is_bf16
            ctypes.c_int,     # state_is_bf16
            ctypes.c_int,     # out_is_bf16
            ctypes.c_float,   # lr
            ctypes.c_float,   # beta1
            ctypes.c_float,   # beta2
            ctypes.c_float,   # eps
            ctypes.c_float,   # weight_decay
            ctypes.c_float,   # inv_bc1
            ctypes.c_float,   # inv_sqrt_bc2
            ctypes.c_int,     # num_threads
        ]
        lib.fused_cpu_adamw_step.restype = ctypes.c_int
        _LIB = lib
        return _LIB


def fused_cpu_adamw_step_tensor(
    param_fp32: torch.Tensor,
    grad: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    *,
    step_num: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    out_buf: Optional[torch.Tensor] = None,
    num_threads: int = 0,
) -> None:
    """Execute one single-pass fused AVX-512/OpenMP AdamW update on contiguous CPU tensors."""
    assert param_fp32.device.type == "cpu" and param_fp32.dtype == torch.float32
    assert param_fp32.is_contiguous() and grad.is_contiguous()
    assert exp_avg.is_contiguous() and exp_avg_sq.is_contiguous()
    assert exp_avg.dtype == exp_avg_sq.dtype and exp_avg.dtype in (torch.bfloat16, torch.float32)
    assert grad.dtype in (torch.bfloat16, torch.float32)

    n = int(param_fp32.numel())
    if n == 0:
        return
    if out_buf is not None:
        assert out_buf.device.type == "cpu" and out_buf.is_contiguous()
        assert out_buf.numel() == n and out_buf.dtype in (torch.bfloat16, torch.float32)

    bc1 = 1.0 - (beta1 ** step_num)
    bc2 = 1.0 - (beta2 ** step_num)
    inv_bc1 = 1.0 / bc1
    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

    nt = int(num_threads) if num_threads > 0 else int(torch.get_num_threads())
    lib = get_fused_cpu_adamw_lib()
    rc = lib.fused_cpu_adamw_step(
        param_fp32.data_ptr(),
        grad.data_ptr(),
        exp_avg.data_ptr(),
        exp_avg_sq.data_ptr(),
        out_buf.data_ptr() if out_buf is not None else 0,
        n,
        1 if grad.dtype == torch.bfloat16 else 0,
        1 if exp_avg.dtype == torch.bfloat16 else 0,
        1 if (out_buf is not None and out_buf.dtype == torch.bfloat16) else 0,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        float(inv_bc1),
        float(inv_sqrt_bc2),
        nt,
    )
    if rc != 0:
        raise RuntimeError(f"fused_cpu_adamw_step failed rc={rc}")


def install_hdo_fused_cpu_adamw_hook(
    hdo,
    *,
    state_dtype: Optional[torch.dtype] = None,
    num_slots: Optional[int] = None,
    use_cuda_pin: Optional[bool] = None,
) -> dict:
    """Install Wave 19A single-pass fused AVX-512 CPU AdamW + non-blocking H2D ring on `HybridDeviceOptimizer`."""
    existing = getattr(hdo, "_wave19_fused_cpu_adamw_state", None)
    if existing is not None:
        return existing

    from miles.kernels.linear.b300_wave17_fusions import _PinnedH2DStagingRing, hdo_ring_slots

    # Ensure C++ shared library compiles cleanly before replacing hooks
    lib = get_fused_cpu_adamw_lib()
    st_dtype = cpu_adamw_state_dtype() if state_dtype is None else state_dtype
    slots = hdo_ring_slots() if num_slots is None else max(2, int(num_slots))
    use_pin = torch.cuda.is_available() if use_cuda_pin is None else bool(use_cuda_pin)
    pin_grads = bool(getattr(hdo, "pin_cpu_grads", True)) and use_pin

    ring = _PinnedH2DStagingRing(num_slots=slots, use_cuda_pin=use_pin)
    hdo._wave17_h2d_staging_ring = ring

    bf16_grad_bufs: dict[torch.Tensor, torch.Tensor] = {}
    grad_pending: dict[torch.Tensor, torch.Tensor] = {}
    stats = {
        "d2h_bf16_copies": 0,
        "d2h_bf16_bytes": 0,
        "fused_steps": 0,
        "fallback_steps": 0,
        "isa_flags": int(lib.fused_cpu_adamw_isa_flags()),
        "state_dtype": str(st_dtype),
        "ring_slots": slots,
    }
    state_obj = {
        "ring": ring,
        "bf16_grad_bufs": bf16_grad_bufs,
        "grad_pending": grad_pending,
        "pin_grads": pin_grads,
        "stats": stats,
    }
    hdo._wave19_fused_cpu_adamw_state = state_obj

    def _fused_set_sub_optimizer_grads():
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
                        grad_pending.pop(param, None)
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
                        grad_pending[param] = buf
                        stats["d2h_bf16_copies"] += 1
                        stats["d2h_bf16_bytes"] += int(buf.numel() * buf.element_size())
                    else:
                        if param not in hdo.cpu_copy_map_grad:
                            hdo.cpu_copy_map_grad[param] = torch.empty(
                                param.shape, dtype=param.dtype, pin_memory=pin_grads, device="cpu"
                            )
                        hdo.cpu_copy_map_grad[param].data.copy_(grad, non_blocking=grad.is_cuda)
                        grad_pending[param] = hdo.cpu_copy_map_grad[param]
                        param.grad = hdo.cpu_copy_map_grad[param]
            d2h_stream = getattr(hdo, "_d2h_stream", None)
            if d2h_stream is not None and torch.cuda.is_available():
                hdo._cpu_optimizer_map_data_event[cpu_opt] = d2h_stream.record_event()

    hdo._set_sub_optimizer_grads = _fused_set_sub_optimizer_grads

    for cpu_opt in getattr(hdo, "cpu_optimizers", ()):
        # Remove Megatron's original pageable/separate copy-back post-hook (we fuse H2D directly!)
        post_hooks = getattr(cpu_opt, "_optimizer_step_post_hooks", None)
        if isinstance(post_hooks, dict):
            to_del = [
                hid
                for hid, hfn in post_hooks.items()
                if getattr(hfn, "__name__", "") == "param_copy_back_gpu_hook"
                or getattr(hfn, "_wave17_staged", False)
            ]
            for hid in to_del:
                post_hooks.pop(hid, None)

        orig_opt_step = cpu_opt.step

        def _make_fused_opt_step(_opt=cpu_opt, _orig=orig_opt_step):
            def _fused_step(closure=None):
                loss = None
                if closure is not None:
                    with torch.enable_grad():
                        loss = closure()

                h2d_stream = getattr(hdo, "_h2d_stream", None)
                if h2d_stream is not None and torch.cuda.is_available():
                    h2d_stream.wait_stream(torch.cuda.current_stream())

                has_fallback = False
                for group in _opt.param_groups:
                    if group.get("amsgrad", False) or group.get("maximize", False):
                        has_fallback = True
                        break
                    lr = float(group["lr"])
                    beta1, beta2 = group["betas"]
                    eps = float(group["eps"])
                    wd = float(group["weight_decay"])

                    for param in group["params"]:
                        g = grad_pending.pop(param, None)
                        if g is None:
                            g = param.grad
                        if g is None:
                            continue
                        if (
                            param.dtype != torch.float32
                            or not param.is_contiguous()
                            or not g.is_contiguous()
                            or g.dtype not in (torch.bfloat16, torch.float32)
                        ):
                            has_fallback = True
                            break

                        st = _opt.state[param]
                        if len(st) == 0:
                            st["step"] = torch.tensor(0.0, dtype=torch.float32)
                            st["exp_avg"] = torch.zeros(param.shape, dtype=st_dtype, device="cpu")
                            st["exp_avg_sq"] = torch.zeros(param.shape, dtype=st_dtype, device="cpu")
                        elif st["exp_avg"].dtype != st_dtype:
                            # Preserve loaded checkpoint state while migrating to configured state_dtype
                            st["exp_avg"] = st["exp_avg"].to(dtype=st_dtype, device="cpu").contiguous()
                            st["exp_avg_sq"] = st["exp_avg_sq"].to(dtype=st_dtype, device="cpu").contiguous()

                        st["step"] += 1
                        step_num = int(st["step"].item())
                        gpu_param = hdo.cpu_copys_map_gpu_param[param]

                        # Reserve non-blocking pinned H2D staging slot, write directly inside AVX-512 loop!
                        slot_idx, stage_view = ring.acquire_slot(gpu_param)
                        fused_cpu_adamw_step_tensor(
                            param.data,
                            g,
                            st["exp_avg"],
                            st["exp_avg_sq"],
                            step_num=step_num,
                            lr=lr,
                            beta1=float(beta1),
                            beta2=float(beta2),
                            eps=eps,
                            weight_decay=wd,
                            out_buf=stage_view,
                        )
                        ring.commit_slot_to_gpu(slot_idx, stage_view, gpu_param, h2d_stream)
                        stats["fused_steps"] += 1

                    if has_fallback:
                        break

                if has_fallback:
                    # Restore grad for any remaining params and fall back to original AdamW
                    for group in _opt.param_groups:
                        for param in group["params"]:
                            g_rem = grad_pending.pop(param, None)
                            if g_rem is not None:
                                param.grad = g_rem.float() if g_rem.dtype != param.dtype else g_rem
                    res = _orig()
                    for group in _opt.param_groups:
                        for param in group["params"]:
                            gpu_param = hdo.cpu_copys_map_gpu_param[param]
                            ring.copy_param_to_gpu(param, gpu_param, h2d_stream)
                    stats["fallback_steps"] += 1
                    if h2d_stream is not None and torch.cuda.is_available():
                        h2d_stream.record_event().wait(torch.cuda.current_stream())
                    return res

                if h2d_stream is not None and torch.cuda.is_available():
                    h2d_stream.record_event().wait(torch.cuda.current_stream())
                return loss

            _fused_step._wave19_fused_cpu_adamw = True
            return _fused_step

        cpu_opt.step = _make_fused_opt_step()

    if os.environ.get("MILES_DSV41_MEM_DEBUG", "0") == "1":
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(
                f"[HDO-FUSED-CPU-ADAMW] Installed single-pass AVX-512 CPU AdamW "
                f"(isa_flags={stats['isa_flags']}, state_dtype={st_dtype}, ring_slots={slots})",
                flush=True,
            )
    return state_obj


def prealloc_cpu_opt_state_enabled() -> bool:
    """P0-1: pre-allocate CPU AdamW exp_avg/exp_avg_sq before Step 0 to keep Step-0 pinned slabs warm into Step 1."""
    return os.environ.get("MILES_DSV41_PREALLOC_CPU_OPT_STATE", "0").strip().lower() in ("1", "true", "yes", "on")


def _iter_hybrid_device_optimizers(optimizer) -> list:
    """Walk any Megatron optimizer hierarchy (ChainedOptimizer / DistributedOptimizer / HybridDeviceOptimizer)."""
    found = []
    seen: set[int] = set()
    stack = [optimizer]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if hasattr(cur, "cpu_optimizers") and hasattr(cur, "cpu_copys_map_gpu_param"):
            found.append(cur)
        chained = getattr(cur, "chained_optimizers", None)
        if chained:
            for child in chained:
                stack.append(child)
            continue
        try:
            inner = getattr(cur, "optimizer", None)
        except AssertionError:
            inner = None
        if inner is not None:
            stack.append(inner)
    return found


def prealloc_hdo_cpu_optimizer_state(
    optimizer,
    *,
    state_dtype: Optional[torch.dtype] = None,
    prealloc_bf16_grad_bufs: bool = True,
    prealloc_gpu_opt: bool = True,
    use_cuda_pin: Optional[bool] = None,
) -> dict:
    """Pre-allocate & physically commit CPU (and GPU) `exp_avg` / `exp_avg_sq` BEFORE Step 0 forward begins.

    Guarantees:
      1. **100% Checkpoint-Resume Safe**: parameters with non-empty `opt.state[param]`
         (loaded via `load_state_dict()`) are NEVER overwritten!
      2. **Immediate Physical RSS & HBM Commit**: allocates both offloaded CPU AdamW states and
         GPU sub-optimizer states (`FusedAdam.initialize_state`) BEFORE Step 0 starts so `/proc/meminfo`
         and GPU HBM immediately reflect steady-state Step 1+ memory (exposing any RAM/HBM OOM at
         startup instead of hours later at Step 0/1) and keeping the 512 MiB pinned `PP_OFFLOAD`
         slab pool warm straight into Step 1.
      3. **Idempotent**: safe to call multiple times (allocates 0 bytes on already-initialized params).
    """
    import time

    from miles.kernels.linear.b300_wave17_fusions import hdo_fast_h2d_mode

    t0 = time.perf_counter()
    hdos = _iter_hybrid_device_optimizers(optimizer)
    mode = hdo_fast_h2d_mode()
    prealloc_params = 0
    preserved_params = 0
    prealloc_bytes = 0
    prealloc_grad_bufs = 0
    prealloc_grad_bytes = 0
    prealloc_gpu_params = 0
    preserved_gpu_params = 0
    prealloc_gpu_bytes = 0
    resolved_dtypes: set[str] = set()

    for hdo in hdos:
        fused_state = getattr(hdo, "_wave19_fused_cpu_adamw_state", None)
        if mode == "fused_bf16" and fused_state is None:
            fused_state = install_hdo_fused_cpu_adamw_hook(
                hdo,
                state_dtype=state_dtype,
                use_cuda_pin=use_cuda_pin,
            )

        bf16_grad_bufs = fused_state["bf16_grad_bufs"] if fused_state is not None else None
        pin_grads = (
            bool(fused_state.get("pin_grads", False))
            if fused_state is not None
            else (
                bool(getattr(hdo, "pin_cpu_grads", True))
                and (torch.cuda.is_available() if use_cuda_pin is None else bool(use_cuda_pin))
            )
        )
        target_dtype = state_dtype if state_dtype is not None else (
            cpu_adamw_state_dtype() if mode == "fused_bf16" else None
        )

        for cpu_opt in getattr(hdo, "cpu_optimizers", ()):
            for group in cpu_opt.param_groups:
                for param in group["params"]:
                    st = cpu_opt.state[param]
                    st_dt = target_dtype if target_dtype is not None else param.dtype
                    resolved_dtypes.add(str(st_dt))
                    if len(st) > 0 and ("exp_avg" in st or "exp_avg_sq" in st):
                        preserved_params += 1
                    else:
                        st["step"] = torch.tensor(0.0, dtype=torch.float32)
                        st["exp_avg"] = torch.zeros(param.shape, dtype=st_dt, device="cpu")
                        st["exp_avg_sq"] = torch.zeros(param.shape, dtype=st_dt, device="cpu")
                        prealloc_params += 1
                        prealloc_bytes += 2 * int(st["exp_avg"].numel() * st["exp_avg"].element_size())

                    if prealloc_bf16_grad_bufs and bf16_grad_bufs is not None:
                        gpu_param = hdo.cpu_copys_map_gpu_param.get(param)
                        if (
                            gpu_param is not None
                            and gpu_param.dtype == torch.bfloat16
                            and param.dtype == torch.float32
                            and (param not in bf16_grad_bufs or bf16_grad_bufs[param].shape != param.shape)
                        ):
                            gbuf = torch.empty(
                                param.shape, dtype=torch.bfloat16, pin_memory=pin_grads, device="cpu"
                            )
                            bf16_grad_bufs[param] = gbuf
                            prealloc_grad_bufs += 1
                            prealloc_grad_bytes += int(gbuf.numel() * gbuf.element_size())

        gpu_opt = getattr(hdo, "gpu_optimizer", None)
        if prealloc_gpu_opt and gpu_opt is not None:
            use_rem = bool(getattr(gpu_opt, "store_param_remainders", False))
            has_te_init = callable(getattr(gpu_opt, "initialize_state", None))
            for group in gpu_opt.param_groups:
                for param in group["params"]:
                    st = gpu_opt.state[param]
                    if len(st) > 0 and ("exp_avg" in st or "exp_avg_sq" in st):
                        preserved_gpu_params += 1
                    else:
                        if has_te_init:
                            gpu_opt.initialize_state(param, use_rem and param.dtype == torch.bfloat16)
                        else:
                            st["step"] = torch.tensor(0.0, dtype=torch.float32)
                            st["exp_avg"] = torch.zeros_like(param)
                            st["exp_avg_sq"] = torch.zeros_like(param)
                        prealloc_gpu_params += 1
                        cur_st = gpu_opt.state[param]
                        for k in ("exp_avg", "exp_avg_sq", "master_param"):
                            t = cur_st.get(k)
                            if isinstance(t, torch.Tensor):
                                prealloc_gpu_bytes += int(t.numel() * t.element_size())

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if hdos and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        print(
            f"[PREALLOC-OPT] CPU: {prealloc_params} params ({prealloc_bytes / (1024 ** 3):.2f} GiB m+v, "
            f"dtype={sorted(resolved_dtypes)}), {prealloc_grad_bufs} bf16 grad bufs "
            f"({prealloc_grad_bytes / (1024 ** 3):.2f} GiB), preserved={preserved_params} | "
            f"GPU: {prealloc_gpu_params} params ({prealloc_gpu_bytes / (1024 ** 3):.2f} GiB), "
            f"preserved={preserved_gpu_params} in {dt_ms:.1f} ms",
            flush=True,
        )
    return {
        "hdo_count": len(hdos),
        "prealloc_params": prealloc_params,
        "preserved_params": preserved_params,
        "prealloc_bytes": prealloc_bytes,
        "prealloc_grad_bufs": prealloc_grad_bufs,
        "prealloc_grad_bytes": prealloc_grad_bytes,
        "prealloc_gpu_params": prealloc_gpu_params,
        "preserved_gpu_params": preserved_gpu_params,
        "prealloc_gpu_bytes": prealloc_gpu_bytes,
        "elapsed_ms": dt_ms,
    }
