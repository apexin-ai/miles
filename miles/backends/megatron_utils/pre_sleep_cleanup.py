"""Opt-in pre-sleep cache cleanup & Megatron grad-release hooks (HOTFIX-S20/S21/S22).

ALL hooks and cleanups are **strictly opt-in (default OFF)** so non-opted-in runs
(Qwen, GLM, shared-critic, retained-graph / double-backward workloads) incur zero
monkey-patching, zero `gc.get_objects()` scans, and zero autograd mutation.

Explicit opt-in environment switches (truthy ONLY on `1`/`true`/`yes`/`on`; unset,
empty, `0`, `false`, or unrecognized strings evaluate to `False`):
- `MILES_PRE_SLEEP_CLEANUP=1` (alias `DSV41_ENABLE_PRE_SLEEP_HOOK=1`):
  Enables deterministic model-owned cache reset in `MegatronTrainRayActor.sleep()`
  (`all_gather_cp.cache_clear()` and `config.v41_runtime.reset()`). Does NOT scan
  `gc.get_objects()` and does NOT mutate any arbitrary tensor references.
- `MILES_PRE_SLEEP_CKPT_GRAD_CLEAR=1` (alias `DSV41_ENABLE_CKPT_BWD_GRAD_CLEAR=1`):
  Wraps `CheckpointFunction.backward` + `detach_variable` to clear `inp.grad = None`
  strictly on temporary leaf tensors created DIRECTLY by `CheckpointFunction.backward`
  (verified via caller code object `sys._getframe(1).f_code is orig_backward.__code__`),
  never touching `detach_variable` calls made by user backward hooks.
- `MILES_PRE_SLEEP_OFFLOAD_EXIT_CLEAR=1` (alias `DSV41_ENABLE_OFFLOAD_EXIT_CLEAR=1`):
  Wraps `FineGrainedActivationOffloadingInterface.__exit__` to clear `self.tensor = None`
  in `finally:` even when `self.offload=False`.
- `MILES_PRE_SLEEP_GRADFN_SCAN=1`:
  Read-only diagnostic scan of live non-Parameter `grad_fn != None` tensors in `sleep()`
  (never mutates any references).
- `MILES_PRE_SLEEP_GRADFN_UNLINK=1` (alias `DSV41_ENABLE_PRE_SLEEP_GRADFN_UNLINK=1`):
  Explicit emergency opt-in for post-step `grad_fn` anchor detaching (default OFF;
  must NEVER be enabled on retained-graph or double-backward workloads).
"""

from __future__ import annotations

import collections
import functools
import gc
import json
import logging
import os
import sys
import threading
import time
import types
from typing import Any

logger = logging.getLogger(__name__)

ENV_PRE_SLEEP_CLEANUP = ("MILES_PRE_SLEEP_CLEANUP", "DSV41_ENABLE_PRE_SLEEP_HOOK")
ENV_CKPT_BWD_GRAD_CLEAR = ("MILES_PRE_SLEEP_CKPT_GRAD_CLEAR", "DSV41_ENABLE_CKPT_BWD_GRAD_CLEAR")
ENV_OFFLOAD_EXIT_CLEAR = ("MILES_PRE_SLEEP_OFFLOAD_EXIT_CLEAR", "DSV41_ENABLE_OFFLOAD_EXIT_CLEAR")
ENV_GRADFN_SCAN = ("MILES_PRE_SLEEP_GRADFN_SCAN",)
ENV_GRADFN_UNLINK = ("MILES_PRE_SLEEP_GRADFN_UNLINK", "DSV41_ENABLE_PRE_SLEEP_GRADFN_UNLINK")

_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

CP_UTILS_MODULE = "miles_plugins.models.deepseek_v4.ops.cp_utils"
_V41_RUNTIME_ATTRS = ("latent", "index_k", "pre", "input_ids", "topk", "candidates")
_GIB = float(1024**3)
_MIB = float(1024**2)

_ACTIVE_DETACHED_LOCAL = threading.local()


def _env_opt_in(keys: tuple[str, ...]) -> bool:
    """Return True ONLY if an env key is explicitly set to 1/true/yes/on. Primary key wins if set."""
    for key in keys:
        if key in os.environ:
            return os.environ[key].strip().lower() in _TRUTHY_VALUES
    return False


def _get_active_detached_frames() -> list[list[Any]]:
    frames = getattr(_ACTIVE_DETACHED_LOCAL, "frames", None)
    if frames is None:
        frames = []
        _ACTIVE_DETACHED_LOCAL.frames = frames
    return frames


def _get_cuda_allocated_gib() -> float:
    torch = sys.modules.get("torch")
    if torch is None:
        return 0.0
    try:
        if not torch.cuda.is_available() or not torch.cuda.is_initialized():
            return 0.0
        return float(torch.cuda.memory_allocated()) / _GIB
    except Exception:
        return 0.0


def _iter_model_configs(model: Any) -> list[Any]:
    if model is None:
        return []
    stack: list[tuple[Any, int]] = [(model, 0)]
    seen_objs: set[int] = set()
    seen_cfgs: set[int] = set()
    configs: list[Any] = []
    while stack:
        obj, depth = stack.pop()
        if obj is None or depth > 8:
            continue
        oid = id(obj)
        if oid in seen_objs:
            continue
        seen_objs.add(oid)
        if isinstance(obj, (list, tuple)):
            for item in obj:
                stack.append((item, depth + 1))
            continue
        cfg = getattr(obj, "config", None)
        if cfg is not None and id(cfg) not in seen_cfgs:
            seen_cfgs.add(id(cfg))
            configs.append(cfg)
        inner = getattr(obj, "module", None)
        if inner is not None and inner is not obj:
            stack.append((inner, depth + 1))
    return configs


def cleanup_runtime_caches(model: Any = None) -> dict[str, Any]:
    """Deterministically clear DeepSeek-V4.1 `all_gather_cp` `@lru_cache` and model-owned `V41Runtime`."""
    stats: dict[str, Any] = {
        "all_gather_cp_cleared": False,
        "v41_runtimes_reset": 0,
        "errors": [],
    }
    try:
        cp_mod = sys.modules.get(CP_UTILS_MODULE)
        if cp_mod is not None:
            fn = getattr(cp_mod, "all_gather_cp", None)
            if fn is not None and callable(getattr(fn, "cache_clear", None)):
                fn.cache_clear()
                stats["all_gather_cp_cleared"] = True
    except Exception as exc:
        stats["errors"].append(f"all_gather_cp: {type(exc).__name__}: {exc}")

    try:
        seen_rt: set[int] = set()
        for cfg in _iter_model_configs(model):
            rt = getattr(cfg, "v41_runtime", None)
            if rt is None or id(rt) in seen_rt:
                continue
            seen_rt.add(id(rt))
            reset_fn = getattr(rt, "reset", None)
            if callable(reset_fn):
                reset_fn()
            else:
                for attr in _V41_RUNTIME_ATTRS:
                    if hasattr(rt, attr):
                        cur = getattr(rt, attr)
                        if isinstance(cur, (dict, list)):
                            cur.clear()
                        else:
                            try:
                                setattr(rt, attr, None)
                            except Exception:
                                pass
            stats["v41_runtimes_reset"] += 1
    except Exception as exc:
        stats["errors"].append(f"v41_runtime: {type(exc).__name__}: {exc}")

    return stats


def _iter_slot_names(obj: Any) -> list[str]:
    names: list[str] = []
    for cls in type(obj).__mro__:
        slots = getattr(cls, "__slots__", ())
        if isinstance(slots, str):
            names.append(slots)
        elif isinstance(slots, (tuple, list)):
            names.extend(s for s in slots if isinstance(s, str))
    return names


def _detach_in_referrer(
    ref: Any,
    target: Any,
    detached: Any,
    excluded_ids: set[int],
    tensor_cls: type[Any],
) -> int:
    if id(ref) in excluded_ids:
        return 0
    if isinstance(ref, (types.FrameType, types.ModuleType, type)) or ref is sys.modules:
        return 0
    if isinstance(ref, tensor_cls):
        return 0

    replaced = 0
    if isinstance(ref, dict):
        try:
            for k in [k for k, v in list(ref.items()) if v is target]:
                ref[k] = detached
                replaced += 1
        except Exception:
            pass
        return replaced

    if isinstance(ref, (list, collections.deque)):
        try:
            for i in range(len(ref)):
                if ref[i] is target:
                    ref[i] = detached
                    replaced += 1
        except Exception:
            pass
        return replaced

    if isinstance(ref, types.CellType):
        try:
            if ref.cell_contents is target:
                ref.cell_contents = detached
                replaced += 1
        except Exception:
            pass
        return replaced

    if isinstance(ref, tuple):
        try:
            new_items = [detached if item is target else item for item in ref]
            if type(ref) is tuple:
                new_tup: Any = tuple(new_items)
            elif hasattr(type(ref), "_fields"):
                try:
                    new_tup = type(ref)(*new_items)
                except Exception:
                    return 0
            else:
                return 0
            parents = gc.get_referrers(ref)
            for p in parents:
                if id(p) in excluded_ids or isinstance(p, (types.FrameType, types.ModuleType, type)):
                    continue
                if isinstance(p, dict):
                    for k in [k for k, v in list(p.items()) if v is ref]:
                        p[k] = new_tup
                        replaced += 1
                elif isinstance(p, (list, collections.deque)):
                    for i in range(len(p)):
                        if p[i] is ref:
                            p[i] = new_tup
                            replaced += 1
                elif not isinstance(p, (tuple, set, tensor_cls)):
                    for slot in _iter_slot_names(p):
                        try:
                            if getattr(p, slot, None) is ref:
                                setattr(p, slot, new_tup)
                                replaced += 1
                        except Exception:
                            pass
                    try:
                        p_dict = object.__getattribute__(p, "__dict__")
                        if isinstance(p_dict, dict):
                            for k in [k for k, v in list(p_dict.items()) if v is ref]:
                                p_dict[k] = new_tup
                                replaced += 1
                    except Exception:
                        pass
            del parents
        except Exception:
            pass
        return replaced

    for slot in _iter_slot_names(ref):
        try:
            if getattr(ref, slot, None) is target:
                setattr(ref, slot, detached)
                replaced += 1
        except Exception:
            pass

    # Python 3.12+ PEP 659 inline managed __dict__ instances
    try:
        ref_dict = object.__getattribute__(ref, "__dict__")
        if isinstance(ref_dict, dict):
            for k in [k for k, v in list(ref_dict.items()) if v is target]:
                ref_dict[k] = detached
                replaced += 1
    except Exception:
        pass
    return replaced


def scan_and_unlink_grad_fn_tensors(
    *,
    unlink: bool = False,
    _objects_override: list[Any] | None = None,
    _require_cuda: bool = False,
) -> dict[str, Any]:
    """Scan live non-Parameter tensors (CUDA & CPU) with `grad_fn != None`.

    Defaults to `unlink=False` (read-only diagnostic telemetry). Passing `unlink=True`
    detaches references in-place and must ONLY be used when explicitly opted in via
    `MILES_PRE_SLEEP_GRADFN_UNLINK=1` on completed single-backward steps.
    """
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "elapsed_ms": 0.0,
        "unlink_enabled": bool(unlink),
        "found": 0,
        "total_mib": 0.0,
        "refs_detached": 0,
        "errors": [],
    }
    torch = sys.modules.get("torch")
    tensor_cls = getattr(torch, "Tensor", None) if torch is not None else None
    if tensor_cls is None:
        report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return report
    param_cls = getattr(getattr(torch, "nn", None), "Parameter", None)

    objs = _objects_override if _objects_override is not None else gc.get_objects()
    gradfn_tensors: list[tuple[int, Any]] = []
    for obj in objs:
        try:
            if not isinstance(obj, tensor_cls):
                continue
            if param_cls is not None and isinstance(obj, param_cls):
                continue
            if type(obj).__name__ == "FakeTensor" or getattr(obj, "is_meta", False):
                continue
            if _require_cuda and not obj.is_cuda:
                continue
            if obj.grad_fn is None:
                continue
            try:
                st = obj.untyped_storage()
                nbytes = int(st.nbytes()) if int(st.data_ptr()) != 0 else 0
            except Exception:
                nbytes = 0
            gradfn_tensors.append((nbytes, obj))
        except Exception:
            continue
    del objs
    obj = None

    report["found"] = len(gradfn_tensors)
    report["total_mib"] = round(sum(nb for nb, _ in gradfn_tensors) / _MIB, 3)
    if not gradfn_tensors or not unlink:
        gradfn_tensors.clear()
        report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return report

    excluded_ids: set[int] = {id(gradfn_tensors)}
    if _objects_override is not None:
        excluded_ids.add(id(_objects_override))
    for item in gradfn_tensors:
        excluded_ids.add(id(item))
    item = None

    total_detached = 0
    t: Any = None
    r: Any = None
    detach_fn: Any = None
    for idx, (_, t) in enumerate(gradfn_tensors):
        try:
            referrers = gc.get_referrers(t)
            excluded_ids.add(id(referrers))
            detach_fn = getattr(t, "detach", None)
            if callable(detach_fn):
                t_det = detach_fn()
                detach_fn = None
                for r in referrers:
                    total_detached += _detach_in_referrer(r, t, t_det, excluded_ids, tensor_cls)
                del t_det
            else:
                detach_fn = None
            r = None
            excluded_ids.discard(id(referrers))
            del referrers
        except Exception as exc:
            r = None
            detach_fn = None
            report["errors"].append(f"anchor[{idx}]: {type(exc).__name__}: {exc}")

    gradfn_tensors.clear()
    t = None
    r = None
    detach_fn = None
    report["refs_detached"] = total_detached
    if total_detached > 0:
        gc.collect()
        try:
            if torch.cuda.is_available() and torch.cuda.is_initialized():
                torch.cuda.empty_cache()
        except Exception as exc:
            report["errors"].append(f"cuda_empty_cache: {type(exc).__name__}: {exc}")
    report["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return report


def wrap_checkpoint_function_backward(random_mod: Any) -> bool:
    """Idempotently wrap `CheckpointFunction.backward` + `detach_variable` to clear `detached_inputs[i].grad`.

    Strictly scopes capture to direct calls from `orig_backward.__code__` (via `sys._getframe(1).f_code`),
    so arbitrary `detach_variable()` calls inside user backward hooks or nested functions on the same
    thread are never captured or cleared.
    """
    if random_mod is None:
        logger.warning("pre_sleep_cleanup: CheckpointFunction wrap skipped (random_mod is None)")
        return False
    ckpt_cls = getattr(random_mod, "CheckpointFunction", None)
    if ckpt_cls is None:
        logger.warning("pre_sleep_cleanup: CheckpointFunction class missing on %r", random_mod)
        return False
    if getattr(ckpt_cls, "_miles_ckpt_bwd_grad_clear_installed", False):
        return False
    orig_backward = getattr(ckpt_cls, "backward", None)
    orig_detach = getattr(random_mod, "detach_variable", None)
    if not callable(orig_backward) or not callable(orig_detach):
        logger.warning(
            "pre_sleep_cleanup: CheckpointFunction.backward (%r) or detach_variable (%r) not callable",
            orig_backward,
            orig_detach,
        )
        return False
    target_bwd_code = getattr(orig_backward, "__code__", None)
    if target_bwd_code is None:
        logger.warning("pre_sleep_cleanup: CheckpointFunction.backward has no __code__; skipping wrap")
        return False
    warned_zero_capture = False

    @functools.wraps(orig_detach)
    def _tracked_detach_variable(*args: Any, **kwargs: Any) -> Any:
        detached = orig_detach(*args, **kwargs)
        frames = _get_active_detached_frames()
        if frames:
            try:
                if sys._getframe(1).f_code is target_bwd_code:
                    frames[-1].append(detached)
            except ValueError:
                pass
        return detached

    @functools.wraps(orig_backward)
    def _wrapped_backward(ctx: Any, *args: Any) -> Any:
        nonlocal warned_zero_capture
        frames = _get_active_detached_frames()
        frame: list[Any] | None = []
        frames.append(frame)
        succeeded = False
        try:
            result = orig_backward(ctx, *args)
            succeeded = True
        finally:
            frames.pop()
            clear_enabled = _env_opt_in(ENV_CKPT_BWD_GRAD_CLEAR)
            detached_tuple: Any = None
            inp: Any = None
            if clear_enabled and frame:
                torch = sys.modules.get("torch")
                tensor_cls = getattr(torch, "Tensor", None) if torch is not None else None
                for detached_tuple in frame:
                    if isinstance(detached_tuple, (tuple, list)):
                        for inp in detached_tuple:
                            if tensor_cls is not None and not isinstance(inp, tensor_cls):
                                continue
                            if getattr(inp, "grad", None) is not None:
                                try:
                                    inp.grad = None
                                except Exception:
                                    pass
            elif clear_enabled and succeeded and not frame and not warned_zero_capture:
                warned_zero_capture = True
                logger.warning(
                    "pre_sleep_cleanup: CheckpointFunction.backward captured 0 detach_variable calls "
                    "(possible upstream wrapper/decorator mismatch); detached_inputs.grad was not cleared"
                )
            # Drop all local references so a retained exception traceback cannot pin leaf tensors.
            if frame is not None:
                frame.clear()
            detached_tuple = None
            inp = None
            frame = None
        return result

    setattr(random_mod, "detach_variable", _tracked_detach_variable)
    setattr(ckpt_cls, "backward", staticmethod(_wrapped_backward))
    setattr(ckpt_cls, "_miles_ckpt_bwd_grad_clear_installed", True)
    return True


def wrap_fine_grained_offload_exit(offload_mod: Any) -> bool:
    """Idempotently wrap `FineGrainedActivationOffloadingInterface.__exit__` to clear `self.tensor`."""
    if offload_mod is None:
        logger.warning("pre_sleep_cleanup: FineGrainedActivationOffloadingInterface wrap skipped (module is None)")
        return False
    iface_cls = getattr(offload_mod, "FineGrainedActivationOffloadingInterface", None)
    if iface_cls is None:
        logger.warning("pre_sleep_cleanup: FineGrainedActivationOffloadingInterface missing on %r", offload_mod)
        return False
    if getattr(iface_cls, "_miles_offload_exit_clear_installed", False):
        return False
    orig_exit = getattr(iface_cls, "__exit__", None)
    if not callable(orig_exit):
        logger.warning("pre_sleep_cleanup: FineGrainedActivationOffloadingInterface.__exit__ (%r) not callable", orig_exit)
        return False

    @functools.wraps(orig_exit)
    def _wrapped_exit(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return orig_exit(self, *args, **kwargs)
        finally:
            if _env_opt_in(ENV_OFFLOAD_EXIT_CLEAR):
                try:
                    if getattr(self, "tensor", None) is not None:
                        self.tensor = None
                except Exception:
                    pass

    setattr(iface_cls, "__exit__", _wrapped_exit)
    setattr(iface_cls, "_miles_offload_exit_clear_installed", True)
    return True


def install_megatron_grad_release_hooks() -> dict[str, bool]:
    """Install Megatron grad-release hooks ONLY when explicitly opted in via sub-flags."""
    installed = {"checkpoint_backward": False, "offload_exit": False}
    if not _env_opt_in(ENV_PRE_SLEEP_CLEANUP):
        return installed

    if _env_opt_in(ENV_CKPT_BWD_GRAD_CLEAR):
        try:
            import megatron.core.tensor_parallel.random as m_random

            installed["checkpoint_backward"] = wrap_checkpoint_function_backward(m_random)
        except Exception as exc:
            logger.warning("pre_sleep_cleanup: requested CheckpointFunction wrap failed: %s", exc)

    if _env_opt_in(ENV_OFFLOAD_EXIT_CLEAR):
        try:
            import megatron.core.pipeline_parallel.fine_grained_activation_offload as m_offload

            installed["offload_exit"] = wrap_fine_grained_offload_exit(m_offload)
        except Exception as exc:
            logger.warning("pre_sleep_cleanup: requested FineGrainedActivationOffloadingInterface wrap failed: %s", exc)

    return installed


def run_pre_sleep_cleanup(actor: Any) -> dict[str, Any]:
    """Run opt-in pre-sleep cleanup before `torch_memory_saver.pause()`.

    By default (all flags unset), returns `{"enabled": False}` with zero work.
    When `MILES_PRE_SLEEP_CLEANUP=1`, performs ONLY deterministic model-owned cache
    resets (`all_gather_cp` & `config.v41_runtime`). Global `gc.get_objects()` scanning
    runs ONLY if `MILES_PRE_SLEEP_GRADFN_SCAN=1` (read-only) or
    `MILES_PRE_SLEEP_GRADFN_UNLINK=1` (explicit emergency mutation opt-in).
    """
    if not _env_opt_in(ENV_PRE_SLEEP_CLEANUP):
        return {"enabled": False}

    before_gib = _get_cuda_allocated_gib()
    cache_stats = cleanup_runtime_caches(getattr(actor, "model", None))

    baseline = getattr(actor, "_miles_pre_sleep_baseline_gib", None)
    is_baseline = baseline is None

    want_unlink = _env_opt_in(ENV_GRADFN_UNLINK)
    want_scan = want_unlink or _env_opt_in(ENV_GRADFN_SCAN)
    gradfn_report: dict[str, Any] | None = None
    if (not is_baseline) and want_scan:
        gradfn_report = scan_and_unlink_grad_fn_tensors(unlink=want_unlink)

    after_gib = _get_cuda_allocated_gib()
    if is_baseline:
        baseline = after_gib
        try:
            setattr(actor, "_miles_pre_sleep_baseline_gib", baseline)
        except Exception:
            pass

    report = {
        "enabled": True,
        "role": str(getattr(actor, "role", "actor")),
        "rollout_id": getattr(actor, "_last_rollout_id", None),
        "before_gib": round(before_gib, 3),
        "after_gib": round(after_gib, 3),
        "delta_vs_startup_gib": round(after_gib - float(baseline), 3),
        "cache": cache_stats,
        "gradfn_scan": gradfn_report,
    }
    logger.info("[MILES-PRE-SLEEP] %s", json.dumps(report, sort_keys=True))
    return report
