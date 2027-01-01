import logging
import os
import re
import shutil
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.utils import unwrap_model

# TODO: may need to copy those 2 functions and do refactoring.
from megatron.training.checkpointing import get_checkpoint_name
from megatron.training.checkpointing import load_checkpoint as _load_checkpoint_megatron
from megatron.training.checkpointing import save_checkpoint
from torch.serialization import safe_globals

from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace, has_hf_checkpoint
from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import LINEAR_ATTN_LAYOUT_KEY
from miles.backends.training_utils.model_companion import (
    ModelCompanionInstallationUtils,
    ModelCompanionSampleConsumptionUtils,
)
from miles.backends.training_utils.weight_update.snapshot_publisher import SnapshotPublisher
from miles.utils import megatron_bridge_utils
from miles.utils.args.runtime import TrainerConfig
from miles.utils.audit_utils.config_snapshot.dumper import ConfigSnapshotDumper
from miles.utils.audit_utils.config_snapshot.enabled import SNAPSHOT_TESTING_ENABLED
from miles_plugins.models.deepseek_v4.arguments import assert_checkpoint_is_current, is_dsv4_model

from .lora.utils import is_lora_model, save_lora_checkpoint
from .model_provider import LinearForLastLayer

try:
    # Here we patch out the `validate_non_overlapping_shards_metadata` in both functions
    # because it is really slow for large models with many shards.
    # TODO: find a less hacky way to do this.
    import torch.distributed._shard.sharding_spec as shard_spec
    from torch.distributed._shard.sharded_tensor import ShardedTensor
    from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
    from torch.distributed._shard.sharded_tensor.shard import Shard
    from torch.distributed._shard.sharded_tensor.utils import _parse_and_validate_remote_device
    from torch.distributed._shard.sharding_spec.api import EnumerableShardingSpec

    def __post_init__(self):
        pass

    EnumerableShardingSpec.__post_init__ = __post_init__

    @classmethod
    def _init_from_local_shards_and_global_metadata(  # type: ignore[override]
        cls,
        local_shards: list[Shard],
        sharded_tensor_metadata: ShardedTensorMetadata,
        process_group=None,
        init_rrefs=False,
        sharding_spec=None,
    ) -> ShardedTensor:
        """
        Initialize a ShardedTensor with local shards and a global
        ShardedTensorMetadata built on each rank.

        Warning: This API is experimental and subject to change. It does
                 not do cross rank validations, and fully rely on the user
                 for the correctness of sharded_tensor_metadata on each rank
        """
        process_group = cls._normalize_pg(process_group)
        current_rank = dist.get_rank()  # intentional to get global rank

        shards_metadata = sharded_tensor_metadata.shards_metadata

        local_shard_metadatas = []

        # collect local shard metadatas from the global sharded_tensor_metadata
        for shard_metadata in shards_metadata:  # type: ignore[attr-defined]
            rank, local_device = _parse_and_validate_remote_device(process_group, shard_metadata.placement)

            if current_rank == rank:
                local_shard_metadatas.append(shard_metadata)

        shards_metadata = sharded_tensor_metadata.shards_metadata
        tensor_properties = sharded_tensor_metadata.tensor_properties

        if sharding_spec is None:
            spec = shard_spec._infer_sharding_spec_from_shards_metadata(shards_metadata)
        else:
            spec = sharding_spec

        sharded_tensor = ShardedTensor.__new__(
            ShardedTensor,
            spec,
            sharded_tensor_metadata.size,
            dtype=tensor_properties.dtype,
            layout=tensor_properties.layout,
            pin_memory=tensor_properties.pin_memory,
            requires_grad=tensor_properties.requires_grad,
        )

        # done validation, add local_shards
        sharded_tensor._local_shards = local_shards
        sharded_tensor._prepare_init(process_group=process_group, init_rrefs=init_rrefs)

        # run post initialization, i.e. map registration, rpc initialization
        sharded_tensor._post_init()
        return sharded_tensor

    ShardedTensor._init_from_local_shards_and_global_metadata = _init_from_local_shards_and_global_metadata

except ImportError:
    pass

logger = logging.getLogger(__name__)

__all__ = [
    "assert_checkpoint_writes_allowed",
    "assert_checkpoint_load_allowed",
    "acquire_checkpoint_write_lease",
    "release_checkpoint_write_lease",
    "checkpoint_write_guard",
    "is_isolated_verification_run",
    "mark_non_releasable_isolated_verification",
    "save_checkpoint",
    "save_checkpoint_with_lora",
    "load_checkpoint",
]

STOP_NEW_WRITES_SENTINEL = "STOP_NEW_WRITES"
GUARD_HEALTH_FILENAME = "GUARD_HEALTH.json"
INFLIGHT_SAVE_LEASE_FILENAME = "INFLIGHT_SAVE_LEASE.json"
NON_RELEASABLE_ISOLATED_MARKER = "NON_RELEASABLE_ISOLATED_VERIFICATION.json"


def _resolve_existing_statvfs_target(base: Path) -> Path:
    cur = base
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur


def is_isolated_verification_run(args: Any | None = None) -> bool:
    """Return True if this process/args is authorized for isolated-verification non-releasable runs."""
    raw_rc = os.environ.get("Q38_RL_RUN_CLASS", "").strip()
    if raw_rc == "isolated_verification":
        return True
    if raw_rc == "formal_training":
        return False
    if args is None:
        return False
    if getattr(args, "allow_isolated_verification_samples", False) is True:
        return True
    backend = getattr(args, "backend", None)
    if backend is not None and getattr(backend, "allow_isolated_verification_samples", False) is True:
        return True
    return False


def assert_checkpoint_load_allowed(
    load_path: str | Path | None,
    *,
    args: Any | None = None,
    ckpt_step: int | None = None,
) -> None:
    """Fail-closed guard preventing formal training/release paths from loading checkpoints
    stamped with ``NON_RELEASABLE_ISOLATED_VERIFICATION.json``.

    Checks ``load_path``, ``load_path.parent``, ``release/``, tracker-pointed ``iter_*``,
    AND any explicit ``ckpt_step`` target ``iter_XXXXXXX`` so a mixed root (e.g., clean
    tracker=3 with isolated ``iter_0000002``) cannot bypass formal load rejection.
    """
    if not load_path or is_isolated_verification_run(args):
        return
    base = Path(load_path)
    candidates: list[Path] = [
        base / NON_RELEASABLE_ISOLATED_MARKER,
        base.parent / NON_RELEASABLE_ISOLATED_MARKER,
        base / "release" / NON_RELEASABLE_ISOLATED_MARKER,
    ]
    if ckpt_step is not None and not isinstance(ckpt_step, bool) and int(ckpt_step) >= 0:
        candidates.append(base / f"iter_{int(ckpt_step):07d}" / NON_RELEASABLE_ISOLATED_MARKER)
    marker_txt = base / "latest_checkpointed_iteration.txt"
    if marker_txt.is_file() and not marker_txt.is_symlink():
        try:
            raw_it = marker_txt.read_text(encoding="utf-8").strip()
            if raw_it == "release":
                candidates.append(base / "release" / NON_RELEASABLE_ISOLATED_MARKER)
            elif raw_it.isdigit() and int(raw_it) > 0:
                candidates.append(base / f"iter_{int(raw_it):07d}" / NON_RELEASABLE_ISOLATED_MARKER)
        except OSError:
            pass
    for cand in candidates:
        if cand.exists() or cand.is_symlink():
            raise RuntimeError(
                f"ISOLATION VIOLATION: refusing to load non-releasable isolated-verification checkpoint "
                f"({cand}) in formal mode (Q38_RL_RUN_CLASS != 'isolated_verification')."
            )


def mark_non_releasable_isolated_verification(save_dir: str | Path | None, *, iteration: int | None = None) -> None:
    """Atomically stamp ``NON_RELEASABLE_ISOLATED_VERIFICATION.json`` into BOTH ``save_dir``
    and ``save_dir/iter_XXXXXXX`` (creating ``iter_XXXXXXX`` if needed so the marker is visible
    BEFORE Megatron publishes ``latest_checkpointed_iteration.txt`` or ``release/``).
    """
    if not save_dir:
        return
    import json as _json
    import time as _time

    payload = {
        "schema": "q38.non_releasable_isolated_verification.v1",
        "run_class": os.environ.get("Q38_RL_RUN_CLASS", "isolated_verification"),
        "publish_release": False,
        "isolated_verification_only": True,
        "iteration": iteration,
        "stamped_at_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
    }
    base = Path(save_dir)
    base.mkdir(parents=True, exist_ok=True)
    targets = [base]
    if iteration is not None and int(iteration) >= 0:
        iter_dir = base / f"iter_{int(iteration):07d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        targets.append(iter_dir)
    raw = _json.dumps(payload, indent=2, sort_keys=True) + "\n"
    for d in targets:
        marker = d / NON_RELEASABLE_ISOLATED_MARKER
        tmp = d / f".{NON_RELEASABLE_ISOLATED_MARKER}.tmp.{os.getpid()}"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, marker)


def acquire_checkpoint_write_lease(
    save_dir: str | Path | None,
    *,
    iteration: int | None = None,
    lease_ttl_secs: float = 1800.0,
) -> Path | None:
    """Atomically verify CPFS headroom/health/slots AND acquire exclusive ``INFLIGHT_SAVE_LEASE.json``
    via ``O_CREAT | O_EXCL`` so only one save authorization can be active at a time AND
    ``checkpoint_retention_guard.py`` recognizes an authorized in-flight first save.
    """
    assert_checkpoint_writes_allowed(save_dir)
    if not save_dir:
        return None
    import json as _json
    import time as _time

    base = Path(save_dir)
    base.mkdir(parents=True, exist_ok=True)
    lease_path = base / INFLIGHT_SAVE_LEASE_FILENAME
    now = _time.time()
    payload = {
        "schema": "q38.inflight_save_lease.v1",
        "pid": os.getpid(),
        "run_nonce": os.environ.get("Q38_RL_RUN_NONCE", ""),
        "iteration": iteration,
        "acquired_epoch": now,
        "deadline_epoch": now + max(60.0, float(lease_ttl_secs)),
    }
    try:
        fd = os.open(str(lease_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise RuntimeError(
            f"CPFS exclusive checkpoint write lease already held at {lease_path}; "
            "refusing overlapping/unreleased checkpoint save authorization."
        ) from exc
    try:
        os.write(fd, (_json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
        os.fsync(fd)
    except Exception:
        os.close(fd)
        try:
            lease_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.close(fd)
    return lease_path


def release_checkpoint_write_lease(lease_path: Path | None) -> None:
    if lease_path is None:
        return
    try:
        if lease_path.exists() and not lease_path.is_symlink():
            lease_path.unlink()
    except OSError:
        pass


from contextlib import contextmanager as _contextmanager


def _broadcast_checkpoint_write_decision(
    local_decision: tuple[bool, str] | None,
    *,
    broadcast_fn: Any | None = None,
) -> tuple[bool, str]:
    """Broadcast main-rank pre-write authorization ``(allowed, err_msg)`` across all ranks.

    Prevents non-main ranks from independently re-checking slot count after rank 0 creates
    ``iter_XXXXXXX`` (which would otherwise fail closed with a spurious slot-cap error).
    Uses ``all_gather_object`` so it works regardless of which global rank holds
    ``is_first_replica_megatron_main_rank()`` (including PP > 1).
    """
    if broadcast_fn is not None:
        res = broadcast_fn(local_decision)
        if not isinstance(res, tuple) or len(res) != 2:
            raise RuntimeError(f"Invalid checkpoint write broadcast payload: {res!r}")
        return bool(res[0]), str(res[1])

    try:
        import torch.distributed as _dist
    except ImportError:
        _dist = None

    if _dist is not None and _dist.is_available() and _dist.is_initialized() and _dist.get_world_size() > 1:
        try:
            gathered: list[Any] = [None] * _dist.get_world_size()
            _dist.all_gather_object(gathered, local_decision)
            decisions = [item for item in gathered if item is not None]
            if not decisions:
                return False, "No main-rank checkpoint write decision received across distributed group."
            return bool(decisions[0][0]), str(decisions[0][1])
        except Exception as exc:  # noqa: BLE001
            return False, f"Failed broadcasting main-rank checkpoint write authorization: {exc}"

    if local_decision is None:
        return True, ""
    return bool(local_decision[0]), str(local_decision[1])


def _default_register_async_finalize(fn: Any, *, on_error: Any | None = None) -> bool:
    try:
        from miles.backends.megatron_utils.async_ckpt import register_post_save_finalize_fn
    except ImportError:
        return False
    return bool(register_post_save_finalize_fn(fn, on_error=on_error))


def _default_has_pending_async_save() -> bool:
    try:
        from miles.backends.megatron_utils.async_ckpt import has_pending_async_save
    except ImportError:
        return False
    return bool(has_pending_async_save())


def _notify_guard_async_save_failed(save_dir: str | Path | None, iteration: int | None) -> None:
    """Write ``STOP_NEW_WRITES`` sentinel on async save failure so retention guard is notified
    and the failed unfinalized slot stays non-releasable until inspected/cleaned.
    """
    if not save_dir:
        return
    try:
        base = Path(save_dir)
        base.mkdir(parents=True, exist_ok=True)
        sentinel = base / STOP_NEW_WRITES_SENTINEL
        sentinel.write_text(
            f"Async checkpoint save failed at iteration={iteration}; failed slot kept unfinalized.\n",
            encoding="utf-8",
        )
    except OSError:
        pass


@_contextmanager
def checkpoint_write_guard(
    save_dir: str | Path | None,
    *,
    args: Any | None = None,
    iteration: int | None = None,
    is_main_rank: bool = True,
    broadcast_fn: Any | None = None,
    register_async_finalize_fn: Any | None = None,
    has_pending_async_save_fn: Any | None = None,
):
    """Unified save-path guard covering PLE ``before_save``, full-parameter, and LoRA saves:
      1. BEFORE any rank creates ``iter_XXXXXXX`` (including ``ple_provenance.before_save``),
         main rank atomically verifies CPFS headroom/health/slots and acquires
         ``INFLIGHT_SAVE_LEASE.json``, then broadcasts ``(allowed, err_msg)`` to all ranks.
      2. If running in isolated-verification mode, main rank stamps
         ``NON_RELEASABLE_ISOLATED_VERIFICATION.json`` into BOTH ``save_dir`` and
         ``iter_XXXXXXX`` BEFORE tracker/release publication (and re-stamps on success finalize).
      3. Distinguishes three post-body outcomes on main rank:
         (a) Synchronous (no pending async call): re-stamps isolated marker and releases lease.
         (b) Async callback attached: attaches BOTH ``on_success`` (re-stamp + release) AND
             ``on_error`` (notify guard via STOP_NEW_WRITES, skip success re-stamp, release lease
             only after writer stopped).
         (c) Callback registration raises while async calls are pending: NEVER releases lease
             prematurely; re-raises so lease holds until async queue drains/aborts!
    """
    lease_path: Path | None = None
    isolated = is_isolated_verification_run(args)
    local_decision: tuple[bool, str] | None = None
    if is_main_rank:
        try:
            lease_path = acquire_checkpoint_write_lease(save_dir, iteration=iteration)
            local_decision = (True, "")
        except Exception as exc:  # noqa: BLE001
            local_decision = (False, str(exc))

    allowed, err_msg = _broadcast_checkpoint_write_decision(local_decision, broadcast_fn=broadcast_fn)
    if not allowed:
        if is_main_rank:
            release_checkpoint_write_lease(lease_path)
        raise RuntimeError(err_msg or "Main rank denied checkpoint write authorization.")

    if is_main_rank and isolated:
        try:
            mark_non_releasable_isolated_verification(save_dir, iteration=iteration)
        except Exception:
            release_checkpoint_write_lease(lease_path)
            raise

    try:
        yield lease_path
    except BaseException:
        if is_main_rank:
            has_pending_fn = _default_has_pending_async_save if has_pending_async_save_fn is None else has_pending_async_save_fn
            if not has_pending_fn():
                release_checkpoint_write_lease(lease_path)
        raise

    if is_main_rank:
        def _on_success() -> None:
            try:
                if isolated:
                    mark_non_releasable_isolated_verification(save_dir, iteration=iteration)
            finally:
                release_checkpoint_write_lease(lease_path)

        def _on_error() -> None:
            try:
                _notify_guard_async_save_failed(save_dir, iteration)
            finally:
                release_checkpoint_write_lease(lease_path)

        reg_fn = _default_register_async_finalize if register_async_finalize_fn is None else register_async_finalize_fn
        has_pending_fn = _default_has_pending_async_save if has_pending_async_save_fn is None else has_pending_async_save_fn
        try:
            try:
                deferred_to_async = bool(reg_fn(_on_success, on_error=_on_error))
            except TypeError:
                deferred_to_async = bool(reg_fn(_on_success))
        except Exception:
            # Fail closed: if async queue still has pending writers (or status unknown),
            # NEVER release INFLIGHT_SAVE_LEASE.json prematurely!
            if not has_pending_fn():
                release_checkpoint_write_lease(lease_path)
            raise

        if not deferred_to_async:
            if has_pending_fn():
                raise RuntimeError(
                    "Pending async checkpoint save detected but post-finalize callback was not attached; "
                    "keeping INFLIGHT_SAVE_LEASE.json held to prevent premature release."
                )
            _on_success()


def assert_checkpoint_writes_allowed(save_dir: str | Path | None) -> None:
    """Fail-closed atomic pre-write CPFS guard consumed by Miles prior to writing any checkpoint bytes.

    Enforces four invariants before Megatron ``save_checkpoint`` or LoRA save:
      1. ``STOP_NEW_WRITES`` sentinel must not exist in ``save_dir`` or ``save_dir.parent``.
      2. Atomic ``os.statvfs`` headroom: ``free_tib - parallel_write_tib - inflight_write_tib (0.34 TiB)
         >= min_free_tib (15.0 TiB)`` whenever ``MILES_CPFS_GUARD_REQUIRED=1`` or ``MILES_CPFS_MIN_FREE_TIB`` is set.
      3. Retention guard health heartbeat (``GUARD_HEALTH.json``) must exist, report ``ok=True`` and
         ``aborted_unverified_retained=False``, and be fresher than ``MILES_CPFS_GUARD_MAX_AGE_SECS`` (default 180s)
         whenever ``MILES_CPFS_GUARD_REQUIRED=1``.
      4. Existing ``iter_*`` slot count must be strictly below ``MILES_CPFS_MAX_SLOTS`` (``keep_slots + 1``)
         whenever configured.
    """
    if not save_dir:
        return
    import json as _json
    import math as _math
    import time as _time

    base = Path(save_dir)
    for candidate in (base / STOP_NEW_WRITES_SENTINEL, base.parent / STOP_NEW_WRITES_SENTINEL):
        if candidate.exists() or candidate.is_symlink():
            detail = ""
            try:
                if candidate.is_file() and not candidate.is_symlink():
                    detail = candidate.read_text(encoding="utf-8").strip()
            except OSError:
                detail = "<unreadable sentinel>"
            raise RuntimeError(
                f"CPFS STOP_NEW_WRITES sentinel active at {candidate} ({detail}); "
                "refusing checkpoint write to protect CPFS 15.0 TiB hard floor."
            )

    guard_required = os.environ.get("MILES_CPFS_GUARD_REQUIRED", "0").strip().lower() in ("1", "true", "yes")
    min_free_env = os.environ.get("MILES_CPFS_MIN_FREE_TIB", "").strip()
    if guard_required or min_free_env:
        min_free_tib = float(min_free_env) if min_free_env else 15.0
        parallel_tib = float(os.environ.get("MILES_CPFS_PARALLEL_WRITE_TIB", "0.0") or "0.0")
        inflight_tib = float(os.environ.get("MILES_CPFS_INFLIGHT_WRITE_TIB", "0.34") or "0.34")
        if not all(_math.isfinite(x) and x >= 0.0 for x in (min_free_tib, parallel_tib, inflight_tib)):
            raise RuntimeError("Invalid non-finite/negative CPFS guard budget parameters.")
        stat_target = _resolve_existing_statvfs_target(base)
        try:
            st = os.statvfs(stat_target)
        except OSError as exc:
            raise RuntimeError(f"CPFS statvfs failed on {stat_target}: {exc}") from exc
        free_tib = (st.f_bavail * st.f_frsize) / float(1024**4)
        projected_tib = free_tib - parallel_tib - inflight_tib
        if projected_tib < min_free_tib:
            raise RuntimeError(
                f"CPFS atomic pre-write headroom check FAILED on {stat_target}: "
                f"free={free_tib:.3f} TiB - parallel={parallel_tib:.3f} TiB - inflight={inflight_tib:.3f} TiB "
                f"= {projected_tib:.3f} TiB < hard floor {min_free_tib:.3f} TiB."
            )

    if guard_required:
        max_age = float(os.environ.get("MILES_CPFS_GUARD_MAX_AGE_SECS", "180") or "180")
        health_path = None
        for cand in (base / GUARD_HEALTH_FILENAME, base.parent / GUARD_HEALTH_FILENAME):
            if cand.is_file() and not cand.is_symlink():
                health_path = cand
                break
        if health_path is None:
            raise RuntimeError(
                f"CPFS retention guard heartbeat missing ({base / GUARD_HEALTH_FILENAME}); "
                "refusing unguarded checkpoint write."
            )
        try:
            hdata = _json.loads(health_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Corrupt CPFS guard heartbeat {health_path}: {exc}") from exc
        if not isinstance(hdata, dict) or hdata.get("ok") is not True or hdata.get("aborted_unverified_retained") is True:
            raise RuntimeError(f"CPFS retention guard unhealthy ({health_path}): {hdata!r}")
        updated = hdata.get("updated_epoch")
        if not isinstance(updated, (int, float)) or not _math.isfinite(float(updated)):
            raise RuntimeError(f"CPFS guard heartbeat missing valid updated_epoch: {health_path}")
        age = _time.time() - float(updated)
        if age > max_age:
            raise RuntimeError(
                f"CPFS retention guard heartbeat stale ({age:.1f}s > {max_age:.1f}s) at {health_path}; "
                "refusing unguarded checkpoint write."
            )

    max_slots_raw = os.environ.get("MILES_CPFS_MAX_SLOTS", "").strip()
    if max_slots_raw:
        max_slots = int(max_slots_raw)
        if max_slots < 1:
            raise RuntimeError(f"Invalid MILES_CPFS_MAX_SLOTS={max_slots}")
        if base.exists() and base.is_dir():
            existing_slots = [p for p in base.iterdir() if p.is_dir() and not p.is_symlink() and p.name.startswith("iter_")]
            if len(existing_slots) >= max_slots:
                raise RuntimeError(
                    f"CPFS slot cap reached in {base}: {len(existing_slots)} existing iter_* slots >= "
                    f"max_slots={max_slots} (keep_slots + 1); wait for retention guard cleanup before writing."
                )


class _CheckpointLoadResult(NamedTuple):
    iteration: int
    restored_trained_iteration: bool


def load_checkpoint(
    ddp_model: Sequence[torch.nn.Module],
    optimizer: Any | None,
    opt_param_scheduler: Any | None,
    checkpointing_context: dict[str, Any] | None,
    skip_load_to_model_and_opt: bool,
    *,
    args: TrainerConfig,
) -> _CheckpointLoadResult:
    # ref: how megatron `load_checkpoint` gets directory

    load_path = args.backend.load
    ckpt_step = args.backend.ckpt_step

    assert_checkpoint_load_allowed(load_path, args=args, ckpt_step=ckpt_step)

    has_local_checkpoint_manager = "local_checkpoint_manager" in (checkpointing_context or {})
    if has_local_checkpoint_manager:
        logger.info("Skipping disk path validation: using in-memory checkpoint via local_checkpoint_manager")
    else:
        assert Path(load_path).exists() and _is_dir_nonempty(
            load_path
        ), f"{args.backend.load=} does not exist or is an empty directory. Did you specify the wrong folder?"

    if SNAPSHOT_TESTING_ENABLED:
        ConfigSnapshotDumper.dump(
            stage="checkpoint_load",
            config={"args": args, "load": load_path, "local_checkpoint_manager": has_local_checkpoint_manager},
        )

    if has_local_checkpoint_manager or ckpt_step is not None or _is_megatron_checkpoint(load_path):
        checkpoint_path = (
            get_checkpoint_name(load_path, ckpt_step, return_base_dir=True) if ckpt_step is not None else load_path
        )
        if not has_local_checkpoint_manager:
            assert_checkpoint_load_allowed(checkpoint_path, args=args, ckpt_step=ckpt_step)
        if not has_local_checkpoint_manager and is_dsv4_model(args.backend):
            assert_checkpoint_is_current(checkpoint_path)
        if not has_local_checkpoint_manager and _has_linear_attention(ddp_model):
            assert_linear_attn_checkpoint_is_current(checkpoint_path)
        elif not has_local_checkpoint_manager and _has_replicated_gdn(ddp_model):
            assert_checkpoint_has_replicated_gdn_layout(checkpoint_path)
        with safe_globals([MegatronArgsNamespace]), args.backend.mutable():
            result_iteration, _ = _load_checkpoint_megatron(
                ddp_model=ddp_model,
                optimizer=optimizer,
                opt_param_scheduler=opt_param_scheduler,
                checkpointing_context=checkpointing_context,
                skip_load_to_model_and_opt=skip_load_to_model_and_opt,
            )
        if ckpt_step is not None and not args.backend.finetune and result_iteration != ckpt_step:
            raise ValueError(f"Requested checkpoint step {ckpt_step}, but Megatron loaded step {result_iteration}")
        restored_trained_iteration = not args.backend.finetune
    else:
        if args.backend.exit_on_missing_checkpoint and not has_hf_checkpoint(load_path):
            raise FileNotFoundError(f"No checkpoint found under --load={load_path!r}")
        result_iteration, _ = _load_checkpoint_hf(
            ddp_model=ddp_model,
            optimizer=optimizer,
            args=args,
            load_path=load_path,
        )
        restored_trained_iteration = False

    ModelCompanionSampleConsumptionUtils.clear_for_finetune(ddp_model, args=args.backend)

    return _CheckpointLoadResult(iteration=result_iteration, restored_trained_iteration=restored_trained_iteration)


def save_checkpoint_with_lora(
    iteration,
    model,
    optimizer,
    opt_param_scheduler,
    *,
    args: TrainerConfig,
    publisher: SnapshotPublisher | None = None,
):
    """Extended save that handles LoRA adapters separately."""
    if is_lora_model(model):
        assert (
            publisher is not None or args.megatron_to_hf_mode == "raw"
        ), "Bridge LoRA checkpoint requires a snapshot publisher"
        save_dir = Path(args.backend.save) / f"iter_{iteration:07d}" / "adapter"
        logger.info(f"Saving LoRA checkpoint to {save_dir}")
        save_lora_checkpoint(
            model,
            args,
            str(save_dir),
            publisher=publisher,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            iteration=iteration,
        )
    else:
        save_checkpoint(iteration, model, optimizer, opt_param_scheduler)

    if is_isolated_verification_run(args):
        mark_non_releasable_isolated_verification(getattr(args.backend, "save", None), iteration=iteration)


def publish_as_release(save_dir: str) -> None:
    """Rename this run's iteration directory to ``release``, replacing an earlier conversion.

    ``shutil.move`` into an existing directory nests rather than replaces, which would leave the
    previous conversion's weights in place behind a tracker that says the new one is there.
    """
    source_dir = get_checkpoint_name(save_dir, 1, False, return_base_dir=True)
    target_dir = get_checkpoint_name(save_dir, -1, True, return_base_dir=True)
    shutil.rmtree(target_dir, ignore_errors=True)
    shutil.move(source_dir, target_dir)


def _has_linear_attention(ddp_model) -> bool:
    return any(LINEAR_ATTN_LAYOUT_KEY in name for chunk in ddp_model for name, _ in chunk.named_buffers())


def _has_replicated_gdn(ddp_model) -> bool:
    # a model holding the replicated GDN has imported its module; other models skip the plugin's heavy imports
    gdn = sys.modules.get("miles_plugins.models.qwen3_8_next.gdn")
    if gdn is None:
        return False
    return any(isinstance(module, gdn.ReplicatedGDNAttention) for chunk in ddp_model for module in chunk.modules())


def _checkpoint_iteration_dir(load_dir: str) -> Path:
    path = Path(load_dir)
    step_file = path / "latest_checkpointed_iteration.txt"
    if step_file.is_file():
        step = step_file.read_text().strip()
        path = path / (step if step == "release" else f"iter_{int(step):07d}")
    return path


def assert_checkpoint_has_replicated_gdn_layout(load_dir: str) -> None:
    """Reject a torch_dist checkpoint written by the head-sharded GDN (Qwen3.8-Next with
    --qwen38-gdn-head-sharded: group-major q/k/v and conv rows) when this model runs the replicated GDN, which
    holds HF's flat rows under the same names and global shapes, so the load would succeed scrambled."""
    from torch.distributed.checkpoint import FileSystemReader

    path = _checkpoint_iteration_dir(load_dir)
    if not path.is_dir():
        return
    if any(key.endswith(LINEAR_ATTN_LAYOUT_KEY) for key in FileSystemReader(path).read_metadata().state_dict_metadata):
        raise ValueError(
            f"{load_dir} was written by the head-sharded GDN (--qwen38-gdn-head-sharded) and would load scrambled "
            "into the replicated GDN. Load it with --qwen38-gdn-head-sharded, or go through an HF export."
        )


def assert_linear_attn_checkpoint_is_current(load_dir: str) -> None:
    """Reject torch_dist checkpoints written before the shared linear-attention layer (group-major GDN
    q/k/v and conv rows, Kimi-K3 KDA under linear_attn.*). Megatron skips tensors a checkpoint lacks, so
    such a checkpoint would load scrambled or half-initialized instead of failing."""
    from torch.distributed.checkpoint import FileSystemReader

    path = _checkpoint_iteration_dir(load_dir)
    if not path.is_dir():
        return
    if not any(
        key.endswith(LINEAR_ATTN_LAYOUT_KEY) for key in FileSystemReader(path).read_metadata().state_dict_metadata
    ):
        raise ValueError(
            f"{load_dir} was written before the shared linear-attention layer's weight layout and would load "
            "scrambled. Re-convert it from the HuggingFace checkpoint (tools/convert_hf_to_torch_dist.py)."
        )


def is_release_checkpoint(load_path: str | Path | None, ckpt_step: int | None) -> bool:
    """Whether Megatron reads ``load_path`` as a release (converted, untrained) checkpoint."""
    if load_path is None or ckpt_step is not None:
        return False
    path = Path(load_path)
    tracker = path / "latest_checkpointed_iteration.txt"
    if tracker.is_file():
        # what Megatron reads, even in a directory that happens to be named release
        return tracker.read_text().strip() == "release"
    return path.name == "release"


def _is_megatron_checkpoint(path: str | Path) -> bool:
    return (Path(path) / "latest_checkpointed_iteration.txt").is_file() or bool(
        re.fullmatch(r"iter_\d{7}", Path(path).name)
    )


@contextmanager
def _hide_critic_value_head_from_hf_load(ddp_model):
    value_heads = [
        (chunk, name, head)
        for chunk in unwrap_model(ddp_model)
        for name, head in chunk.named_children()
        if isinstance(head, LinearForLastLayer)
    ]
    for chunk, name, _ in value_heads:
        delattr(chunk, name)
    try:
        yield
    finally:
        for chunk, name, head in value_heads:
            setattr(chunk, name, head)


@contextmanager
def _hide_native_lora_adapters_from_hf_load(ddp_model):
    """mbridge maps every parameter to an HF weight, and the base checkpoint has no adapter weights."""
    from miles.backends.megatron_utils.lora.native.modules.linear import NativeLoRAAdapter

    adapters = [
        (parent, name, child)
        for chunk in unwrap_model(ddp_model)
        for parent in list(chunk.modules())
        for name, child in list(parent.named_children())
        if isinstance(child, NativeLoRAAdapter)
    ]
    for parent, name, _ in adapters:
        delattr(parent, name)
    try:
        yield
    finally:
        for parent, name, child in adapters:
            parent.add_module(name, child)


def _load_hf_weights_with_mbridge(ddp_model, args, load_path: str) -> None:
    """Raw-mode HF load through mbridge for models Megatron-Bridge lacks; staging copies bypass the memory saver."""
    from contextlib import nullcontext

    import torch

    import miles_plugins.mbridge  # noqa: F401
    from mbridge import AutoBridge

    if args.offload_train:
        from torch_memory_saver import torch_memory_saver

        bypass = torch_memory_saver.disable()
        # mbridge's state_dict() would re-allocate expert_bias as fp32 inside the bypass,
        # leaving that persistent buffer outside the saver
        for chunk in unwrap_model(ddp_model):
            for module in chunk.modules():
                if isinstance(module, TopKRouter):
                    module._maintain_float32_expert_bias()
    else:
        bypass = nullcontext()
    logger.info(f"Load checkpoint from HuggingFace model into Megatron via mbridge (path={load_path})")
    with (
        ModelCompanionInstallationUtils.hide(ddp_model),
        _hide_critic_value_head_from_hf_load(ddp_model),
        _hide_native_lora_adapters_from_hf_load(ddp_model),
        bypass,
    ):
        bridge = AutoBridge.from_pretrained(load_path, trust_remote_code=True)
        bridge.load_weights(ddp_model, load_path, memory_efficient=True)
    torch.cuda.synchronize()


def _load_checkpoint_hf(ddp_model, optimizer, args, load_path: str):
    if args.megatron_to_hf_mode != "bridge":
        _load_hf_weights_with_mbridge(ddp_model, args, load_path)
    else:
        logger.info(f"Load checkpoint from HuggingFace model into Megatron (path={load_path})")

        with megatron_bridge_utils.patch_megatron_model(ddp_model), _hide_critic_value_head_from_hf_load(ddp_model):
            bridge = megatron_bridge_utils.load_auto_bridge(load_path)
            bridge.load_hf_weights(ddp_model)

    # Copied from Megatron-core :: load_checkpoint (with simplifications)
    if (args.backend.fp16 or args.backend.bf16) and optimizer is not None:
        assert not args.backend.load_main_params_from_ckpt
        optimizer.reload_model_params()

    # We can see `successfully loaded checkpoint from ... [ t 1/2, p 1/1 ] at iteration 0`
    # when loading Megatron, thus it is 0
    iteration = 0
    num_floating_point_operations_so_far = 0
    return iteration, num_floating_point_operations_so_far


def _is_dir_nonempty(path):
    with os.scandir(path) as it:
        return any(it)
