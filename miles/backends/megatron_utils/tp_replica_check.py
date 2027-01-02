"""Cross-TP-rank consistency check for TP-replicated tensors.

Every rank of a TP group holds its own copy of each TP-replicated parameter (norms, routers, the
Qwen3.8 GDN, ...) and of the optimizer state for its shard of it. A checkpoint stores the TP-rank-0
copy only, so a copy that drifted on another rank changes silently on reload. This check compares,
against TP rank 0, every replicated parameter and everything the optimizer keeps for it
(the fp32 master shard, Adam moments, the per-param or per-group step count, an offloaded optimizer's
CPU master). By default it requires bitwise identity; optional explicit tolerances
``MILES_TP_REPLICA_MAX_ULP`` (integer ULP distance on finite floating-point tensors, e.g. ``1`` for
benign 1-ULP BF16 rounding under ``grad_reduce_in_bf16``) and ``MILES_TP_REPLICA_ATOL`` (finite
non-negative absolute tolerance on finite floating-point tensors, e.g. ``1e-5``) allow bounded
floating-point rounding while keeping integer/step counters, NaN/Inf, layout/shape/dtype, and any
out-of-tolerance drift strictly fail-closed.

``MILES_TP_REPLICA_CHECK=0`` turns the check off. ``MILES_TENSOR_DIGEST_DIR=<dir>`` also writes the
sha256 of every local tensor (sharded ones included) at every check, so a save and the reload that
follows can be compared tensor by tensor:
``python -m miles.backends.megatron_utils.tp_replica_check <dir> <tag before save> <tag after load>``.
"""

import json
import logging
import math
import numbers
import os
import re
import sys
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path

import torch
import torch.distributed as dist

from miles.backends.training_utils.weight_update.checksum_utils import hash_tensor_sha256

logger = logging.getLogger(__name__)

_CHUNK = 1 << 28  # bytes per broadcast
_MAX_REPORTED = 8
_dump_run_id: str | None = None


def is_tp_replicated(param: torch.Tensor) -> bool:
    # Megatron marks TP-sharded params with tensor_model_parallel and expert params with allreduce=False;
    # both legitimately differ across the ranks of a TP group.
    sharded = getattr(
        param, "tensor_model_parallel", False
    )  # config-access-exempt: Megatron sets this tensor attribute only on TP-sharded params
    expert = not getattr(
        param, "allreduce", True
    )  # config-access-exempt: Megatron sets allreduce=False only on expert-parallel params
    return not sharded and not expert


def _sub_optimizers(optimizer) -> Iterator:
    chained = getattr(
        optimizer, "chained_optimizers", None
    )  # config-access-exempt: only ChainedOptimizer wraps sub-optimizers
    if chained is None:
        yield optimizer
    else:
        for sub in chained:
            yield from _sub_optimizers(sub)


def _optimizer_param_owners(sub) -> dict[int, torch.Tensor]:
    """id(tensor the torch optimizer steps) -> model param, for the Megatron optimizer layouts."""
    owners = {}
    pairs = [
        # DistributedOptimizer: fp32 model params step through a view of their shard; bf16/fp16 ones through
        # an fp32 master shard, or through the bf16 shard itself with the precision-aware optimizer.
        ("model_fp32_groups", "shard_fp32_groups"),
        ("model_float16_groups", "shard_fp32_from_float16_groups"),
        ("model_float16_groups", "shard_float16_groups"),
        # Float16OptimizerWithFloat16Params
        ("float16_groups", "fp32_from_float16_groups"),
    ]
    for model_attr, shard_attr in pairs:
        model_groups = getattr(sub, model_attr, None)  # config-access-exempt: attribute set depends on optimizer class
        shard_groups = getattr(sub, shard_attr, None)  # config-access-exempt: attribute set depends on optimizer class
        if model_groups is None or shard_groups is None:
            continue
        for model_group, shard_group in zip(model_groups, shard_groups, strict=True):
            for model_param, shard in zip(model_group, shard_group, strict=True):
                if shard is not None:
                    owners.setdefault(id(shard), model_param)
    return owners


def _as_tensor(value) -> torch.Tensor | None:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, bool | numbers.Integral):
        return torch.tensor(int(value), dtype=torch.int64)
    if isinstance(value, numbers.Real):
        return torch.tensor(float(value), dtype=torch.float64)
    return None


def named_tensors(
    model: Sequence[torch.nn.Module], optimizer=None, *, replicated_only: bool
) -> Iterator[tuple[str, torch.Tensor]]:
    """Parameters, then each optimizer-stepped tensor, every state entry (tensors and numbers) and the step of
    its param group per param.

    Raises if the optimizer steps a tensor that cannot be traced back to a model param: a check that
    silently skipped optimizer state would report agreement it never verified.
    """
    names = {}
    for chunk_idx, chunk in enumerate(model):
        for name, param in chunk.named_parameters():
            names[id(param)] = (f"pp{chunk_idx}.{name}", param)
            if not replicated_only or is_tp_replicated(param):
                yield f"pp{chunk_idx}.{name}", param
    if optimizer is None:
        return
    for sub_idx, sub in enumerate(_sub_optimizers(optimizer)):
        inner = (
            sub if isinstance(sub, torch.optim.Optimizer) else getattr(sub, "optimizer", None)
        )  # config-access-exempt: Megatron optimizers wrap a torch optimizer, stub optimizers wrap none
        if not isinstance(inner, torch.optim.Optimizer):
            continue
        owners = _optimizer_param_owners(sub)
        for group in inner.param_groups:
            for stepped in group["params"]:
                owner = owners.get(id(stepped), stepped)
                if id(owner) not in names:
                    raise RuntimeError(
                        f"optimizer {sub_idx} ({type(inner).__name__}) steps a {tuple(stepped.shape)} tensor that "
                        "is not traceable to a model parameter; the TP replica check does not support this layout"
                    )
                name, param = names[id(owner)]
                if replicated_only and not is_tp_replicated(param):
                    continue
                if stepped is not param:
                    yield f"{name}#main", stepped
                for key, value in sorted(inner.state.get(stepped, {}).items()):
                    tensor = _as_tensor(value)
                    if tensor is None:
                        raise RuntimeError(f"{name}: optimizer state {key!r} has unsupported type {type(value).__name__}")
                    yield f"{name}#{key}", tensor
                if "step" in group:
                    # TE / Apex FusedAdam keep one step count per param group, not per param
                    tensor = _as_tensor(group["step"])
                    if tensor is None:
                        raise RuntimeError(f"{name}: param group step has unsupported type {type(group['step']).__name__}")
                    yield f"{name}#group.step", tensor


def _collective_device(group) -> torch.device:
    if dist.get_backend(group) == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    # raw bytes: NaN payloads and -0.0 compare bitwise, and gloo and NCCL both broadcast uint8
    return tensor.detach().reshape(-1).contiguous().view(torch.uint8)


def _differs_from(tensor: torch.Tensor, *, src: int, group, device) -> bool:
    """Bitwise comparison with the copy on ``src``; every rank issues the same broadcasts."""
    raw = _bytes(tensor)
    differs = False
    for start in range(0, max(raw.numel(), 1), _CHUNK):
        local = raw[start : start + _CHUNK].to(device)
        reference = local.clone()
        dist.broadcast(reference, src=src, group=group)
        differs |= not torch.equal(local, reference)
    return differs


def _parse_replica_tolerances(
    *, max_ulp: int | None = None, atol: float | None = None
) -> tuple[int, float]:
    """Fail-closed parsing of TP-replica floating-point tolerances."""
    if max_ulp is None:
        raw_ulp = os.environ.get("MILES_TP_REPLICA_MAX_ULP", "0").strip()
        if not raw_ulp:
            resolved_ulp = 0
        else:
            try:
                resolved_ulp = int(raw_ulp)
            except ValueError as exc:
                raise ValueError(
                    f"MILES_TP_REPLICA_MAX_ULP must be a non-negative integer, got {raw_ulp!r}"
                ) from exc
    else:
        if isinstance(max_ulp, bool) or not isinstance(max_ulp, int):
            raise ValueError(f"max_ulp must be a non-negative integer, got {max_ulp!r}")
        resolved_ulp = max_ulp
    if resolved_ulp < 0:
        raise ValueError(f"MILES_TP_REPLICA_MAX_ULP must be >= 0, got {resolved_ulp}")

    if atol is None:
        raw_atol = os.environ.get("MILES_TP_REPLICA_ATOL", "0").strip()
        if not raw_atol:
            resolved_atol = 0.0
        else:
            try:
                resolved_atol = float(raw_atol)
            except ValueError as exc:
                raise ValueError(
                    f"MILES_TP_REPLICA_ATOL must be a finite non-negative float, got {raw_atol!r}"
                ) from exc
    else:
        if isinstance(atol, bool) or not isinstance(atol, (int, float)):
            raise ValueError(f"atol must be a finite non-negative float, got {atol!r}")
        resolved_atol = float(atol)
    if not math.isfinite(resolved_atol) or resolved_atol < 0.0:
        raise ValueError(f"MILES_TP_REPLICA_ATOL must be finite and >= 0.0, got {resolved_atol!r}")

    return resolved_ulp, resolved_atol


def _within_ulp_mask(local: torch.Tensor, reference: torch.Tensor, max_ulp: int) -> torch.Tensor:
    """Exact overflow-free IEEE/bfloat16 ULP distance check on finite floating-point tensors."""
    if local.dtype in (torch.bfloat16, torch.float16):
        a = local.view(torch.int16).to(torch.int32) & 0xFFFF
        b = reference.view(torch.int16).to(torch.int32) & 0xFFFF
        sign_bit = 0x8000
        mag_mask = 0x7FFF
        same_sign = ((a ^ b) & sign_bit) == 0
        mag_a = a & mag_mask
        mag_b = b & mag_mask
        ulp = torch.where(same_sign, (mag_a - mag_b).abs(), mag_a + mag_b)
        return ulp <= max_ulp
    if local.dtype == torch.float32:
        a = local.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        b = reference.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sign_bit = 0x80000000
        mag_mask = 0x7FFFFFFF
        same_sign = ((a ^ b) & sign_bit) == 0
        mag_a = a & mag_mask
        mag_b = b & mag_mask
        ulp = torch.where(same_sign, (mag_a - mag_b).abs(), mag_a + mag_b)
        return ulp <= max_ulp
    if local.dtype == torch.float64:
        a = local.view(torch.int64)
        b = reference.view(torch.int64)
        same_sign = (a < 0) == (b < 0)
        mag_a = a & 0x7FFFFFFFFFFFFFFF
        mag_b = b & 0x7FFFFFFFFFFFFFFF
        same_ok = (mag_a - mag_b).abs() <= max_ulp
        # Avoid int64 overflow when summing two large opposite-sign magnitudes:
        opp_ok = (mag_a <= max_ulp) & (mag_b <= (max_ulp - mag_a))
        return torch.where(same_sign, same_ok, opp_ok)
    return torch.zeros(local.shape, dtype=torch.bool, device=local.device)


def _compare_with_tolerance(
    tensor: torch.Tensor, *, src: int, group, device, max_ulp: int, atol: float
) -> tuple[bool, bool]:
    """Compare ``tensor`` with ``src``; returns ``(exceeds_tolerance, has_within_tol_diff)``.

    Non-floating-point tensors (ints, bools, step counts) ALWAYS require bitwise identity.
    Floating-point non-finite values (NaN/Inf) ALWAYS require bitwise identity (never relaxed).
    """
    if (max_ulp == 0 and atol == 0.0) or not tensor.is_floating_point():
        return _differs_from(tensor, src=src, group=group, device=device), False

    flat = tensor.detach().reshape(-1).contiguous()
    elem_size = max(flat.element_size(), 1)
    elem_chunk = max(_CHUNK // elem_size, 1)
    exceeded = False
    within_tol_diff = False

    for start in range(0, max(flat.numel(), 1), elem_chunk):
        local = flat[start : start + elem_chunk].to(device)
        reference = local.clone()
        dist.broadcast(reference, src=src, group=group)
        if local.numel() == 0:
            continue
        local_u8 = local.view(torch.uint8).reshape(local.numel(), elem_size)
        ref_u8 = reference.view(torch.uint8).reshape(reference.numel(), elem_size)
        bitwise_eq = (local_u8 == ref_u8).all(dim=-1)
        if bool(bitwise_eq.all()):
            continue

        mismatch_mask = ~bitwise_eq
        loc_m = local[mismatch_mask]
        ref_m = reference[mismatch_mask]
        both_finite = torch.isfinite(loc_m) & torch.isfinite(ref_m)
        ok = torch.zeros(loc_m.shape, dtype=torch.bool, device=device)
        if max_ulp > 0:
            ok |= both_finite & _within_ulp_mask(loc_m, ref_m, max_ulp)
        if atol > 0.0:
            abs_diff = (loc_m.to(torch.float64) - ref_m.to(torch.float64)).abs()
            ok |= both_finite & (abs_diff <= atol)

        if bool((~ok).any()):
            exceeded = True
        else:
            within_tol_diff = True

    return exceeded, within_tol_diff


def _max_abs_diff(tensor: torch.Tensor, *, src: int, group, device) -> float:
    local = tensor.detach().reshape(-1).to(device=device, dtype=torch.float64)
    reference = local.clone()
    dist.broadcast(reference, src=src, group=group)
    if not local.numel():
        return 0.0
    diff = (local - reference).abs()
    if bool(torch.isnan(diff).any()):
        return float("nan")
    return float(diff.max())


def check_tp_replicas(
    model: Sequence[torch.nn.Module],
    optimizer=None,
    *,
    where: str,
    group=None,
    max_ulp: int | None = None,
    atol: float | None = None,
) -> int:
    """Raise if any TP-replicated tensor differs beyond tolerance across the TP group; return compared count."""
    _maybe_dump_digests(model, optimizer, where=where)
    if os.environ.get("MILES_TP_REPLICA_CHECK", "1") == "0":
        return 0
    resolved_ulp, resolved_atol = _parse_replica_tolerances(max_ulp=max_ulp, atol=atol)
    if not dist.is_initialized():
        return 0
    if group is None:
        from megatron.core import mpu

        group = mpu.get_tensor_model_parallel_group()
    world = dist.get_world_size(group)
    if world == 1:
        return 0
    entries = list(named_tensors(model, optimizer, replicated_only=True))
    device = _collective_device(group)

    layout = [f"{name}|{t.dtype}|{tuple(t.shape)}" for name, t in entries]
    layouts = [None] * world
    dist.all_gather_object(layouts, layout, group=group)
    if any(other != layouts[0] for other in layouts):
        mismatch = [
            next((f"{a} vs {b}" for a, b in zip(layouts[0], other) if a != b), f"length {len(other)}")
            for other in layouts
        ]
        raise RuntimeError(
            f"[TP replica check @ {where}] TP ranks hold different replicated tensor lists "
            f"(counts {[len(x) for x in layouts]}); first difference from TP rank 0 by rank: {mismatch}"
        )

    src = dist.get_global_rank(group, 0)
    results = [
        _compare_with_tolerance(t, src=src, group=group, device=device, max_ulp=resolved_ulp, atol=resolved_atol)
        for _, t in entries
    ]
    differs = torch.tensor([1 if bad_flag else 0 for bad_flag, _ in results], dtype=torch.int32, device=device)
    within_tol = torch.tensor([1 if tol_flag else 0 for _, tol_flag in results], dtype=torch.int32, device=device)
    dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(within_tol, op=dist.ReduceOp.MAX, group=group)
    bad = differs.nonzero().flatten().tolist()
    within_tol_count = int(within_tol.sum().item())
    if not bad:
        if resolved_ulp == 0 and resolved_atol == 0.0:
            logger.info(
                f"[TP replica check @ {where}] {len(entries)} replicated tensors bitwise identical on {world} TP ranks"
            )
        else:
            logger.info(
                f"[TP replica check @ {where}] {len(entries)} replicated tensors verified within tolerance "
                f"(max_ulp={resolved_ulp}, atol={resolved_atol:g}, within_tol_nonzero={within_tol_count}) "
                f"on {world} TP ranks"
            )
        return len(entries)

    lines = []
    for idx in bad[:_MAX_REPORTED]:
        name, tensor = entries[idx]
        max_abs = [None] * world
        dist.all_gather_object(max_abs, _max_abs_diff(tensor, src=src, group=group, device=device), group=group)
        lines.append(
            f"{name} dtype={tensor.dtype} shape={tuple(tensor.shape)} differs from TP rank 0; "
            f"max|diff| by TP rank={max_abs}"
        )
    tol_suffix = (
        f" (max_ulp={resolved_ulp}, atol={resolved_atol:g})"
        if (resolved_ulp > 0 or resolved_atol > 0.0)
        else ""
    )
    raise RuntimeError(
        f"[TP replica check @ {where}] {len(bad)} of {len(entries)} TP-replicated tensors differ across TP ranks"
        f"{tol_suffix} (first {len(lines)} listed):\n  " + "\n  ".join(lines)
    )


def _dump_tag(where: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", where)


def _run_id() -> str:
    """One id per training process group, so a dump directory mixing two runs is detected."""
    global _dump_run_id
    if _dump_run_id is None:
        ids = [uuid.uuid4().hex]
        if dist.is_initialized():
            dist.broadcast_object_list(ids, src=0)
        _dump_run_id = ids[0]
    return _dump_run_id


def _maybe_dump_digests(model, optimizer, *, where: str) -> None:
    root = os.environ.get("MILES_TENSOR_DIGEST_DIR")
    if not root:
        return
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    run = _run_id()
    out = Path(root) / _dump_tag(where)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {name: hash_tensor_sha256(t) for name, t in named_tensors(model, optimizer, replicated_only=False)}
    record = {"rank": rank, "world_size": world, "run": run, "where": where, "tensors": tensors}
    tmp = out / f".rank{rank:05d}.json.tmp"
    tmp.write_text(json.dumps(record, sort_keys=True))
    tmp.replace(out / f"rank{rank:05d}.json")


def _load_dump(directory: Path) -> tuple[dict[int, dict], list[str]]:
    if not directory.is_dir():
        return {}, [f"{directory} does not exist"]
    records = {}
    for path in sorted(directory.glob("rank*.json")):
        record = json.loads(path.read_text())
        records[record["rank"]] = record
    if not records:
        return {}, [f"{directory} holds no rank dumps"]
    problems = []
    runs = {r.get("run") for r in records.values()}
    if len(runs) != 1:
        problems.append(f"{directory}: rank dumps come from {len(runs)} different runs (a reused directory)")
    stale = sorted(rank for rank, r in records.items() if _dump_tag(r["where"]) != directory.name)
    if stale:
        problems.append(f"{directory}: rank dumps {stale[:8]} were written for another tag")
    worlds = {r["world_size"] for r in records.values()}
    if len(worlds) != 1:
        problems.append(f"{directory}: rank dumps disagree on world size {sorted(worlds)}")
    elif set(records) != set(range(worlds.pop())):
        problems.append(f"{directory}: incomplete dump, ranks present {sorted(records)}")
    return records, problems


def compare_digest_dirs(before: Path, after: Path) -> list[str]:
    """Per-rank, per-tensor differences between two complete digest dumps; empty means identical."""
    records_before, problems = _load_dump(Path(before))
    records_after, problems_after = _load_dump(Path(after))
    problems += problems_after
    if problems:
        return problems
    if set(records_before) != set(records_after):
        return [f"rank sets differ: {sorted(records_before)} vs {sorted(records_after)}"]
    for rank in sorted(records_before):
        a, b = records_before[rank]["tensors"], records_after[rank]["tensors"]
        if not a:
            problems.append(f"rank {rank}: empty dump")
        for name in sorted(a.keys() | b.keys()):
            if a.get(name) != b.get(name):
                problems.append(f"rank {rank}: {name}: {a.get(name, 'missing')} -> {b.get(name, 'missing')}")
    return problems


if __name__ == "__main__":
    root, tag_before, tag_after = sys.argv[1:4]
    found = compare_digest_dirs(Path(root) / tag_before, Path(root) / tag_after)
    print("\n".join(found) if found else "identical")
    sys.exit(1 if found else 0)
