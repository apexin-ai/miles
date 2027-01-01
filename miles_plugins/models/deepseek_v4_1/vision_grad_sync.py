"""With --overlap-grad-reduce: defer DDP bucket groups holding DeepSeek-V4.1 visual parameters to finish_grad_sync.

Mirrors miles_plugins/models/qwen3_8_next/vision_grad_sync.py for DeepSeek-V4.1 (`model.visual.*`).
"""

from __future__ import annotations

import logging

import torch.distributed as dist

logger = logging.getLogger(__name__)

MARKER = "_dsv41_deferred_grad_sync"


def is_dsv41_vision_parameter_name(name: str) -> bool:
    return name.startswith("visual.") or ".visual." in name


def _defer(group) -> None:
    if getattr(group, MARKER, False):  # config-access-exempt: our own marker on a Megatron bucket group
        return
    finish = group.finish_grad_sync

    def register_grad_ready(param, force_all_reduce=False):
        assert group.ddp_config.overlap_grad_reduce
        if group.is_last_microbatch:
            assert param in group.param_to_bucket, "Param is not in the bucket group"
            counts = group.per_param_grad_ready_counts
            counts[param] = counts.get(param, 0) + 1

    def finish_grad_sync(force_all_reduce=False):
        if not group.is_first_batch and not group.grad_reduce_finished and group.grad_reduce_handle is None:
            counts, golden = group.per_param_grad_ready_counts, group.golden_per_param_grad_ready_counts
            if counts != golden:
                raise AssertionError(
                    f"Deferred DSV41 vision bucket group: {len(counts)}/{len(group.params)} params have grad "
                    "available, or a parameter reported a different number of times than in the first step"
                )
            group.start_grad_sync(force_all_reduce=force_all_reduce)
        return finish(force_all_reduce=force_all_reduce)

    group.register_grad_ready = register_grad_ready
    group.finish_grad_sync = finish_grad_sync
    setattr(group, MARKER, True)


def bucket_groups(chunk) -> list:
    return list(chunk.bucket_groups) + list(chunk.expert_parallel_bucket_groups)


def defer_vision_bucket_groups(model_chunks) -> list[str]:
    """Defer every DDP bucket group holding a DeepSeek-V4.1 visual parameter when overlap_grad_reduce is enabled."""
    deferred = []
    for c, chunk in enumerate(model_chunks):
        ddp_config = getattr(chunk, "ddp_config", None)  # config-access-exempt: only Megatron DDP chunks have one
        if ddp_config is None or not ddp_config.overlap_grad_reduce:
            continue
        vision = {p for name, p in chunk.named_parameters() if is_dsv41_vision_parameter_name(name)}
        groups = bucket_groups(chunk)
        for index, group in enumerate(groups):
            if vision & group.params:
                _defer(group)
                deferred.append(f"{c}:{index}")
        left = [
            i
            for i, g in enumerate(groups)
            if vision & g.params and not getattr(g, MARKER, False)  # config-access-exempt: our own marker
        ]
        if left:
            raise AssertionError(f"bucket groups {left} of chunk {c} hold DSV41 vision params but are not deferred")
    if any(getattr(chunk, "ddp_config", None) is not None for chunk in model_chunks):  # config-access-exempt: DDP
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        print(f"DSV41_F8_DEFERRED rank={rank} groups=[{','.join(deferred)}]", flush=True)
    return deferred
