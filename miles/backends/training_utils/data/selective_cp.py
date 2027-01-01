"""Selective / Dynamic Context Parallelism (CP) for mixed-length SFT & RL workloads.

Real long-context SFT/RL batches have heavy-tailed sequence length distributions
(e.g., 80% <= 64K, 15% 128K-256K, 5% 512K-1M). Running a static ``CP=8`` or
``CP=12`` with ``recompute_granularity="full"`` across every microbatch wastes
substantial all-gather/ring communication and activation recomputation FLOPs on
short sequences.

This module provides opt-in (``MILES_DSV41_SELECTIVE_CP=1``) building blocks:
  1. Length-based bucketing (``SelectiveCPBucket``, ``SelectiveCPConfig``) that
     maps short sequences to ``CP=1`` (packed up to target token budget per GPU,
     ``none``/``selective`` recompute), medium sequences to ``CP=2/4``
     (``selective`` recompute), and long sequences to full ``CP=8/12`` (``full``
     recompute).
  2. Explicit ``SubCPGroupHierarchy`` that partitions a caller-supplied base CP
     ``ProcessGroup`` into lightweight sub-CP groups (zero global
     ``parallel_state.get_*_group()`` lookups).
  3. Synchronous wave scheduler (``plan_selective_cp_step``) using First-Fit
     Decreasing bin packing and LPT lane load balancing across ``sub_dp_size =
     base_cp_size // cp_size`` parallel lanes, with optional multi-DP wave-count
     alignment and zero-loss dummy padding microbatches so EP/PP/DDP remain
     deadlock-free.
  4. Exact loss and gradient scaling (``compute_selective_cp_loss_and_normalizer``)
     ensuring bit-equivalent global loss and parameter gradients across mixed
     ``CP=1/2/4/8/12`` microbatches for both ``calculate_per_token_loss=True``
     and ``calculate_per_token_loss=False``.
  5. Reversible per-microbatch context managers (``dynamic_recompute_context``,
     ``sub_cp_model_context``, ``selective_cp_microbatch_context``) for toggling
     recompute granularity and active sub-CP handles cleanly on model chunks.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import logging
import math
import os
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F

logger = logging.getLogger(__name__)

RecomputePolicy = Literal["none", "selective", "full"]
LossScalingMode = Literal["local_tokens", "megatron_legacy"]

DEFAULT_SELECTIVE_RECOMPUTE_MODULES: tuple[str, ...] = (
    "mla_up_proj",
    "layernorm",
    "moe_act",
    "core_attn",
)

__all__ = [
    "DEFAULT_SELECTIVE_RECOMPUTE_MODULES",
    "LossScalingMode",
    "RecomputePolicy",
    "SelectiveCPBucket",
    "SelectiveCPConfig",
    "SelectiveCPLossResult",
    "SelectiveCPMicrobatch",
    "SelectiveCPPhase",
    "SelectiveCPSchedule",
    "SelectiveCPWave",
    "SubCPGroupHierarchy",
    "SubCPHandle",
    "compute_dynamic_bshd_seqlen",
    "compute_selective_cp_loss_and_normalizer",
    "count_local_supervised_tokens",
    "dynamic_recompute_context",
    "get_or_build_sub_cp_hierarchy",
    "get_selective_cp_min_cp",
    "get_sub_cp_logits_and_tokens_offset",
    "group_schedule_into_phases",
    "is_dynamic_bshd_seqlen_enabled",
    "is_selective_cp_enabled",
    "is_varlen_sort_mb_enabled",
    "plan_selective_cp_step",
    "resolve_cp_size",
    "selective_cp_microbatch_context",
    "selective_cp_phase_context",
    "slice_response_mask_for_sub_cp",
    "slice_sequence_for_sub_cp",
    "sub_cp_model_context",
]


def _env_bool(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def is_selective_cp_enabled() -> bool:
    """Return True when ``MILES_DSV41_SELECTIVE_CP`` opts into dynamic CP."""
    return _env_bool("MILES_DSV41_SELECTIVE_CP", "0")


def is_dynamic_bshd_seqlen_enabled() -> bool:
    """Return True when per-microbatch dynamic BSHD sequence padding is enabled.

    Auto-enabled under ``MILES_DSV41_SELECTIVE_CP=1`` or independently via
    ``MILES_DSV41_DYNAMIC_BSHD_SEQLEN=1``.
    """
    return _env_bool("MILES_DSV41_DYNAMIC_BSHD_SEQLEN", "0") or is_selective_cp_enabled()


def is_varlen_sort_mb_enabled() -> bool:
    """Return True when length-sorted PP-balanced microbatch ordering is enabled."""
    return _env_bool("MILES_DSV41_VARLEN_SORT_MB", "0") or is_dynamic_bshd_seqlen_enabled()


def get_selective_cp_min_cp(default: int = 1) -> int:
    """Read optional minimum CP floor (`MILES_SELECTIVE_CP_MIN_CP`, default 1).

    Allows raising the minimum active CP size (e.g., `MIN_CP=2` on `CP=8`) to cut
    8-lane `CP=1` intra-wave DeepEP straggler skew in half while remaining 100%
    distribution-agnostic. Also accepts `MILES_DSV41_SELECTIVE_CP_MIN_CP` as an alias.
    """
    raw = os.environ.get("MILES_SELECTIVE_CP_MIN_CP", "").strip()
    if not raw:
        raw = os.environ.get("MILES_DSV41_SELECTIVE_CP_MIN_CP", "").strip()
    if not raw:
        return max(1, int(default))
    val = int(raw)
    if val < 1:
        raise ValueError(f"MILES_SELECTIVE_CP_MIN_CP must be >= 1, got {val}")
    return val


def compute_dynamic_bshd_seqlen(
    sample_length: int,
    *,
    cp_size: int,
    tp_size: int = 1,
    pad_multiplier: int = 128,
    max_compress_ratio: int = 2,
    allgather_cp: bool = True,
) -> int:
    """Compute minimal valid BSHD ``max_seq_len`` for a microbatch at active ``cp_size``.

    Guarantees:
      1. ``max_seq_len >= sample_length`` and divisible by ``cp_size``.
      2. ``seqlen_local = max_seq_len // cp_size`` is >= 128 (sliding-window halo)
         and divisible by ``max(128, tp_size * max(2, max_compress_ratio))``
         (DSv4.1 compressor ratio=2, TP zigzag 2*TP, B300/SM90 tile alignment).
      3. Under zigzag CP (``allgather_cp=False``), ``max_seq_len`` is divisible by
         ``2 * cp_size * local_mult``.
    """
    if cp_size < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}")
    tp = max(int(tp_size), 1)
    ratio = max(int(max_compress_ratio), 1)
    # Local chunk alignment: at least 128 (window_size & B300/SM90 o_group/DSA tile),
    # divisible by 2 * tp (indexer TP zigzag) and ratio (compressor ratio=2).
    local_align = math.lcm(128, 2 * tp, ratio)
    if cp_size == 1 and pad_multiplier > 0:
        local_align = math.lcm(local_align, tp * int(pad_multiplier))
    global_align = local_align * cp_size * (1 if (allgather_cp or cp_size == 1) else 2)
    target = max(int(sample_length), global_align)
    return ((target + global_align - 1) // global_align) * global_align


def resolve_cp_size(target_cp_size: int, base_cp_size: int) -> int:
    """Snap ``target_cp_size`` up to the smallest valid divisor of ``base_cp_size``.

    Snapping upward guarantees memory safety (a bucket never receives fewer CP
    ranks than requested) while always producing an exact partition of
    ``base_cp_size`` so ``sub_dp_size = base_cp_size // cp_size`` is integral.
    """
    if base_cp_size < 1:
        raise ValueError(f"base_cp_size must be >= 1, got {base_cp_size}")
    if target_cp_size < 1:
        raise ValueError(f"target_cp_size must be >= 1, got {target_cp_size}")
    clamped = min(target_cp_size, base_cp_size)
    for candidate in range(clamped, base_cp_size + 1):
        if base_cp_size % candidate == 0:
            return candidate
    return base_cp_size


@dataclass(frozen=True)
class SelectiveCPBucket:
    """Length bucket mapping sequences ``<= max_seq_len`` to a CP size and recompute policy."""

    name: str
    max_seq_len: int | None
    target_cp_size: int
    recompute_granularity: RecomputePolicy
    recompute_modules: tuple[str, ...] = DEFAULT_SELECTIVE_RECOMPUTE_MODULES
    pack_samples: bool = True
    max_tokens_per_gpu: int | None = None
    max_samples_per_bin: int | None = None

    def __post_init__(self) -> None:
        if self.target_cp_size < 1:
            raise ValueError(f"target_cp_size must be >= 1, got {self.target_cp_size}")
        if self.recompute_granularity not in ("none", "selective", "full"):
            raise ValueError(f"Unsupported recompute_granularity: {self.recompute_granularity!r}")
        if self.max_seq_len is not None and self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0 or None, got {self.max_seq_len}")


@dataclass(frozen=True)
class SelectiveCPConfig:
    """Configuration for length-bucketed selective CP and dynamic recomputation."""

    base_cp_size: int
    max_tokens_per_gpu: int
    buckets: tuple[SelectiveCPBucket, ...]
    pad_multiple: int = 128
    default_selective_recompute_modules: tuple[str, ...] = DEFAULT_SELECTIVE_RECOMPUTE_MODULES
    min_cp_size: int = 1

    def __post_init__(self) -> None:
        if self.base_cp_size < 1:
            raise ValueError(f"base_cp_size must be >= 1, got {self.base_cp_size}")
        if self.min_cp_size < 1:
            raise ValueError(f"min_cp_size must be >= 1, got {self.min_cp_size}")
        if self.max_tokens_per_gpu <= 0:
            raise ValueError(f"max_tokens_per_gpu must be > 0, got {self.max_tokens_per_gpu}")
        if not self.buckets:
            raise ValueError("SelectiveCPConfig requires at least one bucket")
        if self.pad_multiple <= 0:
            raise ValueError(f"pad_multiple must be > 0, got {self.pad_multiple}")

        prev_max: int | None = 0
        for idx, b in enumerate(self.buckets):
            if b.max_seq_len is None:
                if idx != len(self.buckets) - 1:
                    raise ValueError("Unbounded bucket (max_seq_len=None) must be the final bucket")
            else:
                if prev_max is None or b.max_seq_len <= prev_max:
                    raise ValueError("Buckets must have strictly increasing max_seq_len thresholds")
            prev_max = b.max_seq_len

    def effective_cp_size(self, bucket: SelectiveCPBucket) -> int:
        return resolve_cp_size(max(bucket.target_cp_size, self.min_cp_size), self.base_cp_size)

    def effective_max_tokens_per_gpu(self, bucket: SelectiveCPBucket) -> int:
        return bucket.max_tokens_per_gpu if bucket.max_tokens_per_gpu is not None else self.max_tokens_per_gpu

    def required_cp_sizes(self) -> tuple[int, ...]:
        from miles.backends.training_utils.data.varlen_wave20 import tail_wave_promote_enabled

        eff_min = resolve_cp_size(self.min_cp_size, self.base_cp_size)
        if tail_wave_promote_enabled():
            return tuple(c for c in range(eff_min, self.base_cp_size + 1) if self.base_cp_size % c == 0)
        sizes = {self.effective_cp_size(b) for b in self.buckets}
        sizes.add(self.base_cp_size)
        return tuple(sorted(sizes))

    def assign_bucket(self, seq_len: int) -> SelectiveCPBucket:
        for bucket in self.buckets:
            if bucket.max_seq_len is None or seq_len <= bucket.max_seq_len:
                return bucket
        return self.buckets[-1]

    @classmethod
    def default_for_dsv41(
        cls,
        base_cp_size: int,
        max_tokens_per_gpu: int = 122880,
        *,
        short_recompute: RecomputePolicy = "none",
        medium_recompute: RecomputePolicy = "selective",
        pad_multiple: int = 128,
        recompute_modules: tuple[str, ...] = DEFAULT_SELECTIVE_RECOMPUTE_MODULES,
    ) -> SelectiveCPConfig:
        """Build default DSv4.1 mixed-length bucket schedule.

        - ``<= 64K``: ``CP=1``, packed up to ``max_tokens_per_gpu``, ``short_recompute``
        - ``<= 128K``: ``CP=2`` (or smallest divisor >= 2), ``medium_recompute``
        - ``<= 256K``: ``CP=4`` (or smallest divisor >= 4), ``medium_recompute``
        - ``> 256K``: full ``CP=base_cp_size``, ``full`` recompute
        """
        raw_buckets: list[SelectiveCPBucket] = [
            SelectiveCPBucket(
                name="short_64k",
                max_seq_len=65536,
                target_cp_size=1,
                recompute_granularity=short_recompute,
                recompute_modules=recompute_modules,
                pack_samples=True,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
            SelectiveCPBucket(
                name="med_128k",
                max_seq_len=131072,
                target_cp_size=min(2, base_cp_size),
                recompute_granularity=medium_recompute,
                recompute_modules=recompute_modules,
                pack_samples=True,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
            SelectiveCPBucket(
                name="med_256k",
                max_seq_len=262144,
                target_cp_size=min(4, base_cp_size),
                recompute_granularity=medium_recompute,
                recompute_modules=recompute_modules,
                pack_samples=True,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
            SelectiveCPBucket(
                name="long_1m",
                max_seq_len=None,
                target_cp_size=base_cp_size,
                recompute_granularity="full",
                recompute_modules=recompute_modules,
                pack_samples=False,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
        ]
        # Collapse adjacent buckets that resolve to identical (cp_size, recompute, pack) when base_cp_size is small.
        merged: list[SelectiveCPBucket] = []
        for b in raw_buckets:
            eff_cp = resolve_cp_size(b.target_cp_size, base_cp_size)
            if (
                merged
                and resolve_cp_size(merged[-1].target_cp_size, base_cp_size) == eff_cp
                and merged[-1].recompute_granularity == b.recompute_granularity
                and merged[-1].pack_samples == b.pack_samples
            ):
                merged[-1] = SelectiveCPBucket(
                    name=b.name,
                    max_seq_len=b.max_seq_len,
                    target_cp_size=eff_cp,
                    recompute_granularity=b.recompute_granularity,
                    recompute_modules=b.recompute_modules,
                    pack_samples=b.pack_samples,
                    max_tokens_per_gpu=b.max_tokens_per_gpu,
                    max_samples_per_bin=b.max_samples_per_bin,
                )
            else:
                merged.append(
                    SelectiveCPBucket(
                        name=b.name,
                        max_seq_len=b.max_seq_len,
                        target_cp_size=eff_cp,
                        recompute_granularity=b.recompute_granularity,
                        recompute_modules=b.recompute_modules,
                        pack_samples=b.pack_samples,
                        max_tokens_per_gpu=b.max_tokens_per_gpu,
                        max_samples_per_bin=b.max_samples_per_bin,
                    )
                )
        return cls(
            base_cp_size=base_cp_size,
            max_tokens_per_gpu=max_tokens_per_gpu,
            buckets=tuple(merged),
            pad_multiple=pad_multiple,
            default_selective_recompute_modules=recompute_modules,
        )

    @classmethod
    def default_for_dsv41_prod_varlen(
        cls,
        base_cp_size: int,
        max_tokens_per_gpu: int = 163840,
        *,
        short_recompute: RecomputePolicy = "selective",
        medium_recompute: RecomputePolicy = "selective",
        med_cp_size: int | None = None,
        pad_multiple: int = 128,
        recompute_modules: tuple[str, ...] = DEFAULT_SELECTIVE_RECOMPUTE_MODULES,
    ) -> SelectiveCPConfig:
        """Production heavy-tailed BSHD (B=1, zero cross-doc leakage) schedule for DSv4.1.

        DeepSeek-V4.1's DSA/Indexer/Compressor/Engram do not apply document-boundary
        masks across packed multi-doc ``cu_seqlens``; therefore each GPU runs ``B=1``
        un-packed samples with per-microbatch dynamic BSHD seqlen and sub-CP scaling:
          - ``<= 160K`` (~100K majority tier): ``CP=1`` (8x sub-DP on CP=8, 4x on CP=4),
            ``short_recompute`` (``none`` on 288 GiB B300 PP5, ``selective`` default-safe).
          - ``<= 320K`` (~256K minority tier): ``CP=2`` (or ``med_cp_size``), ``selective``.
          - ``> 320K`` (512K-1M tail): full ``CP=base_cp_size``, ``full`` recompute.
        """
        eff_med_cp = resolve_cp_size(
            med_cp_size if med_cp_size is not None else min(2, base_cp_size), base_cp_size
        )
        raw_buckets = [
            SelectiveCPBucket(
                name="short_160k",
                max_seq_len=163840,
                target_cp_size=1,
                recompute_granularity=short_recompute,
                recompute_modules=recompute_modules,
                pack_samples=False,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
            SelectiveCPBucket(
                name="med_320k",
                max_seq_len=327680,
                target_cp_size=eff_med_cp,
                recompute_granularity=medium_recompute,
                recompute_modules=recompute_modules,
                pack_samples=False,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
            SelectiveCPBucket(
                name="long_1m",
                max_seq_len=None,
                target_cp_size=base_cp_size,
                recompute_granularity="full",
                recompute_modules=recompute_modules,
                pack_samples=False,
                max_tokens_per_gpu=max_tokens_per_gpu,
            ),
        ]
        merged: list[SelectiveCPBucket] = []
        for b in raw_buckets:
            eff_cp = resolve_cp_size(b.target_cp_size, base_cp_size)
            if (
                merged
                and resolve_cp_size(merged[-1].target_cp_size, base_cp_size) == eff_cp
                and merged[-1].recompute_granularity == b.recompute_granularity
                and merged[-1].pack_samples == b.pack_samples
            ):
                merged[-1] = SelectiveCPBucket(
                    name=b.name,
                    max_seq_len=b.max_seq_len,
                    target_cp_size=eff_cp,
                    recompute_granularity=b.recompute_granularity,
                    recompute_modules=b.recompute_modules,
                    pack_samples=b.pack_samples,
                    max_tokens_per_gpu=b.max_tokens_per_gpu,
                    max_samples_per_bin=b.max_samples_per_bin,
                )
            else:
                merged.append(
                    SelectiveCPBucket(
                        name=b.name,
                        max_seq_len=b.max_seq_len,
                        target_cp_size=eff_cp,
                        recompute_granularity=b.recompute_granularity,
                        recompute_modules=b.recompute_modules,
                        pack_samples=b.pack_samples,
                        max_tokens_per_gpu=b.max_tokens_per_gpu,
                        max_samples_per_bin=b.max_samples_per_bin,
                    )
                )
        return cls(
            base_cp_size=base_cp_size,
            max_tokens_per_gpu=max_tokens_per_gpu,
            buckets=tuple(merged),
            pad_multiple=pad_multiple,
            default_selective_recompute_modules=recompute_modules,
        )

    @classmethod
    def default_from_capacity(
        cls,
        base_cp_size: int,
        max_tokens_per_gpu: int,
        *,
        recompute: RecomputePolicy = "full",
        pack_samples: bool = False,
        pad_multiple: int = 128,
        recompute_modules: tuple[str, ...] = DEFAULT_SELECTIVE_RECOMPUTE_MODULES,
        min_cp_size: int = 1,
    ) -> SelectiveCPConfig:
        """Distribution-agnostic capacity-based CP bucketing: `CP(L) = min{c | base_cp_size, c >= min_cp : L <= c * max_tokens_per_gpu}`.

        Zero hardcoded sequence-length distribution assumptions: derives every bucket ceiling
        purely from `base_cp_size` divisors >= `min_cp_size` and per-GPU token capacity `max_tokens_per_gpu`.
        """
        eff_min = resolve_cp_size(min_cp_size, base_cp_size)
        divisors = [c for c in range(eff_min, base_cp_size + 1) if base_cp_size % c == 0]
        buckets: list[SelectiveCPBucket] = []
        for idx, c in enumerate(divisors):
            is_last = idx == len(divisors) - 1
            buckets.append(
                SelectiveCPBucket(
                    name=f"cap_cp{c}",
                    max_seq_len=None if is_last else int(c * max_tokens_per_gpu),
                    target_cp_size=c,
                    recompute_granularity=recompute,
                    recompute_modules=recompute_modules,
                    pack_samples=pack_samples,
                    max_tokens_per_gpu=max_tokens_per_gpu,
                )
            )
        return cls(
            base_cp_size=base_cp_size,
            max_tokens_per_gpu=max_tokens_per_gpu,
            buckets=tuple(buckets),
            pad_multiple=pad_multiple,
            default_selective_recompute_modules=recompute_modules,
            min_cp_size=eff_min,
        )

    @classmethod
    def from_env(
        cls,
        base_cp_size: int,
        max_tokens_per_gpu: int = 122880,
        *,
        pad_multiple: int = 128,
        qkv_format: str = "thd",
    ) -> SelectiveCPConfig:
        """Construct config from environment overrides.

        Supported env vars:
          - ``MILES_DSV41_SELECTIVE_CP_PRESET``: ``capacity`` (distribution-agnostic divisor bucketing,
            auto-selected when Wave 20 adaptive/unified mode is enabled), ``prod_varlen``, or ``thd_packed``
          - ``MILES_DSV41_SELECTIVE_CP_SHORT_RECOMPUTE``: ``none``, ``selective``, or ``full``
          - ``MILES_DSV41_SELECTIVE_CP_MED_RECOMPUTE``: ``selective`` or ``full``
          - ``MILES_DSV41_SELECTIVE_CP_MED_CP``: optional int override (e.g. ``2`` or ``4``)
          - ``MILES_DSV41_SELECTIVE_CP_RECOMPUTE_MODULES``: space/comma-separated module names
          - ``MILES_DSV41_SELECTIVE_CP_BUCKETS``: optional explicit spec
            ``"131072:1:full:0,262144:2:full:0,524288:4:full:0,inf:8:full:0"`` (``max_len:cp:recompute[:pack]``)
        """
        raw_mods = os.environ.get("MILES_DSV41_SELECTIVE_CP_RECOMPUTE_MODULES", "").strip()
        if raw_mods:
            mods = tuple(tok for tok in raw_mods.replace(",", " ").split() if tok)
        else:
            mods = DEFAULT_SELECTIVE_RECOMPUTE_MODULES

        min_cp = resolve_cp_size(get_selective_cp_min_cp(1), base_cp_size)
        from miles.backends.training_utils.data.dsv41_doc_packing import is_doc_packing_enabled

        doc_pack_bshd = (qkv_format == "bshd") and is_doc_packing_enabled()

        spec = os.environ.get("MILES_DSV41_SELECTIVE_CP_BUCKETS", "").strip()
        if not spec:
            from miles.backends.training_utils.data.varlen_wave20 import (
                adaptive_slocal_ckpt_enabled,
                unified_mixed_cp_1f1b_enabled,
            )

            use_cap_default = qkv_format == "bshd" and (
                adaptive_slocal_ckpt_enabled() or unified_mixed_cp_1f1b_enabled() or doc_pack_bshd
            )
            default_preset = "capacity" if use_cap_default else ("prod_varlen" if qkv_format == "bshd" else "thd_packed")
            preset = os.environ.get("MILES_DSV41_SELECTIVE_CP_PRESET", "").strip().lower() or default_preset
            if preset == "capacity":
                cap_rc = os.environ.get("MILES_DSV41_SELECTIVE_CP_SHORT_RECOMPUTE", "").strip().lower() or "full"
                return cls.default_from_capacity(
                    base_cp_size=base_cp_size,
                    max_tokens_per_gpu=max_tokens_per_gpu,
                    recompute=cap_rc,  # type: ignore[arg-type]
                    pack_samples=(qkv_format != "bshd") or doc_pack_bshd,
                    pad_multiple=pad_multiple,
                    recompute_modules=mods,
                    min_cp_size=min_cp,
                )
            default_short_rc = "selective" if preset == "prod_varlen" else "none"
            short_rc = os.environ.get("MILES_DSV41_SELECTIVE_CP_SHORT_RECOMPUTE", "").strip().lower() or default_short_rc
            med_rc = os.environ.get("MILES_DSV41_SELECTIVE_CP_MED_RECOMPUTE", "").strip().lower() or "selective"
            if preset == "prod_varlen":
                raw_med_cp = os.environ.get("MILES_DSV41_SELECTIVE_CP_MED_CP", "").strip()
                med_cp = int(raw_med_cp) if raw_med_cp else None
                cfg = cls.default_for_dsv41_prod_varlen(
                    base_cp_size=base_cp_size,
                    max_tokens_per_gpu=max(max_tokens_per_gpu, 163840),
                    short_recompute=short_rc,  # type: ignore[arg-type]
                    medium_recompute=med_rc,  # type: ignore[arg-type]
                    med_cp_size=med_cp,
                    pad_multiple=pad_multiple,
                    recompute_modules=mods,
                )
            else:
                cfg = cls.default_for_dsv41(
                    base_cp_size=base_cp_size,
                    max_tokens_per_gpu=max_tokens_per_gpu,
                    short_recompute=short_rc,  # type: ignore[arg-type]
                    medium_recompute=med_rc,  # type: ignore[arg-type]
                    pad_multiple=pad_multiple,
                    recompute_modules=mods,
                )
            if min_cp <= 1:
                return cfg
            return cls(
                base_cp_size=cfg.base_cp_size,
                max_tokens_per_gpu=cfg.max_tokens_per_gpu,
                buckets=_coalesce_buckets_for_min_cp(cfg.buckets, base_cp_size=base_cp_size, min_cp_size=min_cp),
                pad_multiple=cfg.pad_multiple,
                default_selective_recompute_modules=cfg.default_selective_recompute_modules,
                min_cp_size=min_cp,
            )

        buckets: list[SelectiveCPBucket] = []
        for idx, item in enumerate(spec.split(",")):
            parts = [p.strip() for p in item.split(":") if p.strip()]
            if len(parts) < 3 or len(parts) > 4:
                raise ValueError(
                    f"Invalid MILES_DSV41_SELECTIVE_CP_BUCKETS entry {item!r}; "
                    "expected 'max_len:cp:recompute[:pack]'"
                )
            max_len_raw, cp_raw, rc_raw = parts[0].lower(), parts[1], parts[2].lower()
            max_len = None if max_len_raw in ("inf", "none", "*") else int(max_len_raw)
            cp_val = resolve_cp_size(max(int(cp_raw), min_cp), base_cp_size)
            pack_val = (
                parts[3].lower() in ("1", "true", "yes", "pack")
                if len(parts) == 4
                else ((cp_val < base_cp_size) or doc_pack_bshd)
            )
            buckets.append(
                SelectiveCPBucket(
                    name=f"bucket_{idx}_cp{cp_val}",
                    max_seq_len=max_len,
                    target_cp_size=cp_val,
                    recompute_granularity=rc_raw,  # type: ignore[arg-type]
                    recompute_modules=mods,
                    pack_samples=pack_val,
                    max_tokens_per_gpu=max_tokens_per_gpu,
                )
            )
        return cls(
            base_cp_size=base_cp_size,
            max_tokens_per_gpu=max_tokens_per_gpu,
            buckets=_coalesce_buckets_for_min_cp(buckets, base_cp_size=base_cp_size, min_cp_size=min_cp),
            pad_multiple=pad_multiple,
            default_selective_recompute_modules=mods,
            min_cp_size=min_cp,
        )


def _coalesce_buckets_for_min_cp(
    buckets: Sequence[SelectiveCPBucket],
    *,
    base_cp_size: int,
    min_cp_size: int,
) -> tuple[SelectiveCPBucket, ...]:
    """Clamp each bucket to >= `min_cp_size` and merge adjacent buckets with identical
    `(cp_size, recompute_granularity, recompute_modules, pack_samples)` so contiguous
    length-sorted wave slicing operates across the entire unified tier without boundary splits."""
    merged: list[SelectiveCPBucket] = []
    for b in buckets:
        eff_cp = resolve_cp_size(max(b.target_cp_size, min_cp_size), base_cp_size)
        if (
            merged
            and merged[-1].target_cp_size == eff_cp
            and merged[-1].recompute_granularity == b.recompute_granularity
            and merged[-1].recompute_modules == b.recompute_modules
            and merged[-1].pack_samples == b.pack_samples
        ):
            merged[-1] = SelectiveCPBucket(
                name=b.name,
                max_seq_len=b.max_seq_len,
                target_cp_size=eff_cp,
                recompute_granularity=b.recompute_granularity,
                recompute_modules=b.recompute_modules,
                pack_samples=b.pack_samples,
                max_tokens_per_gpu=b.max_tokens_per_gpu,
                max_samples_per_bin=b.max_samples_per_bin,
            )
        else:
            merged.append(
                SelectiveCPBucket(
                    name=b.name,
                    max_seq_len=b.max_seq_len,
                    target_cp_size=eff_cp,
                    recompute_granularity=b.recompute_granularity,
                    recompute_modules=b.recompute_modules,
                    pack_samples=b.pack_samples,
                    max_tokens_per_gpu=b.max_tokens_per_gpu,
                    max_samples_per_bin=b.max_samples_per_bin,
                )
            )
    return tuple(merged)


# ---------------------------------------------------------------------------
# Sub-CP ProcessGroup Hierarchy (explicit ProcessGroup, zero global reads)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubCPHandle:
    """Explicit handle describing this rank's membership in a sub-CP partition."""

    cp_size: int
    cp_rank: int
    cp_group: dist.ProcessGroup | None
    sub_dp_size: int
    sub_dp_rank: int
    global_ranks: tuple[int, ...]


class SubCPGroupHierarchy:
    """Lightweight hierarchy of nested sub-CP process groups carved from ``base_cp_group``.

    Avoids all global ``parallel_state.get_*_group()`` lookups: callers pass the
    base CP ``ProcessGroup`` (or explicit rank list) directly.

    - ``cp_size == 1`` creates NO PyTorch ``ProcessGroup`` (``cp_group=None``).
    - ``cp_size == base_cp_size`` reuses ``base_cp_group`` directly.
    - Only strictly intermediate divisors (e.g., ``2`` and ``4`` for ``CP=8``)
      create sub-groups via ``dist.new_group``.
    """

    def __init__(
        self,
        *,
        base_cp_size: int,
        base_cp_rank: int,
        handles: dict[int, SubCPHandle],
        owned_groups: list[dist.ProcessGroup] | None = None,
    ) -> None:
        self.base_cp_size = base_cp_size
        self.base_cp_rank = base_cp_rank
        self._handles = dict(handles)
        self._owned_groups = list(owned_groups) if owned_groups is not None else []

    @property
    def supported_cp_sizes(self) -> tuple[int, ...]:
        return tuple(sorted(self._handles))

    def get(self, cp_size: int) -> SubCPHandle:
        resolved = resolve_cp_size(cp_size, self.base_cp_size)
        if resolved not in self._handles:
            raise KeyError(
                f"Sub-CP size {resolved} (requested {cp_size}) not initialized in hierarchy "
                f"(available: {self.supported_cp_sizes})"
            )
        return self._handles[resolved]

    def destroy(self) -> None:
        """Destroy only the intermediate sub-CP groups owned by this hierarchy."""
        if dist.is_initialized():
            for grp in self._owned_groups:
                dist.destroy_process_group(grp)
        self._owned_groups.clear()

    @classmethod
    def from_ranks(
        cls,
        base_cp_ranks: Sequence[int],
        rank: int,
        *,
        cp_sizes: Sequence[int] | None = None,
        base_cp_group: dist.ProcessGroup | None = None,
    ) -> SubCPGroupHierarchy:
        """Build a metadata-only hierarchy (no collective ``dist.new_group`` calls).

        Useful for dry-run scheduling, unit tests, and single-rank planning.
        """
        ranks_tuple = tuple(int(r) for r in base_cp_ranks)
        base_cp_size = len(ranks_tuple)
        if base_cp_size == 0:
            raise ValueError("base_cp_ranks must be non-empty")
        if rank not in ranks_tuple:
            raise ValueError(f"rank {rank} not found in base_cp_ranks={ranks_tuple}")
        base_cp_rank = ranks_tuple.index(rank)

        target_sizes = _normalize_requested_cp_sizes(base_cp_size, cp_sizes)
        handles: dict[int, SubCPHandle] = {}
        for c in target_sizes:
            sub_dp_size = base_cp_size // c
            sub_dp_rank = base_cp_rank // c
            cp_rank = base_cp_rank % c
            start = sub_dp_rank * c
            group_ranks = ranks_tuple[start : start + c]
            grp = base_cp_group if (c == base_cp_size and c > 1) else None
            handles[c] = SubCPHandle(
                cp_size=c,
                cp_rank=cp_rank,
                cp_group=grp,
                sub_dp_size=sub_dp_size,
                sub_dp_rank=sub_dp_rank,
                global_ranks=group_ranks,
            )
        return cls(base_cp_size=base_cp_size, base_cp_rank=base_cp_rank, handles=handles)

    @classmethod
    def build(
        cls,
        base_cp_group: dist.ProcessGroup | None,
        *,
        cp_sizes: Sequence[int] | None = None,
        all_base_cp_rank_lists: Sequence[Sequence[int]] | None = None,
        backend: str | None = None,
    ) -> SubCPGroupHierarchy:
        """Build sub-CP ``ProcessGroup`` hierarchy collectively from an explicit ``base_cp_group``.

        Args:
            base_cp_group: This rank's full CP process group (or ``None`` when ``CP=1``).
            cp_sizes: Desired sub-CP sizes (defaults to all divisors of ``base_cp_size``).
            all_base_cp_rank_lists: Optional complete list of all base CP groups across
                the world (in identical deterministic order on every rank). When omitted
                and ``dist.is_initialized()``, discovered automatically via
                ``dist.all_gather_object`` so multi-DP/TP/PP topologies never deadlock
                during ``dist.new_group``.
            backend: Optional backend passed to ``dist.new_group``.
        """
        if base_cp_group is None or not dist.is_initialized():
            rank = dist.get_rank() if dist.is_initialized() else 0
            return cls.from_ranks([rank], rank, cp_sizes=[1], base_cp_group=None)

        my_global_rank = dist.get_rank()
        my_base_ranks = tuple(int(r) for r in dist.get_process_group_ranks(base_cp_group))
        base_cp_size = len(my_base_ranks)
        base_cp_rank = my_base_ranks.index(my_global_rank)
        target_sizes = _normalize_requested_cp_sizes(base_cp_size, cp_sizes)

        if all_base_cp_rank_lists is None:
            world_size = dist.get_world_size()
            gathered: list[tuple[int, ...] | None] = [None] * world_size
            dist.all_gather_object(gathered, my_base_ranks)
            unique_groups = sorted({tuple(g) for g in gathered if g is not None})
        else:
            unique_groups = [tuple(int(r) for r in g) for g in all_base_cp_rank_lists]

        handles: dict[int, SubCPHandle] = {}
        owned_groups: list[dist.ProcessGroup] = []

        # c == 1 needs no ProcessGroup communicator.
        if 1 in target_sizes:
            handles[1] = SubCPHandle(
                cp_size=1,
                cp_rank=0,
                cp_group=None,
                sub_dp_size=base_cp_size,
                sub_dp_rank=base_cp_rank,
                global_ranks=(my_global_rank,),
            )

        # Strictly intermediate divisors: every world rank calls dist.new_group in identical order.
        for c in target_sizes:
            if c == 1 or c == base_cp_size:
                continue
            for base_ranks in unique_groups:
                if len(base_ranks) % c != 0:
                    continue
                n_sub = len(base_ranks) // c
                for sub_idx in range(n_sub):
                    sub_ranks = base_ranks[sub_idx * c : (sub_idx + 1) * c]
                    grp = dist.new_group(ranks=list(sub_ranks), backend=backend)
                    if my_global_rank in sub_ranks:
                        owned_groups.append(grp)
                        handles[c] = SubCPHandle(
                            cp_size=c,
                            cp_rank=sub_ranks.index(my_global_rank),
                            cp_group=grp,
                            sub_dp_size=base_cp_size // c,
                            sub_dp_rank=base_cp_rank // c,
                            global_ranks=sub_ranks,
                        )

        # Full base CP size reuses base_cp_group directly.
        if base_cp_size > 1 and base_cp_size in target_sizes:
            handles[base_cp_size] = SubCPHandle(
                cp_size=base_cp_size,
                cp_rank=base_cp_rank,
                cp_group=base_cp_group,
                sub_dp_size=1,
                sub_dp_rank=0,
                global_ranks=my_base_ranks,
            )

        return cls(
            base_cp_size=base_cp_size,
            base_cp_rank=base_cp_rank,
            handles=handles,
            owned_groups=owned_groups,
        )


def _normalize_requested_cp_sizes(base_cp_size: int, cp_sizes: Sequence[int] | None) -> list[int]:
    if cp_sizes is None:
        return [c for c in range(1, base_cp_size + 1) if base_cp_size % c == 0]
    resolved = {resolve_cp_size(int(c), base_cp_size) for c in cp_sizes}
    resolved.add(1)
    resolved.add(base_cp_size)
    return sorted(resolved)


_SUB_CP_HIERARCHY_CACHE: dict[tuple[int, tuple[int, ...]], SubCPGroupHierarchy] = {}


def get_or_build_sub_cp_hierarchy(
    base_cp_group: dist.ProcessGroup | None,
    *,
    cp_sizes: Sequence[int] | None = None,
) -> SubCPGroupHierarchy:
    """Process-cached ``SubCPGroupHierarchy.build`` keyed by explicit ``base_cp_group``."""
    base_cp_size = dist.get_world_size(base_cp_group) if (base_cp_group is not None and dist.is_initialized()) else 1
    req = tuple(_normalize_requested_cp_sizes(base_cp_size, cp_sizes))
    key = (id(base_cp_group), req)
    cached = _SUB_CP_HIERARCHY_CACHE.get(key)
    if cached is not None:
        return cached
    hierarchy = SubCPGroupHierarchy.build(base_cp_group, cp_sizes=req)
    _SUB_CP_HIERARCHY_CACHE[key] = hierarchy
    return hierarchy


# ---------------------------------------------------------------------------
# Bucketing, Packing, and Synchronous Wave Scheduling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectiveCPMicrobatch:
    """One microbatch executed by a rank inside a synchronous selective-CP wave."""

    wave_index: int
    bucket_name: str
    cp_size: int
    sub_dp_size: int
    sub_dp_rank: int
    recompute_granularity: RecomputePolicy
    recompute_modules: tuple[str, ...]
    sample_indices: tuple[int, ...]
    sample_lengths: tuple[int, ...]
    packed_tokens: int
    is_padding: bool = False


@dataclass(frozen=True)
class SelectiveCPWave:
    """All parallel sub-DP lanes executing simultaneously in one synchronous wave."""

    wave_index: int
    bucket_name: str
    cp_size: int
    sub_dp_size: int
    recompute_granularity: RecomputePolicy
    recompute_modules: tuple[str, ...]
    lane_microbatches: tuple[SelectiveCPMicrobatch, ...]


@dataclass(frozen=True)
class SelectiveCPSchedule:
    """Complete selective-CP wave schedule for one training step on a base DP rank."""

    base_cp_size: int
    base_cp_rank: int
    num_samples: int
    waves: tuple[SelectiveCPWave, ...]
    local_microbatches: tuple[SelectiveCPMicrobatch, ...]
    bucket_sample_counts: dict[str, int] = field(default_factory=dict)
    bucket_wave_counts: dict[str, int] = field(default_factory=dict)

    @property
    def num_microbatches(self) -> int:
        return len(self.local_microbatches)

    def summary(self) -> dict[str, Any]:
        total_tokens = 0
        cp1_tokens = 0
        non_full_recompute_tokens = 0
        padding_lanes = 0
        total_lanes = 0
        active_wave_max_weighted = 0
        all_lane_wave_max_weighted = 0
        max_intra_wave_spread = 0
        per_cp_imbalance: dict[int, list[int]] = {}
        for wave in self.waves:
            active_lens: list[int] = []
            for mb in wave.lane_microbatches:
                total_lanes += 1
                if mb.is_padding:
                    padding_lanes += 1
                    continue
                tok = mb.packed_tokens
                total_tokens += tok
                active_lens.append(tok)
                if mb.cp_size == 1:
                    cp1_tokens += tok
                if mb.recompute_granularity != "full":
                    non_full_recompute_tokens += tok
            if active_lens:
                w_max = max(active_lens)
                w_min = min(active_lens)
                w_sum = sum(active_lens)
                active_wave_max_weighted += w_max * len(active_lens)
                all_lane_wave_max_weighted += w_max * len(wave.lane_microbatches)
                if len(active_lens) > 1:
                    max_intra_wave_spread = max(max_intra_wave_spread, w_max - w_min)
                acc = per_cp_imbalance.setdefault(wave.cp_size, [0, 0, 0])
                acc[0] += w_max * len(active_lens)
                acc[1] += w_sum
                acc[2] += 1
        intra_imbalance_ratio = (active_wave_max_weighted / total_tokens) if total_tokens else 1.0
        wave_max_to_actual = (all_lane_wave_max_weighted / total_tokens) if total_tokens else 1.0
        per_cp_ratio = {
            f"cp{cp}": {
                "waves": vals[2],
                "intra_wave_len_imbalance_ratio": round((vals[0] / vals[1]) if vals[1] else 1.0, 4),
            }
            for cp, vals in sorted(per_cp_imbalance.items())
        }
        return {
            "num_samples": self.num_samples,
            "num_waves": len(self.waves),
            "static_unpacked_waves": self.num_samples,
            "wave_reduction_ratio": (self.num_samples / len(self.waves)) if self.waves else 1.0,
            "total_tokens": total_tokens,
            "cp1_token_fraction": (cp1_tokens / total_tokens) if total_tokens else 0.0,
            "non_full_recompute_token_fraction": (
                (non_full_recompute_tokens / total_tokens) if total_tokens else 0.0
            ),
            "padding_lane_fraction": (padding_lanes / total_lanes) if total_lanes else 0.0,
            "intra_wave_len_imbalance_ratio": round(intra_imbalance_ratio, 4),
            "wave_max_to_actual_ratio": round(wave_max_to_actual, 4),
            "intra_wave_max_spread_tokens": max_intra_wave_spread,
            "per_cp_imbalance": per_cp_ratio,
            "bucket_sample_counts": dict(self.bucket_sample_counts),
            "bucket_wave_counts": dict(self.bucket_wave_counts),
        }


def _pack_bucket_ffd(
    items: Sequence[tuple[int, int]],
    *,
    token_budget: int,
    pack_samples: bool,
    max_samples_per_bin: int | None = None,
    doc_align: int = 1,
) -> list[list[tuple[int, int]]]:
    """Pack ``(sample_idx, length)`` pairs via First-Fit Decreasing within ``token_budget``."""
    if not items:
        return []
    ordered = sorted(items, key=lambda pair: (-pair[1], pair[0]))
    if not pack_samples:
        return [[pair] for pair in ordered]

    align = max(1, int(doc_align))
    bins: list[list[tuple[int, int]]] = []
    bin_loads: list[int] = []
    for sample_idx, length in ordered:
        eff_len = ((int(length) + align - 1) // align) * align
        placed = False
        for b_idx, load in enumerate(bin_loads):
            if load + eff_len <= token_budget and (
                max_samples_per_bin is None or len(bins[b_idx]) < max_samples_per_bin
            ):
                bins[b_idx].append((sample_idx, length))
                bin_loads[b_idx] = load + eff_len
                placed = True
                break
        if not placed:
            bins.append([(sample_idx, length)])
            bin_loads.append(eff_len)
    return bins


def _assign_bins_to_lanes_lpt(
    bins: Sequence[list[tuple[int, int]]],
    *,
    num_lanes: int,
    num_waves: int,
    apply_pyramid: bool = False,
    wave_order_mode: str | None = None,
) -> list[list[list[tuple[int, int]] | None]]:
    """Assign packed bins to ``num_waves x num_lanes`` slots balancing per-wave token load."""
    if num_waves == 0:
        return []
    # Sort bins descending by total tokens so heavy bins pair together in the same wave.
    sorted_bins = sorted(bins, key=lambda b: (-sum(length for _, length in b), b[0][0]))
    waves: list[list[list[tuple[int, int]] | None]] = []
    for w in range(num_waves):
        start = w * num_lanes
        chunk = sorted_bins[start : start + num_lanes]
        row: list[list[tuple[int, int]] | None] = list(chunk)
        while len(row) < num_lanes:
            row.append(None)
        waves.append(row)
    eff_mode = wave_order_mode if wave_order_mode is not None else ("pyramid" if apply_pyramid else "none")
    if eff_mode != "none" and len(waves) > 2:
        from miles.backends.training_utils.data.varlen_wave20 import reorder_waves

        waves = reorder_waves(
            waves,
            key=lambda row: max((sum(length for _, length in cell) for cell in row if cell is not None), default=0),
            mode=eff_mode,
        )
    return waves


@dataclass(frozen=True)
class SelectiveCPPhase:
    """Contiguous group of waves sharing identical ``(cp_size, recompute_granularity)``.

    Executing one ``forward_backward_func`` per phase guarantees that under PP > 1
    (1F1B / VPP=2 / ZB1P) every in-flight microbatch in the pipeline uses the exact
    same sub-CP group, recompute policy, and homogeneous length tier.
    """

    phase_index: int
    bucket_name: str
    cp_size: int
    sub_dp_size: int
    recompute_granularity: RecomputePolicy
    recompute_modules: tuple[str, ...]
    start_wave: int
    num_waves: int
    local_microbatches: tuple[SelectiveCPMicrobatch, ...]


def group_schedule_into_phases(schedule: SelectiveCPSchedule) -> list[SelectiveCPPhase]:
    """Partition a ``SelectiveCPSchedule`` into contiguous same-(cp_size, recompute) phases."""
    if not schedule.local_microbatches:
        return []
    phases: list[SelectiveCPPhase] = []
    start = 0
    mbs = schedule.local_microbatches
    while start < len(mbs):
        first = mbs[start]
        end = start + 1
        while (
            end < len(mbs)
            and mbs[end].cp_size == first.cp_size
            and mbs[end].recompute_granularity == first.recompute_granularity
            and mbs[end].recompute_modules == first.recompute_modules
        ):
            end += 1
        phases.append(
            SelectiveCPPhase(
                phase_index=len(phases),
                bucket_name=first.bucket_name,
                cp_size=first.cp_size,
                sub_dp_size=first.sub_dp_size,
                recompute_granularity=first.recompute_granularity,
                recompute_modules=first.recompute_modules,
                start_wave=start,
                num_waves=end - start,
                local_microbatches=mbs[start:end],
            )
        )
        start = end
    return phases


def plan_selective_cp_step(
    total_lengths: Sequence[int],
    config: SelectiveCPConfig,
    *,
    base_cp_rank: int = 0,
    dp_group: dist.ProcessGroup | None = None,
    device: torch.device | str | None = None,
    min_waves_multiple: int = 1,
) -> SelectiveCPSchedule:
    """Bucket, pack, and wave-schedule a step's local samples across dynamic sub-CP sizes.

    All ``base_cp_size`` ranks in a CP group pass the same ``total_lengths`` for
    their shared base DP shard and their own ``base_cp_rank``. Every rank builds
    the identical global wave list and extracts the exact microbatch assigned to
    its ``sub_dp_rank = base_cp_rank // cp_size`` lane in each wave.

    When ``dp_group`` is provided with size > 1, per-bucket wave counts are
    ``all_reduce(MAX)`` synchronized across base DP ranks so all ranks across
    the entire cluster execute the exact same sequence of
    ``(cp_size, recompute_granularity)`` waves in lockstep.

    When ``min_waves_multiple > 1`` (e.g. ``pp_size`` under interleaved VPP > 1),
    non-empty bucket wave counts are rounded up to a multiple of
    ``min_waves_multiple`` using zero-loss padding waves.
    """
    base_cp_size = config.base_cp_size
    if not (0 <= base_cp_rank < base_cp_size):
        raise ValueError(f"base_cp_rank={base_cp_rank} out of range [0, {base_cp_size})")
    wave_mult = max(int(min_waves_multiple), 1)

    bucket_items: dict[str, list[tuple[int, int]]] = {b.name: [] for b in config.buckets}
    for sample_idx, length in enumerate(total_lengths):
        bucket = config.assign_bucket(int(length))
        bucket_items[bucket.name].append((sample_idx, int(length)))

    from miles.backends.training_utils.data.varlen_wave20 import (
        get_wave_order_mode,
        reorder_waves,
        tail_wave_promote_enabled,
        unified_mixed_cp_1f1b_enabled,
    )

    packed_per_bucket: list[tuple[SelectiveCPBucket, int, int, list[list[tuple[int, int]]]]] = []
    promoted_entries: list[tuple[SelectiveCPBucket, int, int, list[list[tuple[int, int]]]]] = []
    use_unified = unified_mixed_cp_1f1b_enabled()
    promote_on = tail_wave_promote_enabled() and (wave_mult == 1 or use_unified)
    dp_world = dist.get_world_size(dp_group) if (dp_group is not None and dist.is_initialized()) else 1

    from miles.backends.training_utils.data.dsv41_doc_packing import (
        get_doc_packing_align,
        get_doc_packing_max_tokens,
        is_doc_packing_enabled,
    )

    doc_pack_on = is_doc_packing_enabled()
    _doc_align = get_doc_packing_align() if doc_pack_on else 1
    _pack_max_tokens = get_doc_packing_max_tokens() if doc_pack_on else 0

    if doc_pack_on and any(b.pack_samples for b in config.buckets):
        # Cross-Bucket Best-Fit Decreasing (BFD) Multi-Document Packing:
        # Packs all samples descending into tightest existing CP bin slack (`<= min(cp * max_tokens_per_gpu, pack_max_tokens)`)
        # before opening a new bin at the smallest valid CP tier -> achieves ~99-99.99% ideal token
        # efficiency; optional `MILES_DSV41_DOC_PACKING_MAX_TOKENS` caps multi-doc bin size (e.g. 256K-384K
        # under `MIN_CP=8`) to keep optimal wave count / small PP bubble while leaving solo long docs untouched.
        tier_entries = sorted(
            [
                (config.effective_cp_size(b), config.effective_max_tokens_per_gpu(b) * config.effective_cp_size(b), b)
                for b in config.buckets
            ],
            key=lambda x: (x[0], x[1]),
        )
        all_items = sorted(((i, int(l)) for i, l in enumerate(total_lengths)), key=lambda p: (-p[1], p[0]))
        # Each open bin: [bucket_name, cp_size, pack_cap, max_samples, load, [(idx, len), ...]]
        open_bins: list[list[Any]] = []
        for s_idx, s_len in all_items:
            eff = ((s_len + _doc_align - 1) // _doc_align) * _doc_align
            best_bi = -1
            best_rem = 1 << 60
            for bi, ob in enumerate(open_bins):
                pack_cap = ob[2]
                max_s = ob[3]
                if max_s is not None and len(ob[5]) >= max_s:
                    continue
                if ob[4] >= pack_cap:
                    continue
                rem = pack_cap - (ob[4] + eff)
                if rem >= 0 and rem < best_rem:
                    best_rem = rem
                    best_bi = bi
            if best_bi >= 0:
                open_bins[best_bi][4] += eff
                open_bins[best_bi][5].append((s_idx, s_len))
            else:
                chosen_cp, chosen_cap, chosen_b = tier_entries[-1]
                for t_cp, t_cap, t_b in tier_entries:
                    if eff <= t_cap:
                        chosen_cp, chosen_cap, chosen_b = t_cp, t_cap, t_b
                        break
                eff_pack_cap = min(chosen_cap, _pack_max_tokens) if _pack_max_tokens > 0 else chosen_cap
                open_bins.append(
                    [chosen_b.name, chosen_cp, eff_pack_cap, chosen_b.max_samples_per_bin, eff, [(s_idx, s_len)]]
                )

        bins_by_name: dict[str, list[list[tuple[int, int]]]] = {b.name: [] for b in config.buckets}
        for ob in open_bins:
            bins_by_name[ob[0]].append(ob[5])
        # Sort each bucket's bins descending by total length for contiguous wave grouping
        for b_name in bins_by_name:
            bins_by_name[b_name].sort(key=lambda grp: (-sum(x[1] for x in grp), grp[0][0]))

        # Cascade tail-wave promotion across ascending CP tiers when dp_world == 1
        if promote_on and dp_world == 1:
            asc_buckets = sorted(config.buckets, key=lambda b: config.effective_cp_size(b))
            for idx_ab, b in enumerate(asc_buckets):
                cp_b = config.effective_cp_size(b)
                sub_dp_b = base_cp_size // cp_b
                blist = bins_by_name[b.name]
                if cp_b >= base_cp_size or not blist:
                    continue
                rem = len(blist) % sub_dp_b
                if rem == 0:
                    continue
                tail = blist[len(blist) - rem :]
                # Only promote into a higher-CP tier that fits `rem` within ONE single wave (`h_sub >= rem`)
                # so promotion strictly reduces padding without ever multiplying wave count!
                best_target = None
                best_pad = sub_dp_b - rem
                for hb in asc_buckets[idx_ab + 1 :]:
                    h_cp = config.effective_cp_size(hb)
                    if h_cp <= cp_b or hb.recompute_granularity != b.recompute_granularity:
                        continue
                    h_sub = base_cp_size // h_cp
                    if h_sub < rem:
                        continue
                    pad_h = h_sub - rem
                    if pad_h < best_pad:
                        best_pad = pad_h
                        best_target = hb
                        if pad_h == 0:
                            break
                if best_target is not None:
                    bins_by_name[b.name] = blist[: len(blist) - rem]
                    bins_by_name[best_target.name].extend(tail)
                    bins_by_name[best_target.name].sort(key=lambda grp: (-sum(x[1] for x in grp), grp[0][0]))

        for bucket in config.buckets:
            cp_size = config.effective_cp_size(bucket)
            sub_dp_size = base_cp_size // cp_size
            packed_per_bucket.append((bucket, cp_size, sub_dp_size, bins_by_name[bucket.name]))
    else:
        for bucket in config.buckets:
            cp_size = config.effective_cp_size(bucket)
            sub_dp_size = base_cp_size // cp_size
            budget = config.effective_max_tokens_per_gpu(bucket) * cp_size
            bins = _pack_bucket_ffd(
                bucket_items[bucket.name],
                token_budget=budget,
                pack_samples=bucket.pack_samples,
                max_samples_per_bin=bucket.max_samples_per_bin,
                doc_align=_doc_align,
            )
            # Wave 20-II Tail-Wave Promotion: if a non-packed lower-CP bucket has remainder `rem`
            # dividing `base_cp_size` (e.g., rem=4 -> CP=2, rem=2 -> CP=4, rem=1 -> CP=8 on CP=8),
            # promote the `rem` shortest bins into 1 exact full higher-CP wave (0% tail idle, faster wave!).
            if (
                promote_on
                and dp_world == 1
                and not bucket.pack_samples
                and cp_size < base_cp_size
                and len(bins) > 0
            ):
                rem = len(bins) % sub_dp_size
                if rem > 0 and base_cp_size % rem == 0:
                    promo_cp = base_cp_size // rem
                    if promo_cp > cp_size:
                        # `bins` is already sorted descending by length; pop the `rem` shortest tail bins.
                        tail_bins = bins[len(bins) - rem :]
                        bins = bins[: len(bins) - rem]
                        promo_bucket = SelectiveCPBucket(
                            name=f"{bucket.name}_promo_cp{promo_cp}",
                            max_seq_len=bucket.max_seq_len,
                            target_cp_size=promo_cp,
                            recompute_granularity=bucket.recompute_granularity,
                            recompute_modules=bucket.recompute_modules,
                            pack_samples=False,
                            max_tokens_per_gpu=bucket.max_tokens_per_gpu,
                        )
                        promoted_entries.append((promo_bucket, promo_cp, rem, tail_bins))
            packed_per_bucket.append((bucket, cp_size, sub_dp_size, bins))

    # Merge any promoted tail entries into an existing bucket with matching (cp_size, recompute)
    # when possible (avoiding extra phase splits!), or append as a promoted tier.
    if promoted_entries:
        for promo_bucket, promo_cp, promo_sub_dp, tail_bins in promoted_entries:
            merged_into_existing = False
            for idx_b, (b, b_cp, b_sub_dp, b_bins) in enumerate(packed_per_bucket):
                if b_cp == promo_cp and b.recompute_granularity == promo_bucket.recompute_granularity and not b.pack_samples:
                    packed_per_bucket[idx_b] = (b, b_cp, b_sub_dp, b_bins + tail_bins)
                    merged_into_existing = True
                    break
            if not merged_into_existing:
                packed_per_bucket.append((promo_bucket, promo_cp, promo_sub_dp, tail_bins))

    # Coalesce any distinct config buckets sharing identical (cp_size, recompute_granularity,
    # recompute_modules, pack_samples) before wave slicing so contiguous length-sorted grouping
    # minimizes intra-wave max-min spread across the full tier (zero artificial bucket splits).
    coalesced_packed: list[tuple[SelectiveCPBucket, int, int, list[list[tuple[int, int]]]]] = []
    for entry in packed_per_bucket:
        b, b_cp, b_sub_dp, b_bins = entry
        merged = False
        for idx_c, (cb, cb_cp, cb_sub_dp, cb_bins) in enumerate(coalesced_packed):
            if (
                cb_cp == b_cp
                and cb.recompute_granularity == b.recompute_granularity
                and cb.recompute_modules == b.recompute_modules
                and cb.pack_samples == b.pack_samples
            ):
                coalesced_packed[idx_c] = (cb, cb_cp, cb_sub_dp, cb_bins + b_bins)
                merged = True
                break
        if not merged:
            coalesced_packed.append(entry)
    packed_per_bucket = coalesced_packed

    local_wave_counts: list[int] = []
    for bucket, cp_size, sub_dp_size, bins in packed_per_bucket:
        n_waves = math.ceil(len(bins) / sub_dp_size) if bins else 0
        if not use_unified and n_waves > 0 and wave_mult > 1 and n_waves % wave_mult != 0:
            n_waves = ((n_waves + wave_mult - 1) // wave_mult) * wave_mult
        local_wave_counts.append(n_waves)

    # Under Unified Mixed-CP + VPP>1, Megatron's interleaved schedule runs all mixed-CP waves in
    # ONE pipeline and natively supports final_microbatch_group_size = num_microbatches % wave_mult
    # as long as total num_microbatches >= wave_mult (zero per-bucket dummy wave inflation!).
    if use_unified and wave_mult > 1:
        tot_w = sum(local_wave_counts)
        if 0 < tot_w < wave_mult:
            for idx_b in range(len(local_wave_counts) - 1, -1, -1):
                if local_wave_counts[idx_b] > 0:
                    local_wave_counts[idx_b] += wave_mult - tot_w
                    break

    # Synchronize per-bucket wave counts across DP replicas so every DP rank runs in lockstep.
    if dp_group is not None and dist.is_initialized() and dp_world > 1:
        sync_dev = torch.device(device) if device is not None else torch.device("cpu")
        wave_tensor = torch.tensor(local_wave_counts, dtype=torch.int64, device=sync_dev)
        dist.all_reduce(wave_tensor, op=dist.ReduceOp.MAX, group=dp_group)
        synced_wave_counts = [int(v) for v in wave_tensor.tolist()]
    else:
        synced_wave_counts = local_wave_counts

    wave_mode = get_wave_order_mode()

    waves: list[SelectiveCPWave] = []
    local_microbatches: list[SelectiveCPMicrobatch] = []
    bucket_sample_counts: dict[str, int] = {}
    bucket_wave_counts: dict[str, int] = {}

    wave_cursor = 0
    for (bucket, cp_size, sub_dp_size, bins), n_waves in zip(
        packed_per_bucket, synced_wave_counts, strict=True
    ):
        bucket_sample_counts[bucket.name] = sum(len(cell) for cell in bins)
        bucket_wave_counts[bucket.name] = n_waves
        if n_waves == 0:
            continue

        grid = _assign_bins_to_lanes_lpt(
            bins,
            num_lanes=sub_dp_size,
            num_waves=n_waves,
            wave_order_mode=(wave_mode if not use_unified else "none"),
        )
        my_lane = base_cp_rank // cp_size

        for row in grid:
            lane_mbs: list[SelectiveCPMicrobatch] = []
            for lane_idx, cell in enumerate(row):
                if cell is None:
                    mb = SelectiveCPMicrobatch(
                        wave_index=wave_cursor,
                        bucket_name=bucket.name,
                        cp_size=cp_size,
                        sub_dp_size=sub_dp_size,
                        sub_dp_rank=lane_idx,
                        recompute_granularity=bucket.recompute_granularity,
                        recompute_modules=bucket.recompute_modules,
                        sample_indices=(),
                        sample_lengths=(),
                        packed_tokens=0,
                        is_padding=True,
                    )
                else:
                    s_indices = tuple(idx for idx, _ in cell)
                    s_lengths = tuple(length for _, length in cell)
                    mb = SelectiveCPMicrobatch(
                        wave_index=wave_cursor,
                        bucket_name=bucket.name,
                        cp_size=cp_size,
                        sub_dp_size=sub_dp_size,
                        sub_dp_rank=lane_idx,
                        recompute_granularity=bucket.recompute_granularity,
                        recompute_modules=bucket.recompute_modules,
                        sample_indices=s_indices,
                        sample_lengths=s_lengths,
                        packed_tokens=sum(s_lengths),
                        is_padding=False,
                    )
                lane_mbs.append(mb)
            wave = SelectiveCPWave(
                wave_index=wave_cursor,
                bucket_name=bucket.name,
                cp_size=cp_size,
                sub_dp_size=sub_dp_size,
                recompute_granularity=bucket.recompute_granularity,
                recompute_modules=bucket.recompute_modules,
                lane_microbatches=tuple(lane_mbs),
            )
            waves.append(wave)
            local_microbatches.append(lane_mbs[my_lane])
            wave_cursor += 1

    # Wave 20-II / Wave 30 Global Wave Ordering across ALL mixed-CP waves (`pyramid` or `anti_cluster`)
    if use_unified and wave_mode != "none" and len(waves) > 2:
        paired = list(zip(waves, local_microbatches, strict=True))

        def _wave_slocal_cost(pair: tuple[SelectiveCPWave, SelectiveCPMicrobatch]) -> float:
            w = pair[0]
            max_tok = max((mb.packed_tokens for mb in w.lane_microbatches if not mb.is_padding), default=0)
            return float(max_tok) / float(max(w.cp_size, 1))

        paired = reorder_waves(paired, key=_wave_slocal_cost, mode=wave_mode)
        reindexed_waves: list[SelectiveCPWave] = []
        reindexed_local: list[SelectiveCPMicrobatch] = []
        for new_idx, (w, lmb) in enumerate(paired):
            new_lanes = tuple(
                SelectiveCPMicrobatch(
                    wave_index=new_idx,
                    bucket_name=mb.bucket_name,
                    cp_size=mb.cp_size,
                    sub_dp_size=mb.sub_dp_size,
                    sub_dp_rank=mb.sub_dp_rank,
                    recompute_granularity=mb.recompute_granularity,
                    recompute_modules=mb.recompute_modules,
                    sample_indices=mb.sample_indices,
                    sample_lengths=mb.sample_lengths,
                    packed_tokens=mb.packed_tokens,
                    is_padding=mb.is_padding,
                )
                for mb in w.lane_microbatches
            )
            reindexed_waves.append(
                SelectiveCPWave(
                    wave_index=new_idx,
                    bucket_name=w.bucket_name,
                    cp_size=w.cp_size,
                    sub_dp_size=w.sub_dp_size,
                    recompute_granularity=w.recompute_granularity,
                    recompute_modules=w.recompute_modules,
                    lane_microbatches=new_lanes,
                )
            )
            reindexed_local.append(new_lanes[lmb.sub_dp_rank])
        waves = reindexed_waves
        local_microbatches = reindexed_local

    sched = SelectiveCPSchedule(
        base_cp_size=base_cp_size,
        base_cp_rank=base_cp_rank,
        num_samples=len(total_lengths),
        waves=tuple(waves),
        local_microbatches=tuple(local_microbatches),
        bucket_sample_counts=bucket_sample_counts,
        bucket_wave_counts=bucket_wave_counts,
    )
    if base_cp_rank == 0 and waves:
        _s = sched.summary()
        logger.info(
            "[SelectiveCP] samples=%d waves=%d (%.2fx) | intra_wave_len_imbalance_ratio=%.4f "
            "wave_max_to_actual=%.4f max_spread=%d | per_cp=%s",
            _s["num_samples"],
            _s["num_waves"],
            _s["wave_reduction_ratio"],
            _s["intra_wave_len_imbalance_ratio"],
            _s["wave_max_to_actual_ratio"],
            _s["intra_wave_max_spread_tokens"],
            _s["per_cp_imbalance"],
        )
    return sched


# ---------------------------------------------------------------------------
# Explicit-CP Slicing & Exact Loss / Gradient Scaling Equivalence
# ---------------------------------------------------------------------------


def get_sub_cp_logits_and_tokens_offset(
    total_length: int,
    response_length: int,
    *,
    cp_size: int,
    cp_rank: int,
    qkv_format: str = "thd",
    max_seq_len: int | None = None,
) -> tuple[int, tuple[tuple[int, int], tuple[int, int]], tuple[tuple[int, int], tuple[int, int]], tuple[tuple[int, int], tuple[int, int]]]:
    """Explicit-CP zigzag chunk/logit/token offsets (mirrors ``context_parallel.py`` without global state)."""
    if cp_size <= 1:
        raise ValueError(f"zigzag offsets require cp_size > 1, got {cp_size}")
    prompt_length = total_length - response_length
    if qkv_format == "thd":
        chunk_size = (total_length + 2 * cp_size - 1) // (2 * cp_size)
    else:
        if max_seq_len is None:
            raise ValueError("max_seq_len must be provided for qkv_format='bshd'")
        chunk_size = (max_seq_len + 2 * cp_size - 1) // (2 * cp_size)

    chunk_0 = (cp_rank * chunk_size, (cp_rank + 1) * chunk_size)
    chunk_1 = ((2 * cp_size - cp_rank - 1) * chunk_size, (2 * cp_size - cp_rank) * chunk_size)

    logits_0 = (max(chunk_0[0], prompt_length - 1), min(chunk_0[1], total_length - 1))
    logits_1 = (max(chunk_1[0], prompt_length - 1), min(chunk_1[1], total_length - 1))

    if logits_0[0] < logits_0[1]:
        token_0 = (logits_0[0] + 1, logits_0[1] + 1)
    else:
        logits_0 = (0, 0)
        token_0 = (0, 0)

    if logits_1[0] < logits_1[1]:
        token_1 = (logits_1[0] + 1, logits_1[1] + 1)
    else:
        logits_1 = (0, 0)
        token_1 = (0, 0)

    return chunk_size, (chunk_0, chunk_1), (logits_0, logits_1), (token_0, token_1)


def slice_sequence_for_sub_cp(
    tensor: torch.Tensor,
    *,
    cp_size: int,
    cp_rank: int,
    qkv_format: str = "thd",
    allgather_cp: bool = True,
    pad_value: int | float = 0,
    max_seq_len: int | None = None,
    pad_multiple: int = 1,
) -> torch.Tensor:
    """Slice a 1D (or ``[T, ...]``) sequence tensor for explicit ``(cp_size, cp_rank)``."""
    seq_len = tensor.size(0)

    def _pad(x: torch.Tensor, pad_len: int) -> torch.Tensor:
        if pad_len <= 0:
            return x
        pad_tuple = (0, 0) * (x.dim() - 1) + (0, pad_len)
        return F.pad(x, pad_tuple, value=pad_value)

    if cp_size == 1:
        if qkv_format == "bshd" and max_seq_len is not None:
            return _pad(tensor, max_seq_len - seq_len)
        if pad_multiple > 1:
            rem = seq_len % pad_multiple
            if rem != 0:
                return _pad(tensor, pad_multiple - rem)
        return tensor

    if allgather_cp:
        if qkv_format == "bshd":
            if max_seq_len is None:
                raise ValueError("max_seq_len must be provided for bshd allgather_cp")
            if max_seq_len % cp_size != 0:
                raise ValueError(f"max_seq_len ({max_seq_len}) must be divisible by cp_size ({cp_size})")
            padded = _pad(tensor, max_seq_len - seq_len)
            local_len = max_seq_len // cp_size
            return padded[cp_rank * local_len : (cp_rank + 1) * local_len]
        global_mult = cp_size * max(pad_multiple, 1)
        pad_len = (global_mult - seq_len % global_mult) % global_mult
        padded = _pad(tensor, pad_len)
        return padded.chunk(cp_size, dim=0)[cp_rank]

    # Zigzag ring-attention CP
    base_len = seq_len if qkv_format == "thd" else max_seq_len
    if base_len is None:
        raise ValueError("max_seq_len must be provided for bshd zigzag CP")
    chunk_size = (base_len + 2 * cp_size - 1) // (2 * cp_size)
    padded = _pad(tensor, 2 * cp_size * chunk_size - seq_len)
    s0, e0 = chunk_size * cp_rank, chunk_size * (cp_rank + 1)
    s1, e1 = chunk_size * (2 * cp_size - cp_rank - 1), chunk_size * (2 * cp_size - cp_rank)
    return torch.cat([padded[s0:e0], padded[s1:e1]], dim=0)


def slice_response_mask_for_sub_cp(
    total_length: int,
    response_length: int,
    loss_mask: torch.Tensor,
    *,
    cp_size: int,
    cp_rank: int,
    qkv_format: str = "thd",
    allgather_cp: bool = True,
    max_seq_len: int | None = None,
    seq_start: int = 0,
    piece_rows: int | None = None,
) -> torch.Tensor:
    """Slice a per-sample response ``loss_mask`` into the rows scored by ``(cp_size, cp_rank)``."""
    if cp_size == 1:
        return loss_mask

    prompt_length = total_length - response_length
    if allgather_cp:
        if piece_rows is None:
            if qkv_format == "bshd":
                if max_seq_len is None or max_seq_len % cp_size != 0:
                    raise ValueError(f"bshd allgather_cp requires max_seq_len divisible by cp_size={cp_size}")
                piece_rows = max_seq_len // cp_size
            else:
                if total_length % cp_size != 0:
                    raise ValueError(
                        "thd allgather_cp requires explicit piece_rows when total_length is not divisible by cp_size"
                    )
                piece_rows = total_length // cp_size

        global_start = cp_rank * piece_rows
        global_end = global_start + piece_rows
        sample_origin = 0 if qkv_format == "bshd" else seq_start
        logit_start = sample_origin + prompt_length - 1
        logit_end = sample_origin + total_length - 1
        s = max(logit_start, global_start)
        e = min(logit_end, global_end)
        if e <= s:
            return loss_mask[0:0]
        return loss_mask[s - logit_start : e - logit_start]

    # Zigzag ring-attention CP
    _, _, _, tokens_offset = get_sub_cp_logits_and_tokens_offset(
        total_length,
        response_length,
        cp_size=cp_size,
        cp_rank=cp_rank,
        qkv_format=qkv_format,
        max_seq_len=max_seq_len,
    )
    mask_0 = loss_mask[tokens_offset[0][0] - prompt_length : tokens_offset[0][1] - prompt_length]
    mask_1 = loss_mask[tokens_offset[1][0] - prompt_length : tokens_offset[1][1] - prompt_length]
    return torch.cat([mask_0, mask_1], dim=0)


def count_local_supervised_tokens(local_loss_masks: Sequence[torch.Tensor]) -> torch.Tensor:
    """Exact supervised token count owned by THIS rank for the current microbatch."""
    if not local_loss_masks:
        return torch.tensor(0, dtype=torch.int64)
    total = local_loss_masks[0].new_zeros((), dtype=torch.int64)
    for m in local_loss_masks:
        total = total + m.to(dtype=torch.int64).sum()
    return total


@dataclass(frozen=True)
class SelectiveCPLossResult:
    """Scaled loss and token normalizer guaranteeing exact gradients across mixed CP sizes."""

    scaled_loss: torch.Tensor
    reported_num_tokens: torch.Tensor
    loss_scale: float


def compute_selective_cp_loss_and_normalizer(
    local_loss: torch.Tensor,
    *,
    active_cp_size: int,
    base_cp_size: int,
    dp_size: int,
    local_num_tokens: torch.Tensor | int,
    full_microbatch_num_tokens: torch.Tensor | int | None = None,
    num_microbatches: int = 1,
    global_batch_size: int = 1,
    calculate_per_token_loss: bool = True,
    apply_megatron_loss_scaling: bool = True,
    num_step_tokens: torch.Tensor | int | None = None,
    is_padding: bool = False,
    scaling_mode: LossScalingMode = "local_tokens",
    grad_anchor: torch.Tensor | None = None,
) -> SelectiveCPLossResult:
    """Rescale a microbatch loss and token count for exact equivalence across mixed CP sizes.

    Mathematical invariance across mixed ``active_cp_size`` (``c_m | base_cp_size``):
      A sample ``s`` in a microbatch with active CP size ``c_m`` is partitioned
      disjointly across exactly ``c_m`` ranks (while the remaining
      ``base_cp_size - c_m`` ranks process independent samples in parallel sub-DP
      lanes). Summing unscaled local per-token losses over those ``c_m`` ranks
      reconstructs **1x** of sample ``s``'s true loss, regardless of ``c_m``.

    - ``calculate_per_token_loss=True`` + ``apply_megatron_loss_scaling=True``:
      Megatron DDP sums gradients across ``dp_cp`` (``gradient_scaling_factor=1.0``)
      and ``finalize_model_grads`` sums ``reported_num_tokens`` across ``dp_cp``
      and divides all gradients by that sum.
      * ``scaling_mode="local_tokens"`` (recommended): ``scaled_loss = local_loss``
        (scale ``1.0``), ``reported_num_tokens = local_num_tokens``. Summing
        ``local_num_tokens`` over ``dp_cp`` equals the exact global supervised
        token count ``N_total``; no bf16 pre-scaling amplification.
      * ``scaling_mode="megatron_legacy"``: ``scaled_loss = local_loss * base_cp_size``,
        ``reported_num_tokens = full_microbatch_num_tokens * (base_cp_size // active_cp_size)``.
        Matches legacy ``objective.py`` when ``active_cp_size == base_cp_size``
        and generalizes exactly to any divisor ``active_cp_size | base_cp_size``.
    - ``calculate_per_token_loss=True`` + ``apply_megatron_loss_scaling=False``:
      For backends averaging gradients over ``dp_cp`` (size ``dp_size * base_cp_size``),
      multiplies by ``(dp_size * base_cp_size) / num_step_tokens``.
    - ``calculate_per_token_loss=False`` (per-sample mean loss):
      ``local_loss`` must already divide each sample's local token sum by that
      sample's **full** supervised token count ``max(N_s, 1)``. Scaling by
      ``num_microbatches / global_batch_size * (dp_size * base_cp_size)`` (for
      Megatron) or ``1 / global_batch_size * (dp_size * base_cp_size)`` (for
      average-in-collective DDP) is exact for every ``active_cp_size``.
    - ``is_padding=True``: returns ``0.0 * grad_anchor`` (keeps autograd graph
      alive without contributing any gradient) and ``0`` reported tokens.
    """
    if base_cp_size % active_cp_size != 0:
        raise ValueError(f"active_cp_size={active_cp_size} must divide base_cp_size={base_cp_size}")

    device = local_loss.device
    dp_cp_size = dp_size * base_cp_size

    if is_padding:
        zero_loss = local_loss * 0.0
        if grad_anchor is not None:
            zero_loss = zero_loss + 0.0 * grad_anchor.sum(dtype=torch.float32)
        return SelectiveCPLossResult(
            scaled_loss=zero_loss,
            reported_num_tokens=torch.zeros((), dtype=torch.int64, device=device),
            loss_scale=0.0,
        )

    def _as_scalar_tensor(val: torch.Tensor | int) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val.to(device=device, dtype=torch.int64).reshape(())
        return torch.tensor(int(val), dtype=torch.int64, device=device)

    local_tok_t = _as_scalar_tensor(local_num_tokens)

    if calculate_per_token_loss:
        if apply_megatron_loss_scaling:
            if scaling_mode == "local_tokens":
                scaled = local_loss
                if grad_anchor is not None and active_cp_size > 1:
                    scaled = scaled + 0.0 * grad_anchor.sum(dtype=torch.float32)
                return SelectiveCPLossResult(
                    scaled_loss=scaled,
                    reported_num_tokens=local_tok_t,
                    loss_scale=1.0,
                )
            if scaling_mode == "megatron_legacy":
                if full_microbatch_num_tokens is None:
                    raise ValueError("megatron_legacy scaling requires full_microbatch_num_tokens")
                sub_dp_size = base_cp_size // active_cp_size
                full_tok_t = _as_scalar_tensor(full_microbatch_num_tokens)
                scaled = local_loss * float(base_cp_size)
                if grad_anchor is not None and active_cp_size > 1:
                    scaled = scaled + 0.0 * grad_anchor.sum(dtype=torch.float32)
                return SelectiveCPLossResult(
                    scaled_loss=scaled,
                    reported_num_tokens=full_tok_t * sub_dp_size,
                    loss_scale=float(base_cp_size),
                )
            raise ValueError(f"Unsupported scaling_mode: {scaling_mode!r}")

        if num_step_tokens is None:
            raise ValueError("apply_megatron_loss_scaling=False with per-token loss requires num_step_tokens")
        step_tok_t = _as_scalar_tensor(num_step_tokens).to(dtype=torch.float32).clamp_min(1.0)
        scale_val = float(dp_cp_size)
        scaled = local_loss * (scale_val / step_tok_t)
        if grad_anchor is not None and active_cp_size > 1:
            scaled = scaled + 0.0 * grad_anchor.sum(dtype=torch.float32)
        return SelectiveCPLossResult(
            scaled_loss=scaled,
            reported_num_tokens=local_tok_t,
            loss_scale=scale_val / float(step_tok_t.item()),
        )

    # Per-sample mean loss
    denom = max(int(global_batch_size), 1)
    if apply_megatron_loss_scaling:
        scale_val = float(num_microbatches) / float(denom) * float(dp_cp_size)
    else:
        scale_val = 1.0 / float(denom) * float(dp_cp_size)
    scaled = local_loss * scale_val
    if grad_anchor is not None and active_cp_size > 1:
        scaled = scaled + 0.0 * grad_anchor.sum(dtype=torch.float32)
    return SelectiveCPLossResult(
        scaled_loss=scaled,
        reported_num_tokens=torch.ones((), dtype=torch.int64, device=device),
        loss_scale=scale_val,
    )


# ---------------------------------------------------------------------------
# Dynamic Recompute & Sub-CP Model Context Managers
# ---------------------------------------------------------------------------


def _iter_model_chunks(model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module]) -> list[torch.nn.Module]:
    if isinstance(model_or_chunks, torch.nn.Module):
        return [model_or_chunks]
    return list(model_or_chunks)


def _collect_configs(chunks: Sequence[torch.nn.Module]) -> list[Any]:
    seen: set[int] = set()
    configs: list[Any] = []
    for chunk in chunks:
        for mod in chunk.modules():
            cfg = getattr(mod, "config", None)
            if cfg is not None and id(cfg) not in seen:
                seen.add(id(cfg))
                configs.append(cfg)
    return configs


@contextmanager
def dynamic_recompute_context(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    granularity: RecomputePolicy,
    recompute_modules: Sequence[str] | None = None,
    *,
    pp_size: int = 1,
) -> Iterator[None]:
    """Temporarily switch Megatron / DSv4.1 recompute granularity for a microbatch or wave.

    Updates both ``config.recompute_granularity`` / ``config.recompute_modules``
    (read dynamically by ``TransformerBlock.forward``) and cached per-layer
    flags (``recompute_input_layernorm``, ``recompute_mlp``,
    ``recompute_pre_mlp_layernorm``, ``recompute_core_attn``) plus DSv4.1
    ``v41_carry_state`` / ``v41_dedup_carry`` when ``pp_size == 1``, restoring
    all original attributes unconditionally on exit.
    """
    if granularity not in ("none", "selective", "full"):
        raise ValueError(f"Unsupported recompute granularity: {granularity!r}")

    chunks = _iter_model_chunks(model_or_chunks)
    configs = _collect_configs(chunks)
    saved_attrs: list[tuple[Any, str, Any]] = []

    def _set_attr(obj: Any, attr: str, value: Any) -> None:
        if hasattr(obj, attr):
            saved_attrs.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, value)

    eff_granularity: str | None = None if granularity == "none" else granularity
    eff_modules = list(recompute_modules) if recompute_modules is not None else list(DEFAULT_SELECTIVE_RECOMPUTE_MODULES)
    mod_set = set(eff_modules) if granularity == "selective" else set()

    try:
        for cfg in configs:
            _set_attr(cfg, "recompute_granularity", eff_granularity)
            if granularity == "selective":
                _set_attr(cfg, "recompute_modules", eff_modules)
            if pp_size == 1:
                if hasattr(cfg, "v41_carry_state"):
                    _set_attr(cfg, "v41_carry_state", granularity == "full")
                if hasattr(cfg, "v41_dedup_carry"):
                    orig_dedup = getattr(cfg, "v41_dedup_carry")
                    _set_attr(cfg, "v41_dedup_carry", bool(orig_dedup) and granularity == "full")

        for chunk in chunks:
            for mod in chunk.modules():
                if hasattr(mod, "recompute_input_layernorm"):
                    _set_attr(mod, "recompute_input_layernorm", "layernorm" in mod_set)
                if hasattr(mod, "recompute_pre_mlp_layernorm"):
                    _set_attr(mod, "recompute_pre_mlp_layernorm", "layernorm" in mod_set)
                if hasattr(mod, "recompute_mlp"):
                    _set_attr(mod, "recompute_mlp", "mlp" in mod_set)
                if hasattr(mod, "recompute_core_attn"):
                    _set_attr(mod, "recompute_core_attn", "core_attn" in mod_set)
        yield
    finally:
        for obj, attr, prev in reversed(saved_attrs):
            setattr(obj, attr, prev)


@contextmanager
def sub_cp_model_context(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    handle: SubCPHandle,
) -> Iterator[None]:
    """Temporarily bind model submodules' explicit ``cp_group`` / ``cp_size`` to ``handle``.

    Compatible with DSv4.1 attention, indexer, engram, and Megatron modules that
    store explicit ``cp_group`` / ``cp_size`` or ``pg_collection.cp`` attributes
    (never mutates or reads global ``parallel_state``).
    """
    chunks = _iter_model_chunks(model_or_chunks)
    saved_attrs: list[tuple[Any, str, Any]] = []
    seen_pg_collections: set[int] = set()

    def _set_attr(obj: Any, attr: str, value: Any) -> None:
        saved_attrs.append((obj, attr, getattr(obj, attr)))
        setattr(obj, attr, value)

    try:
        for chunk in chunks:
            for mod in chunk.modules():
                if hasattr(mod, "cp_group"):
                    _set_attr(mod, "cp_group", handle.cp_group)
                if hasattr(mod, "cp_size"):
                    _set_attr(mod, "cp_size", handle.cp_size)
                pg_col = getattr(mod, "pg_collection", None)
                if pg_col is not None and id(pg_col) not in seen_pg_collections and hasattr(pg_col, "cp"):
                    seen_pg_collections.add(id(pg_col))
                    _set_attr(pg_col, "cp", handle.cp_group)
        yield
    finally:
        for obj, attr, prev in reversed(saved_attrs):
            setattr(obj, attr, prev)


@contextmanager
def selective_cp_microbatch_context(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    microbatch: SelectiveCPMicrobatch,
    hierarchy: SubCPGroupHierarchy,
    *,
    pp_size: int = 1,
) -> Iterator[SubCPHandle]:
    """Combined context manager activating both sub-CP handle and recompute policy."""
    handle = hierarchy.get(microbatch.cp_size)
    with ExitStack() as stack:
        stack.enter_context(sub_cp_model_context(model_or_chunks, handle))
        stack.enter_context(
            dynamic_recompute_context(
                model_or_chunks,
                microbatch.recompute_granularity,
                microbatch.recompute_modules,
                pp_size=pp_size,
            )
        )
        yield handle


def _cleanup_phase_caches(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    *,
    force_pool_flush: bool = False,
) -> None:
    """Release transient cross-phase caches (all_gather_cp LRU, V41Runtime/Engram FIFO, ZB1P store).

    Under Wave 20-C (`MILES_DSV41_SELECTIVE_CP_ZERO_FLUSH=1`), preserves `pow2` pinned host
    offload buffers and CUDA VMM allocator pools across phases unless Host RSS exceeds
    `MILES_DSV41_HOST_RAM_FLUSH_GIB` (or `force_pool_flush=True`).
    """
    try:
        from miles_plugins.models.deepseek_v4.ops.cp_utils import all_gather_cp

        if hasattr(all_gather_cp, "cache_clear"):
            all_gather_cp.cache_clear()
    except Exception:
        pass
    try:
        from miles.backends.megatron_utils.v41_vpp_zb import get_weight_grad_store

        get_weight_grad_store().flush()
    except Exception:
        pass
    for cfg in _collect_configs(_iter_model_chunks(model_or_chunks)):
        rt = getattr(cfg, "v41_runtime", None)
        if rt is not None and hasattr(rt, "reset"):
            rt.reset(clear_engram=True)

    from miles.backends.training_utils.data.varlen_wave20 import should_flush_pools_between_phases

    if force_pool_flush or should_flush_pools_between_phases():
        try:
            from miles.kernels.moe.deepgemm_grouped_mlp_sm90 import release_pp_offload_free_pool

            release_pp_offload_free_pool()
        except Exception:
            pass
        if torch.cuda.is_available():
            from miles.utils.memory_utils import maybe_empty_cuda_cache

            maybe_empty_cuda_cache(sync_on_clear=False)


@contextmanager
def selective_cp_phase_context(
    model_or_chunks: torch.nn.Module | Iterable[torch.nn.Module],
    phase: SelectiveCPPhase,
    hierarchy: SubCPGroupHierarchy,
    *,
    parallel_state: Any | None = None,
    pp_size: int = 1,
) -> Iterator[SubCPHandle]:
    """Activate sub-CP handle, recompute policy, and Miles ``parallel_state.cp`` for one phase.

    Caller passes Miles' ``parallel_state`` explicitly (zero global Megatron
    ``parallel_state.get_*_group()`` lookups). On exit, restores every attribute
    and clears phase-scoped transient caches (``all_gather_cp`` LRU, ``V41Runtime``
    / Engram FIFOs, ZB1P ``WeightGradStore``) so no stale state leaks across phases.
    """
    handle = hierarchy.get(phase.cp_size)
    orig_ps_cp = None
    swapped_ps = False
    try:
        if parallel_state is not None and hasattr(parallel_state, "cp"):
            orig_ps_cp = parallel_state.cp
            cp_cls = type(orig_ps_cp)
            parallel_state.cp = cp_cls(group=handle.cp_group, rank=handle.cp_rank, size=handle.cp_size)
            swapped_ps = True
        with ExitStack() as stack:
            stack.enter_context(sub_cp_model_context(model_or_chunks, handle))
            stack.enter_context(
                dynamic_recompute_context(
                    model_or_chunks,
                    phase.recompute_granularity,
                    phase.recompute_modules,
                    pp_size=pp_size,
                )
            )
            yield handle
    finally:
        _cleanup_phase_caches(model_or_chunks)
        if swapped_ps and parallel_state is not None:
            parallel_state.cp = orig_ps_cp
