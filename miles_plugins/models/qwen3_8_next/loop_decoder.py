"""Qwen3.8-125B 8+32+8 Loop Transformer decoder controller, adapter, and contracts.

Implements the single canonical contract shared across training (miles), HF export,
and inference (SGLang):
  - Reference forward math (stream-major flat ``4 x 2560 = 10,240``, FP32 gate with
    AMP/TF32 disabled, single BF16 boundary cast, strict zero-init linear exit bridge).
  - Exact parameter key schema (``decoder.loop_adapter.*`` <-> ``model.language_model.loop_adapter.*``).
  - Canonical ``text_config.loop_config`` JSON serialization and external SHA-256 digest.
  - Fail-closed startup validation (PP=1, VPP in {None, 1}, CP=1, 0-based PLE == [1],
    NO-F8 ``not overlap_grad_reduce``, routing replay off, ``MILES_QSA_INDEXER_RECOMPUTE_CACHE``
    absent from ``os.environ``, ``MILES_LOOP_RECOMPUTE_MODE == "fixed_segment"``).
  - Per-microbatch immutable ``MicrobatchLoopPlan`` and two-level ``fixed_segment``
    hierarchical activation recomputation (outer ``use_reentrant=False, preserve_rng_state=True,
    early_stop=False`` + Megatron TP RNG tracker preservation, inner per-layer deterministic
    checkpointing).
  - Optimizer parameter grouping (2D projection + 1D gate/bridge groups with ``wd_mult=0.0``)
    and independent linear ramp ``min(k / loop_warmup_steps, 1.0)`` while keeping backbone
    warmup unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import threading
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global contract constants
# ---------------------------------------------------------------------------

LOOP_SCHEMA_VERSION = "q38_loop_v1"
LOOP_KEY_SCHEMA = "loop_adapter_v1"
LOOP_DCP_PREFIX = "decoder.loop_adapter."
LOOP_HF_PREFIX = "model.language_model.loop_adapter."
LOOP_MODULE_ATTR = "loop_adapter"

LOOP_CANONICAL_DIGEST_T2 = "43ad4cb54de404628b493f54ff250fa3baa1b2a8e672b03c0f1f2a972870eb14"
LOOP_CANONICAL_DIGEST_T3 = "3dead02002be9de0666262da8fdec6fe04d3b2fa080d1772e57e483096ced878"

FORBIDDEN_INDEXER_CACHE_ENV = "MILES_QSA_INDEXER_RECOMPUTE_CACHE"
RECOMPUTE_MODE_ENV = "MILES_LOOP_RECOMPUTE_MODE"
ALLOWED_RECOMPUTE_MODES = ("fixed_segment",)

_SHARED_ADAPTER_SUFFIXES = (
    "anchor_norm_weight",
    "delta_norm_weight",
    "proj_down.weight",
    "proj_up.weight",
)
_PER_VISIT_ADAPTER_PREFIXES = (
    "entry_bias",
    "step_embed",
    "exit_gamma",
)

_CANONICAL_REQUIRED_KEYS = frozenset(
    {
        "schema_version",
        "model_type",
        "num_physical_layers",
        "prelude_layers",
        "core_layers",
        "coda_layers",
        "order",
        "visit_base",
        "first_visit_bypass",
        "default_loop_steps",
        "max_trained_loop_steps",
        "streams",
        "stream_width",
        "layout",
        "gate_type",
        "rank",
        "share_mlp",
        "norm",
        "epsilon",
        "param_dtype",
        "compute",
        "bridge",
        "router_mode",
        "kv_policy",
        "indexer_policy",
        "gdn_policy",
        "readout",
        "mtp",
        "key_schema",
    }
)

_DTYPE_NAME_TO_TORCH = {
    "bf16": torch.bfloat16,
    "BF16": torch.bfloat16,
    "fp32": torch.float32,
    "F32": torch.float32,
    "fp16": torch.float16,
    "F16": torch.float16,
}

_DTYPE_NAME_TO_SAFETENSORS = {
    "bf16": "BF16",
    "BF16": "BF16",
    "fp32": "F32",
    "F32": "F32",
    "fp16": "F16",
    "F16": "F16",
}

_CHECKPOINT_SUPPORTS_EARLY_STOP = "early_stop" in inspect.signature(torch.utils.checkpoint.checkpoint).parameters


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Thread-local runtime loop context (_LOOP_CTX)
# ---------------------------------------------------------------------------


class _LoopContextState(threading.local):
    """Thread-local state tracking active loop execution, visit index, and recompute phase."""

    @property
    def active(self) -> bool:
        return bool(getattr(self, "_active", False))

    @active.setter
    def active(self, value: bool) -> None:
        self._active = bool(value)

    @property
    def in_recompute(self) -> bool:
        return bool(getattr(self, "_in_recompute", False))

    @in_recompute.setter
    def in_recompute(self, value: bool) -> None:
        self._in_recompute = bool(value)

    @property
    def visit(self) -> int:
        return int(getattr(self, "_visit", 0))

    @visit.setter
    def visit(self, value: int) -> None:
        self._visit = int(value)

    @property
    def segment(self) -> str | None:
        return getattr(self, "_segment", None)

    @segment.setter
    def segment(self, value: str | None) -> None:
        self._segment = value

    @property
    def plan(self) -> "MicrobatchLoopPlan | None":
        return getattr(self, "_plan", None)

    @plan.setter
    def plan(self, value: "MicrobatchLoopPlan | None") -> None:
        self._plan = value

    def snapshot(self) -> tuple[bool, bool, int, str | None, "MicrobatchLoopPlan | None"]:
        return (self.active, self.in_recompute, self.visit, self.segment, self.plan)

    def restore(self, snap: tuple[bool, bool, int, str | None, "MicrobatchLoopPlan | None"]) -> None:
        self.active, self.in_recompute, self.visit, self.segment, self.plan = snap


_LOOP_CTX = _LoopContextState()


@contextlib.contextmanager
def loop_ctx_scope(
    *,
    active: bool | None = None,
    in_recompute: bool | None = None,
    visit: int | None = None,
    segment: str | None = None,
    plan: "MicrobatchLoopPlan | None" = None,
):
    prev = _LOOP_CTX.snapshot()
    try:
        if active is not None:
            _LOOP_CTX.active = active
        if in_recompute is not None:
            _LOOP_CTX.in_recompute = in_recompute
        if visit is not None:
            _LOOP_CTX.visit = visit
        if segment is not None:
            _LOOP_CTX.segment = segment
        if plan is not None:
            _LOOP_CTX.plan = plan
        yield _LOOP_CTX
    finally:
        _LOOP_CTX.restore(prev)


# ---------------------------------------------------------------------------
# LoopConfig & Canonical Digest / Key Specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopConfig:
    """Validated loop topology & adapter specification."""

    prelude_layers: int = 8
    core_layers: int = 32
    coda_layers: int = 8
    num_iters: int = 2
    max_iters: int = 2
    streams: int = 4
    stream_width: int = 2560
    rank: int = 320
    epsilon: float = 1e-6
    epsilon_str: str = "1e-6"
    model_type: str = "qwen4_exp"
    param_dtype: str = "bf16"
    init_seed: int = 1337

    def __post_init__(self) -> None:
        for field_name in (
            "prelude_layers",
            "core_layers",
            "coda_layers",
            "num_iters",
            "max_iters",
            "streams",
            "stream_width",
            "rank",
            "init_seed",
        ):
            val = getattr(self, field_name)
            if not _is_strict_int(val):
                raise ValueError(f"LoopConfig.{field_name} must be an int, got {val!r}")
        if self.prelude_layers <= 0 or self.core_layers <= 0 or self.coda_layers <= 0:
            raise ValueError(
                f"LoopConfig layer counts must all be > 0, got "
                f"({self.prelude_layers}, {self.core_layers}, {self.coda_layers})"
            )
        if self.num_iters < 1 or self.max_iters < 1 or self.num_iters > self.max_iters:
            raise ValueError(
                f"LoopConfig requires 1 <= num_iters <= max_iters, got "
                f"num_iters={self.num_iters}, max_iters={self.max_iters}"
            )
        if self.streams <= 0 or self.stream_width <= 0 or self.rank <= 0:
            raise ValueError(
                f"LoopConfig requires positive streams/stream_width/rank, got "
                f"({self.streams}, {self.stream_width}, {self.rank})"
            )
        if not (isinstance(self.epsilon, (int, float)) and math.isfinite(self.epsilon) and self.epsilon > 0):
            raise ValueError(f"LoopConfig.epsilon must be finite > 0, got {self.epsilon!r}")
        if self.param_dtype not in _DTYPE_NAME_TO_TORCH:
            raise ValueError(f"Unsupported LoopConfig.param_dtype: {self.param_dtype!r}")

    @property
    def num_physical_layers(self) -> int:
        return self.prelude_layers + self.core_layers + self.coda_layers

    @property
    def wide_dim(self) -> int:
        return self.streams * self.stream_width

    @property
    def prelude_range(self) -> tuple[int, int]:
        return (0, self.prelude_layers)

    @property
    def core_range(self) -> tuple[int, int]:
        return (self.prelude_layers, self.prelude_layers + self.core_layers)

    @property
    def coda_range(self) -> tuple[int, int]:
        return (self.prelude_layers + self.core_layers, self.num_physical_layers)

    @property
    def num_extra_visits(self) -> int:
        return max(0, self.max_iters - 1)

    @property
    def effective_num_layers(self) -> int:
        return self.prelude_layers + self.core_layers * self.num_iters + self.coda_layers

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPE_NAME_TO_TORCH[self.param_dtype]

    @property
    def safetensors_dtype(self) -> str:
        return _DTYPE_NAME_TO_SAFETENSORS[self.param_dtype]

    @property
    def has_adapter(self) -> bool:
        return self.max_iters >= 2

    def to_canonical_dict(self) -> dict[str, Any]:
        return canonical_loop_config_dict(self)

    def digest(self) -> str:
        return compute_loop_config_digest(self)

    @classmethod
    def from_canonical_dict(cls, payload: Mapping[str, Any]) -> "LoopConfig":
        validate_canonical_loop_config_dict(payload)
        p0, p1 = payload["prelude_layers"]
        c0, c1 = payload["core_layers"]
        d0, d1 = payload["coda_layers"]
        return cls(
            prelude_layers=p1 - p0,
            core_layers=c1 - c0,
            coda_layers=d1 - d0,
            num_iters=payload["default_loop_steps"],
            max_iters=payload["max_trained_loop_steps"],
            streams=payload["streams"],
            stream_width=payload["stream_width"],
            rank=payload["rank"],
            epsilon=float(payload["epsilon"]),
            epsilon_str=str(payload["epsilon"]),
            model_type=str(payload["model_type"]),
            param_dtype=str(payload["param_dtype"]),
        )


def canonical_loop_config_dict(
    config: LoopConfig | None = None,
    *,
    default_loop_steps: int | None = None,
    max_trained_loop_steps: int | None = None,
) -> dict[str, Any]:
    """Return the unique canonical ``text_config.loop_config`` dictionary."""
    if config is None:
        steps = 2 if default_loop_steps is None else default_loop_steps
        max_steps = steps if max_trained_loop_steps is None else max_trained_loop_steps
        config = LoopConfig(num_iters=steps, max_iters=max_steps)
    else:
        steps = config.num_iters if default_loop_steps is None else default_loop_steps
        max_steps = config.max_iters if max_trained_loop_steps is None else max_trained_loop_steps
        if not (_is_strict_int(steps) and _is_strict_int(max_steps) and 1 <= steps <= max_steps):
            raise ValueError(f"Invalid loop steps: default={steps!r}, max_trained={max_steps!r}")

    payload = {
        "schema_version": LOOP_SCHEMA_VERSION,
        "model_type": config.model_type,
        "num_physical_layers": config.num_physical_layers,
        "prelude_layers": list(config.prelude_range),
        "core_layers": list(config.core_range),
        "coda_layers": list(config.coda_range),
        "order": "whole_core",
        "visit_base": 0,
        "first_visit_bypass": True,
        "default_loop_steps": steps,
        "max_trained_loop_steps": max_steps,
        "streams": config.streams,
        "stream_width": config.stream_width,
        "layout": "stream_major_flat",
        "gate_type": "anchor_delta_silu_sigmoid_v1",
        "rank": config.rank,
        "share_mlp": True,
        "norm": "per_stream_rms_1plus",
        "epsilon": config.epsilon_str,
        "param_dtype": config.param_dtype,
        "compute": "fp32_gate_bf16_boundary_v1",
        "bridge": "linear_gamma_zero",
        "router_mode": "shared",
        "kv_policy": "K1",
        "indexer_policy": "I2",
        "gdn_policy": "independent",
        "readout": "final_coda",
        "mtp": "final_only",
        "key_schema": LOOP_KEY_SCHEMA,
    }
    validate_canonical_loop_config_dict(payload)
    return payload


def validate_canonical_loop_config_dict(payload: Mapping[str, Any]) -> None:
    """Strictly validate a canonical ``text_config.loop_config`` object; reject non-canonical/unknown fields."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"loop_config must be a mapping, got {type(payload).__name__}")
    keys = set(payload.keys())
    missing = sorted(_CANONICAL_REQUIRED_KEYS - keys)
    extra = sorted(keys - _CANONICAL_REQUIRED_KEYS)
    if missing or extra:
        raise ValueError(f"loop_config key mismatch: missing={missing}, extra={extra}")

    exact_literals = {
        "schema_version": LOOP_SCHEMA_VERSION,
        "model_type": "qwen4_exp",
        "order": "whole_core",
        "visit_base": 0,
        "first_visit_bypass": True,
        "layout": "stream_major_flat",
        "gate_type": "anchor_delta_silu_sigmoid_v1",
        "share_mlp": True,
        "norm": "per_stream_rms_1plus",
        "epsilon": "1e-6",
        "param_dtype": "bf16",
        "compute": "fp32_gate_bf16_boundary_v1",
        "bridge": "linear_gamma_zero",
        "router_mode": "shared",
        "kv_policy": "K1",
        "indexer_policy": "I2",
        "gdn_policy": "independent",
        "readout": "final_coda",
        "mtp": "final_only",
        "key_schema": LOOP_KEY_SCHEMA,
    }
    for k, want in exact_literals.items():
        got = payload[k]
        if type(got) is not type(want) or got != want:
            raise ValueError(f"loop_config.{k} must be {want!r}, got {got!r}")

    for k in (
        "num_physical_layers",
        "default_loop_steps",
        "max_trained_loop_steps",
        "streams",
        "stream_width",
        "rank",
    ):
        if not _is_strict_int(payload[k]) or payload[k] <= 0:
            raise ValueError(f"loop_config.{k} must be a positive int, got {payload[k]!r}")

    if payload["default_loop_steps"] != payload["max_trained_loop_steps"]:
        raise ValueError(
            f"loop_config.default_loop_steps ({payload['default_loop_steps']}) must equal "
            f"max_trained_loop_steps ({payload['max_trained_loop_steps']})"
        )
    if payload["default_loop_steps"] < 2:
        raise ValueError(
            f"loop_config.default_loop_steps must be >= 2 for canonical loop_config, got {payload['default_loop_steps']}"
        )

    for k in ("prelude_layers", "core_layers", "coda_layers"):
        span = payload[k]
        if (
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or not _is_strict_int(span[0])
            or not _is_strict_int(span[1])
            or span[0] < 0
            or span[1] <= span[0]
        ):
            raise ValueError(f"loop_config.{k} must be a valid [start, end) pair, got {span!r}")

    p0, p1 = payload["prelude_layers"]
    c0, c1 = payload["core_layers"]
    d0, d1 = payload["coda_layers"]
    if p0 != 0 or p1 != c0 or c1 != d0 or d1 != payload["num_physical_layers"]:
        raise ValueError(
            f"loop_config layer spans must partition [0, {payload['num_physical_layers']}): "
            f"prelude={[p0, p1]}, core={[c0, c1]}, coda={[d0, d1]}"
        )


def canonical_loop_config_json(
    config_or_dict: LoopConfig | Mapping[str, Any] | None = None,
    *,
    default_loop_steps: int | None = None,
    max_trained_loop_steps: int | None = None,
) -> str:
    """Serialize canonical ``loop_config`` as UTF-8 compact key-sorted JSON with no trailing newline."""
    if isinstance(config_or_dict, Mapping):
        validate_canonical_loop_config_dict(config_or_dict)
        payload = dict(config_or_dict)
    else:
        payload = canonical_loop_config_dict(
            config_or_dict,
            default_loop_steps=default_loop_steps,
            max_trained_loop_steps=max_trained_loop_steps,
        )
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_loop_config_digest(
    config_or_dict: LoopConfig | Mapping[str, Any] | None = None,
    *,
    default_loop_steps: int | None = None,
    max_trained_loop_steps: int | None = None,
) -> str:
    """Compute the external SHA-256 hex digest of the canonical ``loop_config`` JSON."""
    raw = canonical_loop_config_json(
        config_or_dict,
        default_loop_steps=default_loop_steps,
        max_trained_loop_steps=max_trained_loop_steps,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def expected_loop_key_specs(
    max_trained_loop_steps: int,
    prefix: str = LOOP_HF_PREFIX,
    *,
    wide_dim: int = 10240,
    rank: int = 320,
    dtype: str = "BF16",
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Exact mapping ``{full_key: (safetensors_dtype, shape)}`` for all LoopAdapter parameters.

    Returns an empty dict when ``max_trained_loop_steps == 1`` (no adapter parameters exist).
    """
    if not _is_strict_int(max_trained_loop_steps) or max_trained_loop_steps < 1:
        raise ValueError(f"max_trained_loop_steps must be an int >= 1, got {max_trained_loop_steps!r}")
    if not _is_strict_int(wide_dim) or wide_dim <= 0:
        raise ValueError(f"wide_dim must be a positive int, got {wide_dim!r}")
    if not _is_strict_int(rank) or rank <= 0:
        raise ValueError(f"rank must be a positive int, got {rank!r}")
    if dtype not in _DTYPE_NAME_TO_SAFETENSORS:
        raise ValueError(f"Unsupported loop dtype: {dtype!r}")
    st_dtype = _DTYPE_NAME_TO_SAFETENSORS[dtype]

    if ".layers." in prefix:
        raise ValueError(f"Loop adapter key prefix must never contain '.layers.': {prefix!r}")
    p = f"{prefix}." if (prefix and not prefix.endswith(".")) else prefix
    if max_trained_loop_steps == 1:
        return {}

    specs: dict[str, tuple[str, tuple[int, ...]]] = {
        f"{p}anchor_norm_weight": (st_dtype, (wide_dim,)),
        f"{p}delta_norm_weight": (st_dtype, (wide_dim,)),
        f"{p}proj_down.weight": (st_dtype, (rank, 2 * wide_dim)),
        f"{p}proj_up.weight": (st_dtype, (wide_dim, rank)),
    }
    for v in range(1, max_trained_loop_steps):
        specs[f"{p}entry_bias.{v}"] = (st_dtype, (wide_dim,))
        specs[f"{p}step_embed.{v}"] = (st_dtype, (wide_dim,))
        specs[f"{p}exit_gamma.{v}"] = (st_dtype, (wide_dim,))
    return specs


def parse_loop_adapter_suffix(name: str, *, max_trained_loop_steps: int | None = None) -> str:
    """Validate and extract the canonical LoopAdapter suffix from a DCP/mcore/HF parameter name.

    Rejects ``.layers.`` paths, unknown suffixes, biases, visit <= 0, leading zeros, or
    visits >= ``max_trained_loop_steps``.
    """
    if ".layers." in name or name.startswith("layers."):
        raise ValueError(f"Loop adapter key must not live under '.layers.': {name!r}")

    stripped = name
    for pfx in (
        "module.module.decoder.loop_adapter.",
        "module.decoder.loop_adapter.",
        "decoder.loop_adapter.",
        "model.language_model.loop_adapter.",
        "loop_adapter.",
    ):
        if stripped.startswith(pfx):
            suffix = stripped[len(pfx) :]
            break
    else:
        raise ValueError(f"Not a recognized loop_adapter parameter name: {name!r}")

    if suffix in _SHARED_ADAPTER_SUFFIXES:
        return suffix

    head, sep, tail = suffix.partition(".")
    if sep == "." and head in _PER_VISIT_ADAPTER_PREFIXES and tail.isdigit():
        visit = int(tail)
        # Canonical decimal integer without leading zeros and >= 1.
        if str(visit) != tail or visit < 1:
            raise ValueError(f"Invalid visit index in loop_adapter parameter name: {name!r}")
        if max_trained_loop_steps is not None and visit >= max_trained_loop_steps:
            raise ValueError(
                f"Visit index {visit} out of range for max_trained_loop_steps={max_trained_loop_steps}: {name!r}"
            )
        return suffix

    raise ValueError(f"Unsupported loop_adapter parameter suffix: {name!r}")


def map_loop_adapter_mcore_to_hf(name: str, *, max_trained_loop_steps: int | None = None) -> str:
    """Exact whitelist mapping ``decoder.loop_adapter.* -> model.language_model.loop_adapter.*``."""
    suffix = parse_loop_adapter_suffix(name, max_trained_loop_steps=max_trained_loop_steps)
    return f"{LOOP_HF_PREFIX}{suffix}"


def map_loop_adapter_hf_to_mcore(name: str, *, max_trained_loop_steps: int | None = None) -> str:
    """Exact whitelist mapping ``model.language_model.loop_adapter.* -> decoder.loop_adapter.*``."""
    if not name.startswith(LOOP_HF_PREFIX):
        raise ValueError(f"Expected HF prefix {LOOP_HF_PREFIX!r}, got {name!r}")
    suffix = parse_loop_adapter_suffix(name, max_trained_loop_steps=max_trained_loop_steps)
    return f"{LOOP_DCP_PREFIX}{suffix}"


def loop_config_from_args(args, model_config=None) -> LoopConfig | None:
    """Construct a validated ``LoopConfig`` from trainer args, or ``None`` if loop is disabled."""
    prelude = int(getattr(args, "loop_prelude_layers", 0) or 0)
    core = int(getattr(args, "loop_core_layers", 0) or 0)
    coda = int(getattr(args, "loop_coda_layers", 0) or 0)
    num_iters = int(getattr(args, "loop_num_iters", 1) or 1)
    max_iters = int(getattr(args, "loop_max_iters", 1) or 1)

    if prelude == 0 and core == 0 and coda == 0:
        if num_iters != 1 or max_iters != 1:
            raise ValueError(
                "Loop layer split (--loop-prelude-layers / --loop-core-layers / --loop-coda-layers) "
                f"must be set when --loop-num-iters={num_iters} or --loop-max-iters={max_iters}"
            )
        return None

    if prelude <= 0 or core <= 0 or coda <= 0:
        raise ValueError(
            f"All three loop layer counts must be > 0 when loop is enabled, got "
            f"prelude={prelude}, core={core}, coda={coda}"
        )

    streams = int(getattr(model_config, "num_residual_streams", 4) or 4)
    stream_width = int(getattr(model_config, "hidden_size", 2560) or 2560)
    rank = int(getattr(args, "loop_adapter_rank", 320) or 320)
    eps = float(getattr(model_config, "layernorm_epsilon", 1e-6) or 1e-6)
    eps_str = "1e-6" if eps == 1e-6 else f"{eps:g}"
    params_dtype = getattr(model_config, "params_dtype", torch.bfloat16)
    if params_dtype == torch.bfloat16:
        dtype_str = "bf16"
    elif params_dtype == torch.float32:
        dtype_str = "fp32"
    elif params_dtype == torch.float16:
        dtype_str = "fp16"
    else:
        raise ValueError(f"Unsupported model params_dtype for loop: {params_dtype!r}")

    cfg = LoopConfig(
        prelude_layers=prelude,
        core_layers=core,
        coda_layers=coda,
        num_iters=num_iters,
        max_iters=max_iters,
        streams=streams,
        stream_width=stream_width,
        rank=rank,
        epsilon=eps,
        epsilon_str=eps_str,
        param_dtype=dtype_str,
    )
    if model_config is not None:
        num_layers = getattr(model_config, "num_layers", None)
        if num_layers is not None and int(num_layers) != cfg.num_physical_layers:
            raise ValueError(
                f"Loop split {prelude}+{core}+{coda}={cfg.num_physical_layers} does not match "
                f"model num_layers={num_layers}"
            )
    return cfg


# ---------------------------------------------------------------------------
# Strict FP32 gate context (AMP off, TF32 off)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _fp32_gate_math_scope(device: torch.device):
    """Force strict FP32 math inside the loop gate/bridge: disable autocast and TF32."""
    is_cuda = device.type == "cuda"
    prev_matmul_tf32 = None
    prev_cudnn_tf32 = None
    if is_cuda:
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


# ---------------------------------------------------------------------------
# LoopAdapter module
# ---------------------------------------------------------------------------


class LoopAdapter(nn.Module):
    """Shared low-rank 4-stream anchor-delta adaptive gate + strict zero-init exit bridge.

    Parameter names match the global contract exactly (no biases on ``proj_down`` / ``proj_up``):
      - ``anchor_norm_weight`` [W] (init 0)
      - ``delta_norm_weight``  [W] (init 0)
      - ``proj_down.weight``   [r, 2W] (Xavier uniform gain=1.0, deterministic independent RNG)
      - ``proj_up.weight``     [W, r]  (Xavier uniform gain=0.1, deterministic independent RNG)
      - ``entry_bias.{v}``     [W] (init -2.0)
      - ``step_embed.{v}``     [W] (init 0)
      - ``exit_gamma.{v}``     [W] (init exact 0)
    """

    def __init__(
        self,
        loop_config: LoopConfig,
        *,
        sequence_parallel: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if loop_config.max_iters < 2:
            raise ValueError(f"LoopAdapter requires max_iters >= 2, got {loop_config.max_iters}")
        self.loop_config = loop_config
        self.streams = loop_config.streams
        self.stream_width = loop_config.stream_width
        self.wide_dim = loop_config.wide_dim
        self.rank = loop_config.rank
        self.epsilon = loop_config.epsilon
        self.boundary_dtype = loop_config.torch_dtype
        self.init_seed = loop_config.init_seed

        factory_kwargs = {"device": device, "dtype": self.boundary_dtype}
        self.anchor_norm_weight = nn.Parameter(torch.empty(self.wide_dim, **factory_kwargs))
        self.delta_norm_weight = nn.Parameter(torch.empty(self.wide_dim, **factory_kwargs))
        # Isolate nn.Linear's default kaiming init from the caller's global CPU RNG state (P2-1).
        saved_cpu_rng = torch.get_rng_state()
        try:
            self.proj_down = nn.Linear(2 * self.wide_dim, self.rank, bias=False, **factory_kwargs)
            self.proj_up = nn.Linear(self.rank, self.wide_dim, bias=False, **factory_kwargs)
        finally:
            torch.set_rng_state(saved_cpu_rng)

        self.entry_bias = nn.ParameterDict()
        self.step_embed = nn.ParameterDict()
        self.exit_gamma = nn.ParameterDict()
        for v in range(1, loop_config.max_iters):
            key = str(v)
            self.entry_bias[key] = nn.Parameter(torch.empty(self.wide_dim, **factory_kwargs))
            self.step_embed[key] = nn.Parameter(torch.empty(self.wide_dim, **factory_kwargs))
            self.exit_gamma[key] = nn.Parameter(torch.empty(self.wide_dim, **factory_kwargs))

        for p in self.parameters():
            p.sequence_parallel = bool(sequence_parallel)

        self.reset_parameters()

        # Lightweight non-persistent diagnostic accumulator (populated only on non-recompute forward).
        self._last_diagnostics: dict[str, Any] = {}

    @torch.no_grad()
    def reset_parameters(self) -> None:
        """Deterministic independent CPU-RNG FP32 initialization cast once to param dtype."""
        gen = torch.Generator(device="cpu").manual_seed(self.init_seed)

        self.anchor_norm_weight.zero_()
        self.delta_norm_weight.zero_()

        # Xavier uniform gain=1.0 for proj_down [rank, 2*W]
        fan_in_down = 2 * self.wide_dim
        fan_out_down = self.rank
        bound_down = 1.0 * math.sqrt(6.0 / float(fan_in_down + fan_out_down))
        w_down_fp32 = torch.empty((self.rank, 2 * self.wide_dim), dtype=torch.float32, device="cpu").uniform_(
            -bound_down, bound_down, generator=gen
        )
        self.proj_down.weight.copy_(w_down_fp32.to(dtype=self.proj_down.weight.dtype, device=self.proj_down.weight.device))

        # Xavier uniform gain=0.1 for proj_up [W, rank]
        fan_in_up = self.rank
        fan_out_up = self.wide_dim
        bound_up = 0.1 * math.sqrt(6.0 / float(fan_in_up + fan_out_up))
        w_up_fp32 = torch.empty((self.wide_dim, self.rank), dtype=torch.float32, device="cpu").uniform_(
            -bound_up, bound_up, generator=gen
        )
        self.proj_up.weight.copy_(w_up_fp32.to(dtype=self.proj_up.weight.dtype, device=self.proj_up.weight.device))

        for v in range(1, self.loop_config.max_iters):
            key = str(v)
            self.entry_bias[key].fill_(-2.0)
            self.step_embed[key].zero_()
            self.exit_gamma[key].zero_()

    def _flatten_streams(self, x: Tensor) -> tuple[Tensor, tuple[int, ...]]:
        """Normalize ``[..., W]`` or ``[..., S, C]`` to stream-major flat ``[..., W]``."""
        orig_shape = tuple(x.shape)
        if x.ndim >= 2 and x.shape[-1] == self.wide_dim:
            return x, orig_shape
        if x.ndim >= 3 and x.shape[-2] == self.streams and x.shape[-1] == self.stream_width:
            return x.reshape(*x.shape[:-2], self.wide_dim), orig_shape
        raise ValueError(
            f"LoopAdapter expected trailing shape ({self.wide_dim},) or "
            f"({self.streams}, {self.stream_width}), got {orig_shape}"
        )

    def _per_stream_rms(self, u_fp32: Tensor, weight: Tensor) -> Tensor:
        """``R(u, w)[s, :] = (1 + F(w)[s, :]) * u[s, :] / sqrt(mean(u[s, :]^2) + eps)``."""
        lead = u_fp32.shape[:-1]
        u_s = u_fp32.reshape(*lead, self.streams, self.stream_width)
        w_s = weight.float().reshape(self.streams, self.stream_width)
        denom = torch.sqrt(u_s.pow(2).mean(dim=-1, keepdim=True) + self.epsilon)
        out_s = (1.0 + w_s) * u_s / denom
        return out_s.reshape(*lead, self.wide_dim)

    def _validate_visit(self, visit: int) -> str:
        if not _is_strict_int(visit) or visit < 1:
            raise ValueError(f"LoopAdapter visit must be an int >= 1, got {visit!r}")
        key = str(visit)
        if key not in self.entry_bias:
            raise ValueError(
                f"LoopAdapter visit={visit} exceeds max_trained_loop_steps={self.loop_config.max_iters}"
            )
        return key

    def compute_entry(
        self,
        anchor: Tensor,
        x_prev: Tensor,
        visit: int,
        *,
        record_stats: bool = False,
    ) -> Tensor:
        """Compute ``Z = B((F(A) + g * d) + F(e[v]))`` without mutating ``anchor`` or ``x_prev``."""
        key = self._validate_visit(visit)
        a_flat, orig_shape = self._flatten_streams(anchor)
        x_flat, x_shape = self._flatten_streams(x_prev)
        if x_shape != orig_shape:
            raise ValueError(f"LoopAdapter anchor shape {orig_shape} != x_prev shape {x_shape}")

        with _fp32_gate_math_scope(a_flat.device):
            a_fp32 = a_flat.float()
            x_prev_fp32 = x_flat.float()
            a_norm = self._per_stream_rms(a_fp32, self.anchor_norm_weight)
            d_norm = self._per_stream_rms(x_prev_fp32 - a_fp32, self.delta_norm_weight)
            ad = torch.cat([a_norm, d_norm], dim=-1)
            h = F.silu(F.linear(ad, self.proj_down.weight.float()))
            g = torch.sigmoid(F.linear(h, self.proj_up.weight.float()) + self.entry_bias[key].float())
            inject = g * d_norm
            z_fp32 = (a_fp32 + inject) + self.step_embed[key].float()
            z_out = z_fp32.to(dtype=self.boundary_dtype)

            if record_stats and not _LOOP_CTX.in_recompute:
                with torch.no_grad():
                    inject_total = inject + self.step_embed[key].float()
                    inject_rms = float(inject_total.pow(2).mean().sqrt().item()) if inject_total.numel() else 0.0
                    main_rms = float(a_fp32.pow(2).mean().sqrt().item()) if a_fp32.numel() else 0.0
                    self._last_diagnostics[f"entry_v{visit}"] = {
                        "gate_mean": float(g.mean().item()) if g.numel() else 0.0,
                        "gate_std": float(g.std(unbiased=False).item()) if g.numel() else 0.0,
                        "gate_sat_low": float((g < 0.05).float().mean().item()) if g.numel() else 0.0,
                        "gate_sat_high": float((g > 0.95).float().mean().item()) if g.numel() else 0.0,
                        "inject_rms": inject_rms,
                        "main_rms": main_rms,
                        "inject_to_main_rms": inject_rms / max(main_rms, 1e-12),
                    }

        return z_out.reshape(orig_shape)

    def compute_exit(
        self,
        x_prev: Tensor,
        y: Tensor,
        visit: int,
        *,
        record_stats: bool = False,
    ) -> Tensor:
        """Compute ``Xt = B(F(X_{t-1}) + F(gamma[v]) * (F(Y) - F(X_{t-1})))``."""
        key = self._validate_visit(visit)
        x_flat, orig_shape = self._flatten_streams(x_prev)
        y_flat, y_shape = self._flatten_streams(y)
        if y_shape != orig_shape:
            raise ValueError(f"LoopAdapter x_prev shape {orig_shape} != y shape {y_shape}")

        with _fp32_gate_math_scope(x_flat.device):
            x_prev_fp32 = x_flat.float()
            y_fp32 = y_flat.float()
            gamma = self.exit_gamma[key].float()
            xt_fp32 = x_prev_fp32 + gamma * (y_fp32 - x_prev_fp32)
            xt_out = xt_fp32.to(dtype=self.boundary_dtype)

            if record_stats and not _LOOP_CTX.in_recompute:
                with torch.no_grad():
                    q_pts = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=gamma.device, dtype=torch.float32)
                    qs = torch.quantile(gamma, q_pts).tolist()
                    self._last_diagnostics[f"exit_v{visit}"] = {
                        "gamma_min": float(qs[0]),
                        "gamma_p10": float(qs[1]),
                        "gamma_p50": float(qs[2]),
                        "gamma_p90": float(qs[3]),
                        "gamma_max": float(qs[4]),
                        "gamma_abs_mean": float(gamma.abs().mean().item()),
                        "gamma_l2": float(gamma.norm().item()),
                    }

        return xt_out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Immutable MicrobatchLoopPlan & Startup Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopSegmentSpec:
    """One immutable segment executed inside a microbatch."""

    name: str
    kind: str  # "prelude" | "core" | "coda"
    visit: int
    layer_start: int
    layer_end: int
    apply_adapter: bool = False


@dataclass(frozen=True)
class MicrobatchLoopPlan:
    """Immutable execution plan fixed at microbatch start (never mutated during recompute)."""

    prelude_range: tuple[int, int]
    core_range: tuple[int, int]
    coda_range: tuple[int, int]
    num_iters: int
    recompute_mode: str  # "none" | "fixed_segment"
    inner_checkpoint: bool
    segments: tuple[LoopSegmentSpec, ...]
    visit_schedule: tuple[tuple[int, int], ...]
    ple_batch: Any = None


def build_microbatch_loop_plan(
    loop_config: LoopConfig,
    *,
    recompute_mode: str,
    inner_checkpoint: bool,
    ple_batch: Any = None,
) -> MicrobatchLoopPlan:
    p0, p1 = loop_config.prelude_range
    c0, c1 = loop_config.core_range
    d0, d1 = loop_config.coda_range

    segments: list[LoopSegmentSpec] = [
        LoopSegmentSpec("prelude", "prelude", 0, p0, p1, apply_adapter=False),
        LoopSegmentSpec("core_v0", "core", 0, c0, c1, apply_adapter=False),
    ]
    for v in range(1, loop_config.num_iters):
        segments.append(LoopSegmentSpec(f"core_v{v}", "core", v, c0, c1, apply_adapter=True))
    segments.append(LoopSegmentSpec("coda", "coda", loop_config.num_iters - 1, d0, d1, apply_adapter=False))

    schedule: list[tuple[int, int]] = []
    for seg in segments:
        for idx in range(seg.layer_start, seg.layer_end):
            schedule.append((idx, seg.visit))

    return MicrobatchLoopPlan(
        prelude_range=(p0, p1),
        core_range=(c0, c1),
        coda_range=(d0, d1),
        num_iters=loop_config.num_iters,
        recompute_mode=recompute_mode,
        inner_checkpoint=inner_checkpoint,
        segments=tuple(segments),
        visit_schedule=tuple(schedule),
        ple_batch=ple_batch,
    )


def validate_ple_layer_ids(
    ple_layer_ids: Sequence[int] | None,
    *,
    one_based: bool = False,
    prelude_layers: int = 8,
) -> list[int]:
    """Normalize ``ple_layer_ids`` to 0-based and assert exact equality to ``[1]``."""
    if ple_layer_ids is None or isinstance(ple_layer_ids, (str, bytes)):
        raise ValueError(f"Loop requires valid ple_layer_ids resolving to 0-based [1], got {ple_layer_ids!r}")
    normalized: list[int] = []
    for raw in ple_layer_ids:
        if not _is_strict_int(raw):
            raise ValueError(f"ple_layer_ids entries must be ints, got {raw!r} in {ple_layer_ids!r}")
        idx = raw - 1 if one_based else raw
        if idx < 0:
            raise ValueError(f"ple_layer_ids contains negative 0-based index {idx} (raw={ple_layer_ids!r})")
        normalized.append(idx)
    if normalized != [1]:
        raise ValueError(
            f"Loop requires 0-based ple_layer_ids == [1], got {normalized!r} "
            f"(raw={list(ple_layer_ids)!r}, one_based={one_based})"
        )
    if not (1 < prelude_layers):
        raise ValueError(f"PLE 0-based index 1 must fall inside Prelude [0, {prelude_layers})")
    return normalized


def assert_loop_env_invariants() -> str:
    """Fail closed if forbidden env vars are present or recompute mode is disallowed."""
    if FORBIDDEN_INDEXER_CACHE_ENV in os.environ:
        raise RuntimeError(
            f"{FORBIDDEN_INDEXER_CACHE_ENV} must not be present in os.environ when Loop is active "
            f"(even '0' or empty string is forbidden; found {os.environ.get(FORBIDDEN_INDEXER_CACHE_ENV)!r})."
        )
    mode = os.environ.get(RECOMPUTE_MODE_ENV, "fixed_segment")
    if mode not in ALLOWED_RECOMPUTE_MODES:
        raise RuntimeError(
            f"{RECOMPUTE_MODE_ENV} must be one of {ALLOWED_RECOMPUTE_MODES}, got {mode!r}."
        )
    return mode


def _unwrap_model_module(model: Any) -> Any:
    cur = model
    while hasattr(cur, "module") and getattr(cur, "module") is not None and cur is not cur.module:
        cur = cur.module
    return cur


def _extract_ddp_configs(model: Any) -> list[Any]:
    cfgs = []
    cur = model
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        ddp_cfg = getattr(cur, "ddp_config", None)
        if ddp_cfg is not None:
            cfgs.append(ddp_cfg)
        cur = getattr(cur, "module", None)
    return cfgs


def validate_loop_runtime_invariants(
    model: Any,
    args: Any,
    loop_config: LoopConfig,
) -> str:
    """Fail-closed startup check of every Loop P0 runtime invariant."""
    recompute_mode = assert_loop_env_invariants()

    unwrapped = _unwrap_model_module(model)
    decoder = getattr(unwrapped, "decoder", None)
    if decoder is None:
        raise ValueError("Loop installation requires a model with a `.decoder` submodule")
    cfg = getattr(decoder, "config", None) or getattr(unwrapped, "config", None)
    if cfg is None:
        raise ValueError("Loop installation requires model/decoder `.config`")

    # Parallelism checks: PP == 1, VPP in (None, 1), CP == 1.
    pp = int(getattr(cfg, "pipeline_model_parallel_size", 1) or 1)
    args_pp = int(getattr(args, "pipeline_model_parallel_size", 1) or 1)
    if pp != 1 or args_pp != 1:
        raise ValueError(f"Loop requires PP == 1, got config.PP={pp}, args.PP={args_pp}")

    vpp = getattr(cfg, "virtual_pipeline_model_parallel_size", None)
    args_vpp = getattr(args, "virtual_pipeline_model_parallel_size", None)
    args_vpp_layers = getattr(args, "num_layers_per_virtual_pipeline_stage", None)
    if vpp not in (None, 1) or args_vpp not in (None, 1) or args_vpp_layers is not None:
        raise ValueError(
            f"Loop requires VPP in (None, 1), got config.VPP={vpp!r}, "
            f"args.VPP={args_vpp!r}, num_layers_per_virtual_pipeline_stage={args_vpp_layers!r}"
        )

    cp = int(getattr(cfg, "context_parallel_size", 1) or 1)
    args_cp = int(getattr(args, "context_parallel_size", 1) or 1)
    if cp != 1 or args_cp != 1:
        raise ValueError(f"Loop requires CP == 1, got config.CP={cp}, args.CP={args_cp}")

    # PLE layer IDs normalized to 0-based must be strictly [1].
    if hasattr(cfg, "qwen3_8_next_ple_layer_ids"):
        validate_ple_layer_ids(
            getattr(cfg, "qwen3_8_next_ple_layer_ids"),
            one_based=False,
            prelude_layers=loop_config.prelude_layers,
        )
    elif hasattr(cfg, "ple_layer_ids"):
        validate_ple_layer_ids(
            getattr(cfg, "ple_layer_ids"),
            one_based=True,
            prelude_layers=loop_config.prelude_layers,
        )
    else:
        raise ValueError("Loop requires config.qwen3_8_next_ple_layer_ids (0-based [1]) or ple_layer_ids (1-based [2])")

    # NO-F8 lock: overlap_grad_reduce MUST be False.
    for ddp_cfg in _extract_ddp_configs(model):
        if bool(getattr(ddp_cfg, "overlap_grad_reduce", False)):
            raise ValueError("Loop locks NO-F8: ddp_config.overlap_grad_reduce must be False")
    backend_args = getattr(args, "backend", None)
    if bool(getattr(args, "overlap_grad_reduce", False)) or bool(
        getattr(backend_args, "overlap_grad_reduce", False)
    ):
        raise ValueError("Loop locks NO-F8: overlap_grad_reduce must be False")

    # Routing replay MUST be disabled.
    if (
        bool(getattr(args, "use_rollout_routing_replay", False))
        or bool(getattr(backend_args, "use_rollout_routing_replay", False))
        or bool(getattr(cfg, "enable_routing_replay", False))
    ):
        raise ValueError("Loop requires routing replay to be disabled")

    # Physical layer count match.
    layers = getattr(decoder, "layers", None)
    if layers is None or len(layers) != loop_config.num_physical_layers:
        actual = None if layers is None else len(layers)
        raise ValueError(
            f"Loop split expects {loop_config.num_physical_layers} physical layers, decoder has {actual}"
        )

    # P1-2: Verify TP>1 RNG tracker availability fail-closed (reentrant checkpoint never early-stops).
    tp_size = _resolve_tp_size(cfg, args)
    if tp_size > 1:
        _require_tp_rng_tracker(tp_size)

    return recompute_mode


# ---------------------------------------------------------------------------
# Megatron TP RNG tracker preservation helpers & checkpoint early_stop guard
# ---------------------------------------------------------------------------


def _resolve_tp_size(cfg: Any, args: Any = None) -> int:
    tp_cfg = int(getattr(cfg, "tensor_model_parallel_size", 1) or 1)
    tp_args = int(getattr(args, "tensor_model_parallel_size", 1) or 1) if args is not None else 1
    tp_ps = 1
    try:
        from megatron.core import parallel_state as ps

        if ps.get_tensor_model_parallel_group(check_initialized=False) is not None:
            tp_ps = int(ps.get_tensor_model_parallel_world_size())
    except Exception:
        tp_ps = 1
    return max(tp_cfg, tp_args, tp_ps)


def _get_tp_rng_tracker(*, required: bool = False):
    try:
        from megatron.core.tensor_parallel import random as tp_random

        tracker = tp_random.get_cuda_rng_tracker()
        if tracker is not None and getattr(tracker, "states_", None):
            return tracker
        if required:
            raise RuntimeError(
                "Megatron TP CUDA RNG tracker is unavailable or uninitialized (states_ empty); "
                "refusing Loop fixed_segment recompute under TP > 1."
            )
    except RuntimeError:
        if required:
            raise
    except Exception as exc:
        if required:
            raise RuntimeError(
                f"Failed to acquire Megatron TP CUDA RNG tracker under TP > 1: {exc}"
            ) from exc
    return None


def _require_tp_rng_tracker(tp_size: int):
    if tp_size > 1:
        return _get_tp_rng_tracker(required=True)
    return _get_tp_rng_tracker(required=False)


def _assert_checkpoint_early_stop_capable() -> None:
    ckpt_fn = torch.utils.checkpoint.checkpoint
    supports_kw = "early_stop" in inspect.signature(ckpt_fn).parameters
    has_ctx = hasattr(torch.utils.checkpoint, "set_checkpoint_early_stop")
    if not supports_kw and not has_ctx:
        raise RuntimeError(
            "Loop fixed_segment recompute requires torch.utils.checkpoint.checkpoint(..., early_stop=False) "
            "or torch.utils.checkpoint.set_checkpoint_early_stop(False); neither is available."
        )


def _clone_rng_states(states: Mapping[Any, Any]) -> dict[Any, Any]:
    out = {}
    for k, v in states.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.clone()
        elif hasattr(v, "clone"):
            out[k] = v.clone()
        else:
            out[k] = v
    return out


def _capture_ple_batch():
    try:
        from miles_plugins.models.qwen3_8_next.ops import ple as ple_mod

        return getattr(ple_mod._state, "batch", None)
    except Exception:
        return None


@contextlib.contextmanager
def _scoped_ple_batch(ple_batch):
    if ple_batch is None:
        yield
        return
    from miles_plugins.models.qwen3_8_next.ops import ple as ple_mod

    prev = getattr(ple_mod._state, "batch", None)
    ple_mod._state.batch = ple_batch
    try:
        yield
    finally:
        ple_mod._state.batch = prev


def _get_megatron_tp_checkpoint():
    try:
        from megatron.core import tensor_parallel

        return getattr(tensor_parallel, "checkpoint", None)
    except Exception:
        return None


def _reentrant_checkpoint_call(
    fn,
    *args: Tensor,
    seg: LoopSegmentSpec,
    plan: MicrobatchLoopPlan,
    tp_size: int = 1,
    is_inner: bool = False,
):
    """Reentrant checkpoint using Megatron ``tensor_parallel.checkpoint`` (CUDA) or ``torch.utils.checkpoint`` (CPU).

    Why reentrant (``use_reentrant=True`` / ``distribute_saved_activations=False``):
    - On 512-expert MoE (32xB300), cross-layer BF16 non-determinism can flip a handful of boundary
      top-10 tokens between forward and backward recompute (e.g. ``[190853, 1280]`` vs ``[190846, 1280]``).
    - PyTorch ``use_reentrant=False`` validates every saved tensor's metadata via ``saved_tensors_hooks``
      and aborts with ``CheckpointError``.
    - Reentrant checkpoint executes forward under ``torch.no_grad()`` (saving zero inner activations and
      running no ``saved_tensors_hooks`` shape checks), then recomputes synchronously in ``torch.enable_grad()``
      across all EP ranks (never early-stops, even at Step 0 when ``exit_gamma == 0``), and preserves
      Megatron TP CUDA RNG states natively on CUDA (and explicitly via bidirectional tracker save/restore on CPU).
    """
    tp_required = tp_size > 1
    megatron_ckpt = _get_megatron_tp_checkpoint()
    has_cuda_tensor = any(isinstance(a, torch.Tensor) and a.is_cuda for a in args)
    use_megatron_ckpt = bool(megatron_ckpt is not None and torch.cuda.is_available() and has_cuda_tensor)

    if tp_required:
        _get_tp_rng_tracker(required=True)

    # Reentrant autograd.Function needs at least one positional tensor input with requires_grad=True
    # so autograd attaches grad_fn (e.g. raw input x with requires_grad=False entering Prelude in tests).
    needs_dummy = not any(isinstance(a, torch.Tensor) and a.requires_grad for a in args)
    if needs_dummy:
        ref_t = next((a for a in args if isinstance(a, torch.Tensor)), None)
        dummy_dev = ref_t.device if ref_t is not None else torch.device("cpu")
        dummy_dtype = ref_t.dtype if (ref_t is not None and ref_t.is_floating_point()) else torch.float32
        dummy = torch.empty((), device=dummy_dev, dtype=dummy_dtype, requires_grad=True)
        call_args: tuple[Any, ...] = (*args, dummy)
    else:
        call_args = args

    state: dict[str, Any] = {"forward_done": False, "rng_states": None}

    def _wrapped(*in_args):
        real_args = in_args[:-1] if needs_dummy else in_args
        is_recomp = bool(state["forward_done"])

        if not is_recomp:
            tracker = None if use_megatron_ckpt else _get_tp_rng_tracker(required=tp_required)
            if tracker is not None:
                state["rng_states"] = _clone_rng_states(tracker.get_states())
            in_recomp_flag = _LOOP_CTX.in_recompute if is_inner else False
            try:
                with loop_ctx_scope(
                    active=True,
                    in_recompute=in_recomp_flag,
                    visit=seg.visit,
                    segment=seg.name,
                    plan=plan,
                ):
                    return fn(*real_args)
            finally:
                state["forward_done"] = True
        else:
            tracker = None if use_megatron_ckpt else _get_tp_rng_tracker(required=tp_required)
            external_states = None
            if tracker is not None:
                if state["rng_states"] is None:
                    if tp_required:
                        raise RuntimeError("TP RNG state was not captured during forward before recompute")
                else:
                    external_states = _clone_rng_states(tracker.get_states())
                    tracker.set_states(_clone_rng_states(state["rng_states"]))
            elif tp_required and not use_megatron_ckpt:
                raise RuntimeError("Megatron TP CUDA RNG tracker unavailable during recompute under TP > 1")

            ple_ctx = _scoped_ple_batch(plan.ple_batch) if seg.kind == "prelude" else contextlib.nullcontext()
            try:
                with (
                    ple_ctx,
                    loop_ctx_scope(
                        active=True,
                        in_recompute=True,
                        visit=seg.visit,
                        segment=seg.name,
                        plan=plan,
                    ),
                ):
                    return fn(*real_args)
            finally:
                if tracker is not None and external_states is not None:
                    tracker.set_states(external_states)

    if use_megatron_ckpt:
        return megatron_ckpt(_wrapped, False, *call_args)
    return torch.utils.checkpoint.checkpoint(
        _wrapped,
        *call_args,
        use_reentrant=True,
        preserve_rng_state=True,
    )


def _checkpoint_call(fn, *args, context_fn):
    """Legacy non-reentrant helper retained for compatibility; Loop hot path uses ``_reentrant_checkpoint_call``."""
    ckpt_fn = torch.utils.checkpoint.checkpoint
    supports_kw = "early_stop" in inspect.signature(ckpt_fn).parameters
    kwargs: dict[str, Any] = {
        "use_reentrant": False,
        "preserve_rng_state": True,
        "context_fn": context_fn,
    }
    if supports_kw:
        kwargs["early_stop"] = False
        return ckpt_fn(fn, *args, **kwargs)
    setter = getattr(torch.utils.checkpoint, "set_checkpoint_early_stop", None)
    if setter is not None:
        with setter(False):
            return ckpt_fn(fn, *args, **kwargs)
    raise RuntimeError(
        "Loop fixed_segment recompute cannot disable checkpoint early_stop: neither "
        "checkpoint(..., early_stop=False) nor torch.utils.checkpoint.set_checkpoint_early_stop is available."
    )


def _unwrap_orig_checkpointed_forward(decoder: nn.Module):
    """Return the unwrapped bound ``_checkpointed_forward`` bypassing any adaptive_recompute class patch (P1-1)."""
    fn = getattr(decoder, "_checkpointed_forward", None)
    if fn is None:
        return None
    raw = getattr(fn, "__func__", fn)
    seen = set()
    while hasattr(raw, "_adaptive_recompute_orig_checkpointed_forward") and id(raw) not in seen:
        seen.add(id(raw))
        raw = getattr(raw, "_adaptive_recompute_orig_checkpointed_forward")
    if raw is not getattr(fn, "__func__", fn):
        return types.MethodType(raw, decoder)
    return fn


# ---------------------------------------------------------------------------
# LoopDecoderController
# ---------------------------------------------------------------------------


class LoopDecoderController:
    """Takes over ``decoder.forward`` and ``decoder._checkpointed_forward`` for Loop execution."""

    def __init__(
        self,
        model: Any,
        decoder: nn.Module,
        loop_config: LoopConfig,
        *,
        recompute_mode: str = "fixed_segment",
        args: Any = None,
    ) -> None:
        self.model = model
        self.decoder = decoder
        self.loop_config = loop_config
        self.recompute_mode = recompute_mode
        self.config = getattr(decoder, "config", None) or getattr(_unwrap_model_module(model), "config", None)
        self._tp_size = _resolve_tp_size(self.config, args)
        self._diag_interval = max(1, int(os.environ.get("MILES_LOOP_DIAG_INTERVAL", "24") or "24"))
        self._forward_step_counter = 0

        self._orig_forward = decoder.forward
        self._orig_checkpointed_forward = _unwrap_orig_checkpointed_forward(decoder)
        self._is_megatron_tb = self._detect_megatron_transformer_block(decoder)

        # Attach LoopAdapter only when max_iters >= 2 (independent T=1 training creates no unused params).
        if loop_config.has_adapter:
            device = self._infer_decoder_device(decoder)
            seq_parallel = bool(getattr(self.config, "sequence_parallel", False))
            adapter = LoopAdapter(loop_config, sequence_parallel=seq_parallel, device=device)
            decoder.add_module(LOOP_MODULE_ATTR, adapter)
            self.adapter: LoopAdapter | None = adapter
        else:
            self.adapter = None

        # Lightweight visit counters & diagnostics.
        self.physical_forward_calls: dict[tuple[int, int], int] = {}
        self.recompute_forward_calls: dict[tuple[int, int], int] = {}
        self.last_plan: MicrobatchLoopPlan | None = None

        # Bind instance methods on decoder (independent of adaptive_recompute class patch).
        decoder._loop_decoder_controller = self
        decoder.forward = self._forward
        if self._orig_checkpointed_forward is not None:
            decoder._checkpointed_forward = self._checkpointed_forward

    @staticmethod
    def _detect_megatron_transformer_block(decoder: nn.Module) -> bool:
        return any(cls.__name__ == "TransformerBlock" for cls in type(decoder).__mro__)

    @staticmethod
    def _infer_decoder_device(decoder: nn.Module) -> torch.device:
        for p in decoder.parameters():
            return p.device
        for b in decoder.buffers():
            return b.device
        return torch.device("cpu")

    def reset_diagnostics(self) -> None:
        self.physical_forward_calls.clear()
        self.recompute_forward_calls.clear()
        if self.adapter is not None:
            self.adapter._last_diagnostics.clear()

    def get_diagnostics(self) -> dict[str, Any]:
        """Lightweight snapshot: exit_gamma quantiles, inject/main RMS, gate saturation, visit counts."""
        out: dict[str, Any] = {
            "num_iters": self.loop_config.num_iters,
            "max_iters": self.loop_config.max_iters,
            "recompute_mode": self.recompute_mode,
            "logical_visit_counts": dict(self.physical_forward_calls),
            "recompute_visit_counts": dict(self.recompute_forward_calls),
        }
        if self.adapter is not None:
            out["adapter"] = dict(self.adapter._last_diagnostics)
            with torch.no_grad():
                gammas = {}
                for v in range(1, self.loop_config.max_iters):
                    g = self.adapter.exit_gamma[str(v)].float()
                    q_pts = torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], device=g.device, dtype=torch.float32)
                    qs = torch.quantile(g, q_pts).tolist()
                    gammas[f"v{v}"] = {
                        "min": float(qs[0]),
                        "p10": float(qs[1]),
                        "p50": float(qs[2]),
                        "p90": float(qs[3]),
                        "max": float(qs[4]),
                        "abs_mean": float(g.abs().mean().item()),
                    }
                out["exit_gamma_quantiles"] = gammas
        return out

    def _record_layer_call(self, layer_idx: int, visit: int) -> None:
        key = (layer_idx, visit)
        if _LOOP_CTX.in_recompute:
            self.recompute_forward_calls[key] = self.recompute_forward_calls.get(key, 0) + 1
        else:
            self.physical_forward_calls[key] = self.physical_forward_calls.get(key, 0) + 1

    def _call_physical_layer(
        self,
        layer_idx: int,
        visit: int,
        hidden_states: Tensor,
        context: Tensor | None,
        layer_kwargs: dict[str, Any],
    ) -> tuple[Tensor, Tensor | None]:
        self._record_layer_call(layer_idx, visit)
        layer = self.decoder.layers[layer_idx]
        out = layer(hidden_states=hidden_states, context=context, **layer_kwargs)
        if isinstance(out, tuple) and len(out) == 2:
            return out[0], out[1]
        return out, context

    def _make_segment_context_fn(
        self,
        seg: LoopSegmentSpec,
        plan: MicrobatchLoopPlan,
        *,
        is_inner: bool = False,
    ):
        """Return ``(forward_ctx, recompute_ctx)`` deterministically setting ``_LOOP_CTX`` and preserving TP RNG."""
        saved_rng: dict[str, Any] = {"states": None}
        tp_required = self._tp_size > 1

        @contextlib.contextmanager
        def forward_ctx():
            tracker = _get_tp_rng_tracker(required=tp_required)
            if tracker is not None:
                saved_rng["states"] = _clone_rng_states(tracker.get_states())
            # When running an inner checkpoint during outer recompute, stay in recompute mode.
            in_recomp = _LOOP_CTX.in_recompute if is_inner else False
            with loop_ctx_scope(
                active=True,
                in_recompute=in_recomp,
                visit=seg.visit,
                segment=seg.name,
                plan=plan,
            ):
                yield

        @contextlib.contextmanager
        def recompute_ctx():
            tracker = _get_tp_rng_tracker(required=tp_required)
            external_states = None
            if tracker is not None and saved_rng["states"] is not None:
                external_states = _clone_rng_states(tracker.get_states())
                tracker.set_states(_clone_rng_states(saved_rng["states"]))
            elif tp_required:
                raise RuntimeError("TP RNG state was not captured during forward before recompute")
            ple_ctx = _scoped_ple_batch(plan.ple_batch) if seg.kind == "prelude" else contextlib.nullcontext()
            try:
                with (
                    ple_ctx,
                    loop_ctx_scope(
                        active=True,
                        in_recompute=True,
                        visit=seg.visit,
                        segment=seg.name,
                        plan=plan,
                    ),
                ):
                    yield
            finally:
                if tracker is not None and external_states is not None:
                    tracker.set_states(external_states)

        return lambda: (forward_ctx(), recompute_ctx())

    def _run_layer_range(
        self,
        seg: LoopSegmentSpec,
        plan: MicrobatchLoopPlan,
        hidden_states: Tensor,
        context: Tensor | None,
        layer_kwargs: dict[str, Any],
        *,
        inner_checkpoint: bool,
    ) -> tuple[Tensor, Tensor | None]:
        for layer_idx in range(seg.layer_start, seg.layer_end):
            if inner_checkpoint and torch.is_grad_enabled():
                layer_seg = LoopSegmentSpec(
                    name=f"{seg.name}_L{layer_idx}",
                    kind=seg.kind,
                    visit=seg.visit,
                    layer_start=layer_idx,
                    layer_end=layer_idx + 1,
                    apply_adapter=False,
                )

                if context is None:
                    def _run_one(hs: Tensor, _idx: int = layer_idx, _v: int = seg.visit) -> Tensor:
                        out_hs, _ = self._call_physical_layer(_idx, _v, hs, None, layer_kwargs)
                        return out_hs

                    hidden_states = _reentrant_checkpoint_call(
                        _run_one,
                        hidden_states,
                        seg=layer_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=True,
                    )
                else:
                    def _run_one_ctx(
                        hs: Tensor, ctx_t: Tensor, _idx: int = layer_idx, _v: int = seg.visit
                    ) -> tuple[Tensor, Tensor]:
                        out_hs, out_ctx = self._call_physical_layer(_idx, _v, hs, ctx_t, layer_kwargs)
                        return out_hs, out_ctx

                    hidden_states, context = _reentrant_checkpoint_call(
                        _run_one_ctx,
                        hidden_states,
                        context,
                        seg=layer_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=True,
                    )
            else:
                hidden_states, context = self._call_physical_layer(
                    layer_idx, seg.visit, hidden_states, context, layer_kwargs
                )
        return hidden_states, context

    def _run_loop_layers(
        self,
        hidden_states: Tensor,
        context: Tensor | None,
        layer_kwargs: dict[str, Any],
        *,
        use_recompute: bool,
    ) -> Tensor:
        assert_loop_env_invariants()

        # Re-check NO-F8 dynamically if model was wrapped in DDP after install.
        for ddp_cfg in _extract_ddp_configs(self.model):
            if bool(getattr(ddp_cfg, "overlap_grad_reduce", False)):
                raise RuntimeError("Loop locks NO-F8: ddp_config.overlap_grad_reduce must be False")

        recompute_active = bool(use_recompute and self.decoder.training and torch.is_grad_enabled())
        plan = build_microbatch_loop_plan(
            self.loop_config,
            recompute_mode=self.recompute_mode if recompute_active else "none",
            inner_checkpoint=recompute_active,
            ple_batch=_capture_ple_batch(),
        )
        self.last_plan = plan

        with loop_ctx_scope(active=True, in_recompute=False, visit=0, segment="prelude", plan=plan):
            # 1. Prelude (layers 0..P-1, visit=0, executed once; A is read-only).
            prelude_seg = plan.segments[0]
            if recompute_active:
                if context is None:
                    def _prelude_fn(hs: Tensor) -> Tensor:
                        out_hs, _ = self._run_layer_range(
                            prelude_seg, plan, hs, None, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )
                        return out_hs

                    anchor = _reentrant_checkpoint_call(
                        _prelude_fn,
                        hidden_states,
                        seg=prelude_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
                else:
                    def _prelude_fn_ctx(hs: Tensor, ctx_t: Tensor) -> tuple[Tensor, Tensor]:
                        return self._run_layer_range(
                            prelude_seg, plan, hs, ctx_t, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )

                    anchor, context = _reentrant_checkpoint_call(
                        _prelude_fn_ctx,
                        hidden_states,
                        context,
                        seg=prelude_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
            else:
                with loop_ctx_scope(visit=0, segment=prelude_seg.name, in_recompute=False):
                    anchor, context = self._run_layer_range(
                        prelude_seg, plan, hidden_states, context, layer_kwargs, inner_checkpoint=False
                    )

            # Snapshot Prelude anchor tensor version to catch any illegal in-place mutation of A
            # (inference_mode tensors do not track version counters; skip safely in inference_mode, P2-2).
            track_anchor_version = not torch.is_inference_mode_enabled()
            anchor_version = anchor._version if track_anchor_version else None
            record_diag = (self._forward_step_counter % self._diag_interval) == 0
            self._forward_step_counter += 1

            # 2. Core visit=0 (first visit completely bypasses LoopAdapter).
            core0_seg = plan.segments[1]
            if recompute_active:
                if context is None:
                    def _core0_fn(hs: Tensor) -> Tensor:
                        out_hs, _ = self._run_layer_range(
                            core0_seg, plan, hs, None, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )
                        return out_hs

                    x_cur = _reentrant_checkpoint_call(
                        _core0_fn,
                        anchor,
                        seg=core0_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
                else:
                    def _core0_fn_ctx(hs: Tensor, ctx_t: Tensor) -> tuple[Tensor, Tensor]:
                        return self._run_layer_range(
                            core0_seg, plan, hs, ctx_t, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )

                    x_cur, context = _reentrant_checkpoint_call(
                        _core0_fn_ctx,
                        anchor,
                        context,
                        seg=core0_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
            else:
                with loop_ctx_scope(visit=0, segment=core0_seg.name, in_recompute=False):
                    x_cur, context = self._run_layer_range(
                        core0_seg, plan, anchor, context, layer_kwargs, inner_checkpoint=False
                    )

            # 3. Core visits v = 1 .. T-1.
            # Keep LoopAdapter entry gate and exit_gamma bridge OUTSIDE outer Core reentrant checkpoint so:
            # (a) Z_t.requires_grad is guaranteed True,
            # (b) Step 0 zero-bridge dL/dgamma is exact analytically without extra saved tensors, and
            # (c) Core 32 layers recompute via reentrant tensor_parallel.checkpoint immune to MoE routing jitter.
            for seg in plan.segments[2:-1]:
                assert self.adapter is not None, "LoopAdapter missing for T >= 2"
                if track_anchor_version and anchor._version != anchor_version:
                    raise RuntimeError(
                        "Loop invariant violated: Prelude anchor A was modified in-place during Core execution"
                    )
                visit = seg.visit
                with loop_ctx_scope(visit=visit, segment=seg.name, in_recompute=False):
                    z_in = self.adapter.compute_entry(anchor, x_cur, visit=visit, record_stats=record_diag)
                if recompute_active:
                    if not z_in.requires_grad:
                        raise RuntimeError(
                            f"Loop invariant violated: Core visit {visit} entry tensor Z_t must have requires_grad=True"
                        )
                    if context is None:
                        def _core_v_fn(hs: Tensor, _seg: LoopSegmentSpec = seg) -> Tensor:
                            out_hs, _ = self._run_layer_range(
                                _seg, plan, hs, None, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                            )
                            return out_hs

                        y_out = _reentrant_checkpoint_call(
                            _core_v_fn,
                            z_in,
                            seg=seg,
                            plan=plan,
                            tp_size=self._tp_size,
                            is_inner=False,
                        )
                    else:
                        def _core_v_fn_ctx(
                            hs: Tensor, ctx_t: Tensor, _seg: LoopSegmentSpec = seg
                        ) -> tuple[Tensor, Tensor]:
                            return self._run_layer_range(
                                _seg, plan, hs, ctx_t, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                            )

                        y_out, context = _reentrant_checkpoint_call(
                            _core_v_fn_ctx,
                            z_in,
                            context,
                            seg=seg,
                            plan=plan,
                            tp_size=self._tp_size,
                            is_inner=False,
                        )
                else:
                    with loop_ctx_scope(visit=visit, segment=seg.name, in_recompute=False):
                        y_out, context = self._run_layer_range(
                            seg, plan, z_in, context, layer_kwargs, inner_checkpoint=False
                        )
                with loop_ctx_scope(visit=visit, segment=seg.name, in_recompute=False):
                    x_cur = self.adapter.compute_exit(x_cur, y_out, visit=visit, record_stats=record_diag)

            # 4. Coda (layers P+C..L-1, single final exit).
            coda_seg = plan.segments[-1]
            if recompute_active:
                if context is None:
                    def _coda_fn(hs: Tensor) -> Tensor:
                        out_hs, _ = self._run_layer_range(
                            coda_seg, plan, hs, None, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )
                        return out_hs

                    hidden_states = _reentrant_checkpoint_call(
                        _coda_fn,
                        x_cur,
                        seg=coda_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
                else:
                    def _coda_fn_ctx(hs: Tensor, ctx_t: Tensor) -> tuple[Tensor, Tensor]:
                        return self._run_layer_range(
                            coda_seg, plan, hs, ctx_t, layer_kwargs, inner_checkpoint=plan.inner_checkpoint
                        )

                    hidden_states, context = _reentrant_checkpoint_call(
                        _coda_fn_ctx,
                        x_cur,
                        context,
                        seg=coda_seg,
                        plan=plan,
                        tp_size=self._tp_size,
                        is_inner=False,
                    )
            else:
                with loop_ctx_scope(visit=coda_seg.visit, segment=coda_seg.name, in_recompute=False):
                    hidden_states, context = self._run_layer_range(
                        coda_seg, plan, x_cur, context, layer_kwargs, inner_checkpoint=False
                    )

        return hidden_states

    def _checkpointed_forward(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None,
        context: Tensor | None,
        context_mask: Tensor | None,
        rotary_pos_emb: Tensor | None,
        attention_bias: Tensor | None,
        packed_seq_params: Any,
        use_inner_quantization_context: bool = False,
        padding_mask: Tensor | None = None,
        extract_layer_indices: Any = None,
        layer_offset: int = 0,
        input_ids: Tensor | None = None,
    ) -> Tensor:
        assert_loop_env_invariants()
        if extract_layer_indices:
            raise NotImplementedError("LoopDecoderController does not support extract_layer_indices")
        if layer_offset != 0:
            raise ValueError(f"LoopDecoderController requires layer_offset == 0, got {layer_offset}")

        # T=1: exact bitwise bypass to unwrapped original _checkpointed_forward (P1-1: never recurses via adaptive_recompute).
        if self.loop_config.num_iters == 1:
            if self._orig_checkpointed_forward is None:
                raise RuntimeError("Original _checkpointed_forward missing during T=1 bypass")
            with loop_ctx_scope(active=False, in_recompute=False, visit=0, segment="bypass_t1"):
                bypass_kwargs = {
                    "hidden_states": hidden_states,
                    "attention_mask": attention_mask,
                    "context": context,
                    "context_mask": context_mask,
                    "rotary_pos_emb": rotary_pos_emb,
                    "attention_bias": attention_bias,
                    "packed_seq_params": packed_seq_params,
                    "use_inner_quantization_context": use_inner_quantization_context,
                    "padding_mask": padding_mask,
                    "input_ids": input_ids,
                }
                sig = inspect.signature(self._orig_checkpointed_forward)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    bypass_kwargs = {k: v for k, v in bypass_kwargs.items() if k in sig.parameters}
                return self._orig_checkpointed_forward(**bypass_kwargs)

        layer_kwargs = self._filter_layer_kwargs(
            attention_mask=attention_mask,
            context_mask=context_mask,
            rotary_pos_emb=rotary_pos_emb,
            attention_bias=attention_bias,
            inference_context=None,
            packed_seq_params=packed_seq_params,
            padding_mask=padding_mask,
            input_ids=input_ids,
        )
        return self._run_loop_layers(hidden_states, context, layer_kwargs, use_recompute=True)

    def _filter_layer_kwargs(self, **kwargs: Any) -> dict[str, Any]:
        """Pass only kwargs accepted by the decoder's layers (supports both Megatron & test layers)."""
        if not self.decoder.layers:
            return kwargs
        sig = inspect.signature(self.decoder.layers[0].forward)
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    def _forward(
        self,
        hidden_states: Any,
        attention_mask: Tensor | None = None,
        context: Tensor | None = None,
        context_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | None = None,
        rotary_pos_cos: Tensor | None = None,
        rotary_pos_sin: Tensor | None = None,
        rotary_pos_cos_sin: Tensor | None = None,
        attention_bias: Tensor | None = None,
        inference_context: Any = None,
        packed_seq_params: Any = None,
        sequence_len_offset: Tensor | None = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        **extra_kwargs: Any,
    ) -> Tensor:
        assert_loop_env_invariants()

        # T=1 complete bypass: execute original decoder.forward untouched (bitwise identical).
        if self.loop_config.num_iters == 1:
            with loop_ctx_scope(active=False, in_recompute=False, visit=0, segment="bypass_t1"):
                call_kwargs = {
                    "hidden_states": hidden_states,
                    "attention_mask": attention_mask,
                    "context": context,
                    "context_mask": context_mask,
                    "rotary_pos_emb": rotary_pos_emb,
                    "rotary_pos_cos": rotary_pos_cos,
                    "rotary_pos_sin": rotary_pos_sin,
                    "rotary_pos_cos_sin": rotary_pos_cos_sin,
                    "attention_bias": attention_bias,
                    "inference_context": inference_context,
                    "packed_seq_params": packed_seq_params,
                    "sequence_len_offset": sequence_len_offset,
                    "padding_mask": padding_mask,
                    "input_ids": input_ids,
                    **extra_kwargs,
                }
                sig = inspect.signature(self._orig_forward)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    call_kwargs = {k: v for k, v in call_kwargs.items() if k in sig.parameters}
                return self._orig_forward(**call_kwargs)

        recompute_full = (
            getattr(self.config, "recompute_granularity", None) == "full" and self.decoder.training
        )
        # On a real Megatron TransformerBlock with full recompute active, let orig_forward run its
        # native pre/post hooks (WrappedTensor, viewless, HC expand/contraction, TP RNG fork) and
        # invoke our bound `decoder._checkpointed_forward`.
        if self._is_megatron_tb and recompute_full and self._orig_checkpointed_forward is not None:
            return self._orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                context=context,
                context_mask=context_mask,
                rotary_pos_emb=rotary_pos_emb,
                rotary_pos_cos=rotary_pos_cos,
                rotary_pos_sin=rotary_pos_sin,
                rotary_pos_cos_sin=rotary_pos_cos_sin,
                attention_bias=attention_bias,
                inference_context=inference_context,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                padding_mask=padding_mask,
                input_ids=input_ids,
                **extra_kwargs,
            )

        # Direct path (non-recompute training, eval, or lightweight test decoders).
        if hasattr(hidden_states, "unwrap") and callable(hidden_states.unwrap):
            hidden_states = hidden_states.unwrap()
        if not getattr(self.decoder, "pre_process", True) and getattr(self.decoder, "input_tensor", None) is not None:
            hidden_states = self.decoder.input_tensor

        # Optional HC stream expand when input arrives as [s, b, C] instead of [s, b, S*C].
        if (
            getattr(self.config, "enable_hyper_connections", False)
            and getattr(self.decoder, "pre_process", True)
            and hidden_states.shape[-1] == self.loop_config.stream_width
        ):
            if getattr(self.config, "dsv4_mode", False) and hasattr(self.decoder, "hc_util"):
                hidden_states = self.decoder.hc_util.block_expand(hidden_states)
            else:
                repeats = [1] * (hidden_states.ndim - 1) + [self.loop_config.streams]
                hidden_states = hidden_states.repeat(*repeats)

        tracker = _get_tp_rng_tracker()
        rng_ctx = (
            tracker.fork()
            if (getattr(self.config, "sequence_parallel", False) and tracker is not None)
            else contextlib.nullcontext()
        )

        layer_kwargs = self._filter_layer_kwargs(
            attention_mask=attention_mask,
            context_mask=context_mask,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            padding_mask=padding_mask,
            input_ids=input_ids,
            **extra_kwargs,
        )

        with rng_ctx:
            hidden_states = self._run_loop_layers(
                hidden_states,
                context,
                layer_kwargs,
                use_recompute=recompute_full,
            )

        if getattr(self.decoder, "post_process", True):
            hc_contraction = getattr(self.decoder, "hc_head_contraction", None)
            if hc_contraction is not None and hidden_states.shape[-1] == self.loop_config.wide_dim:
                hidden_states = hc_contraction(hidden_states)
            final_ln = getattr(self.decoder, "final_layernorm", None)
            if final_ln is not None:
                hidden_states = final_ln(hidden_states)

        return hidden_states


def install_loop_decoder(model: Any, args: Any) -> LoopDecoderController | None:
    """Install ``LoopDecoderController`` on ``model.decoder`` (asserts single installation)."""
    unwrapped = _unwrap_model_module(model)
    decoder = getattr(unwrapped, "decoder", None)
    model_config = getattr(decoder, "config", None) or getattr(unwrapped, "config", None)
    loop_config = loop_config_from_args(args, model_config=model_config)
    if loop_config is None:
        return None

    if getattr(unwrapped, "_loop_decoder_installed", False) or getattr(
        decoder, "_loop_decoder_installed", False
    ):
        raise RuntimeError("install_loop_decoder called more than once on the same model/decoder")

    recompute_mode = validate_loop_runtime_invariants(model, args, loop_config)
    controller = LoopDecoderController(model, decoder, loop_config, recompute_mode=recompute_mode, args=args)
    unwrapped._loop_decoder_installed = True
    decoder._loop_decoder_installed = True
    unwrapped._loop_decoder_controller = controller
    if model_config is not None:
        model_config.qwen3_8_next_loop_config = loop_config
    try:
        digest_label = loop_config.digest()[:12]
    except ValueError:
        digest_label = "non-canonical"
    logger.info(
        "Installed LoopDecoderController (%d+%d+%d, T=%d/%d, rank=%d, recompute=%s, digest=%s)",
        loop_config.prelude_layers,
        loop_config.core_layers,
        loop_config.coda_layers,
        loop_config.num_iters,
        loop_config.max_iters,
        loop_config.rank,
        recompute_mode,
        digest_label,
    )
    return controller


def find_loop_controllers(model: Any) -> list[LoopDecoderController]:
    """Return all installed ``LoopDecoderController`` instances across model chunk(s)."""
    chunks = model if isinstance(model, (list, tuple)) else ([model] if model is not None else [])
    found: list[LoopDecoderController] = []
    seen: set[int] = set()
    for chunk in chunks:
        unwrapped = _unwrap_model_module(chunk)
        ctrl = getattr(unwrapped, "_loop_decoder_controller", None)
        if ctrl is None:
            decoder = getattr(unwrapped, "decoder", None)
            ctrl = getattr(decoder, "_loop_decoder_controller", None) if decoder is not None else None
        if ctrl is not None and id(ctrl) not in seen:
            seen.add(id(ctrl))
            found.append(ctrl)
    return found


# ---------------------------------------------------------------------------
# Optimizer Parameter Grouping & Independent 8-step Linear Ramp
# ---------------------------------------------------------------------------


def is_loop_adapter_parameter_name(name: str) -> bool:
    """True for any parameter belonging to ``loop_adapter`` under any wrapper prefix."""
    return LOOP_MODULE_ATTR in name.split(".")


def is_loop_2d_parameter(param: torch.Tensor, name: str) -> bool:
    return is_loop_adapter_parameter_name(name) and param.ndim >= 2


def is_loop_1d_parameter(param: torch.Tensor, name: str) -> bool:
    return is_loop_adapter_parameter_name(name) and param.ndim < 2


def check_loop_optimizer_args(lr_mult_2d: float, lr_mult_1d: float, warmup_steps: int) -> None:
    for label, val in (("--loop-2d-lr-mult", lr_mult_2d), ("--loop-1d-lr-mult", lr_mult_1d)):
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0):
            raise ValueError(f"{label} must be a finite number > 0, got {val!r}")
    if not _is_strict_int(warmup_steps) or warmup_steps < 0:
        raise ValueError(f"--loop-warmup-steps must be an int >= 0, got {warmup_steps!r}")


def loop_config_overrides(
    config: Any,
    base_overrides: Mapping[Any, Any] | None = None,
    *,
    lr_mult_2d: float = 30.0,
    lr_mult_1d: float = 100.0,
) -> dict[Any, Any]:
    """Merge Loop 2D/1D parameter group overrides onto standard/vision overrides (always ``wd_mult=0.0``).

    Explicitly materializes ``get_standard_config_overrides(config)`` when ``base_overrides`` is
    ``None`` (e.g. when the vision override helper returned ``None`` under default multipliers) so
    Megatron's no-decay rule for backbone biases/1-D parameters is never dropped.
    """
    from megatron.core.optimizer import ParamKey, ParamWithNamePredicate, get_standard_config_overrides

    check_loop_optimizer_args(lr_mult_2d, lr_mult_1d, 0)
    if config.lr is None or config.min_lr is None:
        raise ValueError("Loop optimizer param groups require --lr and --min-lr")

    overrides = dict(get_standard_config_overrides(config) if base_overrides is None else base_overrides)

    key_2d = ParamKey(with_name_predicate=ParamWithNamePredicate(name="qwen38_loop_2d", fn=is_loop_2d_parameter))
    key_1d = ParamKey(with_name_predicate=ParamWithNamePredicate(name="qwen38_loop_1d", fn=is_loop_1d_parameter))

    overrides[key_2d] = {
        "wd_mult": 0.0,
        "max_lr": config.lr * float(lr_mult_2d),
        "min_lr": config.min_lr * float(lr_mult_2d),
        "lr_mult": float(lr_mult_2d),
        "is_loop_adapter_group": True,
        "loop_group": "2d",
    }
    overrides[key_1d] = {
        "wd_mult": 0.0,
        "max_lr": config.lr * float(lr_mult_1d),
        "min_lr": config.min_lr * float(lr_mult_1d),
        "lr_mult": float(lr_mult_1d),
        "is_loop_adapter_group": True,
        "loop_group": "1d",
    }
    return overrides


def check_loop_param_groups(
    model_chunks: Sequence[Any],
    config: Any,
    overrides: Mapping[Any, Any],
    *,
    lr_mult_2d: float = 30.0,
    lr_mult_1d: float = 100.0,
) -> dict[str, Any]:
    """Verify every trainable parameter resolves cleanly and loop 2D/1D groups get exact lr_mult and wd_mult=0."""
    from megatron.core.optimizer import get_standard_config_overrides
    from megatron.core.optimizer_param_scheduler import combine_param_group_overrides

    standard = get_standard_config_overrides(config)
    counts = {"loop_2d": 0, "loop_1d": 0, "backbone": 0}
    seen_ids: set[int] = set()
    errors: list[str] = []

    def _resolve(ov_map, param, name):
        matched = [v for k, v in ov_map.items() if k.matches(param, name)]
        return dict(combine_param_group_overrides(matched)) if matched else {}

    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in seen_ids:
                continue
            seen_ids.add(id(param))
            got = _resolve(overrides, param, name)
            if is_loop_2d_parameter(param, name):
                counts["loop_2d"] += 1
                want = {
                    "wd_mult": 0.0,
                    "max_lr": config.lr * float(lr_mult_2d),
                    "min_lr": config.min_lr * float(lr_mult_2d),
                    "lr_mult": float(lr_mult_2d),
                    "is_loop_adapter_group": True,
                    "loop_group": "2d",
                }
                if got != want:
                    errors.append(f"{name}: got {got}, expected {want}")
            elif is_loop_1d_parameter(param, name):
                counts["loop_1d"] += 1
                want = {
                    "wd_mult": 0.0,
                    "max_lr": config.lr * float(lr_mult_1d),
                    "min_lr": config.min_lr * float(lr_mult_1d),
                    "lr_mult": float(lr_mult_1d),
                    "is_loop_adapter_group": True,
                    "loop_group": "1d",
                }
                if got != want:
                    errors.append(f"{name}: got {got}, expected {want}")
            else:
                counts["backbone"] += 1
                if got.get("is_loop_adapter_group") or got.get("loop_group") is not None:
                    errors.append(f"{name}: non-loop parameter matched loop_group override {got}")
                # Ensure standard no-decay rule was not dropped for backbone 1D/bias params.
                std = _resolve(standard, param, name)
                if std.get("wd_mult") == 0.0 and got.get("wd_mult") != 0.0:
                    errors.append(f"{name}: standard no-decay rule dropped (got {got})")

    if errors:
        raise ValueError("Loop optimizer param groups are wrong:\n  " + "\n  ".join(errors[:20]))
    if counts["loop_2d"] == 0 or counts["loop_1d"] == 0:
        raise ValueError(f"Expected both loop_2d and loop_1d trainable params, got {counts}")
    return counts


def build_pre_shard_param_groups(
    model_chunks: Sequence[Any],
    config: Any,
    config_overrides: Mapping[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Construct full pre-sharding optimizer ``param_groups`` matching Megatron ``_get_param_groups``."""
    from megatron.core.optimizer import get_standard_config_overrides
    from megatron.core.optimizer_param_scheduler import (
        combine_param_group_overrides,
        param_group_override_to_tuple,
    )

    ov_map = get_standard_config_overrides(config=config) if config_overrides is None else config_overrides
    params_map: dict[tuple[Any, bool], list[torch.nn.Parameter]] = {}
    seen_param_ids: set[int] = set()

    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if not param.requires_grad:
                continue
            pid = id(param)
            if pid in seen_param_ids:
                continue
            seen_param_ids.add(pid)
            matched = [ov for key, ov in ov_map.items() if key.matches(param, name)]
            param_override = combine_param_group_overrides(matched) if matched else None
            is_expert_parallel = not getattr(param, "allreduce", True)
            override_tuple = param_group_override_to_tuple(param_override)
            key = (override_tuple, is_expert_parallel)
            params_map.setdefault(key, []).append(param)

    param_groups: list[dict[str, Any]] = []
    for key in sorted(params_map.keys(), key=lambda x: (x[0] is not None, x[0])):
        override_tuple, is_expert_parallel = key
        param_override = {} if override_tuple is None else {k: v for k, v in override_tuple}
        uses_default_lr_schedule = (not bool(override_tuple)) or not any("lr" in k for k in param_override)
        default_config: dict[str, Any] = {
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_decoupled_lr": False,
            "max_lr": config.lr,
            "min_lr": config.min_lr,
        }
        if "params" in param_override:
            raise ValueError("'params' should not be in param_override, this is a protected key")
        param_groups.append(
            {
                "params": list(params_map[key]),
                "is_expert_parallel": is_expert_parallel,
                "default_config": uses_default_lr_schedule,
                **default_config,
                **param_override,
            }
        )
    return param_groups


def _check_group_loop_semantics(name: str, param: torch.nn.Parameter, group_dict: Mapping[str, Any]) -> None:
    """Assert a parameter's optimizer group metadata matches its Loop 2D / Loop 1D / backbone role."""
    if is_loop_2d_parameter(param, name):
        if (
            group_dict.get("loop_group") != "2d"
            or group_dict.get("is_loop_adapter_group") is not True
            or float(group_dict.get("wd_mult", 1.0)) != 0.0
        ):
            raise ValueError(
                f"Loop 2D parameter {name} assigned to invalid optimizer group metadata: "
                f"loop_group={group_dict.get('loop_group')!r}, "
                f"is_loop_adapter_group={group_dict.get('is_loop_adapter_group')!r}, "
                f"wd_mult={group_dict.get('wd_mult')!r}"
            )
    elif is_loop_1d_parameter(param, name):
        if (
            group_dict.get("loop_group") != "1d"
            or group_dict.get("is_loop_adapter_group") is not True
            or float(group_dict.get("wd_mult", 1.0)) != 0.0
        ):
            raise ValueError(
                f"Loop 1D parameter {name} assigned to invalid optimizer group metadata: "
                f"loop_group={group_dict.get('loop_group')!r}, "
                f"is_loop_adapter_group={group_dict.get('is_loop_adapter_group')!r}, "
                f"wd_mult={group_dict.get('wd_mult')!r}"
            )
    else:
        if group_dict.get("is_loop_adapter_group") or group_dict.get("loop_group") is not None:
            raise ValueError(
                f"Backbone parameter {name} misassigned to Loop optimizer group: "
                f"loop_group={group_dict.get('loop_group')!r}, "
                f"is_loop_adapter_group={group_dict.get('is_loop_adapter_group')!r}"
            )


def _group_signature(group_dict: Mapping[str, Any]) -> tuple[Any, ...]:
    """Canonical comparable signature for verifying pre-shard vs post-shard group identity."""
    return (
        bool(group_dict.get("is_expert_parallel", False)),
        float(group_dict.get("wd_mult", 1.0)),
        float(group_dict.get("lr_mult", 1.0)),
        group_dict.get("max_lr"),
        group_dict.get("min_lr"),
        bool(group_dict.get("is_loop_adapter_group", False)),
        group_dict.get("loop_group"),
    )


def verify_pre_shard_param_groups(
    model_chunks: Sequence[Any],
    param_groups: Sequence[Mapping[str, Any]],
    *,
    allow_empty_groups: bool = False,
) -> dict[str, int]:
    """Stage 1 (pre-sharding): assert EVERY trainable parameter belongs to exactly one full param group.

    Rejects empty ``param_groups``, empty individual groups (unless ``allow_empty_groups=True``),
    foreign/non-trainable tensors, duplicates, missing trainable parameters, and Loop/backbone
    group misassignment.
    """
    trainable: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if param.requires_grad:
                trainable[id(param)] = (name, param)

    groups_list = list(param_groups)
    if trainable and not groups_list:
        raise ValueError(f"Empty pre-shard param_groups: {len(trainable)} trainable parameter(s) missing from optimizer")

    has_loop_markers = any(
        isinstance(g, Mapping) and (g.get("is_loop_adapter_group") or g.get("loop_group") is not None)
        for g in groups_list
    )
    seen: dict[int, int] = {}
    empty_group_indices: list[int] = []
    for g_idx, group in enumerate(groups_list):
        if not isinstance(group, Mapping):
            raise ValueError(f"Pre-shard param_groups[{g_idx}] must be a mapping, got {type(group).__name__}")
        g_params = list(group.get("params", ()))
        if not g_params:
            empty_group_indices.append(g_idx)
            continue
        for p in g_params:
            pid = id(p)
            if pid not in trainable:
                raise ValueError(
                    f"Pre-shard param_groups[{g_idx}] holds foreign/non-trainable parameter not in model_chunks"
                )
            if pid in seen:
                raise ValueError(
                    f"Parameter {trainable[pid][0]} appears in multiple optimizer param groups "
                    f"(group[{seen[pid]}] and group[{g_idx}])"
                )
            seen[pid] = g_idx
            if has_loop_markers:
                _check_group_loop_semantics(trainable[pid][0], trainable[pid][1], group)

    missing = sorted(trainable[pid][0] for pid in set(trainable) - set(seen))
    if missing:
        raise ValueError(f"{len(missing)} trainable parameter(s) missing from optimizer: {missing[:5]}")
    if empty_group_indices and not allow_empty_groups:
        raise ValueError(f"Empty pre-shard optimizer param group(s) at indices {empty_group_indices}")
    return {"trainable": len(trainable), "grouped": len(seen), "num_groups": len(groups_list)}


def verify_optimizer_param_partition(
    model_chunks: Sequence[Any],
    optimizer: Any,
    *,
    pre_shard_param_groups: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assert optimizer parameter partition is exact on both unsharded and DP-sharded DistributedOptimizers (P0/P1-3).

    Two-stage contract:
    1. When ``pre_shard_param_groups`` is provided, verifies full-model pre-shard coverage first via
       :func:`verify_pre_shard_param_groups` (exact 1-to-1 coverage of all trainable parameters).
    2. Post-sharding:
       - For Megatron ``DistributedOptimizer`` (has ``gbuf_ranges`` or ``model_param_gbuf_map`` alongside
         ``model_param_group_index_map``): validates per-rank ownership strictly against THIS rank's
         ``gbuf_ranges`` / ``model_param_gbuf_map`` (supporting DP>1 shards AND padding-only ranks where
         the rank owns 0 parameters), validates every owned parameter's ``(group_index, order)`` against
         ``opt_group_ranges`` / ``param_groups`` / pre-shard group identity, and (when ``buffers`` carry
         ``.params``) verifies the full grad buffers cover 100% of ``model_chunks`` trainable params.
       - For unsharded optimizers (``Float16OptimizerWithFloat16Params``, standard ``torch.optim.Optimizer``,
         or mocks exposing only ``model_param_group_index_map`` without ``gbuf_ranges``/``model_param_gbuf_map``):
         enforces exact 100% full-model coverage and rejects empty groups, foreign tensors, duplicates,
         and missing trainable parameters.
    """
    trainable: dict[int, tuple[str, torch.nn.Parameter]] = {}
    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            if param.requires_grad:
                trainable[id(param)] = (name, param)

    pre_group_by_pid: dict[int, Mapping[str, Any]] | None = None
    pre_groups_list: list[Mapping[str, Any]] | None = None
    if pre_shard_param_groups is not None:
        verify_pre_shard_param_groups(model_chunks, pre_shard_param_groups)
        pre_groups_list = list(pre_shard_param_groups)
        pre_group_by_pid = {}
        for g in pre_groups_list:
            for p in g.get("params", ()):
                pre_group_by_pid[id(p)] = g

    seen: dict[int, str] = {}
    inners = getattr(optimizer, "chained_optimizers", None) or [optimizer]
    sharded_inners = 0
    unsharded_inners = 0
    total_owned = 0
    buffer_param_ids: set[int] = set()
    all_sharded_have_buffer_params = True

    for opt_idx, inner in enumerate(inners):
        index_map = getattr(inner, "model_param_group_index_map", None)
        gbuf_ranges = getattr(inner, "gbuf_ranges", None)
        gbuf_map = getattr(inner, "model_param_gbuf_map", None)
        is_stub = bool(getattr(inner, "is_stub_optimizer", False))

        if index_map is not None and (gbuf_ranges is not None or gbuf_map is not None):
            sharded_inners += 1
            owned_in_inner: dict[int, torch.nn.Parameter] = {}

            if gbuf_ranges is not None:
                bucket_count = 0
                for gbuf_idx, gbuf_range_map in enumerate(gbuf_ranges):
                    for _dtype, bucket_list in gbuf_range_map.items():
                        for b_idx, bucket_map in enumerate(bucket_list):
                            bucket_count += 1
                            pmap = bucket_map.get("param_map", {})
                            for p in pmap:
                                pid = id(p)
                                if pid not in trainable:
                                    raise ValueError(
                                        f"DistributedOptimizer[{opt_idx}] gbuf_ranges[{gbuf_idx}][{b_idx}] holds "
                                        "foreign/non-trainable parameter not in model_chunks"
                                    )
                                if pid in owned_in_inner:
                                    raise ValueError(
                                        f"Parameter {trainable[pid][0]} appears in multiple gbuf_ranges buckets "
                                        f"in DistributedOptimizer[{opt_idx}]"
                                    )
                                owned_in_inner[pid] = p
                if trainable and bucket_count == 0 and not is_stub:
                    raise ValueError(
                        f"DistributedOptimizer[{opt_idx}] has empty gbuf_ranges with no grad buffer buckets"
                    )
                if gbuf_map is not None:
                    gbuf_map_ids = set()
                    for p in gbuf_map:
                        pid = id(p)
                        if pid not in trainable:
                            raise ValueError(
                                f"DistributedOptimizer[{opt_idx}] model_param_gbuf_map holds foreign/non-trainable parameter"
                            )
                        gbuf_map_ids.add(pid)
                    if gbuf_map_ids != set(owned_in_inner):
                        raise ValueError(
                            f"DistributedOptimizer[{opt_idx}] model_param_gbuf_map ({len(gbuf_map_ids)} params) "
                            f"disagrees with gbuf_ranges ownership ({len(owned_in_inner)} params)"
                        )
            else:
                for p in gbuf_map:
                    pid = id(p)
                    if pid not in trainable:
                        raise ValueError(
                            f"DistributedOptimizer[{opt_idx}] model_param_gbuf_map holds foreign/non-trainable parameter"
                        )
                    owned_in_inner[pid] = p

            inner_buffers = getattr(inner, "buffers", None)
            if inner_buffers and all(hasattr(buf, "params") for buf in inner_buffers):
                for buf in inner_buffers:
                    for p in buf.params:
                        pid = id(p)
                        if pid not in trainable:
                            raise ValueError(
                                f"DistributedOptimizer[{opt_idx}] grad buffer holds foreign/non-trainable parameter"
                            )
                        buffer_param_ids.add(pid)
            else:
                all_sharded_have_buffer_params = False

            inner_seen: dict[int, tuple[int, int]] = {}
            seen_slots: set[tuple[int, int]] = set()
            for p, loc in index_map.items():
                pid = id(p)
                if pid not in trainable:
                    raise ValueError(
                        f"Optimizer holds foreign/non-trainable parameter not in model_chunks (dist_opt[{opt_idx}])"
                    )
                if pid not in owned_in_inner:
                    raise ValueError(
                        f"Parameter {trainable[pid][0]} in model_param_group_index_map is not owned by "
                        f"this rank's gbuf_ranges (dist_opt[{opt_idx}])"
                    )
                if not (
                    isinstance(loc, tuple)
                    and len(loc) == 2
                    and _is_strict_int(loc[0])
                    and _is_strict_int(loc[1])
                    and loc[0] >= 0
                    and loc[1] >= 0
                ):
                    raise ValueError(
                        f"Invalid model_param_group_index_map entry for {trainable[pid][0]}: {loc!r}"
                    )
                if loc in seen_slots:
                    raise ValueError(
                        f"Duplicate optimizer slot {loc} in dist_opt[{opt_idx}] for {trainable[pid][0]}"
                    )
                seen_slots.add(loc)
                tag = f"dist_opt[{opt_idx}]:{loc}"
                if pid in seen:
                    raise ValueError(
                        f"Parameter {trainable[pid][0]} appears in multiple optimizer groups ({seen[pid]} and {tag})"
                    )
                seen[pid] = tag
                inner_seen[pid] = loc

            missing_owned = sorted(trainable[pid][0] for pid in set(owned_in_inner) - set(inner_seen))
            if missing_owned:
                raise ValueError(
                    f"{len(missing_owned)} rank-owned trainable parameter(s) missing from optimizer "
                    f"(dist_opt[{opt_idx}]): {missing_owned[:5]}"
                )

            opt_group_ranges = getattr(inner, "opt_group_ranges", None)
            inner_groups = getattr(inner, "param_groups", None)
            if inner_groups is None:
                inner_groups = getattr(getattr(inner, "optimizer", None), "param_groups", None)

            group_dicts: list[Mapping[str, Any] | None] | None = None
            if inner_groups is not None:
                group_dicts = list(inner_groups)
            elif opt_group_ranges is not None:
                group_dicts = [gr.get("orig_group") for gr in opt_group_ranges]

            if opt_group_ranges is not None:
                if trainable and not opt_group_ranges and not is_stub:
                    raise ValueError(f"DistributedOptimizer[{opt_idx}] has empty opt_group_ranges")
                if inner_groups is not None and len(inner_groups) != len(opt_group_ranges):
                    raise ValueError(
                        f"DistributedOptimizer[{opt_idx}] param_groups length ({len(inner_groups)}) "
                        f"!= opt_group_ranges length ({len(opt_group_ranges)})"
                    )
                for g_idx, gr in enumerate(opt_group_ranges):
                    gr_params = list(gr.get("params", ()))
                    gr_pids: list[int] = []
                    for p in gr_params:
                        pid = id(p)
                        if pid not in owned_in_inner:
                            raise ValueError(
                                f"DistributedOptimizer[{opt_idx}] opt_group_ranges[{g_idx}] contains parameter "
                                "not owned by this rank's gbuf_ranges"
                            )
                        if pid in gr_pids:
                            raise ValueError(
                                f"Parameter {trainable[pid][0]} duplicated in opt_group_ranges[{g_idx}]"
                            )
                        gr_pids.append(pid)
                        if inner_seen[pid][0] != g_idx:
                            raise ValueError(
                                f"Parameter {trainable[pid][0]} group_index mismatch: "
                                f"model_param_group_index_map={inner_seen[pid][0]} vs opt_group_ranges={g_idx}"
                            )
                    mapped_in_g = [pid for pid, (gi, _ord) in inner_seen.items() if gi == g_idx]
                    if set(mapped_in_g) != set(gr_pids):
                        raise ValueError(
                            f"DistributedOptimizer[{opt_idx}] group {g_idx} parameter set mismatch between "
                            "model_param_group_index_map and opt_group_ranges"
                        )
                    orders = {inner_seen[pid][1] for pid in mapped_in_g}
                    if orders != set(range(len(gr_pids))):
                        raise ValueError(
                            f"DistributedOptimizer[{opt_idx}] group {g_idx} non-contiguous param orders: {sorted(orders)}"
                        )
                    if inner_groups is not None:
                        shard_params = list(inner_groups[g_idx].get("params", ()))
                        if len(shard_params) != len(gr_pids):
                            raise ValueError(
                                f"DistributedOptimizer[{opt_idx}] group {g_idx} shard param count "
                                f"({len(shard_params)}) != owned model param count ({len(gr_pids)})"
                            )
            elif inner_groups is not None:
                if trainable and not inner_groups and not is_stub:
                    raise ValueError(f"DistributedOptimizer[{opt_idx}] has empty param_groups")
                for pid, (g_idx, order) in inner_seen.items():
                    if not (0 <= g_idx < len(inner_groups)):
                        raise ValueError(
                            f"Parameter {trainable[pid][0]} has out-of-range group_index {g_idx} "
                            f"(num_groups={len(inner_groups)})"
                        )
                    g_len = len(inner_groups[g_idx].get("params", ()))
                    if not (0 <= order < g_len):
                        raise ValueError(
                            f"Parameter {trainable[pid][0]} has out-of-range order {order} in group {g_idx} "
                            f"(group_len={g_len})"
                        )

            if group_dicts is not None:
                has_loop_markers = any(
                    isinstance(gd, Mapping) and (gd.get("is_loop_adapter_group") or gd.get("loop_group") is not None)
                    for gd in group_dicts
                )
                exact_idx_by_pid: dict[int, int] | None = None
                if pre_groups_list is not None and group_dicts and all(isinstance(gd, Mapping) for gd in group_dicts):
                    # When this sub-optimizer holds all dense (or all expert) groups without cross-PP extra groups,
                    # enforce exact integer group_index equality against pre-shard param_groups.
                    inner_ep_flags = {bool(gd.get("is_expert_parallel", False)) for gd in group_dicts if gd is not None}
                    if len(inner_ep_flags) == 1:
                        ep_flag = next(iter(inner_ep_flags))
                        filtered_pre = [
                            g for g in pre_groups_list if bool(g.get("is_expert_parallel", False)) == ep_flag
                        ]
                    else:
                        filtered_pre = pre_groups_list
                    if len(filtered_pre) == len(group_dicts):
                        exact_idx_by_pid = {}
                        for exp_idx, g in enumerate(filtered_pre):
                            for p in g.get("params", ()):
                                exact_idx_by_pid[id(p)] = exp_idx

                for pid, (g_idx, _order) in inner_seen.items():
                    if not (0 <= g_idx < len(group_dicts)):
                        raise ValueError(
                            f"Parameter {trainable[pid][0]} has out-of-range group_index {g_idx} "
                            f"(num_groups={len(group_dicts)})"
                        )
                    name, param = trainable[pid]
                    gd = group_dicts[g_idx]
                    if pre_group_by_pid is not None and isinstance(gd, Mapping):
                        exp_g = pre_group_by_pid[pid]
                        if _group_signature(gd) != _group_signature(exp_g):
                            raise ValueError(
                                f"Parameter {name} assigned to mismatched post-shard group[{g_idx}]: "
                                f"got {_group_signature(gd)}, expected {_group_signature(exp_g)}"
                            )
                        if exact_idx_by_pid is not None and pid in exact_idx_by_pid and exact_idx_by_pid[pid] != g_idx:
                            raise ValueError(
                                f"Parameter {name} assigned to wrong group_index {g_idx}, "
                                f"expected {exact_idx_by_pid[pid]}"
                            )
                    if has_loop_markers and isinstance(gd, Mapping):
                        _check_group_loop_semantics(name, param, gd)

            total_owned += len(owned_in_inner)
            continue

        unsharded_inners += 1
        if index_map is not None:
            for p, loc in index_map.items():
                pid = id(p)
                tag = f"dist_opt[{opt_idx}]:{loc}"
                if pid in seen:
                    raise ValueError(
                        f"Parameter {trainable.get(pid, (pid, None))[0]} appears in multiple optimizer groups "
                        f"({seen[pid]} and {tag})"
                    )
                seen[pid] = tag
            continue

        fp16_groups = getattr(inner, "float16_groups", None)
        fp32_groups = getattr(inner, "fp32_from_fp32_groups", None)
        if fp16_groups is not None and fp32_groups is not None:
            for g_kind, g_list in (("fp16", fp16_groups), ("fp32", fp32_groups)):
                for g_idx, group_params in enumerate(g_list):
                    for p in group_params:
                        pid = id(p)
                        tag = f"{g_kind}[{opt_idx}:{g_idx}]"
                        if pid in seen:
                            raise ValueError(
                                f"Parameter {trainable.get(pid, (pid, None))[0]} appears in multiple optimizer groups "
                                f"({seen[pid]} and {tag})"
                            )
                        seen[pid] = tag
            continue

        groups = getattr(inner, "param_groups", None)
        if groups is None:
            groups = getattr(getattr(inner, "optimizer", None), "param_groups", None)
        if groups is None:
            raise ValueError(f"Unsupported optimizer type without inspectable parameter groups: {type(inner).__name__}")
        empty_unsharded: list[int] = []
        has_loop_markers = any(
            isinstance(g, Mapping) and (g.get("is_loop_adapter_group") or g.get("loop_group") is not None)
            for g in groups
        )
        for g_idx, group in enumerate(groups):
            g_params = list(group.get("params", ()))
            if not g_params:
                empty_unsharded.append(g_idx)
                continue
            for p in g_params:
                pid = id(p)
                tag = f"group[{opt_idx}:{g_idx}]"
                if pid in seen:
                    raise ValueError(
                        f"Parameter {trainable.get(pid, (pid, None))[0]} appears in multiple optimizer param groups "
                        f"({seen[pid]} and {tag})"
                    )
                seen[pid] = tag
                if has_loop_markers and pid in trainable:
                    _check_group_loop_semantics(trainable[pid][0], trainable[pid][1], group)
        if empty_unsharded:
            missing_preview = sorted(trainable[pid][0] for pid in set(trainable) - set(seen))
            suffix = (
                f"; {len(missing_preview)} trainable parameter(s) missing from optimizer: {missing_preview[:5]}"
                if missing_preview
                else ""
            )
            raise ValueError(f"Empty optimizer param group(s) at indices {empty_unsharded}{suffix}")

    if sharded_inners > 0 and unsharded_inners == 0:
        if all_sharded_have_buffer_params and trainable:
            missing_buf = sorted(trainable[pid][0] for pid in set(trainable) - buffer_param_ids)
            if missing_buf:
                raise ValueError(
                    f"{len(missing_buf)} trainable parameter(s) missing from DistributedOptimizer grad buffers: "
                    f"{missing_buf[:5]}"
                )
        return {
            "trainable": len(trainable),
            "owned": total_owned,
            "grouped": len(seen),
            "sharded": True,
        }

    trainable_ids = set(trainable)
    seen_ids = set(seen)
    foreign = seen_ids - trainable_ids
    if foreign:
        raise ValueError(
            f"Optimizer holds {len(foreign)} foreign/non-trainable parameter(s) not in model_chunks"
        )
    missing = sorted(trainable[pid][0] for pid in trainable_ids - seen_ids)
    if missing:
        raise ValueError(f"{len(missing)} trainable parameter(s) missing from optimizer: {missing[:5]}")
    return {
        "trainable": len(trainable),
        "owned": len(trainable),
        "grouped": len(seen),
        "sharded": False,
    }


def install_loop_warmup_scheduler(
    opt_param_scheduler: Any,
    *,
    loop_warmup_steps: int = 8,
    global_batch_size: int = 1,
) -> Any:
    """Attach an independent linear ramp ``min(k / loop_warmup_steps, 1.0)`` to Loop param groups only.

    Uses explicit unique group markers (``is_loop_adapter_group`` / ``loop_group``) plus fixed
    optimizer group indices recorded at installation time (never matches by ``lr_mult`` values,
    preventing misclassification when another group shares the same multiplier, P1-3).
    """
    if opt_param_scheduler is None or loop_warmup_steps <= 0:
        return opt_param_scheduler
    if getattr(opt_param_scheduler, "_loop_warmup_installed", False):
        raise RuntimeError("install_loop_warmup_scheduler called more than once on the same scheduler")
    if not _is_strict_int(loop_warmup_steps) or loop_warmup_steps <= 0:
        raise ValueError(f"loop_warmup_steps must be a positive int, got {loop_warmup_steps!r}")
    step_unit = max(1, int(global_batch_size or 1))

    optimizer = getattr(opt_param_scheduler, "optimizer", None)
    param_groups = getattr(optimizer, "param_groups", None) if optimizer is not None else None
    loop_group_indices: dict[int, str] = {}
    if param_groups is not None:
        for idx, g in enumerate(param_groups):
            if g.get("is_loop_adapter_group") or g.get("loop_group") in ("2d", "1d"):
                tag = str(g.get("loop_group") or "loop")
                g["is_loop_adapter_group"] = True
                g.setdefault("loop_group", tag)
                loop_group_indices[idx] = tag
        if not loop_group_indices:
            raise ValueError(
                "install_loop_warmup_scheduler found no param_groups marked with "
                "is_loop_adapter_group=True / loop_group in ('2d', '1d')"
            )

    def _restamp_loop_group_markers() -> None:
        cur_groups = getattr(getattr(opt_param_scheduler, "optimizer", None), "param_groups", None)
        if cur_groups is None:
            return
        for idx, tag in loop_group_indices.items():
            if idx < len(cur_groups):
                cur_groups[idx]["is_loop_adapter_group"] = True
                cur_groups[idx].setdefault("loop_group", tag)

    orig_get_lr = opt_param_scheduler.get_lr
    orig_load_state_dict = getattr(opt_param_scheduler, "load_state_dict", None)

    def _is_loop_group(param_group: Mapping[str, Any]) -> bool:
        return bool(param_group.get("is_loop_adapter_group")) or param_group.get("loop_group") in ("2d", "1d")

    def _loop_aware_get_lr(param_group: dict[str, Any]) -> float:
        base_lr = orig_get_lr(param_group)
        if not _is_loop_group(param_group):
            return base_lr
        num_steps = float(opt_param_scheduler.num_steps)
        if num_steps <= 0.0:
            if getattr(opt_param_scheduler, "lr_warmup_steps", 0) > 0:
                return base_lr
            k = 1.0
        else:
            k = num_steps / float(step_unit)
        ramp = min(k / float(loop_warmup_steps), 1.0)
        return base_lr * ramp

    opt_param_scheduler.get_lr = _loop_aware_get_lr
    if callable(orig_load_state_dict):
        def _loop_aware_load_state_dict(state_dict: dict[str, Any]) -> None:
            _restamp_loop_group_markers()
            orig_load_state_dict(state_dict)

        opt_param_scheduler.load_state_dict = _loop_aware_load_state_dict
    opt_param_scheduler._loop_warmup_installed = True
    opt_param_scheduler._loop_warmup_steps = loop_warmup_steps
    opt_param_scheduler._loop_warmup_step_unit = step_unit
    opt_param_scheduler._loop_group_indices = dict(loop_group_indices)
    return opt_param_scheduler
