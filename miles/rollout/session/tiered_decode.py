"""Dynamic tiered D-fast / D-slow decode routing for PD-disaggregated SGLang fleets.

When ``MILES_SESSION_TIERED_DECODE=1`` is enabled in a 1N-P + 2N-D deployment
(``D-fast`` = low-concurrency / high-tok/s decode engine, ``D-slow`` = high-concurrency
bulk decode engine):

- Prefill stays 100% session-sticky on ``P`` via ``X-SMG-Routing-Key`` (under
  ``--router-prefill-policy manual``), preserving full prefix-cache reuse even when a
  session is promoted mid-trajectory from ``D-slow`` to ``D-fast``.
- Decode routes via ``X-SMG-Target-Worker`` (honored as Priority 1 by
  ``sglang_router``'s ``ConsistentHashingPolicy`` when ``--router-decode-policy
  consistent_hashing``) OR via a dual backend URL (``MILES_SESSION_FAST_BACKEND_URL``).
- Eligible Sprint / Straggler / Aging turns (priority <= ``max_fast_priority``, or
  group completion >= ``sprint_frac``, or group age >= ``aging_secs``) are admitted
  to ``D-fast`` up to an atomic in-flight cap (``MILES_SESSION_D_FAST_MAX_INFLIGHT``
  divided across ``MILES_SESSION_NUM_WORKERS``, or ``MILES_SESSION_D_FAST_MAX_INFLIGHT_PER_WORKER``).
- Excess sprint requests overflow smoothly to ``D-slow`` instead of queueing on
  ``D-fast``, keeping ``D-fast`` in the ultra-fast low-batch-size regime.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from dataclasses import dataclass

from miles.rollout.session.priority import TIER_BACKGROUND, TIER_SPRINT

logger = logging.getLogger(__name__)

_MAX_TIER = TIER_BACKGROUND


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _parse_optional_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def _parse_optional_int_tuple(name: str) -> tuple[int, ...] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    parts = [int(p.strip()) for p in raw.split(",") if p.strip()]
    return tuple(parts) if parts else None


@dataclass(frozen=True)
class TieredDecodeConfig:
    enabled: bool = False
    max_fast_inflight: int = 64
    num_workers: int = 1
    max_fast_inflight_per_worker: int | None = None
    fill_fast_inflight: int = 0
    fill_fast_inflight_per_worker: int | None = None
    sprint_frac: float = 0.5
    aging_secs: float = 900.0
    max_fast_priority: int = TIER_SPRINT
    low_values_first: bool = True
    fast_worker_idx: int | None = None
    slow_worker_indices: tuple[int, ...] | None = None
    autodetect: bool = True
    autodetect_ttl_secs: float = 30.0
    fast_backend_url: str | None = None

    @property
    def per_worker_cap(self) -> int:
        if self.max_fast_inflight_per_worker is not None:
            return max(0, int(self.max_fast_inflight_per_worker))
        total = max(0, int(self.max_fast_inflight))
        if total == 0:
            return 0
        workers = max(1, int(self.num_workers))
        return max(1, total // workers)

    @property
    def per_worker_fill_cap(self) -> int:
        """Work-conserving fill cap on D-fast for non-sprint turns (clamped <= per_worker_cap).

        Slots in ``[per_worker_fill_cap, per_worker_cap)`` remain strictly reserved as instant
        zero-queue headroom for Sprint/Aging turns while preventing D-fast from idling early.
        """
        cap = self.per_worker_cap
        if cap <= 0:
            return 0
        if self.fill_fast_inflight_per_worker is not None:
            return min(cap, max(0, int(self.fill_fast_inflight_per_worker)))
        total = max(0, int(self.fill_fast_inflight))
        if total == 0:
            return 0
        workers = max(1, int(self.num_workers))
        return min(cap, max(1, total // workers))

    @property
    def mode(self) -> str:
        return "dual_backend" if self.fast_backend_url else "target_worker"

    @classmethod
    def from_env(cls) -> TieredDecodeConfig:
        fast_url = os.environ.get("MILES_SESSION_FAST_BACKEND_URL", "").strip().rstrip("/") or None
        return cls(
            enabled=_env_flag("MILES_SESSION_TIERED_DECODE", "0"),
            max_fast_inflight=int(os.environ.get("MILES_SESSION_D_FAST_MAX_INFLIGHT", "64") or "64"),
            num_workers=max(1, int(os.environ.get("MILES_SESSION_NUM_WORKERS", "1") or "1")),
            max_fast_inflight_per_worker=_parse_optional_int("MILES_SESSION_D_FAST_MAX_INFLIGHT_PER_WORKER"),
            fill_fast_inflight=int(os.environ.get("MILES_SESSION_D_FAST_FILL_INFLIGHT", "0") or "0"),
            fill_fast_inflight_per_worker=_parse_optional_int("MILES_SESSION_D_FAST_FILL_INFLIGHT_PER_WORKER"),
            sprint_frac=float(os.environ.get("MILES_SESSION_TIERED_SPRINT_FRAC", "0.5")),
            aging_secs=float(os.environ.get("MILES_SESSION_TIERED_AGING_SECS", "900.0")),
            max_fast_priority=int(os.environ.get("MILES_SESSION_TIERED_MAX_PRIORITY", str(TIER_SPRINT))),
            low_values_first=_env_flag("MILES_SESSION_PRIORITY_LOW_VALUES_FIRST", "1"),
            fast_worker_idx=_parse_optional_int("MILES_SESSION_D_FAST_WORKER_IDX"),
            slow_worker_indices=_parse_optional_int_tuple("MILES_SESSION_D_SLOW_WORKER_INDICES"),
            autodetect=_env_flag("MILES_SESSION_TIERED_DECODE_AUTODETECT", "1"),
            autodetect_ttl_secs=float(os.environ.get("MILES_SESSION_TIERED_AUTODETECT_TTL_SECS", "30.0")),
            fast_backend_url=fast_url,
        )


class TieredDecodeLease:
    """In-flight slot lease for a single proxied decode request.

    Calling ``release()`` is idempotent and MUST happen in a ``finally`` block
    covering the full lifetime of the upstream request (including SSE streaming).
    """

    __slots__ = ("_router", "tier", "target_worker", "backend_url", "overflow", "_released")

    def __init__(
        self,
        router: TieredDecodeRouter | None,
        *,
        tier: str,
        target_worker: int | None = None,
        backend_url: str | None = None,
        overflow: bool = False,
    ) -> None:
        self._router = router
        self.tier = tier
        self.target_worker = target_worker
        self.backend_url = backend_url
        self.overflow = overflow
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._router is not None and self.tier == "fast":
            self._router._release_fast_slot()


_NOOP_LEASE = TieredDecodeLease(None, tier="default")


def _pick_slow_worker(session_id: str, slow_indices: tuple[int, ...]) -> int:
    if len(slow_indices) == 1:
        return slow_indices[0]
    digest = hashlib.blake2b(f"dslow:{session_id}".encode("utf-8"), digest_size=8).digest()
    return slow_indices[int.from_bytes(digest, "big") % len(slow_indices)]


class TieredDecodeRouter:
    """Per-worker tiered D-fast / D-slow admission controller & worker-index resolver."""

    def __init__(self, config: TieredDecodeConfig) -> None:
        self.config = config
        self._fast_inflight: int = 0
        self._fast_admitted: int = 0
        self._fast_fill_admitted: int = 0
        self._fast_overflow: int = 0
        self._slow_routed: int = 0

        # Active decode worker indices (in sglang_router available_decode_workers order).
        self._fast_idx: int = config.fast_worker_idx if config.fast_worker_idx is not None else 0
        self._slow_indices: tuple[int, ...] = (
            config.slow_worker_indices if config.slow_worker_indices is not None else (1,)
        )
        self._worker_urls: list[str] = []
        # In dual-backend mode or when autodetect is disabled, routing is immediately ready.
        self._topology_ready: bool = bool(config.fast_backend_url) or not config.autodetect
        self._topology_checked_at: float = 0.0

    @classmethod
    def from_env(cls) -> TieredDecodeRouter:
        return cls(TieredDecodeConfig.from_env())

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def fast_inflight(self) -> int:
        return self._fast_inflight

    @property
    def per_worker_cap(self) -> int:
        return self.config.per_worker_cap

    def worker_url_for_index(self, idx: int | None) -> str | None:
        if idx is None:
            return None
        if 0 <= idx < len(self._worker_urls) and self._worker_urls[idx]:
            return self._worker_urls[idx]
        return None

    def _release_fast_slot(self) -> None:
        if self._fast_inflight > 0:
            self._fast_inflight -= 1

    def is_fast_eligible(
        self,
        session,
        *,
        priority: int | None = None,
        now: float | None = None,
    ) -> bool:
        """Return True if this session/turn qualifies for D-fast acceleration."""
        cfg = self.config
        if priority is not None:
            if cfg.low_values_first:
                if int(priority) <= cfg.max_fast_priority:
                    return True
            else:
                if int(priority) >= (_MAX_TIER - cfg.max_fast_priority):
                    return True

        state = getattr(session, "priority_state", None)
        if state is None:
            return False

        if state.explicit_priority is not None:
            if cfg.low_values_first:
                return int(state.explicit_priority) <= cfg.max_fast_priority
            return int(state.explicit_priority) >= (_MAX_TIER - cfg.max_fast_priority)

        gsize = max(1, int(state.group_size))
        sprint_min = max(1, math.ceil(gsize * cfg.sprint_frac))
        if int(state.completed) >= sprint_min:
            return True

        if state.group_started_at is not None and cfg.aging_secs > 0:
            now_ts = time.time() if now is None else now
            age_secs = max(0.0, now_ts - float(state.group_started_at))
            if age_secs >= cfg.aging_secs:
                return True

        return False

    async def refresh_topology(self, backend, *, force: bool = False) -> None:
        """Discover healthy decode worker order & identify D-fast vs D-slow safely.

        Protects against two real PD failure modes:
          1. If fewer than 2 healthy decode workers exist, disables ``X-SMG-Target-Worker``
             so ``sglang_router`` falls back cleanly to ``X-SMG-Routing-Key`` (no HTTP 503
             ``TargetWorkerMiss``).
          2. Because ``ServerCell`` registers engines in startup-completion order, probes
             ``max_running_requests`` (via ``backend.list_decode_workers()``) to identify
             the low-concurrency ``D-fast`` worker index deterministically unless overridden
             by ``MILES_SESSION_D_FAST_WORKER_IDX``.
        """
        cfg = self.config
        if not cfg.enabled or cfg.fast_backend_url or not cfg.autodetect:
            return
        list_fn = getattr(backend, "list_decode_workers", None)
        if list_fn is None:
            # Mock / unit-test backend without worker discovery: use configured defaults.
            self._topology_ready = True
            return

        now = time.monotonic()
        if not force and self._topology_checked_at > 0 and (now - self._topology_checked_at) < cfg.autodetect_ttl_secs:
            return
        self._topology_checked_at = now

        try:
            workers = await list_fn()
        except Exception:
            logger.debug("[TIERED-DECODE] Failed to query decode workers; keeping previous topology", exc_info=True)
            return

        if not isinstance(workers, list) or len(workers) < 2:
            if self._topology_ready:
                logger.warning(
                    "[TIERED-DECODE] Only %d healthy decode worker(s) detected; pausing X-SMG-Target-Worker routing",
                    len(workers) if isinstance(workers, list) else 0,
                )
            self._topology_ready = False
            return

        n = len(workers)
        if cfg.fast_worker_idx is not None and 0 <= cfg.fast_worker_idx < n:
            fast_idx = cfg.fast_worker_idx
        else:
            # Lowest max_running_requests (then lowest cuda_graph_max_bs, then index 0) is D-fast.
            best_idx = 0
            best_key = (float("inf"), float("inf"), 0)
            for idx, w in enumerate(workers):
                max_reqs = w.get("max_running_requests")
                cg_bs = w.get("cuda_graph_max_bs")
                key = (
                    float(max_reqs) if max_reqs is not None else float("inf"),
                    float(cg_bs) if cg_bs is not None else float("inf"),
                    idx,
                )
                if key < best_key:
                    best_key = key
                    best_idx = idx
            fast_idx = best_idx

        if cfg.slow_worker_indices is not None:
            valid_slow = tuple(i for i in cfg.slow_worker_indices if 0 <= i < n and i != fast_idx)
            slow_indices = valid_slow or tuple(i for i in range(n) if i != fast_idx)
        else:
            slow_indices = tuple(i for i in range(n) if i != fast_idx)

        changed = (not self._topology_ready) or (fast_idx != self._fast_idx) or (slow_indices != self._slow_indices)
        self._fast_idx = fast_idx
        self._slow_indices = slow_indices
        self._worker_urls = [str(w.get("url") or "").rstrip("/") for w in workers]
        self._topology_ready = True
        if changed:
            logger.info(
                "[TIERED-DECODE] Active decode topology: n=%d D-fast=worker[%d](%s) D-slow=%s",
                n,
                fast_idx,
                workers[fast_idx].get("url", "?"),
                [f"worker[{i}]({workers[i].get('url', '?')})" for i in slow_indices],
            )

    def acquire(
        self,
        session_id: str,
        session,
        *,
        priority: int | None = None,
        now: float | None = None,
    ) -> TieredDecodeLease:
        """Atomically admit a turn to D-fast or route/overflow it to D-slow."""
        cfg = self.config
        if not cfg.enabled:
            return _NOOP_LEASE

        if not self._topology_ready:
            return _NOOP_LEASE

        eligible = self.is_fast_eligible(session, priority=priority, now=now)
        cap = self.per_worker_cap
        fill_cap = cfg.per_worker_fill_cap

        if eligible and self._fast_inflight < cap:
            self._fast_inflight += 1
            self._fast_admitted += 1
            if cfg.fast_backend_url:
                return TieredDecodeLease(self, tier="fast", backend_url=cfg.fast_backend_url)
            return TieredDecodeLease(self, tier="fast", target_worker=self._fast_idx)

        if not eligible and fill_cap > 0 and self._fast_inflight < fill_cap:
            self._fast_inflight += 1
            self._fast_fill_admitted += 1
            if cfg.fast_backend_url:
                return TieredDecodeLease(self, tier="fast", backend_url=cfg.fast_backend_url)
            return TieredDecodeLease(self, tier="fast", target_worker=self._fast_idx)

        overflow = eligible and self._fast_inflight >= cap
        if overflow:
            self._fast_overflow += 1
        else:
            self._slow_routed += 1

        if cfg.fast_backend_url:
            return TieredDecodeLease(self, tier="slow", backend_url=None, overflow=overflow)

        slow_idx = _pick_slow_worker(session_id, self._slow_indices)
        return TieredDecodeLease(self, tier="slow", target_worker=slow_idx, overflow=overflow)

    def stats(self) -> dict:
        return {
            "enabled": self.config.enabled,
            "mode": self.config.mode,
            "topology_ready": self._topology_ready,
            "fast_inflight": self._fast_inflight,
            "per_worker_cap": self.per_worker_cap,
            "per_worker_fill_cap": self.config.per_worker_fill_cap,
            "fast_worker_idx": self._fast_idx if not self.config.fast_backend_url else None,
            "slow_worker_indices": list(self._slow_indices) if not self.config.fast_backend_url else None,
            "fast_admitted": self._fast_admitted,
            "fast_fill_admitted": self._fast_fill_admitted,
            "fast_overflow": self._fast_overflow,
            "slow_routed": self._slow_routed,
        }
