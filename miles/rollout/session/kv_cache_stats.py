"""Per-inference-instance KV cache theoretical optimal vs actual hit-rate tracking.

Tracks two complementary ground-truth signals per inference worker:

1. **Theoretical Optimal KV Cache Hit Rate (Session-Server Ground Truth)**:
   On every completed LLM turn, computes the exact longest common prefix (LCP)
   between the current turn's ``prompt_token_ids`` and the same session's
   previous turn's full token sequence (``prev_prompt + prev_completion``):
   - Weight-version change (``curr_weight_version != prev_weight_version``):
     ``optimal_cached_tokens = 0``, all prompt tokens attributed to
     ``reason="weight_reset"``.
   - Turn 1 (no previous turn in session):
     ``optimal_cached_tokens = 0``, all prompt tokens attributed to
     ``reason="turn1"``.
   - Normal append (``lcp_len == len(prev_full_token_ids)``):
     ``optimal_cached_tokens = lcp_len``, remainder attributed to
     ``reason="append"``.
   - Auto-compact / history shrink / rewrite (``lcp_len < len(prev_full_token_ids)``):
     ``optimal_cached_tokens = lcp_len``, remainder attributed to
     ``reason="compact"``.

2. **Per-Request Exact Prefill & Decode Cached Tokens (From HTTP Response)**:
   Reads ``cached_tokens_details`` (from ``meta_info.cached_tokens_details`` or
   ``sglext.cached_tokens_details``):
   - Prefill workers (`role="prefill"`) ONLY accept explicit ``prefill_total``
     (plus ``prefill_device`` / ``prefill_host`` / ``prefill_storage``). They
     NEVER fall back to Decode's merged ``cached_tokens``, preventing Decode hits
     from masking Prefill misses!
   - Decode workers (`role="decode"`) read ``decode_total`` (falling back to
     response ``cached_tokens`` when unpatched).
   - Regular (non-PD) workers read response ``cached_tokens``.
   When present, this gives 1:1 request-matched numerator & denominator
   ``sum(resp_cached) / sum(prompt_tokens)`` directly comparable to
   ``sum(optimal_cached) / sum(prompt_tokens)``.

3. **Actual Engine KV Cache Hit Rate (Scraped from Worker ``/metrics``)**:
   Periodically scrapes each registered SGLang worker's ``/metrics`` endpoint
   for ``sglang:prompt_tokens_total``, ``sglang:cached_tokens_total``, and
   optional ``sglang:hicache_host_used_tokens`` (summed across all ``dp_rank``s),
   computing monotonic positive deltas cleanly across engine restarts and
   elastic PD role switches. Exposed as ``engine_actual_hit_rate`` (and used as
   ``actual_hit_rate`` whenever per-request same-role response truth is absent).
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

UNCACHEABLE_REASONS = ("turn1", "append", "compact", "weight_reset")


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _opt_nonneg_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def compute_lcp_len(
    a: Sequence[int] | bytes | bytearray,
    b: Sequence[int] | bytes | bytearray,
    *,
    block_size: int = 8192,
) -> int:
    """Compute exact longest common prefix length in token units.

    Supports both integer token-ID sequences (``list[int]``, ``array('i')``)
    and packed 4-byte int32 ``bytes`` / ``bytearray`` buffers:
    - For ``bytes``/``bytearray`` (4 bytes per token): uses C ``memcmp`` via
      slice equality + binary search (~0.1ms on 256K tokens).
    - For ``list[int]`` / sequences: uses cache-friendly block slice compare
      followed by binary search inside the first differing block (~1ms on 256K
      tokens, <0.05ms on typical 10K-30K token prompts).
    """
    if isinstance(a, (bytes, bytearray)) and isinstance(b, (bytes, bytearray)):
        m_bytes = len(a) if len(a) < len(b) else len(b)
        m_tokens = m_bytes // 4
        if m_tokens == 0 or a[:4] != b[:4]:
            return 0
        limit = m_tokens * 4
        if a[:limit] == b[:limit]:
            return m_tokens
        lo, hi = 0, m_tokens
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if a[lo * 4 : mid * 4] == b[lo * 4 : mid * 4]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    m = len(a) if len(a) < len(b) else len(b)
    if m == 0 or a[0] != b[0]:
        return 0
    if m <= block_size:
        if a[:m] == b[:m]:
            return m
        lo, hi = 0, m
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if a[lo:mid] == b[lo:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    pos = 0
    while pos + block_size <= m:
        if a[pos : pos + block_size] != b[pos : pos + block_size]:
            break
        pos += block_size
    if pos == m:
        return m
    end = pos + block_size if pos + block_size < m else m
    lo, hi = pos, end
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _str_lcp_len(a: str, b: str, *, block_size: int = 8192) -> int:
    m = len(a) if len(a) < len(b) else len(b)
    if m == 0 or a[0] != b[0]:
        return 0
    if a[:m] == b[:m]:
        return m
    pos = 0
    while pos + block_size <= m:
        if a[pos : pos + block_size] != b[pos : pos + block_size]:
            break
        pos += block_size
    end = pos + block_size if pos + block_size < m else m
    lo, hi = pos, end
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def parse_sglang_kv_metrics(metrics_text: str) -> dict[str, float | None]:
    """Parse SGLang ``/metrics`` Prometheus exposition text for KV cache metrics.

    Sums across all label sets (e.g. every ``dp_rank``). Returns:
      - ``prompt_tokens_total``: summed ``sglang:prompt_tokens_total`` (0.0 if absent)
      - ``cached_tokens_total``: summed ``sglang:cached_tokens_total`` (0.0 if absent)
      - ``hicache_host_used_tokens``: summed ``sglang:hicache_host_used_tokens`` or ``None`` if absent
    """
    prompt_total = 0.0
    cached_total = 0.0
    hicache_host_used = 0.0
    found_hicache = False

    for line in metrics_text.splitlines():
        if not line or line[0] == "#":
            continue
        brace_idx = line.find("{")
        ws_idx = line.find(" ")
        if ws_idx < 0:
            ws_idx = line.find("\t")
        if brace_idx >= 0 and (ws_idx < 0 or brace_idx < ws_idx):
            name = line[:brace_idx]
        elif ws_idx >= 0:
            name = line[:ws_idx]
        else:
            continue

        if name not in (
            "sglang:prompt_tokens_total",
            "sglang:cached_tokens_total",
            "sglang:hicache_host_used_tokens",
        ):
            continue

        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            val_token = parts[-1] if brace_idx < 0 else line[line.rfind("}") + 1 :].split()[0]
            val = float(val_token)
        except (ValueError, IndexError):
            continue
        if not math.isfinite(val):
            continue

        if name == "sglang:prompt_tokens_total":
            prompt_total += val
        elif name == "sglang:cached_tokens_total":
            cached_total += val
        elif name == "sglang:hicache_host_used_tokens":
            hicache_host_used += val
            found_hicache = True

    return {
        "prompt_tokens_total": prompt_total,
        "cached_tokens_total": cached_total,
        "hicache_host_used_tokens": hicache_host_used if found_hicache else None,
    }


def extract_resp_cached_tokens(response: dict[str, Any] | None) -> int | None:
    """Extract legacy/merged response-reported ``cached_tokens``."""
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        meta_info = choices[0].get("meta_info")
        if isinstance(meta_info, dict) and meta_info.get("cached_tokens") is not None:
            val = _opt_nonneg_int(meta_info["cached_tokens"])
            if val is not None:
                return val
    usage = response.get("usage")
    if isinstance(usage, dict):
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and details.get("cached_tokens") is not None:
            val = _opt_nonneg_int(details["cached_tokens"])
            if val is not None:
                return val
    return None


@dataclass(frozen=True)
class RespCachedDetails:
    """Per-side cached token counts parsed from an SGLang HTTP response."""

    prefill_total: int | None = None
    prefill_device: int | None = None
    prefill_host: int | None = None
    prefill_storage: int | None = None
    decode_total: int | None = None
    total_cached_tokens: int | None = None
    device: int | None = None
    host: int | None = None
    storage: int | None = None


def extract_resp_cached_details(response: dict[str, Any] | None) -> RespCachedDetails:
    """Extract separate Prefill and Decode cached token counts from an SGLang response.

    Checks ``choices[0].meta_info.cached_tokens_details`` and
    ``sglext.cached_tokens_details`` for PD-separated fields
    (``prefill_total``, ``prefill_device``, ``prefill_host``, ``prefill_storage``,
    ``decode_total``). Preserves explicit ``0`` values (e.g. ``prefill_total=0``
    when Prefill missed while Decode hit!).
    """
    if not isinstance(response, dict):
        return RespCachedDetails()

    details: dict[str, Any] | None = None
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        meta_info = choices[0].get("meta_info")
        if isinstance(meta_info, dict) and isinstance(meta_info.get("cached_tokens_details"), dict):
            details = meta_info["cached_tokens_details"]
    if details is None:
        sglext = response.get("sglext")
        if isinstance(sglext, dict) and isinstance(sglext.get("cached_tokens_details"), dict):
            details = sglext["cached_tokens_details"]

    total_cached = extract_resp_cached_tokens(response)
    if not isinstance(details, dict):
        return RespCachedDetails(
            decode_total=total_cached,
            total_cached_tokens=total_cached,
        )

    prefill_total = _opt_nonneg_int(details.get("prefill_total"))
    prefill_device = _opt_nonneg_int(details.get("prefill_device"))
    prefill_host = _opt_nonneg_int(details.get("prefill_host"))
    prefill_storage = _opt_nonneg_int(details.get("prefill_storage"))
    decode_total = _opt_nonneg_int(details.get("decode_total"))
    if decode_total is None:
        decode_total = total_cached

    return RespCachedDetails(
        prefill_total=prefill_total,
        prefill_device=prefill_device,
        prefill_host=prefill_host,
        prefill_storage=prefill_storage,
        decode_total=decode_total,
        total_cached_tokens=total_cached,
        device=_opt_nonneg_int(details.get("device")),
        host=_opt_nonneg_int(details.get("host")),
        storage=_opt_nonneg_int(details.get("storage")),
    )


def _safe_rate(num: float, den: float) -> float | None:
    if den <= 0:
        return None
    return num / den


def _fmt_pct(rate: float | None) -> str:
    if rate is None:
        return "N/A"
    return f"{rate * 100.0:.1f}%"


def _fmt_tokens(n: float) -> str:
    abs_n = abs(n)
    if abs_n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if abs_n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if abs_n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{int(round(n))}"


def _escape_prom_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


@dataclass
class TurnKVStats:
    """Computed ground-truth optimal KV cache breakdown for a single turn."""

    prompt_tokens: int
    optimal_cached_tokens: int
    uncacheable_turn1: int = 0
    uncacheable_append: int = 0
    uncacheable_compact: int = 0
    uncacheable_weight_reset: int = 0
    resp_cached_tokens: int | None = None
    resp_prefill_cached_tokens: int | None = None
    resp_prefill_device_tokens: int | None = None
    resp_prefill_host_tokens: int | None = None
    resp_prefill_storage_tokens: int | None = None
    resp_decode_cached_tokens: int | None = None
    reason: str = "append"

    @property
    def optimal_hit_rate(self) -> float | None:
        return _safe_rate(self.optimal_cached_tokens, self.prompt_tokens)


@dataclass
class _SessionKVState:
    prev_full_token_ids: list[int] | None = None
    prev_weight_version: str | None = None
    prev_full_text: str | None = None
    prev_token_count: int = 0


@dataclass
class _AggCounts:
    opt_prompt_tokens: int = 0
    opt_cached_tokens: int = 0
    uncacheable_turn1: int = 0
    uncacheable_append: int = 0
    uncacheable_compact: int = 0
    uncacheable_weight_reset: int = 0
    turns: int = 0
    resp_cached_tokens: int = 0
    resp_cached_prompt_tokens: int = 0
    resp_cached_device_tokens: int = 0
    resp_cached_host_tokens: int = 0
    resp_cached_storage_tokens: int = 0
    engine_prompt_tokens: float = 0.0
    engine_cached_tokens: float = 0.0

    def add_turn(
        self,
        turn: TurnKVStats,
        *,
        resp_cached: int | None = None,
        resp_device: int | None = None,
        resp_host: int | None = None,
        resp_storage: int | None = None,
    ) -> None:
        self.opt_prompt_tokens += turn.prompt_tokens
        self.opt_cached_tokens += turn.optimal_cached_tokens
        self.uncacheable_turn1 += turn.uncacheable_turn1
        self.uncacheable_append += turn.uncacheable_append
        self.uncacheable_compact += turn.uncacheable_compact
        self.uncacheable_weight_reset += turn.uncacheable_weight_reset
        self.turns += 1
        if resp_cached is not None:
            self.resp_cached_tokens += resp_cached
            self.resp_cached_prompt_tokens += turn.prompt_tokens
            if resp_device is not None:
                self.resp_cached_device_tokens += resp_device
            if resp_host is not None:
                self.resp_cached_host_tokens += resp_host
            if resp_storage is not None:
                self.resp_cached_storage_tokens += resp_storage

    def add_engine_delta(self, d_prompt: float, d_cached: float) -> None:
        self.engine_prompt_tokens += d_prompt
        self.engine_cached_tokens += d_cached

    def add_other(self, other: _AggCounts) -> None:
        self.opt_prompt_tokens += other.opt_prompt_tokens
        self.opt_cached_tokens += other.opt_cached_tokens
        self.uncacheable_turn1 += other.uncacheable_turn1
        self.uncacheable_append += other.uncacheable_append
        self.uncacheable_compact += other.uncacheable_compact
        self.uncacheable_weight_reset += other.uncacheable_weight_reset
        self.turns += other.turns
        self.resp_cached_tokens += other.resp_cached_tokens
        self.resp_cached_prompt_tokens += other.resp_cached_prompt_tokens
        self.resp_cached_device_tokens += other.resp_cached_device_tokens
        self.resp_cached_host_tokens += other.resp_cached_host_tokens
        self.resp_cached_storage_tokens += other.resp_cached_storage_tokens
        self.engine_prompt_tokens += other.engine_prompt_tokens
        self.engine_cached_tokens += other.engine_cached_tokens

    @property
    def engine_actual_hit_rate(self) -> float | None:
        return _safe_rate(self.engine_cached_tokens, self.engine_prompt_tokens)

    @property
    def resp_cached_hit_rate(self) -> float | None:
        return _safe_rate(self.resp_cached_tokens, self.resp_cached_prompt_tokens)

    @property
    def actual_hit_rate(self) -> float | None:
        """Best exact actual hit rate for this worker.

        Uses 1:1 request-matched same-role HTTP response truth (``prefill_total``
        on prefill workers, ``decode_total`` on decode workers) when present, and
        falls back to engine ``/metrics`` (``engine_actual_hit_rate``) otherwise.
        Never uses Decode's cached tokens on a Prefill worker.
        """
        resp_rate = self.resp_cached_hit_rate
        if resp_rate is not None:
            return resp_rate
        return self.engine_actual_hit_rate

    @property
    def optimal_hit_rate(self) -> float | None:
        return _safe_rate(self.opt_cached_tokens, self.opt_prompt_tokens)

    @property
    def hit_gap(self) -> float | None:
        opt = self.optimal_hit_rate
        act = self.actual_hit_rate
        if opt is None or act is None:
            return None
        return opt - act

    @property
    def engine_hit_gap(self) -> float | None:
        opt = self.optimal_hit_rate
        eng = self.engine_actual_hit_rate
        if opt is None or eng is None:
            return None
        return opt - eng

    def uncacheable_breakdown_dict(self) -> dict[str, Any]:
        den = self.opt_prompt_tokens
        return {
            "turn1_tokens": self.uncacheable_turn1,
            "append_tokens": self.uncacheable_append,
            "compact_tokens": self.uncacheable_compact,
            "weight_reset_tokens": self.uncacheable_weight_reset,
            "turn1_rate": _safe_rate(self.uncacheable_turn1, den),
            "append_rate": _safe_rate(self.uncacheable_append, den),
            "compact_rate": _safe_rate(self.uncacheable_compact, den),
            "weight_reset_rate": _safe_rate(self.uncacheable_weight_reset, den),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "actual_hit_rate": self.actual_hit_rate,
            "engine_actual_hit_rate": self.engine_actual_hit_rate,
            "optimal_hit_rate": self.optimal_hit_rate,
            "hit_gap": self.hit_gap,
            "engine_hit_gap": self.engine_hit_gap,
            "resp_cached_hit_rate": self.resp_cached_hit_rate,
            "opt_prompt_tokens": self.opt_prompt_tokens,
            "opt_cached_tokens": self.opt_cached_tokens,
            "engine_prompt_tokens": self.engine_prompt_tokens,
            "engine_cached_tokens": self.engine_cached_tokens,
            "resp_cached_tokens": self.resp_cached_tokens,
            "resp_cached_prompt_tokens": self.resp_cached_prompt_tokens,
            "resp_cached_device_tokens": self.resp_cached_device_tokens,
            "resp_cached_host_tokens": self.resp_cached_host_tokens,
            "resp_cached_storage_tokens": self.resp_cached_storage_tokens,
            "turns": self.turns,
            "uncacheable_breakdown": self.uncacheable_breakdown_dict(),
        }


@dataclass
class _WindowBucket:
    sec: int
    counts: _AggCounts = field(default_factory=_AggCounts)


@dataclass
class _WorkerKVStats:
    worker_url: str
    role: str
    cumulative: _AggCounts = field(default_factory=_AggCounts)
    buckets: deque[_WindowBucket] = field(default_factory=deque)
    hicache_host_used_tokens: float | None = None
    last_seen_at: float = 0.0

    def _bucket_for(self, now: float, window_secs: float) -> _AggCounts:
        sec = int(now)
        self._prune(now, window_secs)
        if self.buckets and self.buckets[-1].sec == sec:
            return self.buckets[-1].counts
        bucket = _WindowBucket(sec=sec)
        self.buckets.append(bucket)
        return bucket.counts

    def _prune(self, now: float, window_secs: float) -> None:
        cutoff = int(now) - max(1, int(math.ceil(window_secs)))
        while self.buckets and self.buckets[0].sec <= cutoff:
            self.buckets.popleft()

    def add_turn(
        self,
        turn: TurnKVStats,
        *,
        resp_cached: int | None = None,
        resp_device: int | None = None,
        resp_host: int | None = None,
        resp_storage: int | None = None,
        now: float,
        window_secs: float,
    ) -> None:
        self.cumulative.add_turn(
            turn,
            resp_cached=resp_cached,
            resp_device=resp_device,
            resp_host=resp_host,
            resp_storage=resp_storage,
        )
        self._bucket_for(now, window_secs).add_turn(
            turn,
            resp_cached=resp_cached,
            resp_device=resp_device,
            resp_host=resp_host,
            resp_storage=resp_storage,
        )
        self.last_seen_at = now

    def add_engine_delta(
        self,
        d_prompt: float,
        d_cached: float,
        *,
        hicache_host_used_tokens: float | None,
        now: float,
        window_secs: float,
    ) -> None:
        if d_prompt > 0 or d_cached > 0:
            self.cumulative.add_engine_delta(d_prompt, d_cached)
            self._bucket_for(now, window_secs).add_engine_delta(d_prompt, d_cached)
        if hicache_host_used_tokens is not None:
            self.hicache_host_used_tokens = hicache_host_used_tokens
        self.last_seen_at = now

    def window_counts(self, *, now: float, window_secs: float) -> _AggCounts:
        self._prune(now, window_secs)
        agg = _AggCounts()
        for b in self.buckets:
            agg.add_other(b.counts)
        return agg


class KVCacheStatsTracker:
    """Tracks per-worker optimal & actual KV cache hit rates across a SessionServer shard."""

    def __init__(
        self,
        *,
        instance_id: str | None = None,
        enabled: bool = True,
        log_interval_secs: float = 60.0,
        scrape_interval_secs: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.instance_id = instance_id
        self.enabled = enabled
        self.log_interval_secs = max(1.0, float(log_interval_secs))
        default_scrape = min(15.0, self.log_interval_secs)
        self.scrape_interval_secs = max(
            1.0,
            float(scrape_interval_secs) if scrape_interval_secs is not None else default_scrape,
        )
        self._clock = clock
        self._wall_clock = wall_clock

        self._sessions: dict[str, _SessionKVState] = {}
        self._workers: dict[tuple[str, str], _WorkerKVStats] = {}
        # Keyed by worker_url (NOT role) so elastic PD role switches keep a continuous
        # Prometheus counter baseline and never inject historical tokens from the old role.
        self._last_raw_engine_counters: dict[str, tuple[float, float]] = {}
        self._active_role_by_url: dict[str, str] = {}
        self._known_workers_by_role: dict[str, list[str]] = {}

    @classmethod
    def from_env(cls, *, instance_id: str | None = None) -> KVCacheStatsTracker:
        enabled = _env_flag("MILES_SESSION_KV_STATS_ENABLED", "1")
        log_interval = _env_float("MILES_SESSION_KV_STATS_LOG_INTERVAL_SECS", 60.0)
        raw_scrape = os.environ.get("MILES_SESSION_KV_STATS_SCRAPE_INTERVAL_SECS", "").strip()
        scrape_interval = float(raw_scrape) if raw_scrape else None
        return cls(
            instance_id=instance_id,
            enabled=enabled,
            log_interval_secs=log_interval,
            scrape_interval_secs=scrape_interval,
        )

    def _get_or_create_worker(self, worker_url: str, role: str) -> _WorkerKVStats:
        url = worker_url.rstrip("/") if worker_url else "unknown"
        norm_role = (role or "prefill").lower()
        key = (url, norm_role)
        stats = self._workers.get(key)
        if stats is None:
            stats = _WorkerKVStats(worker_url=url, role=norm_role, last_seen_at=self._clock())
            self._workers[key] = stats
        self._active_role_by_url[url] = norm_role
        return stats

    def update_known_workers(self, workers: Sequence[tuple[str, str]]) -> None:
        """Record latest live worker topology ``[(url, role), ...]`` from router ``/workers``."""
        by_role: dict[str, list[str]] = {}
        for raw_url, raw_role in workers:
            url = str(raw_url or "").rstrip("/")
            role = str(raw_role or "regular").lower()
            if not url:
                continue
            by_role.setdefault(role, [])
            if url not in by_role[role]:
                by_role[role].append(url)
            self._active_role_by_url[url] = role
        for role in by_role:
            by_role[role].sort()
        self._known_workers_by_role = by_role

    def known_workers_by_role(self) -> dict[str, list[str]]:
        return {role: list(urls) for role, urls in self._known_workers_by_role.items()}

    def remove_session(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def record_turn(
        self,
        *,
        session_id: str,
        prompt_token_ids: Sequence[int] | None,
        completion_token_ids: Sequence[int] | None = None,
        weight_version: str | None = None,
        resp_cached_tokens: int | None = None,
        resp_cached_details: RespCachedDetails | None = None,
        worker_url: str = "prefill_pool",
        role: str = "prefill",
        decode_worker_url: str | None = None,
        fallback_prompt_text: str | None = None,
        fallback_completion_text: str | None = None,
        fallback_prompt_tokens: int | None = None,
        now: float | None = None,
    ) -> TurnKVStats:
        """Compute exact theoretical optimal KV cache stats for one completed turn and attribute it."""
        ts = self._clock() if now is None else now
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionKVState()
            self._sessions[session_id] = state

        curr_wv = str(weight_version) if weight_version is not None else None
        weight_reset = (
            state.prev_weight_version is not None and curr_wv is not None and curr_wv != state.prev_weight_version
        )

        # Resolve per-side response cached counts cleanly without ever mixing Decode into Prefill.
        prefill_resp_cached: int | None = None
        prefill_resp_device: int | None = None
        prefill_resp_host: int | None = None
        prefill_resp_storage: int | None = None
        decode_resp_cached: int | None = None
        regular_resp_cached: int | None = resp_cached_tokens
        regular_resp_device: int | None = None
        regular_resp_host: int | None = None
        regular_resp_storage: int | None = None

        if resp_cached_details is not None:
            prefill_resp_cached = resp_cached_details.prefill_total
            prefill_resp_device = resp_cached_details.prefill_device
            prefill_resp_host = resp_cached_details.prefill_host
            prefill_resp_storage = resp_cached_details.prefill_storage
            decode_resp_cached = (
                resp_cached_details.decode_total
                if resp_cached_details.decode_total is not None
                else (
                    resp_cached_details.total_cached_tokens
                    if resp_cached_details.total_cached_tokens is not None
                    else resp_cached_tokens
                )
            )
            if regular_resp_cached is None:
                regular_resp_cached = resp_cached_details.total_cached_tokens
            regular_resp_device = resp_cached_details.device
            regular_resp_host = resp_cached_details.host
            regular_resp_storage = resp_cached_details.storage
        else:
            decode_resp_cached = resp_cached_tokens

        if prompt_token_ids is not None:
            prompt_tokens = len(prompt_token_ids)
            if state.prev_full_token_ids is None:
                turn = TurnKVStats(
                    prompt_tokens=prompt_tokens,
                    optimal_cached_tokens=0,
                    uncacheable_turn1=prompt_tokens,
                    resp_cached_tokens=regular_resp_cached,
                    resp_prefill_cached_tokens=prefill_resp_cached,
                    resp_prefill_device_tokens=prefill_resp_device,
                    resp_prefill_host_tokens=prefill_resp_host,
                    resp_prefill_storage_tokens=prefill_resp_storage,
                    resp_decode_cached_tokens=decode_resp_cached,
                    reason="turn1",
                )
            elif weight_reset:
                turn = TurnKVStats(
                    prompt_tokens=prompt_tokens,
                    optimal_cached_tokens=0,
                    uncacheable_weight_reset=prompt_tokens,
                    resp_cached_tokens=regular_resp_cached,
                    resp_prefill_cached_tokens=prefill_resp_cached,
                    resp_prefill_device_tokens=prefill_resp_device,
                    resp_prefill_host_tokens=prefill_resp_host,
                    resp_prefill_storage_tokens=prefill_resp_storage,
                    resp_decode_cached_tokens=decode_resp_cached,
                    reason="weight_reset",
                )
            else:
                lcp_len = compute_lcp_len(prompt_token_ids, state.prev_full_token_ids)
                uncacheable = prompt_tokens - lcp_len
                if lcp_len == len(state.prev_full_token_ids):
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=lcp_len,
                        uncacheable_append=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="append",
                    )
                else:
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=lcp_len,
                        uncacheable_compact=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="compact",
                    )

            full_tokens = list(prompt_token_ids)
            if completion_token_ids:
                full_tokens.extend(completion_token_ids)
            state.prev_full_token_ids = full_tokens
            state.prev_token_count = len(full_tokens)
        else:
            # Fallback estimation when exact prompt_token_ids are unavailable.
            if fallback_prompt_tokens is not None:
                prompt_tokens = max(0, int(fallback_prompt_tokens))
            elif fallback_prompt_text is not None:
                prompt_tokens = max(0, len(fallback_prompt_text) // 4)
            else:
                prompt_tokens = 0

            is_turn1 = state.prev_full_text is None and state.prev_token_count == 0
            if is_turn1:
                turn = TurnKVStats(
                    prompt_tokens=prompt_tokens,
                    optimal_cached_tokens=0,
                    uncacheable_turn1=prompt_tokens,
                    resp_cached_tokens=regular_resp_cached,
                    resp_prefill_cached_tokens=prefill_resp_cached,
                    resp_prefill_device_tokens=prefill_resp_device,
                    resp_prefill_host_tokens=prefill_resp_host,
                    resp_prefill_storage_tokens=prefill_resp_storage,
                    resp_decode_cached_tokens=decode_resp_cached,
                    reason="turn1",
                )
            elif weight_reset:
                turn = TurnKVStats(
                    prompt_tokens=prompt_tokens,
                    optimal_cached_tokens=0,
                    uncacheable_weight_reset=prompt_tokens,
                    resp_cached_tokens=regular_resp_cached,
                    resp_prefill_cached_tokens=prefill_resp_cached,
                    resp_prefill_device_tokens=prefill_resp_device,
                    resp_prefill_host_tokens=prefill_resp_host,
                    resp_prefill_storage_tokens=prefill_resp_storage,
                    resp_decode_cached_tokens=decode_resp_cached,
                    reason="weight_reset",
                )
            elif fallback_prompt_text is not None and state.prev_full_text is not None:
                char_lcp = _str_lcp_len(fallback_prompt_text, state.prev_full_text)
                if len(fallback_prompt_text) > 0 and fallback_prompt_tokens is not None:
                    est_lcp = min(prompt_tokens, int(round(prompt_tokens * (char_lcp / len(fallback_prompt_text)))))
                else:
                    est_lcp = min(prompt_tokens, char_lcp // 4)
                uncacheable = prompt_tokens - est_lcp
                if char_lcp == len(state.prev_full_text):
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=est_lcp,
                        uncacheable_append=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="append",
                    )
                else:
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=est_lcp,
                        uncacheable_compact=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="compact",
                    )
            else:
                est_lcp = min(prompt_tokens, state.prev_token_count)
                uncacheable = prompt_tokens - est_lcp
                if est_lcp == state.prev_token_count:
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=est_lcp,
                        uncacheable_append=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="append",
                    )
                else:
                    turn = TurnKVStats(
                        prompt_tokens=prompt_tokens,
                        optimal_cached_tokens=est_lcp,
                        uncacheable_compact=uncacheable,
                        resp_cached_tokens=regular_resp_cached,
                        resp_prefill_cached_tokens=prefill_resp_cached,
                        resp_prefill_device_tokens=prefill_resp_device,
                        resp_prefill_host_tokens=prefill_resp_host,
                        resp_prefill_storage_tokens=prefill_resp_storage,
                        resp_decode_cached_tokens=decode_resp_cached,
                        reason="compact",
                    )

            if fallback_prompt_text is not None:
                state.prev_full_text = fallback_prompt_text + (fallback_completion_text or "")
            comp_len = (
                len(completion_token_ids)
                if completion_token_ids is not None
                else (len(fallback_completion_text) // 4 if fallback_completion_text else 0)
            )
            state.prev_token_count = prompt_tokens + comp_len

        if curr_wv is not None:
            state.prev_weight_version = curr_wv

        norm_role = (role or "prefill").lower()
        primary_stats = self._get_or_create_worker(worker_url, norm_role)
        if norm_role == "prefill":
            # Strictly Prefill-side ground truth ONLY (never Decode cached_tokens!).
            primary_stats.add_turn(
                turn,
                resp_cached=prefill_resp_cached,
                resp_device=prefill_resp_device,
                resp_host=prefill_resp_host,
                resp_storage=prefill_resp_storage,
                now=ts,
                window_secs=self.log_interval_secs,
            )
        elif norm_role == "decode":
            primary_stats.add_turn(
                turn,
                resp_cached=decode_resp_cached,
                now=ts,
                window_secs=self.log_interval_secs,
            )
        else:
            primary_stats.add_turn(
                turn,
                resp_cached=regular_resp_cached,
                resp_device=regular_resp_device,
                resp_host=regular_resp_host,
                resp_storage=regular_resp_storage,
                now=ts,
                window_secs=self.log_interval_secs,
            )

        if decode_worker_url:
            norm_decode = decode_worker_url.rstrip("/")
            if norm_decode and norm_decode != primary_stats.worker_url:
                decode_stats = self._get_or_create_worker(norm_decode, "decode")
                decode_stats.add_turn(
                    turn,
                    resp_cached=decode_resp_cached,
                    now=ts,
                    window_secs=self.log_interval_secs,
                )

        return turn

    def record_engine_metrics(
        self,
        workers_metrics: Sequence[dict[str, Any]],
        *,
        now: float | None = None,
    ) -> None:
        """Ingest scraped worker ``/metrics`` samples and update rolling + cumulative counters.

        Each item in *workers_metrics* should have:
        ``{"url": str, "role": str, "prompt_tokens_total": float,
           "cached_tokens_total": float, "hicache_host_used_tokens": float | None}``.
        """
        ts = self._clock() if now is None else now
        live_pairs: list[tuple[str, str]] = []
        for entry in workers_metrics:
            url = str(entry.get("url") or "").rstrip("/")
            role = str(entry.get("role") or "regular").lower()
            if not url:
                continue
            live_pairs.append((url, role))

            raw_prompt = max(0.0, float(entry.get("prompt_tokens_total") or 0.0))
            raw_cached = max(0.0, float(entry.get("cached_tokens_total") or 0.0))
            hicache_used = entry.get("hicache_host_used_tokens")
            if hicache_used is not None:
                hicache_used = float(hicache_used)

            wstats = self._get_or_create_worker(url, role)
            prev = self._last_raw_engine_counters.get(url)
            if prev is None:
                # First observation for this engine: establish baseline so cumulative counters
                # measure tokens processed since this SessionServer started observing the worker.
                self._last_raw_engine_counters[url] = (raw_prompt, raw_cached)
                wstats.add_engine_delta(
                    0.0,
                    0.0,
                    hicache_host_used_tokens=hicache_used,
                    now=ts,
                    window_secs=self.log_interval_secs,
                )
                continue

            prev_prompt, prev_cached = prev
            if raw_prompt < prev_prompt:
                # Monotonic counter dropped -> engine restarted.
                d_prompt = raw_prompt
                d_cached = raw_cached
            elif raw_cached < prev_cached:
                d_prompt = raw_prompt - prev_prompt
                d_cached = raw_cached
            else:
                d_prompt = raw_prompt - prev_prompt
                d_cached = raw_cached - prev_cached

            self._last_raw_engine_counters[url] = (raw_prompt, raw_cached)
            wstats.add_engine_delta(
                d_prompt,
                d_cached,
                hicache_host_used_tokens=hicache_used,
                now=ts,
                window_secs=self.log_interval_secs,
            )

        if live_pairs:
            self.update_known_workers(live_pairs)

    def _sorted_workers(self) -> list[_WorkerKVStats]:
        role_order = {"prefill": 0, "regular": 1, "decode": 2}
        return sorted(
            self._workers.values(),
            key=lambda w: (role_order.get(w.role, 3), w.worker_url),
        )

    def snapshot_dict(self, *, now: float | None = None) -> dict[str, Any]:
        """Build the JSON payload for ``GET /kv_cache_stats``."""
        ts = self._clock() if now is None else now
        workers_list = self._sorted_workers()

        url_counts: dict[str, int] = {}
        for w in workers_list:
            url_counts[w.worker_url] = url_counts.get(w.worker_url, 0) + 1

        workers_map: dict[str, dict[str, Any]] = {}
        for w in workers_list:
            win = w.window_counts(now=ts, window_secs=self.log_interval_secs)
            win_dict = win.to_dict()
            cum_dict = w.cumulative.to_dict()
            entry = {
                "worker_url": w.worker_url,
                "role": w.role,
                "window": win_dict,
                "cumulative": cum_dict,
                "uncacheable_breakdown": win_dict["uncacheable_breakdown"],
                "resp_cached_hit_rate": win_dict["resp_cached_hit_rate"],
                "engine_actual_hit_rate": win_dict["engine_actual_hit_rate"],
                "hicache_host_used_tokens": w.hicache_host_used_tokens,
            }
            if url_counts[w.worker_url] == 1 or self._active_role_by_url.get(w.worker_url) == w.role:
                key = w.worker_url
            else:
                key = f"{w.worker_url} ({w.role})"
            workers_map[key] = entry

        return {
            "instance_id": self.instance_id,
            "window_secs": self.log_interval_secs,
            "timestamp": self._wall_clock(),
            "active_sessions": len(self._sessions),
            "workers": workers_map,
        }

    def render_prometheus(self, *, now: float | None = None) -> str:
        """Render Prometheus text exposition format (0.0.4) for ``GET /metrics``."""
        ts = self._clock() if now is None else now
        workers_list = self._sorted_workers()
        win_by_key = {
            (w.worker_url, w.role): w.window_counts(now=ts, window_secs=self.log_interval_secs) for w in workers_list
        }

        lines: list[str] = []

        def _append_family(name: str, mtype: str, help_text: str, samples: list[str]) -> None:
            lines.append(f"# HELP {name} {help_text}")
            lines.append(f"# TYPE {name} {mtype}")
            lines.extend(samples)

        def _lbl(**kwargs: str) -> str:
            parts = [f'{k}="{_escape_prom_label(v)}"' for k, v in kwargs.items()]
            return "{" + ",".join(parts) + "}"

        actual_samples: list[str] = []
        engine_actual_samples: list[str] = []
        optimal_samples: list[str] = []
        gap_samples: list[str] = []
        resp_samples: list[str] = []
        resp_cached_tok_samples: list[str] = []
        resp_tier_tok_samples: list[str] = []
        opt_prompt_samples: list[str] = []
        opt_cached_samples: list[str] = []
        uncacheable_samples: list[str] = []
        eng_prompt_samples: list[str] = []
        eng_cached_samples: list[str] = []
        turns_samples: list[str] = []
        hicache_samples: list[str] = []

        for w in workers_list:
            win = win_by_key[(w.worker_url, w.role)]
            cum = w.cumulative
            base_lbl = _lbl(worker_url=w.worker_url, role=w.role)

            for win_name, agg in (("window", win), ("cumulative", cum)):
                w_lbl = _lbl(worker_url=w.worker_url, role=w.role, window=win_name)
                if agg.actual_hit_rate is not None:
                    actual_samples.append(f"miles_session_worker_kv_cache_actual_hit_rate{w_lbl} {agg.actual_hit_rate:.6f}")
                if agg.engine_actual_hit_rate is not None:
                    engine_actual_samples.append(
                        f"miles_session_worker_kv_cache_engine_actual_hit_rate{w_lbl} {agg.engine_actual_hit_rate:.6f}"
                    )
                if agg.optimal_hit_rate is not None:
                    optimal_samples.append(
                        f"miles_session_worker_kv_cache_optimal_hit_rate{w_lbl} {agg.optimal_hit_rate:.6f}"
                    )
                if agg.hit_gap is not None:
                    gap_samples.append(f"miles_session_worker_kv_cache_hit_gap{w_lbl} {agg.hit_gap:.6f}")
                if agg.resp_cached_hit_rate is not None:
                    resp_samples.append(
                        f"miles_session_worker_resp_cached_hit_rate{w_lbl} {agg.resp_cached_hit_rate:.6f}"
                    )

            opt_prompt_samples.append(f"miles_session_worker_optimal_prompt_tokens_total{base_lbl} {cum.opt_prompt_tokens}")
            opt_cached_samples.append(f"miles_session_worker_optimal_cached_tokens_total{base_lbl} {cum.opt_cached_tokens}")
            resp_cached_tok_samples.append(
                f"miles_session_worker_resp_cached_tokens_total{base_lbl} {cum.resp_cached_tokens}"
            )
            if cum.resp_cached_prompt_tokens > 0 and (
                cum.resp_cached_device_tokens > 0
                or cum.resp_cached_host_tokens > 0
                or cum.resp_cached_storage_tokens > 0
            ):
                for tier, tval in (
                    ("device", cum.resp_cached_device_tokens),
                    ("host", cum.resp_cached_host_tokens),
                    ("storage", cum.resp_cached_storage_tokens),
                ):
                    t_lbl = _lbl(worker_url=w.worker_url, role=w.role, tier=tier)
                    resp_tier_tok_samples.append(
                        f"miles_session_worker_resp_cached_tier_tokens_total{t_lbl} {tval}"
                    )
            for reason, val in (
                ("turn1", cum.uncacheable_turn1),
                ("append", cum.uncacheable_append),
                ("compact", cum.uncacheable_compact),
                ("weight_reset", cum.uncacheable_weight_reset),
            ):
                r_lbl = _lbl(worker_url=w.worker_url, role=w.role, reason=reason)
                uncacheable_samples.append(f"miles_session_worker_uncacheable_tokens_total{r_lbl} {val}")
            eng_prompt_samples.append(
                f"miles_session_worker_engine_prompt_tokens_total{base_lbl} {cum.engine_prompt_tokens:.0f}"
            )
            eng_cached_samples.append(
                f"miles_session_worker_engine_cached_tokens_total{base_lbl} {cum.engine_cached_tokens:.0f}"
            )
            turns_samples.append(f"miles_session_worker_turns_total{base_lbl} {cum.turns}")
            if w.hicache_host_used_tokens is not None:
                hicache_samples.append(
                    f"miles_session_worker_hicache_host_used_tokens{base_lbl} {w.hicache_host_used_tokens:.0f}"
                )

        _append_family(
            "miles_session_worker_kv_cache_actual_hit_rate",
            "gauge",
            "Actual KV cache hit rate (per-request same-role response truth when available, else engine /metrics).",
            actual_samples,
        )
        _append_family(
            "miles_session_worker_kv_cache_engine_actual_hit_rate",
            "gauge",
            "Actual KV cache hit rate scraped directly from each inference engine /metrics (cross-check).",
            engine_actual_samples,
        )
        _append_family(
            "miles_session_worker_kv_cache_optimal_hit_rate",
            "gauge",
            "Theoretical optimal KV cache hit rate computed from exact per-session token LCP.",
            optimal_samples,
        )
        _append_family(
            "miles_session_worker_kv_cache_hit_gap",
            "gauge",
            "Gap between theoretical optimal and actual KV cache hit rate (optimal - actual).",
            gap_samples,
        )
        _append_family(
            "miles_session_worker_optimal_prompt_tokens_total",
            "counter",
            "Cumulative prompt tokens observed by this SessionServer shard for each worker.",
            opt_prompt_samples,
        )
        _append_family(
            "miles_session_worker_optimal_cached_tokens_total",
            "counter",
            "Cumulative theoretically cacheable prefix tokens observed by this SessionServer shard.",
            opt_cached_samples,
        )
        _append_family(
            "miles_session_worker_uncacheable_tokens_total",
            "counter",
            "Cumulative theoretically uncacheable prompt tokens broken down by reason.",
            uncacheable_samples,
        )
        _append_family(
            "miles_session_worker_engine_prompt_tokens_total",
            "counter",
            "Cumulative prompt tokens reported by each inference engine /metrics since start.",
            eng_prompt_samples,
        )
        _append_family(
            "miles_session_worker_engine_cached_tokens_total",
            "counter",
            "Cumulative cached tokens reported by each inference engine /metrics since start.",
            eng_cached_samples,
        )
        _append_family(
            "miles_session_worker_resp_cached_hit_rate",
            "gauge",
            "Per-request HTTP response cached_tokens / prompt_tokens (prefill_total for prefill, decode_total for decode).",
            resp_samples,
        )
        _append_family(
            "miles_session_worker_resp_cached_tokens_total",
            "counter",
            "Cumulative per-request HTTP response cached tokens attributed to each worker.",
            resp_cached_tok_samples,
        )
        if resp_tier_tok_samples:
            _append_family(
                "miles_session_worker_resp_cached_tier_tokens_total",
                "counter",
                "Cumulative per-request HTTP response cached tokens broken down by cache tier (device/host/storage).",
                resp_tier_tok_samples,
            )
        _append_family(
            "miles_session_worker_turns_total",
            "counter",
            "Cumulative completed LLM turns attributed to each worker by this SessionServer shard.",
            turns_samples,
        )
        if hicache_samples:
            _append_family(
                "miles_session_worker_hicache_host_used_tokens",
                "gauge",
                "Current HiCache host RAM used tokens scraped from each inference engine.",
                hicache_samples,
            )

        return "\n".join(lines) + "\n"

    def format_log_lines(self, *, now: float | None = None) -> list[str]:
        """Format compact ``[SESSION-KV-CACHE]`` log lines for every worker with traffic > 0 in window."""
        ts = self._clock() if now is None else now
        win_label = f"{int(round(self.log_interval_secs))}s"
        lines: list[str] = []
        for w in self._sorted_workers():
            win = w.window_counts(now=ts, window_secs=self.log_interval_secs)
            if win.opt_prompt_tokens <= 0 and win.engine_prompt_tokens <= 0:
                continue
            cum = w.cumulative
            ub = win.uncacheable_breakdown_dict()
            extra_parts: list[str] = []
            if win.resp_cached_hit_rate is not None and win.engine_actual_hit_rate is not None:
                extra_parts.append(f"engine_actual={_fmt_pct(win.engine_actual_hit_rate)}")
            if win.resp_cached_prompt_tokens > 0 and (
                win.resp_cached_device_tokens > 0
                or win.resp_cached_host_tokens > 0
                or win.resp_cached_storage_tokens > 0
            ):
                dev_r = _safe_rate(win.resp_cached_device_tokens, win.resp_cached_prompt_tokens)
                host_r = _safe_rate(win.resp_cached_host_tokens, win.resp_cached_prompt_tokens)
                tier_str = f"tier(dev={_fmt_pct(dev_r)} host={_fmt_pct(host_r)}"
                if win.resp_cached_storage_tokens > 0:
                    st_r = _safe_rate(win.resp_cached_storage_tokens, win.resp_cached_prompt_tokens)
                    tier_str += f" storage={_fmt_pct(st_r)}"
                tier_str += ")"
                extra_parts.append(tier_str)
            if w.hicache_host_used_tokens is not None:
                extra_parts.append(f"hicache_host={_fmt_tokens(w.hicache_host_used_tokens)}")
            if self.instance_id:
                extra_parts.append(f"shard={self.instance_id}")
            extra_suffix = (" | " + " ".join(extra_parts)) if extra_parts else ""
            lines.append(
                f"[SESSION-KV-CACHE] worker={w.worker_url} role={w.role} | "
                f"win({win_label}): actual={_fmt_pct(win.actual_hit_rate)} "
                f"optimal={_fmt_pct(win.optimal_hit_rate)} gap={_fmt_pct(win.hit_gap)} "
                f"(opt_prompt={_fmt_tokens(win.opt_prompt_tokens)} "
                f"engine_prompt={_fmt_tokens(win.engine_prompt_tokens)} turns={win.turns} | "
                f"uncacheable: turn1={_fmt_pct(ub['turn1_rate'])} append={_fmt_pct(ub['append_rate'])} "
                f"compact={_fmt_pct(ub['compact_rate'])} wver={_fmt_pct(ub['weight_reset_rate'])}) | "
                f"cum: actual={_fmt_pct(cum.actual_hit_rate)} "
                f"optimal={_fmt_pct(cum.optimal_hit_rate)} gap={_fmt_pct(cum.hit_gap)}"
                f"{extra_suffix}"
            )
        return lines

    def log_summary(self, log: logging.Logger, *, now: float | None = None) -> list[str]:
        lines = self.format_log_lines(now=now)
        for line in lines:
            log.info("%s", line)
        return lines
