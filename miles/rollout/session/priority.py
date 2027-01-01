"""4-tier dynamic request priority scheduling for Miles SessionServer + SGLang.

When ``MILES_SESSION_DYNAMIC_PRIORITY=1`` is enabled (together with SGLang's
``--enable-priority-scheduling --schedule-low-priority-values-first``), each
session tracks its rollout group's live completion count, lane (ultra-long vs
normal), and active age, and injects an integer ``"priority"`` field into
outbound ``/v1/chat/completions`` JSON bodies (forwarded natively by
``sglang_router`` to SGLang ``GenerateReqInput.priority``).

Tier definitions (with ``schedule_low_priority_values_first=True``, lower = higher):
  - Tier 0 (Sprint): group has >= 5/8 samples completed (finish group ASAP).
  - Tier 1 (Aging / Anti-stale): group has >= 2/8 samples completed OR active age > 20 min.
  - Tier 2 (Active): normal in-progress groups (1/8 completed, or medium/short tasks).
  - Tier 3 (Background): newly launched 0/8 ultra-long tasks (age <= 20 min).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from miles.utils.http_utils import post

logger = logging.getLogger(__name__)

TIER_SPRINT = 0
TIER_AGING = 1
TIER_ACTIVE = 2
TIER_BACKGROUND = 3
_MAX_TIER = TIER_BACKGROUND


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class DynamicPriorityConfig:
    enabled: bool = False
    aging_secs: float = 1200.0
    sprint_frac: float = 5.0 / 8.0
    aging_frac: float = 2.0 / 8.0
    low_values_first: bool = True

    @classmethod
    def from_env(cls) -> DynamicPriorityConfig:
        return cls(
            enabled=_env_flag("MILES_SESSION_DYNAMIC_PRIORITY", "0"),
            aging_secs=float(os.environ.get("MILES_SESSION_PRIORITY_AGING_SECS", "1200.0")),
            sprint_frac=float(os.environ.get("MILES_SESSION_PRIORITY_SPRINT_FRAC", str(5.0 / 8.0))),
            aging_frac=float(os.environ.get("MILES_SESSION_PRIORITY_AGING_FRAC", str(2.0 / 8.0))),
            low_values_first=_env_flag("MILES_SESSION_PRIORITY_LOW_VALUES_FIRST", "1"),
        )


def compute_dynamic_priority(
    *,
    completed: int,
    group_size: int,
    is_long: bool,
    age_secs: float,
    config: DynamicPriorityConfig | None = None,
    aging_secs: float | None = None,
    low_values_first: bool | None = None,
) -> int:
    """Compute the 4-tier SGLang priority integer for a session in an active group."""
    cfg = config or DynamicPriorityConfig(enabled=True)
    eff_aging_secs = cfg.aging_secs if aging_secs is None else float(aging_secs)
    eff_low_first = cfg.low_values_first if low_values_first is None else bool(low_values_first)

    gsize = max(1, int(group_size))
    done = max(0, int(completed))
    sprint_min = max(1, math.ceil(gsize * cfg.sprint_frac))
    aging_min = max(1, math.ceil(gsize * cfg.aging_frac))

    if done >= sprint_min:
        tier = TIER_SPRINT
    elif done >= aging_min or float(age_secs) > eff_aging_secs:
        tier = TIER_AGING
    elif done == 0 and bool(is_long):
        tier = TIER_BACKGROUND
    else:
        tier = TIER_ACTIVE

    return tier if eff_low_first else (_MAX_TIER - tier)


@dataclass
class SessionPriorityState:
    """Server-side per-session priority state stored on SessionState / SessionStateV2."""

    group_size: int = 8
    is_long: bool = False
    group_started_at: float | None = None
    completed: int = 0
    explicit_priority: int | None = None

    def resolve(self, config: DynamicPriorityConfig, *, now: float | None = None) -> int | None:
        if not config.enabled:
            return None
        if self.explicit_priority is not None:
            return int(self.explicit_priority)
        now_ts = time.time() if now is None else now
        age_secs = max(0.0, now_ts - self.group_started_at) if self.group_started_at is not None else 0.0
        return compute_dynamic_priority(
            completed=self.completed,
            group_size=self.group_size,
            is_long=self.is_long,
            age_secs=age_secs,
            config=config,
        )

    def update(
        self,
        *,
        completed: int | None = None,
        is_long: bool | None = None,
        group_size: int | None = None,
        group_started_at: float | None = None,
        explicit_priority: int | None = None,
        clear_explicit_priority: bool = False,
    ) -> None:
        if completed is not None:
            self.completed = max(self.completed, int(completed))
        if is_long is not None:
            self.is_long = bool(is_long)
        if group_size is not None:
            self.group_size = max(1, int(group_size))
        if group_started_at is not None:
            self.group_started_at = float(group_started_at)
        if clear_explicit_priority:
            self.explicit_priority = None
        elif explicit_priority is not None:
            self.explicit_priority = int(explicit_priority)


# ---------------------------------------------------------------------------
# Driver-side (RolloutExecutor) group tracker -> pushes sibling completions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastCohortConfig:
    """Rolling global fast-cohort coordinator config (zero hardcoded task priors).

    When ``target_trajs > 0`` (via ``MILES_SESSION_FAST_COHORT_TARGET_TRAJS``),
    the RolloutExecutor dynamically ranks all active groups by estimated full-group
    remaining completion time, promotes Top-K whole groups to ``priority=0`` up to
    ``target_trajs`` healthy unfinished trajectories (e.g. ~104 to saturate a 96-slot
    ``D-fast`` pool at ~91% LLM ratio), and actively demotes groups that fall out
    of Top-K back to ``priority=1`` — with minimum residency and hysteresis margins
    for scheduling stability.
    """

    target_trajs: int = 0
    rebalance_interval_secs: float = 15.0
    min_hold_secs: float = 180.0
    hysteresis_ratio: float = 0.85
    hysteresis_min_secs: float = 60.0
    stuck_multiplier: float = 2.5
    stuck_min_secs: float = 1200.0
    ema_alpha: float = 0.3
    fast_tok_per_sec: float = 145.0
    default_unseen_secs: float = 1200.0
    stats_path: str = ""

    @property
    def enabled(self) -> bool:
        return self.target_trajs > 0

    @classmethod
    def from_env(cls) -> FastCohortConfig:
        return cls(
            target_trajs=int(os.environ.get("MILES_SESSION_FAST_COHORT_TARGET_TRAJS", "0")),
            rebalance_interval_secs=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_REBALANCE_SECS", "15.0")
            ),
            min_hold_secs=float(os.environ.get("MILES_SESSION_FAST_COHORT_MIN_HOLD_SECS", "180.0")),
            hysteresis_ratio=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_HYSTERESIS_RATIO", "0.85")
            ),
            hysteresis_min_secs=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_HYSTERESIS_MIN_SECS", "60.0")
            ),
            stuck_multiplier=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_STUCK_MULT", "2.5")
            ),
            stuck_min_secs=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_STUCK_MIN_SECS", "1200.0")
            ),
            ema_alpha=float(os.environ.get("MILES_SESSION_FAST_COHORT_EMA_ALPHA", "0.3")),
            fast_tok_per_sec=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_FAST_TPS", "145.0")
            ),
            default_unseen_secs=float(
                os.environ.get("MILES_SESSION_FAST_COHORT_DEFAULT_SECS", "1200.0")
            ),
            stats_path=os.environ.get("MILES_SESSION_FAST_COHORT_STATS_PATH", "").strip(),
        )


@dataclass
class EmpiricalTaskStat:
    """Hardware-invariant empirical task statistics learned purely from completed runs."""

    ema_elapsed_secs: float
    ema_tokens: float = 0.0
    ema_sandbox_secs: float = 0.0
    count: int = 1


@dataclass
class GroupPriorityTracker:
    """Tracks sibling completion count & live session URLs for one rollout group."""

    group_size: int
    is_long: bool = False
    started_at: float = field(default_factory=time.time)
    completed: int = 0
    task_id: str | None = None
    # session_id -> session_server_base_url (e.g. "http://127.0.0.1:18100")
    active_sessions: dict[str, str] = field(default_factory=dict)
    session_started_at: dict[str, float] = field(default_factory=dict)
    session_pushed_priority: dict[str, int] = field(default_factory=dict)
    completed_durations: list[float] = field(default_factory=list)
    in_fast_cohort: bool = False
    promoted_at: float | None = None
    _pending_tasks: set[asyncio.Task] = field(default_factory=set, repr=False, compare=False)

    def initial_create_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "priority_group_size": self.group_size,
            "priority_is_long": self.is_long,
            "priority_group_started_at": self.started_at,
            "priority_completed": self.completed,
        }
        coord = get_fast_cohort_coordinator()
        if coord is not None and coord.config.enabled:
            fields["priority"] = TIER_SPRINT if self.in_fast_cohort else (
                TIER_BACKGROUND if self.is_long else TIER_AGING
            )
        return fields

    def register_session(self, session_url: str, session_id: str, *, now: float | None = None) -> None:
        self.active_sessions[session_id] = session_url.rstrip("/")
        self.session_started_at[session_id] = time.time() if now is None else float(now)
        coord = get_fast_cohort_coordinator()
        if coord is not None and coord.config.enabled:
            init_prio = TIER_SPRINT if self.in_fast_cohort else (
                TIER_BACKGROUND if self.is_long else TIER_AGING
            )
            self.session_pushed_priority[session_id] = init_prio

    def unregister_session(self, session_id: str) -> None:
        self.active_sessions.pop(session_id, None)
        self.session_started_at.pop(session_id, None)
        self.session_pushed_priority.pop(session_id, None)

    def on_sample_done(
        self,
        *,
        config: DynamicPriorityConfig | None = None,
        elapsed_secs: float | None = None,
        now: float | None = None,
    ) -> None:
        cfg = config or DynamicPriorityConfig.from_env()
        self.completed += 1
        now_ts = time.time() if now is None else float(now)
        dur = (
            max(1.0, float(elapsed_secs))
            if elapsed_secs is not None
            else max(1.0, now_ts - self.started_at)
        )
        self.completed_durations.append(dur)

        coord = get_fast_cohort_coordinator()
        if coord is not None and coord.config.enabled:
            coord.rebalance(now=now_ts, force=True)
            return

        if not cfg.enabled or not self.active_sessions:
            return
        targets = list(self.active_sessions.items())
        completed_val = self.completed
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        for sid, base_url in targets:
            task = loop.create_task(self._push_priority_update(base_url, sid, completed_val))
            self._pending_tasks.add(task)
            task.add_done_callback(self._pending_tasks.discard)

    def push_explicit_priority(self, session_id: str, priority: int) -> bool:
        """Push an explicit priority update to a live session if it actually changed."""
        base_url = self.active_sessions.get(session_id)
        if base_url is None:
            return False
        if self.session_pushed_priority.get(session_id) == priority:
            return False
        self.session_pushed_priority[session_id] = priority
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return True
        task = loop.create_task(
            self._push_explicit_priority_update(base_url, session_id, self.completed, priority)
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return True

    @staticmethod
    async def _push_priority_update(base_url: str, session_id: str, completed: int) -> None:
        try:
            await post(f"{base_url}/sessions/{session_id}/priority", {"completed": completed}, action="post")
        except Exception:
            # Best-effort: sibling session may have already finished/deleted (404).
            logger.debug("Priority update skipped for session %s (completed=%d)", session_id, completed)

    @staticmethod
    async def _push_explicit_priority_update(
        base_url: str, session_id: str, completed: int, priority: int
    ) -> None:
        try:
            await post(
                f"{base_url}/sessions/{session_id}/priority",
                {"completed": completed, "priority": int(priority)},
                action="post",
            )
        except Exception:
            logger.debug(
                "Explicit priority update skipped for session %s (priority=%d)", session_id, priority
            )


class FastCohortCoordinator:
    """Dynamically maintains a stable Top-K fast cohort (`priority=0`) across active groups.

    Ranks active groups by estimated full-group remaining completion time using ONLY
    live progress and empirical completed rollout records (no hardcoded task priors),
    promotes Top-K whole groups up to ``config.target_trajs`` healthy unfinished
    trajectories, and actively demotes displaced groups back to normal priority.
    """

    def __init__(self, config: FastCohortConfig) -> None:
        self.config = config
        self.active_trackers: list[GroupPriorityTracker] = []
        self.empirical_stats: dict[str, EmpiricalTaskStat] = {}
        self._last_rebalance_ts: float = 0.0
        self._periodic_task: asyncio.Task | None = None
        if config.stats_path:
            self._load_stats(config.stats_path)

    def _load_stats(self, path: str) -> None:
        try:
            p = Path(path)
            if not p.is_file():
                return
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return
            for tid, item in raw.items():
                if not isinstance(item, dict):
                    continue
                self.empirical_stats[str(tid)] = EmpiricalTaskStat(
                    ema_elapsed_secs=float(item.get("ema_elapsed_secs", 0.0)),
                    ema_tokens=float(item.get("ema_tokens", 0.0)),
                    ema_sandbox_secs=float(item.get("ema_sandbox_secs", 0.0)),
                    count=max(1, int(item.get("count", 1))),
                )
            logger.info(
                "[FAST-COHORT] Loaded empirical task stats for %d tasks from %s",
                len(self.empirical_stats),
                path,
            )
        except Exception:
            logger.warning("[FAST-COHORT] Failed to load stats from %s", path, exc_info=True)

    def _save_stats(self) -> None:
        if not self.config.stats_path:
            return
        try:
            p = Path(self.config.stats_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                tid: {
                    "ema_elapsed_secs": round(st.ema_elapsed_secs, 2),
                    "ema_tokens": round(st.ema_tokens, 1),
                    "ema_sandbox_secs": round(st.ema_sandbox_secs, 2),
                    "count": st.count,
                }
                for tid, st in self.empirical_stats.items()
            }
            tmp = p.with_suffix(p.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(p)
        except Exception:
            logger.debug("[FAST-COHORT] Failed to persist empirical stats", exc_info=True)

    def record_task_completion(
        self,
        task_id: str | None,
        *,
        elapsed_secs: float,
        mean_tokens: float = 0.0,
        mean_sandbox_secs: float = 0.0,
    ) -> None:
        if not task_id:
            return
        alpha = self.config.ema_alpha
        el = max(1.0, float(elapsed_secs))
        tok = max(0.0, float(mean_tokens))
        sbx = max(0.0, float(mean_sandbox_secs))
        prev = self.empirical_stats.get(task_id)
        if prev is None:
            self.empirical_stats[task_id] = EmpiricalTaskStat(
                ema_elapsed_secs=el, ema_tokens=tok, ema_sandbox_secs=sbx, count=1
            )
        else:
            prev.ema_elapsed_secs = alpha * el + (1.0 - alpha) * prev.ema_elapsed_secs
            if tok > 0.0:
                prev.ema_tokens = (
                    tok if prev.ema_tokens <= 0.0 else (alpha * tok + (1.0 - alpha) * prev.ema_tokens)
                )
            if sbx > 0.0:
                prev.ema_sandbox_secs = (
                    sbx
                    if prev.ema_sandbox_secs <= 0.0
                    else (alpha * sbx + (1.0 - alpha) * prev.ema_sandbox_secs)
                )
            prev.count += 1
        self._save_stats()

    def _global_median_secs(self) -> float:
        vals: list[float] = []
        for st in self.empirical_stats.values():
            if st.ema_tokens > 0.0 and self.config.fast_tok_per_sec > 0.0:
                vals.append(st.ema_tokens / self.config.fast_tok_per_sec + st.ema_sandbox_secs)
            elif st.ema_elapsed_secs > 0.0:
                vals.append(st.ema_elapsed_secs)
        return statistics.median(vals) if vals else self.config.default_unseen_secs

    def stuck_sessions_for(self, tracker: GroupPriorityTracker, now: float) -> set[str]:
        """Identify individual straggler sessions exceeding the anti-stuck threshold."""
        if not tracker.completed_durations or not tracker.session_started_at:
            return set()
        med_done = statistics.median(tracker.completed_durations)
        cutoff = max(self.config.stuck_multiplier * med_done, self.config.stuck_min_secs)
        return {
            sid
            for sid, t0 in tracker.session_started_at.items()
            if (now - t0) > cutoff
        }

    def healthy_remaining_trajs(self, tracker: GroupPriorityTracker, now: float) -> int:
        if tracker.active_sessions:
            stuck = self.stuck_sessions_for(tracker, now)
            return max(0, len(tracker.active_sessions) - len(stuck))
        return max(0, tracker.group_size - tracker.completed)

    def estimate_remaining_secs(self, tracker: GroupPriorityTracker, now: float) -> float:
        """Estimate full-group remaining completion time (smaller = finishes sooner)."""
        elapsed = max(0.0, now - tracker.started_at)
        rem = max(0, tracker.group_size - tracker.completed)
        if rem == 0:
            return 0.0

        # Tier A: real in-group completions already observed.
        if tracker.completed_durations:
            med_done = statistics.median(tracker.completed_durations)
            rem_frac = rem / max(1, tracker.group_size)
            est_total = med_done * (1.15 + 0.55 * rem_frac)
            est_rem = max(30.0, est_total - elapsed)
            return est_rem * (0.75 + 0.25 * rem_frac)

        # Tier B: empirical record from previous completed rollouts of this task.
        stat = self.empirical_stats.get(tracker.task_id) if tracker.task_id else None
        if stat is not None:
            if stat.ema_tokens > 0.0 and self.config.fast_tok_per_sec > 0.0:
                est_total = stat.ema_tokens / self.config.fast_tok_per_sec + stat.ema_sandbox_secs
            else:
                est_total = stat.ema_elapsed_secs
            if elapsed > 1.5 * est_total:
                return max(60.0, 0.5 * (elapsed - est_total) + 0.45 * est_total)
            return max(60.0, est_total - 0.55 * elapsed)

        # Tier C: unseen cold-start group — drifts upward as elapsed grows with done==0
        # so long tasks dynamically rotate out of prio=0 in favor of faster challengers.
        base = self._global_median_secs()
        return max(base, 1.3 * elapsed)

    def register_tracker(self, tracker: GroupPriorityTracker, *, now: float | None = None) -> None:
        self.active_trackers.append(tracker)
        self._ensure_periodic_loop()
        if self.config.enabled:
            self.rebalance(now=now, force=True)

    def unregister_tracker(self, tracker: GroupPriorityTracker, *, now: float | None = None) -> None:
        try:
            self.active_trackers.remove(tracker)
        except ValueError:
            pass
        if self.config.enabled:
            self.rebalance(now=now, force=True)

    def _ensure_periodic_loop(self) -> None:
        if not self.config.enabled or self.config.rebalance_interval_secs <= 0:
            return
        if self._periodic_task is not None and not self._periodic_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _loop() -> None:
            while True:
                await asyncio.sleep(self.config.rebalance_interval_secs)
                if self.active_trackers:
                    self.rebalance(force=True)

        self._periodic_task = loop.create_task(_loop())

    def rebalance(self, *, now: float | None = None, force: bool = False) -> dict[str, int]:
        """Recompute Top-K fast cohort with residency + hysteresis stability and push diffs."""
        if not self.config.enabled:
            return {"fast_groups": 0, "fast_trajs": 0, "promoted": 0, "demoted": 0, "stuck_demoted": 0}
        now_ts = time.time() if now is None else float(now)
        if not force and (now_ts - self._last_rebalance_ts) < self.config.rebalance_interval_secs:
            return {"fast_groups": 0, "fast_trajs": 0, "promoted": 0, "demoted": 0, "stuck_demoted": 0}
        self._last_rebalance_ts = now_ts

        budget = self.config.target_trajs
        selected: set[int] = set()
        used_trajs = 0

        # 1. Compute per-tracker metrics and separate locked incumbents (held < min_hold_secs).
        locked: list[tuple[float, float, int, GroupPriorityTracker, int]] = []
        pool: list[tuple[float, float, int, GroupPriorityTracker, int]] = []

        for idx, t in enumerate(self.active_trackers):
            trajs = self.healthy_remaining_trajs(t, now_ts)
            if trajs <= 0:
                continue
            est_rem = self.estimate_remaining_secs(t, now_ts)
            held_secs = (now_ts - t.promoted_at) if (t.in_fast_cohort and t.promoted_at is not None) else 0.0
            if t.in_fast_cohort and held_secs < self.config.min_hold_secs:
                locked.append((est_rem, t.started_at, idx, t, trajs))
            else:
                if t.in_fast_cohort:
                    # Hysteresis: challenger must beat incumbent by BOTH ratio AND min_secs.
                    rank_score = min(
                        est_rem * self.config.hysteresis_ratio,
                        est_rem - self.config.hysteresis_min_secs,
                    )
                else:
                    rank_score = est_rem
                pool.append((rank_score, t.started_at, idx, t, trajs))

        locked.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, idx, _, trajs in locked:
            if used_trajs < budget or not selected:
                selected.add(idx)
                used_trajs += trajs

        pool.sort(key=lambda x: (x[0], x[1], x[2]))
        for _, _, idx, _, trajs in pool:
            if used_trajs >= budget:
                break
            if selected and (used_trajs + trajs) > budget and (budget - used_trajs) < (trajs // 2):
                continue
            selected.add(idx)
            used_trajs += trajs

        # 2. Apply state transitions & push priority diffs to live sessions.
        promoted = 0
        demoted = 0
        stuck_demoted = 0
        for idx, t in enumerate(self.active_trackers):
            want_fast = idx in selected
            was_fast = t.in_fast_cohort
            if want_fast and not was_fast:
                t.in_fast_cohort = True
                t.promoted_at = now_ts
                promoted += 1
            elif not want_fast and was_fast:
                t.in_fast_cohort = False
                t.promoted_at = None
                demoted += 1

            stuck_sids = self.stuck_sessions_for(t, now_ts) if t.in_fast_cohort else set()
            normal_tier = TIER_BACKGROUND if t.is_long else TIER_AGING
            for sid in list(t.active_sessions.keys()):
                if t.in_fast_cohort and sid not in stuck_sids:
                    t.push_explicit_priority(sid, TIER_SPRINT)
                else:
                    if t.in_fast_cohort and sid in stuck_sids:
                        if t.push_explicit_priority(sid, TIER_AGING):
                            stuck_demoted += 1
                    else:
                        t.push_explicit_priority(sid, normal_tier)

        if promoted > 0 or demoted > 0 or stuck_demoted > 0:
            logger.info(
                "[FAST-COHORT] fast_groups=%d/%d fast_trajs=%d/%d promoted=%d demoted=%d stuck_demoted=%d",
                len(selected),
                len(self.active_trackers),
                used_trajs,
                budget,
                promoted,
                demoted,
                stuck_demoted,
            )

        return {
            "fast_groups": len(selected),
            "fast_trajs": used_trajs,
            "promoted": promoted,
            "demoted": demoted,
            "stuck_demoted": stuck_demoted,
        }


_COORDINATOR: FastCohortCoordinator | None = None


def get_fast_cohort_coordinator(*, reset: bool = False, config: FastCohortConfig | None = None) -> FastCohortCoordinator | None:
    global _COORDINATOR
    if reset:
        _COORDINATOR = None
    if config is not None:
        _COORDINATOR = FastCohortCoordinator(config)
        return _COORDINATOR
    if _COORDINATOR is None:
        cfg = FastCohortConfig.from_env()
        if cfg.enabled:
            _COORDINATOR = FastCohortCoordinator(cfg)
    return _COORDINATOR


_SAMPLE_KEY_TO_TRACKER: dict[tuple[str, int], GroupPriorityTracker] = {}


def _sample_keys(sample: Any) -> list[tuple[str, int]]:
    keys: list[tuple[str, int]] = []
    idx = getattr(sample, "index", None)
    if idx is not None:
        keys.append(("idx", int(idx)))
    keys.append(("obj", id(sample)))
    return keys


def register_group_priority(
    samples: list[Any],
    *,
    is_long: bool = False,
    started_at: float | None = None,
    task_id: str | None = None,
) -> GroupPriorityTracker:
    """Register a group of Samples so their sessions share live completion/age priority."""
    now_ts = time.time() if started_at is None else float(started_at)
    tracker = GroupPriorityTracker(
        group_size=max(1, len(samples)),
        is_long=bool(is_long),
        started_at=now_ts,
        task_id=task_id,
    )
    for sample in samples:
        for k in _sample_keys(sample):
            _SAMPLE_KEY_TO_TRACKER[k] = tracker
    coord = get_fast_cohort_coordinator()
    if coord is not None and coord.config.enabled:
        coord.register_tracker(tracker, now=now_ts)
    return tracker


def lookup_sample_priority_tracker(sample: Any) -> GroupPriorityTracker | None:
    if sample is None:
        return None
    for k in _sample_keys(sample):
        tracker = _SAMPLE_KEY_TO_TRACKER.get(k)
        if tracker is not None:
            return tracker
    return None


def unregister_group_priority(samples: list[Any]) -> None:
    seen_trackers: dict[int, GroupPriorityTracker] = {}
    for sample in samples:
        for k in _sample_keys(sample):
            t = _SAMPLE_KEY_TO_TRACKER.pop(k, None)
            if t is not None:
                seen_trackers[id(t)] = t
    coord = get_fast_cohort_coordinator()
    if coord is not None and coord.config.enabled:
        for t in seen_trackers.values():
            coord.unregister_tracker(t)
