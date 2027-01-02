"""Fully asynchronous rollout generation.

A persistent background worker keeps up to ``rollout_batch_size`` prompt groups in
flight at all times; each training step only drains already-completed groups from the
data buffer (see ``fully_async_data_buffer.py``). Rollout production and training
consumption run in parallel, so per-iteration wall time moves from
``rollout_time + train_time`` toward ``max(rollout_time, train_time)``.

Selected by ``train_async.py --fully-async``, which requires the class-based
rollout API (the default; incompatible with ``MILES_USE_LEGACY_ROLLOUT_V1=1``).

Evaluation targets whatever ``GenerateState`` ``RolloutManager`` passes via
``RolloutFnEvalInput.generate_state`` (see ``miles/rollout/checkpoint_eval.py``
for how the dedicated-fleet state is built). When unset, eval shares the
rollout engines, pausing producer submissions for the duration of the
(blocking) eval.
"""

import asyncio
import copy
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
    stamp_kv_cache_namespace,
)
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    DefaultMultiDataBuffer,
    Group,
    UnusedReason,
    add_data_buffer_arguments,
    first_sample,
)
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.session.priority import (
    DynamicPriorityConfig,
    get_fast_cohort_coordinator,
    register_group_priority,
    unregister_group_priority,
)
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)


class CurriculumPoolExhaustedError(RuntimeError):
    """Raised when the bound TC-05 curriculum pool reports ``pool_exhausted=True`` and all
    in-flight rollouts have drained, enforcing bounded graceful shutdown instead of spinning.
    """


class FullyAsyncRolloutFn(BaseRolloutFn):
    """Continuous rollout generation decoupled from training steps.

    The worker runs as a long-lived task on the shared rollout event loop, created
    lazily on the first train call. Which finished groups reach training is the
    data buffer's call (see ``fully_async_data_buffer.py``); this class assembles
    what it hands back into a batch.
    """

    add_arguments = staticmethod(add_data_buffer_arguments)

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.args = input.args
        assert self.args.buffer_filter_path is None, "fully-async rollout does not support buffer_filter_path"
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        # default to sample level backfill for fully async rollout
        self._scheduler = make_submission_scheduler(input.args, default="sample")
        assert input.args.async_unused_samples_handler in ("retry", "drop")
        # applied to every group we do not train on; "drop" discards instead of recycling
        self._handle_unused = (
            self._recycle if input.args.async_unused_samples_handler == "retry" else self._drop_unused
        )
        self._sample_filter = load_function(input.args.rollout_sample_filter_path)
        self._worker: asyncio.Task | None = None
        self._worker_error_cancel_targets: set[asyncio.Task] = set()
        self._eval_prompt_dataset_cache: dict = {}
        self._curr_kv_cache_namespace: str | None = None
        self._producer_resumed = asyncio.Event()
        self._producer_resumed.set()
        default_buffer_cls = DefaultMultiDataBuffer if self.args.raw_megatron.is_multi_policy else DefaultDataBuffer
        buffer_cls = load_function(self.args.custom_async_data_buffer_path) or default_buffer_cls
        self._output: DataBuffer = buffer_cls(
            DataBufferConstructorInput(args=self.args, unused_handler_fn=self._handle_unused)
        )
        self._retry_buffer: deque[list[Sample]] = deque()
        self._running_tasks: list[_RunningTask] = []

        # Partial-Group Async (zero-FLOP-waste early dispatch with cached CPU scalar RLOO baseline).
        self._partial_min_k = int(os.environ.get("MILES_ASYNC_PARTIAL_GROUP_MIN_K", "0") or "0")
        self._partial_wait_degen = os.environ.get("MILES_ASYNC_PARTIAL_GROUP_WAIT_DEGEN", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        self._partial_enabled = (
            0 < self._partial_min_k < self.args.n_samples_per_prompt and not getattr(self.args, "group_rm", False)
        )
        if self._partial_enabled:
            logger.info(
                "[ASYNC-PARTIAL] Enabled zero-FLOP-waste partial-group async: min_k=%d/%d wait_degen=%s",
                self._partial_min_k,
                self.args.n_samples_per_prompt,
                self._partial_wait_degen,
            )

        # LPT (Longest-Processing-Time-First) dual-pool stratified scheduler + in-flight task dedup.
        self._lpt_enabled = os.environ.get("MILES_ASYNC_LPT_DUAL_POOL", "0").strip().lower() in ("1", "true", "yes")
        self._lpt_long_frac = float(os.environ.get("MILES_ASYNC_LONG_FRAC", "0.35"))
        self._lpt_long_slot_frac = float(os.environ.get("MILES_ASYNC_LONG_SLOT_FRAC", "0.33"))
        self._lpt_short_order = os.environ.get("MILES_ASYNC_SHORT_ORDER", "spt").strip().lower()
        self._lpt_prioritize_calibrated = os.environ.get(
            "MILES_ASYNC_PRIORITIZE_CALIBRATED", "1"
        ).strip().lower() not in ("0", "false", "no")
        self._lpt_dedup_inflight = os.environ.get("MILES_ASYNC_DEDUP_INFLIGHT_TASKS", "1").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self._lpt_ema_alpha = float(os.environ.get("MILES_ASYNC_LPT_EMA_ALPHA", "0.3"))
        self._lpt_long_queue: deque[list[Sample]] = deque()
        self._lpt_short_queue: deque[list[Sample]] = deque()
        self._lpt_long_task_ids: set[str] = set()
        self._lpt_in_flight_tasks: set[str] = set()
        self._lpt_task_meta: dict[asyncio.Task, tuple[str, str, float]] = {}
        self._lpt_ema_sec: dict[str, float] = {}
        self._lpt_prior_sec: dict[str, float] = {}
        self._lpt_completed_count = 0
        if self._lpt_enabled:
            logger.info(
                "[ASYNC-LPT] Enabled dual-pool LPT scheduler: long_frac=%.2f long_slot_frac=%.2f "
                "short_order=%s prioritize_calibrated=%s dedup_inflight=%s ema_alpha=%.2f",
                self._lpt_long_frac,
                self._lpt_long_slot_frac,
                self._lpt_short_order,
                self._lpt_prioritize_calibrated,
                self._lpt_dedup_inflight,
                self._lpt_ema_alpha,
            )

        # Load-Aware Rollout Admission (backpressure on P queue depth):
        # Prevents bursts of short high-prompt-volume tasks (hle / swe_atlas_qna) from
        # saturating Prefill and starving long tasks (tb4 / tbsci) into HTTP timeouts.
        self._load_aware_enabled = os.environ.get("MILES_ASYNC_LOAD_AWARE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        _dyn_ip = getattr(self.args, "sglang_router_ip", None)
        _dyn_port = getattr(self.args, "sglang_router_port", None)
        self._load_router_url = (
            (f"http://{_dyn_ip}:{_dyn_port}" if (_dyn_ip and _dyn_port) else "")
            or os.environ.get("MILES_ASYNC_LOAD_ROUTER_URL", "").strip()
            or "http://127.0.0.1:20002"
        ).rstrip("/")
        self._load_p_queue_soft = float(os.environ.get("MILES_ASYNC_P_QUEUE_SOFT", "60") or "60")
        self._load_p_queue_hard = float(os.environ.get("MILES_ASYNC_P_QUEUE_HARD", "120") or "120")
        self._load_poll_secs = float(os.environ.get("MILES_ASYNC_LOAD_POLL_SECS", "5.0") or "5.0")
        self._load_p_queue_per_worker: float = 0.0
        self._load_p_workers: int = 0
        self._load_hard_throttled: bool = False
        self._load_soft_throttled: bool = False
        self._load_poller_task: asyncio.Task | None = None

        # Mastered All-1 Task Retirement: when a full N/N group scores all 1.0 (no abort/missing),
        # mark the task_id in an independent JSONL file and permanently skip rolling it out again.
        self._retire_all_one_enabled = os.environ.get("MILES_ASYNC_RETIRE_ALL_ONE", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        self._retire_all_one_threshold = float(os.environ.get("MILES_ASYNC_RETIRE_ALL_ONE_THRESHOLD", "0.999") or "0.999")
        self._retire_all_one_path = os.environ.get("MILES_ASYNC_RETIRE_ALL_ONE_PATH", "").strip()
        self._retire_all_one_seed_paths = [
            p.strip()
            for p in os.environ.get("MILES_ASYNC_RETIRE_ALL_ONE_SEED_PATH", "").split(",")
            if p.strip()
        ]
        self._retired_all_one_tasks: set[str] = set()
        # TC-05 pluggable dynamic curriculum pool controller (records BEFORE zero-var filter,
        # drives prompt selection, advances per-step thaw, and enforces bounded stop on pool_exhausted).
        self._curriculum_controller_path = os.environ.get("MILES_CURRICULUM_CONTROLLER_PATH", "").strip()
        self._curriculum_controller_loader = (
            load_function(self._curriculum_controller_path) if self._curriculum_controller_path else None
        )
        self._curriculum_controller: Any | None = None
        self._curriculum_step: int = 0
        self._curriculum_exhausted_reason: str | None = None
        if self._retire_all_one_enabled:
            self._load_retired_all_one_tasks()
            logger.info(
                "[ASYNC-RETIRE-ALL1] Enabled mastered all-1 task retirement: path=%s preloaded=%d threshold=%.4f",
                self._retire_all_one_path or "<memory-only>",
                len(self._retired_all_one_tasks),
                self._retire_all_one_threshold,
            )
        if self._load_aware_enabled:
            logger.info(
                "[ASYNC-LOAD] Enabled load-aware rollout admission: router=%s "
                "p_queue_soft=%.0f p_queue_hard=%.0f poll=%.1fs",
                self._load_router_url,
                self._load_p_queue_soft,
                self._load_p_queue_hard,
                self._load_poll_secs,
            )

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        self._curr_kv_cache_namespace = compute_kv_cache_namespace(self.args, input)
        if self._worker is None:
            assert (
                input.weight_version is not None or self.args.debug_rollout_only or self.args.debug_skip_weight_update
            ), (
                "the orchestration publishes the restored weight version before the producer starts, or every "
                "group a checkpoint restored is filtered out as stale"
            )
            self._worker = asyncio.create_task(self._worker_loop())
            self._worker.add_done_callback(self._on_worker_error)
            logger.info("Started fully-async rollout worker")
        return await self._drain(input)

    async def dispose(self) -> None:
        if (poller := self._load_poller_task) is not None:
            poller.cancel()
            await asyncio.wait({poller})
            self._load_poller_task = None
        if (worker := self._worker) is None:
            return
        await _end_worker(worker)

    def _probe_prefill_queue_sync(self) -> tuple[float, int] | None:
        """Query Router /workers + Prefill /metrics synchronously (run in worker thread)."""
        import json as _json
        import re as _re
        import urllib.request as _urlreq

        try:
            with _urlreq.urlopen(f"{self._load_router_url}/workers", timeout=2.0) as resp:
                data = _json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception:
            return None
        workers = data.get("workers") or [] if isinstance(data, dict) else []
        p_urls = [
            str(w.get("url", "")).rstrip("/")
            for w in workers
            if str(w.get("worker_type", "")).lower() == "prefill" and w.get("is_healthy", True)
        ]
        if not p_urls:
            return None
        val_re = _re.compile(r"\s([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$")
        total_q = 0.0
        ok = 0
        for u in p_urls:
            try:
                with _urlreq.urlopen(f"{u}/metrics", timeout=2.0) as r:
                    text = r.read().decode("utf-8", errors="replace")
                q = 0.0
                for line in text.splitlines():
                    if line.startswith("sglang:num_queue_reqs"):
                        if 'priority="' in line and 'priority=""' not in line:
                            continue
                        m = val_re.search(line)
                        if m:
                            q += float(m.group(1))
                total_q += q
                ok += 1
            except Exception:
                pass
        if ok == 0:
            return None
        return (total_q / ok, ok)

    async def _load_poll_loop(self) -> None:
        while True:
            try:
                res = await asyncio.to_thread(self._probe_prefill_queue_sync)
                if res is not None:
                    q_per_w, n_p = res
                    self._load_p_queue_per_worker = q_per_w
                    self._load_p_workers = n_p
                    prev_hard = self._load_hard_throttled
                    prev_soft = self._load_soft_throttled
                    # Hysteresis: enter hard at >= hard, release below soft;
                    # enter soft at >= soft, release below 0.75 * soft.
                    if q_per_w >= self._load_p_queue_hard:
                        self._load_hard_throttled = True
                        self._load_soft_throttled = True
                    elif q_per_w < self._load_p_queue_soft:
                        self._load_hard_throttled = False
                        if q_per_w < self._load_p_queue_soft * 0.75:
                            self._load_soft_throttled = False
                    else:
                        self._load_soft_throttled = True
                    if prev_hard != self._load_hard_throttled or prev_soft != self._load_soft_throttled:
                        logger.info(
                            "[ASYNC-LOAD] Admission state changed: p_q_per_worker=%.1f (p_workers=%d) "
                            "soft_throttle=%s hard_throttle=%s",
                            q_per_w,
                            n_p,
                            self._load_soft_throttled,
                            self._load_hard_throttled,
                        )
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(self._load_poll_secs)

    def _load_aware_admission_mode(self) -> str:
        """Return 'all', 'long_only', or 'pause' based on current P queue pressure."""
        if not self._load_aware_enabled:
            return "all"
        if self._load_hard_throttled:
            return "pause"
        if self._load_soft_throttled:
            return "long_only" if self._lpt_enabled else "pause"
        return "all"

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnOutput:
        if input.generate_state is not None:
            results = await run_eval_datasets(
                input.generate_state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
            return RolloutFnEvalOutput(data=results)

        logger.info("Pausing fully-async producer submissions for shared-engine eval")
        self._producer_resumed.clear()
        try:
            results = await run_eval_datasets(
                self.state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
        finally:
            self._producer_resumed.set()
            logger.info("Resumed fully-async producer submissions after eval")
        return RolloutFnEvalOutput(data=results)

    # -------------------------- producer --------------------------

    def _max_in_flight_groups(self) -> int:
        if (x := self.args.async_max_concurrent_samples) is not None:
            # Whole groups are submitted, so the sample budget floors to a group count.
            return max(1, x // self.args.n_samples_per_prompt)
        return self.args.rollout_batch_size

    @staticmethod
    def _group_task_id(prompt_group: list[Sample]) -> str:
        s = first_sample(prompt_group)
        meta = s.metadata if isinstance(s.metadata, dict) else {}
        tid = meta.get("instance_id") or meta.get("task_id") or s.label
        if tid:
            bench = meta.get("benchmark") or meta.get("bench") or ""
            return f"{bench}:{tid}" if bench else str(tid)
        return str(s.index)

    def _load_retired_all_one_tasks(self) -> None:
        import json as _json
        from pathlib import Path as _Path

        paths: list[str] = list(self._retire_all_one_seed_paths)
        if self._retire_all_one_path and self._retire_all_one_path not in paths:
            paths.append(self._retire_all_one_path)
        for p_str in paths:
            p = _Path(p_str)
            if not p.is_file():
                continue
            try:
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        row = _json.loads(line)
                        tid = row.get("task_id")
                        if isinstance(tid, str) and tid:
                            self._retired_all_one_tasks.add(tid)
            except Exception as exc:
                logger.warning("[ASYNC-RETIRE-ALL1] Failed to load %s: %s", p_str, exc)

    def _purge_retired_from_queues(self, tid: str) -> None:
        for q in (self._lpt_long_queue, self._lpt_short_queue, self._retry_buffer):
            if not q:
                continue
            kept = deque(g for g in q if self._group_task_id(g) != tid)
            if len(kept) != len(q):
                q.clear()
                q.extend(kept)

    def _maybe_retire_all_one(
        self,
        prompt_group: list[Sample],
        entry: DataBufferInput | None,
        elapsed_s: float | None = None,
    ) -> bool:
        """Retire a task permanently if a complete N/N group scored all >= threshold.

        Disabled automatically whenever a TC-05 curriculum controller is active so
        ``curriculum_pool`` (2 consecutive full groups) remains the single authority.
        """
        if self._curriculum_controller_path or self._curriculum_controller is not None:
            return False
        if not self._retire_all_one_enabled or entry is None:
            return False
        if len(entry.group) != self.args.n_samples_per_prompt:
            return False
        rews: list[float] = []
        resp_lens: list[int] = []
        weight_vers: list[int] = []
        for unit in entry.group:
            r = self._extract_unit_reward(unit)
            if r is None:
                return False
            rews.append(r)
            unit_samples = unit if isinstance(unit, list) else [unit]
            resp_lens.append(sum(int(getattr(s, "response_length", 0) or 0) for s in unit_samples))
            for s in unit_samples:
                for span in getattr(s, "all_weight_version_spans", ()):
                    if str(span.version).isdigit():
                        weight_vers.append(int(span.version))
        if not rews or not all(r >= self._retire_all_one_threshold for r in rews):
            return False

        tid = self._group_task_id(prompt_group)
        if tid in self._retired_all_one_tasks:
            return True
        self._retired_all_one_tasks.add(tid)
        self._purge_retired_from_queues(tid)

        s0 = first_sample(prompt_group)
        meta = s0.metadata if isinstance(s0.metadata, dict) else {}
        bench = str(meta.get("benchmark") or meta.get("bench") or "")
        raw_tid = str(meta.get("instance_id") or meta.get("task_id") or s0.label or "")
        w_ver = max(weight_vers) if weight_vers else None
        ckpt_prefix = os.environ.get("MILES_ASYNC_CKPT_LABEL", "").strip()
        ckpt_ver = f"{ckpt_prefix}_w{w_ver}" if (ckpt_prefix and w_ver is not None) else (
            f"iter_{w_ver}" if w_ver is not None else "base_iter0"
        )
        record = {
            "task_id": tid,
            "benchmark": bench,
            "raw_task_id": raw_tid,
            "n_samples": len(rews),
            "rewards": [round(r, 4) for r in rews],
            "ckpt_version": ckpt_ver,
            "weight_version": w_ver,
            "elapsed_s": round(elapsed_s, 1) if elapsed_s is not None else None,
            "avg_response_len": round(sum(resp_lens) / len(resp_lens), 1) if resp_lens else 0.0,
            "retired_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "reason": f"all_one_{len(rews)}_of_{self.args.n_samples_per_prompt}",
        }
        if self._retire_all_one_path:
            import json as _json
            from pathlib import Path as _Path

            try:
                p = _Path(self._retire_all_one_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("a", encoding="utf-8") as f:
                    f.write(_json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
            except Exception as exc:
                logger.warning("[ASYNC-RETIRE-ALL1] Failed to persist retired record for %s: %s", tid, exc)
        logger.info(
            "[ASYNC-RETIRE-ALL1] Retired mastered task=%s (n=%d all>=%.3f, total_retired=%d) -> %s",
            tid,
            len(rews),
            self._retire_all_one_threshold,
            len(self._retired_all_one_tasks),
            self._retire_all_one_path or "<memory-only>",
        )
        return True

    @staticmethod
    def _group_prior_seconds(prompt_group: list[Sample]) -> float:
        s = first_sample(prompt_group)
        meta = s.metadata if isinstance(s.metadata, dict) else {}
        hrs = meta.get("expert_time_estimate_hours")
        ver = meta.get("verifier_timeout_sec")
        score = 0.0
        if hrs is not None:
            try:
                score += float(hrs) * 3600.0
            except (TypeError, ValueError):
                pass
        if ver is not None:
            try:
                score += float(ver)
            except (TypeError, ValueError):
                pass
        return score if score > 0.0 else 3600.0

    def _lpt_estimated_seconds(self, prompt_group: list[Sample]) -> float:
        tid = self._group_task_id(prompt_group)
        if tid in self._lpt_ema_sec:
            return self._lpt_ema_sec[tid]
        prior = self._lpt_prior_sec.get(tid)
        if prior is None:
            prior = self._group_prior_seconds(prompt_group)
            self._lpt_prior_sec[tid] = prior
        return prior

    def _lpt_long_quota(self, budget: int) -> int:
        """Strict upper bound on concurrent ultra-long groups (<= floor(budget * long_slot_frac))."""
        if self._lpt_long_slot_frac <= 0.0 or budget <= 0:
            return 0
        return min(budget, int(budget * self._lpt_long_slot_frac))

    @staticmethod
    def _group_calibration_priority(prompt_group: list[Sample]) -> tuple[int, float]:
        """Return ``(tier_rank, abs_dist_from_half)`` so pre-calibrated golden mixed tasks
        strictly precede uncalibrated tasks inside both LPT/SPT lanes.

        Tier ranks (lower = dispatched earlier):
          0: golden_core_3_5 (3/8..5/8 offline calibrated OR live proven mixed in [0.375, 0.625])
          1: golden_outer_2_6 (2/8 & 6/8 offline calibrated OR live proven mixed in [0.25, 0.75])
          2: edge_mixed_1_7 (1/8 & 7/8 offline calibrated OR live proven mixed in (0, 1))
          3: uncalibrated / incomplete_infra without live mixed proof (default)
          4: dormant_all_zero / retired_all_one (0/8 or 8/8 known zero-variance)
        """
        import math as _math

        s = first_sample(prompt_group)
        meta = s.metadata if isinstance(s.metadata, dict) else {}
        cal = meta.get("calibration") if isinstance(meta.get("calibration"), dict) else {}
        if not cal:
            return (3, 0.5)

        def _unit_rate(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            if not _math.isfinite(f) or f < 0.0 or f > 1.0:
                return None
            return f

        def _pos_int(val: Any) -> int:
            if val is None or isinstance(val, bool):
                return 0
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                return 0

        tier = str(cal.get("tier") or "").strip().lower()
        pr = _unit_rate(cal.get("pass_rate"))
        valid_n = _pos_int(cal.get("valid_n"))
        bonus_pr = _unit_rate(cal.get("bonus_live_pass_rate"))
        bonus_valid_n = _pos_int(cal.get("bonus_live_valid_n"))

        def _rank_from_rate(rate: float) -> int:
            if 0.375 <= rate <= 0.625:
                return 0
            if 0.25 <= rate <= 0.75:
                return 1
            if 0.0 < rate < 1.0:
                return 2
            return 4

        if tier == "golden_core_3_5":
            return (0, abs(pr - 0.5) if pr is not None else 0.0)
        if tier == "golden_outer_2_6":
            return (1, abs(pr - 0.5) if pr is not None else 0.25)
        if tier == "edge_mixed_1_7":
            return (2, abs(pr - 0.5) if pr is not None else 0.375)
        if tier in ("dormant_all_zero", "retired_all_one"):
            return (4, 0.5)

        # Live-proven mixed tasks harvested from prior formal RL runs (tier may still say incomplete_infra)
        if bonus_pr is not None and bonus_valid_n >= 2 and 0.0 < bonus_pr < 1.0:
            return (_rank_from_rate(bonus_pr), abs(bonus_pr - 0.5))

        # Generic pass_rate fallback when tier is omitted
        if pr is not None and valid_n >= 2:
            return (_rank_from_rate(pr), abs(pr - 0.5))

        return (3, 0.5)

    def _lpt_refill_queues(self) -> None:
        ds = getattr(self.data_source, "dataset", None)
        ds_len = len(ds) if ds is not None else 0
        pull_n = ds_len if ds_len > 0 else max(64, 2 * self._max_in_flight_groups())
        pulled: list[list[Sample]] = []
        for _ in range(pull_n):
            batch = self.data_source.get_samples(1)
            if not batch:
                break
            pulled.append(batch[0])
        if not pulled:
            return
        if getattr(self, "_retire_all_one_enabled", False) and getattr(self, "_retired_all_one_tasks", None):
            active_pulled = [g for g in pulled if self._group_task_id(g) not in self._retired_all_one_tasks]
            skipped = len(pulled) - len(active_pulled)
            if active_pulled:
                pulled = active_pulled
                if skipped:
                    logger.info(
                        "[ASYNC-RETIRE-ALL1] Skipped %d retired all-1 tasks during epoch refill (active=%d, total_retired=%d)",
                        skipped,
                        len(pulled),
                        len(self._retired_all_one_tasks),
                    )
            else:
                logger.warning(
                    "[ASYNC-RETIRE-ALL1] All %d tasks in dataset are retired! Keeping full epoch to avoid stall.",
                    len(pulled),
                )
        # Partition into ultra-long vs fast/medium strictly by duration first so the
        # `long_slot_frac` capacity cap is NEVER bypassed by priority ordering.
        pulled.sort(key=self._lpt_estimated_seconds, reverse=True)
        if len(pulled) > 1 and 0.0 < self._lpt_long_frac < 1.0:
            n_long = max(1, min(len(pulled) - 1, round(len(pulled) * self._lpt_long_frac)))
        elif self._lpt_long_frac <= 0.0:
            n_long = 0
        else:
            n_long = len(pulled)

        long_items = pulled[:n_long]
        short_items = pulled[n_long:]
        prioritize_cal = getattr(self, "_lpt_prioritize_calibrated", True)
        # CRITICAL: `pulled` is sorted descending, so leaving `short_items` in descending order
        # puts multi-hour tasks at the head of `short_queue` and starves fast/medium tasks!
        # Default `spt` (shortest-first) lets the 65%-70% fast/medium lane rotate rapidly and
        # emit complete 8/8 groups while ultra-long tasks stay strictly capped in `long_queue`.
        # When pre-calibrated golden tasks exist (`prioritize_cal=True`), order strictly by
        # calibration tier FIRST (golden_core_3_5 -> golden_outer_2_6 -> edge_mixed_1_7 ->
        # uncalibrated -> dormant), then apply LPT/SPT/shuffle within each tier so uncalibrated
        # short easy tasks NEVER cut ahead of proven-mixed golden tasks.
        if prioritize_cal:
            long_items.sort(
                key=lambda g: (
                    self._group_calibration_priority(g)[0],
                    self._group_calibration_priority(g)[1],
                    -self._lpt_estimated_seconds(g),
                )
            )
            if self._lpt_short_order == "spt":
                short_items.sort(
                    key=lambda g: (
                        self._group_calibration_priority(g)[0],
                        self._lpt_estimated_seconds(g),
                        self._group_calibration_priority(g)[1],
                    )
                )
            elif self._lpt_short_order == "shuffle":
                import random as _random

                _random.shuffle(short_items)
                short_items.sort(key=lambda g: self._group_calibration_priority(g)[0])
            else:
                short_items.sort(
                    key=lambda g: (
                        self._group_calibration_priority(g)[0],
                        self._group_calibration_priority(g)[1],
                        -self._lpt_estimated_seconds(g),
                    )
                )
        else:
            if self._lpt_short_order == "spt":
                short_items.reverse()
            elif self._lpt_short_order == "shuffle":
                import random as _random

                _random.shuffle(short_items)

        golden_long = sum(1 for g in long_items if self._group_calibration_priority(g)[0] < 3)
        golden_short = sum(1 for g in short_items if self._group_calibration_priority(g)[0] < 3)
        for grp in long_items:
            self._lpt_long_task_ids.add(self._group_task_id(grp))
            self._lpt_long_queue.append(grp)
        for grp in short_items:
            self._lpt_long_task_ids.discard(self._group_task_id(grp))
            self._lpt_short_queue.append(grp)
        logger.info(
            "[ASYNC-LPT] Refilled epoch queues: pulled=%d -> long_q=%d(golden=%d) short_q=%d(golden=%d) "
            "short_order=%s prioritize_cal=%s (long_top3=%s short_head3=%s)",
            len(pulled),
            len(self._lpt_long_queue),
            golden_long,
            len(self._lpt_short_queue),
            golden_short,
            self._lpt_short_order,
            prioritize_cal,
            [(self._group_task_id(g), round(self._lpt_estimated_seconds(g), 0)) for g in long_items[:3]],
            [(self._group_task_id(g), round(self._lpt_estimated_seconds(g), 0)) for g in short_items[:3]],
        )

    def set_curriculum_controller(self, controller: Any | None) -> None:
        """Bind a TC-05 curriculum controller (e.g. ``Qwen38MilesRuntime`` or ``DynamicCurriculumPool``)."""
        self._curriculum_controller = controller
        self._curriculum_exhausted_reason = None

    def _get_curriculum_controller(self) -> Any | None:
        if self._curriculum_controller is not None:
            return self._curriculum_controller
        if self._curriculum_controller_loader is not None:
            try:
                ctrl = self._curriculum_controller_loader()
            except Exception as exc:
                raise RuntimeError(
                    f"[ASYNC-CURRICULUM] Fail-closed: MILES_CURRICULUM_CONTROLLER_PATH="
                    f"{self._curriculum_controller_path!r} failed to resolve: {exc}"
                ) from exc
            if ctrl is None:
                raise RuntimeError(
                    f"[ASYNC-CURRICULUM] Fail-closed: MILES_CURRICULUM_CONTROLLER_PATH="
                    f"{self._curriculum_controller_path!r} returned None (refusing silent unguarded fallback)."
                )
            self._curriculum_controller = ctrl
        return self._curriculum_controller

    def _advance_curriculum_step(self, step: int) -> None:
        self._curriculum_step = max(self._curriculum_step, int(step))
        ctrl = self._get_curriculum_controller()
        if ctrl is None:
            return
        pool = getattr(ctrl, "curriculum_pool", ctrl)
        adv = getattr(pool, "advance_step", None)
        if callable(adv):
            adv(self._curriculum_step)

    def _record_curriculum_outcome(self, prompt_group: list[Sample], group_samples: Any) -> None:
        """Record completed group into curriculum_pool BEFORE zero-var filter can drop it."""
        ctrl = self._get_curriculum_controller()
        if ctrl is None or group_samples is None:
            return
        tid = self._group_task_id(prompt_group)
        flat: list[Any] = []
        for item in group_samples:
            if isinstance(item, list):
                flat.extend(item)
            else:
                flat.append(item)
        if not flat:
            return
        rec_fn = getattr(ctrl, "record_completed_group", None)
        if callable(rec_fn):
            rec_fn(tid, flat, step=self._curriculum_step)
            return
        rec_fn2 = getattr(ctrl, "record_group_outcome", None)
        if callable(rec_fn2):
            rec_fn2(tid, flat, step=self._curriculum_step)

    def _curriculum_allowed_task_order(self, available_slots: int) -> list[str] | None:
        """Query curriculum_pool for allowed tasks. Returns None if no controller is bound,
        or a prioritized list of task keys (setting ``_curriculum_exhausted_reason`` if exhausted).
        """
        ctrl = self._get_curriculum_controller()
        if ctrl is None:
            return None
        sel_fn = getattr(ctrl, "select_next_tasks", None)
        if not callable(sel_fn):
            return None
        in_flight = set(self._lpt_in_flight_tasks) if self._lpt_enabled else {
            self._group_task_id(rt.prompt_group) for rt in self._running_tasks
        }
        sel = sel_fn(max(1, int(available_slots)), in_flight=in_flight)
        if sel is None:
            return None
        if getattr(sel, "pool_exhausted", False):
            reason = str(getattr(sel, "exhaustion_reason", "") or "pool_exhausted")
            if reason != "all_inflight":
                self._curriculum_exhausted_reason = reason
            return []
        self._curriculum_exhausted_reason = None
        return list(getattr(sel, "all_selected", ()))

    def _lpt_pop_eligible(self, q: deque[list[Sample]], *, allow_long: bool = True) -> list[Sample] | None:
        allowed = self._curriculum_allowed_task_order(max(1, len(q)))
        allowed_set = set(allowed) if allowed is not None else None
        if allowed_set is not None and not allowed_set:
            return None
        n = len(q)
        for _ in range(n):
            cand = q.popleft()
            tid = self._group_task_id(cand)
            if getattr(self, "_retire_all_one_enabled", False) and tid in getattr(self, "_retired_all_one_tasks", ()):
                continue
            if allowed_set is not None and tid not in allowed_set:
                q.append(cand)
                continue
            if not allow_long and tid in self._lpt_long_task_ids:
                q.append(cand)
                continue
            if not self._lpt_dedup_inflight or tid not in self._lpt_in_flight_tasks:
                return cand
            q.append(cand)
        return None

    def _lpt_pick_next_group(self, *, long_only: bool = False) -> tuple[list[Sample], str] | None:
        budget = self._max_in_flight_groups()
        long_quota = self._lpt_long_quota(budget)
        long_in_flight = sum(1 for _, lane, _ in self._lpt_task_meta.values() if lane == "long")
        allow_long = long_in_flight < long_quota

        if long_only and not allow_long:
            return None

        if self._retry_buffer:
            cand = self._lpt_pop_eligible(self._retry_buffer, allow_long=allow_long)
            if cand is not None:
                tid = self._group_task_id(cand)
                lane = "long" if tid in self._lpt_long_task_ids else "short"
                if not long_only or lane == "long":
                    return cand, lane
                self._retry_buffer.appendleft(cand)

        if not self._lpt_long_queue and not self._lpt_short_queue:
            self._lpt_refill_queues()

        if long_only:
            if not self._lpt_long_queue:
                self._lpt_refill_queues()
            order = [("long", self._lpt_long_queue)]
        elif allow_long:
            if not self._lpt_long_queue:
                self._lpt_refill_queues()
            order = [("long", self._lpt_long_queue), ("short", self._lpt_short_queue)]
        else:
            # Strict ultra-long cap: stay inside the fast/medium queue whenever short tasks exist.
            if not self._lpt_short_queue:
                self._lpt_refill_queues()
            order = [("short", self._lpt_short_queue)]

        for lane, q in order:
            cand = self._lpt_pop_eligible(q)
            if cand is not None:
                return cand, lane

        # Refill once and re-try eligible non-duplicate tasks without breaching the long cap.
        self._lpt_refill_queues()
        for lane, q in order:
            cand = self._lpt_pop_eligible(q)
            if cand is not None:
                return cand, lane

        # When a TC-05 curriculum controller is bound, NEVER fall through to unconditional popleft()
        # or data_source fallback (which would re-dispatch retired or already in-flight tasks!).
        if self._get_curriculum_controller() is not None or self._curriculum_exhausted_reason is not None:
            return None

        # Work-conserving fallback (legacy non-curriculum mode only): prefer a duplicate short task over exceeding `long_quota`.
        for lane, q in order:
            if q:
                return q.popleft(), lane

        if long_only:
            return None

        # Degenerate case: dataset has zero short tasks at all.
        if self._lpt_long_queue:
            return self._lpt_long_queue.popleft(), "long"
        return self.data_source.get_samples(1)[0], "short"

    def _submit_one_group(self, *, long_only: bool = False) -> asyncio.Task | None:
        lane = "default"
        if self._lpt_enabled:
            picked = self._lpt_pick_next_group(long_only=long_only)
            if picked is None:
                return None
            prompt_group, lane = picked
            samples = [prompt_group]
        else:
            if long_only:
                return None
            allowed = self._curriculum_allowed_task_order(max(1, self._max_in_flight_groups()))
            allowed_set = set(allowed) if allowed is not None else None
            if allowed_set is not None and not allowed_set:
                return None
            prompt_group = None
            ds = getattr(self.data_source, "dataset", None)
            max_tries = max(64, len(ds) if ds is not None else 64)
            fallback_group = None
            for _ in range(max_tries):
                cand_batch = [self._retry_buffer.popleft()] if self._retry_buffer else self.data_source.get_samples(1)
                if not cand_batch:
                    break
                cand = cand_batch[0]
                tid = self._group_task_id(cand)
                if allowed_set is not None:
                    if tid in allowed_set:
                        prompt_group = cand
                        break
                    continue
                if fallback_group is None:
                    fallback_group = cand
                if getattr(self, "_retire_all_one_enabled", False) and tid in getattr(self, "_retired_all_one_tasks", ()):
                    continue
                prompt_group = cand
                break
            if prompt_group is None and allowed_set is None:
                prompt_group = fallback_group
            if prompt_group is None:
                return None
            samples = [prompt_group]
        stamp_kv_cache_namespace(samples, namespace=self._curr_kv_cache_namespace)
        self._scheduler.on_submit(samples)
        task = asyncio.create_task(self._generate_group(prompt_group, is_long=(lane == "long")))
        self._running_tasks.append(_RunningTask(prompt_group=prompt_group, task=task))
        if self._lpt_enabled:
            tid = self._group_task_id(prompt_group)
            self._lpt_in_flight_tasks.add(tid)
            self._lpt_task_meta[task] = (tid, lane, time.monotonic())
        return task

    def _extract_unit_reward(self, unit: Sample | list[Sample]) -> float | None:
        verified = self._extract_verified_unit(unit)
        return None if verified is None else verified[1]

    def _extract_verified_unit(self, unit: Sample | list[Sample]) -> tuple[str, float] | None:
        """Verify STRICT eligibility (`has_verdict is True`, finite reward in `[min_valid_reward, max_valid_reward]`,
        valid status, no infra/nested infra) and canonical trajectory identity BEFORE counting toward
        ``partial_min_k`` or computing/inheriting any partial-group baseline.
        """
        from miles.rollout.filter_hub.common_filters import (
            _distinct_trajectory_key,
            is_sample_eligible_for_group_filter,
        )

        samples = unit if isinstance(unit, list) else [unit]
        if not samples:
            return None
        min_r = float(getattr(self.args, "min_valid_reward", 0.0))
        max_r = float(getattr(self.args, "max_valid_reward", 1.0))
        tkey: str | None = None
        rewards: list[float] = []
        for s in samples:
            ok, fval, _reason = is_sample_eligible_for_group_filter(
                self.args,
                s,
                require_verdict=True,
                min_reward=min_r,
                max_reward=max_r,
                require_maskable_truncated=True,
            )
            if not ok or fval is None:
                return None
            k = _distinct_trajectory_key(s)
            if k is None:
                return None
            if tkey is None:
                tkey = k
            elif k != tkey:
                # Multi-leaf unit mixing different trajectory IDs -> reject fail-closed!
                return None
            rewards.append(fval)
        if tkey is None or not rewards:
            return None
        if any(abs(r - rewards[0]) > 1e-9 for r in rewards[1:]):
            # Multi-leaf unit with inconsistent leaf rewards -> reject fail-closed!
            return None
        return tkey, rewards[0]

    @staticmethod
    def _stamp_partial_baseline(unit: Sample | list[Sample], baseline: float, *, verified: bool = True) -> None:
        samples = unit if isinstance(unit, list) else [unit]
        for s in samples:
            meta = dict(s.metadata) if isinstance(s.metadata, dict) else {}
            meta["partial_group_baseline"] = float(baseline)
            meta["partial_group_baseline_verified"] = bool(verified)
            s.metadata = meta

    async def _generate_group(self, prompt_group: list[Sample], *, is_long: bool = False) -> DataBufferInput | None:
        sched_cb = self._scheduler.sample_done_callback
        partial_lock = asyncio.Lock()
        partial_buf: list[tuple[int, Sample | list[Sample], float]] = []
        # Full-group trajectory dedup set spanning BOTH initial chunk AND all tail samples!
        seen_group_traj_ids: set[str] = set()
        partial_dispatched = False
        partial_baseline: float | None = None
        completed_units = 0
        n_total = len(prompt_group)

        async def _on_sample_complete(sample_idx: int, res: Sample | list[Sample]) -> None:
            nonlocal partial_dispatched, partial_baseline, completed_units
            if not self._partial_enabled:
                return
            async with partial_lock:
                completed_units += 1
                verified = self._extract_verified_unit(res)
                if not partial_dispatched:
                    if verified is None:
                        # Infra/missing_verdict/out-of-range/anonymous MUST NOT count toward k or pollute baseline!
                        return
                    tkey, rew = verified
                    if tkey in seen_group_traj_ids:
                        return
                    seen_group_traj_ids.add(tkey)
                    partial_buf.append((sample_idx, res, rew))
                    if len(partial_buf) < self._partial_min_k:
                        return
                    rews = [r for _, _, r in partial_buf]
                    all_same = (max(rews) - min(rews)) <= 1e-8
                    if self._partial_wait_degen and all_same and completed_units < n_total:
                        return
                    # All-same even at final unit: do NOT early-dispatch a zero-var group; let full group
                    # fall through to _worker_loop -> _record_curriculum_outcome -> zero-var drop cleanly!
                    if all_same:
                        return
                    partial_baseline = sum(rews) / len(rews)
                    partial_dispatched = True
                    chunk_prompts = [prompt_group[i] for i, _, _ in partial_buf]
                    chunk_group = [u for _, u, _ in partial_buf]
                    partial_buf.clear()
                    await self._output.put(DataBufferInput(prompt_group=chunk_prompts, group=chunk_group))
                else:
                    # Tail sample after verified k/N dispatch: MUST pass strict eligibility AND carry an unseen trajectory ID!
                    if verified is None or partial_baseline is None:
                        return
                    tkey, _rew = verified
                    if tkey in seen_group_traj_ids:
                        return
                    seen_group_traj_ids.add(tkey)
                    self._stamp_partial_baseline(res, partial_baseline, verified=True)
                    await self._output.put(DataBufferInput(prompt_group=[prompt_group[sample_idx]], group=[res]))

        on_complete_cb = _on_sample_complete if self._partial_enabled else None

        if not DynamicPriorityConfig.from_env().enabled:
            result = await generate_and_rm_group(
                self.state,
                prompt_group,
                sampling_params=self.state.sampling_params.copy(),
                evaluation=False,
                sample_done_callback=sched_cb,
                on_sample_complete=on_complete_cb,
            )
            if partial_dispatched:
                self._record_curriculum_outcome(prompt_group, result)
                return None
            return DataBufferInput(prompt_group=prompt_group, group=result)

        tid = self._group_task_id(prompt_group)
        tracker = register_group_priority(prompt_group, is_long=is_long, task_id=tid)

        def _on_sample_done() -> None:
            if sched_cb is not None:
                sched_cb()
            tracker.on_sample_done()

        t_group_start = time.time()
        try:
            result = await generate_and_rm_group(
                self.state,
                prompt_group,
                sampling_params=self.state.sampling_params.copy(),
                evaluation=False,
                sample_done_callback=_on_sample_done,
                on_sample_complete=on_complete_cb,
            )
            coord = get_fast_cohort_coordinator()
            if coord is not None and coord.config.enabled:
                valid = [s for s in result if getattr(s, "status", None) != Sample.Status.ABORTED]
                if valid:
                    resp_lens = [int(getattr(s, "response_length", 0) or 0) for s in valid]
                    mean_tok = sum(resp_lens) / len(resp_lens) if any(resp_lens) else 0.0
                    coord.record_task_completion(
                        tid,
                        elapsed_secs=max(1.0, time.time() - t_group_start),
                        mean_tokens=mean_tok,
                    )
            if partial_dispatched:
                self._record_curriculum_outcome(prompt_group, result)
                return None
            return DataBufferInput(prompt_group=prompt_group, group=result)
        finally:
            unregister_group_priority(prompt_group)

    async def _worker_loop(self) -> None:
        active: set[asyncio.Task] = set()
        if self._load_aware_enabled and self._load_poller_task is None:
            self._load_poller_task = asyncio.create_task(self._load_poll_loop())
        while True:
            await self._producer_resumed.wait()
            throttled = False
            while self._scheduler.has_capacity(pending_groups=len(active), group_budget=self._max_in_flight_groups()):
                admission = self._load_aware_admission_mode()
                if admission == "pause":
                    throttled = True
                    break
                task = self._submit_one_group(long_only=(admission == "long_only"))
                if task is None:
                    throttled = True
                    break
                active.add(task)
            if not active:
                if self._curriculum_exhausted_reason is not None:
                    raise CurriculumPoolExhaustedError(
                        f"Bounded stop: TC-05 curriculum pool exhausted ({self._curriculum_exhausted_reason})"
                    )
                await asyncio.sleep(min(2.0, self._load_poll_secs))
                continue
            if throttled:
                # Re-check backpressure promptly when P queue drains, without stalling completions.
                done, active = await asyncio.wait(
                    active,
                    timeout=min(5.0, self._load_poll_secs),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            else:
                done, active = await self._scheduler.wait_for_progress(active)
            for task in done:
                prompt_group = next(x.prompt_group for x in self._running_tasks if x.task is task)
                entry = self._collect_group_result(task, prompt_group)
                group_elapsed: float | None = None
                if self._lpt_enabled:
                    meta = self._lpt_task_meta.pop(task, None)
                    if meta is not None:
                        tid, lane, t0 = meta
                        # Only remove from in-flight set if no other running task shares tid.
                        if not any(m_tid == tid for m_tid, _, _ in self._lpt_task_meta.values()):
                            self._lpt_in_flight_tasks.discard(tid)
                        elapsed = max(1.0, time.monotonic() - t0)
                        group_elapsed = elapsed
                        prev = self._lpt_ema_sec.get(tid)
                        self._lpt_ema_sec[tid] = (
                            elapsed if prev is None else (self._lpt_ema_alpha * elapsed + (1.0 - self._lpt_ema_alpha) * prev)
                        )
                        self._lpt_completed_count += 1
                        if self._lpt_completed_count % 10 == 0:
                            long_if = sum(1 for _, ln, _ in self._lpt_task_meta.values() if ln == "long")
                            short_if = sum(1 for _, ln, _ in self._lpt_task_meta.values() if ln == "short")
                            logger.info(
                                "[ASYNC-LPT] completed=%d in_flight(long=%d,short=%d,uniq=%d) "
                                "retired_all1=%d last=(%s,%s,%.0fs,ema=%.0fs)",
                                self._lpt_completed_count,
                                long_if,
                                short_if,
                                len(self._lpt_in_flight_tasks),
                                len(self._retired_all_one_tasks),
                                tid,
                                lane,
                                elapsed,
                                self._lpt_ema_sec[tid],
                            )
                self._maybe_retire_all_one(prompt_group, entry, elapsed_s=group_elapsed)
                if entry is not None:
                    # Record full group outcome into TC-05 curriculum pool BEFORE data buffer zero-var filter!
                    self._record_curriculum_outcome(prompt_group, entry.group)
                    await self._output.put(entry)
                self._running_tasks = [x for x in self._running_tasks if x.task is not task]

    def _collect_group_result(self, task: asyncio.Task, prompt_group: list[Sample]) -> DataBufferInput | None:
        if not task.cancelled():
            return task.result()

        logger.warning(
            "Rollout group was cancelled; marking samples aborted: indices=%s",
            [sample.index for sample in prompt_group],
        )
        return DataBufferInput(
            prompt_group=prompt_group,
            group=[replace(sample, status=Sample.Status.ABORTED) for sample in prompt_group],
        )

    # -------------------------- consumer --------------------------

    def _on_worker_error(self, worker: asyncio.Task) -> None:
        # The worker loop never returns normally, so any completion fails the waiting step.
        logger.error("fully-async rollout worker ended", exc_info=None if worker.cancelled() else worker.exception())
        for target in list(self._worker_error_cancel_targets):
            target.cancel()

    async def _drain(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args = self.args
        assert args.rollout_global_dataset

        self._advance_curriculum_step(getattr(input, "rollout_id", self._curriculum_step))
        assert not self._worker.done(), "the fully-async rollout worker has ended"
        self._worker_error_cancel_targets.add(asyncio.current_task())
        entries = await self._output.get(
            current_version=input.weight_version,
            num_groups=args.rollout_batch_size,
            trainer_model_id=input.trainer_model_id,
        )
        self._worker_error_cancel_targets.discard(asyncio.current_task())

        data: list[Group] = []
        do_print = True

        for entry in entries:
            if self._partial_enabled:
                assert 1 <= len(entry.group) <= args.n_samples_per_prompt
            else:
                assert len(entry.group) == args.n_samples_per_prompt

            if do_print:
                sample = first_sample(entry.group)
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            data.append(entry.group)

        if data:
            sample = first_sample(data[-1])
            logger.info(
                "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
                sample_text_preview(sample),
                str(sample.label)[:100],
                reward_log_summary(sample.reward),
            )

            data.sort(key=lambda group: first_sample(group).index)

        before_filter = SampleOwnershipRecorder.flatten_samples(data)
        if self._sample_filter is not None:
            self._sample_filter(args, data)
        kept = {id(sample) for sample in SampleOwnershipRecorder.flatten_samples(data)}
        record_dropped_samples(sample for sample in before_filter if id(sample) not in kept)
        SampleOwnershipRecorder.log_dropped_groups(
            args=args, before=before_filter, after=data, reason="rollout_sample_filter"
        )

        return RolloutFnTrainOutput(samples=data, metrics=self._output.get_metrics(input.trainer_model_id))

    def _recycle(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        self._retry_buffer.append(prompt_group)

    def _drop_unused(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        SampleOwnershipRecorder.log_dropped_samples(args=self.args, samples=prompt_group, reason=reason.value)

    def save(self, directory: Path) -> None:
        state = _FullyAsyncRolloutState(
            retry_buffer=list(self._retry_buffer),
            running=[_copy_and_reset_for_retry(x.prompt_group) for x in self._running_tasks],
            output=self._output.state_dict(),
        )
        save_simple_checkpoint(directory=directory, data=state)

    def load(self, directory: Path) -> None:
        assert self._worker is None, "restore the fully async rollout state before producer startup"
        state: _FullyAsyncRolloutState = load_simple_checkpoint(directory=directory)
        assert not self._retry_buffer, "restore the fully async rollout state before any group was recycled"
        self._retry_buffer = deque([*state.retry_buffer, *state.running])
        self._output.load_state_dict(state.output)


@dataclass(frozen=True)
class _RunningTask:
    prompt_group: list[Sample]
    task: asyncio.Task


@dataclass(frozen=True)
class _FullyAsyncRolloutState:
    retry_buffer: list[list[Sample]]
    running: list[list[Sample]]
    output: Any


def _copy_and_reset_for_retry(prompt_group: list[Sample]) -> list[Sample]:
    copied = copy.deepcopy(prompt_group)
    for sample in copied:
        sample.reset_for_retry()
    return copied


async def _end_worker(worker: asyncio.Task) -> None:
    worker.cancel()
    await asyncio.wait({worker})
