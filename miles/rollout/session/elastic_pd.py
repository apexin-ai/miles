"""Elastic PD Role-Switch Controller for SGLang Disaggregated RL Serving.

Monitors SGLang Router ``/workers`` and worker ``/metrics`` endpoints and dynamically
flips elastic SGLang workers (started with ``--enable-pd-role-switch``) between
``decode`` and ``prefill`` roles at runtime with zero weight reload and zero CUDA
graph recapture:

    1P2D <-> 2P1D

Safe atomic flip protocol:
    1. ``DELETE {router}/workers/{worker_id}`` (drain ingress; ManualPolicy fails over
       stale session keys to remaining healthy workers).
    2. Poll worker ``/metrics`` until ``running == 0, queue == 0, prealloc == 0, xfer == 0``.
       If drain times out, re-register worker in its OLD role (safe rollback).
    3. ``POST {worker_url}/pd_role_switch`` with ``{"new_role": target_role}``.
       If rejected with ``safe_to_restore=True``, re-register in OLD role.
    4. Verify ``GET {worker_url}/get_server_info`` reports ``disaggregation_mode == target_role``.
    5. ``POST {router}/workers`` to register worker in its NEW role (passing
       ``bootstrap_port`` when registering as ``prefill``).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import re
import signal
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

logger = logging.getLogger("elastic_pd")


@dataclass
class ElasticPDConfig:
    router_url: str = "http://127.0.0.1:20002"
    log_file: str = ""
    poll_interval_secs: float = 10.0
    startup_grace_secs: float = 90.0
    min_hold_secs: float = 180.0
    # 1P2D -> 2P1D triggers when P queue/worker >= scale_p_up_queue for up_sustain_secs
    # AND total D running <= scale_p_up_max_d_running (so remaining D can hold decode load).
    scale_p_up_queue: float = 80.0
    scale_p_up_max_d_running: float = 280.0
    up_sustain_secs: float = 30.0
    # 2P1D -> 1P2D triggers when P queue/worker <= scale_p_down_queue for down_sustain_secs
    # AND (total D running >= scale_p_down_min_d_running OR P is nearly idle).
    scale_p_down_queue: float = 20.0
    scale_p_down_min_d_running: float = 180.0
    scale_p_down_idle_queue: float = 5.0
    scale_p_down_idle_running: float = 16.0
    down_sustain_secs: float = 60.0
    # Drain timeouts
    drain_d_to_p_timeout_secs: float = 360.0
    drain_p_to_d_timeout_secs: float = 30.0
    http_timeout_secs: float = 4.0
    switch_timeout_secs: float = 300.0
    decode_cuda_graph_memory_gb: float = 12.0
    default_bootstrap_port: int = 28998
    # Auto-exit if router is gone for this many consecutive seconds (clean shutdown after job ends)
    router_gone_exit_secs: float = 600.0

    @classmethod
    def from_env(cls, router_url: str | None = None, log_file: str | None = None) -> "ElasticPDConfig":
        def _f(name: str, default: float) -> float:
            raw = os.environ.get(name, "").strip()
            return float(raw) if raw else default

        def _i(name: str, default: int) -> int:
            raw = os.environ.get(name, "").strip()
            return int(raw) if raw else default

        return cls(
            router_url=(router_url or os.environ.get("MILES_ELASTIC_PD_ROUTER_URL", "http://127.0.0.1:20002")).rstrip(
                "/"
            ),
            log_file=(log_file or os.environ.get("MILES_ELASTIC_PD_LOG_FILE", "")).strip(),
            poll_interval_secs=_f("MILES_ELASTIC_PD_POLL_SECS", 10.0),
            startup_grace_secs=_f("MILES_ELASTIC_PD_STARTUP_GRACE_SECS", 90.0),
            min_hold_secs=_f("MILES_ELASTIC_PD_MIN_HOLD_SECS", 180.0),
            scale_p_up_queue=_f("MILES_ELASTIC_PD_UP_QUEUE", 80.0),
            scale_p_up_max_d_running=_f("MILES_ELASTIC_PD_UP_MAX_D_RUN", 280.0),
            up_sustain_secs=_f("MILES_ELASTIC_PD_UP_SUSTAIN_SECS", 30.0),
            scale_p_down_queue=_f("MILES_ELASTIC_PD_DOWN_QUEUE", 20.0),
            scale_p_down_min_d_running=_f("MILES_ELASTIC_PD_DOWN_MIN_D_RUN", 180.0),
            scale_p_down_idle_queue=_f("MILES_ELASTIC_PD_DOWN_IDLE_QUEUE", 5.0),
            scale_p_down_idle_running=_f("MILES_ELASTIC_PD_DOWN_IDLE_RUN", 16.0),
            down_sustain_secs=_f("MILES_ELASTIC_PD_DOWN_SUSTAIN_SECS", 60.0),
            drain_d_to_p_timeout_secs=_f("MILES_ELASTIC_PD_DRAIN_D2P_SECS", 360.0),
            drain_p_to_d_timeout_secs=_f("MILES_ELASTIC_PD_DRAIN_P2D_SECS", 30.0),
            switch_timeout_secs=_f("MILES_ELASTIC_PD_SWITCH_TIMEOUT_SECS", 300.0),
            decode_cuda_graph_memory_gb=_f("MILES_ELASTIC_PD_DECODE_CG_MEM_GB", 12.0),
            default_bootstrap_port=_i("MILES_ELASTIC_PD_BOOTSTRAP_PORT", 28998),
            router_gone_exit_secs=_f("MILES_ELASTIC_PD_ROUTER_GONE_EXIT_SECS", 600.0),
        )


@dataclass
class WorkerInfo:
    worker_id: str
    url: str
    worker_type: str  # "prefill" | "decode" | "regular"
    is_healthy: bool
    bootstrap_port: int | None = None
    load: float = 0.0
    # Scraped from /get_server_info
    enable_pd_role_switch: bool = False
    server_mode: str = ""
    weight_version: str = ""
    server_bootstrap_port: int | None = None
    # Scraped from /metrics
    running: float = 0.0
    queue: float = 0.0
    prealloc: float = 0.0
    xfer: float = 0.0
    metrics_ok: bool = False

    @property
    def is_idle(self) -> bool:
        return (
            self.metrics_ok
            and self.running <= 0.0
            and self.queue <= 0.0
            and self.prealloc <= 0.0
            and self.xfer <= 0.0
        )


def _http_json(
    method: str,
    url: str,
    payload: dict | None = None,
    timeout: float = 4.0,
) -> tuple[int, dict | str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body) if body else {}
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if e.fp else str(e)
        try:
            return e.code, json.loads(body) if body else {}
        except json.JSONDecodeError:
            return e.code, body
    except Exception as e:
        return 0, f"ERR:{e}"


def _http_text(url: str, timeout: float = 4.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


_PROM_VAL_RE = re.compile(r"\s([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)$")


def parse_prometheus_sums(text: str) -> dict[str, float]:
    """Sum key SGLang gauge metrics across all dp_ranks."""
    targets = {
        "sglang:num_running_reqs": "running",
        "sglang:num_queue_reqs": "queue",
        "sglang:num_prefill_prealloc_queue_reqs": "prealloc",
        "sglang:num_decode_prealloc_queue_reqs": "prealloc",
        "sglang:num_decode_transfer_queue_reqs": "xfer",
        "sglang:num_prefill_inflight_queue_reqs": "xfer",
    }
    sums = {"running": 0.0, "queue": 0.0, "prealloc": 0.0, "xfer": 0.0}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        brace = line.find("{")
        name = line[:brace] if brace != -1 else line.split(" ", 1)[0]
        key = targets.get(name)
        if key is None:
            continue
        if brace != -1:
            labels = line[brace : line.find("}", brace) + 1]
            # SGLang emits both aggregate (priority="") and per-priority breakdown lines;
            # only count the aggregate line when the priority label is present.
            if 'priority="' in labels and 'priority=""' not in labels:
                continue
        m = _PROM_VAL_RE.search(line)
        if m:
            try:
                sums[key] += float(m.group(1))
            except ValueError:
                pass
    return sums


class ElasticPDController:
    def __init__(self, cfg: ElasticPDConfig):
        self.cfg = cfg
        self._stop = False
        self._start_ts = time.monotonic()
        self._last_flip_ts = 0.0
        self._up_since: float | None = None
        self._down_since: float | None = None
        self._last_weight_version: str | None = None
        self._router_down_since: float | None = None
        self._router_ever_seen = False
        self._flip_count = 0
        # Cache worker_url -> (enable_pd_role_switch, bootstrap_port)
        self._elastic_cache: dict[str, tuple[bool, int]] = {}
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)

    def stop(self) -> None:
        self._stop = True

    def _maybe_discover_router_url(self) -> None:
        if not self.cfg.log_file or not os.path.exists(self.cfg.log_file):
            return
        try:
            with open(self.cfg.log_file, errors="replace") as f:
                text = f.read()
            m = re.findall(r"Launch router with args:.*?'host':\s*'([^']+)'.*?'port':\s*(\d+)", text)
            if m:
                host, port = m[-1]
                discovered = f"http://{host}:{port}"
                if discovered != self.cfg.router_url:
                    logger.info("[ELASTIC-PD] Auto-discovered live router URL from log: %s -> %s", self.cfg.router_url, discovered)
                    self.cfg.router_url = discovered
        except OSError:
            pass

    def list_workers(self) -> list[WorkerInfo] | None:
        status, body = _http_json("GET", f"{self.cfg.router_url}/workers", timeout=self.cfg.http_timeout_secs)
        if status != 200 or not isinstance(body, dict):
            self._maybe_discover_router_url()
            status, body = _http_json("GET", f"{self.cfg.router_url}/workers", timeout=self.cfg.http_timeout_secs)
            if status != 200 or not isinstance(body, dict):
                return None
        raw_workers = body.get("workers") or []
        out: list[WorkerInfo] = []
        for w in raw_workers:
            out.append(
                WorkerInfo(
                    worker_id=str(w.get("id", "")),
                    url=str(w.get("url", "")).rstrip("/"),
                    worker_type=str(w.get("worker_type", "")).lower(),
                    is_healthy=bool(w.get("is_healthy", False)),
                    bootstrap_port=w.get("bootstrap_port"),
                    load=float(w.get("load", 0.0) or 0.0),
                )
            )
        return out

    def _enrich_one(self, w: WorkerInfo) -> WorkerInfo:
        st, info = _http_json("GET", f"{w.url}/get_server_info", timeout=self.cfg.http_timeout_secs)
        if st == 200 and isinstance(info, dict):
            w.server_mode = str(info.get("disaggregation_mode", "")).lower()
            w.weight_version = str(info.get("weight_version", ""))
            ep = bool(info.get("enable_pd_role_switch", False))
            bp = info.get("disaggregation_bootstrap_port")
            bp_int = int(bp) if bp is not None else self.cfg.default_bootstrap_port
            w.enable_pd_role_switch = ep
            w.server_bootstrap_port = bp_int
            self._elastic_cache[w.url] = (ep, bp_int)
        elif w.url in self._elastic_cache:
            w.enable_pd_role_switch, w.server_bootstrap_port = self._elastic_cache[w.url]

        mtext = _http_text(f"{w.url}/metrics", timeout=self.cfg.http_timeout_secs)
        if mtext is not None:
            sums = parse_prometheus_sums(mtext)
            w.running = sums["running"]
            w.queue = sums["queue"]
            w.prealloc = sums["prealloc"]
            w.xfer = sums["xfer"]
            w.metrics_ok = True
        return w

    def snapshot_workers(self) -> list[WorkerInfo] | None:
        workers = self.list_workers()
        if workers is None:
            return None
        if not workers:
            return []
        futs = [self._pool.submit(self._enrich_one, w) for w in workers]
        return [f.result() for f in futs]

    def _delete_worker(self, worker: WorkerInfo) -> bool:
        wid = urllib.parse.quote(worker.worker_id, safe="")
        st, body = _http_json("DELETE", f"{self.cfg.router_url}/workers/{wid}", timeout=10.0)
        if st in (200, 202, 204):
            logger.info("[ELASTIC-PD] Removed worker %s (%s, id=%s) from router", worker.url, worker.worker_type, worker.worker_id)
            return True
        logger.warning("[ELASTIC-PD] DELETE /workers/%s failed: status=%d body=%s", worker.worker_id, st, body)
        return False

    def _add_worker(self, url: str, worker_type: str, bootstrap_port: int | None) -> bool:
        payload: dict[str, object] = {"url": url, "worker_type": worker_type}
        if worker_type == "prefill":
            payload["bootstrap_port"] = bootstrap_port or self.cfg.default_bootstrap_port
        st, body = _http_json("POST", f"{self.cfg.router_url}/workers", payload=payload, timeout=15.0)
        if st in (200, 201, 202):
            logger.info("[ELASTIC-PD] Registered worker %s as %s (bp=%s)", url, worker_type, payload.get("bootstrap_port"))
            return True
        logger.error("[ELASTIC-PD] POST /workers failed for %s (%s): status=%d body=%s", url, worker_type, st, body)
        return False

    def _wait_idle(self, url: str, timeout_secs: float) -> tuple[bool, dict[str, float]]:
        deadline = time.monotonic() + timeout_secs
        last = {"running": -1.0, "queue": -1.0, "prealloc": -1.0, "xfer": -1.0}
        while time.monotonic() < deadline and not self._stop:
            mtext = _http_text(f"{url}/metrics", timeout=self.cfg.http_timeout_secs)
            if mtext is not None:
                last = parse_prometheus_sums(mtext)
                if last["running"] <= 0.0 and last["queue"] <= 0.0 and last["prealloc"] <= 0.0 and last["xfer"] <= 0.0:
                    return True, last
            time.sleep(1.0)
        return False, last

    def flip_worker(self, worker: WorkerInfo, target_role: str) -> bool:
        old_role = worker.worker_type
        bp = worker.server_bootstrap_port or worker.bootstrap_port or self.cfg.default_bootstrap_port
        t0 = time.monotonic()
        logger.info(
            "[ELASTIC-PD] Starting flip %s: %s -> %s (run=%.0f q=%.0f bp=%d)",
            worker.url,
            old_role,
            target_role,
            worker.running,
            worker.queue,
            bp,
        )
        if not self._delete_worker(worker):
            return False

        drain_timeout = (
            self.cfg.drain_d_to_p_timeout_secs if target_role == "prefill" else self.cfg.drain_p_to_d_timeout_secs
        )
        drained, last = self._wait_idle(worker.url, drain_timeout)
        t_drain = time.monotonic() - t0
        if not drained:
            logger.warning(
                "[ELASTIC-PD] Drain timed out after %.1fs for %s (last=%s); rolling back to %s",
                t_drain,
                worker.url,
                last,
                old_role,
            )
            self._add_worker(worker.url, old_role, bp)
            self._last_flip_ts = time.monotonic()
            return False

        t_sw0 = time.monotonic()
        sw_payload: dict[str, Any] = {"new_role": target_role}
        if target_role == "decode":
            # Required on first prefill->decode flip when elastic node booted in prefill mode
            # without decode CUDA graphs (role_switch.py checks headroom before lazy capture).
            sw_payload["decode_cuda_graph_memory_gb"] = self.cfg.decode_cuda_graph_memory_gb
        st, resp = _http_json(
            "POST",
            f"{worker.url}/pd_role_switch",
            payload=sw_payload,
            timeout=self.cfg.switch_timeout_secs,
        )
        t_sw = time.monotonic() - t_sw0
        ok = st == 200 and isinstance(resp, dict) and bool(resp.get("success", False))
        if not ok:
            safe = isinstance(resp, dict) and bool(resp.get("safe_to_restore", False))
            logger.error(
                "[ELASTIC-PD] POST %s/pd_role_switch -> %s FAILED (status=%d, safe_to_restore=%s): %s",
                worker.url,
                target_role,
                st,
                safe,
                resp,
            )
            if safe:
                self._add_worker(worker.url, old_role, bp)
            self._last_flip_ts = time.monotonic()
            return False

        # Verify /get_server_info reflects the new role
        st_info, info = _http_json("GET", f"{worker.url}/get_server_info", timeout=self.cfg.http_timeout_secs)
        live_mode = info.get("disaggregation_mode") if (st_info == 200 and isinstance(info, dict)) else "?"
        if live_mode != target_role:
            logger.warning(
                "[ELASTIC-PD] Post-switch /get_server_info returned mode=%r (expected %r); continuing registration",
                live_mode,
                target_role,
            )

        if not self._add_worker(worker.url, target_role, bp):
            return False

        self._last_flip_ts = time.monotonic()
        self._up_since = None
        self._down_since = None
        self._flip_count += 1
        logger.info(
            "[ELASTIC-PD] Flip #%d SUCCEEDED: %s %s -> %s (drain=%.2fs, switch=%.2fs, total=%.2fs, info_mode=%s)",
            self._flip_count,
            worker.url,
            old_role,
            target_role,
            t_drain,
            t_sw,
            time.monotonic() - t0,
            live_mode,
        )
        return True

    def evaluate_once(self, workers: list[WorkerInfo], now: float) -> tuple[WorkerInfo, str] | None:
        """Pure decision step (unit-testable): returns (worker, target_role) or None."""
        p_workers = [w for w in workers if w.worker_type == "prefill" and w.is_healthy]
        d_workers = [w for w in workers if w.worker_type == "decode" and w.is_healthy]
        if not p_workers or not d_workers:
            self._up_since = None
            self._down_since = None
            return None

        # Guard: skip if any worker metrics failed or weight_versions are mid-sync / inconsistent
        if not all(w.metrics_ok for w in p_workers + d_workers):
            self._up_since = None
            self._down_since = None
            return None

        wvs = {w.weight_version for w in p_workers + d_workers if w.weight_version}
        if len(wvs) > 1:
            logger.info("[ELASTIC-PD] Weight sync in progress (wvs=%s); pausing switch check", sorted(wvs))
            self._up_since = None
            self._down_since = None
            return None
        if len(wvs) == 1:
            wv = next(iter(wvs))
            if self._last_weight_version is not None and wv != self._last_weight_version:
                logger.info("[ELASTIC-PD] Weight version changed %s -> %s; resetting hold window", self._last_weight_version, wv)
                self._up_since = None
                self._down_since = None
            self._last_weight_version = wv

        if (now - self._start_ts) < self.cfg.startup_grace_secs:
            return None
        if self._last_flip_ts > 0.0 and (now - self._last_flip_ts) < self.cfg.min_hold_secs:
            return None

        p_queue_total = sum(w.queue for w in p_workers)
        p_running_total = sum(w.running for w in p_workers)
        p_queue_avg = p_queue_total / len(p_workers)
        d_running_total = sum(w.running for w in d_workers)

        # Case 1: Scale P up (decode -> prefill)
        elastic_d = [w for w in d_workers if w.enable_pd_role_switch]
        can_scale_up = (
            len(d_workers) >= 2
            and bool(elastic_d)
            and p_queue_avg >= self.cfg.scale_p_up_queue
            and d_running_total <= self.cfg.scale_p_up_max_d_running
        )
        if can_scale_up:
            self._down_since = None
            if self._up_since is None:
                self._up_since = now
                logger.info(
                    "[ELASTIC-PD] Scale-P-UP condition met: p_q_avg=%.1f (>=%.0f), d_run=%.0f (<=%.0f); sustaining %.0fs",
                    p_queue_avg,
                    self.cfg.scale_p_up_queue,
                    d_running_total,
                    self.cfg.scale_p_up_max_d_running,
                    self.cfg.up_sustain_secs,
                )
            elif (now - self._up_since) >= self.cfg.up_sustain_secs:
                # Pick the elastic decode worker with lowest current running load (fastest drain)
                cand = min(elastic_d, key=lambda x: x.running + x.queue)
                return cand, "prefill"
            return None
        else:
            self._up_since = None

        # Case 2: Scale P down (prefill -> decode)
        elastic_p = [w for w in p_workers if w.enable_pd_role_switch]
        p_nearly_idle = (
            p_queue_avg <= self.cfg.scale_p_down_idle_queue and p_running_total <= self.cfg.scale_p_down_idle_running
        )
        can_scale_down = (
            len(p_workers) >= 2
            and bool(elastic_p)
            and p_queue_avg <= self.cfg.scale_p_down_queue
            and (d_running_total >= self.cfg.scale_p_down_min_d_running or p_nearly_idle)
        )
        if can_scale_down:
            if self._down_since is None:
                self._down_since = now
                logger.info(
                    "[ELASTIC-PD] Scale-P-DOWN condition met: p_q_avg=%.1f (<=%.0f), d_run=%.0f (min=%.0f, p_idle=%s); sustaining %.0fs",
                    p_queue_avg,
                    self.cfg.scale_p_down_queue,
                    d_running_total,
                    self.cfg.scale_p_down_min_d_running,
                    p_nearly_idle,
                    self.cfg.down_sustain_secs,
                )
            elif (now - self._down_since) >= self.cfg.down_sustain_secs:
                cand = min(elastic_p, key=lambda x: x.running + x.queue)
                return cand, "decode"
            return None
        else:
            self._down_since = None

        return None

    def run_forever(self) -> None:
        logger.info(
            "[ELASTIC-PD] Started daemon: router=%s poll=%.0fs grace=%.0fs min_hold=%.0fs "
            "up=(p_q>=%.0f, d_run<=%.0f, %.0fs) down=(p_q<=%.0f, d_run>=%.0f, %.0fs)",
            self.cfg.router_url,
            self.cfg.poll_interval_secs,
            self.cfg.startup_grace_secs,
            self.cfg.min_hold_secs,
            self.cfg.scale_p_up_queue,
            self.cfg.scale_p_up_max_d_running,
            self.cfg.up_sustain_secs,
            self.cfg.scale_p_down_queue,
            self.cfg.scale_p_down_min_d_running,
            self.cfg.down_sustain_secs,
        )
        tick = 0
        while not self._stop:
            now = time.monotonic()
            workers = self.snapshot_workers()
            if workers is None:
                if self._router_ever_seen:
                    if self._router_down_since is None:
                        self._router_down_since = now
                    elif (now - self._router_down_since) >= self.cfg.router_gone_exit_secs:
                        logger.info("[ELASTIC-PD] Router unreachable for %.0fs; exiting cleanly.", self.cfg.router_gone_exit_secs)
                        break
                time.sleep(self.cfg.poll_interval_secs)
                continue

            self._router_ever_seen = True
            self._router_down_since = None
            tick += 1

            if tick % 6 == 1:
                p_ws = [w for w in workers if w.worker_type == "prefill"]
                d_ws = [w for w in workers if w.worker_type == "decode"]
                el = [f"{w.url}({w.worker_type})" for w in workers if w.enable_pd_role_switch]
                logger.info(
                    "[ELASTIC-PD] Status: %dP%dD | P(run=%.0f,q=%.0f) D(run=%.0f,q=%.0f) elastic=%s flips=%d",
                    len(p_ws),
                    len(d_ws),
                    sum(w.running for w in p_ws),
                    sum(w.queue for w in p_ws),
                    sum(w.running for w in d_ws),
                    sum(w.queue for w in d_ws),
                    el,
                    self._flip_count,
                )

            decision = self.evaluate_once(workers, now)
            if decision is not None:
                cand, target_role = decision
                self.flip_worker(cand, target_role)

            time.sleep(self.cfg.poll_interval_secs)


def main() -> int:
    parser = argparse.ArgumentParser(description="Miles Elastic PD Role-Switch Controller")
    parser.add_argument("--router-url", default=None, help="SGLang Router base URL")
    parser.add_argument("--log-file", default=None, help="Training log file for dynamic router host:port discovery")
    parser.add_argument(
        "--once-switch-to",
        choices=["prefill", "decode"],
        default=None,
        help="Immediately find an eligible elastic worker and flip it once (for testing)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s %(levelname)s %(name)s] %(message)s",
        stream=sys.stdout,
    )
    cfg = ElasticPDConfig.from_env(router_url=args.router_url, log_file=args.log_file)
    ctrl = ElasticPDController(cfg)

    def _handle_sig(signum, _frame):
        logger.info("[ELASTIC-PD] Received signal %d, stopping...", signum)
        ctrl.stop()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    if args.once_switch_to:
        workers = ctrl.snapshot_workers()
        if not workers:
            logger.error("No workers discovered from %s", cfg.router_url)
            return 2
        src_role = "decode" if args.once_switch_to == "prefill" else "prefill"
        cands = [w for w in workers if w.worker_type == src_role and w.enable_pd_role_switch]
        if not cands:
            logger.error(
                "No elastic %s worker found among: %s",
                src_role,
                [(w.url, w.worker_type, w.enable_pd_role_switch) for w in workers],
            )
            return 3
        ok = ctrl.flip_worker(cands[0], args.once_switch_to)
        return 0 if ok else 1

    ctrl.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
