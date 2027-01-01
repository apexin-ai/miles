"""Standalone session-server process: HTTP chassis + upstream proxy transport.

- ``SessionServer`` is a FastAPI app plus one shared aiohttp client; ``do_proxy`` forwards a request to the inference router (sglang or miles) — which does the load balancing to worker engines — and returns the raw result, or a 502 JSON error on transport failure.
- Session/TITO logic lives in ``core.SessionCore``; ``setup_session_routes`` (``sessions.py``) wires the HTTP routes to it.
- Standalone (own process, own event loop) so sessions also work with the SGLang Rust Router or any other backend, decoupled from the Miles Router.
- ``run_session_server`` is the subprocess entry point: fresh interpreter, so it configures logging and the process title itself, then serves uvicorn.
"""

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager

import aiohttp
import setproctitle
import uvicorn
from aiohttp.helpers import get_env_proxy_for_url
from fastapi import FastAPI
from yarl import URL

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.core import ProxyRequest
from miles.rollout.session.kv_cache_stats import parse_sglang_kv_metrics
from miles.rollout.session.sessions import setup_session_routes
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.workers.argv_utils import parse_config_argv

logger = logging.getLogger(__name__)

# Request headers that must not be forwarded verbatim to the upstream backend. A forwarded
# "Expect: 100-continue" makes aiohttp wait for a 100 response before sending the body.
_DROP_REQUEST_HEADERS = ("content-length", "transfer-encoding", "host", "expect")


class _TimedBytesPayload(aiohttp.BytesPayload):
    def __init__(self, body: bytes, *, timeout: float):
        super().__init__(body)
        self._write_timeout = timeout

    async def write(self, writer) -> None:
        await self.write_with_length(writer, None)

    async def write_with_length(self, writer, content_length: int | None) -> None:
        body = self._value if content_length is None else self._value[:content_length]
        # aiohttp's read deadline starts after upload; bound a stalled upload separately.
        await asyncio.wait_for(writer.write(body), timeout=self._write_timeout)


class SessionServer:
    """Lightweight FastAPI server that manages sessions and proxies inference
    requests through the inference router (sglang or miles)."""

    def __init__(self, config: SessionServerConfig):
        self.config = config
        self.backend_url = config.backend_url
        self.app = FastAPI(lifespan=self._lifespan)
        self._decode_order_probe_lock = asyncio.Lock()

        # Every turn's backend reply is megabytes (per-token logprobs, R3). aiohttp parses it in C;
        # httpx's pure-Python client path took 35-40% of a saturated server's CPU.
        # Connecting (pool wait included) and each socket read; the payload bounds writing.
        self.timeout = aiohttp.ClientTimeout(total=None, connect=config.timeout, sock_read=config.timeout)
        self.client: aiohttp.ClientSession
        self._weight_version_cache: tuple[float, str | None] = (0.0, None)
        # Read the proxy environment once, as httpx did: aiohttp's trust_env re-reads it, and ~/.netrc,
        # on a worker thread for every request.
        try:
            self.proxy, self.proxy_auth = get_env_proxy_for_url(URL(self.backend_url))
        except LookupError:
            self.proxy, self.proxy_auth = None, None

        # `retract` may recompute earlier rows and must return full R3; all other
        # pause modes preserve prior rows and can request only the appended R3.
        self.use_addition_r3 = config.pause_generation_mode != "retract"
        self._core = setup_session_routes(self.app, self, config, use_addition_r3=self.use_addition_r3)

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        # Bind the client to uvicorn's running loop before accepting requests.
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=1024, keepalive_timeout=5),
            timeout=self.timeout,
        ) as client:
            self.client = client
            prewarm_task: asyncio.Task | None = None
            kv_stats_task: asyncio.Task | None = None
            tiered = getattr(self._core, "_tiered_decode", None)
            if tiered is not None and getattr(tiered, "enabled", False) and not tiered.config.fast_backend_url:

                async def _prewarm_tiered_decode() -> None:
                    while True:
                        try:
                            await tiered.refresh_topology(self, force=True)
                            if getattr(tiered, "_topology_ready", False):
                                return
                        except asyncio.CancelledError:
                            raise
                        except Exception:
                            logger.debug("[TIERED-DECODE] startup topology prewarm retry", exc_info=True)
                        await asyncio.sleep(2.0)

                prewarm_task = asyncio.create_task(_prewarm_tiered_decode())

            kv_stats = getattr(self._core, "_kv_stats", None)
            if kv_stats is not None and getattr(kv_stats, "enabled", False):
                kv_stats_task = asyncio.create_task(self._run_kv_cache_stats_loop())
            try:
                yield
            finally:
                for task in (prewarm_task, kv_stats_task):
                    if task is not None and not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass
                if self._core is not None:
                    await self._core.close()

    async def do_proxy(
        self,
        request: ProxyRequest,
        path: str,
        *,
        body: bytes,
        headers: dict,
        backend_url: str | None = None,
    ) -> dict:
        base_url = (backend_url or self.backend_url).rstrip("/")
        url = f"{base_url}/{path}"
        if request.query:
            url = f"{url}?{request.query}"

        headers = {k: v for k, v in headers.items() if k.lower() not in _DROP_REQUEST_HEADERS}

        # Retry fast transient transport/502 blips (e.g. sglang-router stale keep-alive
        # race to remote workers where the request fails in <5s before generation starts).
        allow_fast_retry = self.timeout.sock_read is None or self.timeout.sock_read > 5.0
        retry_backoffs = (0.5, 1.5) if allow_fast_retry else ()
        for attempt in range(len(retry_backoffs) + 1):
            t0 = time.monotonic()
            try:
                # The body is read inside the try: a reply cut off mid-body is a transport error (502), as with httpx.
                # skip_auto_headers: a request without Content-Type reaches the backend without one (SGLang then
                # parses JSON), instead of aiohttp's application/octet-stream.
                async with self.client.request(
                    request.method,
                    url,
                    data=_TimedBytesPayload(body, timeout=self.timeout.sock_read),
                    headers=headers,
                    allow_redirects=False,
                    skip_auto_headers=("Content-Type",),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                ) as response:
                    content = await response.read()
                if response.status in (502, 503) and (time.monotonic() - t0) < 5.0 and attempt < len(retry_backoffs):
                    logger.warning(
                        "Fast upstream HTTP %d for %s %s (%.2fs), retrying attempt %d/%d",
                        response.status,
                        request.method,
                        path,
                        time.monotonic() - t0,
                        attempt + 1,
                        len(retry_backoffs),
                    )
                    await asyncio.sleep(retry_backoffs[attempt])
                    continue
                return {
                    "request_body": body,
                    "response_body": content,
                    "status_code": response.status,
                    # Lower-case keys, as httpx returned them: callers look up "content-type".
                    "headers": {k.lower(): v for k, v in response.headers.items()},
                }
            # ValueError: aiohttp refuses to send a CR/LF header value (e.g. in a session id), which httpx raised as a
            # transport error.
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                if (
                    not isinstance(exc, (TimeoutError, aiohttp.ServerTimeoutError))
                    and isinstance(exc, (aiohttp.ClientConnectorError, aiohttp.ServerDisconnectedError, aiohttp.ClientOSError))
                    and (time.monotonic() - t0) < 5.0
                    and attempt < len(retry_backoffs)
                ):
                    logger.warning(
                        "Fast proxy transport error for %s %s (%.2fs): %s; retrying attempt %d/%d",
                        request.method,
                        path,
                        time.monotonic() - t0,
                        exc,
                        attempt + 1,
                        len(retry_backoffs),
                    )
                    await asyncio.sleep(retry_backoffs[attempt])
                    continue
                logger.warning("Proxy transport error for %s %s: %s", request.method, path, exc)
                error_body = json.dumps({"error": f"backend transport error: {type(exc).__name__}: {exc}"}).encode()
                return {
                    "request_body": body,
                    "response_body": error_body,
                    "status_code": 502,
                    "headers": {"content-type": "application/json"},
                }

    async def open_stream(
        self,
        request: ProxyRequest,
        path: str,
        *,
        body: bytes,
        headers: dict,
        backend_url: str | None = None,
    ) -> dict:
        """Open a streaming upstream response without buffering its body.

        On HTTP 200, returns ``{"status_code": 200, "headers": ..., "stream": response}``
        (caller MUST close ``response``). On non-200 or transport error, drains/closes the
        upstream response and returns a ``do_proxy``-shaped dict with ``stream=None``.
        """
        base_url = (backend_url or self.backend_url).rstrip("/")
        url = f"{base_url}/{path}"
        if request.query:
            url = f"{url}?{request.query}"

        headers = {k: v for k, v in headers.items() if k.lower() not in _DROP_REQUEST_HEADERS}
        allow_fast_retry = self.timeout.sock_read is None or self.timeout.sock_read > 5.0
        retry_backoffs = (0.5, 1.5) if allow_fast_retry else ()

        for attempt in range(len(retry_backoffs) + 1):
            t0 = time.monotonic()
            response = None
            try:
                response = await self.client.request(
                    request.method,
                    url,
                    data=_TimedBytesPayload(body, timeout=self.timeout.sock_read),
                    headers=headers,
                    allow_redirects=False,
                    skip_auto_headers=("Content-Type",),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                )
                status = response.status
                lower_headers = {k.lower(): v for k, v in response.headers.items()}
                if status == 200:
                    return {
                        "request_body": body,
                        "response_body": b"",
                        "status_code": 200,
                        "headers": lower_headers,
                        "stream": response,
                    }
                content = await response.read()
                response.close()
                response = None
                if status in (502, 503) and (time.monotonic() - t0) < 5.0 and attempt < len(retry_backoffs):
                    logger.warning(
                        "Fast upstream stream HTTP %d for %s %s (%.2fs), retrying attempt %d/%d",
                        status,
                        request.method,
                        path,
                        time.monotonic() - t0,
                        attempt + 1,
                        len(retry_backoffs),
                    )
                    await asyncio.sleep(retry_backoffs[attempt])
                    continue
                return {
                    "request_body": body,
                    "response_body": content,
                    "status_code": status,
                    "headers": lower_headers,
                    "stream": None,
                }
            except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
                if response is not None:
                    response.close()
                if (
                    not isinstance(exc, (TimeoutError, aiohttp.ServerTimeoutError))
                    and isinstance(
                        exc, (aiohttp.ClientConnectorError, aiohttp.ServerDisconnectedError, aiohttp.ClientOSError)
                    )
                    and (time.monotonic() - t0) < 5.0
                    and attempt < len(retry_backoffs)
                ):
                    logger.warning(
                        "Fast stream transport error for %s %s (%.2fs): %s; retrying attempt %d/%d",
                        request.method,
                        path,
                        time.monotonic() - t0,
                        exc,
                        attempt + 1,
                        len(retry_backoffs),
                    )
                    await asyncio.sleep(retry_backoffs[attempt])
                    continue
                logger.warning("Stream transport error for %s %s: %s", request.method, path, exc)
                error_body = json.dumps({"error": f"backend transport error: {type(exc).__name__}: {exc}"}).encode()
                return {
                    "request_body": body,
                    "response_body": error_body,
                    "status_code": 502,
                    "headers": {"content-type": "application/json"},
                    "stream": None,
                }

    async def list_decode_workers(self) -> list[dict]:
        """Return healthy decode workers in sglang_router registry order, enriched with server capacity."""
        timeout = aiohttp.ClientTimeout(total=3.0)
        async with self.client.get(
            f"{self.backend_url.rstrip('/')}/workers",
            timeout=timeout,
            proxy=self.proxy,
            proxy_auth=self.proxy_auth,
        ) as resp:
            if resp.status != 200:
                return []
            data = await resp.json(content_type=None)
        raw_workers = data.get("workers") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        decode_workers: list[dict] = []
        for w in raw_workers:
            if not isinstance(w, dict):
                continue
            wtype = str(w.get("worker_type") or "").lower()
            is_healthy = w.get("is_healthy", True)
            if wtype == "decode" and is_healthy:
                decode_workers.append({"url": str(w.get("url") or "").rstrip("/")})

        async def _enrich(entry: dict) -> None:
            wurl = entry.get("url")
            if not wurl:
                return
            try:
                async with self.client.get(
                    f"{wurl}/get_server_info",
                    timeout=aiohttp.ClientTimeout(total=2.0),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                ) as info_resp:
                    if info_resp.status == 200:
                        info = await info_resp.json(content_type=None)
                        if isinstance(info, dict):
                            if info.get("max_running_requests") is not None:
                                entry["max_running_requests"] = int(info["max_running_requests"])
                            cg = info.get("cuda_graph_max_bs_decode") or info.get("cuda_graph_max_bs")
                            if cg is not None:
                                entry["cuda_graph_max_bs"] = int(cg)
            except Exception:
                logger.debug("Failed to probe /get_server_info for decode worker %s", wurl, exc_info=True)

        if len(decode_workers) >= 2:
            await asyncio.gather(*(_enrich(entry) for entry in decode_workers))
            if len(decode_workers) == 2:
                decode_workers = await self._align_decode_workers_to_target_index(decode_workers)
        return decode_workers

    async def list_prefill_workers(self) -> list[dict]:
        """Return healthy prefill workers enriched with live queue & running counts from /metrics."""
        timeout = aiohttp.ClientTimeout(total=3.0)
        async with self.client.get(
            f"{self.backend_url.rstrip('/')}/workers",
            timeout=timeout,
            proxy=self.proxy,
            proxy_auth=self.proxy_auth,
        ) as resp:
            if resp.status != 200:
                return []
            data = await resp.json(content_type=None)
        raw_workers = data.get("workers") if isinstance(data, dict) else (data if isinstance(data, list) else [])
        prefill_workers: list[dict] = []
        for w in raw_workers:
            if not isinstance(w, dict):
                continue
            wtype = str(w.get("worker_type") or "").lower()
            is_healthy = w.get("is_healthy", True)
            if wtype == "prefill" and is_healthy:
                url = str(w.get("url") or "").rstrip("/")
                if url:
                    prefill_workers.append({"url": url, "queue_reqs": 0.0, "running_reqs": 0.0})
        prefill_workers.sort(key=lambda e: e["url"])

        async def _enrich_metrics(entry: dict) -> None:
            wurl = entry["url"]
            try:
                async with self.client.get(
                    f"{wurl}/metrics",
                    timeout=aiohttp.ClientTimeout(total=2.0),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                ) as mresp:
                    if mresp.status != 200:
                        return
                    txt = await mresp.text()
                q_total = 0.0
                r_total = 0.0
                for ln in txt.splitlines():
                    if ln.startswith("sglang:num_queue_reqs"):
                        parts = ln.split()
                        if len(parts) >= 2:
                            q_total += float(parts[-1])
                    elif ln.startswith("sglang:num_running_reqs"):
                        parts = ln.split()
                        if len(parts) >= 2:
                            r_total += float(parts[-1])
                entry["queue_reqs"] = q_total
                entry["running_reqs"] = r_total
            except Exception:
                logger.debug("Failed to scrape /metrics for prefill worker %s", wurl, exc_info=True)

        if len(prefill_workers) >= 2:
            await asyncio.gather(*(_enrich_metrics(entry) for entry in prefill_workers))
        return prefill_workers

    async def scrape_all_workers_kv_metrics(self) -> list[dict]:
        """Scrape KV cache Prometheus counters from every healthy worker (prefill, decode, regular)."""
        base_url = self.backend_url.rstrip("/")
        workers: list[dict] = []
        try:
            async with self.client.get(
                f"{base_url}/workers",
                timeout=aiohttp.ClientTimeout(total=3.0),
                proxy=self.proxy,
                proxy_auth=self.proxy_auth,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    raw_workers = (
                        data.get("workers") if isinstance(data, dict) else (data if isinstance(data, list) else [])
                    )
                    for w in raw_workers:
                        if not isinstance(w, dict):
                            continue
                        if not w.get("is_healthy", True):
                            continue
                        wurl = str(w.get("url") or "").rstrip("/")
                        wtype = str(w.get("worker_type") or "regular").lower()
                        if wurl:
                            workers.append({"url": wurl, "role": wtype})
                elif resp.status == 404:
                    # Direct SGLang server without a router: scrape backend_url directly.
                    workers.append({"url": base_url, "role": "regular"})
                else:
                    return []
        except Exception:
            logger.debug("[SESSION-KV-CACHE] Failed to query /workers from %s", base_url, exc_info=True)
            return []

        if not workers:
            return []

        async def _scrape_one(entry: dict) -> dict | None:
            wurl = entry["url"]
            try:
                async with self.client.get(
                    f"{wurl}/metrics",
                    timeout=aiohttp.ClientTimeout(total=2.0),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                ) as mresp:
                    if mresp.status != 200:
                        return None
                    txt = await mresp.text()
                parsed = parse_sglang_kv_metrics(txt)
                return {
                    "url": wurl,
                    "role": entry["role"],
                    "prompt_tokens_total": parsed["prompt_tokens_total"],
                    "cached_tokens_total": parsed["cached_tokens_total"],
                    "hicache_host_used_tokens": parsed["hicache_host_used_tokens"],
                }
            except Exception:
                logger.debug("[SESSION-KV-CACHE] Failed to scrape /metrics from %s", wurl, exc_info=True)
                return None

        results = await asyncio.gather(*(_scrape_one(w) for w in workers))
        return [r for r in results if r is not None]

    async def _run_kv_cache_stats_loop(self) -> None:
        """Periodically scrape engine KV metrics and emit ``[SESSION-KV-CACHE]`` summaries."""
        kv_stats = getattr(self._core, "_kv_stats", None)
        if kv_stats is None or not kv_stats.enabled:
            return

        # Establish initial counter baselines right after startup.
        try:
            initial_metrics = await self.scrape_all_workers_kv_metrics()
            if initial_metrics:
                kv_stats.record_engine_metrics(initial_metrics)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("[SESSION-KV-CACHE] Initial metrics baseline scrape failed", exc_info=True)

        last_log_ts = time.monotonic()
        while True:
            await asyncio.sleep(kv_stats.scrape_interval_secs)
            try:
                workers_metrics = await self.scrape_all_workers_kv_metrics()
                if workers_metrics:
                    kv_stats.record_engine_metrics(workers_metrics)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("[SESSION-KV-CACHE] Periodic metrics scrape failed", exc_info=True)

            now = time.monotonic()
            if (now - last_log_ts) >= kv_stats.log_interval_secs:
                try:
                    kv_stats.log_summary(logger)
                except Exception:
                    logger.debug("[SESSION-KV-CACHE] Failed to emit periodic summary log", exc_info=True)
                last_log_ts = now

    async def _align_decode_workers_to_target_index(self, decode_workers: list[dict]) -> list[dict]:
        """Empirically align 2 decode workers to sglang_router's internal `get_decode_workers()` index order.

        `GET /workers` iterates a Rust DashMap in arbitrary hash order, whereas `X-SMG-Target-Worker: 0`
        indexes `worker_registry.get_decode_workers()`. Sending one cached 1-token probe with
        `X-SMG-Target-Worker: 0` and checking which decode worker's request counter increments guarantees
        exact 0/1 alignment regardless of registration or hash order.
        """
        urls = [w["url"] for w in decode_workers]
        cache_key = frozenset(urls)
        cached_order = getattr(self, "_verified_decode_order_cache", {}).get(cache_key)
        if cached_order is not None and set(cached_order) == set(urls):
            by_url = {w["url"]: w for w in decode_workers}
            return [by_url[u] for u in cached_order]

        async with self._decode_order_probe_lock:
            cached_order = getattr(self, "_verified_decode_order_cache", {}).get(cache_key)
            if cached_order is not None and set(cached_order) == set(urls):
                by_url = {w["url"]: w for w in decode_workers}
                return [by_url[u] for u in cached_order]

            async def _req_count(wurl: str) -> float | None:
                try:
                    async with self.client.get(
                        f"{wurl}/metrics",
                        timeout=aiohttp.ClientTimeout(total=2.0),
                        proxy=self.proxy,
                        proxy_auth=self.proxy_auth,
                    ) as mresp:
                        if mresp.status != 200:
                            return None
                        txt = await mresp.text()
                    # Fresh SGLang decode servers emit no request counter lines before
                    # their first completed request; treat absent counters on HTTP 200 as 0.0.
                    num_reqs = 0.0
                    found_num_reqs = False
                    e2e_cnt = 0.0
                    for ln in txt.splitlines():
                        if ln.startswith("sglang:num_requests_total"):
                            parts = ln.split()
                            if len(parts) >= 2:
                                num_reqs += float(parts[-1])
                                found_num_reqs = True
                        elif ln.startswith("sglang:e2e_request_latency_seconds_count"):
                            parts = ln.split()
                            if len(parts) >= 2:
                                e2e_cnt += float(parts[-1])
                    return num_reqs if found_num_reqs else e2e_cnt
                except Exception:
                    return None

            before = await asyncio.gather(*(_req_count(u) for u in urls))
            if any(v is None for v in before):
                logger.warning("[TIERED-DECODE] Failed to scrape /metrics before index probe: %s", before)
                return decode_workers

            model_name = self.config.hf_checkpoint or "default"
            try:
                probe_body = json.dumps(
                    {
                        "model": model_name,
                        "messages": [{"role": "user", "content": "."}],
                        "max_tokens": 1,
                        "stream": False,
                    }
                ).encode()
                async with self.client.post(
                    f"{self.backend_url.rstrip('/')}/v1/chat/completions",
                    data=probe_body,
                    headers={
                        "content-type": "application/json",
                        "X-SMG-Routing-Key": "__tiered_decode_idx_probe__",
                        "X-SMG-Target-Worker": "0",
                    },
                    timeout=aiohttp.ClientTimeout(total=15.0),
                    proxy=self.proxy,
                    proxy_auth=self.proxy_auth,
                ) as presp:
                    pbody = await presp.read()
                    if presp.status != 200:
                        logger.warning(
                            "[TIERED-DECODE] Index probe returned HTTP %d: %s",
                            presp.status,
                            pbody[:200],
                        )
                        return decode_workers
            except Exception:
                logger.warning("[TIERED-DECODE] Index probe failed; keeping /workers order", exc_info=True)
                return decode_workers

            after = await asyncio.gather(*(_req_count(u) for u in urls))
            if any(v is None for v in after):
                logger.warning("[TIERED-DECODE] Failed to scrape /metrics after index probe: %s", after)
                return decode_workers
            deltas = [after[i] - before[i] for i in range(2)]
            idx0 = None
            if deltas[0] > 0 and deltas[1] == 0:
                idx0 = 0
            elif deltas[1] > 0 and deltas[0] == 0:
                idx0 = 1
            elif deltas[0] != deltas[1]:
                idx0 = 0 if deltas[0] > deltas[1] else 1
            if idx0 is None:
                logger.warning(
                    "[TIERED-DECODE] Ambiguous index probe deltas=%s (before=%s after=%s); keeping /workers order",
                    deltas,
                    before,
                    after,
                )
                return decode_workers
            ordered = [decode_workers[idx0], decode_workers[1 - idx0]]
            if not hasattr(self, "_verified_decode_order_cache"):
                self._verified_decode_order_cache = {}
            self._verified_decode_order_cache[cache_key] = [ordered[0]["url"], ordered[1]["url"]]
            logger.info(
                "[TIERED-DECODE] Verified X-SMG-Target-Worker index order via probe: idx0=%s (max_reqs=%s), idx1=%s (max_reqs=%s), deltas=%s",
                ordered[0]["url"],
                ordered[0].get("max_running_requests"),
                ordered[1]["url"],
                ordered[1].get("max_running_requests"),
                deltas,
            )
            return ordered

    async def get_weight_version(self, routing_headers: dict | None = None, *, ttl_secs: float = 3.0) -> str | None:
        """Query and briefly cache the inference fleet's current ``weight_version``."""
        now = time.monotonic()
        cached_ts, cached_val = self._weight_version_cache
        if cached_val is not None and (now - cached_ts) < ttl_secs:
            return cached_val
        headers = {}
        if routing_headers:
            for k, v in routing_headers.items():
                if k.lower() == "x-smg-routing-key":
                    headers[k] = v
        try:
            async with self.client.get(
                f"{self.backend_url}/model_info",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=3.0),
                proxy=self.proxy,
                proxy_auth=self.proxy_auth,
            ) as resp:
                if resp.status == 200:
                    data = await resp.json(content_type=None)
                    wv = data.get("weight_version")
                    if wv is not None:
                        wv_str = str(wv)
                        # Guard against stale multi-tokenizer workers reporting "default"
                        # (or an older numeric version) after a weight update has occurred.
                        if wv_str == "default" and cached_val is not None and cached_val != "default":
                            return cached_val
                        if cached_val is not None and cached_val.isdigit() and wv_str.isdigit():
                            if int(wv_str) < int(cached_val):
                                return cached_val
                        if wv_str != "default":
                            self._weight_version_cache = (now, wv_str)
                        return wv_str
        except Exception:
            logger.debug("Failed to query /model_info for weight_version", exc_info=True)
        return cached_val


def run_session_server(config: SessionServerConfig):
    """Entry point to start the standalone session server as a subprocess."""
    # Spawned as a fresh interpreter, so it inherits no logging config.
    configure_logger_raw("session_server")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    # Visible to `pkill -9 miles`; without this the daemon inherits "python".
    setproctitle.setproctitle("miles-session-server")

    server = SessionServer(config)
    logger.info(
        "[session-server] Starting on %s:%s, proxying to %s",
        config.host,
        config.port,
        config.backend_url,
    )
    # Keep server-side idle closure well after the HTTP client's default 5s expiry.
    uvicorn.run(
        server.app, host=config.host, port=config.port, log_level="info", access_log=False, timeout_keep_alive=60
    )


def main(argv: list[str] | None = None) -> None:
    run_session_server(parse_config_argv(SessionServerConfig, argv))


if __name__ == "__main__":
    main()
