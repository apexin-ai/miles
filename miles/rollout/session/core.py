"""Logic layer of the session server: ``SessionCore``.

HTTP-agnostic: the FastAPI adapter (``sessions.py`` + ``server.py``) turns each request into primitives and calls these methods. Owns one ``SessionRegistry`` (per-session TITO/trajectory state) and one proxy ``backend``.

- `chat_completions` omits choice `meta_info` from client replies, and choice `logprobs` unless the client's request asked for them, without modifying the stored response; `SessionRecord` retains both for sample collection and `GET /sessions/{id}`.
- ``chat_completions`` holds the per-session lock for prep and state update but not across the proxy call; ``closing`` re-checks and the ``num_assistant`` check gate concurrent DELETE/chat.
- ``stream: true`` is served as fake streaming: the backend call stays non-streaming (TITO needs the complete message + meta_info) and the full response is re-rendered as a single SSE chunk plus ``data: [DONE]``. Errors all happen before the SSE body is built, so they keep their real status codes as JSON.
- ``collect_samples`` captures committed session state, then assembles and encodes it off the event loop; deterministic assembly failures return 422 with the assertion text, and a broken output store contract raises ``OutputStoreContractError`` (424).
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import orjson
from starlette.responses import Response

from miles.rollout.generate_utils.sample_utils import merge_samples
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.errors import (
    OutputStoreContractError,
    SessionNotFoundError,
    TokenizationError,
    UpstreamGenerationAbortedError,
    UpstreamResponseError,
)
from miles.rollout.session.kv_cache_stats import (
    PROMETHEUS_CONTENT_TYPE,
    KVCacheStatsTracker,
    extract_resp_cached_details,
)
from miles.rollout.session.linear_trajectory import LinearTrajectory, SessionRegistry
from miles.rollout.session.priority import DynamicPriorityConfig, SessionPriorityState
from miles.rollout.session.request_args import ClientResponseIntent, filter_turn_args, parse_chat_request
from miles.rollout.session.samples.codec import COMPUTED_FIELDS, ROLLOUT_SAMPLING_MASK_FIELDS, encode_samples
from miles.rollout.session.samples.merge import (
    adopt_session_records,
    compute_samples_from_openai_records,
    merge_samples_with_addition_r3,
    truncate_samples_by_total_tokens,
)
from miles.rollout.session.store_refs import response_store_ref
from miles.rollout.session.tiered_decode import TieredDecodeRouter
from miles.rollout.session.types import GetSessionResponse, SessionRecord
from miles.utils.output_store.plan import StorePlanError

logger = logging.getLogger(__name__)

JSON_MEDIA_TYPE = "application/json"

# Hop-by-hop / length-framing headers dropped from the upstream response so the
# transport layer recomputes them from the body we actually send. "server" and
# "date" are dropped because our own ASGI server always emits them, so echoing
# upstream's copy puts two of each on the wire; aiohttp's parser rejects that
# outright with "Duplicate 'Server' header found" instead of reading the body.
_DROP_RESPONSE_HEADERS = ("content-length", "transfer-encoding", "content-encoding", "server", "date")


@dataclass
class ProxyRequest:
    """Primitive carrier for the proxy backend (replaces fastapi.Request)."""

    method: str
    query: str = ""


def _render_json(payload) -> bytes:
    """Encode like Starlette's JSONResponse (compact, non-ASCII preserved)."""
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _lcp_len(a: list[int], b: list[int]) -> int:
    """Length of the longest common prefix of two token-ID lists."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _samples_response(payload: bytes) -> Response:
    """The samples-op reply: one safetensors binary payload."""
    return Response(content=payload, status_code=200, media_type="application/octet-stream")


def _response_to_stream_chunk(response: dict) -> dict:
    """Synthesize the single ``chat.completion.chunk`` for a fake stream.

    Adapted from NVIDIA-NeMo/ProRL-Agent-Server (``gateway/server.py::_response_to_stream_chunk``)
    and THUDM/slime (``agent/adapters/openai.py::_render_stream``).

    One big delta is protocol-legal (streaming deltas concatenate). All
    tool_calls ride in this one chunk with their ``index`` set: some clients
    mis-assemble arguments fragmented across chunks. The chunk carries no
    ``meta_info``; the training path reads ``GET /sessions/{id}`` instead.
    """
    choice = response.get("choices", [{}])[0]
    message = choice.get("message") or {}
    delta = {"role": message.get("role", "assistant"), "content": message.get("content")}
    if message.get("reasoning_content") is not None:
        delta["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [{**tool_call, "index": i} for i, tool_call in enumerate(message["tool_calls"])]
    chunk = {
        "id": response.get("id"),
        "object": "chat.completion.chunk",
        "created": response.get("created"),
        "model": response.get("model"),
        "choices": [{"index": 0, "delta": delta, "finish_reason": choice.get("finish_reason")}],
    }
    if response.get("usage") is not None:
        chunk["usage"] = response["usage"]
    return chunk


def _client_response_body(response: dict, response_intent: ClientResponseIntent) -> dict:
    """The non-streaming reply without ``meta_info``, and without ``logprobs`` unless the client asked.

    The session server asks for logprobs on every turn for TITO, and top-k logprobs for training make
    one long reply very large. A client that never asked for them would still have to parse them.
    """
    omitted = {"meta_info"} if response_intent.logprobs else {"meta_info", "logprobs"}
    return {
        **response,
        "choices": [{k: v for k, v in choice.items() if k not in omitted} for choice in response.get("choices", [])],
    }


def _chat_client_response(result: dict, response: dict, response_intent: ClientResponseIntent) -> Response:
    if response_intent.stream:
        sse = b"data: " + _render_json(_response_to_stream_chunk(response)) + b"\n\ndata: [DONE]\n\n"
        # Fresh headers: upstream's headers describe its JSON body, not this SSE body.
        # X-Accel-Buffering keeps reverse proxies from buffering the stream.
        return Response(
            content=sse,
            status_code=result["status_code"],
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            media_type="text/event-stream",
        )
    headers = {k: v for k, v in result["headers"].items() if k.lower() not in _DROP_RESPONSE_HEADERS}
    return Response(
        content=_render_json(_client_response_body(response, response_intent)),
        status_code=result["status_code"],
        headers=headers,
        media_type=JSON_MEDIA_TYPE,
    )


def proxy_result_to_response(result: dict) -> Response:
    """Build the client response from a proxy result.

    Mirrors the previous ``SessionServer.build_proxy_response``: re-emit JSON
    bodies as compact JSON (application/json), pass non-JSON bodies through
    unchanged, and drop wire-level framing headers from upstream.
    """
    content = result["response_body"]
    status_code = result["status_code"]
    headers = {k: v for k, v in result["headers"].items() if k.lower() not in _DROP_RESPONSE_HEADERS}
    content_type = headers.get("content-type", "")
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Match the old Response(media_type=content_type): pass it through verbatim
        # (incl. "" when upstream sent no content-type) so the wire bytes are identical.
        return Response(content=content, status_code=status_code, headers=headers, media_type=content_type)
    return Response(content=_render_json(data), status_code=status_code, headers=headers, media_type=JSON_MEDIA_TYPE)


def extract_completion(result: dict) -> tuple:
    """Decode and validate the backend chat response — shared verbatim by the
    v1 and v2 cores. Returns ``(response, choice, assistant_message,
    completion_token_ids)``; malformed upstream payloads raise
    ``UpstreamResponseError``.
    """
    # orjson: every turn parses a multi-MB body (per-token logprobs, R3); SGLang writes it with orjson too.
    response = orjson.loads(result["response_body"])
    choice = response.get("choices", [{}])[0]
    if choice.get("finish_reason") == "abort":
        raise UpstreamGenerationAbortedError("upstream generation aborted before completion")

    meta_info = choice.get("meta_info")
    if not isinstance(meta_info, dict) or "output_token_logprobs" not in meta_info:
        raise UpstreamResponseError("meta_info and output_token_logprobs must be in choice (requires logprobs=True)")
    assistant_message = choice.get("message") or {}
    if assistant_message.get("content") is None:
        raise UpstreamResponseError(
            "assistant message content is None, when tool call parser failed SGLang should still return "
            "an empty content rather than None. Please check your modified SGLang version."
        )

    output_token_logprobs = meta_info["output_token_logprobs"]
    completion_tokens = meta_info["completion_tokens"]

    actual_output_logprobs_len = len(output_token_logprobs)
    if actual_output_logprobs_len != completion_tokens:
        raise UpstreamResponseError(
            "invalid chat completion response: "
            f"len(output_token_logprobs)={actual_output_logprobs_len} "
            f"!= completion_tokens={completion_tokens}. "
            f"Please check whether you use the correct SGLang branch which has fix the tokenizer batch decode issue."
        )

    completion_token_ids = [t[1] for t in output_token_logprobs]
    return response, choice, assistant_message, completion_token_ids


def compute_sticky_dp_rank(session_id: str, dp_size: int) -> int:
    """Deterministically map *session_id* to a DP rank in ``[0, dp_size)``.

    Uses a domain-separated blake2b digest (``dp:<session_id>``) so DP-rank
    selection is statistically independent of ``sglang_router``'s engine hash
    on ``X-SMG-Routing-Key: <session_id>``.
    """
    digest = hashlib.blake2b(f"dp:{session_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % dp_size


class SessionCore:
    """HTTP session operations over one ``SessionRegistry``."""

    def __init__(
        self,
        backend,
        registry: SessionRegistry,
        config: SessionServerConfig,
        session_server_instance_id=None,
        *,
        use_addition_r3=False,
        output_store=None,
    ):
        self.backend = backend
        self.registry = registry
        self.config = config
        self.instance_id = session_server_instance_id
        # Keep materialization serial per server, without blocking its HTTP event loop.
        self._sample_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-samples")
        # Derived from pause_generation_mode at server bootstrap; session code
        # must depend on this capability, never on the weight-update mode.
        self.use_addition_r3 = use_addition_r3
        # The output store client deleting what this server's sessions did not hand over; None without one.
        self._output_store = output_store
        self._dynamic_priority = DynamicPriorityConfig.from_env()
        if self._dynamic_priority.enabled:
            logger.info(
                "[SESSION-PRIORITY] Enabled 4-tier dynamic priority scheduling "
                "(aging_secs=%.0f, low_values_first=%s)",
                self._dynamic_priority.aging_secs,
                self._dynamic_priority.low_values_first,
            )
        self._sticky_dp_size = max(1, int(os.environ.get("MILES_SESSION_DP_SIZE", "1") or "1"))
        self._sticky_prefill_dp_size = max(0, int(os.environ.get("MILES_SESSION_PD_PREFILL_DP_SIZE", "0") or "0"))
        self._prefill_group_sticky = os.environ.get("MILES_SESSION_PREFILL_GROUP_STICKY", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._dp_balance_mode = os.environ.get("MILES_SESSION_DP_BALANCE", "least_loaded").strip().lower()
        self._dp_rank_counts: list[int] = [0] * self._sticky_dp_size
        self._dp_rank_cursor: int = os.getpid() % self._sticky_dp_size
        self._session_dp_rank: dict[str, int] = {}
        self._session_prefill_group: dict[str, str] = {}
        self._session_prefill_dp_rank: dict[str, int] = {}
        self._session_prefill_worker: dict[str, str] = {}
        self._session_prefill_turns: dict[str, int] = {}
        self._prefill_lb_enabled = os.environ.get("MILES_SESSION_PREFILL_LB", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        self._prefill_topology_ttl_secs = float(
            os.environ.get("MILES_SESSION_PREFILL_TOPOLOGY_TTL_SECS", "2.0") or "2.0"
        )
        self._prefill_queue_weight = float(
            os.environ.get("MILES_SESSION_PREFILL_QUEUE_WEIGHT", "2.5") or "2.5"
        )
        self._prefill_overflow_enabled = os.environ.get(
            "MILES_SESSION_PREFILL_OVERFLOW_ENABLE", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._prefill_overflow_diff = float(
            os.environ.get("MILES_SESSION_PREFILL_OVERFLOW_DIFF", "32") or "32"
        )
        self._prefill_overflow_ratio = float(
            os.environ.get("MILES_SESSION_PREFILL_OVERFLOW_RATIO", "1.8") or "1.8"
        )
        self._prefill_overflow_frac = min(
            1.0,
            max(0.0, float(os.environ.get("MILES_SESSION_PREFILL_OVERFLOW_FRAC", "0.35") or "0.35")),
        )
        # Protect warm multi-turn sessions from cross-machine P spill (which drops KV hit from
        # ~90% -> 0%!). Only cold/turn-1/short requests may overflow across P instances, and
        # once migrated they re-pin to the new P instance so all later turns stay warm there.
        # Set MAX_WARM_TURNS=0 to disable warm-session protection.
        self._prefill_overflow_max_warm_turns = int(
            os.environ.get("MILES_SESSION_PREFILL_OVERFLOW_MAX_WARM_TURNS", "1") or "1"
        )
        self._prefill_overflow_max_warm_bytes = int(
            os.environ.get("MILES_SESSION_PREFILL_OVERFLOW_MAX_WARM_BYTES", "65536") or "65536"
        )
        self._prefill_overflow_probe: int = 0
        self._prefill_overflow_count: int = 0
        self._prefill_overflow_warm_protected: int = 0
        self._prefill_workers: list[dict] = []
        self._prefill_topology_checked_at: float = 0.0
        # Shared cross-worker /dev/shm map so all 4 SessionServer workers assign the
        # same task (prefill_group_key) to the same least-loaded (P instance, P DP rank),
        # eliminating both P1/P2 static hash skew and intra-P DP collisions while keeping
        # 100% N=8 same-task Radix prefix-cache locality.
        _inst_prefix = (self.instance_id or "default").rsplit("-", 1)[0]
        self._prefill_dp_shm_path = f"/dev/shm/miles_prefill_dp_{_inst_prefix}.json"
        if self._sticky_dp_size > 1:
            logger.info(
                "[SESSION-DP] Enabled sticky DP routing "
                "(dp_size=%d, prefill_dp_size=%d, mode=%s, prefill_group_sticky=%s, prefill_lb=%s via routed_dp_rank + disagg_prefill_dp_rank)",
                self._sticky_dp_size,
                self._sticky_prefill_dp_size,
                self._dp_balance_mode,
                self._prefill_group_sticky,
                self._prefill_lb_enabled,
            )
        self._tiered_decode = TieredDecodeRouter.from_env()
        if self._tiered_decode.enabled:
            logger.info(
                "[TIERED-DECODE] Enabled dynamic D-fast/D-slow decode routing "
                "(mode=%s, per_worker_cap=%d, sprint_frac=%.2f, aging_secs=%.0f, max_fast_priority=%d)",
                self._tiered_decode.config.mode,
                self._tiered_decode.per_worker_cap,
                self._tiered_decode.config.sprint_frac,
                self._tiered_decode.config.aging_secs,
                self._tiered_decode.config.max_fast_priority,
            )
        self._kv_stats = KVCacheStatsTracker.from_env(instance_id=self.instance_id)
        # Turn-1 Leader-Follower Prefix Coalescing: when N=8 sibling episodes of the same
        # task arrive simultaneously for Turn 1, let 1 Leader finish Turn-1 Prefill (first
        # token / KV inserted into RadixTree + /dev/shm) before releasing the other N-1
        # Followers so SGLang computes Turn-1 KV once instead of N times in the same batch.
        self._turn1_coalesce_enabled = os.environ.get(
            "MILES_SESSION_TURN1_COALESCE", "1"
        ).strip().lower() not in ("0", "false", "no", "off")
        self._turn1_coalesce_timeout_secs = max(
            0.5,
            float(os.environ.get("MILES_SESSION_TURN1_COALESCE_TIMEOUT_SECS", "15.0") or "15.0"),
        )
        self._turn1_coalesce_dir = f"/dev/shm/miles_turn1_coalesce_{_inst_prefix}"
        self._turn1_coalesce_events: dict[str, asyncio.Event] = {}
        self._turn1_coalesce_leaders: int = 0
        self._turn1_coalesce_followers: int = 0
        self._turn1_coalesce_timeouts: int = 0
        if self._turn1_coalesce_enabled:
            try:
                os.makedirs(self._turn1_coalesce_dir, exist_ok=True)
            except OSError:
                pass

    async def _acquire_turn1_coalesce(self, session_id: str):
        """Coordinate Turn-1 siblings of the same ``group_key`` across all session workers.

        Returns a one-shot ``release()`` callback for the elected Leader (caller MUST call
        it as soon as Turn-1 Prefill completes / first SSE chunk arrives, and always in
        ``finally``), or ``None`` for Followers / Turn >= 2 / ungrouped sessions.
        """
        if not self._turn1_coalesce_enabled:
            return None
        if self._session_prefill_turns.get(session_id, 0) > 0:
            return None
        group_key = self._session_prefill_group.get(session_id)
        if not group_key:
            return None
        h = hashlib.blake2b(group_key.encode("utf-8"), digest_size=12).hexdigest()
        ready_path = os.path.join(self._turn1_coalesce_dir, f"{h}.ready")
        if os.path.exists(ready_path):
            return None
        leader_path = os.path.join(self._turn1_coalesce_dir, f"{h}.leader")
        try:
            os.makedirs(self._turn1_coalesce_dir, exist_ok=True)
            fd = os.open(leader_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, f"{time.time():.3f}\n".encode("ascii"))
            finally:
                os.close(fd)
            ev = self._turn1_coalesce_events.setdefault(h, asyncio.Event())
            self._turn1_coalesce_leaders += 1
            released = False

            def _release() -> None:
                nonlocal released
                if released:
                    return
                released = True
                try:
                    tmp = f"{ready_path}.{os.getpid()}.tmp"
                    with open(tmp, "wb") as f:
                        f.write(b"1")
                    os.replace(tmp, ready_path)
                except OSError:
                    pass
                ev.set()

            return _release
        except FileExistsError:
            pass
        except OSError:
            return None

        # Follower path: wait until Leader finishes Turn-1 Prefill (ready_path / local event)
        # or timeout expires (also auto-recover if a crashed leader file is stale).
        self._turn1_coalesce_followers += 1
        t0 = time.monotonic()
        deadline = t0 + self._turn1_coalesce_timeout_secs
        local_ev = self._turn1_coalesce_events.get(h)
        while not os.path.exists(ready_path):
            rem = deadline - time.monotonic()
            if rem <= 0:
                self._turn1_coalesce_timeouts += 1
                break
            try:
                if time.time() - os.path.getmtime(leader_path) > self._turn1_coalesce_timeout_secs * 1.5:
                    break
            except OSError:
                break
            step = min(0.025, rem)
            if local_ev is not None:
                try:
                    await asyncio.wait_for(local_ev.wait(), timeout=step)
                    break
                except TimeoutError:
                    pass
            else:
                await asyncio.sleep(step)
        if self._turn1_coalesce_followers % 100 == 0:
            logger.info(
                "[SESSION-TURN1-COALESCE] leaders=%d followers_coalesced=%d timeouts=%d last_wait=%.2fs",
                self._turn1_coalesce_leaders,
                self._turn1_coalesce_followers,
                self._turn1_coalesce_timeouts,
                time.monotonic() - t0,
            )
        return None

    def _allocate_sticky_dp_rank(self, session_id: str) -> int:
        existing = self._session_dp_rank.get(session_id)
        if existing is not None:
            return existing
        n = self._sticky_dp_size
        best_rank = self._dp_rank_cursor
        best_count = self._dp_rank_counts[best_rank]
        for offset in range(1, n):
            cand = (self._dp_rank_cursor + offset) % n
            cnt = self._dp_rank_counts[cand]
            if cnt < best_count:
                best_count = cnt
                best_rank = cand
        self._dp_rank_counts[best_rank] += 1
        self._dp_rank_cursor = (best_rank + 1) % n
        self._session_dp_rank[session_id] = best_rank
        return best_rank

    async def _refresh_prefill_topology(self, *, force: bool = False) -> None:
        if not self._prefill_lb_enabled:
            return
        list_fn = getattr(self.backend, "list_prefill_workers", None)
        if list_fn is None:
            return
        now = time.monotonic()
        if (
            not force
            and self._prefill_topology_checked_at > 0
            and (now - self._prefill_topology_checked_at) < self._prefill_topology_ttl_secs
        ):
            return
        self._prefill_topology_checked_at = now
        try:
            workers = await list_fn()
            if isinstance(workers, list):
                prev_urls = [w.get("url") for w in self._prefill_workers]
                new_urls = [w.get("url") for w in workers]
                self._prefill_workers = workers
                if prev_urls != new_urls:
                    logger.info("[SESSION-PREFILL-LB] Active prefill topology: %s", new_urls)
        except Exception:
            logger.debug("[SESSION-PREFILL-LB] Failed to refresh prefill topology", exc_info=True)

    def _allocate_prefill_group_route(self, session_id: str, group_key: str) -> tuple[str | None, int]:
        """Atomically assign (prefill_worker_url, prefill_dp_rank) for a task group across all workers.

        - Same group_key always sticks to the same (P instance, DP rank) while that P stays live
          (100% N=8 prefix-cache reuse).
        - New groups pick the least-loaded live P instance scored by:
              assigned_sessions(P) + queue_weight * live_queue_reqs(P) + 0.5 * live_running_reqs(P)
          which automatically balances both discrete-group skew and heterogeneous P speeds (e.g. P1 vs elastic P2).
        - Within the chosen P instance, picks the least-loaded DP rank in that P's own DP table.
        """
        existing_rank = self._session_prefill_dp_rank.get(session_id)
        existing_worker = self._session_prefill_worker.get(session_id)
        live_workers = self._prefill_workers if self._prefill_lb_enabled else []
        live_urls = [str(w.get("url") or "").rstrip("/") for w in live_workers if w.get("url")]
        if existing_rank is not None and (
            existing_worker is None or not live_urls or existing_worker in live_urls
        ):
            return existing_worker, existing_rank

        p_dp_size = max(1, self._sticky_prefill_dp_size)
        import fcntl
        import json as _json

        live_queue = {
            str(w.get("url") or "").rstrip("/"): float(w.get("queue_reqs", 0.0) or 0.0)
            for w in live_workers
            if w.get("url")
        }
        live_running = {
            str(w.get("url") or "").rstrip("/"): float(w.get("running_reqs", 0.0) or 0.0)
            for w in live_workers
            if w.get("url")
        }

        path = self._prefill_dp_shm_path
        lock_path = path + ".lock"
        try:
            with open(lock_path, "a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    with open(path) as f:
                        state = _json.load(f)
                except (OSError, ValueError):
                    state = {"groups": {}, "counts": [0] * p_dp_size, "p_counts": {}}
                counts = state.get("counts")
                if not isinstance(counts, list) or len(counts) != p_dp_size:
                    counts = [0] * p_dp_size
                groups = state.get("groups")
                if not isinstance(groups, dict):
                    groups = {}
                p_counts = state.get("p_counts")
                if not isinstance(p_counts, dict):
                    p_counts = {}
                for u in live_urls:
                    arr = p_counts.get(u)
                    if not isinstance(arr, list) or len(arr) != p_dp_size:
                        p_counts[u] = [0] * p_dp_size

                # If this session had a previous assignment on a now-vanished P, release it first.
                if existing_rank is not None:
                    if 0 <= existing_rank < p_dp_size:
                        counts[existing_rank] = max(0, int(counts[existing_rank]) - 1)
                    if existing_worker and existing_worker in p_counts and 0 <= existing_rank < p_dp_size:
                        p_counts[existing_worker][existing_rank] = max(
                            0, int(p_counts[existing_worker][existing_rank]) - 1
                        )
                    old_entry = groups.get(group_key)
                    if isinstance(old_entry, dict):
                        old_entry["ref"] = max(0, int(old_entry.get("ref", 1)) - 1)
                        if old_entry["ref"] <= 0:
                            groups.pop(group_key, None)

                entry = groups.get(group_key)
                reuse_ok = False
                p_url: str | None = None
                rank: int = 0
                if isinstance(entry, dict) and 0 <= int(entry.get("rank", -1)) < p_dp_size:
                    cand_p = entry.get("p_url")
                    if not live_urls:
                        reuse_ok = True
                        p_url = cand_p
                        rank = int(entry["rank"])
                    elif cand_p in live_urls:
                        reuse_ok = True
                        p_url = cand_p
                        rank = int(entry["rank"])

                if reuse_ok:
                    entry["ref"] = int(entry.get("ref", 0)) + 1
                else:
                    if len(live_urls) >= 2:
                        tie_start = compute_sticky_dp_rank(f"prefill_worker:{group_key}", len(live_urls))
                        q_w = self._prefill_queue_weight
                        best_idx = min(
                            range(len(live_urls)),
                            key=lambda i: (
                                sum(p_counts[live_urls[i]])
                                + q_w * live_queue.get(live_urls[i], 0.0)
                                + 0.5 * live_running.get(live_urls[i], 0.0),
                                (i - tie_start) % len(live_urls),
                            ),
                        )
                        p_url = live_urls[best_idx]
                    elif len(live_urls) == 1:
                        p_url = live_urls[0]
                    else:
                        p_url = None

                    dp_table = p_counts[p_url] if (p_url and p_url in p_counts) else counts
                    start = compute_sticky_dp_rank(f"prefill_group:{group_key}", p_dp_size)
                    rank = min(range(p_dp_size), key=lambda r: (dp_table[r], (r - start) % p_dp_size))
                    groups[group_key] = {"p_url": p_url, "rank": rank, "ref": 1}

                counts[rank] += 1
                if p_url is not None:
                    if p_url not in p_counts or len(p_counts[p_url]) != p_dp_size:
                        p_counts[p_url] = [0] * p_dp_size
                    p_counts[p_url][rank] += 1

                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    _json.dump({"groups": groups, "counts": counts, "p_counts": p_counts}, f)
                os.replace(tmp, path)
                self._session_prefill_dp_rank[session_id] = rank
                if p_url is not None:
                    self._session_prefill_worker[session_id] = p_url
                else:
                    self._session_prefill_worker.pop(session_id, None)
                return p_url, rank
        except Exception:
            rank = compute_sticky_dp_rank(f"prefill_group:{group_key}", p_dp_size)
            self._session_prefill_dp_rank[session_id] = rank
            return None, rank

    def _allocate_prefill_group_dp_rank(self, session_id: str, group_key: str) -> int:
        _, rank = self._allocate_prefill_group_route(session_id, group_key)
        return rank

    def _release_prefill_group_dp_rank(self, session_id: str, group_key: str | None) -> None:
        rank = self._session_prefill_dp_rank.pop(session_id, None)
        p_url = self._session_prefill_worker.pop(session_id, None)
        self._session_prefill_turns.pop(session_id, None)
        if rank is None or not group_key or (self._sticky_prefill_dp_size <= 1 and p_url is None):
            return
        import fcntl
        import json as _json

        path = self._prefill_dp_shm_path
        lock_path = path + ".lock"
        try:
            with open(lock_path, "a+") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    with open(path) as f:
                        state = _json.load(f)
                except (OSError, ValueError):
                    return
                counts = state.get("counts")
                groups = state.get("groups")
                p_counts = state.get("p_counts")
                if isinstance(counts, list) and 0 <= rank < len(counts):
                    counts[rank] = max(0, int(counts[rank]) - 1)
                if isinstance(p_counts, dict) and p_url and isinstance(p_counts.get(p_url), list):
                    arr = p_counts[p_url]
                    if 0 <= rank < len(arr):
                        arr[rank] = max(0, int(arr[rank]) - 1)
                if isinstance(groups, dict) and group_key in groups:
                    ref = int(groups[group_key].get("ref", 1)) - 1
                    if ref <= 0:
                        groups.pop(group_key, None)
                    else:
                        groups[group_key]["ref"] = ref
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "w") as f:
                    _json.dump({"groups": groups, "counts": counts, "p_counts": p_counts}, f)
                os.replace(tmp, path)
        except Exception:
            pass

    def _release_sticky_dp_rank(self, session_id: str) -> None:
        group_key = self._session_prefill_group.pop(session_id, None)
        self._release_prefill_group_dp_rank(session_id, group_key)
        rank = self._session_dp_rank.pop(session_id, None)
        if rank is not None and 0 <= rank < len(self._dp_rank_counts):
            self._dp_rank_counts[rank] = max(0, self._dp_rank_counts[rank] - 1)

    def _sticky_dp_rank(self, session_id: str) -> int | None:
        if self._sticky_dp_size <= 1:
            return None
        if self._dp_balance_mode == "least_loaded":
            return self._allocate_sticky_dp_rank(session_id)
        return compute_sticky_dp_rank(session_id, self._sticky_dp_size)

    def _sticky_prefill_dp_rank(self, session_id: str, decode_dp_rank: int | None = None) -> int | None:
        p_dp_size = self._sticky_prefill_dp_size
        if p_dp_size <= 1:
            return None
        group_key = self._session_prefill_group.get(session_id) if self._prefill_group_sticky else None
        if group_key:
            if self._dp_balance_mode == "least_loaded":
                return self._allocate_prefill_group_dp_rank(session_id, group_key)
            return compute_sticky_dp_rank(f"prefill_group:{group_key}", p_dp_size)
        if decode_dp_rank is not None and p_dp_size == self._sticky_dp_size:
            return decode_dp_rank
        return compute_sticky_dp_rank(session_id, p_dp_size)

    def _apply_sticky_dp_rank(self, request_body: dict, session_id: str) -> None:
        dp_rank = self._sticky_dp_rank(session_id)
        if dp_rank is not None and request_body.get("routed_dp_rank") is None:
            request_body["routed_dp_rank"] = dp_rank
        prefill_rank = self._sticky_prefill_dp_rank(session_id, decode_dp_rank=dp_rank)
        if prefill_rank is not None and request_body.get("disagg_prefill_dp_rank") is None:
            request_body["disagg_prefill_dp_rank"] = prefill_rank

    def _apply_dynamic_priority(self, request_body: dict, session) -> int | None:
        if not self._dynamic_priority.enabled:
            return None
        state = getattr(session, "priority_state", None)
        if state is None:
            return None
        prio = state.resolve(self._dynamic_priority)
        if prio is not None:
            request_body["priority"] = prio
        return prio

    async def _take_store_ref(self, session, request_body: dict, result: dict) -> None:
        """Record the output store ref of a proxied response before anything can drop the response."""
        try:
            ref = response_store_ref(request_body, result)
        except StorePlanError as exc:
            # The agent may swallow this turn's error, so the session's /samples fails with it too.
            session.store_refs.contract_error = str(exc)
            raise OutputStoreContractError(str(exc)) from exc
        if ref is None:
            return
        if session.closing:
            # DELETE has taken, or is taking, this session's refs; nobody else will see this one.
            await self._delete_store_refs([ref])
        else:
            session.store_refs.arrived[ref.key] = ref

    async def _delete_store_refs(self, refs: list) -> None:
        if not refs:
            return
        if self._output_store is None:
            raise StorePlanError(
                f"{len(refs)} output store refs to delete, but the session server has no store client"
            )
        try:
            # Off the loop: deletion is a blocking Mooncake call.
            await asyncio.to_thread(self._output_store.delete_many, refs)
        except Exception:
            # The session is already gone, so failing the request would only make the client retry into 404s.
            logger.exception("Failed to delete %d output store refs; their objects stay in Mooncake", len(refs))

    async def close(self) -> None:
        await asyncio.to_thread(self._sample_executor.shutdown, wait=True, cancel_futures=True)

    def _maybe_request_addition_r3(
        self, request_body: dict, checkpoint_token_ids: list[int], prompt_token_ids: list[int]
    ) -> None:
        """Ask SGLang to return only the R3 rows the session has not retained.

        ``checkpoint_token_ids`` is the stored snapshot this request builds on
        (v1: the post-rollback checkpoint; v2: the positioned attach node). The
        checkpoint's N - 1 rows must remain a causal prefix of the new prompt,
        so every persisted patch starts exactly where the previous one ended.
        """
        if not (self.use_addition_r3 and request_body.get("return_routed_experts")):
            return
        previous_rows = max(0, len(checkpoint_token_ids) - 1)
        assert prompt_token_ids[:previous_rows] == checkpoint_token_ids[:previous_rows], (
            f"additional R3 requires {previous_rows} stable prefix tokens, "
            f"got {_lcp_len(checkpoint_token_ids, prompt_token_ids)}"
        )
        request_body["routed_experts_start_len"] = previous_rows

    def _resolve_kv_route_targets(self, session_id: str, headers: dict, lease) -> tuple[str, str, str | None]:
        """Resolve ``(primary_worker_url, primary_role, decode_worker_url)`` for KV cache attribution."""
        known = self._kv_stats.known_workers_by_role()
        prefill_urls: list[str] = list(known.get("prefill", []))
        for w in self._prefill_workers:
            u = str(w.get("url") or "").rstrip("/")
            if u and u not in prefill_urls:
                prefill_urls.append(u)
        decode_urls: list[str] = list(known.get("decode", []))
        for u in getattr(self._tiered_decode, "_worker_urls", ()):
            u_norm = str(u or "").rstrip("/")
            if u_norm and u_norm not in decode_urls:
                decode_urls.append(u_norm)
        regular_urls: list[str] = list(known.get("regular", []))

        header_prefill_url: str | None = None
        for k, v in headers.items():
            if k.lower() == "x-smg-prefill-target-worker" and v:
                header_prefill_url = str(v).rstrip("/")
                break

        if header_prefill_url:
            primary_url, primary_role = header_prefill_url, "prefill"
        elif self._session_prefill_worker.get(session_id):
            primary_url, primary_role = self._session_prefill_worker[session_id].rstrip("/"), "prefill"
        elif len(prefill_urls) == 1:
            primary_url, primary_role = prefill_urls[0], "prefill"
        elif len(prefill_urls) > 1:
            primary_url, primary_role = "prefill_pool", "prefill"
        elif len(regular_urls) == 1:
            primary_url, primary_role = regular_urls[0], "regular"
        elif len(regular_urls) > 1:
            primary_url, primary_role = "regular_pool", "regular"
        else:
            primary_url, primary_role = "prefill_pool", "prefill"

        decode_url: str | None = None
        if lease is not None and getattr(lease, "backend_url", None):
            decode_url = str(lease.backend_url).rstrip("/")
        elif lease is not None and getattr(lease, "target_worker", None) is not None:
            resolved = self._tiered_decode.worker_url_for_index(lease.target_worker)
            decode_url = resolved or f"decode_worker_{lease.target_worker}"
        elif primary_role == "prefill" or decode_urls:
            if len(decode_urls) == 1:
                decode_url = decode_urls[0]
            elif len(decode_urls) > 1:
                decode_url = "decode_pool"

        if decode_url == primary_url:
            decode_url = None
        return primary_url, primary_role, decode_url

    def _extract_turn_weight_version(self, response: dict) -> str | None:
        choices = response.get("choices")
        raw_wv = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            meta_info = choices[0].get("meta_info")
            if isinstance(meta_info, dict):
                raw_wv = meta_info.get("weight_version")
        if raw_wv is None:
            wv_cache = getattr(self.backend, "_weight_version_cache", None)
            if isinstance(wv_cache, tuple) and len(wv_cache) == 2:
                raw_wv = wv_cache[1]
        return str(raw_wv) if raw_wv is not None else None

    def _record_kv_cache_turn(
        self,
        *,
        session_id: str,
        prompt_token_ids: list[int] | None,
        completion_token_ids: list[int] | None,
        response: dict,
        kv_targets: tuple[str, str, str | None] | None,
        fallback_messages: list[dict] | None = None,
    ) -> None:
        if not self._kv_stats.enabled:
            return
        try:
            primary_url, primary_role, decode_url = kv_targets or ("prefill_pool", "prefill", None)
            weight_version = self._extract_turn_weight_version(response)
            resp_details = extract_resp_cached_details(response)
            fallback_prompt_text: str | None = None
            fallback_completion_text: str | None = None
            fallback_prompt_tokens: int | None = None
            if prompt_token_ids is None:
                if fallback_messages:
                    fallback_prompt_text = json.dumps(fallback_messages, ensure_ascii=False, separators=(",", ":"))
                choices = response.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message") or {}
                    if isinstance(msg.get("content"), str):
                        fallback_completion_text = msg["content"]
                    meta_info = choices[0].get("meta_info") or {}
                    if isinstance(meta_info, dict) and meta_info.get("prompt_tokens") is not None:
                        fallback_prompt_tokens = int(meta_info["prompt_tokens"])
                if fallback_prompt_tokens is None and isinstance(response.get("usage"), dict):
                    pt = response["usage"].get("prompt_tokens")
                    if pt is not None:
                        fallback_prompt_tokens = int(pt)
            self._kv_stats.record_turn(
                session_id=session_id,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                weight_version=weight_version,
                resp_cached_tokens=resp_details.total_cached_tokens,
                resp_cached_details=resp_details,
                worker_url=primary_url,
                role=primary_role,
                decode_worker_url=decode_url,
                fallback_prompt_text=fallback_prompt_text,
                fallback_completion_text=fallback_completion_text,
                fallback_prompt_tokens=fallback_prompt_tokens,
            )
        except Exception:
            logger.debug("[SESSION-KV-CACHE] Failed to record turn stats for session %s", session_id, exc_info=True)

    async def kv_cache_stats(self) -> Response:
        return Response(
            content=_render_json(self._kv_stats.snapshot_dict()),
            status_code=200,
            media_type=JSON_MEDIA_TYPE,
        )

    async def metrics(self) -> Response:
        return Response(
            content=self._kv_stats.render_prometheus().encode("utf-8"),
            status_code=200,
            media_type=PROMETHEUS_CONTENT_TYPE,
        )

    async def health(self) -> Response:
        body: dict = {"status": "ok"}
        if self.instance_id is not None:
            body["session_server_instance_id"] = self.instance_id
        if self._tiered_decode.enabled:
            body["tiered_decode"] = self._tiered_decode.stats()
        if self._sticky_dp_size > 1:
            body["sticky_dp"] = {
                "mode": self._dp_balance_mode,
                "counts": list(self._dp_rank_counts),
                "prefill_group_sticky": self._prefill_group_sticky,
                "prefill_groups_active": len(self._session_prefill_group),
            }
        return Response(content=_render_json(body), status_code=200, media_type=JSON_MEDIA_TYPE)

    async def create_session(
        self,
        *,
        evaluation: bool = False,
        sampling_defaults: dict | None = None,
        extra_key: str | None = None,
        priority_state: SessionPriorityState | None = None,
        prefill_group_key: str | None = None,
    ) -> Response:
        session_id = self.registry.create_session(
            evaluation=evaluation,
            sampling_defaults=sampling_defaults,
            sampling_support_replay=not evaluation and self.config.use_sampling_support_replay,
            extra_key=extra_key,
            priority_state=priority_state,
        )
        if prefill_group_key:
            self._session_prefill_group[session_id] = prefill_group_key
        if self._sticky_dp_size > 1 and self._dp_balance_mode == "least_loaded":
            self._allocate_sticky_dp_rank(session_id)
        return Response(content=_render_json({"session_id": session_id}), status_code=200, media_type=JSON_MEDIA_TYPE)

    async def update_session_priority(
        self,
        session_id: str,
        *,
        completed: int | None = None,
        is_long: bool | None = None,
        group_size: int | None = None,
        group_started_at: float | None = None,
        priority: int | None = None,
        clear_explicit_priority: bool = False,
    ) -> Response:
        session = self.registry.get_session(session_id)
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            session.priority_state.update(
                completed=completed,
                is_long=is_long,
                group_size=group_size,
                group_started_at=group_started_at,
                explicit_priority=priority,
                clear_explicit_priority=clear_explicit_priority,
            )
            resolved = session.priority_state.resolve(self._dynamic_priority)
        return Response(
            content=_render_json(
                {
                    "session_id": session_id,
                    "completed": session.priority_state.completed,
                    "priority": resolved,
                }
            ),
            status_code=200,
            media_type=JSON_MEDIA_TYPE,
        )

    def _session_metadata(self, session_id: str, session) -> dict:
        """The per-session assembly/inspection metadata dict, shared by
        `get_session` (records debug dump) and `collect_samples` (samples op)
        so the two can never drift."""
        metadata: dict = {}
        try:
            mismatch = self.registry.compute_session_mismatch(session)
        except TokenizationError:
            logger.exception("Failed to compute tito_session_mismatch for session %s", session_id)
            mismatch = None
        if mismatch is not None:
            metadata["tito_session_mismatch"] = mismatch
        metadata["accumulated_token_ids"] = session.token_ids
        metadata["max_trim_tokens"] = self.registry.tito_tokenizer.max_trim_tokens
        metadata["turn_args"] = filter_turn_args(session.turn_args)
        return metadata

    async def get_session(self, session_id: str) -> Response:
        session = self.registry.get_session(session_id)
        metadata = self._session_metadata(session_id, session)
        payload = GetSessionResponse(session_id=session_id, records=session.records, metadata=metadata)
        return Response(
            content=_render_json(payload.model_dump(mode="json")), status_code=200, media_type=JSON_MEDIA_TYPE
        )

    async def collect_samples(self, session_id: str, *, max_seq_len: int | None) -> Response:
        """Assemble training Samples from this session's records.

        Validation failures return 422; a broken output store contract raises ``OutputStoreContractError``;
        unexpected errors propagate.
        """
        session = self.registry.get_session(session_id)
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            if session.store_refs.contract_error is not None:
                raise OutputStoreContractError(session.store_refs.contract_error)
            snapshot = session.snapshot()
        return await asyncio.get_running_loop().run_in_executor(
            self._sample_executor, partial(self._collect_samples, session_id, snapshot, max_seq_len=max_seq_len)
        )

    def _collect_samples(self, session_id: str, session: LinearTrajectory, *, max_seq_len: int | None) -> Response:
        metadata = self._session_metadata(session_id, session)
        tokenizer = self.registry.tokenizer
        fields = COMPUTED_FIELDS
        if session.sampling_support_replay:
            fields += ROLLOUT_SAMPLING_MASK_FIELDS
        if not session.records:
            return _samples_response(encode_samples([], metadata, empty_reason="no_records", fields=fields))
        try:
            samples = compute_samples_from_openai_records(
                self.config,
                session.records,
                tokenizer,
                accumulated_token_ids=metadata.get("accumulated_token_ids"),
                max_trim_tokens=metadata.get("max_trim_tokens", 0),
                use_addition_r3=self.use_addition_r3,
                evaluation=session.evaluation,
            )
            if max_seq_len is not None:
                samples = truncate_samples_by_total_tokens(samples, max_seq_len, tokenizer)
            if not samples:
                return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))
            if self.use_addition_r3:
                samples = [merge_samples_with_addition_r3(self.config, samples, session.records, tokenizer)]
            else:
                samples = [merge_samples(samples, tokenizer)]
            adopt_session_records(samples[0], session.records)
        except StorePlanError as exc:
            # Not a 422: the rollout raises it again and stops, as it does for one from /generate.
            raise OutputStoreContractError(str(exc)) from exc
        except (AssertionError, ValueError) as exc:
            return Response(content=str(exc).encode(), status_code=422, media_type="text/plain")
        response = _samples_response(encode_samples(samples, metadata, fields=fields))
        session.store_refs.hand_over(samples)
        return response

    async def delete_session(self, session_id: str, *, samples_received: bool = True) -> Response:
        """Drop the session and delete the output store objects its client does not hold.

        ``samples_received=False`` is the client reporting it never got a ``/samples`` reply, so even
        the refs a reply handed over are deleted.
        """
        session = self.registry.get_session(session_id)
        if session.closing:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        session.closing = True
        # Acquire the lock so an in-flight chat finishes before we drop the session.
        await session.lock.acquire()
        try:
            self.registry.remove_session(session_id)
        finally:
            self._release_sticky_dp_rank(session_id)
            self._kv_stats.remove_session(session_id)
            session.lock.release()
        await self._delete_store_refs(session.store_refs.kept_by_session(samples_received=samples_received))
        return Response(status_code=204)

    async def chat_completions(
        self, session_id: str, *, method: str, query: str, headers: dict, body: bytes
    ) -> Response:
        """Proxy a chat completion through the backend with TITO token tracking.

        Flow: prepare pretokenized input_ids (lock held briefly) → proxy to
        backend (NO lock) → validate response → update trajectory checkpoint and
        append record (lock held briefly). The lock is NOT held during the long
        inference call so DELETE/other ops are not blocked if the agent disconnects.
        """
        request_timestamp = time.time()
        session = self.registry.get_session(session_id)
        if session.closing:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")

        await self._refresh_prefill_topology()

        # --- Phase 1: prepare request (lock held briefly) ---
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")

            client_args = parse_chat_request(body)
            prepared = session.prepare_token_ids_and_request_args(
                client_args,
                config=self.config,
                tito_tokenizer=self.registry.tito_tokenizer,
                message_matcher=self.registry.message_matcher,
            )
            request_body, tito_tokenizer = prepared.body, self.registry.tito_tokenizer
            response_intent = prepared.response_intent
            request_messages = request_body.get("messages", [])
            prompt_token_ids = request_body["input_ids"]
            logger.debug("Using TITO input_ids: %d tokens", len(prompt_token_ids))

            # prepare_token_ids_and_request_args applied any retry rollback, so token_ids is
            # the checkpoint this request builds on.
            self._maybe_request_addition_r3(request_body, session.token_ids, prompt_token_ids)
            resolved_priority = self._apply_dynamic_priority(request_body, session)
            self._apply_sticky_dp_rank(request_body, session_id)

            # orjson: the body carries the whole prompt's input_ids on every turn.
            proxy_body = orjson.dumps(request_body)
            expected_num_assistant = session.num_assistant
        # --- lock released ---

        # --- Phase 2: proxy to backend (NO lock held) ---
        turn1_release = await self._acquire_turn1_coalesce(session_id)
        try:
            if self._tiered_decode.enabled:
                await self._tiered_decode.refresh_topology(self.backend)
            lease = self._tiered_decode.acquire(session_id, session, priority=resolved_priority)
            headers = self._with_routing_key(
                headers,
                session_id,
                target_worker=lease.target_worker,
                priority=resolved_priority,
                body_bytes=len(proxy_body),
            )
            kv_targets = self._resolve_kv_route_targets(session_id, headers, lease)
            proxy_kwargs = {"backend_url": lease.backend_url} if lease.backend_url is not None else {}
            try:
                result = await self.backend.do_proxy(
                    ProxyRequest(method=method, query=query),
                    "v1/chat/completions",
                    body=proxy_body,
                    headers=headers,
                    **proxy_kwargs,
                )
            finally:
                lease.release()
        finally:
            if turn1_release is not None:
                turn1_release()
        await self._take_store_ref(session, request_body, result)

        # Non-200 (e.g. 400 context too long) passes through unrecorded so the
        # agent can retry or handle the error.
        if result["status_code"] != 200:
            return proxy_result_to_response(result)

        response, choice, assistant_message, completion_token_ids = extract_completion(result)
        assistant_message = tito_tokenizer.postprocess_completion(
            choice=choice,
            assistant_message=assistant_message,
            completion_token_ids=completion_token_ids,
        )

        # --- Phase 3: update state (lock held briefly) ---
        async with session.lock:
            if session.closing:
                logger.debug("Session %s closed during proxy, skipping state update", session_id)
                return _chat_client_response(result, response, response_intent)

            if session.num_assistant != expected_num_assistant:
                logger.warning(
                    f"Session {session_id} state changed during proxy "
                    f"(expected num_assistant={expected_num_assistant}, "
                    f"got {session.num_assistant}), skipping state update"
                )
                return _chat_client_response(result, response, response_intent)

            stored_request_messages = tito_tokenizer.preserve_server_message_state(
                session.messages,
                request_messages,
            )
            session.update_pretokenized_state(
                stored_request_messages,
                assistant_message,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                max_trim_tokens=self.registry.tito_tokenizer.max_trim_tokens,
                turn_args=request_body,
            )

            record = SessionRecord(
                timestamp=time.time(),
                request_timestamp=request_timestamp,
                method=method,
                path="/v1/chat/completions",
                status_code=result["status_code"],
                request=request_body,
                response=response,
            )
            session.append_record(record)
            self._record_kv_cache_turn(
                session_id=session_id,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                response=response,
                kv_targets=kv_targets,
                fallback_messages=request_messages,
            )
        # --- lock released ---

        return _chat_client_response(result, response, response_intent)

    def _with_routing_key(
        self,
        headers: dict,
        session_id: str,
        *,
        target_worker: int | None = None,
        priority: int | None = None,
        body_bytes: int = 0,
    ) -> dict:
        out = dict(headers)
        header = self.config.routing_key_header
        if header:
            out[header] = session_id
        if target_worker is not None:
            for existing in [k for k in out if k.lower() == "x-smg-target-worker"]:
                del out[existing]
            out["x-smg-target-worker"] = str(target_worker)
        if priority is not None:
            for existing in [k for k in out if k.lower() == "x-smg-priority"]:
                del out[existing]
            out["x-smg-priority"] = str(priority)
        dp_rank = self._sticky_dp_rank(session_id)
        if dp_rank is not None and not any(k.lower() == "x-data-parallel-rank" for k in out):
            out["x-data-parallel-rank"] = str(dp_rank)
        prefill_rank = self._sticky_prefill_dp_rank(session_id, decode_dp_rank=dp_rank)
        if prefill_rank is not None and not any(k.lower() == "x-override-disagg-prefill-dp-rank" for k in out):
            out["x-override-disagg-prefill-dp-rank"] = str(prefill_rank)
        group_key = self._session_prefill_group.get(session_id) if self._prefill_group_sticky else None
        if group_key and not any(k.lower() == "x-smg-prefill-routing-key" for k in out):
            out["x-smg-prefill-routing-key"] = group_key
        prefill_worker = self._resolve_prefill_target_worker(session_id, body_bytes=body_bytes) if self._prefill_lb_enabled else None
        if prefill_worker and not any(k.lower() == "x-smg-prefill-target-worker" for k in out):
            out["x-smg-prefill-target-worker"] = prefill_worker
        return out

    def _resolve_prefill_target_worker(self, session_id: str, *, body_bytes: int = 0) -> str | None:
        """Return sticky P worker for this session.

        Only cold/turn-1/short sessions may spill across P instances when primary queue
        significantly exceeds a cooler P worker (and re-pin to the cooler P so all subsequent
        turns build warm HBM + shared /dev/shm RAM KV cache there). Warm multi-turn sessions
        stay strictly sticky to their primary P to preserve ~90% prefix cache hit rate.
        """
        turn_idx = self._session_prefill_turns.get(session_id, 0) + 1
        self._session_prefill_turns[session_id] = turn_idx
        primary = self._session_prefill_worker.get(session_id)
        workers = self._prefill_workers
        if not workers:
            return primary
        q_map: dict[str, float] = {}
        for w in workers:
            u = str(w.get("url") or "").rstrip("/")
            if u:
                q_map[u] = float(w.get("queue_reqs", 0.0) or 0.0)
        if not q_map:
            return primary
        best_url, best_q = min(q_map.items(), key=lambda kv: kv[1])
        if not primary or primary not in q_map:
            self._session_prefill_worker[session_id] = best_url
            return best_url
        if not self._prefill_overflow_enabled or len(q_map) < 2 or best_url == primary:
            return primary
        # Warm-session protection: never destroy an already-warm multi-turn KV prefix by
        # bouncing it to another P machine (within-machine DP balance is handled losslessly
        # by shared /dev/shm RAM HiCache).
        if self._prefill_overflow_max_warm_turns > 0 and (
            turn_idx > self._prefill_overflow_max_warm_turns
            or (self._prefill_overflow_max_warm_bytes > 0 and body_bytes > self._prefill_overflow_max_warm_bytes)
        ):
            self._prefill_overflow_warm_protected += 1
            return primary
        prim_q = q_map[primary]
        diff = prim_q - best_q
        if diff >= self._prefill_overflow_diff and prim_q >= max(
            self._prefill_overflow_diff, best_q * self._prefill_overflow_ratio
        ):
            self._prefill_overflow_probe += 1
            if (self._prefill_overflow_probe % 100) >= int(round(self._prefill_overflow_frac * 100)):
                return primary
            self._prefill_overflow_count += 1
            # Re-pin cold migrated session to best_url so all subsequent turns hit its cache!
            self._session_prefill_worker[session_id] = best_url
            if self._prefill_overflow_count == 1 or self._prefill_overflow_count % 50 == 0:
                logger.info(
                    "[SESSION-PREFILL-OVERFLOW] Migrated cold session #%d (turn=%d, bytes=%d) from %s (q=%.0f) -> %s (q=%.0f) (warm_protected=%d)",
                    self._prefill_overflow_count,
                    turn_idx,
                    body_bytes,
                    primary,
                    prim_q,
                    best_url,
                    best_q,
                    self._prefill_overflow_warm_protected,
                )
            return best_url
        return primary

    async def proxy(
        self, session_id: str, path: str, *, method: str, query: str, headers: dict, body: bytes
    ) -> Response:
        headers = self._with_routing_key(headers, session_id, body_bytes=len(body) if body else 0)
        result = await self.backend.do_proxy(
            ProxyRequest(method=method, query=query), path, body=body, headers=headers
        )
        return proxy_result_to_response(result)
