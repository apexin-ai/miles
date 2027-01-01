import asyncio
import logging
import os
import time
from copy import deepcopy
from functools import partial

import orjson
from starlette.responses import Response, StreamingResponse

from miles.rollout.session.core import (
    JSON_MEDIA_TYPE,
    ProxyRequest,
    SessionCore,
    _chat_client_response,
    _render_json,
    _response_to_stream_chunk,
    _samples_response,
    extract_completion,
    proxy_result_to_response,
)
from miles.rollout.session.errors import OutputStoreContractError, SessionNotFoundError, TokenizationError
from miles.rollout.session.request_args import filter_turn_args, parse_chat_request
from miles.rollout.session.samples.codec import COMPUTED_FIELDS_V2, ROLLOUT_SAMPLING_MASK_FIELDS, encode_samples
from miles.rollout.session.types import GetSessionResponse, SessionRecord
from miles.rollout.session.v2.metrics import SESSION_ROLLOUT_METRICS_KEY, build_session_rollout_metrics
from miles.rollout.session.v2.record_spool import (
    cleanup_session_spool_dir,
    extract_spec_meta_info,
    init_worker_spool_dir,
    write_spooled_record,
)
from miles.rollout.session.v2.session_state import (
    SessionRegistryV2,
    SessionStateV2,
    commit_generation,
    prepare_token_ids_and_request_args,
)
from miles.rollout.session.v2.utils import build_leaf_material, tree_metadata
from miles.utils.function_registry import load_function
from miles.utils.output_store.plan import StorePlanError

logger = logging.getLogger(__name__)


class SessionCoreV2(SessionCore):
    """``SessionCore`` with tree serving: overrides the session-semantics
    methods (positioning/commit, metadata, samples op), inherits the
    transport shell (health, create/delete, raw proxy)."""

    def __init__(
        self,
        backend,
        registry: SessionRegistryV2,
        config,
        session_server_instance_id=None,
        *,
        use_addition_r3=False,
        output_store=None,
    ):
        super().__init__(
            backend,
            registry,
            config,
            session_server_instance_id,
            use_addition_r3=use_addition_r3,
            output_store=output_store,
        )
        # Import-path only in production: function_registry is process-local.
        self.sample_picker = load_function(config.session_sample_picker_path, sync_required=True)
        self.sample_postprocessor = load_function(config.session_sample_postprocessor_path, sync_required=True)
        self._spool_worker_dir = init_worker_spool_dir()
        self._true_streaming = os.environ.get("MILES_SESSION_TRUE_STREAMING", "0").strip() == "1"
        self._stream_keepalive_secs = float(os.environ.get("MILES_SESSION_STREAM_KEEPALIVE_SECS", "15.0"))
        self._stream_grace_secs = float(os.environ.get("MILES_SESSION_STREAM_GRACE_SECS", "2.0"))
        if self._true_streaming:
            logger.info(
                "[SESSION-STREAM] Enabled end-to-end true SSE streaming (keepalive=%.1fs)",
                self._stream_keepalive_secs,
            )

    def _session_metadata(self, session_id: str, session) -> dict:
        """Mirrors ``core.SessionCore._session_metadata``: token ids come from
        the latest committed generation's path, plus the ``tree`` block."""
        metadata: dict = {}
        try:
            mismatch = self.registry.compute_session_mismatch(session)
        except TokenizationError:
            logger.exception("Failed to compute tito_session_mismatch for session %s", session_id)
            mismatch = None
        if mismatch is not None:
            metadata["tito_session_mismatch"] = mismatch
        latest = session.latest()
        metadata["accumulated_token_ids"] = list(latest.token_ids) if latest is not None else []
        metadata["max_trim_tokens"] = self.registry.tito_tokenizer.max_trim_tokens
        metadata["tree"] = tree_metadata(session)
        metadata["turn_args"] = filter_turn_args(latest.turn_args) if latest is not None else {}
        return metadata

    async def get_session(self, session_id: str) -> Response:
        """Mirrors ``core.SessionCore.get_session``, serving the records along the
        latest committed generation's path."""
        session = self.registry.get_session(session_id)
        metadata = self._session_metadata(session_id, session)
        latest = session.latest()
        records = [node.record for node in latest.path_nodes()] if latest is not None else []
        payload = GetSessionResponse(session_id=session_id, records=records, metadata=metadata)
        return Response(
            content=_render_json(payload.model_dump(mode="json")), status_code=200, media_type=JSON_MEDIA_TYPE
        )

    async def collect_samples(
        self, session_id: str, *, max_seq_len: int | None, agent_metadata: dict | None = None
    ) -> Response:
        """Samples op: assemble one raw sample per leaf, then run the
        pick/post-process hook pipeline and encode the result.

        The worker reads a snapshot, never the live tree. Deterministic
        assembly/hook failures map to 422, a broken output store contract to
        ``OutputStoreContractError``; unknown exceptions propagate.
        """
        session = self.registry.get_session(session_id)
        async with session.lock:
            if session.closing:
                raise SessionNotFoundError(f"session not found: session_id={session_id}")
            if session.store_refs.contract_error is not None:
                raise OutputStoreContractError(session.store_refs.contract_error)
            snapshot = session.snapshot()
            session.active_collectors += 1
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._sample_executor,
                partial(
                    self._collect_samples,
                    session_id,
                    snapshot,
                    max_seq_len=max_seq_len,
                    agent_metadata=agent_metadata,
                ),
            )
        finally:
            should_cleanup = False
            async with session.lock:
                session.active_collectors -= 1
                should_cleanup = session.closing and session.active_collectors == 0
            if should_cleanup and session.spool_dir is not None:
                cleanup_session_spool_dir(session.spool_dir)

    async def delete_session(self, session_id: str, *, samples_received: bool = True) -> Response:
        """Drop session state, output store refs, and any NVMe cold spool dir."""
        session = self.registry.get_session(session_id)
        if session.closing:
            raise SessionNotFoundError(f"session not found: session_id={session_id}")
        session.closing = True
        await session.lock.acquire()
        try:
            self.registry.remove_session(session_id)
            self._release_sticky_dp_rank(session_id)
            self._kv_stats.remove_session(session_id)
            should_cleanup = session.active_collectors == 0
        finally:
            session.lock.release()
        await self._delete_store_refs(session.store_refs.kept_by_session(samples_received=samples_received))
        if should_cleanup and session.spool_dir is not None:
            cleanup_session_spool_dir(session.spool_dir)
        return Response(status_code=204)

    def _collect_samples(
        self,
        session_id: str,
        session: SessionStateV2,
        *,
        max_seq_len: int | None,
        agent_metadata: dict | None = None,
    ) -> Response:
        metadata = self._session_metadata(session_id, session)
        fields = COMPUTED_FIELDS_V2
        if session.sampling_support_replay:
            fields += ROLLOUT_SAMPLING_MASK_FIELDS
        if agent_metadata is not None:
            metadata["agent"] = agent_metadata
        if not session.tree.nodes:
            return _samples_response(encode_samples([], metadata, empty_reason="no_records", fields=fields))

        try:
            material = build_leaf_material(
                self.config,
                session,
                self.registry,
                session_id=session_id,
                max_seq_len=max_seq_len,
                use_addition_r3=self.use_addition_r3,
                # The latest generation is always a leaf; its mismatch is already in the session metadata.
                # A copy: hooks may edit the session metadata, which must not reach that leaf's sample.
                computed_mismatch={session.latest().seq: deepcopy(metadata.get("tito_session_mismatch"))},
            )
        except StorePlanError as exc:
            # Not a 422: the rollout raises it again and stops, as it does for one from /generate.
            raise OutputStoreContractError(str(exc)) from exc
        except (AssertionError, ValueError) as exc:
            return Response(content=str(exc).encode(), status_code=422, media_type="text/plain")
        if not material:
            return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))

        # Hook lane: a policy bug is a deterministic 422 carrying the hook's
        # identity, never a masked 500 (server death stays loud).
        try:
            picked = self.sample_picker(material, metadata)
            picked_ids = [id(sample) for sample in picked]
            allowed = {id(sample) for sample in material}
            if any(sample_id not in allowed for sample_id in picked_ids) or len(picked_ids) != len(set(picked_ids)):
                raise ValueError(
                    "pick hook must return a subset of its input samples without duplicates (pure selection)"
                )
            samples = self.sample_postprocessor(picked, metadata)
        except Exception as exc:
            body = (
                f"session sample hook failed (picker={self.config.session_sample_picker_path}, "
                f"postprocessor={self.config.session_sample_postprocessor_path}): {exc}"
            )
            return Response(content=body.encode(), status_code=422, media_type="text/plain")
        if not samples:
            return _samples_response(encode_samples([], metadata, empty_reason="all_truncated", fields=fields))
        # Hooks may inspect or mutate session metadata, so publish the
        # authoritative server-owned value only at the wire boundary.
        if self.config.sglang_speculative_algorithm is not None:
            metadata[SESSION_ROLLOUT_METRICS_KEY] = build_session_rollout_metrics(session_id, session.tree.nodes)
        response = _samples_response(encode_samples(samples, metadata, fields=fields))
        session.store_refs.hand_over(samples)
        return response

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
            prepared, attach_parent = prepare_token_ids_and_request_args(
                session,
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

            checkpoint_token_ids = attach_parent.token_ids if attach_parent is not None else []
            self._maybe_request_addition_r3(request_body, checkpoint_token_ids, prompt_token_ids)
            _add_session_extra_key(request_body, session)
            resolved_priority = self._apply_dynamic_priority(request_body, session)
            self._apply_sticky_dp_rank(request_body, session_id)

            # orjson: the body carries the whole prompt's input_ids on every turn.
            can_true_stream = (
                self._true_streaming
                and response_intent.stream
                and hasattr(self.backend, "open_stream")
                and self._output_store is None
                and not self.config.use_sampling_support_replay
                and not self.config.use_rollout_indexer_replay
                and self.config.rollout_top_logprobs_num == 0
            )
            if can_true_stream:
                stream_request_body = {k: v for k, v in request_body.items() if k != "return_meta_info"}
                stream_request_body["stream"] = True
                stream_request_body["stream_options"] = {"include_usage": True}
                stream_request_body["return_output_ids_in_sglext"] = True
                stream_request_body["return_cached_tokens_details"] = True
                if self.config.sglang_speculative_algorithm is not None:
                    stream_request_body["return_spec_tokens_details"] = True
                proxy_body = orjson.dumps(stream_request_body)
            else:
                proxy_body = orjson.dumps(request_body)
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
        except BaseException:
            if turn1_release is not None:
                turn1_release()
            raise
        if can_true_stream:
            return await self._chat_completions_true_stream(
                session_id=session_id,
                session=session,
                attach_parent=attach_parent,
                method=method,
                query=query,
                headers=headers,
                proxy_body=proxy_body,
                request_timestamp=request_timestamp,
                request_body=request_body,
                request_messages=request_messages,
                prompt_token_ids=prompt_token_ids,
                tito_tokenizer=tito_tokenizer,
                response_intent=response_intent,
                lease=lease,
                kv_targets=kv_targets,
                turn1_release=turn1_release,
            )

        proxy_kwargs = {"backend_url": lease.backend_url} if lease.backend_url is not None else {}

        async def _run_proxy_with_lease():
            try:
                return await self.backend.do_proxy(
                    ProxyRequest(method=method, query=query),
                    "v1/chat/completions",
                    body=proxy_body,
                    headers=headers,
                    **proxy_kwargs,
                )
            finally:
                if turn1_release is not None:
                    turn1_release()
                lease.release()

        proxy_task = asyncio.create_task(_run_proxy_with_lease())

        # For streaming clients, enter StreamingResponse after a short grace period so
        # immediate 4xx errors (e.g. HTTP 400 context overflow) still return exact status
        # codes, while long-thinking/queued turns emit SSE `: keepalive` comments every
        # N seconds so the TCP tunnel never sits silently idle and hits [Errno 104].
        if response_intent.stream and self._stream_keepalive_secs > 0:
            if self._stream_grace_secs > 0:
                done, _ = await asyncio.wait({proxy_task}, timeout=self._stream_grace_secs)
                if proxy_task in done:
                    result = proxy_task.result()
                    await self._take_store_ref(session, request_body, result)
                    if result["status_code"] != 200:
                        return proxy_result_to_response(result)
                    response = await self._commit_chat_turn(
                        session_id=session_id,
                        session=session,
                        attach_parent=attach_parent,
                        method=method,
                        request_timestamp=request_timestamp,
                        request_body=request_body,
                        request_messages=request_messages,
                        prompt_token_ids=prompt_token_ids,
                        tito_tokenizer=tito_tokenizer,
                        result=result,
                        kv_targets=kv_targets,
                    )
                    return _chat_client_response(result, response, response_intent)

            keepalive_secs = self._stream_keepalive_secs

            async def _sse_keepalive_stream():
                try:
                    yield b": keepalive\n\n"
                    while True:
                        done, _ = await asyncio.wait({proxy_task}, timeout=keepalive_secs)
                        if proxy_task in done:
                            break
                        yield b": keepalive\n\n"

                    result = proxy_task.result()
                    await self._take_store_ref(session, request_body, result)
                    if result["status_code"] != 200:
                        raw_msg = result["response_body"].decode("utf-8", errors="replace")[:4096]
                        err_payload = {"error": {"status_code": result["status_code"], "message": raw_msg}}
                        yield b"data: " + orjson.dumps(err_payload) + b"\n\n"
                        return

                    response = await self._commit_chat_turn(
                        session_id=session_id,
                        session=session,
                        attach_parent=attach_parent,
                        method=method,
                        request_timestamp=request_timestamp,
                        request_body=request_body,
                        request_messages=request_messages,
                        prompt_token_ids=prompt_token_ids,
                        tito_tokenizer=tito_tokenizer,
                        result=result,
                        kv_targets=kv_targets,
                    )
                    sse = b"data: " + _render_json(_response_to_stream_chunk(response)) + b"\n\ndata: [DONE]\n\n"
                    # Write in 32 KiB chunks to avoid bursting large responses on a single write.
                    for off in range(0, len(sse), 32768):
                        yield sse[off : off + 32768]
                except asyncio.CancelledError:
                    if not proxy_task.done():
                        proxy_task.cancel()
                    raise
                except Exception as exc:
                    logger.exception("Streaming chat_completions failed for session %s", session_id)
                    err_payload = {"error": {"type": type(exc).__name__, "message": str(exc)}}
                    yield b"data: " + orjson.dumps(err_payload) + b"\n\n"

            return StreamingResponse(
                _sse_keepalive_stream(),
                status_code=200,
                headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
                media_type="text/event-stream",
            )

        result = await proxy_task
        await self._take_store_ref(session, request_body, result)

        # Non-200 (e.g. 400 context too long) passes through unrecorded so the
        # agent can retry or handle the error.
        if result["status_code"] != 200:
            return proxy_result_to_response(result)

        response = await self._commit_chat_turn(
            session_id=session_id,
            session=session,
            attach_parent=attach_parent,
            method=method,
            request_timestamp=request_timestamp,
            request_body=request_body,
            request_messages=request_messages,
            prompt_token_ids=prompt_token_ids,
            tito_tokenizer=tito_tokenizer,
            result=result,
            kv_targets=kv_targets,
        )
        return _chat_client_response(result, response, response_intent)

    async def _chat_completions_true_stream(
        self,
        *,
        session_id: str,
        session: SessionStateV2,
        attach_parent,
        method: str,
        query: str,
        headers: dict,
        proxy_body: bytes,
        request_timestamp: float,
        request_body: dict,
        request_messages: list[dict],
        prompt_token_ids: list[int],
        tito_tokenizer,
        response_intent,
        lease=None,
        kv_targets: tuple[str, str, str | None] | None = None,
        turn1_release=None,
    ) -> Response:
        """End-to-end true SSE streaming: forward SGLang token deltas in real time
        to the client while assembling exact TITO/R3 metadata for ``SessionTree``."""
        # sglang-router strips unknown JSON body keys on typed /v1/chat/completions
        # requests, so opt into sglext.output_ids via SGLang's header-based switch too.
        stream_headers = {**headers, "x-sglext-return-output-ids": "1"}
        stream_kwargs = (
            {"backend_url": lease.backend_url}
            if (lease is not None and lease.backend_url is not None)
            else {}
        )
        try:
            stream_res = await self.backend.open_stream(
                ProxyRequest(method=method, query=query),
                "v1/chat/completions",
                body=proxy_body,
                headers=stream_headers,
                **stream_kwargs,
            )
        except BaseException:
            if turn1_release is not None:
                turn1_release()
            if lease is not None:
                lease.release()
            raise
        if stream_res["status_code"] != 200 or stream_res.get("stream") is None:
            if turn1_release is not None:
                turn1_release()
            if lease is not None:
                lease.release()
            return proxy_result_to_response(stream_res)

        upstream_resp = stream_res["stream"]
        keepalive_secs = self._stream_keepalive_secs if self._stream_keepalive_secs > 0 else 15.0
        include_client_logprobs = bool(response_intent.logprobs)
        require_r3 = bool(request_body.get("return_routed_experts"))

        async def _forward_and_assemble():
            buf = bytearray()
            chunk_id = ""
            created = int(time.time())
            model = request_body.get("model", "")
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            has_reasoning = False
            tool_calls_by_idx: dict[int, dict] = {}
            stream_logprobs: list[float] = []
            finish_reason: str | None = None
            matched_stop = None
            usage: dict | None = None
            sglext: dict = {}
            saw_done = False

            try:
                while not saw_done:
                    try:
                        raw_bytes = await asyncio.wait_for(upstream_resp.content.readany(), timeout=keepalive_secs)
                    except TimeoutError:
                        yield b": keepalive\n\n"
                        continue
                    if not raw_bytes:
                        break
                    search_start = len(buf)
                    buf.extend(raw_bytes)
                    # Split complete lines in O(N) without any aiohttp readline() 64 KiB cap
                    # (sglext routed_experts lines can be 100-200 MB, so always scan from search_start).
                    while True:
                        nl = buf.find(b"\n", search_start)
                        if nl < 0:
                            break
                        line = bytes(buf[:nl]).rstrip(b"\r")
                        del buf[: nl + 1]
                        search_start = 0
                        if not line or line.startswith(b":"):
                            continue
                        if not line.startswith(b"data:"):
                            continue
                        payload = line[5:].lstrip(b" ")
                        if payload == b"[DONE]":
                            saw_done = True
                            break
                        chunk = orjson.loads(payload)
                        # First SSE data chunk from SGLang means Turn-1 Prefill is 100% done
                        # and KV is inserted in RadixTree/HiCache — release sibling followers now!
                        if turn1_release is not None:
                            turn1_release()
                        if chunk.get("id"):
                            chunk_id = chunk["id"]
                        if chunk.get("created") is not None:
                            created = chunk["created"]
                        if chunk.get("model"):
                            model = chunk["model"]
                        if "error" in chunk:
                            yield b"data: " + orjson.dumps(chunk) + b"\n\n"
                            return
                        if chunk.get("sglext"):
                            sglext.update(chunk["sglext"])
                        if chunk.get("usage") is not None:
                            usage = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if choices:
                            ch0 = choices[0]
                            delta = ch0.get("delta") or {}
                            if delta.get("content"):
                                content_parts.append(delta["content"])
                            rc = delta.get("reasoning_content")
                            if isinstance(rc, str):
                                has_reasoning = True
                                if rc:
                                    reasoning_parts.append(rc)
                            for tc in delta.get("tool_calls") or []:
                                idx = tc.get("index", 0)
                                cur = tool_calls_by_idx.setdefault(
                                    idx,
                                    {
                                        "id": None,
                                        "index": idx,
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""},
                                    },
                                )
                                if tc.get("id"):
                                    cur["id"] = tc["id"]
                                if tc.get("type"):
                                    cur["type"] = tc["type"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    cur["function"]["name"] += fn["name"]
                                if fn.get("arguments"):
                                    cur["function"]["arguments"] += fn["arguments"]
                            lp_content = (ch0.get("logprobs") or {}).get("content") or []
                            for item in lp_content:
                                stream_logprobs.append(item["logprob"])
                            if ch0.get("finish_reason") is not None:
                                finish_reason = ch0["finish_reason"]
                                matched_stop = ch0.get("matched_stop")

                            # Forward clean delta chunk immediately (strip sglext, and strip logprobs unless asked).
                            if include_client_logprobs and "sglext" not in chunk:
                                yield b"data: " + payload + b"\n\n"
                            else:
                                client_choices = [
                                    {k: v for k, v in c.items() if include_client_logprobs or k != "logprobs"}
                                    for c in choices
                                ]
                                client_chunk = {
                                    k: (client_choices if k == "choices" else v)
                                    for k, v in chunk.items()
                                    if k != "sglext"
                                }
                                yield b"data: " + orjson.dumps(client_chunk) + b"\n\n"
                        elif chunk.get("usage") is not None:
                            if "sglext" not in chunk:
                                yield b"data: " + payload + b"\n\n"
                            else:
                                client_chunk = {k: v for k, v in chunk.items() if k != "sglext"}
                                yield b"data: " + orjson.dumps(client_chunk) + b"\n\n"

                if not saw_done:
                    raise RuntimeError("Upstream SSE stream ended before [DONE]")
                if finish_reason == "abort":
                    raise RuntimeError("Upstream generation aborted before completion")

                raw_out_ids = sglext.get("output_ids")
                output_ids = raw_out_ids[0] if (isinstance(raw_out_ids, list) and raw_out_ids) else []
                if len(stream_logprobs) != len(output_ids):
                    raise RuntimeError(
                        f"Streamed logprobs/output_ids length mismatch: "
                        f"logprobs={len(stream_logprobs)} vs output_ids={len(output_ids)}"
                    )
                if require_r3 and sglext.get("routed_experts") is None:
                    raise RuntimeError("Streamed response missing sglext.routed_experts while R3 is enabled")

                weight_version = None
                if hasattr(self.backend, "get_weight_version"):
                    weight_version = await self.backend.get_weight_version(headers)

                assistant_message: dict = {"role": "assistant", "content": "".join(content_parts)}
                if has_reasoning:
                    assistant_message["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls_by_idx:
                    assistant_message["tool_calls"] = [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)]

                output_token_logprobs = [[lp, tid] for lp, tid in zip(stream_logprobs, output_ids, strict=True)]
                spec_details = sglext.get("spec_tokens_details") or {}
                cached_details = sglext.get("cached_tokens_details") or {}
                cached_tokens = (
                    int(cached_details.get("device") or 0)
                    + int(cached_details.get("host") or 0)
                    + int(cached_details.get("storage") or 0)
                )
                if not cached_tokens and isinstance(usage, dict):
                    cached_tokens = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
                meta_info: dict = {
                    "id": chunk_id,
                    "output_token_logprobs": output_token_logprobs,
                    "completion_tokens": len(output_ids),
                    "prompt_tokens": len(prompt_token_ids),
                    "cached_tokens": cached_tokens,
                    "e2e_latency": time.time() - request_timestamp,
                    "finish_reason": {"type": finish_reason, "matched": matched_stop},
                }
                if cached_details:
                    meta_info["cached_tokens_details"] = cached_details
                if "routed_experts" in sglext:
                    meta_info["routed_experts"] = sglext["routed_experts"]
                if weight_version is not None:
                    meta_info["weight_version"] = weight_version
                for k in (
                    "spec_verify_ct",
                    "spec_num_correct_drafts",
                    "spec_num_proposed_drafts",
                    "spec_accept_length",
                    "spec_accept_rate",
                ):
                    if k in spec_details:
                        meta_info[k] = spec_details[k]

                synthetic_response = {
                    "id": chunk_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": assistant_message,
                            "finish_reason": finish_reason or "stop",
                            "matched_stop": matched_stop,
                            "meta_info": meta_info,
                        }
                    ],
                    "usage": usage
                    or {
                        "prompt_tokens": len(prompt_token_ids),
                        "completion_tokens": len(output_ids),
                        "total_tokens": len(prompt_token_ids) + len(output_ids),
                    },
                }

                # Commit BEFORE emitting [DONE] so the client's next turn is guaranteed
                # to see this turn already committed in SessionTree.
                await self._commit_chat_turn(
                    session_id=session_id,
                    session=session,
                    attach_parent=attach_parent,
                    method=method,
                    request_timestamp=request_timestamp,
                    request_body=request_body,
                    request_messages=request_messages,
                    prompt_token_ids=prompt_token_ids,
                    tito_tokenizer=tito_tokenizer,
                    result={"status_code": 200, "headers": stream_res["headers"]},
                    prebuilt_response=synthetic_response,
                    kv_targets=kv_targets,
                )
                yield b"data: [DONE]\n\n"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("True streaming chat_completions failed for session %s", session_id)
                err_payload = {"error": {"type": type(exc).__name__, "message": str(exc)}}
                yield b"data: " + orjson.dumps(err_payload) + b"\n\n"
            finally:
                if turn1_release is not None:
                    turn1_release()
                upstream_resp.close()
                if lease is not None:
                    lease.release()

        return StreamingResponse(
            _forward_and_assemble(),
            status_code=200,
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
            media_type="text/event-stream",
        )

    async def _commit_chat_turn(
        self,
        *,
        session_id: str,
        session: SessionStateV2,
        attach_parent,
        method: str,
        request_timestamp: float,
        request_body: dict,
        request_messages: list[dict],
        prompt_token_ids: list[int],
        tito_tokenizer,
        result: dict,
        prebuilt_response: dict | None = None,
        kv_targets: tuple[str, str, str | None] | None = None,
    ) -> dict:
        if prebuilt_response is not None:
            response = prebuilt_response
            choice = response["choices"][0]
            assistant_message = choice["message"]
            completion_token_ids = [item[1] for item in choice["meta_info"]["output_token_logprobs"]]
        else:
            response, choice, assistant_message, completion_token_ids = extract_completion(result)
        assistant_message = tito_tokenizer.postprocess_completion(
            choice=choice,
            assistant_message=assistant_message,
            completion_token_ids=completion_token_ids,
        )

        # Avoid O(T^2) Host RAM bloat across long multi-turn agent trajectories:
        # TrajectoryNode already retains `delta_messages`, and `merge.py` only reads
        # `record.request["messages"]` when `save_debug_trajectory_data` is set.
        stored_request = (
            request_body
            if self.config.save_debug_trajectory_data is not None
            else {k: v for k, v in request_body.items() if k != "messages"}
        )
        record = SessionRecord(
            timestamp=time.time(),
            request_timestamp=request_timestamp,
            method=method,
            path="/v1/chat/completions",
            status_code=result["status_code"],
            request=stored_request,
            response=response,
        )
        spec_meta_info = extract_spec_meta_info(response)
        turn_args = filter_turn_args(request_body)

        record_path = None
        session_spool_dir = None
        if self._spool_worker_dir is not None:
            session_spool_dir = self._spool_worker_dir / session_id
            record_path = await asyncio.get_running_loop().run_in_executor(
                self._sample_executor,
                partial(write_spooled_record, session_spool_dir, record, strip_input_ids=True),
            )

        # --- Phase 3: update state (lock held briefly) ---
        async with session.lock:
            if session.closing:
                logger.debug("Session %s closed during proxy, skipping state update", session_id)
                if record_path is not None:
                    record_path.unlink(missing_ok=True)
                return response

            if session_spool_dir is not None:
                session.spool_dir = session_spool_dir

            commit_generation(
                session,
                parent=attach_parent,
                request_messages=request_messages,
                assistant_message=assistant_message,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                max_trim_tokens=tito_tokenizer.max_trim_tokens,
                record=None if record_path is not None else record,
                record_path=record_path,
                committed_at=record.timestamp,
                spec_meta_info=spec_meta_info,
                response_id=response.get("id", ""),
                finish_reason=choice.get("finish_reason") or "",
                turn_args=turn_args,
            )
            self._record_kv_cache_turn(
                session_id=session_id,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=completion_token_ids,
                response=response,
                kv_targets=kv_targets,
                fallback_messages=request_messages,
            )
        return response


def _add_session_extra_key(request_body: dict, session: SessionStateV2) -> None:
    if session.extra_key is not None:
        request_body["extra_key"] = session.extra_key
