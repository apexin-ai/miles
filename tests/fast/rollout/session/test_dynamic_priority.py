"""Unit tests for 4-tier dynamic priority calculation and SessionServer passthrough."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import orjson
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.core import SessionCore
from miles.rollout.session.linear_trajectory import SessionRegistry
from miles.rollout.session.priority import (
    TIER_ACTIVE,
    TIER_AGING,
    TIER_BACKGROUND,
    TIER_SPRINT,
    DynamicPriorityConfig,
    SessionPriorityState,
    compute_dynamic_priority,
    lookup_sample_priority_tracker,
    register_group_priority,
    unregister_group_priority,
)
from miles.rollout.session.request_args import filter_turn_args
from miles.rollout.session.sessions import setup_session_routes
from miles.rollout.session.v2.core import SessionCoreV2
from miles.rollout.session.v2.session_state import SessionRegistryV2
from miles.utils.types import Sample


def test_compute_dynamic_priority_4_tiers_low_first():
    cfg = DynamicPriorityConfig(enabled=True, aging_secs=1200.0, low_values_first=True)

    # Tier 3 (Background): newly launched 0/8 ultra-long task, age <= 20 min
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=True, age_secs=10.0, config=cfg) == TIER_BACKGROUND
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=True, age_secs=1200.0, config=cfg) == TIER_BACKGROUND

    # Tier 2 (Active): 0/8 short/medium OR 1/8 ultra-long (age <= 20 min)
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=False, age_secs=10.0, config=cfg) == TIER_ACTIVE
    assert compute_dynamic_priority(completed=1, group_size=8, is_long=True, age_secs=600.0, config=cfg) == TIER_ACTIVE
    assert compute_dynamic_priority(completed=1, group_size=8, is_long=False, age_secs=600.0, config=cfg) == TIER_ACTIVE

    # Tier 1 (Aging / Anti-stale): >= 2/8 completed OR active age > 20 min
    assert compute_dynamic_priority(completed=2, group_size=8, is_long=True, age_secs=60.0, config=cfg) == TIER_AGING
    assert compute_dynamic_priority(completed=4, group_size=8, is_long=False, age_secs=60.0, config=cfg) == TIER_AGING
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=True, age_secs=1201.0, config=cfg) == TIER_AGING
    assert compute_dynamic_priority(completed=1, group_size=8, is_long=False, age_secs=1500.0, config=cfg) == TIER_AGING

    # Tier 0 (Sprint): >= 5/8 completed
    assert compute_dynamic_priority(completed=5, group_size=8, is_long=True, age_secs=60.0, config=cfg) == TIER_SPRINT
    assert compute_dynamic_priority(completed=7, group_size=8, is_long=False, age_secs=2400.0, config=cfg) == TIER_SPRINT


def test_compute_dynamic_priority_high_values_first_polarity():
    cfg = DynamicPriorityConfig(enabled=True, aging_secs=1200.0, low_values_first=False)
    assert compute_dynamic_priority(completed=5, group_size=8, is_long=False, age_secs=10.0, config=cfg) == 3
    assert compute_dynamic_priority(completed=2, group_size=8, is_long=False, age_secs=10.0, config=cfg) == 2
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=False, age_secs=10.0, config=cfg) == 1
    assert compute_dynamic_priority(completed=0, group_size=8, is_long=True, age_secs=10.0, config=cfg) == 0


def test_filter_turn_args_strips_priority():
    filtered = filter_turn_args({"model": "dsv41", "temperature": 1.0, "priority": 3, "input_ids": [1, 2], "messages": []})
    assert "priority" not in filtered
    assert filtered == {"model": "dsv41", "temperature": 1.0}


class _FakeTITOTokenizer:
    max_trim_tokens = 0
    allowed_append_roles = ("user", "tool")

    def resolve_request_args(self, request_args, turn_args=None):
        return request_args

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, template_args=None):
        return [101, 102, 103]

    def merge_tokens(self, old_messages, new_messages, pretokenized_token_ids, template_args=None):
        return list(pretokenized_token_ids) + [201, 202]

    def postprocess_completion(self, choice, assistant_message, completion_token_ids):
        return assistant_message

    def preserve_server_message_state(self, stored, request_messages):
        return list(request_messages)

    def create_comparator(self):
        return SimpleNamespace(compare_sequences=lambda a, b: [])


class _RecordingBackend:
    def __init__(self):
        self.calls: list[dict] = []

    async def do_proxy(self, request, path: str, *, body: bytes, headers: dict) -> dict:
        parsed = orjson.loads(body)
        self.calls.append({"path": path, "headers": headers, "body": parsed})
        resp = {
            "id": f"cmpl-{len(self.calls)}",
            "object": "chat.completion",
            "created": 123456,
            "model": parsed.get("model", "dsv41"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                    "meta_info": {
                        "output_token_logprobs": [[-0.1, 301]],
                        "completion_tokens": 1,
                    },
                }
            ],
        }
        return {
            "request_body": body,
            "response_body": orjson.dumps(resp),
            "status_code": 200,
            "headers": {"content-type": "application/json"},
        }


def _make_fake_config(use_v2: bool) -> SessionServerConfig:
    return SessionServerConfig(
        host="127.0.0.1",
        port=18100,
        instance_id="inst-0",
        backend_url="http://127.0.0.1:30000",
        routing_key_header="x-smg-routing-key",
        timeout=60.0,
        hf_checkpoint="fake-ckpt",
        chat_template_path=None,
        tito_model="default",
        apply_chat_template_kwargs=None,
        use_rollout_routing_replay=False,
        use_rollout_indexer_replay=False,
        rollout_indexer_topk_num_streams=None,
        use_sampling_support_replay=False,
        sglang_speculative_algorithm=None,
        num_layers=None,
        moe_router_topk=None,
        save_debug_trajectory_data=None,
        lora_rank=0,
        lora_adapter_path=None,
        lora_train_only=False,
        use_session_server="v2" if use_v2 else "v1",
        session_message_matcher="strict",
        pause_generation_mode="in_place",
        session_sample_picker_path=None,
        session_sample_postprocessor_path=None,
        rollout_top_logprobs_num=0,
        rollout_sampling_logprobs_mode="raw",
        rollout_temperature=1.0,
        output_store_backend_config=None,
    )


@pytest.mark.parametrize("use_v2", [False, True])
def test_session_core_priority_injection_and_live_updates(monkeypatch: pytest.MonkeyPatch, use_v2: bool):
    """End-to-end test through FastAPI routes: Tier 3 -> Tier 1 (completed=2) -> Tier 0 (completed=5) and opt-out when disabled."""
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "1")
    monkeypatch.setenv("MILES_SESSION_PRIORITY_AGING_SECS", "1200")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "0")

    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    backend = _RecordingBackend()
    cfg = _make_fake_config(use_v2)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    if use_v2:
        monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
        monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    setup_session_routes(app, backend, cfg)
    client = TestClient(app)

    # 1. Create a 0/8 ultra-long session -> starts at Tier 3 (Background)
    r = client.post(
        "/sessions",
        json={
            "priority_group_size": 8,
            "priority_is_long": True,
            "priority_completed": 0,
        },
    )
    assert r.status_code == 200
    sid = r.json()["session_id"]

    chat_payload = {"model": "dsv41", "messages": [{"role": "user", "content": "turn 1"}]}
    r1 = client.post(f"/sessions/{sid}/v1/chat/completions", json=chat_payload)
    assert r1.status_code == 200
    assert backend.calls[-1]["body"]["priority"] == TIER_BACKGROUND

    # 2. Sibling completions reach 2/8 -> promotes to Tier 1 (Aging)
    up1 = client.post(f"/sessions/{sid}/priority", json={"completed": 2})
    assert up1.status_code == 200
    assert up1.json()["priority"] == TIER_AGING

    chat_payload2 = {
        "model": "dsv41",
        "messages": [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "turn 2"},
        ],
    }
    r2 = client.post(f"/sessions/{sid}/v1/chat/completions", json=chat_payload2)
    assert r2.status_code == 200
    assert backend.calls[-1]["body"]["priority"] == TIER_AGING

    # 3. Sibling completions reach 5/8 -> promotes to Tier 0 (Sprint)
    up2 = client.post(f"/sessions/{sid}/priority", json={"completed": 5})
    assert up2.status_code == 200
    assert up2.json()["priority"] == TIER_SPRINT

    chat_payload3 = {
        "model": "dsv41",
        "messages": chat_payload2["messages"]
        + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "turn 3"}],
    }
    r3 = client.post(f"/sessions/{sid}/v1/chat/completions", json=chat_payload3)
    assert r3.status_code == 200
    assert backend.calls[-1]["body"]["priority"] == TIER_SPRINT

    # 4. Self-aging without any RPC: a 0/8 ultra-long session started 25 min ago resolves to Tier 1 directly
    r_old = client.post(
        "/sessions",
        json={
            "priority_group_size": 8,
            "priority_is_long": True,
            "priority_completed": 0,
            "priority_group_started_at": 1.0,  # epoch=1s => age >> 1200s
        },
    )
    assert r_old.status_code == 200
    sid_old = r_old.json()["session_id"]
    r_old_chat = client.post(f"/sessions/{sid_old}/v1/chat/completions", json=chat_payload)
    assert r_old_chat.status_code == 200
    assert backend.calls[-1]["body"]["priority"] == TIER_AGING


def test_session_core_omits_priority_when_disabled(monkeypatch: pytest.MonkeyPatch):
    """When MILES_SESSION_DYNAMIC_PRIORITY=0 (default), no priority field is injected."""
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "0")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "0")

    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    backend = _RecordingBackend()
    cfg = _make_fake_config(use_v2=True)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
    monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    setup_session_routes(app, backend, cfg)
    client = TestClient(app)

    sid = client.post("/sessions", json={}).json()["session_id"]
    r = client.post(f"/sessions/{sid}/v1/chat/completions", json={"model": "dsv41", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    assert "priority" not in backend.calls[-1]["body"]


def test_group_priority_tracker_pushes_updates_to_active_siblings(monkeypatch: pytest.MonkeyPatch):
    """Completing a sample pushes updated `completed` counts to all remaining active sibling sessions."""
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "1")
    pushed: list[tuple[str, dict]] = []

    async def _fake_post(url: str, payload: dict, action: str = "post"):
        pushed.append((url, payload))
        return {"ok": True}

    monkeypatch.setattr("miles.rollout.session.priority.post", _fake_post)

    samples = [Sample(index=100 + i, prompt="p") for i in range(8)]
    tracker = register_group_priority(samples, is_long=True)
    assert lookup_sample_priority_tracker(samples[0]) is tracker
    assert tracker.initial_create_fields()["priority_is_long"] is True
    assert tracker.initial_create_fields()["priority_group_size"] == 8

    async def _run():
        tracker.register_session("http://127.0.0.1:18100", "sid-a")
        tracker.register_session("http://127.0.0.1:18101", "sid-b")
        tracker.on_sample_done()
        if tracker._pending_tasks:
            await asyncio.gather(*list(tracker._pending_tasks))
        tracker.unregister_session("sid-a")
        tracker.on_sample_done()
        if tracker._pending_tasks:
            await asyncio.gather(*list(tracker._pending_tasks))

    try:
        asyncio.run(_run())
    finally:
        unregister_group_priority(samples)

    assert lookup_sample_priority_tracker(samples[0]) is None
    assert ("http://127.0.0.1:18100/sessions/sid-a/priority", {"completed": 1}) in pushed
    assert ("http://127.0.0.1:18101/sessions/sid-b/priority", {"completed": 1}) in pushed
    assert ("http://127.0.0.1:18101/sessions/sid-b/priority", {"completed": 2}) in pushed
    assert ("http://127.0.0.1:18100/sessions/sid-a/priority", {"completed": 2}) not in pushed


def test_session_v2_true_streaming_forwards_priority(monkeypatch: pytest.MonkeyPatch):
    """Under MILES_SESSION_TRUE_STREAMING=1 + MILES_SESSION_DYNAMIC_PRIORITY=1, open_stream receives priority in JSON body."""
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "1")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "1")

    captured: list[dict] = []

    class _FakeStreamContent:
        def __init__(self, chunks: list[bytes]):
            self._chunks = list(chunks)

        async def readany(self) -> bytes:
            return self._chunks.pop(0) if self._chunks else b""

    class _FakeUpstreamResp:
        def __init__(self, sse_bytes: bytes):
            self.content = _FakeStreamContent([sse_bytes])
            self.closed = False

        def close(self):
            self.closed = True

    class _StreamingBackend(_RecordingBackend):
        async def open_stream(self, request, path: str, *, body: bytes, headers: dict) -> dict:
            parsed = orjson.loads(body)
            captured.append({"path": path, "headers": headers, "body": parsed})
            chunk1 = {
                "id": "cmpl-s1",
                "object": "chat.completion.chunk",
                "created": 123,
                "model": "dsv41",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "hi"},
                        "logprobs": {"content": [{"token": "hi", "logprob": -0.2}]},
                        "finish_reason": "stop",
                    }
                ],
                "sglext": {"output_ids": [[301]]},
            }
            sse = b"data: " + orjson.dumps(chunk1) + b"\n\ndata: [DONE]\n\n"
            return {
                "request_body": body,
                "response_body": b"",
                "status_code": 200,
                "headers": {"content-type": "text/event-stream"},
                "stream": _FakeUpstreamResp(sse),
            }

    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    backend = _StreamingBackend()
    cfg = _make_fake_config(use_v2=True)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
    monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    setup_session_routes(app, backend, cfg)
    client = TestClient(app)

    sid = client.post(
        "/sessions",
        json={"priority_group_size": 8, "priority_is_long": True, "priority_completed": 5},
    ).json()["session_id"]

    r = client.post(
        f"/sessions/{sid}/v1/chat/completions",
        json={"model": "dsv41", "stream": True, "messages": [{"role": "user", "content": "sprint!"}]},
    )
    assert r.status_code == 200
    assert len(captured) == 1
    assert captured[0]["body"]["priority"] == TIER_SPRINT
    assert captured[0]["body"]["stream"] is True

