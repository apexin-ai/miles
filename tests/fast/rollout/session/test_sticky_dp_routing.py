"""Unit tests for deterministic sticky DP-rank routing in SessionServer (v1 & v2)."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import orjson
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.core import compute_sticky_dp_rank
from miles.rollout.session.request_args import filter_turn_args
from miles.rollout.session.sessions import setup_session_routes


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
        self.calls.append({"path": path, "headers": dict(headers), "body": parsed})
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

    async def open_stream(self, request, path: str, *, body: bytes, headers: dict) -> dict:
        parsed = orjson.loads(body)
        self.calls.append({"path": path, "headers": dict(headers), "body": parsed})
        chunk1 = {
            "id": f"cmpl-s-{len(self.calls)}",
            "object": "chat.completion.chunk",
            "created": 123,
            "model": "dsv41",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "logprobs": {"content": [{"token": "ok", "logprob": -0.2}]},
                    "finish_reason": "stop",
                }
            ],
            "sglext": {"output_ids": [[301]]},
        }
        sse = b"data: " + orjson.dumps(chunk1) + b"\n\ndata: [DONE]\n\n"

        class _FakeContent:
            def __init__(self, data: bytes):
                self._chunks = [data]

            async def readany(self) -> bytes:
                return self._chunks.pop(0) if self._chunks else b""

        class _FakeResp:
            def __init__(self, data: bytes):
                self.content = _FakeContent(data)

            def close(self):
                pass

        return {
            "request_body": body,
            "response_body": b"",
            "status_code": 200,
            "headers": {"content-type": "text/event-stream"},
            "stream": _FakeResp(sse),
        }


def _make_config(use_v2: bool) -> SessionServerConfig:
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


def test_compute_sticky_dp_rank_deterministic_and_balanced():
    counts = Counter(compute_sticky_dp_rank(f"session-{i:04d}", 8) for i in range(240))
    assert set(counts.keys()) == set(range(8))
    # Expected 30 per rank; every rank should receive a healthy share (no collapse to rank 0).
    assert min(counts.values()) >= 15
    assert max(counts.values()) <= 45
    assert compute_sticky_dp_rank("session-0042", 8) == compute_sticky_dp_rank("session-0042", 8)


def test_filter_turn_args_strips_routed_dp_rank():
    filtered = filter_turn_args({"model": "dsv41", "routed_dp_rank": 5, "priority": 0, "input_ids": [1], "messages": []})
    assert filtered == {"model": "dsv41"}


@pytest.mark.parametrize("use_v2,true_stream", [(False, False), (True, False), (True, True)])
def test_session_server_pins_dp_rank_across_turns(
    monkeypatch: pytest.MonkeyPatch, use_v2: bool, true_stream: bool
):
    monkeypatch.setenv("MILES_SESSION_DP_SIZE", "8")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "1" if true_stream else "0")
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "0")

    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    backend = _RecordingBackend()
    cfg = _make_config(use_v2)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    if use_v2:
        monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
        monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    setup_session_routes(app, backend, cfg)
    client = TestClient(app)

    sid = client.post("/sessions", json={}).json()["session_id"]
    expected_rank = compute_sticky_dp_rank(sid, 8)

    r1 = client.post(
        f"/sessions/{sid}/v1/chat/completions",
        json={"model": "dsv41", "stream": true_stream, "messages": [{"role": "user", "content": "turn 1"}]},
    )
    assert r1.status_code == 200
    r2 = client.post(
        f"/sessions/{sid}/v1/chat/completions",
        json={
            "model": "dsv41",
            "stream": true_stream,
            "messages": [
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "turn 2"},
            ],
        },
    )
    assert r2.status_code == 200

    assert len(backend.calls) == 2
    for call in backend.calls:
        assert call["body"]["routed_dp_rank"] == expected_rank
        assert call["headers"]["x-smg-routing-key"] == sid
        assert call["headers"]["x-data-parallel-rank"] == str(expected_rank)


def test_session_server_omits_dp_rank_when_dp_size_is_1(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MILES_SESSION_DP_SIZE", raising=False)
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "0")

    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    backend = _RecordingBackend()
    cfg = _make_config(use_v2=True)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
    monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    setup_session_routes(app, backend, cfg)
    client = TestClient(app)

    sid = client.post("/sessions", json={}).json()["session_id"]
    r = client.post(
        f"/sessions/{sid}/v1/chat/completions",
        json={"model": "dsv41", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r.status_code == 200
    assert "routed_dp_rank" not in backend.calls[-1]["body"]
    assert not any(k.lower() == "x-data-parallel-rank" for k in backend.calls[-1]["headers"])
