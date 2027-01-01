"""Unit tests for Dynamic Tiered D-fast / D-slow Decode Routing in SessionServer (v1 & v2)."""

from __future__ import annotations

import asyncio
from argparse import Namespace
from types import SimpleNamespace

import orjson
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from miles.backends.sglang_utils.router_args_utils import compute_sglang_router_args
from miles.rollout.session.config import SessionServerConfig
from miles.rollout.session.core import compute_sticky_dp_rank
from miles.rollout.session.priority import TIER_ACTIVE, TIER_AGING, TIER_SPRINT, SessionPriorityState
from miles.rollout.session.request_args import filter_turn_args
from miles.rollout.session.sessions import setup_session_routes
from miles.rollout.session.tiered_decode import TieredDecodeConfig, TieredDecodeRouter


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
    def __init__(self, *, decode_workers: list[dict] | None = None, hold_event: asyncio.Event | None = None):
        self.calls: list[dict] = []
        self._decode_workers = decode_workers
        self._hold_event = hold_event
        self.entered_event: asyncio.Event | None = None

    async def list_decode_workers(self) -> list[dict]:
        return list(self._decode_workers) if self._decode_workers is not None else []

    async def do_proxy(
        self, request, path: str, *, body: bytes, headers: dict, backend_url: str | None = None
    ) -> dict:
        parsed = orjson.loads(body)
        self.calls.append({"path": path, "headers": dict(headers), "body": parsed, "backend_url": backend_url})
        if self.entered_event is not None:
            self.entered_event.set()
        if self._hold_event is not None:
            await self._hold_event.wait()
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

    async def open_stream(
        self, request, path: str, *, body: bytes, headers: dict, backend_url: str | None = None
    ) -> dict:
        parsed = orjson.loads(body)
        self.calls.append({"path": path, "headers": dict(headers), "body": parsed, "backend_url": backend_url})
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
                self.closed = False

            def close(self):
                self.closed = True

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


def _wire_app(monkeypatch: pytest.MonkeyPatch, backend, use_v2: bool):
    fake_tok = SimpleNamespace(chat_template=None)
    fake_tito = _FakeTITOTokenizer()
    cfg = _make_config(use_v2)

    monkeypatch.setattr("miles.rollout.session.sessions.load_tokenizer", lambda *a, **kw: fake_tok)
    monkeypatch.setattr("miles.rollout.session.sessions.get_tito_tokenizer", lambda *a, **kw: fake_tito)
    monkeypatch.setattr("miles.rollout.session.sessions.detect_inline_system_support", lambda *a, **kw: True)
    if use_v2:
        monkeypatch.setattr("miles.rollout.session.v2.core.init_worker_spool_dir", lambda: None)
        monkeypatch.setattr("miles.rollout.session.v2.core.load_function", lambda *a, **kw: None)

    app = FastAPI()
    core = setup_session_routes(app, backend, cfg)
    return app, core


def test_tiered_config_per_worker_cap_and_turn_args_filtering(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MILES_SESSION_TIERED_DECODE", "1")
    monkeypatch.setenv("MILES_SESSION_D_FAST_MAX_INFLIGHT", "64")
    monkeypatch.setenv("MILES_SESSION_NUM_WORKERS", "4")
    monkeypatch.delenv("MILES_SESSION_D_FAST_MAX_INFLIGHT_PER_WORKER", raising=False)

    cfg = TieredDecodeConfig.from_env()
    assert cfg.enabled is True
    assert cfg.per_worker_cap == 16

    monkeypatch.setenv("MILES_SESSION_D_FAST_MAX_INFLIGHT_PER_WORKER", "12")
    assert TieredDecodeConfig.from_env().per_worker_cap == 12

    filtered = filter_turn_args(
        {
            "model": "dsv41",
            "temperature": 1.0,
            "priority": 0,
            "routed_dp_rank": 3,
            "disagg_prefill_dp_rank": 3,
            "routed_prefill_dp_rank": 1,
            "routed_decode_dp_rank": 2,
            "input_ids": [1, 2],
            "messages": [],
        }
    )
    assert filtered == {"model": "dsv41", "temperature": 1.0}


def test_tiered_decode_atomic_cap_overflow_and_idempotent_release():
    cfg = TieredDecodeConfig(
        enabled=True,
        max_fast_inflight=2,
        num_workers=1,
        sprint_frac=0.5,
        aging_secs=900.0,
        autodetect=False,
    )
    router = TieredDecodeRouter(cfg)

    sprint_session = SimpleNamespace(
        priority_state=SessionPriorityState(group_size=8, completed=4, group_started_at=10_000.0)
    )
    aging_session = SimpleNamespace(
        priority_state=SessionPriorityState(group_size=8, completed=0, group_started_at=10_000.0)
    )
    bulk_session = SimpleNamespace(
        priority_state=SessionPriorityState(group_size=8, completed=1, group_started_at=10_000.0)
    )

    # Bulk session goes to D-slow (worker 1)
    l_bulk = router.acquire("sid-bulk", bulk_session, priority=TIER_ACTIVE, now=10_100.0)
    assert l_bulk.tier == "slow"
    assert l_bulk.target_worker == 1
    assert l_bulk.overflow is False
    assert router.fast_inflight == 0

    # Sprint (4/8 done) & Aging (age >= 900s) admitted to D-fast up to cap=2
    l1 = router.acquire("sid-s1", sprint_session, priority=TIER_SPRINT, now=10_100.0)
    l2 = router.acquire("sid-a1", aging_session, priority=TIER_AGING, now=10_950.0)
    assert l1.tier == "fast" and l1.target_worker == 0
    assert l2.tier == "fast" and l2.target_worker == 0
    assert router.fast_inflight == 2

    # 3rd sprint overflows smoothly to D-slow (never queues on D-fast!)
    l3 = router.acquire("sid-s2", sprint_session, priority=TIER_SPRINT, now=10_100.0)
    assert l3.tier == "slow"
    assert l3.target_worker == 1
    assert l3.overflow is True
    assert router.fast_inflight == 2

    # Releasing l1 twice is idempotent and frees exactly 1 slot
    l1.release()
    l1.release()
    assert router.fast_inflight == 1

    # Next sprint is admitted back into D-fast
    l4 = router.acquire("sid-s3", sprint_session, priority=TIER_SPRINT, now=10_100.0)
    assert l4.tier == "fast" and l4.target_worker == 0
    assert router.fast_inflight == 2
    l2.release()
    l4.release()
    assert router.fast_inflight == 0


def test_tiered_decode_autodetect_reversed_registration_and_single_worker_safety():
    """Auto-detect finds D-fast by lowest max_running_requests even if D-slow registered at index 0,
    and disables X-SMG-Target-Worker if <2 healthy decode workers exist (avoiding 503 TargetWorkerMiss)."""
    cfg = TieredDecodeConfig(enabled=True, max_fast_inflight=16, autodetect=True)
    router = TieredDecodeRouter(cfg)

    # Reversed registration: worker[0] is D-slow (384), worker[1] is D-fast (96)
    backend_reversed = _RecordingBackend(
        decode_workers=[
            {"url": "http://d-slow:30001", "max_running_requests": 384, "cuda_graph_max_bs": 256},
            {"url": "http://d-fast:30002", "max_running_requests": 96, "cuda_graph_max_bs": 96},
        ]
    )
    asyncio.run(router.refresh_topology(backend_reversed, force=True))

    sprint_session = SimpleNamespace(priority_state=SessionPriorityState(group_size=8, completed=5))
    bulk_session = SimpleNamespace(priority_state=SessionPriorityState(group_size=8, completed=0))

    l_fast = router.acquire("s1", sprint_session, priority=TIER_SPRINT)
    l_slow = router.acquire("s2", bulk_session, priority=TIER_ACTIVE)
    assert l_fast.tier == "fast" and l_fast.target_worker == 1
    assert l_slow.tier == "slow" and l_slow.target_worker == 0
    l_fast.release()

    # Degraded to 1 healthy decode worker -> must omit X-SMG-Target-Worker
    backend_single = _RecordingBackend(
        decode_workers=[{"url": "http://d-only:30001", "max_running_requests": 384}]
    )
    asyncio.run(router.refresh_topology(backend_single, force=True))
    l_fallback = router.acquire("s3", sprint_session, priority=TIER_SPRINT)
    assert l_fallback.tier == "default"
    assert l_fallback.target_worker is None


@pytest.mark.parametrize("use_v2,true_stream", [(False, False), (True, False), (True, True)])
def test_session_mid_trajectory_promotion_dslow_to_dfast_keeps_p_sticky(
    monkeypatch: pytest.MonkeyPatch, use_v2: bool, true_stream: bool
):
    """Turn 1 (0/8 done) routes to D-slow (worker 1); after sibling completions reach 4/8,
    Turn 2 promotes to D-fast (worker 0) while X-SMG-Routing-Key stays identical for 100% P cache hit."""
    monkeypatch.setenv("MILES_SESSION_TIERED_DECODE", "1")
    monkeypatch.setenv("MILES_SESSION_D_FAST_MAX_INFLIGHT", "16")
    monkeypatch.setenv("MILES_SESSION_TIERED_SPRINT_FRAC", "0.5")
    monkeypatch.setenv("MILES_SESSION_DYNAMIC_PRIORITY", "1")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "1" if true_stream else "0")
    monkeypatch.setenv("MILES_SESSION_DP_SIZE", "8")
    monkeypatch.setenv("MILES_SESSION_PD_PREFILL_DP_SIZE", "8")

    backend = _RecordingBackend(
        decode_workers=[
            {"url": "http://d-fast:30001", "max_running_requests": 96},
            {"url": "http://d-slow:30002", "max_running_requests": 384},
        ]
    )
    app, core = _wire_app(monkeypatch, backend, use_v2)
    client = TestClient(app)

    sid = client.post(
        "/sessions",
        json={"priority_group_size": 8, "priority_is_long": False, "priority_completed": 0},
    ).json()["session_id"]

    # Turn 1: bulk -> D-slow (worker 1)
    r1 = client.post(
        f"/sessions/{sid}/v1/chat/completions",
        json={"model": "dsv41", "stream": true_stream, "messages": [{"role": "user", "content": "turn 1"}]},
    )
    assert r1.status_code == 200
    assert backend.calls[-1]["headers"]["x-smg-routing-key"] == sid
    assert backend.calls[-1]["headers"]["x-smg-target-worker"] == "1"
    expected_dp = compute_sticky_dp_rank(sid, 8)
    assert backend.calls[-1]["body"]["routed_dp_rank"] == expected_dp
    assert backend.calls[-1]["body"]["disagg_prefill_dp_rank"] == expected_dp

    # Promote via sibling completion count reaching 4/8
    up = client.post(f"/sessions/{sid}/priority", json={"completed": 4})
    assert up.status_code == 200

    # Turn 2: sprint -> D-fast (worker 0), SAME X-SMG-Routing-Key!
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
    assert backend.calls[-1]["headers"]["x-smg-routing-key"] == sid
    assert backend.calls[-1]["headers"]["x-smg-target-worker"] == "0"
    # Lease must be released after completion/streaming finishes
    assert core._tiered_decode.fast_inflight == 0

    health = client.get("/health").json()
    assert health["tiered_decode"]["fast_admitted"] == 1
    assert health["tiered_decode"]["slow_routed"] == 1
    assert health["tiered_decode"]["fast_inflight"] == 0


def test_dual_backend_url_mode_and_disabled_opt_out(monkeypatch: pytest.MonkeyPatch):
    """Dual backend URL mode routes fast turns to MILES_SESSION_FAST_BACKEND_URL without X-SMG-Target-Worker;
    when MILES_SESSION_TIERED_DECODE=0, neither header nor fast URL is used."""
    monkeypatch.setenv("MILES_SESSION_TIERED_DECODE", "1")
    monkeypatch.setenv("MILES_SESSION_FAST_BACKEND_URL", "http://127.0.0.1:31000")
    monkeypatch.setenv("MILES_SESSION_TRUE_STREAMING", "0")

    backend = _RecordingBackend()
    app, _ = _wire_app(monkeypatch, backend, use_v2=True)
    client = TestClient(app)

    sid_fast = client.post("/sessions", json={"priority_group_size": 8, "priority_completed": 5}).json()["session_id"]
    sid_slow = client.post("/sessions", json={"priority_group_size": 8, "priority_completed": 0}).json()["session_id"]

    client.post(f"/sessions/{sid_fast}/v1/chat/completions", json={"model": "dsv41", "messages": [{"role": "user", "content": "fast"}]})
    client.post(f"/sessions/{sid_slow}/v1/chat/completions", json={"model": "dsv41", "messages": [{"role": "user", "content": "slow"}]})

    assert backend.calls[0]["backend_url"] == "http://127.0.0.1:31000"
    assert "x-smg-target-worker" not in backend.calls[0]["headers"]
    assert backend.calls[1]["backend_url"] is None
    assert "x-smg-target-worker" not in backend.calls[1]["headers"]

    # Disabled opt-out: zero impact on unified deployments
    monkeypatch.setenv("MILES_SESSION_TIERED_DECODE", "0")
    monkeypatch.delenv("MILES_SESSION_FAST_BACKEND_URL", raising=False)
    backend_off = _RecordingBackend()
    app_off, _ = _wire_app(monkeypatch, backend_off, use_v2=True)
    client_off = TestClient(app_off)
    sid = client_off.post("/sessions", json={"priority_group_size": 8, "priority_completed": 7}).json()["session_id"]
    client_off.post(f"/sessions/{sid}/v1/chat/completions", json={"model": "dsv41", "messages": [{"role": "user", "content": "hi"}]})
    assert "x-smg-target-worker" not in backend_off.calls[-1]["headers"]
    assert backend_off.calls[-1]["backend_url"] is None


def test_compute_sglang_router_args_enforces_strict_routing_key_in_manual_mode():
    """Manual policy on main router or PD prefill pool must never allow keyless requests."""
    args = Namespace(
        router_args={
            "policy": "cache_aware",
            "prefill_policy": "manual",
            "decode_policy": "consistent_hashing",
            "allow_requests_without_routing_key": True,
        },
        sglang_router_policy=None,
        sglang_router_request_timeout_secs=600,
    )
    out = compute_sglang_router_args(
        args, host="127.0.0.1", port=30000, prometheus_port=30001, has_pd_disaggregation=True
    )
    assert out["pd_disaggregation"] is True
    assert out["prefill_policy"] == "manual"
    assert out["decode_policy"] == "consistent_hashing"
    assert out["allow_requests_without_routing_key"] is False
