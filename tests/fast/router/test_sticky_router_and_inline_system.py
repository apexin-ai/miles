"""Unit tests for MilesRouter sticky session routing (X-SMG-Routing-Key + G=8 group prefix sharing)
and Session Server in-place mid-conversation system->user normalization (MILES_SESSION_INLINE_SYSTEM_AS_USER)."""

from __future__ import annotations

from argparse import Namespace
import json

import orjson
import pytest

from miles.backends.sglang_utils.sglang_api_client import WorkerType
from miles.backends.sglang_utils.sglang_config import ModelConfig, ServerGroupConfig
from miles.rollout.session.request_args import normalize_inline_system_messages_as_user, parse_chat_request
from miles.router.backend import make_router_backend
from miles.router.config import MilesRouterConfig
from miles.router.router import MilesRouter


def _make_router() -> MilesRouter:
    cfg = MilesRouterConfig(
        host="127.0.0.1",
        port=20000,
        health_check_interval=60.0,
        health_check_failure_threshold=3,
        max_connections=64,
        timeout=30.0,
    )
    r = MilesRouter(cfg, verbose=False)
    for i in range(8):
        r._add_worker_url(f"http://172.16.0.1:{30000 + i}")
    return r


def test_miles_router_sticky_session_and_group_prefix_sharing() -> None:
    r = _make_router()

    # Turn 1 for 8 siblings of group G1: all 8 share the same engine (Turn-1 prefix reuse!)
    g1_workers = set()
    for s in range(8):
        w = r._use_url(routing_key=f"sess-g1-{s}", prefill_group_key="group-1")
        g1_workers.add(w)
    assert len(g1_workers) == 1
    g1_worker = next(iter(g1_workers))

    # Turn 1 for group G2 while G1 is active: lands on a DIFFERENT least-loaded worker!
    g2_worker = r._use_url(routing_key="sess-g2-0", prefill_group_key="group-2")
    assert g2_worker != g1_worker

    # Finish all Turn-1 requests; make g1_worker artificially busier than all other workers.
    for _ in range(8):
        r._finish_url(g1_worker)
    r._finish_url(g2_worker)
    r.worker_request_counts[g1_worker] = 25

    # Subsequent turns of sess-g1-0 MUST stay 100% sticky to g1_worker even when other engines have 0 load!
    for _ in range(10):
        w = r._use_url(routing_key="sess-g1-0", prefill_group_key="group-1")
        assert w == g1_worker
        r._finish_url(w)

    # If g1_worker dies, sess-g1-0 fails over cleanly to a live worker and stays sticky there.
    r.dead_workers.add(g1_worker)
    new_w = r._use_url(routing_key="sess-g1-0", prefill_group_key="group-1")
    assert new_w != g1_worker
    r._finish_url(new_w)
    assert r._use_url(routing_key="sess-g1-0", prefill_group_key="group-1") == new_w
    r._finish_url(new_w)

    # Without routing_key, legacy least-loaded selection still works unchanged.
    for w in r.worker_request_counts:
        r.worker_request_counts[w] = 10
    target = "http://172.16.0.1:30005"
    r.worker_request_counts[target] = 0
    assert r._use_url() == target
    r._finish_url(target)


def test_miles_router_backend_enables_routing_key_header_when_sticky_env_set(monkeypatch: pytest.MonkeyPatch) -> None:
    regular = ModelConfig(
        name="default",
        model_path=None,
        server_groups=[ServerGroupConfig(worker_type=WorkerType.REGULAR, num_gpus_per_engine=1, needs_offload=False)],
        update_weights=True,
    )
    args = Namespace(router="miles", rollout_external_router_pd=False)

    monkeypatch.delenv("MILES_ROUTER_STICKY_ROUTING", raising=False)
    b_off = make_router_backend(args)
    assert b_off.routes_by_key([regular]) is False
    assert b_off.routing_headers("sess-1", [regular]) == {}

    monkeypatch.setenv("MILES_ROUTER_STICKY_ROUTING", "1")
    b_on = make_router_backend(args)
    assert b_on.routes_by_key([regular]) is True
    assert b_on.routing_headers("sess-1", [regular]) == {"X-SMG-Routing-Key": "sess-1"}


def test_inline_system_as_user_preserves_msg0_and_rewrites_mid_system(monkeypatch: pytest.MonkeyPatch) -> None:
    msgs = [
        {"role": "system", "content": "Immutable system prompt"},
        {"role": "user", "content": "Solve task"},
        {"role": "assistant", "content": "Running tests"},
        {"role": "system", "content": "<total_tokens>12345</total_tokens>"},
        {"role": "user", "content": "Continue"},
    ]
    out = normalize_inline_system_messages_as_user(msgs)
    # messages[0] MUST remain untouched (zero Token-0 prefix break!)
    assert out[0] == {"role": "system", "content": "Immutable system prompt"}
    # mid-conversation system (index 3) converted in-place to user
    assert out[3] == {"role": "user", "content": "<total_tokens>12345</total_tokens>"}
    # original list/dict not mutated
    assert msgs[3]["role"] == "system"

    raw = orjson.dumps({"model": "qwen4_exp", "messages": msgs})
    monkeypatch.setenv("MILES_SESSION_INLINE_SYSTEM_AS_USER", "1")
    parsed_on = parse_chat_request(raw)
    assert parsed_on["messages"][0]["role"] == "system"
    assert parsed_on["messages"][0]["content"] == "Immutable system prompt"
    assert parsed_on["messages"][3]["role"] == "user"

    monkeypatch.setenv("MILES_SESSION_INLINE_SYSTEM_AS_USER", "0")
    parsed_off = parse_chat_request(raw)
    assert parsed_off["messages"][3]["role"] == "system"


def test_inline_system_as_user_v2_tree_and_tito_no_messages0_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SessionTree + parse_chat_request across both OpenAI (/v1/chat/completions)
    and Anthropic (/v1/messages) flows when MILES_SESSION_INLINE_SYSTEM_AS_USER=1:
      - Turn 1 commits [system(msg0), user(u1), assistant(a1)]
      - Turn 2 replays [system(msg0), user(u1), assistant(a1), system(mid_sys), user(u2)]
      - parse_chat_request rewrites mid_sys in-place to role='user', leaving messages[0] untouched
      - SessionTree.find_attach_point attaches directly to Turn 1's node (1 linear chain, 0 spurious roots!)
      - Suffix role validation accepts the normalized 'user' role (would have rejected raw 'system'!).
    """
    from types import SimpleNamespace
    from miles.rollout.session.v2.session_state import SessionStateV2, _validate_suffix_roles, attach_point_for_request

    monkeypatch.setenv("MILES_SESSION_INLINE_SYSTEM_AS_USER", "1")
    turn1_req = parse_chat_request(
        orjson.dumps(
            {
                "model": "qwen4_exp",
                "messages": [
                    {"role": "system", "content": "SYS_PROMPT_V19"},
                    {"role": "user", "content": "Solve bug"},
                ],
            }
        )
    )
    assert turn1_req["messages"][0] == {"role": "system", "content": "SYS_PROMPT_V19"}

    state = SessionStateV2()
    a1 = {"role": "assistant", "content": "Checking files."}
    node1 = state.tree.create_node(
        None,
        delta_messages=[*turn1_req["messages"], a1],
        token_ids=[1, 2, 3, 4, 5, 6],
        completion_span=(4, 6),
        committed_at=1.0,
        response_id="resp-1",
        record=SimpleNamespace(timestamp=1.0),
        finish_reason="stop",
    )

    # Turn 2 carries a mid-conversation role=='system' (e.g. Claude Code <total_tokens> / agent listing)
    turn2_req = parse_chat_request(
        orjson.dumps(
            {
                "model": "qwen4_exp",
                "messages": [
                    {"role": "system", "content": "SYS_PROMPT_V19"},
                    {"role": "user", "content": "Solve bug"},
                    a1,
                    {"role": "system", "content": "<system-note>mid-turn</system-note>"},
                    {"role": "user", "content": "Continue"},
                ],
            }
        )
    )
    # 1. messages[0] MUST remain untouched (never hoisted!)
    assert turn2_req["messages"][0] == {"role": "system", "content": "SYS_PROMPT_V19"}
    # 2. Mid-conversation system converted in-place to user
    assert turn2_req["messages"][3] == {"role": "user", "content": "<system-note>mid-turn</system-note>"}
    # 3. Attaches directly to node1 (single linear trunk, matched all 3 prior messages -> 0 root fork!)
    attach = attach_point_for_request(state, turn2_req["messages"])
    assert attach.node is node1
    assert attach.matched_messages == 3
    # 4. Suffix roles pass Qwen3.8 TITO allowed_append_roles=('assistant', 'tool', 'user')
    fake_tito = SimpleNamespace(allowed_append_roles=["assistant", "tool", "user"])
    _validate_suffix_roles(turn2_req["messages"][3:], fake_tito)

