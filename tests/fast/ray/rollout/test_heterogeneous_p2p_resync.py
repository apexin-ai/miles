from __future__ import annotations

import asyncio
from argparse import Namespace
from types import SimpleNamespace
from typing import Any

import pytest

from miles.ray.rollout.inference_controller import (
    InferenceController,
    _extract_canonical_snapshot_info,
    _is_canonical_snapshot_compatible,
)
from miles.utils.context_lock import ContextLock
from miles.utils.ft_utils.api_server.models import TriState


class _FakeApiClient:
    def __init__(
        self,
        *,
        server_info: dict[str, Any],
        weight_version: str | None = "7",
        export_result: dict[str, Any] | None = None,
        receive_canonical_result: dict[str, Any] | None = None,
        raw_p2p_ok: bool = True,
    ) -> None:
        self._server_info = server_info
        self._weight_version = weight_version
        self._export_result = export_result
        self._receive_canonical_result = receive_canonical_result
        self._raw_p2p_ok = raw_p2p_ok
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def get_server_info(self) -> dict[str, Any]:
        self.calls.append(("get_server_info", {}))
        return self._server_info

    async def get_weight_version(self) -> str | None:
        self.calls.append(("get_weight_version", {}))
        return self._weight_version

    async def pause_generation(self, mode: str = "retract") -> dict[str, Any]:
        self.calls.append(("pause_generation", {"mode": mode}))
        return {"success": True}

    async def continue_generation(self) -> dict[str, Any]:
        self.calls.append(("continue_generation", {}))
        return {"success": True}

    async def init_weights_send_group_for_remote_instance(self, **kwargs) -> dict[str, Any]:
        self.calls.append(("init_weights_send_group_for_remote_instance", kwargs))
        return {"success": self._raw_p2p_ok, "message": "ok" if self._raw_p2p_ok else "init failed"}

    async def send_weights_to_remote_instance(self, **kwargs) -> dict[str, Any]:
        self.calls.append(("send_weights_to_remote_instance", kwargs))
        return {"success": self._raw_p2p_ok, "message": "ok" if self._raw_p2p_ok else "send failed"}

    async def receive_weights_from_remote_instance(self, **kwargs) -> dict[str, Any]:
        self.calls.append(("receive_weights_from_remote_instance", kwargs))
        return {"success": self._raw_p2p_ok, "message": "ok" if self._raw_p2p_ok else "recv failed"}

    async def start_canonical_weights_export(self, **kwargs) -> dict[str, Any]:
        self.calls.append(("start_canonical_weights_export", kwargs))
        if self._export_result is not None:
            return self._export_result
        return {
            "success": True,
            "message": "ready",
            "port": 41234,
            "token": "tok-abc-123",
            "weight_version": self._weight_version,
            "selector": kwargs.get("selector", "target"),
            "num_tensors": 128,
            "total_bytes": 4096,
        }

    async def receive_canonical_weights_from_remote_instance(self, **kwargs) -> dict[str, Any]:
        self.calls.append(("receive_canonical_weights_from_remote_instance", kwargs))
        if self._receive_canonical_result is not None:
            return self._receive_canonical_result
        return {
            "success": True,
            "message": "loaded",
            "num_tensors": 128,
            "total_bytes": 4096,
            "weight_version": kwargs.get("expected_weight_version"),
        }

    async def flush_cache(self) -> dict[str, Any]:
        self.calls.append(("flush_cache", {}))
        return {"success": True}

    async def update_weight_version(self, weight_version: str, abort_all_requests: bool = False) -> dict[str, Any]:
        self.calls.append(("update_weight_version", {"weight_version": weight_version}))
        self._weight_version = weight_version
        return {"success": True}


class _FakeCell:
    def __init__(
        self,
        *,
        cell_id: str,
        server_url: str,
        api_client: _FakeApiClient,
        is_serving: bool,
        is_pending_weights: bool,
        healthy: TriState = TriState.TRUE,
        workers_hash: str = "hash-v1",
    ) -> None:
        self.meta = SimpleNamespace(cell_id=cell_id, workers_hash=workers_hash)
        self.server_url = server_url
        self.api_client = api_client
        self.is_serving = is_serving
        self.is_pending_weights = is_pending_weights
        self.is_errored = False
        self._healthy = healthy
        self.marked_ready = 0

    def cell_status(self) -> Any:
        return SimpleNamespace(conditions=[SimpleNamespace(type="Healthy", status=self._healthy)])

    async def mark_weights_ready(self) -> None:
        self.marked_ready += 1
        self.is_pending_weights = False
        self.is_serving = True


def _make_controller(cells: list[_FakeCell], *, enable_mtp_training: bool = False) -> InferenceController:
    ctrl = object.__new__(InferenceController)
    ctrl.context_lock = ContextLock("test-inference-controller")
    ctrl._p2p_sync_counter = 0
    ctrl.args = Namespace(enable_mtp_training=enable_mtp_training)
    server = SimpleNamespace(
        update_weights=True,
        normal_server_cells={c.meta.cell_id: c for c in cells},
    )
    ctrl.servers = {"default": server}
    return ctrl


def _server_info(
    *,
    moe_runner_backend: str,
    disaggregation_mode: str = "prefill",
    tp_size: int = 8,
    ep_size: int = 8,
    speculative_algorithm: str | None = "DSPARK",
    canonical_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    internal_state: dict[str, Any] = {}
    if canonical_snapshot is not None:
        internal_state["canonical_weight_snapshot"] = canonical_snapshot
    return {
        "tp_size": tp_size,
        "pp_size": 1,
        "ep_size": ep_size,
        "enable_dp_attention": True,
        "moe_runner_backend": moe_runner_backend,
        "speculative_algorithm": speculative_algorithm,
        "disaggregation_mode": disaggregation_mode,
        "nnodes": 1,
        "internal_states": [internal_state],
    }


def test_canonical_snapshot_helpers():
    info = _server_info(
        moe_runner_backend="flashinfer_trtllm_routed",
        canonical_snapshot={
            "enabled": True,
            "available": True,
            "weight_version": "7",
            "selector": "target",
            "num_tensors": 50,
            "total_bytes": 1024,
        },
    )
    snap = _extract_canonical_snapshot_info(info)
    assert snap is not None
    assert _is_canonical_snapshot_compatible(snap, selector="target", weight_version="7") is True
    assert _is_canonical_snapshot_compatible(snap, selector="all", weight_version="7") is False
    assert _is_canonical_snapshot_compatible(snap, selector="target", weight_version="8") is False

    snap_all = dict(snap, selector="all")
    assert _is_canonical_snapshot_compatible(snap_all, selector="target", weight_version="7") is True
    assert _is_canonical_snapshot_compatible(snap_all, selector="all", weight_version="7") is True


def test_homogeneous_fast_path_preferred_over_heterogeneous():
    dst_api = _FakeApiClient(
        server_info=_server_info(moe_runner_backend="deep_gemm", disaggregation_mode="prefill"),
        weight_version="default",
    )
    homo_seed_api = _FakeApiClient(
        server_info=_server_info(moe_runner_backend="deep_gemm", disaggregation_mode="decode"),
        weight_version="7",
    )
    hetero_seed_api = _FakeApiClient(
        server_info=_server_info(
            moe_runner_backend="flashinfer_trtllm_routed",
            disaggregation_mode="prefill",
            canonical_snapshot={
                "enabled": True,
                "available": True,
                "weight_version": "7",
                "selector": "target",
                "num_tensors": 100,
                "total_bytes": 2048,
            },
        ),
        weight_version="7",
    )

    dst = _FakeCell(
        cell_id="external-inference-engine-0-00000",
        server_url="http://172.16.0.95:30000",
        api_client=dst_api,
        is_serving=False,
        is_pending_weights=True,
    )
    homo_seed = _FakeCell(
        cell_id="external-inference-engine-1-00000",
        server_url="http://172.16.0.96:30000",
        api_client=homo_seed_api,
        is_serving=True,
        is_pending_weights=False,
    )
    hetero_seed = _FakeCell(
        cell_id="external-inference-engine-2-00000",
        server_url="http://172.16.0.107:30000",
        api_client=hetero_seed_api,
        is_serving=True,
        is_pending_weights=False,
    )

    ctrl = _make_controller([dst, homo_seed, hetero_seed])
    res = asyncio.run(ctrl.sync_pending_cells_from_peer())

    assert dst.meta.cell_id in res["synced"]
    entry = res["synced"][dst.meta.cell_id]
    assert entry["mode"] == "homogeneous_raw_nccl"
    assert entry["seed_cell_id"] == homo_seed.meta.cell_id
    assert entry["weight_version"] == "7"
    assert dst.marked_ready == 1

    homo_ops = [op for op, _ in homo_seed_api.calls]
    assert "pause_generation" in homo_ops
    assert "send_weights_to_remote_instance" in homo_ops
    assert "continue_generation" in homo_ops
    # Heterogeneous canonical export must NOT be invoked when homogeneous fast-path succeeds
    assert all(op != "start_canonical_weights_export" for op, _ in hetero_seed_api.calls)


def test_heterogeneous_canonical_fallback_5n_production_layout():
    # Production 5N scenario: P1 (dbg-0, deep_gemm) hot-restarts; D1 (dbg-3) and P2 (dbg-4)
    # are serving with flashinfer_trtllm_routed + canonical Host-RAM snapshots.
    snap = {
        "enabled": True,
        "available": True,
        "weight_version": "7",
        "selector": "target",
        "num_tensors": 128,
        "total_bytes": 4096,
    }
    p1_api = _FakeApiClient(
        server_info=_server_info(moe_runner_backend="deep_gemm", disaggregation_mode="prefill"),
        weight_version="default",
    )
    d1_api = _FakeApiClient(
        server_info=_server_info(
            moe_runner_backend="flashinfer_trtllm_routed",
            disaggregation_mode="decode",
            canonical_snapshot=snap,
        ),
        weight_version="7",
    )
    p2_api = _FakeApiClient(
        server_info=_server_info(
            moe_runner_backend="flashinfer_trtllm_routed",
            disaggregation_mode="prefill",
            canonical_snapshot=snap,
        ),
        weight_version="7",
    )

    p1 = _FakeCell(
        cell_id="external-inference-engine-0-00000",
        server_url="http://172.16.0.95:30000",
        api_client=p1_api,
        is_serving=False,
        is_pending_weights=True,
    )
    d1 = _FakeCell(
        cell_id="external-inference-engine-1-00000",
        server_url="http://172.16.0.108:30000",
        api_client=d1_api,
        is_serving=True,
        is_pending_weights=False,
    )
    p2 = _FakeCell(
        cell_id="external-inference-engine-2-00000",
        server_url="http://172.16.0.107:30000",
        api_client=p2_api,
        is_serving=True,
        is_pending_weights=False,
    )

    ctrl = _make_controller([p1, d1, p2], enable_mtp_training=False)
    res = asyncio.run(ctrl.sync_pending_cells_from_peer())

    assert res["failed"] == {}
    assert res["skipped"] == {}
    assert p1.meta.cell_id in res["synced"]
    entry = res["synced"][p1.meta.cell_id]
    assert entry["mode"] == "heterogeneous_canonical_snapshot"
    # Same disaggregation_mode (prefill P2) preferred over decode D1
    assert entry["seed_cell_id"] == p2.meta.cell_id
    assert entry["weight_version"] == "7"
    assert entry["selector"] == "target"
    assert entry["num_tensors"] == 128
    assert p1.marked_ready == 1

    # ZERO pause_generation on seed P2!
    p2_ops = [op for op, _ in p2_api.calls]
    assert "pause_generation" not in p2_ops
    assert "continue_generation" not in p2_ops
    assert "start_canonical_weights_export" in p2_ops

    # Dst P1 received canonical stream, flushed cache, updated version
    p1_ops = [op for op, _ in p1_api.calls]
    assert p1_ops.index("receive_canonical_weights_from_remote_instance") < p1_ops.index("flush_cache")
    assert p1_ops.index("flush_cache") < p1_ops.index("update_weight_version")
    recv_kwargs = dict(p1_api.calls)[("receive_canonical_weights_from_remote_instance")]
    assert recv_kwargs["seed_host"] == "172.16.0.107"
    assert recv_kwargs["seed_port"] == 41234
    assert recv_kwargs["token"] == "tok-abc-123"
    assert recv_kwargs["selector"] == "target"
    assert recv_kwargs["expected_weight_version"] == "7"


@pytest.mark.parametrize(
    "snap,enable_mtp,seed_ver,expect_synced",
    [
        # No snapshot available (e.g. disk v0 before Actor update) -> skip
        ({"enabled": True, "available": False, "weight_version": None, "selector": None, "num_tensors": 0}, False, "0", False),
        # Stale snapshot version != live seed version -> skip
        ({"enabled": True, "available": True, "weight_version": "6", "selector": "target", "num_tensors": 10}, False, "7", False),
        # Selector mismatch (dst wants "all", seed only captured "target") -> skip
        ({"enabled": True, "available": True, "weight_version": "7", "selector": "target", "num_tensors": 10}, True, "7", False),
        # Seed captured "all", dst wants "target" -> compatible!
        ({"enabled": True, "available": True, "weight_version": "7", "selector": "all", "num_tensors": 10}, False, "7", True),
    ],
)
def test_heterogeneous_snapshot_compatibility_guards(snap, enable_mtp, seed_ver, expect_synced):
    dst = _FakeCell(
        cell_id="dst-0",
        server_url="http://172.16.0.95:30000",
        api_client=_FakeApiClient(server_info=_server_info(moe_runner_backend="deep_gemm")),
        is_serving=False,
        is_pending_weights=True,
    )
    seed = _FakeCell(
        cell_id="seed-0",
        server_url="http://172.16.0.108:30000",
        api_client=_FakeApiClient(
            server_info=_server_info(
                moe_runner_backend="flashinfer_trtllm_routed",
                canonical_snapshot=snap,
            ),
            weight_version=seed_ver,
        ),
        is_serving=True,
        is_pending_weights=False,
    )

    ctrl = _make_controller([dst, seed], enable_mtp_training=enable_mtp)
    res = asyncio.run(ctrl.sync_pending_cells_from_peer())

    if expect_synced:
        assert "dst-0" in res["synced"]
        assert dst.marked_ready == 1
    else:
        assert "dst-0" in res["skipped"]
        assert dst.marked_ready == 0
        assert dst.is_pending_weights is True


def test_heterogeneous_transfer_failure_leaves_dst_pending():
    snap = {
        "enabled": True,
        "available": True,
        "weight_version": "7",
        "selector": "target",
        "num_tensors": 128,
        "total_bytes": 4096,
    }
    dst = _FakeCell(
        cell_id="dst-0",
        server_url="http://172.16.0.95:30000",
        api_client=_FakeApiClient(
            server_info=_server_info(moe_runner_backend="deep_gemm"),
            receive_canonical_result={"success": False, "message": "manifest mismatch"},
        ),
        is_serving=False,
        is_pending_weights=True,
    )
    seed = _FakeCell(
        cell_id="seed-0",
        server_url="http://172.16.0.108:30000",
        api_client=_FakeApiClient(
            server_info=_server_info(
                moe_runner_backend="flashinfer_trtllm_routed",
                canonical_snapshot=snap,
            ),
            weight_version="7",
        ),
        is_serving=True,
        is_pending_weights=False,
    )

    ctrl = _make_controller([dst, seed])
    res = asyncio.run(ctrl.sync_pending_cells_from_peer())

    assert "dst-0" in res["failed"]
    assert "manifest mismatch" in res["failed"]["dst-0"]
    assert dst.marked_ready == 0
    assert dst.is_pending_weights is True


def test_end_to_end_controller_to_sglang_canonical_tcp_heterogeneous_repack():
    """Full-stack integration: Miles InferenceController -> SGLang seed TCP export ->
    SGLang dst canonical receive + heterogeneous repack -> bit-exact parity check."""
    import torch
    from sglang.srt.model_executor.model_runner_components.canonical_weight_snapshot import (
        CanonicalWeightSnapshotStore,
        receive_canonical_snapshot_and_load,
        start_canonical_snapshot_tcp_export,
    )

    g = torch.Generator(device="cpu").manual_seed(2027)
    canonical = {
        "layers.0.attn.wq_a.weight": torch.randint(0, 255, (16, 32), dtype=torch.uint8, generator=g).view(
            torch.float8_e4m3fn
        ),
        "layers.0.attn.wkv.weight": torch.randint(0, 255, (16, 32), dtype=torch.uint8, generator=g).view(
            torch.float8_e4m3fn
        ),
        "layers.0.mlp.experts.0.w1.weight": torch.randint(0, 255, (32, 32), dtype=torch.uint8, generator=g).view(
            torch.float8_e4m3fn
        ),
        "layers.0.mlp.experts.0.w1.weight_scale_inv": torch.randint(
            100, 140, (2, 2), dtype=torch.uint8, generator=g
        ).view(torch.float8_e8m0fnu),
    }

    # Seed (flashinfer_trtllm_routed) captured canonical snapshot during Actor weight update
    seed_store = CanonicalWeightSnapshotStore(enabled=True, is_owner=True, bucket_bytes=2048)
    seed_store.begin_capture(selector="target")
    seed_store.record_bucket(list(canonical.items()))
    assert seed_store.commit_capture(weight_version="15")

    dst_loaded: dict[str, torch.Tensor] = {}
    export_handles = []

    class _LiveSeedApi(_FakeApiClient):
        async def start_canonical_weights_export(self, **kwargs):
            self.calls.append(("start_canonical_weights_export", kwargs))
            ok, msg, handle = start_canonical_snapshot_tcp_export(
                seed_store,
                bind_address="127.0.0.1",
                port=0,
                selector=kwargs.get("selector", "target"),
                expected_weight_version=kwargs.get("expected_weight_version"),
            )
            assert ok and handle is not None, msg
            export_handles.append(handle)
            return {
                "success": True,
                "message": msg,
                "port": handle.port,
                "token": handle.token,
                "weight_version": handle.snapshot.weight_version,
                "selector": handle.snapshot.selector,
                "num_tensors": handle.snapshot.num_tensors,
                "total_bytes": handle.snapshot.total_bytes,
            }

    class _LiveDstApi(_FakeApiClient):
        async def receive_canonical_weights_from_remote_instance(self, **kwargs):
            self.calls.append(("receive_canonical_weights_from_remote_instance", kwargs))

            def _load(named):
                for n, t in named:
                    dst_loaded[n] = t.clone()
                return True, "ok"

            ok, msg, n_tensors, n_bytes, ver = receive_canonical_snapshot_and_load(
                seed_host=kwargs["seed_host"],
                seed_port=kwargs["seed_port"],
                token=kwargs["token"],
                selector=kwargs["selector"],
                expected_weight_version=kwargs.get("expected_weight_version"),
                device=torch.device("cpu"),
                tp_rank=0,
                tp_size=1,
                broadcast_object_fn=lambda x: x,
                broadcast_tensor_fn=lambda t: t,
                all_gather_object_fn=lambda x: [x],
                load_bucket_fn=_load,
            )
            return {
                "success": ok,
                "message": msg,
                "num_tensors": n_tensors,
                "total_bytes": n_bytes,
                "weight_version": ver,
            }

    seed_api = _LiveSeedApi(
        server_info=_server_info(
            moe_runner_backend="flashinfer_trtllm_routed",
            disaggregation_mode="prefill",
            canonical_snapshot=seed_store.get_status(),
        ),
        weight_version="15",
    )
    dst_api = _LiveDstApi(
        server_info=_server_info(
            moe_runner_backend="deep_gemm",
            disaggregation_mode="prefill",
        ),
        weight_version="default",
    )

    seed = _FakeCell(
        cell_id="p2-seed",
        server_url="http://127.0.0.1:30000",
        api_client=seed_api,
        is_serving=True,
        is_pending_weights=False,
    )
    dst = _FakeCell(
        cell_id="p1-dst",
        server_url="http://127.0.0.1:30001",
        api_client=dst_api,
        is_serving=False,
        is_pending_weights=True,
    )

    ctrl = _make_controller([dst, seed])
    res = asyncio.run(ctrl.sync_pending_cells_from_peer())

    for h in export_handles:
        h.thread.join(timeout=5.0)

    assert res["failed"] == {}
    assert "p1-dst" in res["synced"]
    assert res["synced"]["p1-dst"]["mode"] == "heterogeneous_canonical_snapshot"
    assert res["synced"]["p1-dst"]["weight_version"] == "15"
    assert dst.marked_ready == 1
    assert set(dst_loaded.keys()) == set(canonical.keys())
    for name, orig in canonical.items():
        assert torch.equal(
            dst_loaded[name].reshape(-1).view(torch.uint8),
            orig.reshape(-1).view(torch.uint8),
        )
    assert seed_store._active_readers == 0


def test_p2p_exponential_failure_backoff_prevents_pause_spam_and_resets(monkeypatch):
    """Per-(dst_id, seed_id) backoff (60s -> 120s -> 300s) prevents repeated
    pause_generation calls on live seed every 10s, fails over to alternate seeds,
    and resets immediately on dst restart (workers_hash) or seed weight_version change."""
    from miles.ray.rollout import inference_controller as ic_mod

    fake_now = [1000.0]
    monkeypatch.setattr(ic_mod.time, "monotonic", lambda: fake_now[0])

    dst_api = _FakeApiClient(
        server_info=_server_info(moe_runner_backend="flashinfer_trtllm_routed", disaggregation_mode="prefill"),
        weight_version="default",
        raw_p2p_ok=False,
    )
    seed_api = _FakeApiClient(
        server_info=_server_info(moe_runner_backend="flashinfer_trtllm_routed", disaggregation_mode="decode"),
        weight_version="7",
        raw_p2p_ok=False,
    )
    dst = _FakeCell(
        cell_id="p2-dst",
        server_url="http://172.16.0.107:30000",
        api_client=dst_api,
        is_serving=False,
        is_pending_weights=True,
        workers_hash="p2-boot-1",
    )
    seed = _FakeCell(
        cell_id="d1-seed",
        server_url="http://172.16.0.108:30000",
        api_client=seed_api,
        is_serving=True,
        is_pending_weights=False,
    )
    ctrl = _make_controller([dst, seed])

    def _pause_count() -> int:
        return sum(1 for op, _ in seed_api.calls if op == "pause_generation")

    # Failure #1 at t=1000 -> enters 60s backoff (next retry at t=1060)
    r1 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r1["failed"]
    assert _pause_count() == 1

    # Retries at t=1010, 1020, 1059 -> skipped in backoff, ZERO additional pause_generation!
    for t in (1010.0, 1020.0, 1059.0):
        fake_now[0] = t
        r = asyncio.run(ctrl.sync_pending_cells_from_peer())
        assert "p2-dst" in r["skipped"]
        assert "backoff" in r["skipped"]["p2-dst"]
        assert _pause_count() == 1

    # Failure #2 at t=1060 -> enters 120s backoff (next retry at t=1180)
    fake_now[0] = 1060.0
    r2 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r2["failed"]
    assert _pause_count() == 2

    fake_now[0] = 1179.0
    r_mid = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r_mid["skipped"]
    assert _pause_count() == 2

    # Failure #3 at t=1180 -> enters 300s backoff (next retry at t=1480)
    fake_now[0] = 1180.0
    r3 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r3["failed"]
    assert _pause_count() == 3

    fake_now[0] = 1400.0
    assert "p2-dst" in asyncio.run(ctrl.sync_pending_cells_from_peer())["skipped"]
    assert _pause_count() == 3

    # Reset condition 1: dst hot-restarts (new workers_hash) -> immediately retries at t=1405!
    fake_now[0] = 1405.0
    dst.meta.workers_hash = "p2-boot-2"
    r4 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r4["failed"]
    assert _pause_count() == 4  # back to 60s backoff (next at 1465)

    # Reset condition 2: seed weight_version advances ("7" -> "8") -> immediately retries at t=1410!
    fake_now[0] = 1410.0
    seed_api._weight_version = "8"
    seed_api._raw_p2p_ok = True
    dst_api._raw_p2p_ok = True
    r5 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p2-dst" in r5["synced"]
    assert r5["synced"]["p2-dst"]["weight_version"] == "8"
    assert dst.marked_ready == 1
    assert _pause_count() == 5
    # Backoff entry cleared on success
    assert all(k[0] != "p2-dst" for k in ctrl._p2p_failure_backoff)


def test_p2p_backoff_fails_over_to_alternate_seed(monkeypatch):
    """When primary seed enters backoff, the next retry immediately tries an alternate seed."""
    from miles.ray.rollout import inference_controller as ic_mod

    fake_now = [2000.0]
    monkeypatch.setattr(ic_mod.time, "monotonic", lambda: fake_now[0])

    snap = {
        "enabled": True,
        "available": True,
        "weight_version": "7",
        "selector": "target",
        "num_tensors": 100,
        "total_bytes": 2048,
    }
    dst = _FakeCell(
        cell_id="p1-dst",
        server_url="http://172.16.0.95:30000",
        api_client=_FakeApiClient(server_info=_server_info(moe_runner_backend="deep_gemm", disaggregation_mode="prefill")),
        is_serving=False,
        is_pending_weights=True,
    )
    seed_a = _FakeCell(
        cell_id="p2-seed-a",
        server_url="http://172.16.0.107:30000",
        api_client=_FakeApiClient(
            server_info=_server_info(
                moe_runner_backend="flashinfer_trtllm_routed",
                disaggregation_mode="prefill",
                canonical_snapshot=snap,
            ),
            weight_version="7",
            export_result={"success": False, "message": "bind error"},
        ),
        is_serving=True,
        is_pending_weights=False,
    )
    seed_b = _FakeCell(
        cell_id="d1-seed-b",
        server_url="http://172.16.0.108:30000",
        api_client=_FakeApiClient(
            server_info=_server_info(
                moe_runner_backend="flashinfer_trtllm_routed",
                disaggregation_mode="decode",
                canonical_snapshot=snap,
            ),
            weight_version="7",
        ),
        is_serving=True,
        is_pending_weights=False,
    )
    ctrl = _make_controller([dst, seed_a, seed_b])

    # Attempt 1 picks same-mode p2-seed-a and fails -> p2-seed-a enters 60s backoff
    r1 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p1-dst" in r1["failed"]
    assert ("p1-dst", "p2-seed-a") in ctrl._p2p_failure_backoff

    # Attempt 2 at t=2010 skips backed-off p2-seed-a and immediately succeeds via d1-seed-b!
    fake_now[0] = 2010.0
    r2 = asyncio.run(ctrl.sync_pending_cells_from_peer())
    assert "p1-dst" in r2["synced"]
    assert r2["synced"]["p1-dst"]["seed_cell_id"] == "d1-seed-b"
    assert dst.marked_ready == 1



