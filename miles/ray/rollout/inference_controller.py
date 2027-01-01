import asyncio
import logging
import os
import time
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.weight_update.session import weight_update_selector
from miles.dashboard import hooks as dashboard_hooks
from miles.ray.rollout.eval_fleet import EvalFleetInfo, EvalFleetPin, InferenceControllerEvalFleet
from miles.ray.rollout.rollout_server import RolloutServer, create_rollout_servers
from miles.ray.rollout.router_manager import resolve_router_addrs
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.utils import async_utils
from miles.utils.args.component_rollout import InferenceRuntimeImmutState
from miles.utils.audit_utils.checksum_utils import ChecksumCollectionFailure
from miles.utils.audit_utils.process_identity import SimpleProcessIdentity
from miles.utils.context_lock import (
    ContextLock,
    acquires_lock,
    enforce_lock_discipline,
    lock_exempt,
    releases_lock,
    requires_lock,
    with_lock,
)
from miles.utils.ft_utils.api_server.models import CellStatus, TriState
from miles.utils.init_once import InitOnce, init_once
from miles.utils.logging_utils import configure_logger
from miles.utils.misc import SimpleTicker, partition
from miles.utils.retry_utils import retry
from miles.utils.workers.registration.hub import RegistrationHub
from miles.utils.workers.registration.models import RegistrationSnapshot
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, StopWatchFn
from miles.utils.workers.worker_provider.utils import apply_cell_observation

logger = logging.getLogger(__name__)

TICK_INTERVAL_SECONDS = 5.0
CELL_TICK_TIMEOUT_SECONDS = 120.0
CELLS_READY_POLL_INTERVAL_SECONDS = 2.0
CELLS_READY_TIMEOUT_SECONDS = 3600.0
DEFAULT_P2P_WEIGHT_SYNC_PORT_BASE = 29700
_P2P_WEIGHT_SYNC_PORT_WINDOW = 2000
_P2P_FAILURE_BACKOFF_SECONDS: tuple[float, ...] = (60.0, 120.0, 300.0)


def _extract_p2p_layout(server_info: dict[str, Any]) -> tuple[Any, ...] | None:
    tp_size = server_info.get("tp_size")
    if not isinstance(tp_size, int) or tp_size <= 0:
        return None
    pp_size = server_info.get("pp_size")
    pp_size = 1 if pp_size is None else int(pp_size)
    ep_size = server_info.get("ep_size")
    ep_size = 1 if ep_size is None else int(ep_size)
    enable_dp_attention = bool(server_info.get("enable_dp_attention", False))
    moe_runner_backend = server_info.get("moe_runner_backend")
    speculative_algorithm = server_info.get("speculative_algorithm")
    return (
        tp_size,
        pp_size,
        ep_size,
        enable_dp_attention,
        moe_runner_backend,
        speculative_algorithm,
    )


def _normalize_disaggregation_mode(server_info: dict[str, Any]) -> str:
    mode = server_info.get("disaggregation_mode")
    if mode is None or mode == "null":
        return "null"
    return str(mode)


def _is_cell_healthy_for_p2p_seed(cell: ServerCell) -> bool:
    if not cell.is_serving:
        return False
    status = cell.cell_status()
    conds = {c.type: c.status for c in status.conditions}
    return conds.get("Healthy") != TriState.FALSE


def _extract_canonical_snapshot_info(server_info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(server_info, dict):
        return None
    direct = server_info.get("canonical_weight_snapshot")
    if isinstance(direct, dict):
        return direct
    internal_states = server_info.get("internal_states")
    if isinstance(internal_states, list) and internal_states:
        first = internal_states[0]
        if isinstance(first, dict) and isinstance(first.get("canonical_weight_snapshot"), dict):
            return first["canonical_weight_snapshot"]
    return None


def _is_canonical_snapshot_compatible(
    snap_info: dict[str, Any] | None,
    *,
    selector: str,
    weight_version: str,
) -> bool:
    if not isinstance(snap_info, dict):
        return False
    if not snap_info.get("available"):
        return False
    if int(snap_info.get("num_tensors") or 0) <= 0:
        return False
    snap_ver = snap_info.get("weight_version")
    if snap_ver is None or str(snap_ver) != str(weight_version):
        return False
    snap_selector = snap_info.get("selector")
    if snap_selector == "all":
        return True
    return snap_selector == selector


def _check_p2p_pair_results(step_name: str, results: Sequence[Any]) -> str | None:
    errors: list[str] = []
    for label, res in zip(("seed", "dst"), results, strict=True):
        if isinstance(res, BaseException):
            errors.append(f"{label} raised {res!r}")
        elif isinstance(res, dict) and res.get("success") is False:
            errors.append(f"{label} failed: {res.get('message')}")
    if errors:
        return f"{step_name}: {'; '.join(errors)}"
    return None


@enforce_lock_discipline
class InferenceController:
    @lock_exempt
    def __init__(
        self,
        args,
        *,
        engine_provider: BaseWorkerProvider,
        router_providers: Sequence[BaseWorkerProvider],
    ) -> None:
        self._init_once = InitOnce(type(self).__name__)
        self.args = args
        self._engine_provider = engine_provider
        self._router_providers = router_providers
        self.context_lock = ContextLock("InferenceController")
        self.servers: dict[str, RolloutServer] = {}
        self._eval_fleet: InferenceControllerEvalFleet | None = None
        self._watcher_disposers: list[StopWatchFn] = []
        self._ticker: SimpleTicker | None = None
        self._p2p_sync_counter: int = 0
        self._p2p_failure_backoff: dict[tuple[str, str], dict[str, Any]] = {}

    @lock_exempt
    @init_once
    async def init(self) -> None:
        configure_logger(self.args, source=SimpleProcessIdentity(component="inference_controller"))

        if not self.args.starts_inference_engines:
            return

        await self._engine_provider.init()
        router_addrs = await resolve_router_addrs(self.args, router_providers=self._router_providers)
        self.servers = await create_rollout_servers(
            self.args,
            context_lock=self.context_lock,
            engine_provider=self._engine_provider,
            router_addrs=router_addrs,
        )
        if "eval" in self.servers:
            self._eval_fleet = InferenceControllerEvalFleet(self.args, srv=self.servers["eval"])

        self._watcher_disposers.append(await self._engine_provider.watch_cells(self._reconcile))
        self._ticker = SimpleTicker(self._tick_cells, interval_seconds=TICK_INTERVAL_SECONDS)

        dashboard_hooks.register_router(self.args)

        await self.wait_expected_num_cells()

    # -------------------------- take over -----------------------------

    @lock_exempt
    async def is_initialized(self) -> bool:
        return self._init_once.is_initialized()

    @lock_exempt
    async def wait_expected_num_cells(self, timeout: float = CELLS_READY_TIMEOUT_SECONDS) -> None:
        await asyncio.gather(*[srv.wait_init_expected_num_cells(timeout=timeout) for srv in self.servers.values()])

    @with_lock
    async def abort_all(self) -> None:
        await async_utils.gather_and_raise_first([srv.abort_all() for srv in self.servers.values()])

    # -------------------------- registration -----------------------------

    @lock_exempt
    async def registration_ingest(self, *, snapshot: RegistrationSnapshot) -> None:
        assert self.servers, (
            f"this inference controller is not ready: reporter {snapshot.reporter_id} announced its cells before "
            f"the orchestration script built this controller's servers, so it does not know yet which models this "
            f"run serves; the reporter announces them again, and they are taken in once the controller is up"
        )
        assert isinstance(provider := self._engine_provider, RegistrationHub), (
            f"run {self.args.run_uuid} deploys its own engines and takes no registration "
            f"(reporter {snapshot.reporter_id})"
        )
        for cell in snapshot.cells:
            assert (
                model_id := cell.info.meta.get("model_id")
            ) in self.servers, (
                f"cell {cell.info.cell_id} serves model {model_id!r}, this run serves {sorted(self.servers)}"
            )
        await provider.ingest(snapshot)

    # -------------------------- rollout lifecycle hooks -----------------------------

    @with_lock
    async def prepare_rollout(self, rollout_id: int, model_id: str | None = None) -> None:
        await self._health_monitoring_resume(model_id)
        await dashboard_hooks.register_engines(self.servers, provider=self._engine_provider)

    @with_lock
    async def prepare_eval(self, model_id: str | None = None) -> None:
        await self._health_monitoring_resume(model_id)

    @with_lock
    async def dispose(self) -> None:
        if (ticker := self._ticker) is not None:
            self._ticker = None
            await ticker.dispose()

        for disposer in self._watcher_disposers:
            await disposer()
        self._watcher_disposers = []

        for srv in self.servers.values():
            await srv.dispose()

    # -------------------------- offload/onload -----------------------------

    # TODO may parallelly execute offload/onload across services
    @with_lock
    async def offload(self, tags: list[str] | None = None) -> None:
        await self._offload(tags=tags)

    @with_lock
    async def onload(self, tags: list[str] | None = None) -> None:
        await self._onload(tags=tags)

    @with_lock
    async def onload_weights(self) -> None:
        if "weight" not in self.args.offload_rollout_level:
            return
        await self._onload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    @with_lock
    async def onload_kv(self) -> None:
        await self._onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH])

    @with_lock
    async def offload_kv(self) -> None:
        tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
        if "kv_cache" in self.args.offload_rollout_level:
            tags.append(GPU_MEMORY_TYPE_KV_CACHE)
        await self._offload(tags=tags)

    @with_lock
    async def offload_weights(self) -> None:
        if "weight" not in self.args.offload_rollout_level:
            return
        await self._offload(tags=[GPU_MEMORY_TYPE_WEIGHTS])

    @requires_lock
    async def _offload(self, tags: list[str] | None):
        await self._health_monitoring_pause(None)
        for srv in self.servers.values():
            await srv.offload(tags=tags)

    @requires_lock
    async def _onload(self, tags: list[str] | None):
        for srv in self.servers.values():
            await srv.onload(tags)

    # -------------------------- generation pause -----------------------------

    @with_lock
    async def pause_generation(self, mode: str) -> None:
        await asyncio.gather(*[srv.pause_generation(mode=mode) for srv in self.servers.values()])

    @with_lock
    async def continue_generation(self) -> None:
        await asyncio.gather(*[srv.continue_generation() for srv in self.servers.values()])

    @with_lock
    async def flush_cache(self) -> None:
        await asyncio.gather(*[srv.flush_cache() for srv in self.servers.values()])

    # -------------------------- engine management -----------------------------

    @acquires_lock
    async def start_update_weights(
        self, model_id: str | None = None, receiver_pool: str = "rollout"
    ) -> "UpdatableEngines":
        """Return engines eligible for weight updates."""
        if receiver_pool not in {"rollout", "eval"}:
            raise ValueError(f"Unknown receiver pool: {receiver_pool!r}")
        if receiver_pool == "eval":
            if self._eval_fleet is None:
                raise ValueError("This run has no dedicated eval pool")
            if model_id is not None:
                raise ValueError("Dedicated eval synchronization does not select a training model")
            model_id = "eval"
        await self._health_monitoring_pause(model_id)
        await self._ensure_cells_ready(model_id=model_id)

        srv = self._get_updatable_server(model_id=model_id, receiver_pool=receiver_pool)
        if not srv:
            return UpdatableEngines(
                rollout_engines=[],
                engine_gpu_counts=[],
                engine_gpu_offsets=[],
                engine_cell_ids=[],
                snapshot_cell_id_to_hashes={},
                receiver_pool=receiver_pool,
            )

        return UpdatableEngines(
            rollout_engines=srv.api_clients,
            engine_gpu_counts=srv.engine_gpu_counts,
            engine_gpu_offsets=srv.engine_gpu_offsets,
            engine_cell_ids=srv.engine_cell_ids,
            snapshot_cell_id_to_hashes={
                cell_id: cell.meta.workers_hash for cell_id, cell in srv.normal_server_cells.items()
            },
            receiver_pool=receiver_pool,
        )

    @lock_exempt
    async def abort_update_weights(self) -> None:
        self.context_lock.release_if_detached()

    @releases_lock
    async def end_update_weights(
        self,
        snapshot_cell_id_to_hashes: dict[str, str],
        failed_cell_ids: Sequence[str],
        checksum_model_id: str | None = None,
        collect_checksums: bool = False,
    ) -> list[tuple[ServerCellMetadata, Any]] | ChecksumCollectionFailure:
        checksum_results: list[tuple[ServerCellMetadata, Any]] | ChecksumCollectionFailure = []
        if collect_checksums:
            try:
                async with asyncio.timeout(self.args.update_weight_engine_request_timeout):
                    checksum_results = await self._collect_update_checksums(
                        model_id=checksum_model_id,
                        cell_ids=sorted(set(snapshot_cell_id_to_hashes) - set(failed_cell_ids)),
                    )
            except Exception as error:
                logger.exception("Could not collect inference engine checksum observation")
                checksum_results = ChecksumCollectionFailure(reason=repr(error))

        cells = [
            (cell_id, cell)
            for srv in self.servers.values()
            for cell_id, cell in srv.all_server_cells.items()
            if cell_id in snapshot_cell_id_to_hashes and snapshot_cell_id_to_hashes[cell_id] == cell.meta.workers_hash
        ]
        failed_cells, updated_cells = partition(cells, lambda kv: kv[0] not in failed_cell_ids)
        await asyncio.gather(*[cell.mark_errored() for _, cell in failed_cells])
        await asyncio.gather(*[cell.mark_weights_ready() for _, cell in updated_cells if cell.is_pending_weights])

        return checksum_results

    @requires_lock
    async def _collect_update_checksums(
        self, *, model_id: str | None, cell_ids: list[str]
    ) -> list[tuple[ServerCellMetadata, Any]]:
        srv = self._get_updatable_server(model_id=model_id)
        if srv is None:
            return []
        return await retry(
            lambda _: srv.check_weights(action="checksum", cell_ids=cell_ids),
            initial_delay=2.0,
            max_delay=2.0,
        )

    @requires_lock
    async def _ensure_cells_ready(self, model_id: str | None = None) -> None:
        deadline = time.monotonic() + CELLS_READY_TIMEOUT_SECONDS
        while True:
            cells = [
                cell for srv in self._get_servers_of_model_id(model_id) for cell in srv.normal_server_cells.values()
            ]
            if self.args.colocate:
                await asyncio.gather(*[cell.init() for cell in cells if cell.is_uninitialized])
            pending = [cell for cell in cells if not cell.is_pending_weights_or_serving]
            if not pending:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {CELLS_READY_TIMEOUT_SECONDS}s waiting for "
                    f"{len(pending)}/{len(cells)} cells to become ready"
                )
            logger.info(f"Waiting for {len(pending)}/{len(cells)} cells to become ready...")
            async with self.context_lock.with_released():
                await asyncio.sleep(CELLS_READY_POLL_INTERVAL_SECONDS)

    @requires_lock
    def _get_servers_of_model_id(self, model_id: str | None) -> list[RolloutServer]:
        if model_id is None:
            return list(self.servers.values())
        srv = self.servers.get(model_id)
        assert srv is not None, f"No server for model_id {model_id!r}, known ids: {sorted(self.servers)}"
        return [srv]

    @requires_lock
    def _get_updatable_server(
        self, model_id: str | None = None, receiver_pool: str = "rollout"
    ) -> RolloutServer | None:
        if model_id is not None:
            [srv] = self._get_servers_of_model_id(model_id)
            # Explicit eval selection is admitted above; ordinary updates keep eval frozen.
            assert (
                srv.update_weights or receiver_pool == "eval"
            ), f"Server for model_id {model_id!r} is frozen (update_weights=False)"
            return srv

        updatable = [srv for srv in self.servers.values() if srv.update_weights]
        match updatable:
            case []:
                return None
            case [srv]:
                return srv
            case _:
                raise ValueError(
                    f"Multiple servers have update_weights=True: {[srv.model_name for srv in updatable]}. "
                    f"Pass model_id to update exactly one of them."
                )

    # -------------------------- eval fleet -----------------------------

    @lock_exempt
    async def get_eval_fleet_info(self) -> EvalFleetInfo | None:
        return await self._eval_fleet.info() if self._eval_fleet is not None else None

    @lock_exempt
    async def pin_eval_fleet(self, checkpoint_dir: str, weight_version: str) -> EvalFleetPin:
        assert (
            self._eval_fleet is not None
        ), "this run deploys no eval fleet, so nothing asked this controller to pin one"
        return await self._eval_fleet.pin(checkpoint_dir=checkpoint_dir, weight_version=weight_version)

    @lock_exempt
    async def check_eval_fleet_version(self, weight_version: str) -> EvalFleetPin:
        """Check the already-synchronized eval pool without loading a checkpoint."""
        if self._eval_fleet is None:
            raise ValueError("This run has no dedicated eval fleet")
        return await self._eval_fleet.check_version(weight_version)

    # -------------------------- misc APIs -----------------------------

    @with_lock
    async def get_inference_runtime_immut_state(self) -> InferenceRuntimeImmutState:
        engine_gpu_counts = [
            count for name, srv in self.servers.items() if name != "eval" for count in srv.engine_gpu_counts
        ]
        eval_srv = self.servers.get("eval")
        return InferenceRuntimeImmutState(
            engine_count=len(engine_gpu_counts),
            gpu_count=sum(engine_gpu_counts),
            eval_engine_count=len(eval_srv.engine_gpu_counts) if eval_srv is not None else 0,
        )

    @lock_exempt
    async def get_cell_statuses(self) -> dict[str, CellStatus]:
        return {
            cell_id: cell.cell_status()
            for srv in list(self.servers.values())
            for cell_id, cell in list(srv.all_server_cells.items())
        }

    @with_lock
    async def check_weights(
        self,
        action: str,
        allow_quant_error: bool = False,
        selector: str = "all",
        skip_list: list[str] | None = None,
        model_id: str | None = None,
        cell_ids: list[str] | None = None,
    ) -> list[tuple[ServerCellMetadata, Any]]:
        # Only the updatable model is re-synced; a frozen model would always mismatch.
        srv = self._get_updatable_server(model_id=model_id)
        if srv is None:
            return []
        return await srv.check_weights(
            action=action,
            allow_quant_error=allow_quant_error,
            selector=selector,
            skip_list=skip_list,
            cell_ids=cell_ids,
        )

    # -------------------------- peer-to-peer weight sync -----------------------------

    @requires_lock
    def _allocate_p2p_ports(self, tp_size: int) -> tuple[str, int]:
        port_base = int(
            os.environ.get("MILES_P2P_WEIGHT_SYNC_PORT_BASE", str(DEFAULT_P2P_WEIGHT_SYNC_PORT_BASE))
            or str(DEFAULT_P2P_WEIGHT_SYNC_PORT_BASE)
        )
        port_window = max(tp_size * 8, _P2P_WEIGHT_SYNC_PORT_WINDOW)
        num_slots = max(1, port_window // max(1, tp_size))
        slot = self._p2p_sync_counter % num_slots
        sync_id = self._p2p_sync_counter
        self._p2p_sync_counter += 1
        start_port = port_base + slot * tp_size
        ports = ",".join(str(start_port + i) for i in range(tp_size))
        return ports, sync_id

    @requires_lock
    def _get_p2p_failure_backoff_map(self) -> dict[tuple[str, str], dict[str, Any]]:
        backoff_map = getattr(self, "_p2p_failure_backoff", None)
        if backoff_map is None:
            backoff_map = {}
            self._p2p_failure_backoff = backoff_map
        return backoff_map

    @requires_lock
    def _p2p_pair_backoff_remaining(
        self,
        dst_id: str,
        seed_id: str,
        *,
        dst_workers_hash: str | None,
        seed_weight_version: str | None,
        now: float | None = None,
    ) -> float:
        backoff_map = self._get_p2p_failure_backoff_map()
        key = (dst_id, seed_id)
        entry = backoff_map.get(key)
        if entry is None:
            return 0.0
        # Reset immediately if dst restarted (new workers_hash) or seed moved to a new weight_version.
        if (
            entry.get("dst_workers_hash") != dst_workers_hash
            or entry.get("seed_weight_version") != seed_weight_version
        ):
            backoff_map.pop(key, None)
            return 0.0
        ts = time.monotonic() if now is None else now
        remaining = float(entry.get("next_retry_at", 0.0)) - ts
        return remaining if remaining > 0.0 else 0.0

    @requires_lock
    def _record_p2p_failure(
        self,
        dst_id: str,
        seed_id: str,
        *,
        dst_workers_hash: str | None,
        seed_weight_version: str | None,
        now: float | None = None,
    ) -> tuple[int, float]:
        backoff_map = self._get_p2p_failure_backoff_map()
        key = (dst_id, seed_id)
        prev = backoff_map.get(key)
        if (
            prev is not None
            and prev.get("dst_workers_hash") == dst_workers_hash
            and prev.get("seed_weight_version") == seed_weight_version
        ):
            failures = int(prev.get("failures", 0)) + 1
        else:
            failures = 1
        delay = _P2P_FAILURE_BACKOFF_SECONDS[min(failures - 1, len(_P2P_FAILURE_BACKOFF_SECONDS) - 1)]
        ts = time.monotonic() if now is None else now
        backoff_map[key] = {
            "failures": failures,
            "next_retry_at": ts + delay,
            "dst_workers_hash": dst_workers_hash,
            "seed_weight_version": seed_weight_version,
        }
        return failures, delay

    @requires_lock
    def _clear_p2p_failures_for_dst(self, dst_id: str) -> None:
        backoff_map = self._get_p2p_failure_backoff_map()
        for key in [k for k in backoff_map if k[0] == dst_id]:
            backoff_map.pop(key, None)

    @with_lock
    async def sync_pending_cells_from_peer(self, model_id: str | None = None) -> dict[str, Any]:
        """Pull latest weights into pending inference cells directly from layout-compatible
        healthy serving peers over NCCL P2P, flush destination KV cache, update weight_version,
        and mark them serving."""
        synced: dict[str, dict[str, Any]] = {}
        skipped: dict[str, str] = {}
        failed: dict[str, str] = {}

        servers = [srv for srv in self._get_servers_of_model_id(model_id) if srv.update_weights]
        for srv in servers:
            pending_cells = [cell for cell in srv.normal_server_cells.values() if cell.is_pending_weights]
            if not pending_cells:
                continue

            serving_candidates = [
                cell for cell in srv.normal_server_cells.values() if _is_cell_healthy_for_p2p_seed(cell)
            ]
            if not serving_candidates:
                for dst_cell in pending_cells:
                    msg = "no healthy serving peer available"
                    logger.info(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Skipping %s: %s; leaving in StatePendingWeights",
                        dst_cell.meta.cell_id,
                        msg,
                    )
                    skipped[dst_cell.meta.cell_id] = msg
                continue

            seed_infos: dict[str, dict[str, Any]] = {}
            for seed in serving_candidates:
                try:
                    info = await seed.api_client.get_server_info()
                    if isinstance(info, dict):
                        seed_infos[seed.meta.cell_id] = info
                except Exception as exc:
                    logger.warning(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Failed to query /server_info on seed candidate %s: %r",
                        seed.meta.cell_id,
                        exc,
                    )

            for dst_cell in pending_cells:
                dst_id = dst_cell.meta.cell_id
                try:
                    dst_info = await dst_cell.api_client.get_server_info()
                except Exception as exc:
                    msg = f"failed to query /server_info on dst: {exc!r}"
                    logger.warning("[EXTERNAL-ENGINE-P2P-RESYNC] %s: %s", dst_id, msg)
                    failed[dst_id] = msg
                    continue

                dst_layout = _extract_p2p_layout(dst_info) if isinstance(dst_info, dict) else None
                if dst_layout is None:
                    msg = f"invalid or missing layout in dst /server_info: {dst_info!r}"
                    logger.warning("[EXTERNAL-ENGINE-P2P-RESYNC] Skipping %s: %s", dst_id, msg)
                    skipped[dst_id] = msg
                    continue

                selector = weight_update_selector(
                    speculative_algorithm=dst_info.get("speculative_algorithm"),
                    enable_mtp_training=bool(getattr(self.args, "enable_mtp_training", False)),
                )
                dst_mode = _normalize_disaggregation_mode(dst_info)
                compatible_seeds: list[tuple[int, str, ServerCell, dict[str, Any]]] = []
                heterogeneous_seeds: list[tuple[int, str, ServerCell, dict[str, Any]]] = []
                for seed in serving_candidates:
                    if seed.meta.cell_id == dst_id:
                        continue
                    s_info = seed_infos.get(seed.meta.cell_id)
                    if s_info is None:
                        continue
                    same_mode_rank = 0 if _normalize_disaggregation_mode(s_info) == dst_mode else 1
                    if _extract_p2p_layout(s_info) == dst_layout:
                        compatible_seeds.append((same_mode_rank, seed.meta.cell_id, seed, s_info))
                    else:
                        heterogeneous_seeds.append((same_mode_rank, seed.meta.cell_id, seed, s_info))

                compatible_seeds.sort(key=lambda item: (item[0], item[1]))
                heterogeneous_seeds.sort(key=lambda item: (item[0], item[1]))

                dst_workers_hash = getattr(dst_cell.meta, "workers_hash", None)
                selected_seed: ServerCell | None = None
                selected_seed_info: dict[str, Any] | None = None
                seed_weight_version: str | None = None
                use_heterogeneous_canonical = False
                backoff_skipped_remaining: list[tuple[str, float]] = []

                # Plan C Step 1: Homogeneous fast-path (raw NCCL P2P).
                for _, _, cand_seed, cand_info in compatible_seeds:
                    try:
                        ver = await cand_seed.api_client.get_weight_version()
                    except Exception as exc:
                        logger.warning(
                            "[EXTERNAL-ENGINE-P2P-RESYNC] Failed to query weight_version on seed %s: %r",
                            cand_seed.meta.cell_id,
                            exc,
                        )
                        continue
                    if ver is None or str(ver).strip() == "":
                        continue
                    ver_str = str(ver)
                    rem = self._p2p_pair_backoff_remaining(
                        dst_id,
                        cand_seed.meta.cell_id,
                        dst_workers_hash=dst_workers_hash,
                        seed_weight_version=ver_str,
                    )
                    if rem > 0.0:
                        backoff_skipped_remaining.append((cand_seed.meta.cell_id, rem))
                        continue
                    selected_seed = cand_seed
                    selected_seed_info = cand_info
                    seed_weight_version = ver_str
                    break

                # Plan C Step 2: Heterogeneous fallback via Host-RAM canonical weight snapshot.
                if selected_seed is None:
                    for _, _, cand_seed, cand_info in heterogeneous_seeds:
                        snap_info = _extract_canonical_snapshot_info(cand_info)
                        if not snap_info or not snap_info.get("available"):
                            continue
                        try:
                            ver = await cand_seed.api_client.get_weight_version()
                        except Exception as exc:
                            logger.warning(
                                "[EXTERNAL-ENGINE-P2P-RESYNC] Failed to query weight_version on canonical seed %s: %r",
                                cand_seed.meta.cell_id,
                                exc,
                            )
                            continue
                        if ver is None or str(ver).strip() == "":
                            continue
                        ver_str = str(ver)
                        if not _is_canonical_snapshot_compatible(
                            snap_info, selector=selector, weight_version=ver_str
                        ):
                            logger.debug(
                                "[EXTERNAL-ENGINE-P2P-RESYNC] Canonical snapshot on %s not compatible "
                                "(snap=%r, want selector=%s weight_version=%s)",
                                cand_seed.meta.cell_id,
                                snap_info,
                                selector,
                                ver_str,
                            )
                            continue
                        rem = self._p2p_pair_backoff_remaining(
                            dst_id,
                            cand_seed.meta.cell_id,
                            dst_workers_hash=dst_workers_hash,
                            seed_weight_version=ver_str,
                        )
                        if rem > 0.0:
                            backoff_skipped_remaining.append((cand_seed.meta.cell_id, rem))
                            continue
                        selected_seed = cand_seed
                        selected_seed_info = cand_info
                        seed_weight_version = ver_str
                        use_heterogeneous_canonical = True
                        break

                if selected_seed is None or selected_seed_info is None or seed_weight_version is None:
                    if backoff_skipped_remaining:
                        min_rem = min(r for _, r in backoff_skipped_remaining)
                        seeds_desc = ", ".join(f"{sid} ({rem:.1f}s)" for sid, rem in backoff_skipped_remaining)
                        msg = (
                            f"all candidate seeds in P2P failure backoff (earliest retry in {min_rem:.1f}s: "
                            f"{seeds_desc})"
                        )
                    else:
                        msg = (
                            f"no layout-compatible healthy serving peer and no peer with compatible "
                            f"canonical weight snapshot (layout={dst_layout}, selector={selector})"
                        )
                    logger.info(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Skipping %s: %s; leaving in StatePendingWeights",
                        dst_id,
                        msg,
                    )
                    skipped[dst_id] = msg
                    continue

                seed_id = selected_seed.meta.cell_id
                seed_host = urllib.parse.urlparse(selected_seed.server_url).hostname
                if not seed_host:
                    msg = f"could not parse host IP from seed server_url={selected_seed.server_url!r}"
                    logger.error("[EXTERNAL-ENGINE-P2P-RESYNC] %s: %s", dst_id, msg)
                    failed[dst_id] = msg
                    continue

                t0 = time.monotonic()
                transfer_ok = False
                transfer_err: str | None = None
                extra_sync_info: dict[str, Any] = {}

                if use_heterogeneous_canonical:
                    seed_layout = _extract_p2p_layout(selected_seed_info)
                    snap_info = _extract_canonical_snapshot_info(selected_seed_info) or {}
                    logger.info(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Starting HETEROGENEOUS canonical P2P sync "
                        "dst=%s <- seed=%s (dst_layout=%s != seed_layout=%s, host=%s, "
                        "weight_version=%s, selector=%s, tensors=%s, total_bytes=%s)",
                        dst_id,
                        seed_id,
                        dst_layout,
                        seed_layout,
                        seed_host,
                        seed_weight_version,
                        selector,
                        snap_info.get("num_tensors"),
                        snap_info.get("total_bytes"),
                    )
                    try:
                        export_res = await selected_seed.api_client.start_canonical_weights_export(
                            master_address="0.0.0.0",
                            port=0,
                            selector=selector,
                            expected_weight_version=seed_weight_version,
                        )
                        if not isinstance(export_res, dict) or not export_res.get("success"):
                            transfer_err = (
                                f"start_canonical_weights_export failed on seed={seed_id}: "
                                f"{export_res.get('message') if isinstance(export_res, dict) else export_res!r}"
                            )
                        else:
                            export_port = int(export_res.get("port") or 0)
                            export_token = str(export_res.get("token") or "")
                            if export_port <= 0 or not export_token:
                                transfer_err = (
                                    f"start_canonical_weights_export returned invalid port/token: {export_res!r}"
                                )
                            else:
                                recv_res = await dst_cell.api_client.receive_canonical_weights_from_remote_instance(
                                    seed_host=seed_host,
                                    seed_port=export_port,
                                    token=export_token,
                                    selector=selector,
                                    expected_weight_version=seed_weight_version,
                                )
                                if not isinstance(recv_res, dict) or not recv_res.get("success"):
                                    transfer_err = (
                                        f"receive_canonical_weights_from_remote_instance failed on dst={dst_id}: "
                                        f"{recv_res.get('message') if isinstance(recv_res, dict) else recv_res!r}"
                                    )
                                else:
                                    transfer_ok = True
                                    extra_sync_info = {
                                        "mode": "heterogeneous_canonical_snapshot",
                                        "num_tensors": int(
                                            recv_res.get("num_tensors") or export_res.get("num_tensors") or 0
                                        ),
                                        "total_bytes": int(
                                            recv_res.get("total_bytes") or export_res.get("total_bytes") or 0
                                        ),
                                    }
                    except Exception as exc:
                        transfer_err = repr(exc)
                        logger.exception(
                            "[EXTERNAL-ENGINE-P2P-RESYNC] Exception during HETEROGENEOUS canonical P2P transfer "
                            "dst=%s <- seed=%s",
                            dst_id,
                            seed_id,
                        )
                else:
                    tp_size = dst_layout[0]
                    ports, sync_id = self._allocate_p2p_ports(tp_size)
                    group_name = f"p2p_resync_{int(time.time() * 1000)}_{sync_id}"
                    shared_store = int(selected_seed_info.get("nnodes") or 1) > 1 or int(dst_info.get("nnodes") or 1) > 1

                    logger.info(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Starting P2P weight sync dst=%s <- seed=%s "
                        "(host=%s, tp_size=%d, weight_version=%s, selector=%s, group=%s, shared_store=%s)",
                        dst_id,
                        seed_id,
                        seed_host,
                        tp_size,
                        seed_weight_version,
                        selector,
                        group_name,
                        shared_store,
                    )

                    try:
                        await selected_seed.api_client.pause_generation(mode="in_place")
                        init_results = await asyncio.gather(
                            selected_seed.api_client.init_weights_send_group_for_remote_instance(
                                master_address=seed_host,
                                ports=ports,
                                group_rank=0,
                                world_size=2,
                                group_name=group_name,
                                backend="nccl",
                                shared_store=shared_store,
                            ),
                            dst_cell.api_client.init_weights_send_group_for_remote_instance(
                                master_address=seed_host,
                                ports=ports,
                                group_rank=1,
                                world_size=2,
                                group_name=group_name,
                                backend="nccl",
                                shared_store=shared_store,
                            ),
                            return_exceptions=True,
                        )
                        init_err = _check_p2p_pair_results("init_weights_send_group_for_remote_instance", init_results)
                        if init_err is not None:
                            transfer_err = init_err
                        else:
                            xfer_results = await asyncio.gather(
                                selected_seed.api_client.send_weights_to_remote_instance(
                                    master_address=seed_host,
                                    ports=ports,
                                    group_name=group_name,
                                    selector=selector,
                                ),
                                dst_cell.api_client.receive_weights_from_remote_instance(
                                    master_address=seed_host,
                                    ports=ports,
                                    group_name=group_name,
                                    selector=selector,
                                ),
                                return_exceptions=True,
                            )
                            xfer_err = _check_p2p_pair_results("p2p_weight_transfer", xfer_results)
                            if xfer_err is not None:
                                transfer_err = xfer_err
                            else:
                                transfer_ok = True
                                extra_sync_info = {"mode": "homogeneous_raw_nccl"}
                    except Exception as exc:
                        transfer_err = repr(exc)
                        logger.exception(
                            "[EXTERNAL-ENGINE-P2P-RESYNC] Exception during P2P transfer dst=%s <- seed=%s",
                            dst_id,
                            seed_id,
                        )
                    finally:
                        try:
                            await selected_seed.api_client.continue_generation()
                        except Exception:
                            logger.exception(
                                "[EXTERNAL-ENGINE-P2P-RESYNC] Failed to continue_generation on seed=%s after P2P sync",
                                seed_id,
                            )

                if not transfer_ok:
                    failures, delay = self._record_p2p_failure(
                        dst_id,
                        seed_id,
                        dst_workers_hash=dst_workers_hash,
                        seed_weight_version=seed_weight_version,
                    )
                    logger.error(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] P2P transfer failed for dst=%s from seed=%s "
                        "(consecutive_failures=%d, backoff=%.0fs): %s; leaving in StatePendingWeights",
                        dst_id,
                        seed_id,
                        failures,
                        delay,
                        transfer_err,
                    )
                    failed[dst_id] = str(transfer_err)
                    continue

                try:
                    await dst_cell.api_client.flush_cache()
                    await dst_cell.api_client.update_weight_version(weight_version=seed_weight_version)
                    await dst_cell.mark_weights_ready()
                except Exception as exc:
                    failures, delay = self._record_p2p_failure(
                        dst_id,
                        seed_id,
                        dst_workers_hash=dst_workers_hash,
                        seed_weight_version=seed_weight_version,
                    )
                    logger.exception(
                        "[EXTERNAL-ENGINE-P2P-RESYNC] Post-transfer finalization failed for dst=%s from seed=%s "
                        "(consecutive_failures=%d, backoff=%.0fs); leaving in StatePendingWeights",
                        dst_id,
                        seed_id,
                        failures,
                        delay,
                    )
                    failed[dst_id] = f"post_transfer_failed: {exc!r}"
                    continue

                self._clear_p2p_failures_for_dst(dst_id)
                elapsed = time.monotonic() - t0
                mode_str = extra_sync_info.get("mode", "homogeneous_raw_nccl")
                logger.info(
                    "[EXTERNAL-ENGINE-P2P-RESYNC] Synced %s from %s (mode=%s, weight_version=%s, elapsed=%.2fs) "
                    "and marked serving",
                    dst_id,
                    seed_id,
                    mode_str,
                    seed_weight_version,
                    elapsed,
                )
                synced[dst_id] = {
                    "seed_cell_id": seed_id,
                    "weight_version": seed_weight_version,
                    "selector": selector,
                    "elapsed_seconds": round(elapsed, 3),
                    **extra_sync_info,
                }

        return {"synced": synced, "skipped": skipped, "failed": failed}

    # -------------------------- tick -----------------------------

    @with_lock
    async def _tick_cells(self) -> None:
        cells = [cell for srv in list(self.servers.values()) for cell in list(srv.all_server_cells.values())]
        results = await asyncio.gather(
            *[asyncio.wait_for(cell.tick(), timeout=CELL_TICK_TIMEOUT_SECONDS) for cell in cells],
            return_exceptions=True,
        )
        for cell, result in zip(cells, results, strict=True):
            if isinstance(result, BaseException):
                logger.error(f"Ticking cell {cell.meta.cell_id} failed", exc_info=result)

    # -------------------------- reconcile -----------------------------

    @with_lock
    async def _reconcile(self, cell_id: str, observed: CellInfo | None) -> None:
        actual_srv: RolloutServer | None = None
        actual_cell: ServerCell | None = None
        for srv in self.servers.values():
            if (c := srv.all_server_cells.get(cell_id)) is not None:
                actual_srv, actual_cell = srv, c
                break

        async def _add(_cell_id: str, observed_info: CellInfo) -> None:
            observed_cell_meta = _compute_server_cell_meta_from_info(observed_info)
            await self.servers[observed_cell_meta.model_id].add_cell(observed_cell_meta)

        async def _remove(remove_cell_id: str) -> None:
            await actual_srv.remove_cell(remove_cell_id)

        await apply_cell_observation(
            cell_id=cell_id,
            observed=observed,
            actual_workers_hash=actual_cell.meta.workers_hash if actual_cell is not None else None,
            add=_add,
            remove=_remove,
        )

    # -------------------------- utils -----------------------------

    @requires_lock
    async def _health_monitoring_pause(self, model_id: str | None) -> None:
        for srv in self._get_servers_of_model_id(model_id):
            srv.health_checker_activeness.bump_active(False)

    @requires_lock
    async def _health_monitoring_resume(self, model_id: str | None) -> None:
        for srv in self._get_servers_of_model_id(model_id):
            srv.health_checker_activeness.bump_active(True)


@dataclass(frozen=True)
class UpdatableEngines:
    rollout_engines: list[SGLangApiClient]
    engine_gpu_counts: list[int]
    engine_gpu_offsets: list[int]
    engine_cell_ids: list[str]
    snapshot_cell_id_to_hashes: dict[str, str]
    receiver_pool: str = "rollout"

    def __post_init__(self) -> None:
        num_engines = len(self.rollout_engines)
        assert (
            len(self.engine_gpu_counts) == len(self.engine_gpu_offsets) == len(self.engine_cell_ids) == num_engines
        ), "Per-engine metadata lists must be aligned with the rollout engines"
        assert len(set(self.engine_cell_ids)) == num_engines, "Each engine must name its own cell"
        assert set(self.snapshot_cell_id_to_hashes) == set(
            self.engine_cell_ids
        ), "The generation snapshot must cover exactly these engines"
        assert all(
            type(count) is int and count > 0 for count in self.engine_gpu_counts
        ), f"Engine GPU counts include a value which cannot be updated: {self.engine_gpu_counts}"

    def __getitem__(self, s: slice) -> "UpdatableEngines":
        cell_ids = self.engine_cell_ids[s]
        return UpdatableEngines(
            rollout_engines=self.rollout_engines[s],
            engine_gpu_counts=self.engine_gpu_counts[s],
            engine_gpu_offsets=self.engine_gpu_offsets[s],
            engine_cell_ids=cell_ids,
            snapshot_cell_id_to_hashes={c: self.snapshot_cell_id_to_hashes[c] for c in cell_ids},
            receiver_pool=self.receiver_pool,
        )


# TODO may move and generalize later
def _compute_server_cell_meta_from_info(info: CellInfo) -> ServerCellMetadata:
    return ServerCellMetadata(
        model_id=info.meta["model_id"],
        worker_type=info.meta["worker_type"],
        cell_id=info.cell_id,
        num_gpus_per_engine=info.meta["num_gpus_per_engine"],
        gpu_offset=info.meta["gpu_offset"],
        sglang_api_key=info.meta["sglang_api_key"],
        worker_name=info.worker_names[0],
        needs_offload=info.meta["needs_offload"],
        update_weights=info.meta["update_weights"],
        workers_hash=info.workers_hash,
    )
