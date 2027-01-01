import asyncio
import ipaddress
import logging
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient, WorkerType
from miles.utils.http_utils import wrap_ipv6
from miles.utils.retry_utils import retry_until_deadline
from miles.utils.workers.backend_capability.base import BackendCapability
from miles.utils.workers.naming import compute_cell_id, compute_worker_name
from miles.utils.workers.worker_info import WorkerInfo
from miles.utils.workers.worker_provider.base import BaseWorkerProvider, CellInfo, CellReconcileFn, StopWatchFn
from miles.utils.workers.worker_spec import HostAndPort, NamedHostAndPorts

logger = logging.getLogger(__name__)

DISCOVERY_TIMEOUT_SECONDS = 600.0

_EXTERNAL_ENGINE_POOL_ID = "external-inference-engine-0"
_EXTERNAL_MODEL_ID = "default"


# ================================== provider ==================================


def static_inference_engine_provider(
    args: Any, *, capability: BackendCapability
) -> "StaticInferenceEngineWorkerProvider":
    return StaticInferenceEngineWorkerProvider(args=args)


@dataclass(frozen=True)
class _ExternalCell:
    cell_info: CellInfo
    addrs: NamedHostAndPorts


class StaticInferenceEngineWorkerProvider(BaseWorkerProvider):
    def __init__(self, *, args: Any) -> None:
        self._args = args
        self._cells: dict[str, _ExternalCell] | None = None
        self._cell_id_by_worker_name: dict[str, str] = {}
        self._urls_by_cell_id: dict[str, str] = {}
        self._gpu_offset_by_cell_id: dict[str, int] = {}

    async def init(self) -> None:
        urls = _compute_external_engine_urls(self._args)
        engines = await _discover_external_engines(urls, api_key=self._args.sglang.base_args["api_key"])
        _assert_engines_match_args(self._args, engines=engines)

        self._cells = _compute_cells(args=self._args, engines=engines)
        self._cell_id_by_worker_name = {
            worker_name: cell_id
            for cell_id, cell in self._cells.items()
            for worker_name in cell.cell_info.worker_names
        }
        self._urls_by_cell_id = {
            cell_id: engine.url for cell_id, engine in zip(self._cells.keys(), engines, strict=True)
        }
        self._gpu_offset_by_cell_id = {
            cell_id: int(cell.cell_info.meta["gpu_offset"]) for cell_id, cell in self._cells.items()
        }

        logger.info(f"Discovered external inference engines: {_describe_cells(self._cells)}")

    @property
    def cell_infos(self) -> list[CellInfo]:
        return [cell.cell_info for cell in self._initialized_cells.values()]

    async def get_addrs(self, worker_name: str) -> NamedHostAndPorts:
        assert worker_name in self._cell_id_by_worker_name, (
            f"{worker_name} is not one of the external engines this provider was given "
            f"({sorted(self._cell_id_by_worker_name)})"
        )
        return self._initialized_cells[self._cell_id_by_worker_name[worker_name]].addrs

    def get_worker_infos(self, *, cell_ids: list[str]) -> list[list[WorkerInfo]]:
        cells = self._initialized_cells
        return [
            [
                WorkerInfo(
                    name=worker_name,
                    generation=0,
                    self_addrs=cells[cell_id].addrs,
                    gpu_ids=[],
                )
                for worker_name in cells[cell_id].cell_info.worker_names
            ]
            for cell_id in cell_ids
        ]

    async def watch_cells(self, reconcile: CellReconcileFn) -> StopWatchFn:
        for cell_id, cell in self._initialized_cells.items():
            await reconcile(cell_id, cell.cell_info)

        poll_secs = float(os.environ.get("MILES_EXTERNAL_ENGINE_WATCH_INTERVAL_SECS", "5.0") or "5.0")
        conn_fail_thresh = max(1, int(os.environ.get("MILES_EXTERNAL_ENGINE_CONN_FAIL_THRESHOLD", "3") or "3"))
        # Higher tolerance for ReadTimeout/HTTP errors so elastic P<->D CUDA graph capture (60-90s)
        # does not falsely evict a live engine mid-switch.
        timeout_fail_thresh = max(
            conn_fail_thresh, int(os.environ.get("MILES_EXTERNAL_ENGINE_TIMEOUT_FAIL_THRESHOLD", "24") or "24")
        )
        if poll_secs <= 0:
            async def _noop_stop() -> None:
                pass
            return _noop_stop

        stop_event = asyncio.Event()

        async def _watch_loop() -> None:
            api_key = self._args.sglang.base_args["api_key"]
            live_hash: dict[str, str | None] = {
                cid: cell.cell_info.workers_hash for cid, cell in self._initialized_cells.items()
            }
            conn_fails: dict[str, int] = {cid: 0 for cid in live_hash}
            timeout_fails: dict[str, int] = {cid: 0 for cid in live_hash}

            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_secs)
                    break
                except asyncio.TimeoutError:
                    pass

                for cell_id, url in list(self._urls_by_cell_id.items()):
                    try:
                        server_info = await asyncio.wait_for(
                            SGLangApiClient(server_url=url, api_key=api_key).get_server_info(),
                            timeout=3.0,
                        )
                        conn_fails[cell_id] = 0
                        timeout_fails[cell_id] = 0
                        engine = _engine_info_from_server_info(url, server_info)
                        new_cell = _build_external_cell(
                            args=self._args,
                            cell_id=cell_id,
                            worker_name=self._initialized_cells[cell_id].cell_info.worker_names[0],
                            gpu_offset=self._gpu_offset_by_cell_id[cell_id],
                            engine=engine,
                        )
                        new_hash = new_cell.cell_info.workers_hash
                        prev_hash = live_hash.get(cell_id)
                        if prev_hash != new_hash:
                            logger.info(
                                "[EXTERNAL-ENGINE-WATCH] Engine %s (%s) ready/restarted: %s -> %s (mode=%s); reconciling",
                                cell_id,
                                url,
                                prev_hash,
                                new_hash,
                                engine.worker_type.value,
                            )
                            self._initialized_cells[cell_id] = new_cell
                            live_hash[cell_id] = new_hash
                            await reconcile(cell_id, new_cell.cell_info)
                    except (httpx.ConnectError, OSError):
                        conn_fails[cell_id] = conn_fails.get(cell_id, 0) + 1
                        if live_hash.get(cell_id) is not None and conn_fails[cell_id] >= conn_fail_thresh:
                            logger.warning(
                                "[EXTERNAL-ENGINE-WATCH] Engine %s (%s) unreachable (%d consecutive connect failures); removing cell",
                                cell_id,
                                url,
                                conn_fails[cell_id],
                            )
                            live_hash[cell_id] = None
                            await reconcile(cell_id, None)
                    except (asyncio.TimeoutError, httpx.HTTPError) as exc:
                        timeout_fails[cell_id] = timeout_fails.get(cell_id, 0) + 1
                        if live_hash.get(cell_id) is not None and timeout_fails[cell_id] >= timeout_fail_thresh:
                            logger.warning(
                                "[EXTERNAL-ENGINE-WATCH] Engine %s (%s) timed out/errored %d times (%s); removing cell",
                                cell_id,
                                url,
                                timeout_fails[cell_id],
                                exc,
                            )
                            live_hash[cell_id] = None
                            await reconcile(cell_id, None)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        logger.warning(
                            "[EXTERNAL-ENGINE-WATCH] Unexpected probe error for %s (%s)",
                            cell_id,
                            url,
                            exc_info=True,
                        )

        watch_task = asyncio.create_task(_watch_loop())

        async def _stop() -> None:
            stop_event.set()
            watch_task.cancel()
            try:
                await watch_task
            except asyncio.CancelledError:
                pass

        return _stop

    def expected_num_cells(self, *, group_id: str) -> int:
        return sum(1 for cell in self._initialized_cells.values() if cell.cell_info.meta["model_id"] == group_id)

    @property
    def _initialized_cells(self) -> dict[str, _ExternalCell]:
        assert self._cells is not None, "the provider discovers its engines in init(), which has not run"
        return self._cells


# ============================= cell construction ==============================


@dataclass(frozen=True)
class _ExternalEngineInfo:
    url: str
    host: str
    port: int
    worker_type: WorkerType
    num_gpus: int
    disaggregation_bootstrap_port: int | None
    boot_id: str = "static"


def _compute_boot_id(server_info: dict[str, Any]) -> str:
    pids = server_info.get("scheduler_pids")
    if isinstance(pids, list) and pids:
        return "pids=" + ",".join(str(p) for p in sorted(pids))
    st = server_info.get("startup_time")
    if st is not None:
        return f"st={st}"
    return "static"


def _engine_info_from_server_info(url: str, server_info: dict[str, Any]) -> _ExternalEngineInfo:
    addr = _parse_external_engine_url(url)
    return _ExternalEngineInfo(
        url=url,
        host=addr.host,
        port=addr.port,
        worker_type=WorkerType.from_server_info(server_info),
        num_gpus=int(server_info["internal_states"][0]["world_size"]),
        disaggregation_bootstrap_port=(
            int(x) if (x := server_info.get("disaggregation_bootstrap_port")) is not None else None
        ),
        boot_id=_compute_boot_id(server_info),
    )


def _build_external_cell(
    *, args: Any, cell_id: str, worker_name: str, gpu_offset: int, engine: _ExternalEngineInfo
) -> _ExternalCell:
    return _ExternalCell(
        cell_info=CellInfo(
            cell_id=cell_id,
            pool_id=_EXTERNAL_ENGINE_POOL_ID,
            alive=True,
            worker_names=[worker_name],
            workers_hash=f"{engine.url}#{engine.boot_id}",
            meta=dict(
                model_id=_EXTERNAL_MODEL_ID,
                worker_type=engine.worker_type.value,
                num_gpus_per_engine=engine.num_gpus,
                gpu_offset=gpu_offset,
                sglang_api_key=args.sglang.base_args["api_key"],
                needs_offload=False,
                update_weights=True,
            ),
        ),
        addrs=_compute_engine_addrs(engine),
    )


def _compute_cells(*, args: Any, engines: list[_ExternalEngineInfo]) -> dict[str, _ExternalCell]:
    cells: dict[str, _ExternalCell] = {}
    gpu_offset = 0
    for cell_index, engine in enumerate(engines):
        cell_id = compute_cell_id(pool_id=_EXTERNAL_ENGINE_POOL_ID, cell_index=cell_index)
        worker_name = compute_worker_name(pool_id=_EXTERNAL_ENGINE_POOL_ID, cell_index=cell_index)
        cells[cell_id] = _build_external_cell(
            args=args, cell_id=cell_id, worker_name=worker_name, gpu_offset=gpu_offset, engine=engine
        )
        gpu_offset += engine.num_gpus
    return cells


def _compute_engine_addrs(engine: _ExternalEngineInfo) -> NamedHostAndPorts:
    addrs: NamedHostAndPorts = dict(primary=HostAndPort(host=engine.host, port=engine.port))
    if engine.disaggregation_bootstrap_port is not None:
        addrs["disaggregation_bootstrap"] = HostAndPort(host=engine.host, port=engine.disaggregation_bootstrap_port)
    return addrs


def _describe_cells(cells: dict[str, _ExternalCell]) -> list[dict[str, Any]]:
    return [
        dict(
            cell_id=cell.cell_info.cell_id,
            url=cell.cell_info.workers_hash,
            worker_type=cell.cell_info.meta["worker_type"],
            num_gpus_per_engine=cell.cell_info.meta["num_gpus_per_engine"],
            gpu_offset=cell.cell_info.meta["gpu_offset"],
        )
        for cell in cells.values()
    ]


# ============================ address book parsing ============================


def _compute_external_engine_urls(args: Any) -> list[str]:
    addrs: list[str] = args.rollout_external_engine_addrs
    assert addrs, "--rollout-external-engine-addrs must name at least one engine"

    urls = [_normalize_external_engine_url(addr) for addr in addrs]

    duplicates = sorted({url for url in urls if urls.count(url) > 1})
    assert not duplicates, (
        f"--rollout-external-engine-addrs lists {duplicates} more than once; one engine would be registered "
        f"with the router twice and would take two rank slots in the weight-update group"
    )
    return urls


def _normalize_external_engine_url(addr: str) -> str:
    url = addr if "://" in addr else f"http://{addr}"
    addr_and_port = _parse_external_engine_url(url.rstrip("/"), source=addr)
    return f"http://{addr_and_port.host}:{addr_and_port.port}"


def _parse_external_engine_url(url: str, *, source: str | None = None) -> HostAndPort:
    parsed = urlsplit(url)
    assert parsed.scheme == "http" and parsed.hostname is not None and parsed.port is not None, (
        f"invalid external engine address {source or url!r}: use host:port or http://host:port "
        f"(bracket IPv6 literals)"
    )
    return HostAndPort(host=wrap_ipv6(_canonicalize_host(parsed.hostname)), port=parsed.port)


def _canonicalize_host(hostname: str) -> str:
    try:
        return ipaddress.ip_address(hostname).compressed
    except ValueError:
        return hostname


# ================================= discovery ==================================


async def _discover_external_engines(urls: list[str], *, api_key: str | None) -> list[_ExternalEngineInfo]:
    return list(await asyncio.gather(*[_discover_external_engine(url, api_key=api_key) for url in urls]))


async def _discover_external_engine(url: str, *, api_key: str | None) -> _ExternalEngineInfo:
    server_info = await _fetch_server_info_with_retry(url, api_key=api_key)
    return _engine_info_from_server_info(url, server_info)


async def _fetch_server_info_with_retry(
    url: str, *, api_key: str | None, timeout_seconds: float = DISCOVERY_TIMEOUT_SECONDS
) -> dict[str, Any]:
    async def _attempt(_remaining_seconds: float) -> dict[str, Any]:
        return await SGLangApiClient(server_url=url, api_key=api_key).get_server_info()

    try:
        return await retry_until_deadline(
            _attempt,
            total_seconds=timeout_seconds,
            retry_on=(httpx.HTTPError, OSError),
            log_fields=dict(op="discover_external_engine", url=url),
        )
    except (httpx.HTTPError, OSError) as e:
        raise TimeoutError(f"External engine {url} did not answer /server_info within {timeout_seconds}s") from e


# ============================== args cross-check ==============================


def _assert_engines_match_args(args: Any, *, engines: list[_ExternalEngineInfo]) -> None:
    pd_engine_urls = [engine.url for engine in engines if engine.worker_type != WorkerType.REGULAR]
    assert bool(pd_engine_urls) == args.rollout_external_router_pd, (
        f"the router is launched in PD mode iff --rollout-external-router-pd is set "
        f"({args.rollout_external_router_pd}), but the engines reporting prefill/decode are "
        f"{pd_engine_urls or 'none'}"
    )

    assert not args.rollout_external_router_pd or {engine.worker_type for engine in engines} == {
        WorkerType.PREFILL,
        WorkerType.DECODE,
    }, (
        f"--rollout-external-router-pd needs prefill and decode engines, got "
        f"{[(engine.url, engine.worker_type) for engine in engines]}"
    )
