"""NVMe / local-disk cold record spooling for ``SessionCoreV2``.

Long-horizon agentic RL runs hold hundreds of concurrent 100-turn / 256K-token
sessions. Keeping every turn's full ``SessionRecord`` (especially ``meta_info``
per-token ``output_token_logprobs`` and R3 ``routed_experts``) in Python heap
causes O(sessions * turns) multi-terabyte Host RAM growth even though historical
turns are cold until ``collect_samples()`` runs at session end.

When ``MILES_SESSION_SPOOL_DIR`` is set (e.g. ``/nvme/session_spool``), each
committed turn's ``SessionRecord`` is serialized via ``orjson`` (stripping the
redundant ``request["input_ids"]``, which ``TrajectoryNode`` already stores in
O(T) compact form) to a per-worker, per-session directory on local disk and
loaded back on demand during ``collect_samples()`` / ``get_session()``.
"""

from __future__ import annotations

import logging
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import orjson

from miles.rollout.session.types import SessionRecord

logger = logging.getLogger(__name__)

_SPEC_META_KEYS = (
    "spec_verify_ct",
    "spec_num_correct_drafts",
    "spec_num_proposed_drafts",
    "completion_tokens",
)


def extract_spec_meta_info(response: dict[str, Any]) -> dict[str, Any]:
    """Extract only the tiny scalar fields needed by ``Sample.SpecInfo.add``."""
    choices = response.get("choices")
    if not choices or not isinstance(choices, list):
        return {}
    meta_info = choices[0].get("meta_info")
    if not isinstance(meta_info, dict):
        return {}
    return {k: meta_info[k] for k in _SPEC_META_KEYS if k in meta_info}


def get_spool_root() -> Path | None:
    raw = os.environ.get("MILES_SESSION_SPOOL_DIR", "").strip()
    if not raw:
        return None
    return Path(raw)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def init_worker_spool_dir(spool_root: Path | None = None) -> Path | None:
    """Create a PID-scoped spool directory for this worker and prune dead PIDs."""
    root = spool_root if spool_root is not None else get_spool_root()
    if root is None:
        return None
    root.mkdir(parents=True, exist_ok=True)
    # Clean up directories left behind by crashed/restarted workers.
    try:
        for entry in root.iterdir():
            if not entry.is_dir() or not entry.name.startswith("pid_"):
                continue
            try:
                pid = int(entry.name[4:])
            except ValueError:
                continue
            if pid != os.getpid() and not _pid_alive(pid):
                shutil.rmtree(entry, ignore_errors=True)
    except OSError:
        logger.debug("Ignoring error during stale spool dir cleanup under %s", root, exc_info=True)

    worker_dir = root / f"pid_{os.getpid()}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    logger.info("[SESSION-SPOOL] Enabled NVMe cold record spooling at %s", worker_dir)
    return worker_dir


def write_spooled_record(
    session_dir: Path,
    record: SessionRecord,
    *,
    strip_input_ids: bool = True,
) -> Path:
    """Serialize a ``SessionRecord`` to local disk using ``orjson``."""
    session_dir.mkdir(parents=True, exist_ok=True)
    req = record.request
    if strip_input_ids and "input_ids" in req:
        req = {k: v for k, v in req.items() if k != "input_ids"}
    payload = {
        "timestamp": record.timestamp,
        "request_timestamp": record.request_timestamp,
        "method": record.method,
        "path": record.path,
        "status_code": record.status_code,
        "request": req,
        "response": record.response,
    }
    path = session_dir / f"{uuid.uuid4().hex}.json"
    path.write_bytes(orjson.dumps(payload))
    return path


def read_spooled_record(
    path: Path,
    *,
    prompt_token_ids: list[int] | None = None,
) -> SessionRecord:
    """Load a spooled ``SessionRecord`` from local disk and restore ``input_ids``."""
    data = orjson.loads(path.read_bytes())
    if prompt_token_ids is not None and "input_ids" not in data["request"]:
        data["request"]["input_ids"] = prompt_token_ids
    return SessionRecord(**data)


def cleanup_session_spool_dir(session_dir: Path | None) -> None:
    if session_dir is None:
        return
    shutil.rmtree(session_dir, ignore_errors=True)
