"""Runtime GPU architecture guard, verified .so locator, and safe loader for sm_103a CUDA kernels.

Hardened supply-chain guarantees (P0-10 / P1-01):
  1. Immutable content-addressed prebuilt directory: <DEFAULT_PREBUILT_KERNELS_DIR>/<cu_tree_sha16>/
  2. Strict fail-closed MANIFEST.json verification before dlopen:
     - arch == "sm_103a"
     - CUDA major version matches runtime torch.version.cuda (when available)
     - live .cu source file SHA256 == manifest cu_sha256 (prevents stale .so after .cu edits)
     - .so file SHA256 == manifest so_sha256 (catches 0-byte / truncated / corrupted .so)
  3. Node-local /dev/shm atomic staging (temp file + fsync + chmod 0444 + os.replace) to avoid
     multi-rank CPFS mmap storms and SIGBUS.
  4. Explicit MILES_PREBUILT_KERNELS_DIR never falls through to DEFAULT_PREBUILT_KERNELS_DIR;
     setting MILES_PREBUILT_KERNELS_DIR=none (or off/0/disable/disabled) disables CPFS prebuilt lookup.
  5. Centralized try/except around ctypes.CDLL and required symbol verification so any error
     logs once and cleanly falls back to PyTorch/Triton.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch

_IS_SM103A: Optional[bool] = None
_CU_TREE_SHA256: Optional[str] = None
_MANIFEST_CACHE: Dict[str, Optional[dict]] = {}
_LIB_CACHE: Dict[Tuple[str, Tuple[str, ...]], Optional[ctypes.CDLL]] = {}
_WARNED: set[str] = set()

KERNELS_ROOT = Path(__file__).resolve().parent
DEFAULT_PREBUILT_KERNELS_DIR = "/root/shared_data/zhoujunwei/qwen38/libs/qwen38-sm103a-kernels-by-sha"
_DISABLE_TOKENS = frozenset({"", "none", "off", "0", "disable", "disabled"})

# Canonical mapping from every prebuilt sm_103a .so basename to its relative .cu source under miles/kernels/
KERNEL_CU_SOURCES: Dict[str, str] = {
    "lib_qsa_fwd.so": "attention/qsa/cuda/qsa_fwd_tcgen05.cu",
    "lib_qsa_dq.so": "attention/qsa/cuda/qsa_bwd_dq.cu",
    "lib_qsa_dkdv.so": "attention/qsa/cuda/qsa_bwd_dkdv.cu",
    "lib_qsa_dkdv_v3.so": "attention/qsa/cuda/qsa_bwd_dkdv_v3.cu",
    "lib_qsa_dkdv_splitq.so": "attention/qsa/cuda/qsa_bwd_dkdv_splitq.cu",
    "lib_qsa_indexer_topk.so": "attention/qsa/cuda/qsa_indexer_topk.cu",
    "lib_qsa_mark_v2.so": "attention/qsa/cuda/qsa_mark_v2.cu",
    "lib_hc_fused_cuda.so": "hyper_connection/hc_fused_cuda.cu",
    "lib_gdn_conv1d_split_qkv.so": "gdn_conv/gdn_conv1d_split_qkv_cuda.cu",
    "lib_gdn_layout_cuda.so": "gdn_layout/gdn_layout_cuda.cu",
    "lib_gdn_rms_norm_gated.so": "gdn_norm/gdn_rms_norm_gated_cuda.cu",
    "lib_fused_rope_thd_cuda.so": "rope/fused_rope_thd_cuda.cu",
    "lib_qsa_gqa_tp_cuda.so": "qsa_gqa_tp/qsa_gqa_tp_cuda.cu",
    "lib_moe_topk512.so": "moe_router/moe_topk512_fp32.cu",
    "lib_router_split_hilo.so": "moe_router/router_split_hilo.cu",
    "lib_moe_chunk_sort.so": "moe_router/moe_chunk_sort.cu",
    "lib_shared_expert_gate_cuda.so": "moe_router/shared_expert_gate_cuda.cu",
    "lib_tp_last_dim_pack.so": "moe_router/tp_last_dim_pack.cu",
    "lib_moe_weighted_swiglu.so": "moe_swiglu/moe_weighted_swiglu_cuda.cu",
}


def _warn_once(key: str, msg: str) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[MILES-KERNELS] {msg} (pid={os.getpid()})", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_cu_tree_sha256(kernels_root: Optional[Path] = None) -> str:
    """Deterministic SHA256 over all 19 .cu sources and build_sm103a_kernels.sh."""
    global _CU_TREE_SHA256
    if kernels_root is None and _CU_TREE_SHA256 is not None:
        return _CU_TREE_SHA256
    root = kernels_root or KERNELS_ROOT
    h = hashlib.sha256()
    for so_name in sorted(KERNEL_CU_SOURCES):
        rel_cu = KERNEL_CU_SOURCES[so_name]
        cu_path = root / rel_cu
        digest = sha256_file(cu_path) if cu_path.is_file() else "MISSING"
        h.update(f"{so_name}:{rel_cu}:{digest}\n".encode("utf-8"))
    build_sh = root / "build_sm103a_kernels.sh"
    b_digest = sha256_file(build_sh) if build_sh.is_file() else "MISSING"
    h.update(f"build_sm103a_kernels.sh:{b_digest}\n".encode("utf-8"))
    out = h.hexdigest()
    if kernels_root is None:
        _CU_TREE_SHA256 = out
    return out


def cu_tree_sha16(kernels_root: Optional[Path] = None) -> str:
    return compute_cu_tree_sha256(kernels_root)[:16]


def is_sm103a() -> bool:
    """Return True iff the current CUDA device is Blackwell B300 (compute capability 10.3)."""
    global _IS_SM103A
    if _IS_SM103A is None:
        try:
            _IS_SM103A = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
        except Exception:
            _IS_SM103A = False
    return _IS_SM103A


def reset_kernel_so_cache() -> None:
    """Clear cached arch/manifest/dlopen state (for unit tests)."""
    global _IS_SM103A, _CU_TREE_SHA256
    _IS_SM103A = None
    _CU_TREE_SHA256 = None
    _MANIFEST_CACHE.clear()
    _LIB_CACHE.clear()
    _WARNED.clear()


def resolve_kernel_so(local_path: Path) -> Optional[Path]:
    """Resolve a prebuilt sm_103a CUDA kernel .so without falling through explicit env overrides.

    Priority:
      1. Local in-repo build alongside .cu source (only if present)
      2. If MILES_PREBUILT_KERNELS_DIR is set in os.environ:
         - If value is in {"", "none", "off", "0", "disable", "disabled"}: DO NOT check CPFS default.
         - Otherwise check <env_dir>/<cu_tree_sha16>/<name> then <env_dir>/<name>. Never fall through to default.
      3. If MILES_PREBUILT_KERNELS_DIR is NOT set in os.environ:
         - Check <DEFAULT_PREBUILT_KERNELS_DIR>/<cu_tree_sha16>/<name>.
    """
    if local_path.is_file():
        return local_path
    tree_id = cu_tree_sha16()
    if "MILES_PREBUILT_KERNELS_DIR" in os.environ:
        raw = os.environ["MILES_PREBUILT_KERNELS_DIR"].strip()
        if raw.lower() in _DISABLE_TOKENS:
            return None
        base = Path(raw)
        versioned = base / tree_id / local_path.name
        if versioned.is_file():
            return versioned
        flat = base / local_path.name
        if flat.is_file():
            return flat
        return None
    cpfs_cand = Path(DEFAULT_PREBUILT_KERNELS_DIR) / tree_id / local_path.name
    if cpfs_cand.is_file():
        return cpfs_cand
    return None


def find_kernel_so(local_path: Path) -> Path:
    """Backward-compatible wrapper returning a Path (non-existent local_path when unresolved)."""
    resolved = resolve_kernel_so(local_path)
    return resolved if resolved is not None else local_path


def _load_manifest(so_dir: Path) -> Optional[dict]:
    key = str(so_dir)
    if key in _MANIFEST_CACHE:
        return _MANIFEST_CACHE[key]
    mpath = so_dir / "MANIFEST.json"
    if not mpath.is_file():
        _MANIFEST_CACHE[key] = None
        return None
    try:
        doc = json.loads(mpath.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or not isinstance(doc.get("kernels"), dict):
            doc = None
    except Exception:
        doc = None
    _MANIFEST_CACHE[key] = doc
    return doc


def _verify_so_against_manifest(so_path: Path, cu_source_path: Optional[Path]) -> bool:
    """Fail-closed verification of .so SHA256, live .cu source SHA256, arch, and CUDA major ABI."""
    if os.environ.get("MILES_ALLOW_UNVERIFIED_SO", "0") == "1":
        return True
    manifest = _load_manifest(so_path.parent)
    if manifest is None:
        _warn_once(f"no_manifest:{so_path.parent}", f"Missing/invalid MANIFEST.json in {so_path.parent}; refusing unverified .so {so_path.name}")
        return False
    if manifest.get("arch") != "sm_103a":
        _warn_once(f"bad_arch:{so_path}", f"Manifest arch {manifest.get('arch')!r} != 'sm_103a' for {so_path.name}")
        return False
    runtime_cuda = getattr(torch.version, "cuda", None)
    manifest_cuda_major = manifest.get("cuda_major")
    if runtime_cuda and manifest_cuda_major is not None:
        try:
            rt_major = int(str(runtime_cuda).split(".")[0])
            if int(manifest_cuda_major) != rt_major:
                _warn_once(
                    f"bad_cuda:{so_path}",
                    f"CUDA ABI mismatch for {so_path.name}: manifest={manifest_cuda_major}, runtime={rt_major}",
                )
                return False
        except Exception:
            pass
    entry = manifest["kernels"].get(so_path.name)
    if not isinstance(entry, dict):
        _warn_once(f"missing_entry:{so_path}", f"MANIFEST.json missing kernel entry for {so_path.name}")
        return False
    expected_so_sha = entry.get("so_sha256")
    expected_cu_sha = entry.get("cu_sha256")
    if not isinstance(expected_so_sha, str) or len(expected_so_sha) != 64:
        _warn_once(f"bad_so_sha:{so_path}", f"Invalid so_sha256 in MANIFEST.json for {so_path.name}")
        return False
    # Check live .cu source SHA256 to guarantee .so matches current source tree
    if cu_source_path is None and so_path.name in KERNEL_CU_SOURCES:
        cu_source_path = KERNELS_ROOT / KERNEL_CU_SOURCES[so_path.name]
    if cu_source_path is not None and cu_source_path.is_file():
        if not isinstance(expected_cu_sha, str) or len(expected_cu_sha) != 64:
            _warn_once(f"bad_cu_sha:{so_path}", f"Missing cu_sha256 in MANIFEST.json for {so_path.name}")
            return False
        try:
            live_cu_sha = sha256_file(cu_source_path)
        except OSError as exc:
            _warn_once(f"read_cu:{so_path}", f"Cannot read .cu source {cu_source_path}: {exc}")
            return False
        if live_cu_sha != expected_cu_sha:
            _warn_once(
                f"stale_so:{so_path}",
                f"Stale .so rejected for {so_path.name}: live .cu sha256 {live_cu_sha[:12]} != manifest {expected_cu_sha[:12]}; falling back",
            )
            return False
    try:
        actual_so_sha = sha256_file(so_path)
    except OSError as exc:
        _warn_once(f"read_so:{so_path}", f"Cannot read .so {so_path}: {exc}; falling back")
        return False
    if actual_so_sha != expected_so_sha:
        _warn_once(
            f"corrupt_so:{so_path}",
            f"Corrupt/tampered .so rejected for {so_path.name}: actual sha256 {actual_so_sha[:12]} != manifest {expected_so_sha[:12]}; falling back",
        )
        return False
    return True


def _stage_to_dev_shm(so_path: Path, expected_sha: str) -> Path:
    """Atomically stage verified .so to node-local /dev/shm to avoid CPFS mmap storms & SIGBUS."""
    if os.environ.get("MILES_STAGE_SO_TO_SHM", "1") != "1":
        return so_path
    shm_root = Path("/dev/shm")
    if not shm_root.is_dir() or not os.access(shm_root, os.W_OK):
        return so_path
    try:
        if str(so_path).startswith("/dev/shm/"):
            return so_path
        stage_dir = shm_root / "miles-sm103a-kernels" / expected_sha[:16]
        stage_dir.mkdir(parents=True, exist_ok=True)
        dst = stage_dir / so_path.name
        if dst.is_file():
            try:
                if sha256_file(dst) == expected_sha:
                    return dst
            except OSError:
                pass
        data = so_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha:
            return so_path
        fd, tmp_name = tempfile.mkstemp(prefix=f".{so_path.name}.", dir=str(stage_dir))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp_name, 0o444)
            os.replace(tmp_name, dst)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return so_path
        return dst
    except Exception:
        return so_path


def load_kernel_so(
    local_so_path: Path,
    *,
    cu_source_path: Optional[Path] = None,
    required_symbols: Sequence[str] = (),
    tag: str = "",
    require_sm103a: bool = True,
) -> Optional[ctypes.CDLL]:
    """Safely resolve, verify (SHA256/.cu/ABI), stage to /dev/shm, dlopen, and check symbols.

    Returns ctypes.CDLL on success or None on any failure (never raises).
    """
    if require_sm103a and not is_sm103a():
        return None
    so_path = resolve_kernel_so(local_so_path)
    if so_path is None:
        return None
    cache_key = (str(so_path), tuple(required_symbols))
    if cache_key in _LIB_CACHE:
        return _LIB_CACHE[cache_key]
    if not _verify_so_against_manifest(so_path, cu_source_path):
        _LIB_CACHE[cache_key] = None
        return None
    manifest = _load_manifest(so_path.parent)
    expected_sha = (
        manifest["kernels"][so_path.name]["so_sha256"]
        if manifest and so_path.name in manifest.get("kernels", {})
        else sha256_file(so_path)
    )
    load_path = _stage_to_dev_shm(so_path, expected_sha)
    try:
        lib = ctypes.CDLL(str(load_path))
        for sym in required_symbols:
            if not hasattr(lib, sym):
                raise AttributeError(f"missing required symbol {sym!r} in {so_path.name}")
    except Exception as exc:
        _warn_once(f"dlopen_fail:{so_path}", f"Failed to load {so_path.name} ({exc!r}); falling back to PyTorch/Triton")
        _LIB_CACHE[cache_key] = None
        return None
    _LIB_CACHE[cache_key] = lib
    if tag:
        _warn_once(f"loaded:{so_path}", f"[{tag}] Loaded verified sm_103a kernel {so_path.name} (sha={expected_sha[:12]}, path={load_path})")
    return lib
