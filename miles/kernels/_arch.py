"""Runtime GPU architecture guard & prebuilt .so locator for sm_103a CUDA kernels."""

import os
from pathlib import Path

import torch

_IS_SM103A = None
DEFAULT_PREBUILT_KERNELS_DIR = "/root/shared_data/zhoujunwei/qwen38/libs/qwen38-sm103a-kernels"


def is_sm103a() -> bool:
    """Return True iff CUDA is available and current device is Blackwell B300 (sm_103a / cc 10.3)."""
    global _IS_SM103A
    if _IS_SM103A is None:
        try:
            _IS_SM103A = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
        except Exception:
            _IS_SM103A = False
    return _IS_SM103A


def find_kernel_so(local_path: Path) -> Path:
    """Resolve a prebuilt sm_103a CUDA kernel .so:
    1. Local in-repo build (alongside the .cu source)
    2. MILES_PREBUILT_KERNELS_DIR environment variable override
    3. Shared CPFS prebuilt directory (DEFAULT_PREBUILT_KERNELS_DIR)
    Returns local_path if none exist so callers can uniformly check `.is_file()`.
    """
    if local_path.is_file():
        return local_path
    env_dir = os.environ.get("MILES_PREBUILT_KERNELS_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir) / local_path.name
        if cand.is_file():
            return cand
    cpfs_cand = Path(DEFAULT_PREBUILT_KERNELS_DIR) / local_path.name
    if cpfs_cand.is_file():
        return cpfs_cand
    return local_path
