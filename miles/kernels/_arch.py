"""Runtime GPU architecture check for sm_103a prebuilt CUDA kernels."""

import torch

_IS_SM103A = None


def is_sm103a() -> bool:
    """Return True iff CUDA is available and current device is Blackwell B300 (sm_103a / cc 10.3)."""
    global _IS_SM103A
    if _IS_SM103A is None:
        try:
            _IS_SM103A = torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 3)
        except Exception:
            _IS_SM103A = False
    return _IS_SM103A
