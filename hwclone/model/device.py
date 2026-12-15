"""Shared device policy for local and headless inference."""

import os


def select_device(requested: str = "auto") -> str:
    import torch

    if requested == "auto":
        requested = os.getenv("HWCLONE_DEVICE", "auto")
    if requested == "cpu":
        return "cpu"
    if requested != "auto" and torch.device(requested).type != "cuda":
        raise ValueError("Use auto, cpu or cuda[:index] for HWCLONE_DEVICE")
    target = "cuda" if requested == "auto" else requested
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(target)
        # Pascal consumer cards (6.1) can also run sm_60 kernels.
        if any(f"sm_{major}{i}" in torch.cuda.get_arch_list() for i in range(minor + 1)):
            return target
    if requested != "auto":
        raise ValueError(f"{target} is unavailable or unsupported by this PyTorch build")
    return "cpu"
