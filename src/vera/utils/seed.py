"""Deterministic CPU seeding and RNG state capture/restoration for VERA."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set Python, NumPy, and PyTorch CPU random seeds."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def get_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch RNG states for checkpointing."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch RNG states from a checkpoint dict."""
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch" in state and state["torch"] is not None:
        torch_state = state["torch"]
        if not isinstance(torch_state, torch.Tensor):
            torch_state = torch.as_tensor(torch_state, dtype=torch.uint8)
        elif torch_state.dtype != torch.uint8:
            torch_state = torch_state.to(dtype=torch.uint8)
        torch.set_rng_state(torch_state.cpu())
