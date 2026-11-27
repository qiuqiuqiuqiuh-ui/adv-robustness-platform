"""Experiment seeding and checkpoint-safe global RNG state."""

import random
from typing import Any, TypedDict

import numpy as np
import torch
from torch import Tensor


class RNGState(TypedDict):
    """Python/NumPy state and CPU/CUDA torch RNG byte tensors."""

    python: tuple[Any, ...]
    numpy: tuple[str, list[int], int, int, float]
    torch: Tensor
    cuda: list[Tensor]


def seed_everything(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch and optionally enable deterministic kernels."""
    if not 0 <= seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False


def capture_rng_state() -> RNGState:
    """Capture global RNG states using weights-only checkpoint-compatible values."""
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (algorithm, keys.tolist(), position, has_gauss, cached_gaussian),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: RNGState) -> None:
    """Restore Python, NumPy and CPU torch RNG and available CUDA devices."""
    algorithm, keys, position, has_gauss, cached_gaussian = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), position, has_gauss,
                         cached_gaussian))
    torch.random.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available():
        for index, value in enumerate(state["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(value.cpu(), index)
