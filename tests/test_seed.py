import random

import numpy as np
import torch

from adv_platform.utils.seed import capture_rng_state, restore_rng_state, seed_everything


def _draw() -> tuple[float, float, torch.Tensor]:
    return random.random(), float(np.random.random()), torch.rand((3,))


def test_seed_and_restore_reproduce_all_cpu_rngs() -> None:
    seed_everything(37)
    saved = capture_rng_state()
    expected = _draw()
    for reset in (lambda: seed_everything(37), lambda: restore_rng_state(saved)):
        _draw()
        reset()
        actual = _draw()
        assert actual[:2] == expected[:2]
        torch.testing.assert_close(actual[2], expected[2])
