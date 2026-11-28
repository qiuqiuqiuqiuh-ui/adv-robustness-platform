"""Offline classifier robustness probes and their configuration factory."""

from collections.abc import Mapping
from typing import Any

from adv_platform.attacks.autoattack import AutoAttackWrapper
from adv_platform.attacks.base import BaseAttack
from adv_platform.attacks.gradient import FGSM, PGD

__all__ = ["FGSM", "PGD", "AutoAttackWrapper", "BaseAttack", "build_attack"]


def build_attack(cfg: Mapping[str, Any]) -> BaseAttack:
    """Build a configured probe named fgsm, pgd or autoattack without mutating cfg."""
    arguments = dict(cfg)
    name = arguments.pop("name", None)
    constructors = {"fgsm": FGSM, "pgd": PGD, "autoattack": AutoAttackWrapper}
    if not isinstance(name, str) or name.lower() not in constructors:
        raise ValueError(f"Unsupported attack {name!r}; choose fgsm, pgd, or autoattack")
    return constructors[name.lower()](**arguments)
