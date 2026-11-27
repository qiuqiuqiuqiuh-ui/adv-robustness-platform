"""YAML configuration and the shared train/evaluate CLI."""

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read one YAML mapping with string keys from disk."""
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not all(isinstance(key, str) for key in config):
        raise ValueError(f"Expected a YAML mapping with string keys in {path}")
    return config


def build_parser(description: str) -> argparse.ArgumentParser:
    """Define switches shared by the train and evaluate entry points."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--resume", metavar="AUTO_OR_PATH")
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:<index>")
    parser.add_argument("--seed", type=int)
    return parser


def apply_cli_overrides(config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Copy config and override its common keys and paths from nonempty CLI options."""
    effective = deepcopy(config)
    paths = effective.setdefault("paths", {})
    if not isinstance(paths, dict):
        raise ValueError("paths must be a YAML mapping")
    for field, default in {
        "data_dir": "data",
        "checkpoint_dir": "outputs/checkpoints",
        "log_dir": "outputs/logs",
        "report_dir": "outputs/reports",
    }.items():
        override = getattr(args, field)
        paths[field] = str(resolve_path(override if override is not None else paths.get(field, default)))
    for field, default in {"device": "auto", "seed": 42, "resume": None}.items():
        override = getattr(args, field)
        effective[field] = override if override is not None else effective.get(field, default)
    return effective


def resolve_path(value: str | Path) -> Path:
    """Resolve paths relative to the invocation working directory and expand ~."""
    return Path(value).expanduser().resolve()


def resolve_device(value: str) -> torch.device:
    """Resolve 'auto' and reject a requested CUDA device when CUDA is unavailable."""
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"Requested {device} but CUDA is unavailable")
    return device
