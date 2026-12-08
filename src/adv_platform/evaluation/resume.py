"""Integrity-checked, atomic snapshots for sequential batch evaluation."""

import hashlib
import io
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch

_MAGIC = b"ADV_EVALUATION_STATE_V1\n"


class EvaluationPaused(RuntimeError):
    """A requested batch limit was reached after a durable checkpoint."""

    def __init__(self, completed: int, total: int, path: Path) -> None:
        self.completed, self.total, self.path = completed, total, path
        super().__init__(f"Evaluation paused: {completed}/{total} samples; resume from {path}")


def save_evaluation_state(path: Path, state: dict[str, Any]) -> None:
    """Flush a restricted tensor/primitive payload and replace its sibling atomically."""
    buffer = io.BytesIO()
    torch.save(state, buffer)
    payload = buffer.getvalue()
    content = _MAGIC + hashlib.sha256(payload).hexdigest().encode("ascii") + b"\n" + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile("wb", dir=path.parent, prefix=f".{path.name}-", delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_evaluation_state(path: Path) -> dict[str, Any]:
    """Verify bytes before restricted weights-only loading on CPU."""
    content = path.read_bytes()
    if not content.startswith(_MAGIC):
        raise ValueError("Invalid evaluation checkpoint header")
    checksum, separator, payload = content[len(_MAGIC):].partition(b"\n")
    if not separator or checksum != hashlib.sha256(payload).hexdigest().encode("ascii"):
        raise ValueError("Evaluation checkpoint checksum mismatch")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema_version") != 1:
        raise ValueError("Invalid evaluation checkpoint schema")
    return state
