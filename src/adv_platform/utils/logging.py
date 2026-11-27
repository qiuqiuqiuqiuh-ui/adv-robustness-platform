"""Structured JSONL logging to a file and its console."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonlLogger:
    """Append one JSON object per event to the file and optional stdout."""

    def __init__(self, path: str | Path, *, console: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.console = console

    def log(self, event: str, **fields: Any) -> None:
        """Append a timestamped, JSON-serializable event."""
        record = {**fields, "event": event, "timestamp": datetime.now(timezone.utc).isoformat()}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        if self.console:
            print(line, flush=True)
