"""Append-only JSON Lines session log (FR52)."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class SessionLog:
    """Every prompt, tool call, request, rejection, finding, draft, validation outcome,
    report and record transition is appended as one JSON object per line."""

    def __init__(self, path: Path | None, flush_interval_s: float = 1.0) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._seq = 0
        self._last_flush = 0.0
        self._flush_interval = flush_interval_s
        self._memory: list[dict] = []
        self._fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8")

    def append(self, event: str, **data: Any) -> dict:
        with self._lock:
            self._seq += 1
            entry = {
                "seq": self._seq,
                "wall": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "mono": time.monotonic(),
                "event": event,
                **data,
            }
            if self._fh is None:
                self._memory.append(entry)
            else:
                self._fh.write(json.dumps(entry, default=_jsonable) + "\n")
                now = time.monotonic()
                if now - self._last_flush >= self._flush_interval:
                    self._fh.flush()
                    self._last_flush = now
            return entry

    def flush(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None

    def entries(self, event: str | None = None, tail: int | None = None) -> list[dict]:
        self.flush()
        items = list(read_log(self.path)) if self.path is not None else list(self._memory)
        if event is not None:
            items = [e for e in items if e["event"] == event]
        return items[-tail:] if tail else items


def read_log(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)
