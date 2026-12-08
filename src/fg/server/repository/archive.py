"""Snapshots of the runs of a session: what the evidence view plots, and what makes a
run replayable (DD 2.7.5)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

from fg.core.snapshot import Snapshot


class SnapshotArchive:
    def __init__(self, directory: Path | None, keep: int = 200, cache: int = 4) -> None:
        self.directory = directory
        self.keep = keep
        self._cache: OrderedDict[str, Snapshot] = OrderedDict()
        self._cache_size = cache if directory is not None else keep
        self._lock = threading.Lock()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def path(self, run_id: str) -> Path | None:
        return None if self.directory is None else self.directory / f"{run_id}.npz"

    def save(self, run_id: str, snapshot: Snapshot) -> None:
        with self._lock:
            self._remember(run_id, snapshot)
            path = self.path(run_id)
            if path is None or path.exists():  # content-addressed: same run, same snapshot
                return
            snapshot.save(path)
            self._prune()

    def load(self, run_id: str) -> Snapshot | None:
        with self._lock:
            if run_id in self._cache:
                self._cache.move_to_end(run_id)
                return self._cache[run_id]
            path = self.path(run_id)
            if path is None or not path.exists():
                return None
            snapshot = Snapshot.load(path)
            self._remember(run_id, snapshot)
            return snapshot

    def _remember(self, run_id: str, snapshot: Snapshot) -> None:
        self._cache[run_id] = snapshot
        self._cache.move_to_end(run_id)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _prune(self) -> None:
        files = sorted(self.directory.glob("run-*.npz"), key=lambda p: (p.stat().st_mtime, p.name))
        for old in files[: max(0, len(files) - self.keep)]:
            old.unlink(missing_ok=True)
