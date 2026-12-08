"""Write-once store of findings and runs (SQLite; in memory when no path is given)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Callable, Protocol

from fg.schemas import Finding, RunResult

Listener = Callable[[Finding], None]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, t0 REAL, t1 REAL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS findings (
    finding_id TEXT PRIMARY KEY, run_id TEXT, component TEXT, verdict TEXT, t1 REAL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS deliveries (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, prompt_token TEXT, role TEXT, run_id TEXT, finding_id TEXT);
CREATE INDEX IF NOT EXISTS findings_component ON findings (component, t1);
CREATE INDEX IF NOT EXISTS deliveries_token ON deliveries (prompt_token);
"""


class IFindingsStore(Protocol):
    def put(self, f: Finding) -> bool: ...
    def get(self, finding_id: str) -> Finding | None: ...
    def by_component(self, component: str, since: float | None = None) -> list[Finding]: ...


class FindingsStore:
    """Findings are immutable and content-addressed: storing the same finding twice is a
    no-op. Each delivery (a run returned for a prompt) is recorded separately, so the
    findings of a prompt can be listed in the order in which they were produced."""

    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path) if path else ":memory:", check_same_thread=False)
        self._lock = threading.RLock()
        self._listeners: list[Listener] = []
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)

    def subscribe(self, listener: Listener) -> None:
        """Listeners are called for every delivered finding, after it is stored."""
        self._listeners.append(listener)

    # ---- write path ------------------------------------------------------------------
    def put(self, f: Finding) -> bool:
        """Store one finding; False if it was already there (same inputs, same result)."""
        with self._lock, self._db:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO findings VALUES (?, ?, ?, ?, ?, ?)",
                (f.finding_id, f.run_id, f.component, f.verdict.value, f.t1, f.model_dump_json()),
            )
            return cur.rowcount > 0

    def put_run(self, result: RunResult, prompt_token: str | None = None, role: str = "") -> None:
        with self._lock, self._db:
            header = result.model_dump(mode="json", exclude={"findings"})
            header["finding_ids"] = [f.finding_id for f in result.findings]
            self._db.execute("INSERT OR IGNORE INTO runs VALUES (?, ?, ?, ?)",
                             (result.run_id, result.t0, result.t1, json.dumps(header)))
            for f in result.findings:
                self.put(f)
                self._db.execute(
                    "INSERT INTO deliveries (prompt_token, role, run_id, finding_id) VALUES (?, ?, ?, ?)",
                    (prompt_token, role, result.run_id, f.finding_id),
                )
        for f in result.findings:
            for listener in self._listeners:
                listener(f)

    # ---- read path -------------------------------------------------------------------
    def get(self, finding_id: str) -> Finding | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM findings WHERE finding_id = ?", (finding_id,)).fetchone()
        return Finding.model_validate_json(row[0]) if row else None

    def run(self, run_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT body FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def by_component(self, component: str, since: float | None = None) -> list[Finding]:
        with self._lock:
            rows = self._db.execute(
                "SELECT body FROM findings WHERE component = ? AND t1 >= ? ORDER BY t1, finding_id",
                (component, float("-inf") if since is None else since),
            ).fetchall()
        return [Finding.model_validate_json(r[0]) for r in rows]

    def by_prompt(self, prompt_token: str) -> list[Finding]:
        """Findings delivered for a prompt, oldest first; a finding delivered twice is
        listed at its latest delivery."""
        with self._lock:
            rows = self._db.execute(
                "SELECT f.finding_id, f.body FROM deliveries d JOIN findings f USING (finding_id) "
                "WHERE d.prompt_token = ? ORDER BY d.seq", (prompt_token,),
            ).fetchall()
        latest: dict[str, str] = {}
        for finding_id, body in rows:
            latest.pop(finding_id, None)
            latest[finding_id] = body
        return [Finding.model_validate_json(body) for body in latest.values()]

    def runs_of_prompt(self, prompt_token: str) -> list[str]:
        with self._lock:
            rows = self._db.execute(
                "SELECT run_id, MIN(seq) FROM deliveries WHERE prompt_token = ? GROUP BY run_id ORDER BY 2",
                (prompt_token,),
            ).fetchall()
        return [r[0] for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM findings").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()
