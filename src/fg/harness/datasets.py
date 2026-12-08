"""Importers of recorded datasets into the native episode format.

A dataset is a class registered with ``@plugin("dataset", name)``; its column layout is a
YAML file, so a re-export of the dataset with other column names needs no code change.
Only the low-dimensional columns are read (remote files are read with range requests),
so an episode of the full Humanoid Everyday recordings costs seconds, not its 130 MB.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import yaml
from importlib import resources

from fg.core.config import load_topology, load_yaml
from fg.core.episodes import write_episode
from fg.core.plugins import plugin, registry
from fg.core.telemetry import StreamSpec


def load_layout(ref: str) -> dict:
    """A packaged layout by dataset name, or any YAML file by path."""
    path = Path(ref).expanduser()
    if path.suffix in (".yaml", ".yml") and path.exists():
        return load_yaml(path)
    return yaml.safe_load(resources.files("fg.config").joinpath(f"dataset_{ref}.yaml").read_text(encoding="utf-8"))


@plugin("dataset", "humanoid_everyday")
class LeRobotParquetDataset:
    """LeRobot v2 layout: ``meta/info.json``, ``meta/episodes.jsonl``, ``meta/tasks.jsonl``
    and one parquet file per episode. ``root`` is a local copy of the dataset; without it
    the files are read from the Hugging Face Hub repository named in the layout."""

    def __init__(self, layout: dict, root: Path | str | None = None) -> None:
        self.layout = layout
        self.root = Path(root).expanduser() if root else None
        self._fs = None
        self._info: dict | None = None

    # ---- file access ---------------------------------------------------------------------
    def _open(self, relative: str):
        if self.root is not None:
            return open(self.root / relative, "rb")
        if self._fs is None:
            try:
                from huggingface_hub import HfFileSystem
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError("reading from the Hugging Face Hub needs: pip install 'faultguard-g1[datasets]'") from exc
            self._fs = HfFileSystem()
        return self._fs.open(f"datasets/{self.layout['repo']}/{relative}", "rb")

    def _jsonl(self, relative: str) -> list[dict]:
        with self._open(relative) as fh:
            return [json.loads(line) for line in fh.read().decode("utf-8").splitlines() if line.strip()]

    @property
    def info(self) -> dict:
        if self._info is None:
            with self._open("meta/info.json") as fh:
                self._info = json.loads(fh.read().decode("utf-8"))
        return self._info

    # ---- catalogue -----------------------------------------------------------------------
    def episodes(self, *, min_s: float = 0.0, max_s: float | None = None, task: str | None = None) -> list[dict]:
        """Episodes of the layout's robot type, with task and duration."""
        tasks = {t["task_index"]: t for t in self._jsonl("meta/tasks.jsonl")}
        fps = float(self.info.get("fps", self.layout.get("rate", 30.0)))
        wanted = self.layout.get("robot_type")
        out = []
        for e in self._jsonl("meta/episodes.jsonl"):
            if wanted and e.get("robot_type", wanted) != wanted:
                continue
            duration = e["length"] / fps
            t = tasks.get((e.get("tasks") or [None])[0], {})
            name = t.get("task", "")
            if duration < min_s or (max_s is not None and duration > max_s):
                continue
            if task and task.lower() not in name.lower():
                continue
            out.append({"index": e["episode_index"], "duration_s": round(duration, 2), "task": name,
                        "instruction": e.get("instruction") or t.get("description", "")})
        return out

    # ---- one episode ---------------------------------------------------------------------
    def read(self, index: int) -> dict[str, tuple[StreamSpec, np.ndarray, np.ndarray]]:
        import pyarrow.parquet as pq

        layout = self.layout
        topology = load_topology(layout.get("topology", "g1"))
        columns = {layout["timestamp"]}
        for spec in layout["streams"].values():
            columns.update(spec.get("columns") or [spec["column"]])
        relative = self.info["data_path"].format(episode_chunk=index // int(self.info.get("chunks_size", 1000)),
                                                 episode_index=index)
        with self._open(relative) as fh:
            parquet = pq.ParquetFile(fh)
            present = [c for c in columns if c in parquet.schema_arrow.names]
            table = parquet.read(columns=present)
        data = {name: table[name].to_pylist() for name in present}
        ts = np.asarray(data[layout["timestamp"]], dtype=np.float64)
        streams: dict[str, tuple[StreamSpec, np.ndarray, np.ndarray]] = {}
        for sid, spec in layout["streams"].items():
            info = topology.streams.get(sid)
            if info is None:
                continue
            names = spec.get("columns") or [spec["column"]]
            if any(n not in data for n in names):
                continue  # a lighter export of the dataset: the stream is simply not recorded
            values = np.hstack([_matrix(data[n], spec.get("reading")) for n in names])
            if "index" in spec:
                values = values[:, spec["index"][0]:spec["index"][1]]
            if values.shape != (ts.shape[0], len(info.channels)):
                raise ValueError(f"episode {index}: stream {sid} has shape {values.shape}, "
                                 f"the topology expects {len(info.channels)} channels")
            streams[sid] = (StreamSpec(sid, info.rate, info.channels, "samples"), ts, values)
        return streams


def _matrix(rows: list[Any], reading: int | None) -> np.ndarray:
    """Rows of a list column as a float matrix; missing entries become NaN."""
    if reading is not None:  # list of per-sensor lists: keep one reading of each sensor
        rows = [[(s[reading] if s is not None and len(s) > reading and s[reading] is not None else np.nan)
                 for s in (row or [])] for row in rows]
    width = max((len(r) for r in rows if r is not None), default=0)
    out = np.full((len(rows), width), np.nan)
    for i, row in enumerate(rows):
        if row is not None:
            out[i, :len(row)] = [np.nan if v is None else v for v in row]
    return out


def episode_name(dataset: str, index: int) -> str:
    return f"{dataset}/ep-{index:06d}"


def fetch(episodes_dir: Path, dataset: str = "humanoid_everyday", *, layout: str | None = None,
          root: Path | str | None = None, indices: Iterable[int] | None = None, limit: int = 10,
          min_s: float = 20.0, max_s: float | None = None, task: str | None = None,
          spread: bool = True, progress=None) -> list[dict]:
    """Import episodes into ``episodes_dir/<dataset>/ep-<index>``; returns their metadata.

    Without explicit ``indices`` the episodes are chosen among those matching the filters;
    ``spread`` takes them evenly over the tasks instead of the first ones."""
    spec = load_layout(layout or dataset)
    source = registry.create("dataset", spec.get("dataset", dataset), spec, root)
    listing = source.episodes(min_s=min_s if indices is None else 0.0, max_s=max_s, task=task)
    by_index = {e["index"]: e for e in listing}
    if indices is not None:
        chosen = [by_index.get(i, {"index": i, "task": "", "instruction": "", "duration_s": None}) for i in indices]
    elif spread and limit < len(listing):
        step = len(listing) / limit
        chosen = [listing[int(k * step)] for k in range(limit)]
    else:
        chosen = listing[:limit]
    done = []
    for entry in chosen:
        name = episode_name(spec.get("dataset", dataset), entry["index"])
        target = Path(episodes_dir) / name
        if not (target / "meta.json").exists():
            streams = source.read(entry["index"])
            write_episode(target, {"episode": name, "dataset": spec.get("dataset", dataset),
                                   "source": str(root) if root else spec.get("repo"), "robot": spec.get("robot_type"),
                                   "task": entry["task"], "instruction": entry["instruction"],
                                   "nominal": True}, streams)
        done.append({**entry, "episode": name})
        if progress:
            progress(done[-1])
    return done
