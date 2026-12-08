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
from fg.core.episodes import frames_folder, has_frames, register_frames, write_episode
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
            # the task's own description: the per-episode "instruction" of this dataset is the
            # same sentence for every episode
            out.append({"index": e["episode_index"], "duration_s": round(duration, 2), "task": name,
                        "instruction": t.get("description") or e.get("instruction", "")})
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


    # ---- camera images ------------------------------------------------------------------
    def read_frames(self, index: int, episode_dir: Path, t0: float = 0.0) -> list[StreamSpec]:
        """Extract the images of the layout's frame streams from the episode's video into
        ``episode_dir`` and register them. Returns the streams written."""
        import subprocess
        import tempfile

        wanted = self.layout.get("frames") or {}
        template = self.info.get("video_path")
        if not wanted or not template:
            return []
        topology = load_topology(self.layout.get("topology", "g1"))
        relative = template.format(episode_chunk=index // int(self.info.get("chunks_size", 1000)), episode_index=index)
        done = []
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "episode.mp4"
            with self._open(relative) as fh:
                video.write_bytes(fh.read())
            for sid, spec in wanted.items():
                info = topology.streams.get(sid)
                if info is None:
                    continue
                keep = Path(episode_dir) / "video"
                keep.mkdir(parents=True, exist_ok=True)
                (keep / f"{sid}.mp4").write_bytes(video.read_bytes())  # the viewer plays it in real time
                fps = float(spec.get("fps", 2.0))
                folder = frames_folder(episode_dir, sid)
                folder.mkdir(parents=True, exist_ok=True)
                for old in folder.glob("*.jpg"):
                    old.unlink()
                run = subprocess.run(
                    [ffmpeg_exe(), "-v", "error", "-y", "-i", str(video),
                     "-vf", f"fps={fps},scale={int(spec.get('width', 480))}:-2",
                     "-q:v", str(int(spec.get("quality", 4))), "-start_number", "0", str(folder / "%06d.jpg")],
                    capture_output=True, text=True)
                if run.returncode != 0:
                    raise RuntimeError(f"episode {index}: ffmpeg could not read the video: {run.stderr.strip()[:300]}")
                files = sorted(f.name for f in folder.glob("*.jpg"))
                stream = StreamSpec(sid, fps, (), "frames")
                # the fps filter keeps the picture nearest to k / fps
                register_frames(episode_dir, stream, [t0 + k / fps for k in range(len(files))], files)
                done.append(stream)
        return done


def _read_depth(self, index: int, episode_dir: Path) -> dict | None:
    """Depth images of the episode, reduced in rate and size, as ``depth/camera.npz``
    (``src_ts`` and ``mm``: uint16 millimetres, 0 = no reading)."""
    import pyarrow.parquet as pq

    spec = self.layout.get("depth")
    if not spec:
        return None
    width, height = spec.get("size", [160, 120])
    relative = self.info["data_path"].format(episode_chunk=index // int(self.info.get("chunks_size", 1000)),
                                             episode_index=index)
    step = max(1, round(float(self.info.get("fps", 30)) / float(spec.get("fps", 2.0))))
    times, images, row = [], [], 0
    with self._open(relative) as fh:
        parquet = pq.ParquetFile(fh)
        if spec["column"] not in parquet.schema_arrow.names:
            return None
        for batch in parquet.iter_batches(batch_size=8, columns=[self.layout["timestamp"], spec["column"]]):
            ts = batch.column(0).to_numpy(zero_copy_only=False)
            column = batch.column(1)
            for k in range(batch.num_rows):
                if (row + k) % step == 0 and column[k].is_valid:
                    image = np.asarray(column[k].values.flatten().to_numpy(zero_copy_only=False), dtype=np.float32)
                    rows = len(column[k])
                    image = image.reshape(rows, -1)
                    ys = np.linspace(0, image.shape[0] - 1, height).round().astype(int)
                    xs = np.linspace(0, image.shape[1] - 1, width).round().astype(int)
                    small = np.nan_to_num(image[np.ix_(ys, xs)], nan=0.0, posinf=0.0, neginf=0.0)
                    images.append(small)
                    times.append(float(np.ravel(ts[k])[0]))
            row += batch.num_rows
    if not images:
        return None
    stack = np.stack(images)
    positive = stack[stack > 0]
    # metres or millimetres: a head camera over a table reads well under 20 of the former
    scale = 1000.0 if positive.size and float(np.percentile(positive, 95)) < 50.0 else 1.0
    mm = np.clip(stack * scale, 0, 65535).astype(np.uint16)
    folder = Path(episode_dir) / "depth"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "camera.npz", "wb") as fh:
        np.savez_compressed(fh, src_ts=np.asarray(times), mm=mm)
    source = spec.get("source_size", [640, 480])
    k = spec.get("intrinsics", {})
    sx, sy = width / source[0], height / source[1]
    described = {"file": "depth/camera.npz", "frames": len(times), "size": [width, height], "mount": spec.get("mount"),
                 "intrinsics": {"fx": k.get("fx", 385.0) * sx, "fy": k.get("fy", 385.0) * sy,
                                "cx": k.get("cx", source[0] / 2) * sx, "cy": k.get("cy", source[1] / 2) * sy},
                 "colour_focal": float(spec.get("colour_focal", k.get("fx", 607.0))) * sx,
                 "assumed_intrinsics": True}
    file = Path(episode_dir) / "meta.json"
    meta = json.loads(file.read_text(encoding="utf-8"))
    meta["depth"] = described
    file.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return described


LeRobotParquetDataset.read_depth = _read_depth


def _read_base(self, index: int, episode_dir: Path) -> dict | None:
    """Pose of the robot's base over the episode, as ``base/pose.npz`` (``src_ts``, ``pos`` in
    metres, ``quat`` as w, x, y, z). It is what the physics simulation of the viewer moves the
    pelvis with; it is not a stream of the topology and no check reads it."""
    import pyarrow.parquet as pq

    spec = self.layout.get("base")
    if not spec:
        return None
    relative = self.info["data_path"].format(episode_chunk=index // int(self.info.get("chunks_size", 1000)),
                                             episode_index=index)
    columns = [self.layout["timestamp"], spec["position"], spec["quat"]]
    with self._open(relative) as fh:
        parquet = pq.ParquetFile(fh)
        if any(c not in parquet.schema_arrow.names for c in columns):
            return None
        table = parquet.read(columns=columns)
    ts = np.asarray(table[columns[0]].to_pylist(), dtype=np.float64).reshape(-1)
    pos = _matrix(table[columns[1]].to_pylist(), None)
    quat = _matrix(table[columns[2]].to_pylist(), None)
    if pos.shape != (len(ts), 3) or quat.shape != (len(ts), 4):
        return None
    if spec.get("quat_order", "wxyz") == "xyzw":
        quat = quat[:, [3, 0, 1, 2]]
    folder = Path(episode_dir) / "base"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "pose.npz", "wb") as fh:
        np.savez_compressed(fh, src_ts=ts, pos=pos, quat=quat)
    return {"file": "base/pose.npz", "frames": len(ts)}


LeRobotParquetDataset.read_base = _read_base


def ffmpeg_exe() -> str:
    """The ffmpeg binary: the one shipped by imageio-ffmpeg (any operating system), else
    the one on the PATH."""
    import shutil

    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - not installed, or no binary for this platform
        found = shutil.which("ffmpeg")
        if found:
            return found
    raise RuntimeError("extracting camera frames needs ffmpeg: pip install 'faultguard-g1[datasets]' "
                       "or install ffmpeg")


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


def _refresh(target: Path, entry: dict) -> None:
    """Bring the task text of an already imported episode up to date with the catalogue."""
    file = target / "meta.json"
    meta = json.loads(file.read_text(encoding="utf-8"))
    new = {k: entry[k] for k in ("task", "instruction") if entry.get(k) and meta.get(k) != entry[k]}
    if new:
        file.write_text(json.dumps({**meta, **new}, indent=1), encoding="utf-8")


def episode_name(dataset: str, index: int) -> str:
    return f"{dataset}/ep-{index:06d}"


def fetch(episodes_dir: Path, dataset: str = "humanoid_everyday", *, layout: str | None = None,
          root: Path | str | None = None, indices: Iterable[int] | None = None, limit: int = 10,
          min_s: float = 20.0, max_s: float | None = None, task: str | None = None,
          spread: bool = True, frames: bool = False, depth: bool = False,
          existing: bool = False, progress=None) -> list[dict]:
    """Import episodes into ``episodes_dir/<dataset>/ep-<index>``; returns their metadata.

    Without explicit ``indices`` the episodes are chosen among those matching the filters;
    ``spread`` takes them evenly over the tasks instead of the first ones. ``existing``
    takes the episodes of the dataset that are already imported instead (to add to them).
    ``frames`` also imports the camera images, for new and for already imported episodes."""
    spec = load_layout(layout or dataset)
    source = registry.create("dataset", spec.get("dataset", dataset), spec, root)
    name_of = spec.get("dataset", dataset)
    if existing:
        indices = sorted(int(p.name.removeprefix("ep-")) for p in (Path(episodes_dir) / name_of).glob("ep-*")
                         if (p / "meta.json").exists())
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
        else:
            _refresh(target, entry)
        if frames and spec.get("frames") and not all(has_frames(target, sid) for sid in spec["frames"]):
            source.read_frames(entry["index"], target)
        elif frames and spec.get("frames") and not all((target / "video" / f"{sid}.mp4").exists() for sid in spec["frames"]):
            source.read_frames(entry["index"], target)  # imported before the video was kept
        if spec.get("base") and not (target / "base" / "pose.npz").exists():
            source.read_base(entry["index"], target)  # small; the viewer's simulation moves the pelvis with it
        if depth and spec.get("depth") and not (target / "depth" / "camera.npz").exists():
            source.read_depth(entry["index"], target)
        done.append({**entry, "episode": name})
        if progress:
            progress(done[-1])
    return done
