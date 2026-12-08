"""Files of the 3D robot viewer, fetched once into ``<data>/assets`` (they are not part of
this package): the Unitree G1 description with Dex3 hands (URDF and meshes, BSD-3-Clause,
github.com/unitreerobotics/unitree_ros), the three.js library (MIT) and the icon font of
the interface (Material Icons, Apache-2.0)."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

ROBOT_BASE = "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/g1_description/"
ROBOT_URDF = "g1_29dof_with_hand_rev_1_0.urdf"
ROBOT_MJCF = "g1_29dof_with_hand_rev_1_0.xml"   # the same robot for the physics engine (same meshes)
THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0/"
VENDOR = {
    "three.module.js": THREE + "build/three.module.min.js",
    "OrbitControls.js": THREE + "examples/jsm/controls/OrbitControls.js",
    "STLLoader.js": THREE + "examples/jsm/loaders/STLLoader.js",
    # icons of the interface (Material Icons, Apache-2.0); without it the page shows text labels
    "material-icons.woff2": "https://cdn.jsdelivr.net/npm/material-icons@1.13.12/iconfont/material-icons.woff2",
}


def _get(url: str, target: Path) -> bool:
    if target.exists() and target.stat().st_size > 0:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "faultguard-g1"})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed https sources
        data = response.read()
    partial = target.with_suffix(target.suffix + ".part")
    partial.write_bytes(data)
    partial.replace(target)
    return True


def fetch_assets(assets_dir: Path, progress=None) -> dict:
    """Download what is missing. Returns what the viewer needs to know."""
    assets_dir = Path(assets_dir)
    robot = assets_dir / "g1"
    say = progress or (lambda message: None)
    _get(ROBOT_BASE + ROBOT_URDF, robot / ROBOT_URDF)
    if _get(ROBOT_BASE + ROBOT_MJCF, robot / ROBOT_MJCF):
        say(f"physics model: {ROBOT_MJCF}")
    _get("https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/LICENSE", robot / "LICENSE")
    meshes = sorted(set(re.findall(r'filename="([^"]+)"', (robot / ROBOT_URDF).read_text(encoding="utf-8"))))
    for k, mesh in enumerate(meshes, 1):
        if _get(ROBOT_BASE + mesh, robot / mesh):
            say(f"robot mesh {k}/{len(meshes)}: {mesh}")
    for name, url in VENDOR.items():
        if _get(url, assets_dir / "vendor" / name):
            say(f"library: {name}")
    return describe_assets(assets_dir)


def describe_assets(assets_dir: Path) -> dict:
    assets_dir = Path(assets_dir)
    urdf = assets_dir / "g1" / ROBOT_URDF
    ready = urdf.exists() and all((assets_dir / "vendor" / n).exists() for n in VENDOR)
    if ready:
        meshes = set(re.findall(r'filename="([^"]+)"', urdf.read_text(encoding="utf-8")))
        ready = all((urdf.parent / m).exists() for m in meshes)
    return {"ready": ready, "urdf": f"/assets/g1/{ROBOT_URDF}" if ready else None,
            "hint": None if ready else "run: fg assets fetch"}
