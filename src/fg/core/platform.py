"""Operating-system layer.

Everything that differs between operating systems is behind :class:`Platform`:
where data lives, how a file is made private, how shutdown signals are caught, how the
event loop is configured and how a child process is started. The rest of the code base
uses ``pathlib`` and this interface only, and never tests ``sys.platform`` itself.

Supporting another operating system is one subclass::

    @plugin("platform", "freebsd")          # matched as a prefix of sys.platform
    class FreeBSDPlatform(PosixPlatform):
        def data_dir(self) -> Path: ...

The platform is selected from ``sys.platform`` (longest matching prefix); the
environment variable ``FG_PLATFORM`` forces one by name, and unknown systems fall back
to :class:`GenericPlatform`, which relies on the Python standard library alone.
"""

from __future__ import annotations

import asyncio
import os
import signal
import stat
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, Sequence

from .plugins import PluginRegistry, plugin, registry

APP_DIR = "faultguard-g1"


class Platform(ABC):
    """Operating-system services needed by FaultGuard-G1."""

    name: str = "generic"

    # ---- locations -----------------------------------------------------------------
    @abstractmethod
    def data_dir(self) -> Path:
        """Default root for models, episodes, sessions, records and campaigns."""

    def runtime_dir(self) -> Path:
        """Short-lived files of a running server (session tokens)."""
        return self.data_dir() / "run"

    # ---- files ---------------------------------------------------------------------
    def restrict_to_owner(self, path: Path) -> None:
        """Make a file readable and writable by the current user only (best effort)."""
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
        except OSError:
            pass

    def write_private(self, path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self.restrict_to_owner(path)

    # ---- process and event loop ----------------------------------------------------
    def configure_event_loop(self) -> None:
        """Hook called once before the event loop is created."""

    def install_shutdown_handlers(
        self, loop: asyncio.AbstractEventLoop, on_shutdown: Callable[[], None]
    ) -> None:
        """Call ``on_shutdown`` when the user or the system asks the process to stop."""
        for sig in self.shutdown_signals():
            try:
                loop.add_signal_handler(sig, on_shutdown)
            except (NotImplementedError, RuntimeError, ValueError):
                signal.signal(sig, lambda *_: loop.call_soon_threadsafe(on_shutdown))

    def shutdown_signals(self) -> Sequence[int]:
        return (signal.SIGINT, signal.SIGTERM)

    def popen_kwargs(self) -> dict:
        """Extra ``subprocess.Popen`` arguments for a child that can be stopped cleanly."""
        return {}

    def spawn(self, argv: Sequence[str], env: dict[str, str] | None = None) -> subprocess.Popen:
        full_env = dict(os.environ)
        full_env.update(env or {})
        return subprocess.Popen(list(argv), env=full_env, **self.popen_kwargs())

    def terminate(self, process: subprocess.Popen, timeout: float = 5.0) -> None:
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            process.kill()

    def python_executable(self) -> str:
        return sys.executable

    def cpu_count(self) -> int:
        return os.cpu_count() or 1


@plugin("platform", "generic")
class GenericPlatform(Platform):
    """Fallback for unknown systems: the standard library only."""

    name = "generic"

    def data_dir(self) -> Path:
        return Path.home() / f".{APP_DIR}"


class PosixPlatform(GenericPlatform):
    name = "posix"

    def popen_kwargs(self) -> dict:
        return {"start_new_session": True}


@plugin("platform", "linux")
class LinuxPlatform(PosixPlatform):
    name = "linux"

    def data_dir(self) -> Path:
        base = os.environ.get("XDG_DATA_HOME")
        return (Path(base) if base else Path.home() / ".local" / "share") / APP_DIR

    def runtime_dir(self) -> Path:
        base = os.environ.get("XDG_RUNTIME_DIR")
        return Path(base) / APP_DIR if base else super().runtime_dir()

    def cpu_count(self) -> int:
        try:
            return len(os.sched_getaffinity(0)) or 1
        except (AttributeError, OSError):
            return super().cpu_count()


@plugin("platform", "darwin")
class MacOSPlatform(PosixPlatform):
    name = "darwin"

    def data_dir(self) -> Path:
        return Path.home() / "Library" / "Application Support" / APP_DIR


@plugin("platform", "win32")
class WindowsPlatform(GenericPlatform):
    name = "win32"

    def data_dir(self) -> Path:
        base = os.environ.get("LOCALAPPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / APP_DIR

    def restrict_to_owner(self, path: Path) -> None:
        # POSIX mode bits are not enforced on NTFS; narrow the ACL to the current user.
        user = os.environ.get("USERNAME")
        if not user:
            return
        try:
            subprocess.run(
                ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"],
                check=False,
                capture_output=True,
            )
        except OSError:
            pass

    def shutdown_signals(self) -> Sequence[int]:
        return (signal.SIGINT, getattr(signal, "SIGBREAK", signal.SIGTERM))

    def install_shutdown_handlers(
        self, loop: asyncio.AbstractEventLoop, on_shutdown: Callable[[], None]
    ) -> None:
        # Windows event loops do not implement add_signal_handler.
        for sig in self.shutdown_signals():
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(on_shutdown))

    def popen_kwargs(self) -> dict:
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}

    def terminate(self, process: subprocess.Popen, timeout: float = 5.0) -> None:
        if process.poll() is not None:
            return
        try:
            process.send_signal(getattr(signal, "CTRL_BREAK_EVENT", signal.SIGTERM))
            process.wait(timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            process.kill()


def select_platform(
    system: str | None = None, reg: PluginRegistry | None = None, forced: str | None = None
) -> Platform:
    """Return the platform whose registered name is the longest prefix of ``system``."""
    reg = reg or registry
    forced = forced if forced is not None else os.environ.get("FG_PLATFORM")
    if forced:
        return reg.create("platform", forced)
    system = system or sys.platform
    matches = [n for n in reg.names("platform") if n != "generic" and system.startswith(n)]
    if matches:
        return reg.create("platform", max(matches, key=len))
    if os.name == "posix":
        return PosixPlatform()
    return reg.create("platform", "generic")


_current: Platform | None = None


def current_platform() -> Platform:
    global _current
    if _current is None:
        _current = select_platform()
    return _current


def set_platform(platform: Platform | None) -> None:
    """Replace the process-wide platform (tests, embedding)."""
    global _current
    _current = platform
