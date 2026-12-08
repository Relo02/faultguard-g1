import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from fg.core.platform import current_platform
from fg.core.plugins import PluginError, PluginRegistry, plugin, registry
from fg.core.telemetry import RawSample
from fg.server.recorder.buffers import ReorderBuffer


def test_registry_creates_by_kind_and_name():
    reg = PluginRegistry()

    @plugin("thing", "a", into=reg)
    class A:
        def __init__(self, x=1):
            self.x = x

    assert reg.names("thing") == ["a"]
    assert reg.create("thing", "a", x=3).x == 3
    with pytest.raises(PluginError):
        reg.create("thing", "missing")


def test_every_operating_system_is_a_plugin():
    """A new operating system is one class; the ones shipped all honour the contract."""
    names = registry.names("platform")
    assert {"generic", "linux", "darwin", "win32"} <= set(names)
    for name in names:
        p = registry.create("platform", name)
        assert p.data_dir().name and p.runtime_dir().name
        assert isinstance(p.popen_kwargs(), dict)
        assert p.cpu_count() >= 1 and p.python_executable()
    assert current_platform().name in names


def test_platform_is_chosen_by_system_name_and_can_be_forced(monkeypatch):
    from fg.core.platform import PosixPlatform, select_platform

    assert select_platform("linux").name == "linux"
    assert select_platform("win32").name == "win32"
    assert select_platform("darwin").name == "darwin"
    assert select_platform("linux", forced="generic").name == "generic"
    monkeypatch.setenv("FG_PLATFORM", "win32")
    assert select_platform("linux").name == "win32"
    monkeypatch.delenv("FG_PLATFORM")

    reg_name = "plan9"

    @plugin("platform", reg_name)
    class Plan9(PosixPlatform):          # a new operating system is one class
        name = reg_name

    assert select_platform("plan9-4e").name == reg_name


def test_data_dir_env_override(monkeypatch, tmp_path):
    from fg.core.config import load_config

    monkeypatch.setenv("FG_DATA_DIR", str(tmp_path))
    paths = load_config().paths.resolved()
    assert paths.episodes_dir == tmp_path / "episodes" and paths.models_dir == tmp_path / "models"


def test_region_expands_to_joints_sensors_and_streams(topology):
    ids = topology.expand("region:legs")
    assert "joint:left_knee" in ids and "stream:legs_state" in ids and "stream:odometry" in ids
    assert topology.expand("joint:left_knee") == ["joint:left_knee"]


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 400), st.floats(0, 0.15)), min_size=1, max_size=80, unique_by=lambda t: t[0]))
def test_reorder_buffer_releases_in_source_order(items):
    """Whatever the arrival order within the lateness window, samples come out sorted by
    source time and none is released twice."""
    lateness = 0.2
    buffer = ReorderBuffer(lateness)
    arrivals = sorted(((i / 30.0 + delay, i / 30.0, i) for i, delay in items))
    out = []
    for rcv, src, seq in arrivals:
        buffer.push(RawSample(seq, src, rcv, np.zeros(1)))
        out.extend(buffer.pop_ready())
    times = [s.src_ts for s in out]
    assert times == sorted(times)
    assert len({s.seq for s in out}) == len(out)


def test_model_file_is_loaded_once_and_seen_by_every_thread(monkeypatch, tmp_path):
    """Regression: checks run on several threads; while one thread was reading the model
    file the others got no model and reported 'model not trained'."""
    import threading
    import time

    from fg.core import checks

    loads = []

    def slow_load(models_dir, name):
        loads.append(name)
        time.sleep(0.05)
        return {"ready": True}

    monkeypatch.setattr(checks, "load_model", slow_load)

    class Probe(checks.MLCheck):
        model_file = "probe.joblib"

        def score(self, c, w):  # pragma: no cover - not called
            raise NotImplementedError

        def explain(self, c, w, s):  # pragma: no cover - not called
            return ""

    probe = Probe.__new__(Probe)
    probe.ctx = type("Ctx", (), {"models_dir": tmp_path})()
    probe.params, probe._model, probe._loaded = {}, None, False
    seen = []
    threads = [threading.Thread(target=lambda: seen.append(probe.model())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == [{"ready": True}] * 8 and loads == ["probe.joblib"]
