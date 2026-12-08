import numpy as np
import pytest

from fg.core.plugins import load_modules, registry
from fg.harness.episodes import open_named
from fg.harness.faults import INJECTORS_MODULE, FaultSpec, _fits, inject, random_fault

load_modules([INJECTORS_MODULE])
KINDS = registry.names("injector")


def _target(kind, topology):
    cls = registry.get("injector", kind)
    return next(c.id for c in topology.components.values() if _fits(kind, cls, c))


@pytest.mark.parametrize("kind", KINDS)
def test_injector_corrupts_only_inside_its_interval(kind, cfg, topology, episodes):
    paths = cfg.paths.resolved()
    reader = open_named(paths.episodes_dir, episodes[0])
    target = _target(kind, topology)
    params = {"coupling": 0.0, "imu": 0.0} if kind == "oscillation" else {}
    data, truth = inject(reader, [FaultSpec(type=kind, target=target, onset=5.0, duration=6.0, params=params)], topology, seed=1)
    assert [t.component for t in truth] == [target] and truth[0].t0 == pytest.approx(data.t_start + 5.0)
    changed = []
    for spec in reader.stream_specs():
        if spec.kind == "frames":
            continue
        ts0, v0 = reader.samples(spec.id)
        s = data.streams[spec.id]
        differs = (~s.keep) | (s.delay != 0) | (s.ts != ts0) | np.any(s.values != v0, axis=1)
        if differs.any():
            changed.append(spec.id)
            assert ts0[differs].min() >= truth[0].t0 - 1e-9 and ts0[differs].max() < truth[0].t1 + 1e-9
    component = topology.component(target)
    assert changed == [next(iter(component.signals.values())).stream if component.cls != "stream" else component.signals["data"].stream] \
        or changed == [component.signals.get("angle", component.signals.get("data")).stream]
    # the recording on disk is never touched
    again = open_named(paths.episodes_dir, episodes[0])
    for spec in again.stream_specs():
        if spec.kind != "frames":
            assert np.array_equal(again.samples(spec.id)[1], reader.samples(spec.id)[1])


def test_injection_is_deterministic_in_the_seed(cfg, topology, episodes):
    paths = cfg.paths.resolved()
    spec = [FaultSpec(type="encoder_noise", target="joint:left_elbow", onset=2.0)]
    a, _ = inject(open_named(paths.episodes_dir, episodes[0]), spec, topology, seed=4)
    b, _ = inject(open_named(paths.episodes_dir, episodes[0]), spec, topology, seed=4)
    c, _ = inject(open_named(paths.episodes_dir, episodes[0]), spec, topology, seed=5)
    assert np.array_equal(a.streams["left_arm_state"].values, b.streams["left_arm_state"].values)
    assert not np.array_equal(a.streams["left_arm_state"].values, c.streams["left_arm_state"].values)


def test_wrong_target_class_and_late_onset_are_rejected(cfg, topology, episodes):
    reader = open_named(cfg.paths.resolved().episodes_dir, episodes[0])
    with pytest.raises(ValueError):
        inject(reader, [FaultSpec(type="stream_gap", target="joint:left_elbow")], topology)
    with pytest.raises(ValueError):
        inject(reader, [FaultSpec(type="encoder_noise", target="joint:left_elbow", onset=999.0)], topology)


def test_random_faults_fit_their_targets(topology):
    rng = np.random.default_rng(0)
    for _ in range(100):
        spec = random_fault(topology, rng, 20.0)
        assert _fits(spec.type, registry.get("injector", spec.type), topology.component(spec.target))
