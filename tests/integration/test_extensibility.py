"""Adding a kind of fault nobody planned: one check class, one injector class, one line of
configuration. No tool, planner, trainer, evaluator or interface code changes."""

import numpy as np

from fg.core.checks import RuleCheck, Score, loglin
from fg.core.config import load_config
from fg.core.plugins import plugin
from fg.harness.faults import FaultSpec, Injector
from fg.harness.pipeline import Pipeline
from fg.harness.training import train
from fg.schemas import Role, Verdict


@plugin("check", "gyro_bias")
class GyroBiasCheck(RuleCheck):
    id = "gyro_bias"
    code = "X1"
    fault_type = "gyro_bias"
    label = "Gyroscope bias"
    layer = "sensor"
    applies_classes = ("imu",)
    description = "Mean angular rate away from its calibrated value."
    typical_effect = "the orientation estimate drifts"
    synonyms = ("gyroscope bias", "gyro bias")
    calibration = {"gyro_bias_tol": ("bias", "p99max", 1e-3)}

    def nominal(self, c, w):
        return {"bias": float(np.abs(w.stream(c.signals["data"].stream).values[:, :3].mean(axis=0)).max())}

    def score(self, c, w):
        bias = self.nominal(c, w)["bias"]
        tol = self.cal(c, "gyro_bias_tol", 0.05)
        return Score(loglin(bias / tol, 1.5, 3.0), {"bias": bias, "tol": tol})

    def explain(self, c, w, s):
        return f"mean angular rate {s.facts['bias']:.3f} rad/s (tolerance {s.facts['tol']:.3f} rad/s)"


@plugin("injector", "gyro_bias")
class GyroBias(Injector):
    fault_type = "gyro_bias"
    target_classes = ("imu",)
    signal = "data"
    defaults = {"bias": 0.5}

    def apply(self, ep, spec, target, t0, t1, rng):
        stream, _ = ep.signal(target, "data")
        stream.values[stream.rows(t0, t1), 0] += float(self.param(spec, "bias"))


async def test_unplanned_fault_type_end_to_end(cfg, topology, episodes, trained, held_out, tmp_path):
    base = cfg.model_dump(mode="json")
    base["stage"]["checks"].append({"name": "gyro_bias"})          # the one configuration line
    base["stage"]["screening_checks"].append("gyro_bias")
    base["paths"]["models_dir"] = str(tmp_path / "models")
    extended = type(cfg).model_validate(base)
    summary = train(extended, topology, kinds=("calibration",))   # the trainer calibrates it unchanged
    assert summary["calibrated_components"] > 0
    pipeline = Pipeline(extended, planner="rule_based", persist=False)
    analysis = await pipeline.open(held_out[0], [FaultSpec(type="gyro_bias", target="sensor:imu", onset=3.0)])
    try:
        catalogue = await analysis.app.tools.handle(Role.ORCHESTRATOR, "list_fault_checks", {"prompt_token": "x"})
        assert "gyro_bias" in {c["id"] for c in catalogue.data["checks"]}   # the model discovers it by itself
        answer = await pipeline.diagnose(analysis, "is the imu fine in the last 15 seconds?")
        (verdict,) = [v for v in answer.report.verdict_block if v.component == "sensor:imu"]
        assert verdict.verdict is Verdict.CONFIRMED and verdict.fault_type == "gyro_bias"
        assert "Gyroscope bias" in answer.text
    finally:
        await pipeline.close(analysis)
