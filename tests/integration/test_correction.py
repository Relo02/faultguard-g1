"""The correction step: after a confirmed diagnosis the orchestrator has the run rebuilt
without the fault, from the analysed telemetry only; the harness, which knows the original
recording, measures how close that comes."""

import numpy as np
import pytest

from fg.core.plugins import registry
from fg.harness.faults import FaultSpec
from fg.harness.pipeline import Pipeline
from fg.harness.viewer import correction_scores, scene
from fg.schemas import Role, Verdict
from fg.server.correction import Repair, RepairInput, RepairOutput


@pytest.fixture
def pipeline(cfg, trained):
    return Pipeline(cfg, planner="rule_based", persist=False)


@pytest.mark.parametrize("kind,target", [
    ("oscillation", "joint:right_elbow"),
    ("frozen_encoder", "joint:right_shoulder_pitch"),
    ("encoder_noise", "joint:left_elbow"),
])
async def test_confirmed_fault_is_corrected_towards_the_original(pipeline, held_out, kind, target):
    analysis = await pipeline.open(held_out[0], [FaultSpec(type=kind, target=target, onset=3.0)])
    try:
        answer = await pipeline.diagnose(analysis)
        report = answer.report
        confirmed = [v for v in report.verdict_block if v.verdict is Verdict.CONFIRMED and v.component == target]
        assert confirmed, "the fault was not confirmed, so there is nothing to correct"
        # the orchestrator asked for the correction after its diagnosis, as its last tool call
        assert [t.tool for t in report.tool_trace][-1] == "simulate_correction"
        correction = next(c for c in report.corrections if c.component == target)
        assert correction.changes_motion and correction.changed_rms_rad > 0
        assert "Correction." in answer.text
        # only confirmed findings are corrected
        assert {c.finding_id for c in report.corrections} <= {v.finding_id for v in report.verdict_block
                                                              if v.verdict is Verdict.CONFIRMED}
        score = correction_scores(analysis)[correction.finding_id]
        assert score["distance_after_rad"] < score["distance_before_rad"]
        assert score["recovered"] > 0.3
    finally:
        await pipeline.close(analysis)


async def test_fault_outside_the_joints_leaves_the_motion_as_it_is(pipeline, held_out):
    analysis = await pipeline.open(held_out[0], [FaultSpec(type="stream_gap", target="stream:left_arm_state", onset=3.0)])
    try:
        report = (await pipeline.diagnose(analysis)).report
        assert report.corrections and not any(c.changes_motion for c in report.corrections)
        assert scene(analysis, pipeline.paths.data_dir / "assets")["corrected"] == {}
    finally:
        await pipeline.close(analysis)


async def test_healthy_recording_has_nothing_to_correct(pipeline, held_out):
    analysis = await pipeline.open(held_out[0])
    try:
        report = (await pipeline.diagnose(analysis)).report
        assert report.corrections == []
        assert "simulate_correction" not in [t.tool for t in report.tool_trace]
    finally:
        await pipeline.close(analysis)


async def test_correction_tool_refuses_findings_of_another_prompt(pipeline, held_out):
    analysis = await pipeline.open(held_out[0])
    try:
        await pipeline.diagnose(analysis)
        result = await analysis.app.tools.handle(Role.HARNESS, "simulate_correction", {
            "prompt_token": analysis.answers[-1].prompt_token, "finding_ids": ["fd-invented"]})
        assert not result.ok and "fd-invented" in result.error
    finally:
        await pipeline.close(analysis)


async def test_viewer_scene_shows_the_original_only_once_revealed(pipeline, held_out):
    target = "joint:right_elbow"
    analysis = await pipeline.open(held_out[0], [FaultSpec(type="oscillation", target=target, onset=3.0)])
    try:
        await pipeline.diagnose(analysis)
        assets = pipeline.paths.data_dir / "assets"
        hidden = scene(analysis, assets)
        assert hidden["original"] is None and hidden["truth"] is None
        assert all(c["score"] is None for c in hidden["corrections"])
        assert len(hidden["analysed"]["right_elbow_joint"]) == hidden["frames"]
        located = next(f for f in hidden["findings"] if f["component"] == target)
        assert located["joints"] == ["right_elbow_joint"] and len(located["fused"]) > 5
        assert "right_elbow_joint" in hidden["corrected"]
        assert hidden["assets"]["ready"] is False and "fg assets fetch" in hidden["assets"]["hint"]
        analysis.revealed = True
        shown = scene(analysis, assets)
        assert "right_elbow_joint" in shown["original"] and shown["truth"][0]["component"] == target
        assert shown["corrections"][0]["score"]["recovered"] > 0.3
        # the corrected track is nearer to the original than the analysed one
        original, corrected, analysed = (np.array(shown[k]["right_elbow_joint"]) for k in ("original", "corrected", "analysed"))
        assert np.abs(corrected - original).mean() < np.abs(analysed - original).mean()
    finally:
        await pipeline.close(analysis)


async def test_every_built_in_fault_type_has_a_repair(pipeline, held_out):
    """A repair is a class registered under the fault type's name; a type without one is
    reported as not corrected instead of failing."""
    analysis = await pipeline.open(held_out[0])
    try:
        faults = {check.fault_type for check in analysis.app.catalogue.checks.values()}
        assert faults and all(registry.has("repair", fault) for fault in faults)
        assert issubclass(registry.get("repair", "stuck_joint"), Repair)
        out = registry.create("repair", "encoder_noise").apply(RepairInput(
            analysis.app.topology.component("joint:left_elbow"), np.arange(90) / 30.0,
            np.sin(np.arange(90) / 30.0) + 0.05 * np.random.default_rng(0).normal(size=90), None, 0.0, 30.0, "encoder_noise"))
        assert isinstance(out, RepairOutput) and out.corrected.shape == (90,)
    finally:
        await pipeline.close(analysis)
