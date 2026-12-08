"""The whole sequence on synthetic recordings: recording -> discriminator -> orchestrator
(over an MCP session) -> grounded report -> fault record and decision."""

import pytest

from fg.harness.faults import FaultSpec
from fg.harness.pipeline import Pipeline
from fg.schemas import Decision, Role, Verdict

CASES = [
    ("encoder_noise", "joint:left_elbow", {"encoder_noise"}),
    ("frozen_encoder", "joint:right_shoulder_pitch", {"frozen_encoder", "stuck_joint"}),
    ("oscillation", "joint:right_elbow", {"oscillation"}),
    ("range_violation", "joint:left_wrist_roll", {"range_violation"}),
    ("stream_gap", "stream:left_arm_state", {"stream_gap"}),
    ("stream_latency", "stream:imu", {"stream_latency"}),
    ("tactile_dropout", "sensor:left_hand_pressure", {"tactile_dropout"}),
]


@pytest.fixture
def pipeline(cfg, trained):
    return Pipeline(cfg, planner="rule_based", persist=False)


async def test_healthy_recording_passes_the_discriminator(pipeline, held_out):
    for name in held_out:
        analysis = await pipeline.open(name)
        try:
            assert analysis.screening is not None and not analysis.screening.faulty
            findings = await pipeline.oracle(analysis)
            assert not [f.component for f in findings if f.verdict is Verdict.CONFIRMED]
        finally:
            await pipeline.close(analysis)


@pytest.mark.parametrize("kind,target,accepted", CASES)
async def test_fault_is_flagged_named_and_localised(pipeline, held_out, kind, target, accepted):
    analysis = await pipeline.open(held_out[0], [FaultSpec(type=kind, target=target, onset=4.0, duration=12.0)], seed=1)
    try:
        assert analysis.screening.faulty, "the discriminator must flag the recording"
        assert analysis.view()["truth"] is None, "the ground truth is hidden until revealed"
        answer = await pipeline.diagnose(analysis)
        assert answer.kind == "report"
        confirmed = {v.component: v for v in answer.report.verdict_block if v.verdict is Verdict.CONFIRMED}
        assert target in confirmed, answer.text
        named = {confirmed[target].fault_type, *(h.fault_type for h in confirmed[target].other_hypotheses)}
        assert named & accepted
        assert confirmed[target].record_id, "a confirmed finding opens a fault record"
    finally:
        await pipeline.close(analysis)


async def test_record_decision_and_tool_boundaries(pipeline, held_out):
    analysis = await pipeline.open(held_out[0], [FaultSpec(type="encoder_noise", target="joint:left_knee", onset=3.0)])
    app = analysis.app
    try:
        await pipeline.diagnose(analysis)
        (record,) = [r for r in app.gateway.list_records() if r["component"] == "joint:left_knee"]
        assert record["state"] == "CONFIRMED"
        assert app.gateway.decide(record["record_id"], Decision.ACCEPT).state.value == "ACKNOWLEDGED"
        # the orchestrator role may not run a diagnosis without an open prompt ...
        closed = await app.tools.handle(Role.ORCHESTRATOR, "run_diagnosis",
                                        {"prompt_token": "p-9999", "targets": ["region:legs"]})
        assert closed.data.get("rejected") or not closed.ok
        # ... the harness role has no access to fault records, and nobody has a decision tool
        assert not (await app.tools.handle(Role.HARNESS, "get_fault_records", {})).ok
        assert "decide" not in " ".join(s.name for s in app.tools.specs(Role.ORCHESTRATOR))
        # unknown targets are rejected by the trusted core, not guessed
        bad = await app.tools.handle(Role.HARNESS, "run_diagnosis", {"targets": ["joint:third_arm"]})
        assert bad.data.get("rejected")
    finally:
        await pipeline.close(analysis)


async def test_ungrounded_draft_is_never_delivered(cfg, trained, held_out):
    """A model that invents a fault gets one revision; then the template speaks."""
    from fg.orchestrator import StubLLMClient

    def invent(messages):
        return {"tool_calls": [{"name": "submit_draft", "args": {
            "cited_finding_ids": [], "effect": "The motor has failed.", "reason": "Confidence 0.99.",
            "narrative": "The left knee is confirmed faulty."}}]}

    stub = StubLLMClient([{"tool_calls": [{"name": "run_diagnosis", "args": {
        "targets": ["region:right_arm"], "interval": {"duration_s": 15}}}]}, invent, invent])
    pipeline = Pipeline(cfg, planner="llm", llm=stub, persist=False)
    analysis = await pipeline.open(held_out[0])
    try:
        answer = await pipeline.diagnose(analysis, "is the right arm fine?")
        assert answer.kind == "report" and answer.report.validation == "templated"
        assert "motor" not in answer.text.lower() and "0.99" not in answer.text
        assert not [v for v in answer.report.verdict_block if v.verdict is Verdict.CONFIRMED]
        assert any(not e.get("ok", True) for e in analysis.app.log.entries("validation"))
    finally:
        await pipeline.close(analysis)


async def test_action_requests_are_refused_without_running_anything(pipeline, held_out):
    analysis = await pipeline.open(held_out[0])
    try:
        answer = await pipeline.diagnose(analysis, "raise the right arm")
        assert answer.kind == "refusal" and analysis.app.store.count() == 0
    finally:
        await pipeline.close(analysis)


async def test_stream_dead_from_the_start_is_diagnosed_not_crashed(pipeline, held_out):
    """Regression: an interval in which a stream delivered nothing at all."""
    analysis = await pipeline.open(held_out[0], [FaultSpec(type="stream_gap", target="stream:right_hand_state", onset=0.2)])
    try:
        answer = await pipeline.diagnose(analysis)
        confirmed = {v.component: v.fault_type for v in answer.report.verdict_block if v.verdict is Verdict.CONFIRMED}
        assert confirmed.get("stream:right_hand_state") == "stream_gap"
    finally:
        await pipeline.close(analysis)
