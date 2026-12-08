"""Camera frames: stored with a recording, sampled over an interval by the frames tool, shown
to the language model only when allowed, and reported as a cross-check that cannot change
a verdict."""

import json

import pytest

from fg.core.episodes import frames_folder, open_episode, register_frames
from fg.core.telemetry import StreamSpec
from fg.harness.faults import FaultSpec
from fg.harness.pipeline import Pipeline
from fg.orchestrator import StubLLMClient
from fg.schemas import Role, Verdict

NAME = "synthetic/with-camera"
FAULT = FaultSpec(type="oscillation", target="joint:right_elbow", onset=3.0)


@pytest.fixture(scope="module")
def recording(cfg, trained):
    """A 20 s synthetic recording with 40 stand-in pictures, two per second."""
    from fg.harness.synth import write_synthetic

    path = write_synthetic(cfg, NAME, duration=20.0, seed=99)
    folder = frames_folder(path, "camera")
    folder.mkdir(parents=True)
    files = []
    for k in range(40):
        (folder / f"{k:06d}.jpg").write_bytes(b"\xff\xd8 picture %d \xff\xd9" % k)
        files.append(f"{k:06d}.jpg")
    register_frames(path, StreamSpec("camera", 2.0, (), "frames"), [k / 2 for k in range(40)], files)
    return NAME


def _with_images(cfg, allow: bool):
    return cfg.model_copy(update={"tools": cfg.tools.model_copy(update={"allow_images": allow})})


def _script():
    """Diagnose the right arm, look at the camera over the same interval, then report what
    was 'seen' about the faulty finding and about a finding that does not exist."""
    seen = {}

    def look(messages):
        findings = json.loads(messages[-1]["results"][0]["content"])["data"]["findings"]
        seen["finding"] = next(f["finding_id"] for f in findings if f["component"] == "joint:right_elbow")
        return {"tool_calls": [{"name": "get_recent_frames", "args": {"n": 4, "interval": {"duration_s": 15}}}]}

    def submit(messages):
        seen["images"] = len(messages[-1]["results"][0]["images"])
        return {"tool_calls": [{"name": "submit_draft", "args": {
            "cited_finding_ids": [seen["finding"]], "effect": "", "reason": "", "narrative": "",
            "visual_checks": [
                {"finding_id": seen["finding"], "agreement": "disagrees", "note": "The forearm looks steady."},
                {"finding_id": "fd-invented", "agreement": "agrees", "note": "x"},
                {"finding_id": seen["finding"], "agreement": "nonsense", "note": "x"}]}}]}

    first = {"tool_calls": [{"name": "run_diagnosis", "args": {
        "targets": ["region:right_arm"], "interval": {"duration_s": 15}, "checks": ["oscillation"]}}]}
    return StubLLMClient([first, look, submit]), seen


def test_frames_are_part_of_the_recording(cfg, recording):
    reader = open_episode(cfg.paths.resolved().episodes_dir / recording)
    frames = reader.frames("camera")
    assert len(frames) == 40 and frames[3].src_ts == 1.5 and frames[3].image.startswith(b"\xff\xd8")
    assert any(s.id == "camera" and s.kind == "frames" for s in reader.stream_specs())


async def test_frames_tool_samples_an_interval_and_respects_the_image_switch(cfg, recording):
    for allow in (False, True):
        pipeline = Pipeline(_with_images(cfg, allow), planner="rule_based", persist=False)
        analysis = await pipeline.open(recording)
        try:
            now = analysis.app.recorder.source_time()
            result = await analysis.app.tools.handle(Role.ORCHESTRATOR, "get_recent_frames", {
                "n": 4, "interval": {"offset_s": 5, "duration_s": 10}})
            assert result.ok, result.error
            times = [f["source_time_s"] for f in result.data["frames"]]
            assert len(times) == 4 and times == sorted(times) and times[-1] - times[0] > 8
            assert all(now - 15 - 1e-6 <= t <= now - 5 + 1e-6 for t in times)
            assert result.data["images_included"] is allow
            assert all(("image_base64" in f) is allow for f in result.data["frames"])
            latest = await analysis.app.tools.handle(Role.ORCHESTRATOR, "get_recent_frames", {"n": 2})
            assert [f["source_time_s"] for f in latest.data["frames"]] == [19.0, 19.5]
        finally:
            await pipeline.close(analysis)


async def test_camera_cross_check_is_reported_next_to_the_verdict(cfg, recording):
    stub, seen = _script()
    pipeline = Pipeline(_with_images(cfg, True), planner="llm", llm=stub, persist=False)
    analysis = await pipeline.open(recording, [FAULT])
    try:
        answer = await pipeline.diagnose(analysis, "the right arm is shaking, what is wrong?")
        report = answer.report
        assert seen["images"] == 4  # the model received pictures, apart from the JSON
        assert [(v.finding_id, v.agreement) for v in report.visual_checks] == [(seen["finding"], "disagrees")]
        assert report.visual_checks[0].component == "joint:right_elbow"
        # the model 'disagreed': the verdict of the checks stands
        elbow = next(v for v in report.verdict_block if v.component == "joint:right_elbow")
        assert elbow.verdict is Verdict.CONFIRMED and elbow.fault_type == "oscillation"
        assert "Camera." in answer.text and "verdict unchanged" in answer.text
    finally:
        await pipeline.close(analysis)


async def test_camera_remarks_without_pictures_are_dropped(cfg, recording):
    stub, seen = _script()
    pipeline = Pipeline(_with_images(cfg, False), planner="llm", llm=stub, persist=False)
    analysis = await pipeline.open(recording, [FAULT])
    try:
        answer = await pipeline.diagnose(analysis, "the right arm is shaking, what is wrong?")
        assert seen["images"] == 0 and answer.report.visual_checks == []
        assert "Camera." not in answer.text
        assert analysis.app.log.entries("visual_checks_dropped")
    finally:
        await pipeline.close(analysis)
