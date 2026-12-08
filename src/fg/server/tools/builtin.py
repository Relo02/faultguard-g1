"""The tools of DD Table 2.3. Each returns structured data fields only (NFR19)."""

from __future__ import annotations

import base64

from fg.core.plugins import plugin
from fg.core.topology import TopologyError
from fg.schemas import (
    CatalogueInput, DiagnosticRequest, FramesInput, GetFindingInput, RecordsInput, Rejection, Role,
    RunDiagnosisInput, StatusInput, TopologyInput,
)

from fg.schemas.tools import FRAMES_WITH_IMAGES, CorrectionInput

from .base import Tool, ToolError, ToolSession


@plugin("tool", "get_robot_topology")
class TopologyTool(Tool):
    name = "get_robot_topology"
    description = ("Regions and components of the robot: ids, class, label, aliases, streams and whether "
                   "a joint is commanded. Use the ids as targets of run_diagnosis.")
    input_model = TopologyInput

    async def run(self, args: TopologyInput, session: ToolSession) -> dict:
        region = args.region.removeprefix("region:") if args.region else None
        try:
            return self.ctx.topology.describe(region)
        except TopologyError:
            raise ToolError(f"unknown region {args.region!r}; known regions: "
                            + ", ".join(self.ctx.topology.regions)) from None

    def summarize(self, args: TopologyInput, data: dict) -> tuple[str, list[str]]:
        return f"{sum(len(r['components']) for r in data['regions'])} components", []


@plugin("tool", "get_recent_frames")
class FramesTool(Tool):
    name = "get_recent_frames"
    description = ("Camera frames with their source timestamps: the most recent ones, or n frames spread "
                   "over an interval that ends offset_s seconds before the prompt and lasts duration_s seconds.")
    input_model = FramesInput

    async def run(self, args: FramesInput, session: ToolSession) -> dict:
        prompt = self.ctx.prompts.get(session.prompt_token)
        prompt_time = prompt.prompt_time if prompt else self.ctx.recorder.source_time()
        if args.interval is None:
            frames = self.ctx.recorder.frames(args.n)
        else:
            spec = args.interval
            if spec.end != "prompt" and session.role is not Role.HARNESS:
                raise ToolError("the interval must end relative to the prompt")
            if prompt_time is None:
                raise ToolError("nothing has been recorded yet")
            t1 = (prompt_time if spec.end == "prompt" else float(spec.end)) - spec.offset_s
            t0 = t1 - (spec.duration_s or self.ctx.cfg.stage.default_interval_s)
            frames = self.ctx.recorder.frames(args.n, t0, t1)
        if not frames:
            raise ToolError("no camera frame is available" + (" in this interval" if args.interval else ""))
        allow = self.ctx.cfg.tools.allow_images
        now = self.ctx.recorder.source_time()
        out = []
        for f in frames:
            item = {"source_time_s": round(f.src_ts, 3),
                    "age_s": None if now is None else round(now - f.src_ts, 3),
                    "before_prompt_s": None if prompt_time is None else round(prompt_time - f.src_ts, 3),
                    "has_image": f.image is not None}
            if allow and f.image is not None:
                item["media_type"] = f.media_type
                item["image_base64"] = base64.b64encode(f.image).decode("ascii")
            out.append(item)
        data = {"frames": out, "images_included": bool(allow and any("image_base64" in i for i in out))}
        if not allow:
            data["notice"] = "images are disabled by configuration (allow_images: false); timestamps only"
        return data

    def summarize(self, args: FramesInput, data: dict) -> tuple[str, list[str]]:
        return f"{len(data['frames'])} frames " + (FRAMES_WITH_IMAGES if data["images_included"] else "without images"), []


@plugin("tool", "list_fault_checks")
class CatalogueTool(Tool):
    name = "list_fault_checks"
    description = ("The catalogue of fault checks: id, fault type, method, inputs, classes of component "
                   "they apply to, description and typical effect on the robot.")
    input_model = CatalogueInput

    async def run(self, args: CatalogueInput, session: ToolSession) -> dict:
        stage = self.ctx.cfg.stage
        return {"checks": self.ctx.catalogue.entries(args.component_class),
                "screening_checks": [c for c in stage.screening_checks if c in self.ctx.catalogue],
                "default_interval_s": stage.default_interval_s, "max_interval_s": stage.max_interval_s}

    def summarize(self, args: CatalogueInput, data: dict) -> tuple[str, list[str]]:
        return f"{len(data['checks'])} checks", []


@plugin("tool", "get_fault_records")
class RecordsTool(Tool):
    name = "get_fault_records"
    description = "Fault records (read-only), optionally filtered by component and state."
    input_model = RecordsInput

    async def run(self, args: RecordsInput, session: ToolSession) -> dict:
        records = self.ctx.records.query(args.component, args.state)
        return {"records": [r.model_dump(mode="json", exclude={"opened_wall", "decided_wall"}) for r in records]}

    def summarize(self, args: RecordsInput, data: dict) -> tuple[str, list[str]]:
        return f"{len(data['records'])} records", []


@plugin("tool", "get_recording_status")
class StatusTool(Tool):
    name = "get_recording_status"
    description = "What is being recorded: retained interval per stream, gaps and invalid values."
    input_model = StatusInput

    async def run(self, args: StatusInput, session: ToolSession) -> dict:
        status = self.ctx.recorder.status().as_dict()
        prompt = self.ctx.prompts.get(session.prompt_token)
        if prompt is not None:  # times relative to the prompt: the model never needs absolute ones
            status["prompt_time_s"] = prompt.prompt_time
            for s in status["streams"]:
                s["retained_before_prompt_s"] = (None if s["retained_from"] is None
                                                 else round(prompt.prompt_time - s["retained_from"], 3))
        return status

    def summarize(self, args: StatusInput, data: dict) -> tuple[str, list[str]]:
        return f"{len(data['streams'])} streams, {sum(s['gaps'] for s in data['streams'])} gaps", []


@plugin("tool", "run_diagnosis")
class RunDiagnosisTool(Tool):
    name = "run_diagnosis"
    description = ("Run fault checks on targets (component ids or region:<name>) over an interval that ends "
                   "offset_s seconds before the prompt and lasts duration_s seconds. Returns the run id and, "
                   "per target, a finding id with verdict, hypotheses and coverage; or a rejection with its reason.")
    input_model = RunDiagnosisInput

    async def run(self, args: RunDiagnosisInput, session: ToolSession) -> dict:
        ctx = self.ctx
        request = DiagnosticRequest(prompt_token=session.prompt_token, targets=args.targets,
                                    interval=args.interval, checks=args.checks)
        ctx.log.append("request", role=session.role.value, request=request.model_dump(mode="json"))
        if session.role is Role.HARNESS:
            # oracle requests of a campaign: no prompt, absolute ends allowed, no budget
            prompt = ctx.prompts.get(session.prompt_token)
            prompt_time = prompt.prompt_time if prompt else ctx.recorder.source_time()
            options = {"allow_absolute": True, "enforce_budget": False}
        else:
            prompt = ctx.prompts.get(session.prompt_token)
            if prompt is None or not prompt.open:
                return self._rejected(Rejection(reason="the call carries no open prompt token"), session)
            prompt_time, options = prompt.prompt_time, {}
        result = await ctx.stage.arun(request, prompt_time, **options)
        if isinstance(result, Rejection):
            return self._rejected(result, session)
        ctx.store.put_run(result, session.prompt_token, session.role.value)
        ctx.log.append("findings", prompt_token=session.prompt_token, run_id=result.run_id,
                       findings=[f.compact() for f in result.findings])
        data = result.summary().model_dump(mode="json")
        data["rejected"] = False
        data["interval"] = {"before_prompt_from_s": round(prompt_time - result.t0, 3),
                            "before_prompt_to_s": round(prompt_time - result.t1, 3)}
        retained = ctx.recorder.retained()
        if retained is not None:  # how far back telemetry exists: asking for more adds nothing
            data["interval"]["retained_before_prompt_s"] = round(prompt_time - retained[0], 3)
        if session.role is not Role.HARNESS:
            data["requests_left"] = max(0, ctx.cfg.tools.n_iter - prompt.requests)
        return data

    def _rejected(self, rejection: Rejection, session: ToolSession) -> dict:
        self.ctx.log.append("rejection", role=session.role.value, prompt_token=session.prompt_token,
                            reason=rejection.reason, detail=rejection.detail)
        return rejection.model_dump(mode="json")

    def summarize(self, args: RunDiagnosisInput, data: dict) -> tuple[str, list[str]]:
        if data.get("rejected"):
            return f"rejected: {data['reason']}", []
        counts = ", ".join(f"{n} {verdict}" for verdict, n in data["verdict_counts"].items())
        return f"{data['run_id']}: {counts}", [f["finding_id"] for f in data["findings"]]


@plugin("tool", "get_finding")
class GetFindingTool(Tool):
    name = "get_finding"
    description = ("One finding in full: verdict, hypotheses, and for every check its result, explanation "
                   "and sample ranges, including the checks that were not evaluable and why.")
    input_model = GetFindingInput

    async def run(self, args: GetFindingInput, session: ToolSession) -> dict:
        finding = self.ctx.store.get(args.finding_id)
        if finding is None:
            raise ToolError(f"unknown finding {args.finding_id!r}")
        return finding.model_dump(mode="json") if args.include_series else finding.compact()

    def summarize(self, args: GetFindingInput, data: dict) -> tuple[str, list[str]]:
        return f"{data['component']}: {data['verdict']}", []


@plugin("tool", "simulate_correction")
class SimulateCorrectionTool(Tool):
    name = "simulate_correction"
    description = ("After the diagnosis: rebuild the motion the robot would have shown without the diagnosed "
                   "faults, from the recorded telemetry (no fault-free reference is used), so the operator can "
                   "replay it next to the analysed run. Returns, per finding, what was changed and by how much.")
    input_model = CorrectionInput

    async def run(self, args: CorrectionInput, session: ToolSession) -> dict:
        service = self.ctx.extras.get("corrections")
        if service is None:
            raise ToolError("the correction step is not available")
        prompt = self.ctx.prompts.get(session.prompt_token)
        if prompt is None or (not prompt.open and session.role is not Role.HARNESS):
            raise ToolError("the call carries no open prompt token")
        try:
            done = service.simulate(session.prompt_token, args.finding_ids)
        except KeyError as exc:
            raise ToolError(f"finding {exc.args[0]} was not produced for this prompt") from None
        return {"corrections": [c.view.model_dump(mode="json") for c in done]}

    def summarize(self, args: CorrectionInput, data: dict) -> tuple[str, list[str]]:
        moved = sum(1 for c in data["corrections"] if c["changes_motion"])
        return (f"{len(data['corrections'])} findings corrected, {moved} change the motion",
                [c["finding_id"] for c in data["corrections"]])
