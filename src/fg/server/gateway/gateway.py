"""UIGateway (DD Table 2.9): the single entry point of the operator and of the harness."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from fg.core.config import AppConfig
from fg.core.sessionlog import SessionLog
from fg.core.topology import RobotTopology
from fg.schemas import (
    Answer, Clarification, Decision, DiagnosticRequest, Draft, FaultRecordView, Feedback, FormDefaults,
    IntervalSpec, PlannerKind, RecordState, Refusal, Rejection, Unavailable,
)

from ..reports import render_text
from .conversation import IConversation

if TYPE_CHECKING:
    from ..records import FaultRecordService
    from ..recorder import ISnapshotProvider
    from ..reports import ReportAssembler
    from ..repository import FindingsStore, SnapshotArchive
    from ..stage import CheckCatalogue, IDiagnosticStage
    from ..tools import PromptRegistry, ToolTrace

Subscriber = Callable[[str, dict], None]
MAX_PLOT_POINTS = 4000


class UIGateway:
    def __init__(self, cfg: AppConfig, topology: RobotTopology, catalogue: "CheckCatalogue",
                 recorder: "ISnapshotProvider", stage: "IDiagnosticStage", store: "FindingsStore",
                 archive: "SnapshotArchive", records: "FaultRecordService", assembler: "ReportAssembler",
                 prompts: "PromptRegistry", trace: "ToolTrace", conversation: IConversation,
                 log: SessionLog) -> None:
        self.cfg, self.topology, self.catalogue = cfg, topology, catalogue
        self.recorder, self.stage, self.store, self.archive = recorder, stage, store, archive
        self.records, self.assembler, self.prompts, self.trace = records, assembler, prompts, trace
        self.conversation, self.log = conversation, log
        self._subscribers: list[Subscriber] = []
        records.subscribe(lambda view, transition: self._publish(
            "record", {"record": view.model_dump(mode="json"), "transition": transition}))

    # ---- push events (WebSocket) -------------------------------------------------------
    def subscribe(self, subscriber: Subscriber) -> Callable[[], None]:
        self._subscribers.append(subscriber)
        return lambda: self._subscribers.remove(subscriber) if subscriber in self._subscribers else None

    def _publish(self, event: str, data: dict) -> None:
        for subscriber in list(self._subscribers):
            try:
                subscriber(event, data)
            except Exception:  # noqa: BLE001 - a broken client must not affect the others
                pass

    # ---- prompts -----------------------------------------------------------------------
    async def on_prompt(self, text: str) -> Answer:
        started = time.perf_counter()
        prompt_time = self.recorder.source_time()
        if prompt_time is None:
            ctx = self.prompts.open(0.0, text)
            self.prompts.close(ctx.token)
            return Answer(kind="refusal", prompt_token=ctx.token, prompt_time=0.0,
                          text="No telemetry has been recorded yet, so there is nothing to examine.")
        ctx = self.prompts.open(prompt_time, text)
        self.log.append("prompt", prompt_token=ctx.token, prompt_time=prompt_time, text=text)
        waited = 0.0

        async def ask(call) -> Any:
            nonlocal waited
            t = time.perf_counter()
            try:
                return await call
            except Exception as exc:  # noqa: BLE001
                return Unavailable(reason=f"the Orchestrator failed: {type(exc).__name__}")
            finally:
                waited += time.perf_counter() - t

        reply = await ask(self.conversation.handle(text, ctx.token, prompt_time))
        self.log.append("reply", prompt_token=ctx.token, reply=reply.model_dump(mode="json"))
        answer: Answer
        if isinstance(reply, Draft):
            assembly = self.assembler.assemble(reply, ctx.token, final=self.cfg.reports.revisions < 1)
            attempts = 0
            while assembly.report is None:
                attempts += 1
                last = attempts >= self.cfg.reports.revisions
                revised = await ask(self.conversation.revise(
                    ctx.token, Feedback(violations=[v.model_dump() for v in assembly.violations])))
                self.log.append("reply", prompt_token=ctx.token, revision=attempts,
                                reply=revised.model_dump(mode="json"))
                if not isinstance(revised, Draft):  # no usable revision: the findings speak for themselves
                    revised = reply.model_copy(update={"use_template": True})
                assembly = self.assembler.assemble(revised, ctx.token, final=last, revised=True)
            report = assembly.report
            answer = Answer(kind="report", prompt_token=ctx.token, prompt_time=prompt_time,
                            text=render_text(report), report=report)
        elif isinstance(reply, Clarification):
            answer = Answer(kind="clarification", prompt_token=ctx.token, prompt_time=prompt_time,
                            text=reply.question)
        elif isinstance(reply, Refusal):
            answer = Answer(kind="refusal", prompt_token=ctx.token, prompt_time=prompt_time, text=reply.message)
        else:
            answer = Answer(kind="unavailable", prompt_token=ctx.token, prompt_time=prompt_time,
                            text=f"The language model is unavailable ({reply.reason}). Use the structured "
                                 f"request form: it runs the same checks without the model.",
                            form_defaults=reply.form_defaults)
        self.prompts.close(ctx.token)
        total = time.perf_counter() - started
        # the Orchestrator's time is the model's, except the part spent inside our tools
        answer = answer.model_copy(update={
            "total_time_s": round(total, 4), "machine_time_s": round(total - waited + ctx.tool_time_s, 4)})
        self.log.append("answer", prompt_token=ctx.token, kind=answer.kind, total_time_s=answer.total_time_s,
                        machine_time_s=answer.machine_time_s, requests=ctx.requests)
        self._publish("answer", {"prompt_token": ctx.token, "kind": answer.kind})
        return answer

    # ---- structured request form (FR50, FR53): no language model, no Orchestrator ----------
    async def on_form(self, targets: list[str], interval: IntervalSpec | None = None,
                      checks: list[str] | None = None, *, token: str | None = None,
                      text: str = "") -> Answer:
        started = time.perf_counter()
        origin = self.prompts.get(token)
        now = self.recorder.source_time()
        prompt_time = origin.prompt_time if origin else (now if now is not None else 0.0)
        ctx = self.prompts.open(prompt_time, text or (origin.text if origin else "(structured request)"))
        request = DiagnosticRequest(prompt_token=ctx.token, targets=targets,
                                    interval=interval or IntervalSpec(), checks=checks or [])
        self.log.append("prompt", prompt_token=ctx.token, prompt_time=prompt_time, text=ctx.text,
                        form=True, follows=token)
        self.log.append("request", role="form", request=request.model_dump(mode="json"))
        result = await self.stage.arun(request, prompt_time, allow_absolute=True, enforce_budget=False)
        args = request.model_dump(mode="json", exclude={"prompt_token"})
        if isinstance(result, Rejection):
            self.log.append("rejection", role="form", prompt_token=ctx.token, reason=result.reason,
                            detail=result.detail)
            self.trace.record(ctx.token, "run_diagnosis", args, False, f"rejected: {result.reason}",
                              error=result.reason)
            self.prompts.close(ctx.token)
            return Answer(kind="refusal", prompt_token=ctx.token, prompt_time=prompt_time,
                          text=f"The request was rejected: {result.reason}.")
        self.store.put_run(result, ctx.token, "form")
        self.log.append("findings", prompt_token=ctx.token, run_id=result.run_id,
                        findings=[f.compact() for f in result.findings])
        counts = ", ".join(f"{n} {v}" for v, n in result.summary().verdict_counts.items())
        self.trace.record(ctx.token, "run_diagnosis", args, True, f"{result.run_id}: {counts}",
                          [f.finding_id for f in result.findings])
        report = self.assembler.templated(ctx.token, composed_by=PlannerKind.STRUCTURED_FORM)
        self.prompts.close(ctx.token)
        elapsed = round(time.perf_counter() - started, 4)
        self.log.append("answer", prompt_token=ctx.token, kind="report", total_time_s=elapsed,
                        machine_time_s=elapsed, requests=1)
        self._publish("answer", {"prompt_token": ctx.token, "kind": "report"})
        return Answer(kind="report", prompt_token=ctx.token, prompt_time=prompt_time, text=render_text(report),
                      report=report, machine_time_s=elapsed, total_time_s=elapsed)

    def form_options(self) -> dict:
        stage = self.cfg.stage
        return {
            "topology": self.topology.describe(),
            "checks": self.catalogue.entries(),
            "screening_checks": [c for c in stage.screening_checks if c in self.catalogue],
            "default_interval_s": stage.default_interval_s, "max_interval_s": stage.max_interval_s,
            "defaults": FormDefaults().model_dump(mode="json"),
        }

    # ---- decisions (FR43, FR46): reachable only from here ------------------------------------
    def decide(self, record_id: str, decision: Decision, by: str = "operator", comment: str | None = None,
               *, automatic: bool = False) -> FaultRecordView:
        view = self.records.decide(record_id, decision, by, comment, automatic=automatic)
        self.log.append("decision", record_id=record_id, decision=Decision(decision).value, by=by,
                        automatic=automatic, comment=comment)
        return view

    # ---- read models of the interface ----------------------------------------------------------
    def list_records(self, component: str | None = None, state: RecordState | None = None) -> list[dict]:
        out = []
        for r in self.records.query(component, state):
            item = r.model_dump(mode="json")
            item["component_label"] = self.topology.label(r.component)
            item["fault_label"] = self.catalogue.fault_label(r.fault_type)
            out.append(item)
        return out

    def status(self) -> dict:
        status = self.recorder.status().as_dict()
        status["orchestrator_connected"] = bool(getattr(self.conversation, "connected", True))
        status["planner"] = getattr(self.conversation, "planner", None)
        status["source"] = self.cfg.source.kind
        return status

    def evidence(self, finding_id: str) -> dict | None:
        """What the evidence view plots: the finding and the signals of its component from
        the run's archived snapshot (FR48)."""
        finding = self.store.get(finding_id)
        if finding is None:
            return None
        params = self.cfg.stage.state_machine.for_class(finding.component_class)
        out: dict = {
            "finding": finding.model_dump(mode="json"),
            "component_label": self.topology.label(finding.component),
            "thresholds": {"theta_s": params.theta_s, "theta_c": params.theta_c, "theta_h": params.theta_h},
            "labels": {e.check: self.catalogue.fault_label(e.fault_type) for e in finding.evidence},
            "signals": [],
        }
        snapshot = self.archive.load(finding.run_id)
        component = self.topology.components.get(finding.component)
        if snapshot is None or component is None:
            return out
        for name, ref in component.signals.items():
            sl = snapshot.slices.get(ref.stream)
            if sl is None or len(sl) == 0:
                continue
            step = max(1, len(sl) // MAX_PLOT_POINTS)
            channels = [ref.channel] if ref.channel is not None else list(range(len(sl.channels)))
            for ch in channels:
                values = np.where(sl.valid[::step, ch], sl.values[::step, ch], np.nan)
                out["signals"].append({
                    "name": name if ref.channel is not None else f"{name}:{sl.channels[ch]}",
                    "stream": ref.stream, "t": np.round(sl.src_ts[::step], 4).tolist(),
                    "seq": sl.seq[::step].tolist(),
                    "v": [None if np.isnan(v) else round(float(v), 5) for v in values],
                    "gaps": [list(g) for g in sl.gaps],
                })
        return out

    def log_tail(self, n: int = 200) -> list[dict]:
        return self.log.entries(tail=n)
