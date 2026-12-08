"""Inputs of the MCP tools (DD Table 2.3). Their JSON Schema is published to the client."""

from __future__ import annotations

from pydantic import Field

from .common import Model, RecordState
from .request import IntervalSpec


FRAMES_WITH_IMAGES = "with images"  # end of the trace line of get_recent_frames when pictures were returned


class TopologyInput(Model):
    region: str | None = Field(None, description="Region name; omit for the whole robot.")


class FramesInput(Model):
    n: int = Field(2, ge=1, le=8, description="Number of camera frames.")
    interval: IntervalSpec | None = Field(
        None, description="Take the frames spread evenly over this interval (given like the interval of "
                          "run_diagnosis) instead of the most recent ones.")


class CorrectionInput(Model):
    finding_ids: list[str] = Field(
        default_factory=list,
        description="Findings to correct; empty for every CONFIRMED finding of this prompt.")


class CatalogueInput(Model):
    component_class: str | None = Field(None, description="Only checks applying to this class.")


class RecordsInput(Model):
    component: str | None = None
    state: RecordState | None = None


class StatusInput(Model):
    pass


class RunDiagnosisInput(Model):
    targets: list[str] = Field(min_length=1, description="Component ids or region:<name>.")
    interval: IntervalSpec = IntervalSpec()
    checks: list[str] = Field(
        default_factory=list, description="Check ids; empty runs the default screening checks."
    )


class GetFindingInput(Model):
    finding_id: str
    include_series: bool = Field(False, description="Include per-window likelihoods.")


class ToolSpec(Model):
    name: str
    description: str
    input_schema: dict


class ToolCall(Model):
    kind: str = "tool_call"
    name: str
    args: dict = Field(default_factory=dict)


class ToolResult(Model):
    """Structured result of a tool call: data fields only, never instructions (NFR19)."""

    ok: bool
    data: dict = Field(default_factory=dict)
    error: str | None = None
