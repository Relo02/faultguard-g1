"""Messages of ``IConversation``, the narrow interface between UI Gateway and Orchestrator."""

from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import Field

from .common import Model, PlannerKind
from .request import IntervalSpec


class VisualCheck(Model):
    """What the language model saw in the camera frames about one finding. It is the model's
    reading of pictures, not a measurement: it is shown next to the verdict and never changes it."""

    finding_id: str
    agreement: Literal["agrees", "disagrees", "not_visible"]
    note: str = Field("", max_length=400)


class Draft(Model):
    """The orchestrator's proposed explanation. Never shown before assembly and validation.

    It carries no verdict field on purpose: verdict, fault type, confidence and location
    are filled in by the Report Assembler from the cited findings.
    """

    kind: Literal["draft"] = "draft"
    cited_finding_ids: list[str] = Field(default_factory=list)
    effect: str = ""
    reason: str = ""
    narrative: str = ""
    visual_checks: list[VisualCheck] = Field(default_factory=list)
    composed_by: PlannerKind = PlannerKind.LLM_VLM
    use_template: bool = False
    missing_context: list[str] = Field(default_factory=list)


class Clarification(Model):
    kind: Literal["clarification"] = "clarification"
    question: str


class Refusal(Model):
    kind: Literal["refusal"] = "refusal"
    message: str


class FormDefaults(Model):
    targets: list[str] = Field(default_factory=list)
    interval: IntervalSpec = IntervalSpec()
    checks: list[str] = Field(default_factory=list)


class Unavailable(Model):
    """The language model could not be used; the form is offered instead (FR53)."""

    kind: Literal["unavailable"] = "unavailable"
    reason: str
    form_defaults: FormDefaults = FormDefaults()


class Feedback(Model):
    """Grounding violations returned once to the orchestrator (FR37)."""

    violations: list[dict]


ConversationReply = Annotated[
    Union[Draft, Clarification, Refusal, Unavailable], Field(discriminator="kind")
]
