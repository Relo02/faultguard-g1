from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict


class Model(BaseModel):
    """Base of every contract: unknown fields are rejected, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Verdict(str, Enum):
    HEALTHY = "HEALTHY"
    SUSPECTED = "SUSPECTED"
    CONFIRMED = "CONFIRMED"
    INCONCLUSIVE = "INCONCLUSIVE"


class RecordState(str, Enum):
    CONFIRMED = "CONFIRMED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    CLEARED = "CLEARED"
    DISMISSED = "DISMISSED"


class Decision(str, Enum):
    ACCEPT = "ACCEPT"
    DISMISS = "DISMISS"


class PlannerKind(str, Enum):
    LLM_VLM = "llm_vlm"
    RULE_BASED = "rule_based"
    STRUCTURED_FORM = "structured_form"


class Role(str, Enum):
    """Identity of a tool session; it selects the tool allowlist."""

    ORCHESTRATOR = "orchestrator"
    HARNESS = "harness"
