from __future__ import annotations

from typing import Literal

from pydantic import Field

from .common import Model


class IntervalSpec(Model):
    """An interval of source time, relative to the prompt time.

    The interval ends ``offset_s`` seconds before the prompt and lasts ``duration_s``
    seconds (the configured default when omitted). The trusted core turns it into
    absolute source times, so the language model never handles them. An absolute
    ``end`` is accepted only from the harness and the structured form.
    """

    end: Literal["prompt"] | float = "prompt"
    offset_s: float = Field(0.0, ge=0.0)
    duration_s: float | None = Field(None, gt=0.0)


class DiagnosticRequest(Model):
    """A structured order to the Diagnostic Stage (input of ``run_diagnosis``)."""

    prompt_token: str | None = None
    targets: list[str] = Field(
        min_length=1,
        description="Component ids (joint:..., sensor:..., stream:...) or regions (region:...).",
    )
    interval: IntervalSpec = IntervalSpec()
    checks: list[str] = Field(
        default_factory=list,
        description="Check ids from list_fault_checks. Empty selects the default screening checks.",
    )


class Rejection(Model):
    """An invalid request: nothing was executed."""

    rejected: Literal[True] = True
    reason: str
    detail: dict = Field(default_factory=dict)
