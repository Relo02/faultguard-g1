"""The Tool interface. A tool is one class registered with ``@plugin("tool", name)`` and
named in a role's allowlist (NFR14)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from fg.core.config import AppConfig
from fg.core.sessionlog import SessionLog
from fg.core.topology import RobotTopology
from fg.schemas import Role, ToolSpec

if TYPE_CHECKING:  # the tools depend on interfaces; the composition root provides the objects
    from ..records import FaultRecordService
    from ..recorder import ISnapshotProvider
    from ..repository import FindingsStore
    from ..stage import CheckCatalogue, IDiagnosticStage
    from .policy import PromptRegistry


class ToolError(Exception):
    """A failure that is reported to the caller as a structured error, not a crash."""


@dataclass(frozen=True)
class ToolSession:
    """Who is calling: the role of the MCP session and the prompt the call belongs to."""

    role: Role
    prompt_token: str | None = None


@dataclass
class ToolContext:
    """What tools may use. None of it gives write access to findings, records or
    configuration: ``run_diagnosis`` creates findings only through the Stage."""

    cfg: AppConfig
    topology: RobotTopology
    catalogue: "CheckCatalogue"
    recorder: "ISnapshotProvider"
    stage: "IDiagnosticStage"
    store: "FindingsStore"
    records: "FaultRecordService"
    prompts: "PromptRegistry"
    log: SessionLog
    extras: dict[str, Any] = field(default_factory=dict)


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]

    def __init__(self, ctx: ToolContext) -> None:
        self.ctx = ctx

    @abstractmethod
    async def run(self, args: Any, session: ToolSession) -> dict:
        """Return data fields only (NFR19). Raise :class:`ToolError` for a failure."""

    def summarize(self, args: Any, data: dict) -> tuple[str, list[str]]:
        """One line for the tool trace of the report, and the finding ids produced."""
        return "", []

    @classmethod
    def spec(cls) -> ToolSpec:
        return ToolSpec(name=cls.name, description=cls.description,
                        input_schema=cls.input_model.model_json_schema())
