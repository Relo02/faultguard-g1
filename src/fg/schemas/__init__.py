"""Data contracts shared by the trusted core, the agent host and the harness.

This package is a leaf: it imports nothing else from ``fg``. Everything that crosses
the trust boundary (tool inputs, findings, drafts, reports) is defined here, so both
sides validate against the same models and publish the same JSON Schema.
"""

from .common import Decision, PlannerKind, RecordState, Role, Verdict
from .conversation import (
    Clarification,
    ConversationReply,
    Draft,
    Feedback,
    FormDefaults,
    Refusal,
    Unavailable,
    VisualCheck,
)
from .finding import (
    EvidenceItem,
    FaultHypothesis,
    Finding,
    FindingSummary,
    NotEvaluableItem,
    RunResult,
    RunSummary,
)
from .records import FaultRecordView
from .report import (
    Answer,
    EvidenceRef,
    Report,
    ScopeCheck,
    ScopeView,
    ToolTraceEntry,
    VerdictView,
    Violation,
)
from .request import DiagnosticRequest, IntervalSpec, Rejection
from .tools import (
    CatalogueInput,
    FramesInput,
    GetFindingInput,
    RecordsInput,
    RunDiagnosisInput,
    StatusInput,
    ToolCall,
    ToolResult,
    ToolSpec,
    TopologyInput,
)

__all__ = [name for name in dir() if not name.startswith("_")]
