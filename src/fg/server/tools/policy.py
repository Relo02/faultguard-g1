"""Role allowlists, the per-prompt request budget, the tool trace and the prompt registry."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

from fg.schemas import Role, ToolTraceEntry

MAX_PROMPTS = 512  # prompts whose budget and trace are kept in memory


class RolePolicy:
    """Allowlist per role (DD Table 2.3). There is no write tool to allow."""

    def __init__(self, allow: dict[str, list[str]]) -> None:
        self._allow = {Role(role): frozenset(names) for role, names in allow.items()}

    def allowed(self, role: Role, tool: str) -> bool:
        return tool in self._allow.get(role, frozenset())

    def tools(self, role: Role) -> frozenset[str]:
        return self._allow.get(role, frozenset())


@dataclass
class PromptContext:
    token: str
    prompt_time: float
    text: str = ""
    open: bool = True
    trace: list[ToolTraceEntry] = field(default_factory=list)
    requests: int = 0
    tool_time_s: float = 0.0  # machine time spent in tools for this prompt (NFR2)


class PromptRegistry:
    """Prompts stamped by the UI Gateway. The prompt time of a token anchors the interval
    of every request made for it, so the model never supplies absolute times (FR12)."""

    def __init__(self) -> None:
        self._prompts: OrderedDict[str, PromptContext] = OrderedDict()
        self._counter = 0

    def open(self, prompt_time: float, text: str = "") -> PromptContext:
        self._counter += 1
        ctx = PromptContext(token=f"p-{self._counter:04d}", prompt_time=prompt_time, text=text)
        self._prompts[ctx.token] = ctx
        while len(self._prompts) > MAX_PROMPTS:
            self._prompts.popitem(last=False)
        return ctx

    def get(self, token: str | None) -> PromptContext | None:
        return self._prompts.get(token) if token else None

    def close(self, token: str) -> None:
        ctx = self._prompts.get(token)
        if ctx is not None:
            ctx.open = False


class PromptBudget:
    """At most N_iter diagnostic requests per prompt (FR14)."""

    def __init__(self, prompts: PromptRegistry, n_iter: int) -> None:
        self.prompts = prompts
        self.n_iter = n_iter

    def consume(self, token: str) -> bool:
        ctx = self.prompts.get(token)
        if ctx is None or not ctx.open or ctx.requests >= self.n_iter:
            return False
        ctx.requests += 1
        return True

    def remaining(self, token: str) -> int:
        ctx = self.prompts.get(token)
        return 0 if ctx is None or not ctx.open else max(0, self.n_iter - ctx.requests)


class ToolTrace:
    """The calls made for a prompt, in order (FR41)."""

    def __init__(self, prompts: PromptRegistry) -> None:
        self.prompts = prompts

    def record(self, token: str | None, tool: str, args: dict, ok: bool, summary: str = "",
               finding_ids: list[str] | None = None, error: str | None = None) -> ToolTraceEntry | None:
        ctx = self.prompts.get(token)
        if ctx is None:
            return None
        entry = ToolTraceEntry(seq=len(ctx.trace) + 1, tool=tool, args=args, ok=ok, summary=summary,
                               finding_ids=finding_ids or [], error=error)
        ctx.trace.append(entry)
        return entry

    def of(self, token: str) -> list[ToolTraceEntry]:
        ctx = self.prompts.get(token)
        return list(ctx.trace) if ctx else []
