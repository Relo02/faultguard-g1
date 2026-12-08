"""Agent Loop (FR9-FR16): guard, planner steps, tool calls, draft."""

from __future__ import annotations

from collections import OrderedDict

from fg.schemas import Clarification, ConversationReply, Draft, Feedback, PlannerKind, ToolCall, ToolResult

from .guard import ActionGuard
from .planner import Planner, PromptState, templated_draft
from .tools_client import IToolClient

KEPT_PROMPTS = 32  # prompts whose state is kept for a possible revision


class AgentLoop:
    """Implements ``IConversation``. A step limit bounds the number of planner steps
    independently of the request budget, which the trusted core enforces."""

    def __init__(self, planner: Planner, tools: IToolClient, guard: ActionGuard, max_steps: int) -> None:
        self.planner, self.tools, self.guard, self.max_steps = planner, tools, guard, max_steps
        self._states: OrderedDict[str, PromptState] = OrderedDict()

    async def handle(self, prompt: str, token: str, prompt_time: float) -> ConversationReply:
        refusal = self.guard.check(prompt)
        if refusal is not None:  # before any model or tool call
            return refusal
        state = PromptState(prompt=prompt, token=token, tools=await self.tools.list_tools())
        self._states[token] = state
        while len(self._states) > KEPT_PROMPTS:
            self._states.popitem(last=False)
        # planners bound their own model calls; this bounds tool calls whatever the planner does
        for _ in range(4 * self.max_steps):
            step = await self.planner.next_step(state)
            if not isinstance(step, ToolCall):
                return step
            try:
                result = await self.tools.call(step.name, step.args, token)
            except Exception as exc:  # noqa: BLE001 - a failed tool is context that is missing (FR54)
                result = ToolResult(ok=False, error=f"tool call failed: {type(exc).__name__}")
            if not result.ok and step.name != "run_diagnosis":
                state.missing_context.append(f"{step.name}: {result.error}")
            state.history.append((step, result))
        if state.runs():
            draft = templated_draft(state, PlannerKind.RULE_BASED)
            return draft.model_copy(update={"missing_context": [*draft.missing_context, "step limit reached"]})
        return Clarification(question="I could not settle on what to examine. Which part of the robot, "
                                      "and over which period, should I check?")

    async def revise(self, token: str, feedback: Feedback) -> ConversationReply:
        state = self._states.get(token)
        if state is None:
            return Draft(use_template=True, composed_by=PlannerKind.RULE_BASED)
        return await self.planner.revise(state, feedback)
