"""Claude through the official Anthropic SDK (``pip install faultguard-g1[llm]``).

Credentials are resolved by the SDK: ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN`` or an
``ant auth login`` profile. Thinking is adaptive (always on for the default model); its
blocks are returned to the API unchanged on the next call of the same prompt.
"""

from __future__ import annotations

import os

from fg.core.config import LLMConfig
from fg.core.plugins import plugin
from fg.schemas import ToolSpec

from ..llm import LLMError, LLMReply, LLMToolCall

FALLBACK_BETA = "server-side-fallback-2026-07-01"


@plugin("llm_provider", "anthropic")
class AnthropicLLMClient:
    def __init__(self, cfg: LLMConfig) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the installation
            raise LLMError("the 'anthropic' package is not installed (pip install 'faultguard-g1[llm]')") from exc
        self._sdk = anthropic
        self.cfg = cfg
        options: dict = {"max_retries": 0}  # the Fallback Planner, not a retry, handles a failure
        if cfg.base_url:
            options["base_url"] = cfg.base_url
        key = os.environ.get(cfg.api_key_env) if cfg.api_key_env and cfg.api_key_env != "ANTHROPIC_API_KEY" else None
        if key:
            options["api_key"] = key
        self.client = anthropic.AsyncAnthropic(**options)

    async def complete(self, system: str, messages: list[dict], tools: list[ToolSpec],
                       timeout: float) -> LLMReply:
        sdk = self._sdk
        try:
            # fallbacks: if a safety classifier declines, the API re-runs the request on
            # another model inside the same call instead of failing the prompt
            response = await self.client.beta.messages.create(
                model=self.cfg.model, max_tokens=self.cfg.max_tokens,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=[_to_api(m) for m in messages],
                tools=[{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                       for t in tools],
                thinking={"type": "adaptive"}, output_config={"effort": self.cfg.effort},
                betas=[FALLBACK_BETA], fallbacks="default", timeout=timeout,
            )
        except sdk.APITimeoutError as exc:
            raise LLMError("the model did not answer in time") from exc
        except sdk.AuthenticationError as exc:
            raise LLMError("the model service rejected the credentials") from exc
        except sdk.RateLimitError as exc:
            raise LLMError("the model service is rate limited") from exc
        except sdk.APIStatusError as exc:
            raise LLMError(f"the model service returned an error ({exc.status_code})") from exc
        except sdk.APIConnectionError as exc:
            raise LLMError("the model service cannot be reached") from exc
        if response.stop_reason == "refusal":
            raise LLMError("the model declined the request")
        if response.stop_reason == "max_tokens":
            raise LLMError("the model's reply was cut off")
        text, calls = [], []
        for block in response.content:
            if block.type == "text":
                text.append(block.text)
            elif block.type == "tool_use":
                if not isinstance(block.input, dict):
                    raise LLMError("the model produced a tool call with invalid arguments")
                calls.append(LLMToolCall(block.id, block.name, dict(block.input)))
        return LLMReply(text="\n".join(text).strip(), tool_calls=calls, raw=response.content)


def _to_api(message: dict) -> dict:
    role = message["role"]
    if role == "user":
        return {"role": "user", "content": message["content"]}
    if role == "assistant":
        if message.get("raw") is not None:
            return {"role": "assistant", "content": message["raw"]}
        blocks: list[dict] = [{"type": "text", "text": message["content"]}] if message.get("content") else []
        blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args}
                   for c in message.get("tool_calls", [])]
        return {"role": "assistant", "content": blocks}
    results = []
    for r in message["results"]:  # all results of one turn in one user message
        content: list[dict] = [{"type": "text", "text": r["content"]}]
        content += [{"type": "image", "source": {"type": "base64", "media_type": i["media_type"], "data": i["data"]}}
                    for i in r.get("images", [])]
        results.append({"type": "tool_result", "tool_use_id": r["id"], "content": content,
                        "is_error": bool(r.get("is_error"))})
    return {"role": "user", "content": results}

