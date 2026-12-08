"""Models other than Claude served behind an OpenAI-compatible ``/chat/completions``
endpoint (for example a local model server). Uses only the standard library, so it adds
no dependency; set ``orchestrator.llm.base_url`` and ``model``."""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request

from fg.core.config import LLMConfig
from fg.core.plugins import plugin
from fg.schemas import ToolSpec

from ..llm import LLMError, LLMReply, LLMToolCall


@plugin("llm_provider", "openai_compatible")
class OpenAICompatibleLLMClient:
    def __init__(self, cfg: LLMConfig) -> None:
        if not cfg.base_url:
            raise LLMError("orchestrator.llm.base_url is required for the openai_compatible provider")
        self.cfg = cfg
        self.url = cfg.base_url.rstrip("/") + "/chat/completions"

    async def complete(self, system: str, messages: list[dict], tools: list[ToolSpec],
                       timeout: float) -> LLMReply:
        body = {
            "model": self.cfg.model, "max_tokens": self.cfg.max_tokens,
            "messages": [{"role": "system", "content": system}, *(m for msg in messages for m in _to_api(msg))],
            "tools": [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                        "parameters": t.input_schema}} for t in tools],
        }
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.cfg.api_key_env or "")
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers, method="POST")

        def send() -> dict:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - configured URL
                return json.loads(response.read().decode("utf-8"))

        try:
            data = await asyncio.to_thread(send)
            message = data["choices"][0]["message"]
            calls = [LLMToolCall(c["id"], c["function"]["name"], json.loads(c["function"]["arguments"] or "{}"))
                     for c in message.get("tool_calls") or []]
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(f"the model service cannot be reached: {type(exc).__name__}") from exc
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("the model's reply cannot be parsed") from exc
        if any(not isinstance(c.args, dict) for c in calls):
            raise LLMError("the model produced a tool call with invalid arguments")
        return LLMReply(text=(message.get("content") or "").strip(), tool_calls=calls)


def _to_api(message: dict) -> list[dict]:
    role = message["role"]
    if role == "user":
        return [{"role": "user", "content": message["content"]}]
    if role == "assistant":
        out: dict = {"role": "assistant", "content": message.get("content") or None}
        if message.get("tool_calls"):
            out["tool_calls"] = [{"id": c.id, "type": "function",
                                  "function": {"name": c.name, "arguments": json.dumps(c.args)}}
                                 for c in message["tool_calls"]]
        return [out]
    return [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in message["results"]]
