"""Model gateway client.

Speaks the OpenAI Chat Completions protocol with tool calling, which LiteLLM's proxy
(and vLLM, Ollama, OpenRouter, Azure-through-LiteLLM, ...) exposes. Point ``llm.base_url``
at the gateway and set ``llm.model`` to a model alias the gateway knows.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI

from .config import LLMSection

log = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass
class AssistantTurn:
    content: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: dict[str, int] = field(default_factory=dict)
    model: str | None = None  # model name reported by the gateway (may differ from the requested alias)

    def as_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.raw_arguments}}
                for tc in self.tool_calls
            ]
        return msg


class LLMClient:
    def __init__(self, cfg: LLMSection, client: OpenAI | None = None):
        self.cfg = cfg
        self.client = client or OpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key.get_secret_value(),
            timeout=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            default_headers=cfg.extra_headers or None,
        )

    def reachable(self, timeout: float = 10.0) -> bool:
        """Does the model gateway answer at all? (Lists models; doesn't run one, unlike `ping`.)"""
        try:
            self.client.with_options(timeout=timeout, max_retries=0).models.list()
            return True
        except Exception:
            return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str | None = None,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
        user: str | None = None,
        tool_choice: str = "auto",
    ) -> AssistantTurn:
        params: dict[str, Any] = {"model": model or self.cfg.model, "messages": messages}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
            if self.cfg.parallel_tool_calls is not None:
                params["parallel_tool_calls"] = self.cfg.parallel_tool_calls
        temp = temperature if temperature is not None else self.cfg.temperature
        if temp is not None:
            params["temperature"] = temp
        if self.cfg.max_tokens:
            params["max_tokens"] = self.cfg.max_tokens
        if user:
            params["user"] = user
        extra_body = dict(self.cfg.extra_body)
        if self.cfg.send_metadata and metadata:
            extra_body["metadata"] = {**extra_body.get("metadata", {}), **metadata}
        if extra_body:
            params["extra_body"] = extra_body

        resp = self.client.chat.completions.create(**params)
        if not resp.choices:
            raise RuntimeError("Model gateway returned no choices")
        choice = resp.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw) if raw.strip() else {}
                if args in ([], None):  # some models send an empty list for "no arguments"
                    args = {}
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
                err = None
            except (ValueError, json.JSONDecodeError) as exc:
                args, err = {}, f"Could not parse tool arguments as a JSON object: {exc}"
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args, raw_arguments=raw, parse_error=err))
        usage = {}
        if getattr(resp, "usage", None):
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens or 0,
                "completion_tokens": resp.usage.completion_tokens or 0,
            }
        return AssistantTurn(content=msg.content, tool_calls=calls, finish_reason=choice.finish_reason, usage=usage,
                             model=getattr(resp, "model", None) or None)

    def ping(self) -> str:
        """Lightweight connectivity check used by `gitlab-agent check`."""
        turn = self.chat([{"role": "user", "content": "Reply with the single word: ok"}])
        return (turn.content or "").strip()
