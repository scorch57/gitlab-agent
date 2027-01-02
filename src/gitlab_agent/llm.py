"""Model gateway client.

Speaks the OpenAI Chat Completions protocol with tool calling, which LiteLLM's proxy
(and vLLM, Ollama, OpenRouter, Azure-through-LiteLLM, ...) exposes. Point ``llm.base_url``
at the gateway and set ``llm.model`` to a model alias the gateway knows.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from openai import APIError, APIStatusError, BadRequestError, OpenAI

from .config import LLMSection
from .spending import SPENT, BudgetSpent, SpendTracker, is_spent

log = logging.getLogger(__name__)

REPETITION = "repetition"   # finish reason of a reply we stopped because it kept repeating itself
REWRITE = "rewrite"         # finish reason of a tool call the caller's `watch` stopped (see agent/rewrites.py)
TEXT_LIMIT = "text_limit"   # finish reason of a reply we stopped because it was long and still had no tool call
_CHECK_EVERY = 500          # characters between two looks at a reply that is being written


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


def _tool_call(call_id: str, name: str, arguments: str | None) -> ToolCall:
    raw = arguments or "{}"
    try:
        args = json.loads(raw) if raw.strip() else {}
        if args in ([], None):  # some models send an empty list for "no arguments"
            args = {}
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        err = None
    except (ValueError, json.JSONDecodeError) as exc:
        args, err = {}, f"Could not parse tool arguments as a JSON object: {exc}"
    return ToolCall(id=call_id, name=name, arguments=args, raw_arguments=raw, parse_error=err)


def _closed(arguments: str) -> str:
    """Complete the JSON of a tool call that was stopped inside a string, so what it was writing can be read. Such a
    call is never run."""
    for cut in (arguments, arguments.rstrip("\\"), arguments[:-6]):      # the end may be half an escape sequence
        for end in ('"}', "}", '"]}'):
            try:
                json.loads(cut + end)
                return cut + end
            except ValueError:
                continue
    return arguments


def _broke_off(exc: Exception) -> bool:
    """The connection failed in the middle of a reply. The HTTP library under the SDK differs between its versions."""
    return isinstance(exc, APIError) or type(exc).__module__.split(".")[0] in ("httpx", "httpx2", "httpcore", "httpcore2")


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
        self._stream = cfg.stream
        self._no_stream: set[str] = set()
        self.spending: SpendTracker | None = None     # set by build_app: counts replies and stops when the budget is used up

    def reachable(self, timeout: float = 10.0) -> bool:
        """Does the model gateway answer at all? (Lists models; doesn't run one, unlike `ping`.)"""
        try:
            self.client.with_options(timeout=timeout, max_retries=0).models.list()
            return True
        except Exception:
            return False

    def probe_budget(self) -> None:
        """One token, to read the key's spend from the reply's headers. Goes out even if the budget looked used up."""
        self._guarded(lambda: self._complete({"model": self.cfg.model, "max_tokens": 1,
                                              "messages": [{"role": "user", "content": "ok"}]}))

    def _guarded(self, call: Any) -> Any:
        try:
            return call()
        except (APIStatusError, APIError) as exc:
            if self.spending is None or not is_spent(exc):
                raise
            self.spending.refused(str(exc))
            raise BudgetSpent(f"{SPENT}: {str(exc)[:300]}") from exc

    def _count(self, resp: Any, usage: dict[str, int], model: str, *, streamed: bool) -> None:
        if self.spending is None:
            return
        try:
            self.spending.reply(getattr(resp, "headers", None), usage, model, streamed=streamed)
        except Exception:                # bookkeeping never costs a reply
            log.warning("Could not record what a reply cost", exc_info=True)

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
        max_tokens: int | None = None,
        watch: Callable[[str, str], bool] | None = None,
        max_text: int = 0,
    ) -> AssistantTurn:
        """One reply. ``max_tokens`` lowers llm.max_tokens for this call; it never raises it. ``watch`` sees each tool call
        while it is written (name, JSON so far) and returns True to stop it.
        ``max_text`` stops a reply that has this many characters of text and no tool call yet (0 = never)."""
        if self.spending is not None:
            self.spending.check(model)
        params: dict[str, Any] = {"model": model or self.cfg.model, "messages": messages}
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice
            if self.cfg.parallel_tool_calls is not None:
                params["parallel_tool_calls"] = self.cfg.parallel_tool_calls
        temp = temperature if temperature is not None else self.cfg.temperature
        if temp is not None:
            params["temperature"] = temp
        if limit := min((n for n in (self.cfg.max_tokens, max_tokens) if n), default=None):
            params["max_tokens"] = limit
        if user:
            params["user"] = user
        extra_body = dict(self.cfg.extra_body)
        if self.cfg.send_metadata and metadata:
            extra_body["metadata"] = {**extra_body.get("metadata", {}), **metadata}
        if extra_body:
            params["extra_body"] = extra_body

        can_stream = self._stream and params["model"] not in self._no_stream
        return self._guarded(lambda: (can_stream and self._chat_streaming(params, watch, max_text)) or self._complete(params))

    def _complete(self, params: dict[str, Any]) -> AssistantTurn:
        raw = None
        if self.spending is not None:
            raw = self.client.chat.completions.with_raw_response.create(**params)
            resp = raw.parse()
        else:
            resp = self.client.chat.completions.create(**params)
        if not resp.choices:
            raise RuntimeError("Model gateway returned no choices")
        choice = resp.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            calls.append(_tool_call(tc.id, tc.function.name, tc.function.arguments))
        usage = {}
        if getattr(resp, "usage", None):
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens or 0,
                "completion_tokens": resp.usage.completion_tokens or 0,
            }
        self._count(raw, usage, params["model"], streamed=False)
        return AssistantTurn(content=msg.content, tool_calls=calls, finish_reason=choice.finish_reason, usage=usage,
                             model=getattr(resp, "model", None) or None)

    def _chat_streaming(self, params: dict[str, Any], watch: Any = None, max_text: int = 0) -> AssistantTurn | None:
        """The same reply, read while it is written, so one that gets stuck repeating itself is stopped after seconds
        instead of running to the output limit. None if this gateway or model can't stream (then it isn't tried again)."""
        model_name = params["model"]
        for attempt in range(self.cfg.max_retries + 1):
            try:
                stream = self.client.chat.completions.create(**params, stream=True,
                                                             stream_options={"include_usage": True})
            except BadRequestError as exc:
                if "stream" not in str(exc).lower():
                    raise
                log.warning("The model gateway refuses streaming for %s; replies can't be stopped early: %s", model_name, exc)
                self._no_stream.add(model_name)
                return None
            try:
                turn = self._read_stream(stream, model_name, watch, max_text)
            except APIStatusError:
                raise
            except Exception as exc:
                if is_spent(exc) or attempt >= self.cfg.max_retries or not _broke_off(exc):
                    raise
                log.warning("The model's reply broke off (%s); asking again", type(exc).__name__)
                continue
            if turn is None:
                log.warning("The model gateway answered a streaming request for %s without a stream; not streaming it any more", model_name)
                self._no_stream.add(model_name)
            return turn
        return None

    def _read_stream(self, stream: Any, asked: str, watch: Any = None, max_text: int = 0) -> AssistantTurn | None:
        from .agent.repetition import stuck_while_writing      # the agent package imports this module

        text, calls = "", {}
        finish = model = None
        usage: dict[str, int] = {}
        chunks = looked = 0
        try:
            for chunk in stream:
                model = getattr(chunk, "model", None) or model
                if getattr(chunk, "usage", None):
                    usage = {"prompt_tokens": chunk.usage.prompt_tokens or 0,
                             "completion_tokens": chunk.usage.completion_tokens or 0}
                if not chunk.choices:
                    continue
                chunks += 1
                choice = chunk.choices[0]
                finish = choice.finish_reason or finish
                delta = choice.delta
                text += (delta.content or "") if delta else ""
                last = None
                for tc in (delta.tool_calls or []) if delta else []:
                    if tc.index is not None:
                        idx = int(tc.index)
                    elif tc.id or not calls:
                        idx = (max(calls) + 1) if calls else 0
                    else:
                        idx = max(calls)
                    last = calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    last["id"] = tc.id or last["id"]
                    if tc.function:
                        last["name"] += tc.function.name or ""
                        last["arguments"] += tc.function.arguments or ""
                size = len(text) + sum(len(c["arguments"]) for c in calls.values())
                if size - looked >= _CHECK_EVERY:
                    looked = size
                    unit = (stuck_while_writing(last["arguments"], arguments=True) if last
                            else stuck_while_writing(text))
                    if unit:
                        log.warning("Stopped a reply of %s after %d characters: it kept repeating %r", asked, size,
                                    " ".join(unit.split())[:80])
                        finish = REPETITION
                        if last:
                            last["arguments"] = _closed(last["arguments"])
                        break
                    if max_text and not calls and len(text) > max_text:
                        log.info("Stopped a reply of %s after %d characters: it was only text, without a tool call", asked, size)
                        finish = TEXT_LIMIT
                        break
                    if last and watch and watch(last["name"], last["arguments"]):
                        log.info("Stopped a `%s` call of %s after %d characters: it was only repeating a file", last["name"],
                                 asked, size)
                        finish = REWRITE
                        last["arguments"] = _closed(last["arguments"])
                        break
        finally:
            stream.close()
        if not chunks:
            return None
        if not usage:                                        # stopped before the usage arrived; a chunk is about a token
            usage = {"completion_tokens": chunks}
        self._count(getattr(stream, "response", None), usage, asked, streamed=True)
        return AssistantTurn(content=text or None, finish_reason=finish, usage=usage, model=model, tool_calls=[
            _tool_call(c["id"] or f"call_{i}", c["name"], c["arguments"]) for i, c in sorted(calls.items())])

    def ping(self) -> str:
        """Lightweight connectivity check used by `gitlab-agent check`."""
        turn = self.chat([{"role": "user", "content": "Reply with the single word: ok"}])
        return (turn.content or "").strip()
