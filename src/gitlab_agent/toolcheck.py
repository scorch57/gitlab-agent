"""`gitlab-agent check`: does the model really call tools, and does a long prompt reach it whole?

A plain "reply with ok" passes even when tool calling is broken, which only shows up later as runs that end with
"model stopped without calling …". Two small probes catch that at setup:

* **tool call**: one tool and an instruction to call it with a given code word.
* **long prompt**: the code word at the very start of a long message and the request to report it at the end.
  A server that keeps only part of a long request (Ollama's default `num_ctx`) loses the start, so the model
  can't answer, and the token count the gateway reports comes back far below what was sent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent.loop import parse_text_tool_calls
from .context import context_budget

CODE = "amber-7319"
TOOL_NAME = "report_check"
TOOLS = [{
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Report the code word from the instructions.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "the code word"}},
                       "required": ["code"]},
    },
}]
SYSTEM = "You are testing a tool-calling setup. Answer only by calling a tool, never with text."
SHORT = f'Call the `{TOOL_NAME}` tool with code "{CODE}". Don\'t reply with text.'
_FILLER = "filler line for the context check, nothing to read here"

HINT_TEXT = ("the gateway or model server isn't passing tool calls through. For vLLM, start it with "
             "--enable-auto-tool-choice and the --tool-call-parser for the model; for Ollama behind LiteLLM, use the "
             "ollama_chat/ prefix rather than ollama/. A very small model may also not call tools reliably.")
HINT_RECOVERED = ("runs still work, because the agent picks tool calls out of text (runner.parse_text_tool_calls), "
                  "but native tool calling isn't set up: see the vLLM/Ollama settings above to fix it properly.")
HINT_CONTEXT = ("the server is cutting long requests. For Ollama, raise num_ctx (in the LiteLLM entry's "
                "litellm_params or the Modelfile) to at least runner.max_context_tokens; otherwise lower "
                "runner.max_context_tokens to the model's real window.")


@dataclass
class Probe:
    status: str               # ok | recovered (written as text, parsed) | text | wrong | cut | error
    detail: str
    prompt_tokens: int = 0

    @property
    def works(self) -> bool:
        return self.status in ("ok", "recovered")


def long_prompt(tokens: int) -> tuple[str, int]:
    """A message of about `tokens` tokens (sized at 3 characters a token, so a little more in practice) with the
    code word at the start. Returns it with a low estimate of its token count (4 characters a token)."""
    lines, size, i = [], 0, 0
    while size < tokens * 3:
        line = f"{i:05d}  {_FILLER}"
        lines.append(line)
        size += len(line) + 1
        i += 1
    text = (f"The code word is {CODE}. Remember it.\n\nBelow is a long file you don't need to read.\n\n```\n"
            + "\n".join(lines)
            + f"\n```\n\nNow call the `{TOOL_NAME}` tool with the code word given at the very start of this message.")
    return text, len(text) // 4


def classify(turn: Any, parse_text: bool) -> Probe:
    usage = getattr(turn, "usage", {}) or {}
    pt = usage.get("prompt_tokens", 0)
    calls = [c for c in turn.tool_calls if c.name == TOOL_NAME]
    if calls:
        c = calls[0]
        if c.parse_error:
            return Probe("wrong", f"called the tool, but its arguments didn't parse: {c.raw_arguments[:120]!r}", pt)
        got = str(c.arguments.get("code", "")).strip().strip('"')
        if got == CODE:
            return Probe("ok", "called the tool with the right arguments", pt)
        return Probe("wrong", f"called the tool, but with code {got!r} instead of {CODE!r}", pt)
    if turn.tool_calls:
        names = ", ".join(c.name for c in turn.tool_calls)
        return Probe("wrong", f"called {names}, a tool it wasn't given, instead of {TOOL_NAME}", pt)
    text = (turn.content or "").strip()
    if turn.finish_reason == "length":
        return Probe("text", "ran out of output tokens before calling the tool", pt)
    if parse_text:
        recovered = parse_text_tool_calls(text, {TOOL_NAME})
        if recovered:
            got = str(recovered[0].arguments.get("code", "")).strip()
            if got == CODE:
                return Probe("recovered", "wrote the tool call as text instead of calling it", pt)
            return Probe("wrong", f"wrote the tool call as text, with code {got!r} instead of {CODE!r}", pt)
    shown = " ".join(text.split())[:160] or "(empty)"
    return Probe("text", f"answered in text instead of calling the tool: {shown!r}", pt)


def probe_tool_call(llm: Any, model: str, parse_text: bool) -> Probe:
    try:
        turn = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": SHORT}], TOOLS,
                        model=model, temperature=0)
    except Exception as exc:
        return Probe("error", f"{type(exc).__name__}: {exc}"[:400])
    return classify(turn, parse_text)


def probe_long_prompt(llm: Any, model: str, parse_text: bool, tokens: int) -> Probe:
    text, low = long_prompt(tokens)
    try:
        turn = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}], TOOLS,
                        model=model, temperature=0)
    except Exception as exc:
        return Probe("error", f"{type(exc).__name__}: {exc}"[:400])
    p = classify(turn, parse_text)
    if p.prompt_tokens and p.prompt_tokens < low * 0.6:
        return Probe("cut", f"the server received only {p.prompt_tokens:,} of about {low:,}+ tokens", p.prompt_tokens)
    if p.status == "wrong" and "instead of" in p.detail and "code" in p.detail:
        return Probe("cut", f"the start of the prompt didn't reach the model ({p.detail})", p.prompt_tokens)
    return p


def check_model(llm: Any, model: str, *, parse_text: bool, context_tokens: int) -> tuple[bool, list[str]]:
    """Run both probes against `model`. Returns (fine?, lines to print)."""
    lines: list[str] = []
    p = probe_tool_call(llm, model, parse_text)
    if p.status == "ok":
        lines.append(f"Tool calling ({model}): OK, {p.detail}")
    elif p.status == "recovered":
        lines.append(f"Tool calling ({model}): ONLY AS TEXT, the model {p.detail}")
        lines.append(f"  note: {HINT_RECOVERED}")
    else:
        lines.append(f"Tool calling ({model}): FAILED, " + (p.detail if p.status == "error" else f"the model {p.detail}"))
        if p.status != "error":
            lines.append(f"  hint: {HINT_TEXT}")
        lines.append(f"Long prompt ({model}): skipped, tool calling has to work first")
        return False, lines
    if context_tokens <= 0:
        return True, lines
    q = probe_long_prompt(llm, model, parse_text, context_tokens)
    size = f"~{context_tokens:,} tokens"
    got = f", arrived as {q.prompt_tokens:,}" if q.prompt_tokens else ""
    if q.works:
        lines.append(f"Long prompt ({model}, {size}{got}): OK, the model still had the start of it")
        return True, lines
    if q.status == "cut":
        lines.append(f"Long prompt ({model}, {size}): FAILED, {q.detail}")
        lines.append(f"  hint: {HINT_CONTEXT}")
    elif q.status == "error":
        lines.append(f"Long prompt ({model}, {size}): FAILED, {q.detail}")
        lines.append("  hint: if this says the prompt is too long, runner.max_context_tokens is above the model's "
                     "window; lower it, or rerun with a smaller --context-tokens to find the real size.")
    else:
        lines.append(f"Long prompt ({model}, {size}{got}): FAILED, the model {q.detail}")
        lines.append(f"  hint: it calls tools on a short prompt but not on a long one; {HINT_CONTEXT}")
    return False, lines


def default_context_tokens(cfg: Any, model: str | None = None) -> int:
    """8,000 tokens: enough to catch a server that keeps 2-4k, without a slow test. Capped by the run's budget."""
    return max(0, min(8000, int(context_budget(cfg, model).size * 0.8)))
