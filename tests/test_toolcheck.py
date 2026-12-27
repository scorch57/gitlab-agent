"""`gitlab-agent check` tests that the model calls tools and gets a long prompt whole."""
import argparse
import json

import pytest

from gitlab_agent.cli import cmd_check
from gitlab_agent.toolcheck import CODE, TOOL_NAME


def chars(req) -> int:
    return sum(len(m.get("content") or "") for m in req["messages"])


def honest(req) -> int:                       # what a server that keeps the whole prompt reports
    return chars(req) // 3


def has_code(req) -> bool:
    return any(CODE in (m.get("content") or "") for m in req["messages"])


CALL = [(TOOL_NAME, {"code": CODE})]


def run(build, script, *, args=None, prompt_tokens=honest, **overrides):
    _, _, _, cfg, llm = build(["ok", *script], **overrides)
    llm.prompt_tokens = prompt_tokens
    ns = argparse.Namespace(skip_llm=False, **(args or {}))
    return cmd_check(cfg, ns), llm


def test_a_model_that_calls_tools_passes_both_probes(build, capsys):
    code, llm = run(build, [CALL, CALL])
    out = capsys.readouterr().out
    assert code == 0
    assert "Tool calling (" in out and "OK, called the tool with the right arguments" in out
    assert "Long prompt (" in out and "~8,000 tokens, arrived as" in out and "OK, the model still had" in out
    probes = llm.requests[1:]
    assert [r["tools"][0]["function"]["name"] for r in probes] == [TOOL_NAME, TOOL_NAME]
    long_text = probes[1]["messages"][-1]["content"]
    assert long_text.startswith(f"The code word is {CODE}.") and len(long_text) >= 24000


def test_a_model_that_answers_in_text_fails_with_a_hint(build, capsys):
    code, _ = run(build, ["Sure! The code is amber-7319."])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAILED, the model answered in text instead of calling the tool: 'Sure! The code is amber-7319.'" in out
    assert "--enable-auto-tool-choice" in out and "ollama_chat/" in out
    assert "Long prompt (" in out and "skipped, tool calling has to work first" in out


def test_a_tool_call_written_as_text_is_reported_but_still_works(build, capsys):
    as_text = json.dumps({"name": TOOL_NAME, "arguments": {"code": CODE}})
    code, _ = run(build, [as_text, as_text])
    out = capsys.readouterr().out
    assert code == 0
    assert "ONLY AS TEXT, the model wrote the tool call as text" in out and "parse_text_tool_calls" in out


def test_text_calls_fail_when_the_agent_wont_recover_them(build, capsys):
    as_text = json.dumps({"name": TOOL_NAME, "arguments": {"code": CODE}})
    code, _ = run(build, [as_text, as_text], runner__parse_text_tool_calls=False)
    out = capsys.readouterr().out
    assert code == 1
    tool_line = next(line for line in out.splitlines() if line.startswith("Tool calling ("))
    assert "FAILED, the model answered in text" in tool_line
    assert "skipped, tool calling has to work first" in out


def test_a_server_that_cuts_long_prompts_fails_the_long_probe(build, capsys):
    code, _ = run(build, [CALL, CALL], prompt_tokens=lambda req: min(honest(req), 2048))
    out = capsys.readouterr().out
    assert code == 1
    assert "Tool calling (" in out and "OK, called" in out
    assert "FAILED, the server received only 2,048 of about" in out and "num_ctx" in out


def test_losing_the_start_of_a_long_prompt_fails_even_without_token_counts(build, capsys):
    code, _ = run(build, [CALL, [(TOOL_NAME, {"code": "unknown"})]], prompt_tokens=lambda req: 0)
    out = capsys.readouterr().out
    assert code == 1 and "the start of the prompt didn't reach the model" in out and "num_ctx" in out


def test_a_wrong_code_on_the_short_probe_is_a_failure(build, capsys):
    code, _ = run(build, [[(TOOL_NAME, {"code": "nope"})]])
    out = capsys.readouterr().out
    assert code == 1 and "with code 'nope' instead of 'amber-7319'" in out


def test_the_developers_planning_model_is_probed_too(build, capsys):
    code, llm = run(build, [CALL, CALL, CALL, CALL], planning__model="planner")
    out = capsys.readouterr().out
    assert code == 0
    probed = [r["model"] for r in llm.requests[1:]]
    assert probed[2:] == ["planner", "planner"] and probed[0] == probed[1] != "planner"
    assert "Tool calling (planner): OK" in out


@pytest.mark.parametrize("args,calls", [({"skip_tool_check": True}, 0), ({"context_tokens": 0}, 1)])
def test_the_probes_can_be_skipped(build, capsys, args, calls):
    code, llm = run(build, [CALL], args=args)
    assert code == 0 and len(llm.requests) == 1 + calls
    assert ("Long prompt" in capsys.readouterr().out) is False


def test_the_long_probe_size_follows_the_flag_and_the_budget(build, capsys):
    code, llm = run(build, [CALL, CALL], args={"context_tokens": 20000})
    assert code == 0 and len(llm.requests[-1]["messages"][-1]["content"]) >= 60000
    code, llm = run(build, [CALL, CALL], runner__max_context_tokens=3000)
    assert "~2,400 tokens" in capsys.readouterr().out
