"""Replies that get stuck repeating themselves or hit the output limit, and the limits on planning."""

from __future__ import annotations

import pytest

from gitlab_agent.agent.repetition import stuck_while_writing
from gitlab_agent.config import LLMSection
from gitlab_agent.llm import LLMClient

from .fakes import FakeLLM
from .test_followup import agent_mr, fix_and_finish

LOOP = "No, I'll try to use `anstream`'s `Anstream` if I can.\n\nActually, I'll try to use `anstream`'s `Anstream` if I can.\n"
CUT = {"content": "Let me think about what this crate offers.", "finish_reason": "length"}
SEARCH = [("search", {"pattern": "anstream"})]
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {"type": "object", "properties": {}}}}]


@pytest.fixture
def ask():
    servers = []

    def _ask(step, **attrs):
        server = FakeLLM([step] * 3)
        for k, v in attrs.items():
            setattr(server, k, v)
        servers.append(server)
        client = LLMClient(LLMSection(base_url=server.url + "/v1", model="m"))
        return server, client, client.chat([{"role": "user", "content": "x"}], TOOLS)
    yield _ask
    for s in servers:
        s.close()


def test_a_reply_that_repeats_itself_is_stopped_while_it_is_written(ask):
    _, _, turn = ask({"content": "I need to look at this.\n" + LOOP * 400, "finish_reason": "length"})
    assert turn.finish_reason == "repetition" and len(turn.content) < 4000


def test_a_looping_tool_call_is_stopped_and_can_still_be_read(ask):
    _, _, turn = ask({"tool_calls": [("write_file", {"path": "a.rs", "content": LOOP * 400})], "finish_reason": "length"})
    assert turn.finish_reason == "repetition" and turn.tool_calls[0].arguments["path"] == "a.rs"
    assert len(turn.tool_calls[0].raw_arguments) < 12000


def test_normal_replies_arrive_whole(ask):
    content = "".join(f"line {i}: value {i * i}\n" for i in range(2000))
    _, _, turn = ask({"content": "ok", "tool_calls": [("write_file", {"path": "a", "content": content}), ("write_file", {"path": "b"})],
                      "finish_reason": "tool_calls"})
    assert [c.arguments.get("path") for c in turn.tool_calls] == ["a", "b"] and turn.tool_calls[0].arguments["content"] == content
    assert (turn.content, turn.finish_reason, turn.usage["prompt_tokens"]) == ("ok", "tool_calls", 100)


def test_a_gateway_that_cannot_stream_still_works(ask):
    server, client, turn = ask("hello", streams=False)
    assert turn.content == "hello"
    client.chat([{"role": "user", "content": "x"}])
    assert [bool(r.get("stream")) for r in server.requests] == [True, False, False]     # asked once, then not again


def test_a_table_of_equal_values_is_not_a_loop():
    assert not stuck_while_writing('{"content": "' + "0x00, " * 512, arguments=True)
    assert stuck_while_writing('{"content": "' + "0x00, " * 4000, arguments=True)


@pytest.mark.parametrize("lost", [CUT, {"content": LOOP * 100, "finish_reason": "length"}, {"content": "", "finish_reason": "length"}])
def test_planning_that_keeps_losing_replies_ends_and_the_work_goes_ahead(build, gitlab, tmp_path, lost):
    agent_mr(gitlab, tmp_path)
    script = [lost, SEARCH, lost, [("list_files", {"path": "."})], lost, *fix_and_finish()]     # small reads in between don't count
    service, _, _, _, llm = build(script, planning__model="planner", planning__max_iterations=1500,
                                    planning__max_reply_tokens=4000)
    service.run_once()
    planner = [r for r in llm.requests if r["model"] == "planner"]
    assert len(planner) == 5 and {r["max_tokens"] for r in planner} == {4000}
    assert not llm.script and "max_tokens" not in llm.requests[-1]
    steers = [m["content"] for m in planner[-1]["messages"] if m["role"] == "user"][1:]
    assert steers and not any("edit_file" in s for s in steers)          # the planner has no such tool


