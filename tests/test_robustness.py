"""Guard rails that came out of real runs: loops, skipped verification, cut-off output, lost progress."""

from __future__ import annotations

from pathlib import Path

from gitlab_agent.agent.tools.builtin import _not_found_hint, condense_output

from .fakes import git
from .test_followup import BRANCH, BUGGY, agent_mr, head

HANDOFF = "Found: add() subtracts. Changed: nothing useful. Next: replace `a - b` with `a + b` in calc.py."


def tasking_verify(tmp_path: Path, *commands: str) -> None:
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True, exist_ok=True)
    (layer / "config.yaml").write_text("verify:\n" + "".join(f"  - {c!r}\n" for c in commands))


def steers(llm, needle: str) -> int:
    return sum(1 for m in llm.requests[-1]["messages"] if m["role"] == "user" and needle in (m["content"] or ""))


# ----------------------------------------------------------------------------- the MR !2 edit loop
def test_repeated_identical_failing_edit_is_warned_then_stopped_with_handoff(build, gitlab, tmp_path):
    agent_mr(gitlab, tmp_path)
    bad_edit = ("edit_file", {"path": "calc.py", "old_string": "use zeroize::Zeroize;", "new_string": ""})
    script = [[("read_file", {"path": "calc.py"})]] + [[bad_edit]] * 5 + [HANDOFF]
    script += [[("finish", {"summary": "done", "pipeline_assessment": "not_applicable"})]]
    service, *_, llm = build(script)

    (outcome,) = service.run_once()
    assert outcome.status == "retry" and "Stuck" in outcome.detail
    assert len(llm.requests) == 7                       # 6 working turns + 1 hand-off; no 60-turn burn
    msgs = llm.requests[5]["messages"]
    assert any(m["role"] == "user" and "identical `edit_file` call 3 times" in m["content"] for m in msgs)
    assert any("nothing similar was found" in (m.get("content") or "") for m in msgs if m["role"] == "tool")
    assert llm.requests[6]["tool_choice"] == "none"     # hand-off call can't run tools

    (outcome,) = service.run_once()                     # next attempt starts from the notes
    assert "Notes from the previous attempt" in llm.requests[7]["messages"][1]["content"]
    assert HANDOFF in llm.requests[7]["messages"][1]["content"]


def test_edit_hints_say_when_change_is_done_or_show_closest_lines():
    src = 'fn a() {\n    .field("bytes", &["REDACTED; {}", self.len()])\n}\n'
    assert "already in the file (line 2)" in _not_found_hint(src, '.field("x")', '.field("bytes", &["REDACTED; {}", self.len()])')
    hint = _not_found_hint(src, '.field("bytes", &["REDACTED; {}"])', "x")
    assert "closest match (lines 2-2)" in hint and 'self.len()' in hint


def test_run_checks_condenses_build_noise():
    out = condense_output("   Compiling a v1\n    Checking b v2\nerror[E0308]: mismatched types\n  --> src/x.rs:3:5")
    assert out.startswith("error[E0308]") and "Compiling" not in out


# ----------------------------------------------------------------------------- the issue #2 verify gap
def test_stopping_without_finish_still_requires_verification(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "python3 -m py_compile calc.py")
    gitlab.add_issue(1, 1, "Add calc")
    script = [[("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return format!(?:{?})\n"})],
              "", "", ""]                               # the model goes silent instead of calling finish
    service, *_, llm = build(script)
    (outcome,) = service.run_once()
    assert outcome.status == "failed"
    assert not gitlab.mrs                               # no merge request for code that doesn't compile
    assert "agent::failed" in gitlab.issues[(1, 1)]["labels"]
    assert "stopped without calling `finish`" in gitlab.comments(1, 1)[-1]


def test_stopping_without_finish_with_passing_checks_still_opens_mr(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "python3 -m py_compile calc.py")
    gitlab.add_issue(1, 1, "Add calc")
    service, *_ = build([[("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"})],
                         "", "", ""])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"


# ----------------------------------------------------------------------------- cut-off and text tool calls
def test_cut_off_and_text_tool_calls_are_explained_to_the_model(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        {"content": '{"name": "write_file", "arguments": {"path": "calc.py", "content": "def', "finish_reason": "length"},
        '{"name": "write_file", "arguments": {"path": "calc.py", "content": "x = 1"',   # malformed: can't be run
        [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    user_msgs = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "user"]
    assert any("was cut off because it was too long" in m for m in user_msgs)
    assert any("wrote a tool call as plain text" in m for m in user_msgs)


LONG = "\n".join(f"x{i} = {i * 37}" for i in range(1500))     # long, but not repeating itself


def cut(*calls):
    """A reply that hit the output limit inside its last tool call, with the JSON closed by the server."""
    return {"tool_calls": list(calls), "finish_reason": "length"}


def tool_outputs(request) -> list[str]:
    return [m["content"] for m in request["messages"] if m["role"] == "tool"]


def test_cut_off_tool_call_is_explained_and_not_blamed_on_the_path(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    big = LONG
    service, *_, llm = build([
        cut(("write_file", {"content": big})),            # vLLM + Gemma: `path` comes last, so it's what gets lost
        [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    out = tool_outputs(llm.requests[1])[-1]
    assert "output limit" in out and "was not run" in out and "positional argument" not in out
    call = [m for m in llm.requests[1]["messages"] if m["role"] == "assistant"][-1]["tool_calls"][0]
    assert len(call["function"]["arguments"]) < 1000      # the lost text isn't sent back every turn


def test_cut_off_tool_call_is_never_run_even_if_it_looks_complete(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        cut(("write_file", {"path": "calc.py", "content": "x = 1\n"}),       # complete: only the last one is cut
            ("write_file", {"path": "calc.p", "content": "half a fi"})),
        cut(("write_file", '{"path": "other.py", "content": "hal')),          # left unparsable by the server
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    files = git("ls-tree", "-r", "--name-only", gitlab.mrs[-1]["source_branch"],
                cwd=gitlab.projects[1]["http_url_to_repo"]).split()
    assert "calc.py" in files and "calc.p" not in files and "other.py" not in files
    first = tool_outputs(llm.requests[1])
    assert first[0].startswith(("Created", "Overwrote")) and "was not run" in first[1]
    assert "was not run" in tool_outputs(llm.requests[2])[-1]


def test_repeated_cut_off_calls_stop_the_run_with_the_real_reason(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    look = [("read_file", {"path": "README.md"})]         # looking around in between doesn't reset the count
    script = [cut(("write_file", {"content": LONG})), look, cut(("edit_file", {"new_string": LONG})),
              cut(("write_file", {"content": LONG})), look, cut(("write_file", {"content": LONG})),
              cut(("write_file", {"content": LONG})), HANDOFF]
    service, *_, llm = build(script)
    (outcome,) = service.run_once()
    assert outcome.status == "failed" and "output-token limit" in outcome.detail
    assert len(llm.requests) == 8                         # 7 turns + the hand-off note
    assert "agent::needs-info" not in gitlab.issues[(1, 1)]["labels"]


def test_missing_arguments_say_what_arrived(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        [("edit_file", {"new_string": "x = 1\n"})],       # garbled by the server, not cut off
        [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ])
    service.run_once()
    out = tool_outputs(llm.requests[1])[-1]
    assert "`path`, `old_string` did not arrive" in out and "`new_string` (6 characters)" in out


def test_well_formed_text_tool_calls_are_run(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        '{"name": "write_file", "arguments": {"path": "calc.py", "content": "def add(a, b):\\n    return a + b\\n"}}',
        '<tool_call>\n{"name": "finish", "arguments": {"summary": "added add()", "commit_message": "feat: calc"}}\n</tool_call>',
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    repo = gitlab.projects[1]["http_url_to_repo"]
    assert "return a + b" in git("show", f"{gitlab.mrs[-1]['source_branch']}:calc.py", cwd=repo)
    msgs = llm.requests[1]["messages"]
    turn = [m for m in msgs if m["role"] == "assistant"][-1]
    assert turn["tool_calls"][0]["function"]["name"] == "write_file"   # stored as a real tool call
    tool = [m for m in msgs if m["role"] == "tool"][-1]
    assert tool["tool_call_id"] == turn["tool_calls"][0]["id"]          # with its result paired to it
    assert steers(llm, "plain text") == 0


def test_fenced_text_tool_call_is_run_but_unknown_tool_is_not(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        '{"name": "rm_everything", "arguments": {}}',
        '```json\n{"name": "write_file", "arguments": {"path": "calc.py", "content": "x = 1\\n"}}\n```',
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert steers(llm, "wrote a tool call as plain text") == 1          # only the unknown tool was refused


def test_repeated_unusable_text_tool_calls_are_reported_as_a_model_problem(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    bad = '{"name": "search", "arguments": {"pattern": "TODO|FIXME", "path": "src"'
    service, *_ = build([bad] * 4)
    (outcome,) = service.run_once()
    assert outcome.status == "failed"
    labels = gitlab.issues[(1, 1)]["labels"]
    assert "agent::failed" in labels and "agent::needs-info" not in labels
    comment = gitlab.comments(1, 1)[-1]
    assert "tool calls as plain text" in comment and "supports_function_calling" in comment
    assert bad not in comment                                           # not presented as a question


def test_text_tool_call_recovery_can_be_disabled(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        '{"name": "write_file", "arguments": {"path": "calc.py", "content": "x = 1"}}',
        [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ], runner__parse_text_tool_calls=False)
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert steers(llm, "wrote a tool call as plain text") == 1


def test_empty_list_arguments_are_accepted(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([[("list_files", [])],
                              [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
                              [("finish", {"summary": "done", "commit_message": "feat: calc"})]])
    service.run_once()
    tool_out = [m["content"] for m in llm.requests[1]["messages"] if m["role"] == "tool"][0]
    assert not tool_out.startswith("Error")


# ----------------------------------------------------------------------------- budget awareness
def test_budget_warnings_are_given(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([[("list_files", {"max_depth": i})] for i in range(1, 5)] + [HANDOFF],
                             runner__max_iterations=4)
    (outcome,) = service.run_once()
    assert outcome.status == "failed"                     # ran out of budget
    before = "\n".join(m["content"] for m in llm.requests[2]["messages"] if m["role"] == "user")
    after = "\n".join(m["content"] for m in llm.requests[3]["messages"] if m["role"] == "user")
    assert "Budget check" not in before
    assert "you have used 3 of 4 steps; 1 left" in after  # warned at 75% (and 90%) of the budget


# ----------------------------------------------------------------------------- keeping progress
def test_out_of_budget_progress_is_pushed_as_wip(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "grep -q 'a + b' calc.py", "grep -q 'def sub' calc.py")
    mr = agent_mr(gitlab, tmp_path)
    before = mr["sha"]
    service, *_, llm = build([
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
        [("list_files", {"max_depth": 1})], [("list_files", {"max_depth": 2})],
        HANDOFF,
    ], runner__max_iterations=3)
    (outcome,) = service.run_once()
    assert outcome.status == "partial"
    new = head(gitlab)
    assert new != before and "a + b" in git("show", f"{BRANCH}:calc.py", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert "WIP: partial progress" in git("log", "-1", "--format=%s", new, cwd=gitlab.projects[1]["http_url_to_repo"])
    note = mr["notes"][-1]["body"]
    assert "partial progress" in note and HANDOFF in note
    assert any(t["function"]["name"] == "run_checks" for t in llm.requests[0]["tools"])


def test_out_of_budget_without_progress_pushes_nothing_and_reports_after_max_attempts(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "grep -q 'a + b' calc.py")
    mr = agent_mr(gitlab, tmp_path)
    before = head(gitlab)
    script = []
    for _ in range(2):
        script += [[("list_files", {"max_depth": 1})], [("list_files", {"max_depth": 2})], HANDOFF]
    service, *_ = build(script, runner__max_iterations=2, followup__max_attempts=2)
    assert [o.status for o in service.run_once()] == ["retry"]
    assert mr["notes"] == [] and head(gitlab) == before
    assert [o.status for o in service.run_once()] == ["failed"]
    assert "couldn't complete" in mr["notes"][-1]["body"] and HANDOFF in mr["notes"][-1]["body"]
    assert head(gitlab) == before


def test_exhausted_issue_run_posts_notes_and_next_attempt_uses_them(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([
        [("list_files", {"max_depth": 1})], [("list_files", {"max_depth": 2})], HANDOFF,
        [("write_file", {"path": "calc.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: calc"})],
    ], runner__max_iterations=2)
    (outcome,) = service.run_once()
    assert outcome.status == "failed" and "Where I got to" in gitlab.comments(1, 1)[-1]
    assert HANDOFF in gitlab.comments(1, 1)[-1]
    gitlab.issues[(1, 1)]["labels"].remove("agent::failed")     # a human asks for a retry
    (outcome,) = service.run_once()
    assert HANDOFF in llm.requests[3]["messages"][1]["content"]


# ----------------------------------------------------------------------------- giving up on own build errors
VAGUE = {"reason": "The code is not compiling and the issue is not clear on how to resolve the errors.",
         "questions": ["Could you please provide more details on what the struct and its methods should do?"]}


def test_first_give_up_on_own_build_errors_is_pushed_back(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)                       # failed pipeline (script_failure)
    service, *_, llm = build([
        [("give_up", VAGUE)],
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
        [("finish", {"summary": "Fixed add().", "commit_message": "fix: add", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "fixed"
    pushback = [m["content"] for m in llm.requests[1]["messages"] if m["role"] == "tool"][-1]
    assert pushback.startswith("Not accepted yet") and "run_checks" in pushback
    assert not any("I need help" in n["body"] for n in mr["notes"])
    system = llm.requests[0]["messages"][0]["content"]
    assert "are yours to fix" in system and "Never give up because of build errors" in system


def test_second_give_up_is_accepted(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    service, *_ = build([[("give_up", VAGUE)],
                         [("give_up", {"reason": "Issue #1 says both `a - b` and `a + b`; which is intended?"})]])
    (outcome,) = service.run_once()
    assert outcome.status == "gave_up"
    assert "which is intended" in mr["notes"][-1]["body"]


def test_give_up_without_failed_pipeline_is_accepted_immediately(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    gitlab.add_thread(mr, gitlab.alice, "Should this support floats?")
    service, *_, llm = build([[("give_up", {"reason": "Floats aren't covered by the issue; need a decision."})]])
    (outcome,) = service.run_once()
    assert outcome.status == "gave_up" and len(llm.requests) == 1


def test_give_up_challenge_can_be_disabled(build, gitlab, tmp_path):
    agent_mr(gitlab, tmp_path)
    service, *_, llm = build([[("give_up", VAGUE)]], followup__challenge_first_give_up=False)
    (outcome,) = service.run_once()
    assert outcome.status == "gave_up" and len(llm.requests) == 1


def test_comment_after_give_up_brings_back_the_pipeline_failure(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    service, *_, llm = build([
        [("give_up", VAGUE)], [("give_up", VAGUE)],                       # round 1: gives up (after push-back)
        [("give_up", VAGUE)],                                             # round 2: pushed back again
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
        [("finish", {"summary": "Fixed per your comment.", "commit_message": "fix: add",
                     "pipeline_assessment": "fixed"})],
    ])
    assert [o.status for o in service.run_once()] == ["gave_up"]
    assert service.run_once() == []                                       # pipeline handled; nothing new
    mr["notes"].append(gitlab.note(gitlab.alice, "The requirements are in #1. Please fix the compile errors."))
    (outcome,) = service.run_once()
    assert outcome.status == "fixed"
    task = llm.requests[3]["messages"][1]["content"]
    assert "assert add(2, 3) == 5" in task                               # job log included as context
    assert "Please fix the compile errors." in task


def test_parse_text_tool_calls_only_accepts_complete_known_calls():
    from gitlab_agent.agent import parse_text_tool_calls as parse
    known = {"search", "finish"}
    assert [c.name for c in parse('[{"name": "search", "arguments": {}}, {"function": {"name": "finish", '
                                  '"arguments": "{\\"summary\\": \\"s\\"}"}}]', known)] == ["search", "finish"]
    assert parse('{"name": "search", "parameters": {"pattern": "x"}}', known)[0].arguments == {"pattern": "x"}
    assert parse('{"name": "search", "arguments": {}}\n{"name": "finish", "arguments": {}}', known)
    for text in ['I will search: {"name": "search", "arguments": {}}',   # prose around it
                 '{"name": "search", "arguments": "not json"}',
                 '{"name": "search", "arguments": [1]}',
                 '<tool_call>{"name": "search", "arguments": {}}</tool_call> then more',
                 'just an answer']:
        assert parse(text, known) is None, text
