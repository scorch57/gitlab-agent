"""Follow-up rounds on a failed pipeline, one error at a time (followup.one_error_at_a_time)."""

from __future__ import annotations

import json
from types import SimpleNamespace

from gitlab_agent.followup.errors import COMPILE, FORMAT, LINT, TEST, split_errors
from gitlab_agent.followup.source import FollowUpSource

from .fakes import git
from .test_followup import BRANCH, agent_mr, head

TWO_BUGS = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a / b\n"
CI_LOG = ("$ ./check.sh\ncalc.py:2: error: add() subtracts\ncalc.py:6: error: mul() divides\n"
          "ERROR: Job failed: exit code 1\n")
CHECK_ADD = "grep -q 'a + b' calc.py || { echo 'calc.py:2: error: add() subtracts'; exit 1; }"
CHECK_MUL = "grep -q 'a \\* b' calc.py || { echo 'calc.py:6: error: mul() divides'; exit 1; }"
CHECK_SYNTAX = ("python3 -c \"import ast; ast.parse(open('calc.py').read())\" 2>/dev/null "
                "|| { echo 'calc.py:1: error: invalid syntax'; exit 1; }")
FIX_ADD = ("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})
FIX_MUL = ("edit_file", {"path": "calc.py", "old_string": "a / b", "new_string": "a * b"})


def tasking_verify(tmp_path, *commands: str) -> None:
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True, exist_ok=True)
    (layer / "config.yaml").write_text("verify:\n" + "".join(f"  - {json.dumps(c)}\n" for c in commands))


def setup(gitlab, tmp_path, *checks: str):
    tasking_verify(tmp_path, *(checks or (CHECK_SYNTAX, CHECK_ADD, CHECK_MUL)))
    return agent_mr(gitlab, tmp_path, files={"calc.py": TWO_BUGS},
                    jobs=[{"name": "check", "stage": "test", "failure_reason": "script_failure", "log": CI_LOG}])


def tool_outputs(llm) -> list[str]:
    return [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]


def branch_log(gitlab, base: str) -> list[str]:
    out = git("log", "--format=%s", f"{base}..refs/heads/{BRANCH}", cwd=gitlab.projects[1]["http_url_to_repo"])
    return out.splitlines()[::-1]


# ----------------------------------------------------------------------------- splitting
CARGO_LOG = """\
error[E0308]: mismatched types
  --> /builds/agentic-test/rusty-auth/src/password.rs:42:9
   |
42 |         hash
   |         ^^^^ expected `String`, found `&str`

error: unused variable: `salt`
  --> src/password.rs:30:9
   |
   = note: `-D unused-variables` implied by `-D warnings`

error: could not compile `rusty-auth` (lib) due to 2 previous errors
error[E0308]: mismatched types
  --> src/password.rs:44:9
running 2 tests
test tests::rejects_wrong ... FAILED
failures:

---- tests::rejects_wrong stdout ----
thread 'tests::rejects_wrong' panicked at src/lib.rs:55:9:
assertion failed: !verify("wrong", &h)

failures:
    tests::rejects_wrong

test result: FAILED. 1 passed; 1 failed
Diff in /builds/agentic-test/rusty-auth/src/lib.rs:12:
-fn a(){}
+fn a() {}
Diff in /builds/agentic-test/rusty-auth/src/lib.rs:40:
"""


def test_cargo_output_is_split_into_individual_errors():
    items = split_errors(CARGO_LOG)
    assert [i.kind for i in items] == [COMPILE, LINT, TEST, FORMAT]   # duplicates and summary lines dropped
    compile_err, lint, test, fmt = items
    assert compile_err.code == "E0308" and compile_err.where == "src/password.rs:42" and "expected `String`" in compile_err.text
    assert test.where == "src/lib.rs:55" and "assertion failed" in test.text   # details from the stdout block
    assert fmt.short_file == "src/lib.rs"
    # identity ignores line numbers and CI/local path prefixes
    assert split_errors("error[E0308]: mismatched types\n  --> src/password.rs:50:1\n")[0].key == compile_err.key


def test_pytest_failures_keep_their_assertion_lines():
    (item,) = split_errors("E   assert add(2, 3) == 5\nE    +  where -1 = add(2, 3)\nFAILED tests/test_calc.py::test_add\n")
    assert item.kind == TEST and item.code == "test_add" and "assert add(2, 3) == 5" in item.text


def test_unrecognised_output_has_no_errors():
    assert split_errors("/bin/sh: cargo: command not found\nERROR: Job failed: exit code 127\n") == []


# ----------------------------------------------------------------------------- a round
def test_errors_are_fixed_and_committed_one_at_a_time(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path)
    before = mr["sha"]
    service, *_, llm = build([
        [FIX_ADD], [("commit_fix", {"commit_message": "fix: add adds"})],
        [FIX_MUL], [("commit_fix", {"commit_message": "fix: mul multiplies"})],
        [("finish", {"summary": "Fixed both.", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "fixed"
    assert branch_log(gitlab, before) == ["fix: add adds", "fix: mul multiplies"]   # one commit per error

    task = llm.requests[0]["messages"][1]["content"]
    assert "Current error: 1 of 2" in task and "add() subtracts" in task
    assert "Fix the pipeline errors one at a time" in llm.requests[0]["messages"][0]["content"]
    names = [t["function"]["name"] for t in llm.requests[0]["tools"]]
    assert "commit_fix" in names and "skip_error" in names
    first, second = [o for o in tool_outputs(llm) if o.startswith("Committed")]
    assert "error 1 of 2 is fixed" in first and "Current error: 2 of 2" in first
    assert "All checks pass" in second
    note = mr["notes"][-1]["body"]
    assert "fixed 2 of 2" in note and "fixes=2" in note


def test_fix_that_does_not_remove_the_error_is_not_committed(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path)
    service, *_, llm = build([
        [FIX_MUL], [("commit_fix", {"commit_message": "fix"})],        # fixed the wrong error
        [FIX_ADD], [("commit_fix", {"commit_message": "fix: add"})],
        [("commit_fix", {"commit_message": "fix: mul"})],              # mul was already changed above
        [("finish", {"summary": "done", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    outputs = tool_outputs(llm)
    assert outputs[1].startswith("Not committed: the checks still report the current error") and "add()" in outputs[1]
    assert outcome.status == "fixed"


def test_fix_that_breaks_the_file_is_not_committed(build, gitlab, tmp_path):
    setup(gitlab, tmp_path)
    service, *_, llm = build([
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b +"})],
        [("commit_fix", {"commit_message": "fix"})],
        [("edit_file", {"path": "calc.py", "old_string": "a + b +", "new_string": "a + b"})],
        [("commit_fix", {"commit_message": "fix: add"})],
        [FIX_MUL], [("commit_fix", {"commit_message": "fix: mul"})],
        [("finish", {"summary": "done", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    outputs = tool_outputs(llm)
    assert "introduced new error(s)" in outputs[1] and "invalid syntax" in outputs[1]
    assert outcome.status == "fixed"


def test_running_out_of_budget_pushes_only_confirmed_fixes(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path)
    before = mr["sha"]
    service, *_, llm = build([
        [FIX_ADD], [("commit_fix", {"commit_message": "fix: add adds"})],
        [("edit_file", {"path": "calc.py", "old_string": "a / b", "new_string": "a // b"})],  # unconfirmed attempt
        "Found: add fixed. Next: mul still divides.",                                     # hand-off note
    ], runner__max_iterations=3)
    (outcome,) = service.run_once()
    assert outcome.status == "partial"
    assert branch_log(gitlab, before) == ["fix: add adds"]
    pushed = git("show", f"{BRANCH}:calc.py", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert "a + b" in pushed and "a / b" in pushed                       # the unconfirmed edit wasn't pushed
    note = mr["notes"][-1]["body"]
    assert "partial progress" in note and "fixed 1 of 2" in note and "fixes=1" in note
    assert "mul still divides" in note


def test_finishing_with_errors_left_is_pushed_back_once_then_pushed_as_partial(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path)
    service, *_, llm = build([
        [FIX_ADD], [("commit_fix", {"commit_message": "fix: add adds"})],
        [("finish", {"summary": "Fixed add.", "pipeline_assessment": "fixed"})],
        [("finish", {"summary": "Fixed add; mul needs more thought.", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "partial"
    assert "Not finished yet" in tool_outputs(llm)[-1] or any("Not finished yet" in (m.get("content") or "")
                                                              for m in llm.requests[-1]["messages"])
    assert head(gitlab) != mr["sha"]
    assert "mul needs more thought" in mr["notes"][-1]["body"]


def test_skipped_error_is_reported_and_its_changes_discarded(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path)
    service, *_, llm = build([
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a - b  # ?"})],
        [("skip_error", {"reason": "not sure what add should do"})],
        [FIX_MUL], [("commit_fix", {"commit_message": "fix: mul multiplies"})],
        [("finish", {"summary": "Fixed mul.", "pipeline_assessment": "fixed"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "partial"          # checks still fail (add), nothing left to try: pushed as partial
    pushed = git("show", f"{BRANCH}:calc.py", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert "# ?" not in pushed and "a * b" in pushed
    note = mr["notes"][-1]["body"]
    assert "skipped: not sure what add should do" in note and "fixed 1 of 2" in note


def test_mode_can_be_turned_off(build, gitlab, tmp_path):
    setup(gitlab, tmp_path)
    service, *_, llm = build([[FIX_ADD], [FIX_MUL], [("finish", {"summary": "done", "pipeline_assessment": "fixed"})]],
                             followup__one_error_at_a_time=False)
    (outcome,) = service.run_once()
    assert outcome.status == "fixed"
    assert "commit_fix" not in [t["function"]["name"] for t in llm.requests[0]["tools"]]
    assert "## Failed pipeline jobs" in llm.requests[0]["messages"][1]["content"]


# ----------------------------------------------------------------------------- failed-pipeline limit
def _streak(make_config, statuses: list[tuple[str, str]], progress: set[str], cap: int = 10) -> int:
    cfg = make_config("http://llm.invalid", followup__max_partial_fix_rounds=cap)
    forge = SimpleNamespace(list_mr_pipelines=lambda mr: [SimpleNamespace(sha=s, status=st) for s, st in statuses])
    return FollowUpSource(cfg, forge, None)._failed_streak(None, progress)


def test_rounds_with_confirmed_fixes_reset_the_failed_pipeline_count(make_config):
    history = [("s4", "failed"), ("s3", "failed"), ("s2", "failed"), ("s1", "failed"), ("s0", "success")]
    assert _streak(make_config, history, set()) == 4
    assert _streak(make_config, history, {"s3"}) == 1            # s3's round pushed confirmed fixes
    assert _streak(make_config, history, {"s3", "s2", "s1"}, cap=2) == 4   # but not forever
