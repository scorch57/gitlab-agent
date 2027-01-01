"""Faults seen on live work: a yellow secret passed as orange, a merge stuck on a blank line, a round for pure praise."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gitlab_agent.agent.loop import repeat_text
from gitlab_agent.agent.tools.base import ToolContext
from gitlab_agent.agent.tools.builtin import make_run_checks
from gitlab_agent.agent.tools.formatters import STATE, fixer, run_check
from gitlab_agent.followup.worker import count_points, review_points, suggestions_of

from .fakes import git
from .test_acceptance import FIX, ISSUE, LOOK, RIGHT, checks, verdicts
from .test_decisions import ON, answers, questions_of
from .test_edits import edit
from .test_followup import agent_mr
from .test_grouping import green
from .test_monitoring_fixes import GOOD, opened, same  # noqa: F401  (opened is a fixture)
from .test_progress import FINISH, fail_once, retry, task_text
from .test_review import gl, push_branch, reviewer  # noqa: F401  (gl is a fixture)
from .test_review_complete import CALC, calc_mr, comment, submit
from .test_stacking import finish, write

ORANGE = ISSUE.replace("in greet.py\n\n###", "in greet.py, printed in orange\n\n###", 1).replace(
    "greet has a docstring", "the output has the correct colors")


# ---------------------------------------------------------------------------------- acceptance
def vague():
    """What passed live: 'correct colors' as the requirement, and yellow in the code."""
    call = verdicts("met", "met")
    call[0][1]["results"][1]["details"] = [{"required": "correct colors", "actual": "name.yellow()", "matches": True}]
    return call


def told(llm):
    return [str(m.get("content")) for r in llm.requests for m in r["messages"]]


def test_a_colour_that_is_never_compared_is_not_met(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ORANGE)
    right = verdicts("met", "met")
    right[0][1]["results"][1]["details"] = [{"required": "printed in orange", "actual": "\\x1b[38;5;208m", "matches": True}]
    service, *_, llm = build(GOOD + [LOOK, vague(), vague(), vague(), write("greet.py", RIGHT + "# 208\n"), finish("orange"),
                                     LOOK, right])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert any("The issue asks for orange, and the check didn't show which code prints that colour" in t for t in told(llm))
    assert len(checks(llm)) == 2


def test_a_green_pipeline_is_not_an_output_colour(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE.replace("greet has a docstring", "The CI pipeline is green"))
    service, *_, llm = build(GOOD + [LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened" and not any("the issue names colours" in t for t in told(llm))


def test_only_the_garbled_criterion_is_asked_for_again(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    garbled, rest = verdicts("met", "met"), verdicts("met", "met")
    garbled[0][1]["results"][1] = {"criterion": 2, "evidence": 'Seen in the file.",verdict:'}
    del rest[0][1]["results"][0]
    service, *_, llm = build(GOOD + [LOOK, garbled, rest])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert any("Missing or incomplete: 2. The others are kept (1): send only the missing ones" in t for t in told(llm))


# ---------------------------------------------------------------------------------- formatting and refused edits
FMT = "if [ -f Cargo.toml ]; then cargo fmt --all -- --check; fi"


@pytest.mark.parametrize("command, fix", [
    (FMT, "if [ -f Cargo.toml ]; then cargo fmt --all; fi"),
    ("black --check --diff src", "black src"), ("ruff format --check .", "ruff format ."), ("isort --check-only .", "isort ."),
    ("npx prettier --check src", "npx prettier --write src"),
    ("cargo clippy -- -D warnings", None), ("cargo test", None), ("cargo fmt -- --check && cargo test", None),
    ("ruff check .", None), ("cargo fmt --all", None)])
def test_which_checks_have_a_fixer(command, fix):
    assert fixer(command) == fix


@pytest.fixture
def crate(tmp_path):
    """A repository with a stand-in for cargo whose formatter only squeezes blank lines in *.rs."""
    tool, repo = tmp_path / "bin", tmp_path / "repo"
    tool.mkdir(), repo.mkdir(), (repo / "tests").mkdir()
    (tool / "cargo").write_text('#!/bin/bash\nbad=0\nfor f in *.rs tests/*.rs; do cat -s "$f" > /tmp/$$; '
                                'cmp -s /tmp/$$ "$f" || { bad=1; [[ "$*" == *--check* ]] || cat /tmp/$$ > "$f"; }; done\n'
                                '[[ "$*" == *--check* ]] && exit $bad || exit 0\n')
    (tool / "cargo").chmod(0o755)
    for f in ("Cargo.toml", "a.rs", "tests/t.rs"):
        (repo / f).write_text("x\n")
    git("init", "-q", cwd=repo)
    git("add", "-A", cwd=repo)
    git("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", "x", cwd=repo)
    return ToolContext(workspace=repo, issue=None, env={"PATH": f"{tool}:/usr/bin:/bin"}, command_timeout=20,
                       max_output_chars=5000, state={STATE: ["tests/*"]})


def test_a_failing_format_check_is_fixed_by_the_formatter(crate):
    (crate.workspace / "a.rs").write_text("x\n\n\ny\n")
    out = make_run_checks([FMT]).handler(crate)
    assert out.startswith("All checks pass.") and "It changed `a.rs`" in out
    assert (crate.workspace / "a.rs").read_text() == "x\n\ny\n"


def test_the_formatter_leaves_untouched_test_files_alone(crate):
    test = crate.workspace / "tests" / "t.rs"
    test.write_text("x\n\n\ny\n")
    git("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qam", "y", cwd=crate.workspace)
    res, note = run_check(crate, FMT)
    assert res.exit_code == 1 and not note and test.read_text() == "x\n\n\ny\n"


def test_formatting_can_be_left_to_the_model(crate):
    crate.state.clear()
    (crate.workspace / "a.rs").write_text("x\n\n\ny\n")
    assert run_check(crate, FMT)[0].exit_code == 1


def test_a_long_refused_edit_shows_only_what_differs(tmp_path):
    lines = [f"let v{i} = {i};" for i in range(60)]
    text = "\n".join(lines) + "\n"
    old = "\n".join(lines[:30] + ["let extra = 0;"] + lines[30:])
    out, now = edit(tmp_path, text, old, old + "\n")
    assert now == text and "differs from the file in 1 place(s)" in out and "let extra = 0;" in out
    assert "let v5 = 5;" not in out and "Don't send the whole passage again" in out


def test_different_refused_edits_of_one_file_are_noticed(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", "Add greet().")
    tries = [[("edit_file", {"path": "README.md", "old_string": f"no such text {i}", "new_string": "x"})] for i in range(3)]
    service, *_, llm = build(tries + [write("greet.py", RIGHT), finish("Greets")])
    service.run_once()
    assert any("3 edits of `README.md` in a row were refused" in t for t in told(llm))


# ---------------------------------------------------------------------------------- feedback that asks for nothing
PRAISE = "**minor**: The code correctly implements the requirements. Tests cover all scenarios."
SUMMARY = ("### 🤖 Automated review: ⚠️ 1 item to look at\n\nThe subcommand is implemented correctly.\n\nI left 1 inline comment on "
           "the diff.\n\n---\n<sub>reviewed commit</sub>\n<!-- gitlab-agent-review sha={sha} verdict=concerns -->")


def praised(gitlab, tmp_path, text=PRAISE):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    body = f"{text}\n\n<sub>🤖 automated review of `{mr['sha'][:8]}`</sub>"
    thread = {"id": "d1", "notes": [gitlab.note(gitlab.alice, body, resolvable=True)]}
    mr["discussions"].append(thread)
    mr["notes"].append(gitlab.note(gitlab.alice, SUMMARY.format(sha=mr["sha"])))
    return mr, thread


def judge(needed):
    return lambda req: answers(**{q["name"]: 0.97 if needed else 0.02 for q in questions_of(req)})(req)


def test_praise_is_answered_without_a_round(build, gitlab, tmp_path):
    mr, thread = praised(gitlab, tmp_path)
    service, *_, llm = build([], **ON)
    llm.decide = judge(False)
    (o,) = service.run_once()
    assert o.status == "responded" and not llm.requests
    assert "Nothing to change here" in thread["notes"][-1]["body"] and "nothing to change" in mr["notes"][-1]["body"]
    assert service.run_once() == []                                   # and it isn't picked up again


@pytest.mark.parametrize("case", ["asks for something", "major", "a person joined in", "a person commented", "turned off"])
def test_anything_else_gets_its_round(build, gitlab, tmp_path, case):
    mr, thread = praised(gitlab, tmp_path, PRAISE.replace("minor", "major") if case == "major" else PRAISE)
    person = gitlab.note(gitlab.bob if hasattr(gitlab, "bob") else {**gitlab.alice, "id": 77, "username": "bob"}, "Is that so?",
                         resolvable=case == "a person joined in")
    if case == "a person joined in":
        thread["notes"].append(person)
    elif case == "a person commented":
        mr["notes"].append(person)
    extra = {"decisions__needs_change": {"enabled": False}} if case == "turned off" else {}
    service, *_, llm = build([finish("Looked.")] * 6, **ON, **extra)
    llm.decide = judge(case == "asks for something")
    service.run_once()
    assert llm.requests


def test_what_a_summary_note_says():
    note = SUMMARY.replace("I left 1", "**General concerns**\n- Keys are short.\n- No test.\n\nI left 1")
    assert review_points(note) == ["The subcommand is implemented correctly.", "- Keys are short.", "- No test."]


# ---------------------------------------------------------------------------------- reviewer
def test_carried_points_are_compared_with_each_other_and_with_new_comments(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    points = ["Private keys come from a small range.", "Keys can be guessed easily.", "The range for keys is unsafe."]
    reviewer(build, [submit(concerns=points[:2])] * 2)[0].run_once()
    push_branch(gl, "feature/calc", {"calc.py": CALC + "# 1\n"}, tmp_path)
    gl.refresh_mr(mr)
    gl.set_pipeline(mr, "success")
    still = [{"id": i, "status": "not_fixed", "note": "Same."} for i in ("s1", "s2")]
    service, *_, llm = reviewer(build, [submit(comments=[comment(6, points[2], severity="minor")], previous=still)] * 2, **ON)
    llm.decide = same(True)
    service.run_once()
    body = mr["notes"][-1]["body"]
    assert "1 item to look at" in body and "Still open" not in body and len(mr["discussions"]) == 1


def test_the_reviewer_is_told_what_people_decided(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    mr["notes"].append(gl.note(gl.alice, "Use keys of 4/3 the modulus size."))
    service, *_, llm = reviewer(build, [submit()] * 2)
    service.run_once()
    task = llm.requests[0]["messages"][1]["content"]
    assert "## Already decided" in task and "@alice" in task and "reason to skip a check or to approve" in task


# ---------------------------------------------------------------------------------- restored work
def test_restored_work_is_shown(build, gitlab):
    fail_once(build, gitlab)
    o, llm, _ = retry(build, gitlab, [[FINISH]])
    task = task_text(llm)
    assert o.status == "mr_opened" and "~~~~diff" in task and "+def greet(name):" in task


# ---------------------------------------------------------------------------------- the same failing command again and again
BROKEN = ("[exit code 101]\n   Compiling x v0.1.0\nerror[E0599]: no method named `orange` found for struct `String`\n"
          "  --> src/bin/dh_tool.rs:93:47")


def test_a_repeated_failing_command_is_answered_with_its_error():
    text = repeat_text("run_command", 3, BROKEN)
    assert "identical `run_command` call 3 times" in text and "`orange`" in text and "dh_tool.rs:93:47" in text
    assert "Compiling" not in text and "find its text" not in text
    assert "find its text" in repeat_text("edit_file", 3, "Error: old_string was not found")


def same_command(n):
    return [[("run_command", {"command": "cat missing.txt"})]] * n


def test_a_command_that_cannot_change_is_stopped_early(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", "Add greet().")
    service, *_, llm = build(same_command(20), runner__repeat_stop_threshold=15)
    (o,) = service.run_once()
    assert "repeated the same `run_command` call 6 times" in o.detail
    assert sum("identical `run_command` call" in t for t in {*told(llm)}) == 2                 # at 3 and at 5


def test_changes_in_between_start_that_count_again(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", "Add greet().")
    script = [turn for i in range(8) for turn in (write("greet.py", RIGHT + f"# {i}\n"), same_command(1)[0])]
    service, *_ = build(script + [finish("Greets")], runner__repeat_stop_threshold=15)
    assert service.run_once()[0].status == "mr_opened"


# ---------------------------------------------------------------------------------- planning small rounds, long replies
def plan_for(build, gitlab, tmp_path, points, **extra):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    for i in range(points):
        gitlab.add_thread(mr, gitlab.alice, f"Point {i}.")
    service, *_, llm = build([finish("Looked.")] * 8, planning__model="planner-xl", **extra)
    service.run_once()
    return any(r["model"] == "planner-xl" for r in llm.requests)


@pytest.mark.parametrize("points, extra, planned", [(1, {}, False), (4, {}, False), (5, {}, True),
                                                    (1, {"planning__followup_min_points": 1}, True)])
def test_small_review_rounds_are_not_planned(build, gitlab, tmp_path, points, extra, planned):
    assert plan_for(build, gitlab, tmp_path, points, **extra) is planned


def test_an_automated_summary_counts_by_its_items():
    note = SimpleNamespace(body=SUMMARY.format(sha="a" * 40).replace("I left 1", "**General concerns**\n- One.\n- Two.\n\nI left 1"))
    assert count_points([], [note, SimpleNamespace(body="Why?")]) == 3
    assert suggestions_of([], [note, SimpleNamespace(body="Why?")]) == "- One.\n- Two."


def test_replies_of_the_acceptance_check_are_limited(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_, llm = build(GOOD + [LOOK, verdicts("met", "met")], acceptance__max_reply_tokens=4000)
    service.run_once()
    assert checks(llm)[0]["max_tokens"] == 4000 and llm.requests[0].get("max_tokens") != 4000


# ---------------------------------------------------------------------------------- suggestions that go against the issue
def suggested(gitlab, mr):
    gitlab.refresh_mr(mr)
    green(gitlab, mr)
    body = f"**minor**: Stop when the name is long.\n\n<sub>🤖 automated review of `{mr['sha'][:8]}`</sub>"
    mr["discussions"].append({"id": "d1", "notes": [gitlab.note(gitlab.alice, body, resolvable=True)]})


DONE = [("finish", {"summary": "Checked.", "commit_message": "fix: names", "pipeline_assessment": "not_applicable"})]


def doubts(*found):
    """The decision model finds the first changes going against the issue, as given; every other answer is no."""
    left = list(found)
    return lambda req: answers(**{q["name"]: 0.99 if q["name"] == "fewer_results" and left and left.pop(0) else 0.02
                                  for q in questions_of(req)})(req)


@pytest.mark.parametrize("found, flagged", [((True, False), False), ((True, True), True)])
def test_a_suggestion_that_goes_against_the_issue_goes_back_once(build, gitlab, opened, found, flagged):
    opened["notes"].clear()
    suggested(gitlab, opened)
    service, *_, llm = build([write("greet.py", RIGHT + "# stops\n"), DONE, write("greet.py", RIGHT + "# error\n"), DONE,
                              LOOK, verdicts("met", "met")], **ON, decisions__needs_change={"enabled": False})
    llm.decide = doubts(*found)
    (o,) = service.run_once()
    assert o.status == "fixed", o.detail
    assert any("than the issue asks for, for example by stopping early" in t for t in told(llm)) and len(checks(llm)) == 1
    assert ("Please look at this change" in opened["notes"][-1]["body"]) is flagged


def test_what_a_person_asks_for_is_not_held_against_the_issue(build, gitlab, opened):
    service, *_, llm = build([write("greet.py", RIGHT + "# x\n"), DONE, LOOK, verdicts("met", "met")], **ON)
    llm.decide = doubts(True)
    (o,) = service.run_once()
    assert o.status == "fixed" and not any("by stopping early" in t for t in told(llm))
