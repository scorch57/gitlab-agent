"""Faults seen while watching the agents work on a real project for some hours."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from gitlab_agent.agent.acceptance import _parse, colour_codes
from gitlab_agent.checklist import Criterion
from gitlab_agent.git_ops import GitIdentity, GitWorkspace
from gitlab_agent.progress import ProgressKeeper

from .fakes import git
from .test_acceptance import DO, ISSUE, LOOK, RIGHT, WRONG, checks, verdicts
from .test_decisions import ON, answers, questions_of
from .test_grouping import bare, green
from .test_manager import STATUS, manager, tool_results
from .test_review import gl, push_branch, reviewer  # noqa: F401  (gl is a fixture)
from .test_review_complete import CALC, FIXED, calc_mr, comment, submit
from .test_stack_dependents import CLI, MAP, base_mr
from .test_stacking import finish, write
from .test_update_from_base import CLASH, DONE, FAILED, run, show, stack  # noqa: F401  (stack is a fixture)


# ----------------------------------------------------------------------------- saved work
@pytest.mark.parametrize("old,new", [("a\nb\n\n", "x\nb\n\n"), ("a\r\nb\r\n\r\n", "x\r\nb\r\n\r\n"), ("a\n", "x")])
def test_saved_work_applies_again_whatever_its_last_lines_are(tmp_path, old, new):
    r = tmp_path / "r"
    git("init", "-q", "-b", "agent/1", str(r), cwd=tmp_path)
    who = ("-c", "user.name=x", "-c", "user.email=x@x")
    (r / "f").write_bytes(old.encode())
    git("add", "-A", cwd=r)
    git(*who, "commit", "-qm", "base", cwd=r)
    base = git("rev-parse", "HEAD", cwd=r)
    (r / "f").write_bytes(new.encode())
    git(*who, "commit", "-qam", "work", cwd=r)
    gw = GitWorkspace(r, branch_prefix="agent/", identity=GitIdentity("x", "x@x"), credentials=None, helper_dir=tmp_path / "bin")
    patch = gw.patch(base, "HEAD")
    git("reset", "-q", "--hard", base, cwd=r)
    (tmp_path / "p").write_bytes(patch)
    git("apply", "--index", str(tmp_path / "p"), cwd=r)
    assert (r / "f").read_bytes() == new.encode()


# ----------------------------------------------------------------------------- conflicts with the target branch
def ago(**delta):
    return (datetime.now(timezone.utc) - timedelta(**delta)).isoformat()


@pytest.fixture
def crossed(build, gitlab, tmp_path):
    """The agent's merge request changes cli.py; main has another version by now, so GitLab can't merge it."""
    mr = base_mr(build, gitlab)
    push_branch(gitlab, "main", {"cli.py": "import sys\n"}, tmp_path)
    gitlab.refresh_mr(mr)
    green(gitlab, mr)
    mr["has_conflicts"], mr["updated_at"] = True, ago(days=1)
    return mr


def test_conflicts_with_main_are_resolved_without_a_failed_pipeline(build, gitlab, crossed):
    branch, before = crossed["source_branch"], show(gitlab, "cli.py", crossed["source_branch"])
    both = ("write_file", {"path": "cli.py", "content": "import sys\n" + before + "\n"})
    (o,), llm = run(build, [[both], [DONE], [DONE]])
    assert o.status == "updated", o.detail
    assert show(gitlab, "cli.py", branch) == "import sys\n" + before
    note = crossed["notes"][-1]["body"]
    assert "couldn't be merged any more" in note and "`main`" in note and "Pipeline #" not in note


def test_an_unresolved_conflict_is_reported_once(build, gitlab, crossed):
    (o,), _ = run(build, ["I can't."] * 3)
    note = crossed["notes"][-1]["body"]
    assert o.status == "gave_up" and "couldn't resolve the conflicts with `main`" in note and "Needs a person" in note
    assert run(build)[0] == []


def test_a_contradiction_with_main_waits_for_the_answer(build, gitlab, crossed):
    (o,), _ = run(build, [[CLASH]])
    assert o.status == "gave_up" and "red or blue?" in crossed["notes"][-1]["body"]
    assert run(build)[0] == []
    crossed["notes"].append(gitlab.note(gitlab.alice, "Red please."))
    (o,), llm = run(build, [[("write_file", {"path": "cli.py", "content": "import sys\nred = 1\n"})], [DONE], [DONE]])
    assert o.status == "updated" and "Red please." in llm.requests[0]["messages"][1]["content"]


def test_conflicts_wait_for_the_merge_request_below(build, gitlab, stack):
    base, top, _ = stack
    green(gitlab, top)
    gitlab.set_pipeline(base, "running")
    top["has_conflicts"], top["updated_at"] = True, ago(hours=1)
    assert run(build)[0] == []


def test_merge_requests_nobody_touches_any_more_are_left_alone(build, gitlab, crossed):
    crossed["updated_at"] = ago(days=30)
    assert run(build)[0] == []


def test_resolving_conflicts_can_be_turned_off(build, gitlab, crossed):
    assert run(build, followup__resolve_conflicts=False)[0] == []


# ----------------------------------------------------------------------------- acceptance criteria in later rounds
GOOD = [write("greet.py", RIGHT), finish("Greets")]


@pytest.fixture
def opened(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build(GOOD + [LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    (mr,) = gitlab.mrs
    gitlab.refresh_mr(mr)
    green(gitlab, mr)
    mr["notes"].append(gitlab.note(gitlab.alice, "Please simplify greet()."))
    return mr


def done(text):
    return [("finish", {"summary": text, "commit_message": f"fix: {text}", "pipeline_assessment": "not_applicable"})]


def test_a_round_that_breaks_a_criterion_fixes_it_before_pushing(build, gitlab, opened):
    script = [write("greet.py", WRONG), done("shorter"), LOOK, verdicts("not_met", "met"),
              write("greet.py", RIGHT.replace("Greet.", "Say hello.")), done("right again"), LOOK, verdicts("met", "met")]
    (o,), llm = run(build, script)
    assert o.status == "fixed", o.detail
    assert "Hello" in show(gitlab, "greet.py", opened["source_branch"])
    assert any("aren't all met any more" in str(m.get("content")) for r in llm.requests for m in r["messages"])
    assert len(checks(llm)) == 2 and "Please simplify greet()." in checks(llm)[0]["messages"][1]["content"]
    assert "checked again on" in opened["notes"][-1]["body"]


def test_a_round_that_cannot_meet_them_pushes_nothing(build, gitlab, opened):
    script = [write("greet.py", WRONG), done("shorter"), LOOK, verdicts("not_met", "met"), done("same"), LOOK, verdicts("not_met", "met")]
    (o,), _ = run(build, script, acceptance__max_fix_rounds=1)
    assert o.status == "gave_up" and "Hello" in show(gitlab, "greet.py", opened["source_branch"])
    assert "didn't push this round's changes" in opened["notes"][-1]["body"]
    assert "- [x] greet('Bo')" in gitlab.issues[(1, 1)]["description"]          # still true for what is on the branch


def test_a_criterion_that_was_already_open_does_not_block(build, gitlab, opened):
    i = gitlab.issues[(1, 1)]
    i["description"] = i["description"].replace("- [x] greet('Bo')", "- [ ] greet('Bo')")
    (o,), _ = run(build, [write("greet.py", RIGHT + "# x\n"), done("comment"), LOOK, verdicts("not_met", "met")])
    assert o.status == "fixed" and "❌" in opened["notes"][-1]["body"]


def test_without_code_changes_or_when_off_nothing_is_checked(build, gitlab, opened):
    (o,), llm = run(build, [write("greet.py", RIGHT + "# x\n"), done("comment")], acceptance__recheck_followups=False)
    assert o.status == "fixed" and not checks(llm)


# ----------------------------------------------------------------------------- exact values
@pytest.mark.parametrize("required,actual,matches,ok", [
    ("shared secret in orange", "\\x1b[33m, which is orange", True, False),
    ("shared secret in orange", "printed with .yellow()", True, False),
    ("shared secret in orange", "\\x1b[38;5;208m", True, True),
    ("private keys in red", "\x1b[31m5\x1b[0m", True, True),
    ("private keys in red", "\x1b[1;91m5\x1b[0m", True, True),
    ("values in hex", "decimal", False, False),
    ("values in hex", "0x1f", True, True)])
def test_a_met_verdict_has_to_fit_its_own_comparison(required, actual, matches, ok):
    found, problem = _parse([{"criterion": 1, "verdict": "met", "evidence": "ran the program and looked",
                              "details": [{"required": required, "actual": actual, "matches": matches}]}], [Criterion("Colours")])
    assert not problem and (found[0].verdict == "met") is ok


def test_colour_codes_are_named():
    assert colour_codes("\x1b[33mx\x1b[0m \\x1b[31m") == {"33": "yellow", "31": "red"}


# ----------------------------------------------------------------------------- what the manager knows
def test_the_manager_is_told_about_open_merge_requests(build, gitlab, tmp_path):
    mr = base_mr(build, gitlab)
    green(gitlab, mr)
    service, *_, llm = manager(build, [[("list_issues", {"whole_project": True}), ("read_issue", {"iid": 1})], [("submit_status", STATUS)]],
                               tmp_path)
    service.run_once()
    said = f"merge request: !{mr['iid']} into `main`"
    assert all(said in t and "pipeline success" in t for t in tool_results(llm.requests[-1])[:2])


# ----------------------------------------------------------------------------- reviews
SMALL = "Private keys come from a range that is too small to be safe."
AGAIN = "Keys can be guessed: `gen_range` only gives a million values."


def same(yes):
    def respond(req):
        return answers(safe_to_approve=0.9, **{q["name"]: (0.98 if yes else 0.05) if q["name"].startswith("pair_") else 0.98
                                               for q in questions_of(req)})(req)
    return respond


@pytest.mark.parametrize("yes,items", [(True, 1), (False, 2)])
def test_the_same_point_in_other_words_is_listed_once(build, gl, tmp_path, yes, items):
    mr = calc_mr(gl, tmp_path)
    service, *_, llm = reviewer(build, [submit(concerns=[SMALL, AGAIN])] * 2, **ON)
    llm.decide = same(yes)
    service.run_once()
    body = mr["notes"][-1]["body"]
    assert f"{items} item" in body and SMALL in body and (AGAIN in body) is not yes


def test_remarks_on_a_carried_point_do_not_pile_up(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    reviewer(build, [submit(concerns=[SMALL])] * 2)[0].run_once()
    for n, text in enumerate((CALC + "# 1\n", CALC + "# 2\n"), 1):
        push_branch(gl, "feature/calc", {"calc.py": text}, tmp_path)
        gl.refresh_mr(mr)
        gl.set_pipeline(mr, "success")
        again = submit(previous=[{"id": "s1", "status": "not_fixed", "note": f"Look {n}."}])
        reviewer(build, [again] * 2)[0].run_once()
    body = mr["notes"][-1]["body"]
    assert "Look 2." in body and "Look 1." not in body and body.count(SMALL) == 1


def test_a_comment_on_a_line_that_does_not_exist_is_asked_about(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    wrong, right = submit(comments=[comment(151, "mul() adds.")]), submit(comments=[comment(6, "mul() adds.")])
    service, *_, llm = reviewer(build, [wrong, right, submit()])
    service.run_once()
    told = [m["content"] for m in llm.requests[1]["messages"] if m["role"] == "tool"][-1]
    assert "`calc.py:151` (the file has 6 lines)" in told
    assert len(mr["discussions"]) == 1 and "151" not in mr["notes"][-1]["body"]


def test_advisory_scores_stay_out_of_gitlab(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit()] * 2, **{**ON, "decisions__post_advisory_scores": False})
    llm.decide = answers(safe_to_approve=0.11)
    (o,) = service.run_once()
    assert o.status == "approved" and "11%" not in mr["notes"][-1]["body"]


def test_points_that_only_look_alike_both_stay(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    alike = [f"No test covers what happens when `{f}` is given an unknown group name." for f in ("mul", "add")]
    service, *_, llm = reviewer(build, [submit(concerns=alike)] * 2, **ON)
    llm.decide = same(False)
    service.run_once()
    assert all(a in mr["notes"][-1]["body"] for a in alike)


def test_colours_the_issue_asks_for_have_to_be_compared(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE.replace("in greet.py\n\n###", "in greet.py, printed in orange\n\n###", 1))

    def with_details(actual):
        call = verdicts("met", "met")
        call[0][1]["results"][0]["details"] = [{"required": "printed in orange", "actual": actual, "matches": True}]
        return call
    script = GOOD + [LOOK, verdicts("met", "met"), with_details("print(name.yellow())"), write("greet.py", RIGHT + "# 208\n"),
                     finish("orange"), LOOK, with_details("\\x1b[38;5;208m")]
    service, *_, llm = build(script)
    (o,) = service.run_once()
    told = [str(m.get("content")) for r in llm.requests for m in r["messages"]]
    assert o.status == "mr_opened" and any("don't say what the code really does for: orange" in t for t in told)
    assert any("Not as the issue asks: required “printed in orange”" in t for t in told)
