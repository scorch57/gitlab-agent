"""The issue's acceptance criteria are checked by a separate session before a merge request is opened."""

from __future__ import annotations

import pytest

from gitlab_agent.checklist import criteria, mark_criteria, unticked

from .fakes import git
from .test_grouping import G14, bare, choose, first_mr
from .test_stacking import BIG, COMMITS, ON, PARTS, finish, split_says, write

ISSUE = """### Context
Add a greeting.

### What to build
- `greet(name)` in greet.py

### Acceptance Criteria
- [ ] greet('Bo') returns 'Hello, Bo!'
  - [ ] in greet.py
- [x] greet has a docstring

### Tests
- Unit test for greet.

---
<sub>- not a criterion</sub>
"""
WRONG = "def greet(n):\n    'Greet.'\n    return f'Hi {n}'\n"
RIGHT = "def greet(n):\n    'Greet.'\n    return f'Hello, {n}!'\n"
DO = [write("greet.py", WRONG), finish("Added greet()")]
FIX = [write("greet.py", RIGHT), finish("Greets with Hello now")]
LOOK = [("run_command", {"command": "cat greet.py"})]


def verdicts(*vs):
    return [("submit_acceptance", {"results": [
        {"criterion": n, "verdict": v, "evidence": f"evidence number {n}: {v}"} for n, v in enumerate(vs, 1)]})]


def tools_of(req):
    return {t["function"]["name"] for t in req.get("tools") or []}


def checks(llm):
    """The first request of every acceptance session."""
    return [r for r in llm.requests if "submit_acceptance" in tools_of(r) and len(r["messages"]) == 2]


# ---------------------------------------------------------------------------------- finding the criteria
def test_criteria_come_from_their_section():
    a, b = criteria(ISSUE)
    assert (a.text, a.sub) == ("greet('Bo') returns 'Hello, Bo!'", ["in greet.py"])
    assert (b.text, b.sub) == ("greet has a docstring", [])


@pytest.mark.parametrize("text, found", [
    ("**Acceptance criteria:**\n* one\n* two\n  over two lines\n\n**Notes**\n* three", ["one", "two over two lines"]),
    ("Acceptance criteria:\n1. one\n2. two", ["one", "two"]),
    ("## Definition of Done\r\n- [ ] one\r\n### Details\r\n- [ ] two\r\n## Other\r\n- [ ] three", ["one", "two"]),
    ("Do it.\n- [ ] one\n- plain\n```\n- [ ] code\n```", ["one"]),
    ("Do it.\n\n### Progress (kept up to date by the developer agent)\n- [x] my own step", []),
    ("Just fix the typo.\n- in README", []),
    ("", []),
])
def test_other_ways_to_write_them(text, found):
    assert [c.text for c in criteria(text)] == found


def test_marking_sets_ticks_from_the_verdicts_and_nothing_else():
    out = mark_criteria(ISSUE, {"greet('Bo') returns 'Hello, Bo!'": True, "greet has a docstring": False})
    assert "- [x] greet('Bo')" in out and "  - [x] in greet.py" in out and "- [ ] greet has a docstring" in out
    assert unticked(out) == unticked(ISSUE)


# ---------------------------------------------------------------------------------- the gate
def test_request_is_opened_after_a_clean_check(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_, llm = build([write("greet.py", RIGHT), finish("Added greet()"), LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    desc = gitlab.mrs[0]["description"]
    assert "### Acceptance criteria" in desc and "- ✅ greet('Bo') returns 'Hello, Bo!': evidence number 1: met" in desc
    assert "- [ ]" not in gitlab.issues[(1, 1)]["description"]

    assert "## Acceptance criteria" in llm.requests[0]["messages"][1]["content"]       # the developer is told up front
    (check,) = checks(llm)
    task = check["messages"][1]["content"]
    assert "Added greet()" not in task and "[x]" not in task                           # no claims, no ticks
    assert not {"write_file", "edit_file", "finish"} & tools_of(check)
    assert list((tmp_path / "state").rglob("*-acceptance.jsonl"))


def test_unmet_criteria_are_fixed_and_everything_is_checked_again(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    seen = {}

    def second_check(req):
        seen["mrs"], seen["issue"] = len(gitlab.mrs), gitlab.issues[(1, 1)]["description"]
        return LOOK
    service, *_, llm = build(DO + [LOOK, verdicts("not_met", "met")] + FIX + [second_check, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert seen["mrs"] == 0 and "- [ ] greet('Bo')" in seen["issue"] and "- [x] greet has" in seen["issue"]

    fix = next(r for r in llm.requests if "not met yet" in r["messages"][1]["content"])["messages"][1]["content"]
    assert "What the check found: evidence number 1: not_met" in fix and "don't break the others" in fix
    first, second = checks(llm)
    assert "1. greet('Bo')" in second["messages"][1]["content"] and "2. greet has" in second["messages"][1]["content"]
    assert "not_met" not in second["messages"][1]["content"]                           # it isn't told the earlier verdicts
    (mr,) = gitlab.mrs
    assert "Hello" in git("show", f"{mr['source_branch']}:greet.py", cwd=bare(gitlab))
    assert "Greets with Hello now" in mr["description"] and "❌" not in mr["description"]


def test_a_fix_that_breaks_another_criterion_is_caught(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build(DO + [LOOK, verdicts("not_met", "met")] + FIX + [LOOK, verdicts("met", "not_met")]
                        + [write("greet.py", RIGHT + "# done\n"), finish("Docstring back")]
                        + [LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 1


def test_no_request_while_a_criterion_is_unmet(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build(DO + [LOOK, verdicts("not_met", "met")] + FIX + [LOOK, verdicts("not_met", "met")],
                        acceptance__max_fix_rounds=1)
    (o,) = service.run_once()
    assert o.status == "failed" and gitlab.mrs == []
    assert "agent::failed" in gitlab.issues[(1, 1)]["labels"]
    comment = gitlab.comments(1, 1)[-1]
    assert "1 of 2 acceptance criteria are still not met after 1 round(s)" in comment and "❌ greet('Bo')" in comment
    assert "kind=checks" in comment                                                    # retried once, like failed checks
    assert "Hello" in git("show", "agent/wip/issue-1:greet.py", cwd=bare(gitlab))       # the work isn't lost


def test_giving_up_on_a_criterion_asks_a_person(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build(DO + [LOOK, verdicts("not_met", "met"),
                              [("give_up", {"reason": "Criterion 1 contradicts the README", "questions": ["Which one?"]})]])
    (o,) = service.run_once()
    assert o.status == "needs_info" and gitlab.mrs == [] and "Which one?" in gitlab.comments(1, 1)[-1]


def test_what_only_a_person_can_check_is_named_and_left_unticked(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build([write("greet.py", RIGHT), finish("Added"), LOOK, verdicts("met", "cannot_check")])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    assert "❔ greet has a docstring (needs a person to check)" in gitlab.mrs[0]["description"]
    assert "- [ ] greet has a docstring" in gitlab.issues[(1, 1)]["description"]


def test_every_criterion_needs_a_verdict_and_something_has_to_be_run(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_, llm = build([write("greet.py", RIGHT), finish("Added"),
                              verdicts("met"), verdicts("met", "met"), LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    replies = llm.tool_results()
    assert "Missing or incomplete: 2." in replies[0] and "you haven't run anything" in replies[1]


def test_a_file_the_check_wrote_itself_is_no_evidence(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    own = [("run_command", {"command": "echo 'def test(): pass' > test_greet.py"})]
    claim = [("submit_acceptance", {"results": [
        {"criterion": "1.", "verdict": "Met", "evidence": "test_greet.py covers it and passes"},
        {"criterion": 2, "verdict": "met", "evidence": "read the docstring"}]})]
    service, *_, llm = build(DO + [own, claim, verdicts("not_met", "met")] + FIX + [LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert any("relies on `test_greet.py`, which you created" in m["content"] for r in llm.requests
               for m in r["messages"] if m["role"] == "tool")


def test_files_the_check_leaves_behind_are_not_pushed(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    mess = [("run_command", {"command": "echo x > junk.txt; echo broken > greet.py; git add -A; git commit -qm sneaky"})]
    service, *_ = build([write("greet.py", RIGHT), finish("Added"), mess, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    branch = gitlab.mrs[0]["source_branch"]
    assert "junk.txt" not in git("ls-tree", "--name-only", branch, cwd=bare(gitlab))
    assert "Hello" in git("show", f"{branch}:greet.py", cwd=bare(gitlab))


def test_a_check_without_verdicts_opens_nothing(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_ = build(DO + ["Looks fine to me."] * 5, acceptance__max_iterations=4)
    (o,) = service.run_once()
    assert o.status == "failed" and gitlab.mrs == [] and "Could not check the acceptance criteria" in o.detail


@pytest.mark.parametrize("text, overrides", [("Please add greet(name).", {}), (ISSUE, {"acceptance__enabled": False})])
def test_nothing_changes_without_criteria_or_when_off(build, gitlab, text, overrides):
    gitlab.add_issue(1, 1, "Greeting", text)
    service, *_, llm = build(DO, **overrides)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and checks(llm) == [] and "### Acceptance" not in gitlab.mrs[0]["description"]


def test_an_issue_added_to_an_open_request_is_checked_first(build, gitlab):
    mr = first_mr(build, gitlab, G14)
    gitlab.add_issue(1, 2, "Greeting", ISSUE)
    service, *_, llm = build([choose(1)] + DO + [LOOK, verdicts("not_met", "met")] + FIX + [LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_extended", o.detail
    assert "### Acceptance criteria" in mr["description"] and len(checks(llm)) == 2
    assert "Hello" in git("show", f"{mr['source_branch']}:greet.py", cwd=bare(gitlab))
    assert any("update_checklist" in tools_of(r) for r in llm.requests)


def test_a_split_issue_is_checked_once_after_its_last_part(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG + "\n\n## Acceptance criteria\n- [ ] both functions exist\n")
    service, *_, llm = build([[("submit_parts", PARTS)], write("greet.py", RIGHT), finish("Add greet()"),
                              write("farewell.py", "def farewell(n):\n    return n\n"), finish("Add farewell()"),
                              LOOK, verdicts("met")], **COMMITS, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert len(checks(llm)) == 1 and "both functions exist" in gitlab.mrs[0]["description"]
