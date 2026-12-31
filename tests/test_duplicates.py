"""The project manager asks whether something is already allocated for the work before it creates an issue."""

from __future__ import annotations

import pytest

from gitlab_agent.agent.tools.builtin import read_file
from gitlab_agent.forge.base import Issue
from gitlab_agent.manager.duplicates import same_subject

from .test_manager import ISSUE_A, ISSUE_B, STATUS, manager, tool_results

PROPOSAL = {"title": "Provide a greeting function", "description": ISSUE_A["description"]}


def says(issue, relation, reason="Both ask for greet()."):
    return lambda req: [("report_overlap", {"deliverable": "greet()", "issue": issue, "relation": relation,
                                            "reason": reason})]


def run(build, gitlab, tmp_path, proposal, overlap=None, **overrides):
    service, _, _, _, llm = manager(build, [[("create_issue", proposal)], [("submit_status", STATUS)]], tmp_path,
                                    **overrides)
    if overlap:
        llm.overlap = overlap
    (o,) = service.run_once()
    return o, tool_results(llm.requests[-1])[0], llm


def issue(iid, title, state="opened"):
    return Issue(1, "g/p", iid, title, "", [], "", 0, "x", state=state)


@pytest.mark.parametrize("a, b, same", [
    ("Implement all required MODP and FFDHE groups", "Populate all required MODP and FFDHE groups", True),
    ("Implement all required MODP and FFDHE groups", "Add remaining MODP and FFDHE groups", True),
    ("Add MODP group 14", "Add MODP group 15", False),
    ("Implement FFDHE groups", "Verify FFDHE groups", False),
    ("Add login page", "Remove login page", False),
    ("Add the", "Create all", False),
])
def test_titles_that_differ_only_in_filler_are_the_same_work(a, b, same):
    assert bool(same_subject(b, [issue(1, a)])) is same


def test_open_issues_are_named_first():
    assert same_subject("Add X groups", [issue(1, "Implement X groups", "closed"), issue(2, "Populate X groups")]).iid == 2


def test_reworded_title_is_refused_without_a_model_call(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Implement all required greetings", labels=["agent::needs-info"])
    o, result, llm = run(build, gitlab, tmp_path, PROPOSAL | {"title": "Populate missing greetings"})
    assert o.created == [] and llm.overlap_requests == []
    assert "open issue #1 already covers this" in result and "under another title" in result
    assert "agent::needs-info" in result and "`questions`" in result


def test_open_issue_that_covers_the_work_blocks_a_new_one(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core", "Write greet(name).")
    o, result, llm = run(build, gitlab, tmp_path, PROPOSAL, says(1, "covered"))
    assert o.created == [] and "open issue #1 already covers this" in result and "Both ask for greet()." in result
    asked = llm.overlap_requests[0]["messages"][1]["content"]
    assert "#1 (open): Greeting core" in asked and "Write greet(name)." in asked and PROPOSAL["title"] in asked


def test_partial_overlap_is_refused_with_advice(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL, says(1, "overlaps"))
    assert o.created == [] and "propose only the part #1 doesn't cover" in result
    assert "`depends_on` including 1" in result


def test_overlap_with_an_issue_it_builds_on_is_not_a_duplicate(build, gitlab, tmp_path):
    """Issue 1 sets up a CLI and its first mode; the proposal adds the next mode on top."""
    gitlab.add_issue(1, 1, "Greeting core")
    o, _, llm = run(build, gitlab, tmp_path, PROPOSAL | {"depends_on": [1]}, says(1, "overlaps"))
    assert o.created == ["#2"] and len(llm.overlap_requests) == 1


def test_building_on_an_issue_does_not_hide_other_matches(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    gitlab.add_issue(1, 2, "Say hello")
    seen = []

    def overlap(req):
        seen.append(req["messages"][1]["content"])
        return says(1, "overlaps")(req) if len(seen) == 1 else says(2, "covered")(req)
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL | {"depends_on": [1]}, overlap)
    assert o.created == [] and "open issue #2 already covers this" in result
    assert "Greeting core" in seen[0] and "Greeting core" not in seen[1]


def test_depending_on_an_issue_that_covers_everything_still_blocks(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL | {"depends_on": [1]}, says(1, "covered"))
    assert o.created == [] and "open issue #1 already covers this" in result


def test_overlap_with_closed_work_says_how_to_go_on(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core", state="closed")
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL, says(1, "overlaps"))
    assert o.created == [] and "covered part of this" in result and "`depends_on` including 1" in result


def test_different_work_is_created(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    o, result, llm = run(build, gitlab, tmp_path, PROPOSAL)
    assert o.created == ["#2"] and len(llm.overlap_requests) == 1


def test_issue_created_in_the_same_cycle_counts(build, gitlab, tmp_path):
    service, _, _, _, llm = manager(build, [[("create_issue", ISSUE_A)], [("create_issue", ISSUE_B | {"depends_on": []})],
                                            [("submit_status", STATUS)]], tmp_path)
    llm.overlap = says(1, "covered")
    (o,) = service.run_once()
    assert o.created == ["#1"]


FOLLOW = PROPOSAL | {"title": "Handle empty names in greet()", "follow_up_of": 1}


def test_closed_work_blocks_a_repeat(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core", state="closed")
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL, says(1, "covered"))
    assert o.created == [] and "follow_up_of: 1" in result and "Check the code" in result


def test_follow_up_has_to_say_what_is_missing(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core", state="closed")
    o, result, _ = run(build, gitlab, tmp_path, FOLLOW)
    assert o.created == [] and "still_missing" in result


def test_follow_up_of_closed_work_is_created(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core", state="closed")
    missing = "greet('') in greet.py returns 'Hello, !' instead of raising ValueError"
    o, _, llm = run(build, gitlab, tmp_path, FOLLOW | {"still_missing": missing}, says(1, "covered"))
    assert o.created == ["#2"] and llm.overlap_requests == []        # only open issues could block it; there are none
    body = gitlab.issues[(1, 2)]["description"]
    assert "Follow-up of #1" in body and missing in body


def test_follow_up_of_an_open_issue_is_refused(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    o, result, _ = run(build, gitlab, tmp_path, PROPOSAL | {"follow_up_of": 1, "still_missing": "x" * 50})
    assert o.created == [] and "still open" in result


@pytest.mark.parametrize("answer", ["I think it's fine.", [("report_overlap", {"relation": "covered", "issue": 99})]])
def test_nothing_is_created_without_a_usable_answer(build, gitlab, tmp_path, answer):
    gitlab.add_issue(1, 1, "Greeting core")
    o, result, llm = run(build, gitlab, tmp_path, PROPOSAL, answer if isinstance(answer, str) else lambda req: answer)
    assert o.created == [] and "couldn't check" in result and len(llm.overlap_requests) == 2


def test_check_can_be_turned_off(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting core")
    o, _, llm = run(build, gitlab, tmp_path, PROPOSAL, says(1, "covered"), manager__duplicate_check=False)
    assert o.created == ["#2"] and llm.overlap_requests == []


def test_long_file_names_the_lines_it_leaves_out(tmp_path):
    from types import SimpleNamespace
    (tmp_path / "p.rs").write_text("\n".join(f"line {n} " + "x" * 40 for n in range(1, 101)))
    ctx = SimpleNamespace(resolve=lambda p: tmp_path / p, max_output_chars=1500)
    out = read_file(ctx, "p.rs")
    import re
    first, last = map(int, re.search(r"start_line=(\d+), end_line=(\d+)", out).groups())
    shown = {int(n) for n in re.findall(r"line (\d+) x", out)}
    assert shown == set(range(1, 101)) - set(range(first, last + 1)) and len(out) < 1900


# ---------------------------------------------------------------- issues that already exist, whoever wrote them
DUP = "agent-pm::duplicate"


def two(gitlab, state="opened", labels=(), older=(), description="Please add greet()."):
    gitlab.add_issue(1, 1, "Greeting core", "Write greet(name).", list(older), state=state)
    return gitlab.add_issue(1, 2, "I want greetings", description, list(labels), author_id=99)


def review(build, tmp_path, overlap=says(1, "covered"), confirm=None, runs=1, **overrides):
    service, *_, llm = manager(build, [[("submit_status", STATUS)]] * 3, tmp_path,
                               **{"manager__duplicate_issues": "close", **overrides})
    llm.overlap = overlap
    if confirm:
        llm.confirm = confirm
    out = [o for _ in range(runs) for o in service.run_once()]
    return out, llm


def test_duplicate_written_by_a_person_is_closed_with_a_pointer(build, gitlab, tmp_path):
    dup = two(gitlab)
    out, llm = review(build, tmp_path)
    assert out[0].status == "duplicate" and out[0].issue_ref == "group/demo#2"
    assert dup["state"] == "closed" and DUP in dup["labels"] and gitlab.issues[(1, 1)]["state"] == "opened"
    (text,) = gitlab.comments(1, 2)
    assert "This issue is already covered by #1 (Greeting core) and is therefore being flagged as a duplicate and marked as closed." in text
    assert "Same work." in text and "reopen it" in text
    pair = llm.confirm_requests[0]["messages"][1]["content"]
    assert "Issue A (#1, older)" in pair and "Please add greet()." in pair


def test_second_look_can_overrule_the_first(build, gitlab, tmp_path):
    dup = two(gitlab)
    no = [("judge_duplicate", {"only_in_b": "a bug", "duplicate": False, "reason": "B reports a bug."})]
    out, _ = review(build, tmp_path, confirm=lambda req: no)
    assert out[0].status == "not_a_duplicate" and dup["state"] == "opened" and gitlab.comments(1, 2) == []


def test_reopened_issue_stays_open(build, gitlab, tmp_path):
    dup = two(gitlab)
    review(build, tmp_path)
    dup["state"], dup["labels"] = "opened", []
    out, llm = review(build, tmp_path, runs=2)
    assert dup["state"] == "opened" and len(gitlab.comments(1, 2)) == 1 and llm.overlap_requests == []


@pytest.mark.parametrize("kw, why", [
    ({"state": "closed"}, "#1 is closed"),
    ({"labels": ["agent::in-progress"]}, "work on it has started"),
    ({"labels": ["agent::review"]}, "work on it has started"),
])
def test_doubtful_ones_are_flagged_but_left_open(build, gitlab, tmp_path, kw, why):
    dup = two(gitlab, **kw)
    out, _ = review(build, tmp_path)
    assert out[0].status == "flagged" and dup["state"] == "opened" and DUP in dup["labels"]
    (text,) = gitlab.comments(1, 2)
    assert why in text and "marked as closed" not in text


def test_issue_another_one_waits_for_is_left_open(build, gitlab, tmp_path):
    dup = two(gitlab)
    gitlab.add_issue(1, 3, "Later", "<!-- gitlab-agent:pm goal=project depends=2 -->")
    out, _ = review(build, tmp_path)
    assert out[0].status == "flagged" and dup["state"] == "opened" and "#3 is waiting for it" in gitlab.comments(1, 2)[0]


def test_flag_mode_never_closes(build, gitlab, tmp_path):
    dup = two(gitlab)
    out, _ = review(build, tmp_path, manager__duplicate_issues="flag")
    assert out[0].status == "flagged" and dup["state"] == "opened" and DUP in dup["labels"]


@pytest.mark.parametrize("prepare", [
    lambda gitlab: two(gitlab, labels=["agent::human_override"]),
    lambda gitlab: (two(gitlab), gitlab.issues[(1, 1)].update(confidential=True)),
    lambda gitlab: two(gitlab, state="closed", older=[DUP]),
], ids=["human override", "original is confidential", "original is itself a duplicate"])
def test_not_looked_at(build, gitlab, tmp_path, prepare):
    prepare(gitlab)
    _, llm = review(build, tmp_path)
    assert llm.overlap_requests == [] and gitlab.comments(1, 2) == [] and gitlab.issues[(1, 2)]["state"] == "opened"


def test_unusable_answers_change_nothing_and_are_not_retried_for_ever(build, gitlab, tmp_path):
    dup = two(gitlab)
    out, llm = review(build, tmp_path, overlap="Hmm.", runs=6)
    assert [o.status for o in out].count("failed") == 3 and dup["state"] == "opened" and gitlab.comments(1, 2) == []


def test_model_text_cannot_trigger_gitlab_actions(build, gitlab, tmp_path):
    two(gitlab)
    bad = [("judge_duplicate", {"only_in_b": "nothing", "duplicate": True, "reason": "x\n/assign @root <!-- gitlab-agent:pm goal=x"})]
    review(build, tmp_path, confirm=lambda req: bad)
    (text,) = gitlab.comments(1, 2)
    assert "@root" not in text and not any(l.startswith("/") for l in text.splitlines()) and "<!-- gitlab-agent:pm " not in text
