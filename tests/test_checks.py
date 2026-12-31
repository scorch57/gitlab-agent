"""Checks of each role's own work (checks.py): advisory notes by default; mode: gate redoes the step once, then
carries on and flags it."""
from __future__ import annotations

from .test_decisions import questions_of, text_of
from .test_manager import ISSUE_A, STATUS, manager, tool_results
from .test_planning import EXECUTE, PLANNER
from .test_review import CLEAN, GREET, REVIEWER, gl, open_mr, reviewer  # noqa: F401  (gl is a fixture)

ON = {"decisions__enabled": True, "decisions__model": "decider", "decisions__post_advisory_scores": True}
FLAG = "needs-human-check"


def scores(**seqs):
    """A decisions responder: question name -> the probabilities to give, one per time it is asked (the last one
    repeats). Questions not named get 0.99."""
    asked: dict[str, int] = {}

    def respond(req):
        out = []
        for q in questions_of(req):
            vals = seqs.get(q["name"], [0.99])
            i = asked.get(q["name"], 0)
            asked[q["name"]] = i + 1
            out.append({"type": "predicate", "name": q["name"], "probability": vals[min(i, len(vals) - 1)]})
        return {"answers": out}
    respond.asked = asked
    return respond


def requests_for(llm, name):
    return [r for r in llm.decision_requests if any(q["name"] == name for q in questions_of(r))]


def tool_texts(llm) -> str:
    return "\n".join(str(m.get("content") or "") for r in llm.requests for m in r["messages"])


# ============================================================================ reviewer
def test_approval_check_never_sees_the_review_but_the_review_check_does(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, **ON)
    llm.decide = scores()
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    (rc,) = requests_for(llm, "review_covers_changes")
    (ap,) = requests_for(llm, "safe_to_approve")
    assert "Small, correct helper." in text_of(rc) and "+def greet(name):" in text_of(rc)
    assert "`greet.py`" in text_of(rc).split("## Changed files the reviewer opened")[1]
    assert text_of(rc).index("# The automated review") < text_of(rc).index("# Diff")    # cut the diff, not the review
    assert "Small, correct helper." not in text_of(ap) and "+def greet(name):" in text_of(ap)
    note = mr["notes"][-1]["body"]
    assert "review check: 99% (decisions:decider), advisory" in note and "Review check" not in note


def test_advisory_review_check_notes_a_low_score_and_still_approves(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, **ON)
    llm.decide = scores(review_covers_changes=[0.3])
    (o,) = service.run_once()
    assert o.status == "approved" and mr["approved_by"] == [REVIEWER["id"]]
    note = mr["notes"][-1]["body"]
    assert "**Review check (advisory):** besides the review itself, a separate model rated the review 30% likely " \
           "to cover the changes in this merge request, below the 75% it would need if the check were enforced, so " \
           "a human may want to check that it didn't miss anything." in note
    assert FLAG not in mr["labels"] and llm.decide.asked["review_covers_changes"] == 1
    assert o.review["review_flagged"] is False


def test_gated_review_check_sends_the_reviewer_back_once(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    again = [[("submit_review", {"summary": "Small, correct helper; greet.py is the whole change."})]]
    service, *_, llm = reviewer(build, CLEAN + again, decisions__review_check={"mode": "gate"}, **ON)
    llm.decide = scores(review_covers_changes=[0.3, 0.9])
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    assert "## A check of the review\nA separate model was asked whether the review is likely to cover the " \
           "changes in this merge request, and rated it 30% (it needs 75%)" in tool_texts(llm)
    assert "call `submit_review` again" in tool_texts(llm)
    note = mr["notes"][-1]["body"]
    assert "greet.py is the whole change" in note and "review check: 90% after a second try" in note
    assert "Review check" not in note and FLAG not in mr["labels"]


def test_a_review_still_in_doubt_after_its_second_try_is_not_approved(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    again = [[("submit_review", {"summary": "Still small and correct."})]]
    service, *_, llm = reviewer(build, CLEAN + again, decisions__review_check={"mode": "gate"}, **ON)
    llm.decide = scores(review_covers_changes=[0.3, 0.2])
    (o,) = service.run_once()
    assert o.status == "held" and mr["approved_by"] == []
    assert "agent-review::needs-human" in mr["labels"] and FLAG in mr["labels"]
    note = mr["notes"][-1]["body"]
    assert "**Review check:** besides the review itself, a separate model rated the review 20% likely to cover " \
           "the changes in this merge request, below the 75% it needs, even after a second try, so it isn't " \
           "approved; a human should review this merge request." in note
    assert "**What to do:** someone who can approve reviews the change" in note
    assert requests_for(llm, "safe_to_approve") == []             # no approval on the word of a doubtful review
    assert o.review["review_flagged"] is True


def test_a_doubtful_review_with_concerns_is_posted_and_flagged(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    comment = {"path": "greet.py", "line": 2, "body": "Capitalise the greeting.", "severity": "minor"}
    script = CLEAN[:2] + [[("submit_review", {"summary": "One nit.", "comments": [comment]})],
                          [("submit_review", {"summary": "One nit."})]]
    service, *_, llm = reviewer(build, script, decisions__review_check={"mode": "gate"}, **ON)
    llm.decide = scores(review_covers_changes=[0.3])
    (o,) = service.run_once()
    assert o.status == "concerns" and FLAG in mr["labels"] and "agent-review::concerns" in mr["labels"]
    assert "so a human should check that it didn't miss anything" in mr["notes"][-1]["body"]


def test_a_review_check_without_an_answer_never_blocks(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, decisions__review_check={"mode": "gate"}, **ON)
    llm.decide = scores(review_covers_changes=[None])
    (o,) = service.run_once()
    assert o.status == "approved" and FLAG not in mr["labels"]
    assert "review check: no usable answer" in mr["notes"][-1]["body"]


# ============================================================================ developer: result
ISSUE = ("Add greet()", "greet(name) should return a greeting.")
TEST = [[("write_file", {"path": "tests/test_greet.py",
                         "content": "from greet import greet\n\ndef test_greet():\n    assert greet('a') == 'Hello, a!'\n"})],
        [("finish", {"summary": "Added a test for greet().", "commit_message": "test: greet"})]]


def test_result_check_judges_the_diff_not_the_summary_and_notes_a_low_score(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(EXECUTE, **ON)
    llm.decide = scores(changes_resolve_issue=[0.4])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    (req,) = requests_for(llm, "changes_resolve_issue")
    assert "greet(name) should return a greeting." in text_of(req) and "+def greet(n):" in text_of(req)
    assert "Added greet()." not in text_of(req)
    (mr,) = gitlab.mrs
    assert "**Check of the changes (advisory):** a separate model rated the changes 40% likely to do what the " \
           "issue asks, below the 75% it would need if the check were enforced." in mr["description"]
    assert FLAG not in mr["labels"] and llm.decide.asked["changes_resolve_issue"] == 1
    assert "Check of the changes (advisory)" in gitlab.comments(1, 1)[-1]
    assert o.checks == {"result": "result check: 40%, below 75% (decisions:decider), advisory"}


def test_a_confident_result_check_is_small_print(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(EXECUTE, **ON)
    llm.decide = scores(changes_resolve_issue=[0.95])
    service.run_once()
    (mr,) = gitlab.mrs
    assert "<sub>result check: 95% (decisions:decider), advisory</sub>" in mr["description"]
    assert "⚠️" not in mr["description"] and "result check" not in gitlab.comments(1, 1)[-1]


def test_gated_result_check_gets_one_more_pass_on_the_branch(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(EXECUTE + TEST, decisions__result={"mode": "gate"}, **ON)
    llm.decide = scores(changes_resolve_issue=[0.4, 0.9])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    second = [r for r in llm.requests if "## A check of the changes" in r["messages"][1]["content"]]
    assert second and "Do anything that is missing" in second[0]["messages"][1]["content"]
    first, again = requests_for(llm, "changes_resolve_issue")
    assert "tests/test_greet.py" not in text_of(first) and "tests/test_greet.py" in text_of(again)
    (mr,) = gitlab.mrs
    assert "**After a check of the changes:** Added a test for greet()." in mr["description"]
    assert "tests/test_greet.py" in mr["description"]                        # in the files changed
    assert "result check: 90% after a second try" in mr["description"] and FLAG not in mr["labels"]


def test_a_result_still_in_doubt_is_opened_and_flagged(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(EXECUTE + TEST, decisions__result={"mode": "gate"}, **ON)
    llm.decide = scores(changes_resolve_issue=[0.4, 0.3])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    (mr,) = gitlab.mrs
    assert FLAG in mr["labels"]
    assert "**Check of the changes:** a separate model rated the changes 30% likely to do what the issue asks, " \
           "below the 75% it needs, even after a second try." in mr["description"]


def test_an_unfinished_second_pass_is_dropped(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    stray = [[("write_file", {"path": "stray.txt", "content": "half done\n"})],
             [("give_up", {"reason": "I can't tell what is missing."})]]
    service, *_, llm = build(EXECUTE + stray, decisions__result={"mode": "gate"}, **ON)
    llm.decide = scores(changes_resolve_issue=[0.4, 0.4])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    (mr,) = gitlab.mrs
    assert "stray.txt" not in mr["description"] and FLAG in mr["labels"]


# ============================================================================ developer: plan
def test_advisory_plan_check_notes_a_low_score(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(PLANNER + EXECUTE, planning__model="planner-xl", **ON)
    llm.decide = scores(plan_resolves_issue=[0.3])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    (req,) = requests_for(llm, "plan_resolves_issue")
    assert "# The plan" in text_of(req) and "greet(name) should return a greeting." in text_of(req)
    assert [r["model"] for r in llm.requests].count("planner-xl") == 2          # planned once
    (mr,) = gitlab.mrs
    assert "**Plan check (advisory):** a separate model rated the plan 30% likely to fully resolve the issue" \
           in mr["description"]


def test_gated_plan_check_plans_once_more(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    better = [[("submit_plan", {"plan": "1. Create greet.py with greet(name).\n2. Test it in tests/test_greet.py."})]]
    service, *_, llm = build(PLANNER + better + EXECUTE, planning__model="planner-xl",
                             decisions__plan={"mode": "gate"}, **ON)
    llm.decide = scores(plan_resolves_issue=[0.3, 0.9])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    planner = [r for r in llm.requests if r["model"] == "planner-xl"]
    assert "## A check of the plan" in planner[-1]["messages"][1]["content"]
    executor = next(r for r in llm.requests if r["model"] != "planner-xl")
    assert "Test it in tests/test_greet.py" in executor["messages"][1]["content"]
    (mr,) = gitlab.mrs
    assert "plan check: 90% after a second try" in mr["description"] and "Plan check" not in mr["description"]
    assert "planned by model `planner-xl` (3 iterations)" in gitlab.comments(1, 1)[-1]


def test_a_split_issue_skips_the_plan_check_but_checks_the_whole_result(build, gitlab):
    from .test_stacking import BIG, PARTS, finish, write
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    plan = [("submit_plan", {"plan": "Write the one file this part needs, then finish."})]
    script = [[("submit_parts", PARTS)], plan, write("greet.py", "g = 1\n"), finish("A"),
              plan, write("farewell.py", "f = 1\n"), finish("B")]
    service, *_, llm = build(script, planning__model="planner-xl", decisions__split={"deliver": "commits"}, **ON)
    llm.decide = scores(should_split=[0.95])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert requests_for(llm, "plan_resolves_issue") == []       # a part's plan isn't the whole issue's
    (req,) = requests_for(llm, "changes_resolve_issue")
    assert "+g = 1" in text_of(req) and "+f = 1" in text_of(req)   # checked once, on all the parts


# ============================================================================ manager
def test_advisory_goal_check_notes_a_low_score(build, gitlab, tmp_path):
    script = [[("create_issue", ISSUE_A)], [("submit_status", STATUS)]]
    service, *_, llm = manager(build, script, tmp_path, **ON)
    llm.decide = scores(issue_advances_goal=[0.3])
    (o,) = service.run_once()
    assert o.created == ["#1"]
    (req,) = requests_for(llm, "issue_advances_goal")
    assert "Greeting service" in text_of(req) and ISSUE_A["title"] in text_of(req)
    a = gitlab.issues[(1, 1)]
    assert "**Goal check (advisory):** a separate model rated this issue 30% likely to move the goal forward " \
           "without duplicating open or finished work" in a["description"]
    assert FLAG not in a["labels"] and "note: goal check: 30%" in "\n".join(tool_results(llm.requests[-1]))


def test_gated_goal_check_refuses_one_draft_then_flags(build, gitlab, tmp_path):
    reworked = {**ISSUE_A, "title": "Add greet() with tests"}
    script = [[("create_issue", ISSUE_A)], [("create_issue", reworked)], [("submit_status", STATUS)]]
    service, *_, llm = manager(build, script, tmp_path, decisions__new_issues={"mode": "gate"}, **ON)
    llm.decide = scores(issue_advances_goal=[0.3, 0.2])
    (o,) = service.run_once()
    assert o.created == ["#1"]
    results = "\n".join(tool_results(llm.requests[-1]))
    assert "Not created. ## A check of this issue" in results and "flagged for a human" in results
    a = gitlab.issues[(1, 1)]
    assert a["title"] == "Add greet() with tests" and FLAG in a["labels"]
    assert "**Goal check:** a separate model rated this issue 20% likely" in a["description"]
    assert "even after a second try" in a["description"]


def test_gated_goal_check_accepts_a_better_second_draft(build, gitlab, tmp_path):
    reworked = {**ISSUE_A, "title": "Add greet() with tests"}
    script = [[("create_issue", ISSUE_A)], [("create_issue", reworked)], [("submit_status", STATUS)]]
    service, *_, llm = manager(build, script, tmp_path, decisions__new_issues={"mode": "gate"}, **ON)
    llm.decide = scores(issue_advances_goal=[0.3, 0.9])
    service.run_once()
    a = gitlab.issues[(1, 1)]
    assert FLAG not in a["labels"] and "goal check: 90% after a second try" in a["description"]
    assert "Goal check" not in a["description"]


def test_a_grouped_issue_in_doubt_flags_the_shared_merge_request(build, gitlab):
    from .test_grouping import G15, choose, do_issue, first_mr
    mr = first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    fix = do_issue("dh/modp15_test.py", "assert True\n", "Added a test for group 15.")
    service, *_, llm = build([choose(1)] + do_issue("dh/modp15.py", "P15 = 0xEEEE\n", "Added MODP group 15.") + fix,
                             decisions__result={"mode": "gate"}, **ON)
    llm.decide = scores(changes_resolve_issue=[0.4, 0.3])
    (o,) = service.run_once()
    assert o.status == "mr_extended", o.detail
    first, again = requests_for(llm, "changes_resolve_issue")
    assert "+P15 = 0xEEEE" in text_of(first) and "dh/modp15_test.py" in text_of(again)
    assert "Implement the 3072-bit MODP group" in text_of(first)
    assert FLAG in mr["labels"]
    assert "**Check of the changes:** a separate model rated the changes 30% likely" in mr["notes"][-1]["body"]
    assert "Check of the changes:" in mr["description"]
    assert "**After a check of the changes:** Added a test for group 15." in mr["description"]


def test_each_check_can_be_turned_off_on_its_own(build, gitlab):
    gitlab.add_issue(1, 1, *ISSUE)
    service, *_, llm = build(PLANNER + EXECUTE, planning__model="planner-xl", decisions__result={"enabled": False},
                             **ON)
    llm.decide = scores()
    service.run_once()
    assert requests_for(llm, "changes_resolve_issue") == [] and len(requests_for(llm, "plan_resolves_issue")) == 1


def test_stacked_parts_are_not_checked_against_the_whole_issue(build, gitlab):
    from .test_stacking import BIG, PARTS, finish, write
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    script = [[("submit_parts", PARTS)], write("greet.py", "g = 1\n"), finish("A"), write("farewell.py", "f = 1\n"),
              finish("B")]
    service, *_, llm = build(script, decisions__split={"deliver": "stacked"}, **ON)
    llm.decide = scores(should_split=[0.95])
    service.run_once()
    assert len(gitlab.mrs) == 2 and requests_for(llm, "changes_resolve_issue") == []
