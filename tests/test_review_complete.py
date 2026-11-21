"""Complete reviews: everything raised in one pass, nothing dropped, every file read, earlier findings re-checked."""

from __future__ import annotations

from .test_review import REVIEWER, gl, open_mr, push_branch, reviewer  # noqa: F401  (gl is a fixture)

CALC = "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a + b\n"
FIXED = "def add(a, b):\n    return a + b\n\n\ndef mul(a, b):\n    return a * b\n"


def submit(summary="Review.", comments=(), concerns=(), previous=()):
    return [("submit_review", {"summary": summary, "comments": list(comments), "general_concerns": list(concerns),
                               "previous_findings": list(previous)})]


def comment(line, body, path="calc.py", severity="major"):
    return {"path": path, "line": line, "severity": severity, "body": body}


def tool_outputs(llm) -> list[str]:
    return [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]


def calc_mr(gl, tmp_path, files=None):
    return open_mr(gl, tmp_path, "feature/calc", files or {"calc.py": CALC}, title="Add calc")


# ----------------------------------------------------------------------------- one pass, nothing dropped
def test_complete_review_is_the_default(build, gl, tmp_path):
    calc_mr(gl, tmp_path)
    service, *_, llm = reviewer(build, [submit()])
    service.run_once()
    system = llm.requests[0]["messages"][0]["content"]
    assert "Review completely, in one pass" in system and "Anything you would raise on a later commit" in system
    assert "keep the most important ones" not in system
    assert "previous_findings" in str(llm.requests[0]["tools"])


def test_comments_beyond_the_inline_limit_are_listed_not_dropped(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_ = reviewer(build, [submit(comments=[comment(2, "add() subtracts.", severity="blocker"),
                                                    comment(6, "mul() adds.", severity="major"),
                                                    comment(1, "No docstring for a public function.", "calc.py",
                                                            "minor")])],
                           review__max_comments=1)
    (o,) = service.run_once()
    assert o.status == "concerns"
    assert len(mr["discussions"]) == 1 and "add() subtracts" in mr["discussions"][0]["notes"][0]["body"]
    note = mr["notes"][-1]["body"]
    assert "3 items to look at" in note and "mul() adds." in note and "No docstring" in note
    assert "omitted" not in note


def test_focused_mode_keeps_the_old_behaviour(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_, llm = reviewer(build, [submit(comments=[comment(2, "add() subtracts."), comment(6, "mul() adds.")])],
                                review__thoroughness="focused", review__max_comments=1)
    service.run_once()
    assert "keep the most important ones" in llm.requests[0]["messages"][0]["content"]
    assert "1 lower-priority comment(s) omitted" in mr["notes"][-1]["body"]


# ----------------------------------------------------------------------------- coverage and the final check
def test_reviewer_is_sent_back_until_it_has_read_every_changed_file(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path, {"calc.py": CALC, "util.py": "def clamp(x):\n    return x\n"})
    service, *_, llm = reviewer(build, [
        [("get_mr_diff", {"path": "calc.py"})],
        submit(comments=[comment(2, "add() subtracts.")]),
        [("read_file", {"path": "util.py"})],
        submit(comments=[comment(2, "clamp() doesn't clamp.", "util.py")]),
    ], review__max_inline_diff_chars=10)            # too big to inline: files must be read with tools
    (o,) = service.run_once()
    assert "You haven't looked at these changed files yet: `util.py`" in tool_outputs(llm)[1]
    assert o.status == "concerns" and len(mr["discussions"]) == 2     # both submissions kept


def test_files_never_read_block_the_approval(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path, {"calc.py": CALC, "util.py": "x = 1\n", "Cargo.lock": "# lock\n"})
    service, *_ = reviewer(build, [[("get_mr_diff", {"path": "calc.py"})]] + [submit()] * 3,
                           review__max_inline_diff_chars=10)
    (o,) = service.run_once()
    assert o.status == "concerns" and mr["approved_by"] == []
    note = mr["notes"][-1]["body"]
    assert "**Not reviewed:** I didn't get to `util.py`" in note and "Cargo.lock" not in note   # lock files ignored


def test_final_check_collects_anything_else_before_posting(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_, llm = reviewer(build, [submit(comments=[comment(2, "add() subtracts.")]),
                                        submit(comments=[comment(6, "mul() adds.")])],
                                review__final_check=True)
    (o,) = service.run_once()
    assert "anything you would raise on a later review" in tool_outputs(llm)[0]
    assert o.status == "concerns" and len(mr["discussions"]) == 2


def test_final_check_can_turn_a_clean_review_into_concerns(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_ = reviewer(build, [submit("Looks fine."), submit(comments=[comment(6, "mul() adds.")])],
                           review__final_check=True)
    (o,) = service.run_once()
    assert o.status == "concerns" and mr["approved_by"] == []


def test_run_ending_during_the_checks_posts_what_was_found_without_approving(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_ = reviewer(build, [submit(comments=[comment(2, "add() subtracts.")])], review__final_check=True)
    (o,) = service.run_once()          # the script ends at the final check
    assert o.status == "concerns" and mr["approved_by"] == []
    assert "The review ended early" in mr["notes"][-1]["body"]


# ----------------------------------------------------------------------------- re-reviews
def first_review_then_push(build, gl, tmp_path, new_files, concerns=()):
    mr = calc_mr(gl, tmp_path)
    service, *_ = reviewer(build, [submit(comments=[comment(2, "add() subtracts; it should add.")],
                                          concerns=concerns)])
    assert [o.status for o in service.run_once()] == ["concerns"]
    push_branch(gl, "feature/calc", new_files, tmp_path)
    gl.refresh_mr(mr)
    gl.set_pipeline(mr, "success")
    return mr, mr["discussions"][0]


def test_rereview_confirms_fixed_findings(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit("Fixed.", previous=[{"id": thread["id"], "status": "fixed",
                                                                    "note": "add() now adds."}])])
    (o,) = service.run_once()
    assert o.status == "approved"
    task = llm.requests[0]["messages"][1]["content"]
    assert "## Your previous review" in task and f"id `{thread['id']}` `calc.py:2`" in task
    assert "## Changes since your last review" in task and "+    return a + b" in task
    assert thread["notes"][-1]["body"].startswith("✅ Fixed in") and "add() now adds." in thread["notes"][-1]["body"]
    assert all(n["resolved"] for n in thread["notes"] if n["resolvable"])
    assert "**Earlier findings:** 1 fixed, 0 still open." in mr["notes"][-1]["body"]


def test_finding_marked_resolved_but_not_fixed_is_reopened(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": CALC + "\n# tweak\n"})
    for n in thread["notes"]:
        n["resolved"] = True                       # the developer resolved it without fixing it
    service, *_ = reviewer(build, [submit(previous=[{"id": thread["id"], "status": "not_fixed",
                                                     "note": "add() still subtracts."}])])
    (o,) = service.run_once()
    assert o.status == "concerns" and mr["approved_by"] == []
    assert thread["notes"][-1]["body"].startswith("⚠️ Still present in")
    assert not thread["notes"][0]["resolved"]      # explicitly reopened, not just left with an open reply
    assert "1 still open" in mr["notes"][-1]["body"]


def test_earlier_findings_must_be_reported_on(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit("All good.")] * 3)
    (o,) = service.run_once()
    assert f"You haven't reported on these earlier findings: `{thread['id']}`" in tool_outputs(llm)[0]
    assert o.status == "concerns" and mr["approved_by"] == []      # unchecked findings block approval
    assert "1 not re-checked" in mr["notes"][-1]["body"]


def test_summary_only_concerns_carry_forward_until_fixed(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED},
                                        concerns=["The description doesn't mention mul()."])
    service, *_, llm = reviewer(build, [submit(previous=[
        {"id": thread["id"], "status": "fixed"}, {"id": "s1", "status": "not_fixed"}])])
    (o,) = service.run_once()
    assert "id `s1`: The description doesn't mention mul()." in llm.requests[0]["messages"][1]["content"]
    assert o.status == "concerns"
    assert "Still open from the previous review: The description doesn't mention mul()." in mr["notes"][-1]["body"]

    # The next review sees it once, without the prefix piling up.
    push_branch(gl, "feature/calc", {"README.md": "mul() multiplies.\n"}, tmp_path)
    gl.refresh_mr(mr)
    gl.set_pipeline(mr, "success")
    service, *_, llm = reviewer(build, [submit(previous=[{"id": "s1", "status": "fixed"}])])
    (o,) = service.run_once()
    task = llm.requests[0]["messages"][1]["content"]
    assert "id `s1`: The description doesn't mention mul()." in task and "previous review: The" not in task
    assert o.status == "approved"
