"""Points that ask for no change ("the tests need cargo, which is standard") don't hold up a merge request."""

from __future__ import annotations

import pytest

from .test_decisions import ON, answers, questions_of
from .test_review import gl, push_branch, reviewer  # noqa: F401  (gl is a fixture)
from .test_review_complete import CALC, FIXED, calc_mr, comment, submit

NOTE = "The tests depend on `cargo` being installed, which is standard for integration tests but worth noting."
REAL = "No tests cover `mul()`."
FINE = {"safe_to_approve": 0.95}


def judge(req):
    """A decision model that knows NOTE asks for nothing."""
    return answers(**FINE, **{q["name"]: 0.02 if NOTE[:40] in q["instructions"] else 0.98
                              for q in questions_of(req) if q["name"].startswith("point_")})(req)


def test_a_note_that_asks_for_nothing_is_left_out(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit(concerns=[NOTE])] * 2, **ON)
    llm.decide = judge
    (o,) = service.run_once()
    assert o.status == "approved" and o.review["left_out"] == [NOTE]
    assert "cargo" not in mr["notes"][-1]["body"]


def test_real_points_next_to_it_stay(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    minor = comment(6, NOTE, severity="minor")
    service, *_, llm = reviewer(build, [submit(comments=[minor, comment(2, "add() subtracts.")], concerns=[REAL, NOTE])] * 2, **ON)
    llm.decide = judge
    (o,) = service.run_once()
    body = mr["notes"][-1]["body"]
    assert o.status == "concerns" and "2 items to look at" in body and REAL in body and "cargo" not in body
    assert len(mr["discussions"]) == 1


def test_serious_comments_are_never_left_out(build, gl, tmp_path):
    calc_mr(gl, tmp_path)
    service, *_, llm = reviewer(build, [submit(comments=[comment(2, NOTE, severity="blocker")])] * 2, **ON)
    llm.decide = judge
    (o,) = service.run_once()
    assert o.status == "concerns" and not o.review["left_out"]


@pytest.mark.parametrize("why", ["unsure", "unavailable", "turned off"])
def test_without_a_clear_answer_the_point_stays(build, gl, tmp_path, why):
    mr = calc_mr(gl, tmp_path)
    extra = {"decisions__needs_change": {"enabled": False}} if why == "turned off" else {}
    service, *_, llm = reviewer(build, [submit(concerns=[NOTE])] * 2, decisions__fallback="none", **extra, **ON)
    llm.decide = {"unsure": answers(**FINE, **{"*": 0.3}), "unavailable": lambda req: (500, {"error": "down"}),
                  "turned off": judge}[why]
    (o,) = service.run_once()
    assert o.status == "concerns" and NOTE in mr["notes"][-1]["body"]


def test_an_old_note_is_not_carried_over_as_still_open(build, gl, tmp_path):
    mr = calc_mr(gl, tmp_path)
    service, *_ = reviewer(build, [submit(concerns=[NOTE])] * 2)                   # an older review, without this check
    service.run_once()
    assert NOTE in mr["notes"][-1]["body"]
    push_branch(gl, "feature/calc", {"calc.py": FIXED}, tmp_path)
    gl.refresh_mr(mr)
    gl.set_pipeline(mr, "success")
    again = submit(previous=[{"id": "s1", "status": "not_fixed", "note": "Tests still need cargo."}])
    service, *_, llm = reviewer(build, [again] * 2, **ON)
    llm.decide = judge
    (o,) = service.run_once()
    body = mr["notes"][-1]["body"]
    assert o.status == "approved" and "cargo" not in body and "still open" not in body


def test_praise_never_becomes_a_thread(build, gl, tmp_path):
    """!16: "The code correctly implements the requirements" was posted as a minor comment and held up the approval."""
    praise = "The code correctly implements the requirements. Tests cover all these scenarios."
    mr = calc_mr(gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit(comments=[comment(2, praise, severity="minor")])] * 2, **ON)
    llm.decide = lambda req: answers(**FINE, **{q["name"]: 0.02 for q in questions_of(req) if q["name"].startswith("point_")})(req)
    (o,) = service.run_once()
    assert o.status == "approved" and not mr["discussions"]
    system = llm.requests[0]["messages"][0]["content"]
    assert "never use one to say that the code is correct" in system and "never use one" in system
