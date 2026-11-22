"""`agent::human_override`: a human takes over, and the agents leave the merge request (or issue) alone."""

from __future__ import annotations

from .fakes import git
from .test_followup import FAIL_LOG, agent_mr, fix_and_finish, head
from .test_grouping import G14, G15, choose, do_issue, first_mr
from .test_review import gl, open_mr, reviewer  # noqa: F401  (gl is a fixture)

OVERRIDE = "agent::human_override"


def failing_mr(gitlab, tmp_path):
    return agent_mr(gitlab, tmp_path, jobs=[{"name": "test", "stage": "test", "failure_reason": "script_failure",
                                             "log": FAIL_LOG}])


def set_label_during_run(monkeypatch, runner, labels: list[str]):
    """Add the override label while the model is working (right after its loop ends)."""
    original = runner.run_loop

    def run_loop(*args, **kwargs):
        result = original(*args, **kwargs)
        labels.append(OVERRIDE)
        return result
    monkeypatch.setattr(runner, "run_loop", run_loop)


# ----------------------------------------------------------------------------- developer
def test_labelled_merge_request_gets_no_follow_up_until_the_label_is_removed(build, gitlab, tmp_path):
    mr = failing_mr(gitlab, tmp_path)
    mr["labels"].append(OVERRIDE)
    before = head(gitlab)
    service, *_, llm = build(fix_and_finish())
    assert service.run_once() == [] and llm.requests == []
    assert head(gitlab) == before
    (ack,) = [n["body"] for n in mr["notes"] if "a human has taken over" in n["body"]]
    assert "Remove the label to hand it back" in ack and "action=override" in ack
    service.run_once()
    assert len([n for n in mr["notes"] if "a human has taken over" in n["body"]]) == 1   # said once

    mr["labels"].remove(OVERRIDE)                       # handed back
    (outcome,) = service.run_once()
    assert outcome.status == "fixed" and head(gitlab) != before


def test_labelled_draft_is_not_marked_ready(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    mr["labels"].append(OVERRIDE)
    service, *_ = build([])
    service.run_once()
    assert mr["draft"] and not [n for n in mr["notes"] if "Ready for review" in n["body"]]


def test_labelled_merge_request_is_not_a_grouping_candidate(build, gitlab):
    mr = first_mr(build, gitlab)
    mr["labels"].append(OVERRIDE)
    gitlab.add_issue(1, 2, *G15)
    service, *_, llm = build(do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 2
    assert not any("choose_branch" in str(r.get("tools")) for r in llm.requests)


def test_labelled_issue_is_not_picked_up(build, gitlab):
    gitlab.add_issue(1, 1, *G14, labels=[OVERRIDE])
    service, *_, llm = build([])
    assert service.run_once() == [] and llm.requests == []


def test_label_set_during_a_follow_up_round_stops_it_before_anything_is_written(build, gitlab, tmp_path,
                                                                                 monkeypatch):
    mr = failing_mr(gitlab, tmp_path)
    thread = gitlab.add_thread(mr, gitlab.alice, "Please also fix mul().")
    before, notes = head(gitlab), len(mr["notes"])
    service, worker, *_ = build(fix_and_finish())
    set_label_during_run(monkeypatch, worker.runner, mr["labels"])
    (outcome,) = service.run_once()
    assert outcome.status == "stopped"
    assert head(gitlab) == before and len(mr["notes"]) == notes and len(thread["notes"]) == 1


def test_label_set_on_the_issue_during_a_run_stops_it(build, gitlab, monkeypatch):
    gitlab.add_issue(1, 1, *G14)
    service, worker, *_ = build(do_issue("dh/modp14.py", "x = 1\n", "Added group 14."))
    set_label_during_run(monkeypatch, worker.runner, gitlab.issues[(1, 1)]["labels"])
    (o,) = service.run_once()
    assert o.status == "stopped" and gitlab.mrs == []
    labels = gitlab.issues[(1, 1)]["labels"]
    assert OVERRIDE in labels and "agent::in-progress" not in labels and "agent::review" not in labels
    assert "Stopped:" in gitlab.comments(1, 1)[-1]
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert branches.split() == ["main"]                 # nothing pushed


def test_label_set_on_the_merge_request_while_adding_an_issue_stops_it(build, gitlab, monkeypatch):
    mr = first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    before = mr["sha"]
    service, worker, *_ = build([choose(1)] + do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    set_label_during_run(monkeypatch, worker.runner, mr["labels"])
    (o,) = service.run_once()
    assert o.status == "stopped" and "Closes group/demo#2" not in mr["description"]
    gitlab.refresh_mr(mr)
    assert mr["sha"] == before


# ----------------------------------------------------------------------------- reviewer
def test_reviewer_skips_labelled_merge_requests(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": "def greet():\n    return 1\n"})
    mr["labels"].append(OVERRIDE)
    service, *_, llm = reviewer(build, [[("submit_review", {"summary": "ok"})]])
    assert service.run_once() == [] and llm.requests == []


def test_label_set_during_a_review_stops_it_and_it_resumes_later(build, gl, tmp_path, monkeypatch):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": "def greet():\n    return 1\n"})
    script = [[("submit_review", {"summary": "ok"})]]
    service, worker, *_ = reviewer(build, script)
    set_label_during_run(monkeypatch, worker.runner, mr["labels"])
    (o,) = service.run_once()
    assert o.status == "stopped" and mr["notes"] == [] and mr["approved_by"] == []

    mr["labels"].remove(OVERRIDE)
    service, *_ = reviewer(build, script)
    (o,) = service.run_once()                           # the commit wasn't marked as reviewed
    assert o.status == "approved"
