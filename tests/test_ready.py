"""The developer takes its draft MRs out of draft once the pipeline passes, and answers the reviewer agent."""

from __future__ import annotations

import pytest

from gitlab_agent.forge.gitlab import strip_draft_prefix

from .test_followup import agent_mr, fix_and_finish
from .test_review import REVIEWER_TOKEN, gl  # noqa: F401  (fixture: adds the reviewer identity)
from .test_review import reviewer


def green_draft(gitlab, tmp_path) -> dict:
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    assert mr["draft"]
    return mr


def ready_notes(mr) -> list[str]:
    return [n["body"] for n in mr["notes"] if "Ready for review" in n["body"]]


@pytest.mark.parametrize("title,expected", [
    ("Draft: Make add() add (#1)", "Make add() add (#1)"),
    ("[Draft] Fix", "Fix"), ("(Draft) Fix", "Fix"), ("draft - Fix", "Fix"),
    ("Draft: WIP: Fix", "Fix"), ("Drafting guide", "Drafting guide"), ("Draft:", "Draft:"),
])
def test_strip_draft_prefix(title, expected):
    assert strip_draft_prefix(title) == expected


def test_green_draft_is_marked_ready_once(build, gitlab, tmp_path):
    mr = green_draft(gitlab, tmp_path)
    service, *_, llm = build([])
    assert service.run_once() == []                   # no agent round needed
    assert not mr["draft"] and mr["title"] == "Make add() add (#1)"
    (note,) = ready_notes(mr)
    assert f"passed for {mr['sha'][:8]}" in note and "action=ready" in note
    assert llm.requests == []

    mr["title"] = "Draft: Make add() add (#1)"         # a human puts it back into draft
    mr["draft"] = True
    service.run_once()
    assert mr["draft"] and len(ready_notes(mr)) == 1  # not overridden for the same commit


@pytest.mark.parametrize("status", ["running", "pending", "canceled"])
def test_draft_without_a_passing_pipeline_stays_draft(build, gitlab, tmp_path, status):
    mr = agent_mr(gitlab, tmp_path, pipeline=status, jobs=[])
    service, *_ = build([])
    service.run_once()
    assert mr["draft"] and not ready_notes(mr)


def test_pipeline_for_an_older_commit_does_not_count(build, gitlab, tmp_path):
    mr = green_draft(gitlab, tmp_path)
    mr["head_pipeline"]["sha"] = "0" * 40
    service, *_ = build([])
    service.run_once()
    assert mr["draft"]


def test_draft_stays_draft_when_the_agent_asked_for_help_on_this_commit(build, gitlab, tmp_path):
    mr = green_draft(gitlab, tmp_path)
    mr["notes"].append(gitlab.note(gitlab.user, "### 🤖 Follow-up: I need help\n\n"
                                   f"<!-- gitlab-agent-followup action=gave_up sha={mr['sha']} -->"))
    service, *_ = build([])
    service.run_once()
    assert mr["draft"]


def test_marking_ready_can_be_turned_off(build, gitlab, tmp_path):
    mr = green_draft(gitlab, tmp_path)
    service, *_ = build([], followup__mark_ready_when_pipeline_passes=False)
    service.run_once()
    assert mr["draft"]


def test_developer_and_reviewer_loop(build, gl, tmp_path):  # noqa: F811
    """Draft + green -> developer marks ready -> reviewer (skipping drafts) reviews and raises a thread ->
    developer fixes it and replies -> the new commit gets a fresh review once its pipeline passes."""
    mr = green_draft(gl, tmp_path)
    concerns = [[("submit_review", {"summary": "add() is wrong.", "comments": [
        {"path": "calc.py", "line": 2, "severity": "major", "body": "This subtracts; it should add."}]})]]

    rev_service, *_ = reviewer(build, concerns, review__skip_drafts=True)
    assert rev_service.run_once() == []               # still a draft: the reviewer waits

    dev_service, *_ = build(fix_and_finish())
    assert dev_service.run_once() == [] and not mr["draft"]

    (review,) = rev_service.run_once()
    assert review.status == "concerns"
    (thread,) = mr["discussions"]
    assert thread["notes"][0]["author"]["username"] == "review-bot"

    (followup,) = dev_service.run_once()              # the reviewer's thread is picked up
    assert followup.status == "fixed" and followup.pushed_sha
    assert thread["notes"][-1]["author"]["username"] == gl.user["username"]
    assert "Good catch, fixed." in thread["notes"][-1]["body"]
    assert not thread["notes"][0]["resolved"]          # the developer leaves resolving to the reviewer

    gl.refresh_mr(mr)
    assert mr["sha"] == followup.pushed_sha
    gl.set_pipeline(mr, "success")                    # CI passes on the fix
    rev2, *_, llm2 = reviewer(build, [[("submit_review", {"summary": "Looks right now.", "previous_findings": [
        {"id": thread["id"], "status": "fixed", "note": "add() now adds."}]})]], review__skip_drafts=True)
    (again,) = rev2.run_once()
    assert again.status in ("approved", "clean")
    assert "Your previous review" in llm2.requests[0]["messages"][1]["content"]     # it saw its earlier finding
    assert thread["notes"][-1]["body"].startswith("✅ Fixed in")
    assert dev_service.run_once() == []               # an approval needs no response
