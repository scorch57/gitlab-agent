"""A stacked merge request whose pipeline fails first gets the newer commits of the branch below (!14 and !15)."""

from __future__ import annotations

import pytest

from gitlab_agent.followup.source import FollowUpSource

from .fakes import git
from .test_grouping import bare, green
from .test_stack_dependents import BASE_BRANCH, MAP, MAP_WORK, TOP_BRANCH, after, base_mr

LOG = "$ check\ncli.py:1: error: demo is broken\nERROR: Job failed: exit code 1\n"
FAILED = [{"name": "check", "stage": "test", "failure_reason": "script_failure", "log": LOG}]
ROUND = [[("write_file", {"path": "map.py", "content": "import cli  # fixed\n"})],
         [("finish", {"summary": "Fixed it.", "commit_message": "fix: map", "pipeline_assessment": "fixed",
                      "pipeline_explanation": "map was wrong"})]]


@pytest.fixture
def stack(build, gitlab, tmp_path):
    """(base MR, MR on top of it, commit(path, text) on the base branch)."""
    base = base_mr(build, gitlab)
    green(gitlab, base)
    gitlab.add_issue(1, 2, MAP[0], after(1))
    service, *_ = build(MAP_WORK)
    service.run_once()
    top = gitlab.mrs[-1]
    gitlab.refresh_mr(top)

    def commit(path, text):
        work = tmp_path / f"w{len(list(tmp_path.iterdir()))}"
        git("clone", "-q", "-b", BASE_BRANCH, str(bare(gitlab)), str(work), cwd=tmp_path)
        (work / path).write_text(text)
        git("add", "-A", cwd=work)
        git("-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qm", f"fix: {path}", cwd=work)
        git("push", "-q", "origin", BASE_BRANCH, cwd=work)
        green(gitlab, base)
    return base, top, commit


def show(gitlab, path, branch=TOP_BRANCH):
    return git("show", f"{branch}:{path}", cwd=bare(gitlab))


def run(build, script=(), **cfg):
    service, *_, llm = build(list(script), **cfg)
    return service.run_once(), llm


def test_newer_commits_below_are_merged_before_anything_is_fixed(build, gitlab, stack):
    _, top, commit = stack
    commit("cli.py", "def demo(): return 1\n")
    before = top["sha"]
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    (o,), llm = run(build)
    assert o.status == "updated" and not llm.requests                      # no model needed
    assert "return 1" in show(gitlab, "cli.py") and "import cli" in show(gitlab, "map.py")
    assert git("log", "--merges", "--format=%s", f"{before}..{TOP_BRANCH}", cwd=bare(gitlab)).startswith("Merge branch")
    note = top["notes"][-1]["body"]
    assert "updated from group/demo!1" in note and "fix: cli.py" in note and "action=updated" in note
    # Still failing with everything from below: now it is this merge request's own error.
    gitlab.refresh_mr(top)
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    (o,), llm = run(build, ROUND)
    assert o.status == "fixed" and llm.requests


def test_open_feedback_waits_for_the_next_round_and_is_not_lost(build, gitlab, stack):
    _, top, commit = stack
    commit("cli.py", "def demo(): return 1\n")
    top["notes"].append(gitlab.note(gitlab.alice, "Please add a docstring."))
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    run(build)
    gitlab.refresh_mr(top)
    green(gitlab, top)
    (o,), llm = run(build, ROUND)
    assert "Please add a docstring." in llm.requests[0]["messages"][1]["content"]


def test_a_passing_pipeline_is_left_alone(build, gitlab, stack):
    _, top, commit = stack
    commit("cli.py", "def demo(): return 1\n")
    green(gitlab, top)
    out, llm = run(build)
    assert out == [] and not llm.requests and "return 1" not in show(gitlab, "cli.py")


@pytest.mark.parametrize("why", ["nothing new", "base failed", "turned off"])
def test_otherwise_the_failure_is_fixed_here(build, gitlab, stack, why):
    base, top, commit = stack
    if why != "nothing new":
        commit("cli.py", "def demo(): return 1\n")
    if why == "base failed":
        gitlab.set_pipeline(base, "failed", jobs=FAILED)
        base["labels"] = ["agent::human_override"]                         # nobody but a person works on it
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    out, _ = run(build, ROUND, **({"followup__update_from_base": False} if why == "turned off" else {}))
    assert [o.status for o in out] == ["fixed"] and "return 1" not in show(gitlab, "cli.py")
    assert "# fixed" in show(gitlab, "map.py")


def test_a_conflict_changes_nothing_and_is_reported(build, gitlab, stack):
    _, top, commit = stack
    commit("map.py", "something else\n")
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    (o,), llm = run(build, ROUND)
    task = llm.requests[0]["messages"][1]["content"]
    assert o.status == "fixed" and "don't merge cleanly" in task and "`map.py`" in task
    assert "<<<<" not in show(gitlab, "map.py") and "# fixed" in show(gitlab, "map.py")
    assert "Needs a person" in top["notes"][-1]["body"]


def test_an_update_does_not_use_up_an_attempt(build, gitlab, stack):
    _, top, commit = stack
    commit("cli.py", "def demo(): return 1\n")
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    run(build)
    gitlab.refresh_mr(top)
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    _, _, forge, cfg, _ = build([])
    mr = forge.get_merge_request(1, top["iid"])
    fu, _ = FollowUpSource(cfg, forge, None).analyze(mr, forge.list_mr_discussions(mr))
    assert fu.failed_streak == 1                                           # two commits failed, one was only the update
