"""A stacked merge request whose pipeline fails first gets the newer commits of the branch below (!14 and !15)."""

from __future__ import annotations

import json

import pytest

from gitlab_agent.followup.source import FollowUpSource
from gitlab_agent.git_ops import GitIdentity, GitWorkspace

from .fakes import git
from .test_grouping import bare, green
from .test_stack_dependents import BASE_BRANCH, CLI, MAP, MAP_WORK, TOP_BRANCH, after, base_mr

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


# ----------------------------------------------------------------------------- conflicts
BELOW = "import cli, os\n"
BOTH = ("write_file", {"path": "map.py", "content": "import cli, os, sys\n"})
DONE = ("merge_done", {"summary": "`map.py`: one side imports os, the other sys; it imports both."})
CLASH = ("report_contradiction", {"this_branch": "The issue says `make it red`.", "branch_below": "Its issue says `make it blue`.",
                                  "question": "Should it be red or blue?"})


@pytest.fixture
def clash(gitlab, stack, tmp_path):
    """Both branches change the import line of map.py."""
    _, top, commit = stack
    commit("map.py", BELOW)
    gitlab.set_pipeline(top, "failed", jobs=FAILED)
    return top


def verify(tmp_path, *commands):
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True, exist_ok=True)
    (layer / "config.yaml").write_text("verify:\n" + "".join(f"  - {json.dumps(c)}\n" for c in commands))


def said(llm):
    return [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]


def test_the_developer_combines_both_sides(build, gitlab, clash, tmp_path):
    verify(tmp_path, "grep -q sys map.py")
    (o,), llm = run(build, [[DONE], [("write_file", {"path": "map.py", "content": BELOW})], [DONE], [DONE], [BOTH], [DONE]])
    task = llm.requests[0]["messages"][1]["content"]
    assert "<<<<<<< HEAD" in task and "|||||||" in task and CLI[1] in task and MAP[1] in task and "demo is broken" in task
    first, _, second, third, _ = said(llm)
    assert "still conflict markers" in first
    assert "aren't in the result" in second and "`import cli`" in second          # a side was dropped: asked once
    assert "checks fail" in third
    assert o.status == "updated" and show(gitlab, "map.py") == BOTH[1]["content"].strip()
    assert len(git("log", "-1", "--format=%P", TOP_BRANCH, cwd=bare(gitlab)).split()) == 2     # a real merge commit
    note = clash["notes"][-1]["body"]
    assert "resolved the conflicts in `map.py`" in note and "checks pass" in note and "imports both" in note


def test_contradicting_instructions_go_to_a_person_who_can_answer(build, gitlab, clash):
    (o,), llm = run(build, [[CLASH]])
    note = clash["notes"][-1]["body"]
    assert o.status == "gave_up" and "conflicting instructions" in note and "make it red" in note and "make it blue" in note
    assert "red or blue?" in note and show(gitlab, "map.py") == "import cli"
    assert run(build)[0] == []                                              # waits for the answer
    clash["notes"].append(gitlab.note(gitlab.alice, "Blue please."))
    (o,), llm = run(build, [[BOTH], [DONE], [DONE]])
    assert "Blue please." in llm.requests[0]["messages"][1]["content"] and o.status == "updated"


def test_a_gateway_failure_is_retried_not_reported_as_unresolvable(build, gitlab, clash):
    notes = len(clash["notes"])
    (o,), _ = run(build, [RuntimeError("Error code: 429 - too many requests")])
    assert o.status == "retry" and show(gitlab, "map.py") == "import cli"
    assert not any("Needs a person" in n["body"] for n in clash["notes"][notes:])


def test_without_a_working_result_nothing_is_merged(build, gitlab, clash, tmp_path):
    verify(tmp_path, "grep -q fixed map.py")
    tries = ["I can't."] * 3                                                # the session ends without a result
    (o,), llm = run(build, tries + ROUND)
    assert o.status == "fixed" and show(gitlab, "map.py") == "import cli  # fixed"
    assert len(git("log", "-1", "--format=%P", TOP_BRANCH, cwd=bare(gitlab)).split()) == 1
    note = clash["notes"][-1]["body"]
    assert "Needs a person" in note and "didn't get a working result" in note


def test_half_a_merge_is_never_saved_as_work(tmp_path):
    git("init", "-q", "-b", "agent/top", str(tmp_path / "r"), cwd=tmp_path)
    r = tmp_path / "r"
    who = ("-c", "user.name=x", "-c", "user.email=x@x")

    def put(text):
        (r / "a").write_text(text)
        git("add", "-A", cwd=r)
        git(*who, "commit", "-qm", text, cwd=r)
    put("base\n")
    git("checkout", "-qb", "agent/low", cwd=r)
    put("low\n")
    git("update-ref", "refs/agent/target", "HEAD", cwd=r)
    git("checkout", "-q", "agent/top", cwd=r)
    put("top\n")
    gw = GitWorkspace(r, branch_prefix="agent/", identity=GitIdentity("x", "x@x"), credentials=None, helper_dir=tmp_path / "bin")
    gw.branch, gw.base_sha = "agent/top", gw.git("rev-parse", "HEAD")
    assert gw.merge_target("agent/low") == ["a"] and gw.merging()
    (r / "new").write_text("x")
    gw.abort_merge()
    assert not gw.merging() and (r / "a").read_text() == "top\n" and not (r / "new").exists()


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
