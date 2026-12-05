"""Unfinished work is pushed to a WIP branch when a run fails, and picked up again (after checking the remote)."""

from __future__ import annotations

import json
from pathlib import Path

from gitlab_agent.app import build_app
from gitlab_agent.git_ops import GitWorkspace

from .fakes import git
from .test_followup import BRANCH as MR_BRANCH, agent_mr, head
from .test_review import push_branch

ISSUE_BRANCH = "agent/1-add-a-greet-function"
WIP = "agent/wip/issue-1"
GREET = "def greet(name):\n    return f'hi {name}'\n"
WRITE = ("write_file", {"path": "greet.py", "content": GREET})
FINISH = ("finish", {"summary": "Added greet().", "commit_message": "feat: greet (#1)"})


def bare(gitlab) -> Path:
    return Path(gitlab.projects[1]["http_url_to_repo"])


def branches(gitlab) -> list[str]:
    return git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare(gitlab)).split()


def task_text(llm) -> str:
    return llm.requests[0]["messages"][1]["content"]


def fail_once(build, gitlab, **overrides):
    """First attempt: writes greet.py, then stops answering with tools and runs out of budget."""
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    service, *_ = build([[WRITE]], runner__max_iterations=2, **overrides)
    (o,) = service.run_once()
    assert o.status == "failed", o.detail
    return o


def retry(build, gitlab, script, **overrides):
    gitlab.issues[(1, 1)]["labels"] = []           # a person (or auto-retry) releases it
    service, _, _, cfg, llm = build(script, **overrides)
    (o,) = service.run_once()
    return o, llm, cfg


def test_failed_run_pushes_its_work_to_a_wip_branch_and_the_next_attempt_continues(build, gitlab, tmp_path):
    fail_once(build, gitlab)
    assert WIP in branches(gitlab) and ISSUE_BRANCH not in branches(gitlab)   # no MR branch for unverified work
    assert git("show", f"{WIP}:greet.py", cwd=bare(gitlab)) == GREET.strip()
    assert "Progress-Base:" in git("log", "-1", "--format=%B", WIP, cwd=bare(gitlab))
    comment = gitlab.comments(1, 1)[-1]
    assert f"saved my unfinished changes (1 file) to the branch `{WIP}`" in comment
    assert gitlab.mrs == []
    assert (tmp_path / "state" / "progress" / "group_demo_1.patch").exists()

    o, llm, _ = retry(build, gitlab, [[("read_file", {"path": "greet.py"})], [FINISH]])
    assert o.status == "mr_opened", o.detail
    task = task_text(llm)
    assert "Unfinished work from the previous attempt" in task and "`greet.py`" in task
    assert "def greet" in llm.requests[1]["messages"][-1]["content"]        # the file was back in the workspace
    assert "def greet" in git("show", f"{ISSUE_BRANCH}:greet.py", cwd=bare(gitlab))
    assert "WIP" not in git("log", "--format=%s", ISSUE_BRANCH, cwd=bare(gitlab))   # applied, not merged in
    assert WIP not in branches(gitlab)                                        # cleaned up after submitting
    assert not (tmp_path / "state" / "progress" / "group_demo_1.patch").exists()


def test_next_attempt_is_told_what_changed_on_the_remote(build, gitlab, tmp_path):
    fail_once(build, gitlab)
    push_branch(gitlab, "main", {"README.md": "# demo\nupdated by a person\n"}, tmp_path)
    o, llm, _ = retry(build, gitlab, [[FINISH]])
    assert o.status == "mr_opened", o.detail
    task = task_text(llm)
    assert "The branch changed on the remote since then" in task and "Alice: change main" in task
    assert "updated by a person" in git("show", f"{ISSUE_BRANCH}:README.md", cwd=bare(gitlab))


def test_work_that_no_longer_applies_is_reported_not_forced(build, gitlab, tmp_path):
    fail_once(build, gitlab)
    push_branch(gitlab, "main", {"greet.py": "def greet(name):\n    return 'hello'\n"}, tmp_path)   # conflicts
    o, llm, _ = retry(build, gitlab, [[WRITE], [FINISH]])
    assert o.status == "mr_opened", o.detail
    assert "no longer apply to the current code" in task_text(llm)


def test_existing_issue_branch_without_a_merge_request_is_continued(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    push_branch(gitlab, ISSUE_BRANCH, {"greet.py": GREET, "notes.md": "started by a person\n"}, tmp_path)
    before = git("rev-parse", ISSUE_BRANCH, cwd=bare(gitlab))
    service, _, _, _, llm = build([[("write_file", {"path": "test_greet.py", "content": "import greet\n"})],
                                   [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "This issue's branch already exists" in task_text(llm) and "Alice: change" in task_text(llm)
    after = git("rev-parse", ISSUE_BRANCH, cwd=bare(gitlab))
    assert git("merge-base", "--is-ancestor", before, after, cwd=bare(gitlab)) == ""   # fast-forward, kept
    assert "started by a person" in git("show", f"{ISSUE_BRANCH}:notes.md", cwd=bare(gitlab))
    assert "notes.md" in gitlab.mrs[-1]["description"]                                  # stat is vs main


def test_branch_of_a_closed_merge_request_is_not_built_on(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    push_branch(gitlab, ISSUE_BRANCH, {"rejected.py": "x = 1\n"}, tmp_path)
    closed = gitlab.create_mr(1, 1, {"source_branch": ISSUE_BRANCH, "target_branch": "main", "title": "old"},
                              gitlab.user)
    closed["state"] = "closed"
    service, _, _, _, llm = build([[WRITE], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "already exists" not in task_text(llm)
    assert "rejected.py" not in git("ls-tree", "--name-only", ISSUE_BRANCH, cwd=bare(gitlab))


def test_work_is_kept_locally_when_it_cannot_be_pushed(build, gitlab, tmp_path, monkeypatch):
    def refuse(self, *a, **k):
        from gitlab_agent.git_ops import GitError
        raise GitError("git push failed (128): could not connect")
    monkeypatch.setattr(GitWorkspace, "push_progress", refuse)
    fail_once(build, gitlab)
    assert WIP not in branches(gitlab)
    assert "kept them on the agent's disk" in gitlab.comments(1, 1)[-1]
    monkeypatch.undo()
    o, llm, _ = retry(build, gitlab, [[FINISH]])
    assert o.status == "mr_opened", o.detail
    assert "a copy the agent kept locally" in task_text(llm)
    assert "def greet" in git("show", f"{ISSUE_BRANCH}:greet.py", cwd=bare(gitlab))


def test_nothing_is_saved_when_disabled(build, gitlab):
    fail_once(build, gitlab, runner__save_progress_on_failure=False)
    assert WIP not in branches(gitlab) and "💾" not in gitlab.comments(1, 1)[-1]


def test_nothing_is_saved_in_a_dry_run(build, gitlab):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    service, worker, forge, cfg, llm = build([[WRITE]], runner__max_iterations=2)
    o = worker.process(forge.get_issue(1, 1), dry_run=True)
    assert o.status == "failed"
    assert branches(gitlab) == ["main"] and worker.state.workspaces() == {}


def test_merge_request_failure_after_the_push_resumes_the_pushed_branch(build, gitlab, monkeypatch):
    from gitlab_agent.forge.gitlab import GitLabForge
    real = GitLabForge.create_change_request
    calls = {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("GitLab returned 502")
        return real(self, *a, **k)
    monkeypatch.setattr(GitLabForge, "create_change_request", flaky)
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    service, *_ = build([[WRITE], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "failed" and ISSUE_BRANCH in branches(gitlab)
    assert WIP not in branches(gitlab)          # everything was already pushed: nothing extra to save
    o, llm, _ = retry(build, gitlab, [[FINISH]])
    assert o.status == "mr_opened", o.detail
    assert "This issue's branch already exists" in task_text(llm)
    assert "Unfinished work" not in task_text(llm)


def test_restart_after_a_crash_saves_the_abandoned_workspace(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).", labels=["agent::in-progress"])
    service, worker, forge, cfg, llm = build([])
    ws = tmp_path / "ws" / "crashed"
    git("clone", "-q", str(bare(gitlab)), str(ws), cwd=tmp_path)
    base = git("rev-parse", "HEAD", cwd=ws)
    (ws / "greet.py").write_text(GREET)
    worker.state.register_workspace("issue:group/demo#1", kind="issue", project_id=1, iid=1, path=str(ws),
                                    base=base, url=str(bare(gitlab)), wip=WIP, progress_key="group/demo#1")
    worker.state.mark_inflight(gitlab_issue := forge.get_issue(1, 1))
    service.source.recover()
    assert git("show", f"{WIP}:greet.py", cwd=bare(gitlab)) == GREET.strip()
    assert any("restarted in the middle of this work" in c and WIP in c for c in gitlab.comments(1, 1))
    assert not ws.exists() and worker.state.workspaces() == {}
    assert gitlab_issue.ref == "group/demo#1"


# ----------------------------------------------------------------------------- follow-ups
def test_follow_up_error_saves_work_beside_the_merge_request_and_next_round_resumes(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    before = head(gitlab)
    service, *_ = build([[("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})]],
                        runner__max_iterations=2, followup__one_error_at_a_time=False)
    (o,) = service.run_once()
    assert o.status in ("retry", "failed"), o.detail
    assert head(gitlab) == before                                    # nothing unverified on the MR itself
    assert "a + b" in git("show", "agent/wip/mr-1:calc.py", cwd=bare(gitlab))

    def finish(req):
        return [("finish", {"summary": "Fixed add().", "commit_message": "fix: add", "pipeline_assessment": "fixed"})]
    service2, _, _, _, llm = build([finish], followup__one_error_at_a_time=False)
    (o2,) = service2.run_once()
    assert o2.status == "fixed", o2.detail
    assert "Unfinished work from the previous attempt" in llm.requests[0]["messages"][1]["content"]
    assert "a + b" in git("show", f"{MR_BRANCH}:calc.py", cwd=bare(gitlab))
    assert "agent/wip/mr-1" not in branches(gitlab)
    assert mr["iid"] == 1


def test_push_replays_onto_commits_someone_pushed_meanwhile(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)

    def human_pushes_then_finish(req):
        push_branch(gitlab, MR_BRANCH, {"other.py": "x = 1\n"}, tmp_path)
        return [("finish", {"summary": "fixed", "commit_message": "fix", "pipeline_assessment": "fixed"})]
    service, *_ = build([[("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
                         human_pushes_then_finish], followup__one_error_at_a_time=False)
    (o,) = service.run_once()
    assert o.status == "fixed", o.detail
    files = git("ls-tree", "--name-only", MR_BRANCH, cwd=bare(gitlab)).split()
    assert "other.py" in files and "a + b" in git("show", f"{MR_BRANCH}:calc.py", cwd=bare(gitlab))
    assert "change agent/1-fix-add" in git("log", "--format=%s", MR_BRANCH, cwd=bare(gitlab))   # theirs kept
    assert "The branch changed while I was working" in mr["notes"][-1]["body"]


def test_error_mid_task_saves_the_uncommitted_work(build, gitlab, monkeypatch):
    from gitlab_agent.worker import IssueWorker

    def broken(self, *a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(IssueWorker, "_commit", broken)
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    service, *_ = build([[WRITE], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "failed"
    assert git("show", f"{WIP}:greet.py", cwd=bare(gitlab)) == GREET.strip()
    comment = gitlab.comments(1, 1)[-1]
    assert "I hit an error" in comment and f"`{WIP}`" in comment


def test_continued_branch_keeps_commits_pushed_during_the_run(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    push_branch(gitlab, ISSUE_BRANCH, {"greet.py": GREET}, tmp_path)

    def person_pushes_then_finish(req):
        push_branch(gitlab, ISSUE_BRANCH, {"docs.md": "pushed during the run\n"}, tmp_path)
        return [FINISH]
    service, *_ = build([[("write_file", {"path": "test_greet.py", "content": "import greet\n"})],
                         person_pushes_then_finish])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    files = git("ls-tree", "--name-only", ISSUE_BRANCH, cwd=bare(gitlab)).split()
    assert {"docs.md", "test_greet.py", "greet.py"} <= set(files)
