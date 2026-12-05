"""Developer follow-up on its own merge requests: failed pipelines and review feedback."""

from __future__ import annotations

import re
from pathlib import Path

from .fakes import FakeGitLab, git
from .test_review import push_branch

BRANCH = "agent/1-fix-add"
BUGGY = "def add(a, b):\n    return a - b\n"
FAIL_LOG = ("$ python -m pytest\nE   assert add(2, 3) == 5\nE    +  where -1 = add(2, 3)\n"
            "FAILED test_calc.py::test_add\nERROR: Job failed: exit code 1\n")


def agent_mr(gl: FakeGitLab, tmp: Path, files: dict[str, str] | None = None, pipeline: str | None = "failed",
             jobs: list[dict] | None = None) -> dict:
    """An MR authored by the developer agent (the fake's default user), as if it had opened it earlier."""
    gl.add_issue(1, 1, "Make add() add", "add(2, 3) should be 5.", labels=["agent::review"])
    push_branch(gl, BRANCH, files or {"calc.py": BUGGY}, tmp)
    mr = gl.create_mr(1, 1, {"source_branch": BRANCH, "target_branch": "main", "title": "Draft: Make add() add (#1)",
                             "description": "Closes group/demo#1\n\n## Summary\n\nfixed add"}, gl.user)
    if pipeline:
        gl.set_pipeline(mr, pipeline, jobs=jobs if jobs is not None else [
            {"name": "test", "stage": "test", "status": "failed", "failure_reason": "script_failure", "log": FAIL_LOG}])
    return mr


def head(gl: FakeGitLab, branch: str = BRANCH) -> str:
    return git("rev-parse", f"refs/heads/{branch}", cwd=gl.projects[1]["http_url_to_repo"])


def discussion_ids(req: dict) -> list[str]:
    return re.findall(r"discussion_id: `([^`]+)`", req["messages"][1]["content"])


def fix_and_finish(addressed: bool = True):
    """Script: fix calc.py, then finish answering every thread found in the task message."""
    def finish(req):
        return [("finish", {
            "summary": "Fixed `add()` to add. @alice: the build failure was this bug.",
            "commit_message": "fix: add() returned a - b",
            "pipeline_assessment": "fixed", "pipeline_explanation": "add() subtracted",
            "thread_responses": [{"discussion_id": d, "reply": "Good catch, fixed.", "addressed": addressed,
                                  "where": ["calc.py:2"]}
                                 for d in discussion_ids(req)],
        })]
    return [[("read_file", {"path": "calc.py"})],
            [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
            finish]


# ----------------------------------------------------------------------------- the MR !1 scenario
def test_failed_pipeline_and_review_feedback_are_addressed(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    thread = gitlab.add_thread(mr, gitlab.alice, "add() subtracts here.",
                               position={"new_path": "calc.py", "new_line": 2})
    comment = gitlab.note(gitlab.alice, "The build job is failing.")
    mr["notes"].append(comment)
    mr["notes"].append(gitlab.note(gitlab.alice, "requested changes", system=True))
    before = mr["sha"]
    service, worker, forge, cfg, llm = build(fix_and_finish())

    (outcome,) = service.run_once()

    assert outcome.status == "fixed", outcome.detail
    # Fast-forward commit on the same branch with the fix.
    new = head(gitlab)
    assert new != before and outcome.pushed_sha == new
    bare = gitlab.projects[1]["http_url_to_repo"]
    assert git("merge-base", "--is-ancestor", before, new, cwd=bare) == ""
    assert "a + b" in git("show", f"{BRANCH}:calc.py", cwd=bare)
    assert "main" in git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare)
    assert "a - b" in git("show", "main:calc.py", cwd=bare) if "calc.py" in git("ls-tree", "--name-only", "main", cwd=bare) else True

    # The agent saw the job log, the thread (with its id) and the general comment; the system note was ignored.
    task = llm.requests[0]["messages"][1]["content"]
    assert "assert add(2, 3) == 5" in task and "script_failure" in task
    assert f"discussion_id: `{thread['id']}`" in task and "`calc.py:2`" in task
    assert "The build job is failing." in task and "requested changes" not in task
    assert "Make add() add" in task  # linked issue context
    assert "This is a follow-up round" in llm.requests[0]["messages"][0]["content"]

    # Thread answered with what changed and where, but left open for the reviewer to resolve.
    reply = thread["notes"][-1]
    assert reply["author"]["username"] == "agent-bot" and "Good catch, fixed." in reply["body"]
    assert f"✅ Addressed in `{outcome.pushed_sha[:8]}`" in reply["body"] and "**Where:** `calc.py:2`" in reply["body"]
    assert "Left open for the reviewer" in reply["body"]
    assert not thread["notes"][0]["resolved"]
    summary = mr["notes"][-1]["body"]
    assert "left them open for the reviewer" in summary
    assert "### 🤖 Follow-up" in summary and "@alice" in summary and "fixed in this push" in summary
    pid = mr["head_pipeline"]["id"]
    assert f"action=fixed pipeline={pid} sha={before} upto={comment['id']}" in summary

    # Next poll: new commit, no pipeline result yet, everything answered -> no new round.
    gitlab.refresh_mr(mr)
    calls = len(llm.requests)
    assert service.run_once() == []
    gitlab.set_pipeline(mr, "running", jobs=[])
    assert service.run_once() == []
    gitlab.set_pipeline(mr, "success", jobs=[])
    assert service.run_once() == []
    assert len(llm.requests) == calls


def test_new_human_comment_starts_another_round(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    mr["notes"].append(gitlab.note(gitlab.alice, "Please also add a docstring."))
    out_of_scope = [("finish", {"summary": "Will do in a follow-up; docstrings are out of scope here.",
                                "pipeline_assessment": "not_applicable"})]
    service, *_, llm = build([
        out_of_scope, out_of_scope,      # no file changes with feedback: pushed back once, then accepted
        [("finish", {"summary": "Answered again.", "pipeline_assessment": "not_applicable"})],
        [("finish", {"summary": "Answered again.", "pipeline_assessment": "not_applicable"})],
    ])
    assert [o.status for o in service.run_once()] == ["responded"]
    assert service.run_once() == []                       # nothing new
    mr["notes"].append(gitlab.note(gitlab.alice, "I'd really like it in this MR."))
    (outcome,) = service.run_once()
    assert outcome.status == "responded"
    assert "I'd really like it in this MR." in llm.requests[-1]["messages"][1]["content"]
    assert "Please also add a docstring." not in llm.requests[-1]["messages"][1]["content"]


def test_running_pipeline_defers_follow_up(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="running", jobs=[])
    gitlab.add_thread(mr, gitlab.alice, "nit")
    service, *_, llm = build(fix_and_finish())
    assert service.run_once() == [] and llm.requests == []


# ----------------------------------------------------------------------------- environment failures
def test_environment_failure_is_retried_once_then_reported(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, jobs=[
        {"name": "build", "status": "failed", "failure_reason": "runner_system_failure", "log": "runner died"},
        {"name": "fmt", "status": "success"}])
    service, *_, llm = build(fix_and_finish())

    assert [o.status for o in service.run_once()] == ["retried"]
    job_id = gitlab.jobs[mr["head_pipeline"]["id"]][0]["id"]
    assert gitlab.retried_jobs == [job_id]
    assert "action=retried" in mr["notes"][-1]["body"]

    gitlab.jobs[mr["head_pipeline"]["id"]][0]["status"] = "failed"   # the retry failed too
    assert [o.status for o in service.run_once()] == ["environment"]
    assert "CI environment failure" in mr["notes"][-1]["body"] and gitlab.retried_jobs == [job_id]

    assert service.run_once() == []          # reported once; no loop
    assert llm.requests == []                # never asked the model to "fix" the environment


def test_consecutive_failures_stop_at_the_limit(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline=None)
    for fake_sha in ("a" * 40, "b" * 40, "c" * 40):
        gitlab.set_pipeline(mr, "failed", sha=fake_sha, jobs=[])
    gitlab.set_pipeline(mr, "failed", jobs=[{"name": "test", "failure_reason": "script_failure", "log": FAIL_LOG}])
    service, *_, llm = build(fix_and_finish())
    assert [o.status for o in service.run_once()] == ["limit"]
    assert "failed on 4 consecutive commits" in mr["notes"][-1]["body"]
    assert llm.requests == [] and service.run_once() == []


def test_agent_can_classify_script_failure_as_environment(build, gitlab, tmp_path):
    log = "$ cargo build\n/bin/sh: cargo: command not found\nERROR: Job failed: exit code 127\n"
    mr = agent_mr(gitlab, tmp_path, jobs=[{"name": "build", "failure_reason": "script_failure", "log": log}])
    service, *_, llm = build([[("finish", {
        "summary": "The runner has no Rust toolchain.", "pipeline_assessment": "environment",
        "pipeline_explanation": "cargo is not installed in the CI image"})]])
    (outcome,) = service.run_once()
    assert outcome.status == "environment" and outcome.pushed_sha is None
    assert "outside the code's control" in mr["notes"][-1]["body"]
    assert service.run_once() == []


# ----------------------------------------------------------------------------- giving up, safety, priority
def test_give_up_replies_in_threads_and_human_reply_reopens(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    thread = gitlab.add_thread(mr, gitlab.alice, "Use a different algorithm here.")
    service, *_, llm = build([
        [("give_up", {"reason": "Which algorithm do you mean?", "questions": ["Argon2id or bcrypt?"]})],
    ] + [[("finish", {"summary": "Switched as requested.", "thread_responses": [     # claims it, changes nothing
            {"discussion_id": thread["id"], "reply": "Done.", "resolved": True}]})]] * 4)
    assert [o.status for o in service.run_once()] == ["gave_up"]
    assert "couldn't address this automatically" in thread["notes"][-1]["body"]
    assert "Argon2id or bcrypt?" in mr["notes"][-1]["body"]
    assert service.run_once() == []                       # last word in the thread is the agent's
    thread["notes"].append(gitlab.note(gitlab.alice, "Argon2id.", resolvable=True))
    assert [o.status for o in service.run_once()] == ["responded"]
    # pushed back once, refused twice for lack of evidence, then posted with a warning and left open
    assert "couldn't point to where this is handled" in thread["notes"][-1]["body"]
    assert not thread["notes"][0]["resolved"]


def test_never_overwrites_commits_pushed_by_someone_else(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)

    def human_pushes_then_finish(req):
        push_branch(gitlab, BRANCH, {"other.py": "x = 1\n"}, tmp_path)   # a human pushes mid-round
        return [("finish", {"summary": "fixed", "commit_message": "fix", "pipeline_assessment": "fixed"})]

    service, *_ = build([[("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
                         human_pushes_then_finish], runner__rebase_on_push_rejection=False)
    human_head = None
    (outcome,) = service.run_once()
    human_head = head(gitlab)
    assert outcome.status == "retry"                       # push rejected (non-fast-forward), no force
    # the round's work isn't lost: it's on the WIP branch for the next round (replaying is test_progress.py)
    assert "a + b" in git("show", "agent/wip/mr-1:calc.py", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert "other.py" in git("ls-tree", "--name-only", human_head, cwd=gitlab.projects[1]["http_url_to_repo"])
    assert not any("Follow-up" in n["body"] for n in mr["notes"])


def test_follow_ups_run_before_new_issues(build, gitlab, tmp_path):
    agent_mr(gitlab, tmp_path)
    gitlab.add_issue(1, 2, "Another task")
    service, *_, llm = build(fix_and_finish())
    (outcome,) = service.run_once()               # max_concurrent_tasks = 1
    assert outcome.issue_ref == "group/demo!1"
    assert gitlab.issues[(1, 2)]["labels"] == []  # new issue not started yet


def test_reviewer_approval_note_needs_no_response(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    mr["notes"].append(gitlab.note({"id": 100, "username": "review-bot"},
                                   f"### Automated review: approved\n<!-- gitlab-agent-review sha={mr['sha']} verdict=approved -->"))
    service, *_, llm = build(fix_and_finish())
    assert service.run_once() == [] and llm.requests == []


def test_dry_run_follow_up_changes_nothing(build, gitlab, tmp_path):
    from gitlab_agent.app import build_app

    mr = agent_mr(gitlab, tmp_path)
    thread = gitlab.add_thread(mr, gitlab.alice, "fix this")
    before = head(gitlab)
    _, worker, forge, cfg, llm = build(fix_and_finish())
    app = build_app(cfg)
    fu = app.load_item("group/demo", 1, merge_request=True)
    outcome = app.handler_for(fu).process(fu, dry_run=True)
    assert outcome.status == "dry_run" and outcome.pushed_sha
    assert head(gitlab) == before and len(thread["notes"]) == 1 and mr["notes"] == []
    assert app.load_item("group/demo", 1, merge_request=True) is not None
