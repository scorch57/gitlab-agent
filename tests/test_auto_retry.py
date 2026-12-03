"""`agent::failed` with a recorded reason: recoverable failures are retried automatically."""

from __future__ import annotations

import json
import socket

import pytest

from gitlab_agent.agent.loop import ERROR, EXHAUSTED, TOOL_CALLING_PROBLEM, VERIFY_FAILED
from gitlab_agent.config import AutoRetrySection
from gitlab_agent.failures import BUDGET, CHECKS, HUMAN, TEMPORARY, classify_exception, classify_result, plan
from gitlab_agent.git_ops import GitError

from .test_followup import agent_mr

DONE = [[("write_file", {"path": "x.py", "content": "x = 1\n"})],
        [("finish", {"summary": "Added x.", "commit_message": "feat: x"})]]


def closed_port() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}/v1"


GATEWAY_DOWN = {"llm__base_url": None, "llm__max_retries": 0, "llm__timeout_seconds": 5}


def down(**extra):
    return {**GATEWAY_DOWN, "llm__base_url": closed_port(), **extra}


def failures(cfg) -> dict:
    p = cfg.agent.state_dir / "failures.json"
    return json.loads(p.read_text()) if p.exists() else {}


def age(cfg, ref: str, minutes: int) -> None:
    """Pretend the failure happened `minutes` ago."""
    p = cfg.agent.state_dir / "failures.json"
    data = json.loads(p.read_text())
    data[ref]["at"] -= minutes * 60
    p.write_text(json.dumps(data))


# ----------------------------------------------------------------------------- classification
class HTTPErr(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


@pytest.mark.parametrize("exc,kind", [
    (ConnectionRefusedError("refused"), TEMPORARY),
    (HTTPErr(503), TEMPORARY), (HTTPErr(429), TEMPORARY), (HTTPErr(401), HUMAN), (HTTPErr(404), HUMAN),
    (GitError("fatal: unable to access 'http://g/x.git/': Could not resolve host: g"), TEMPORARY),
    (GitError("remote: GitLab: You are not allowed to push code to protected branches"), HUMAN),
    (RuntimeError("Setup command failed: cargo fetch\nerror: failed to parse manifest"), HUMAN),
    (ValueError("something odd"), HUMAN),
])
def test_classify_exception(exc, kind):
    assert classify_exception(exc)[0] == kind


def test_classify_result():
    assert classify_result(EXHAUSTED, "Iteration limit of 60 reached")[0] == BUDGET
    assert classify_result(VERIFY_FAILED, "cargo test failed")[0] == CHECKS
    assert classify_result(ERROR, TOOL_CALLING_PROBLEM)[0] == HUMAN
    assert classify_result(ERROR, "Not finished: you changed tests that already exist on `main`")[0] == HUMAN


def test_retry_plan():
    cfg = AutoRetrySection()
    assert plan(cfg, TEMPORARY, 0) == (True, 10) and plan(cfg, TEMPORARY, 2) == (True, 120)
    assert plan(cfg, TEMPORARY, 3) == (False, 0)
    assert plan(cfg, BUDGET, 0) == (True, 30) and plan(cfg, BUDGET, 1) == (False, 0)
    assert plan(cfg, HUMAN, 0) == (False, 0)
    assert plan(AutoRetrySection(enabled=False), TEMPORARY, 0) == (False, 0)


# ----------------------------------------------------------------------------- issues
def test_temporary_failure_is_retried_once_the_gateway_answers(build, gitlab):
    gitlab.add_issue(1, 1, "Add x")
    service, _, _, cfg, _ = build([], **down())
    (o,) = service.run_once()
    assert o.status == "failed" and "agent::failed" in gitlab.issues[(1, 1)]["labels"]
    note = gitlab.comments(1, 1)[-1]
    assert "This looks recoverable" in note and "automatic retry 1 of 3" in note and "kind=temporary" in note
    assert failures(cfg)["group/demo#1"]["kind"] == TEMPORARY

    age(cfg, "group/demo#1", 11)
    service, *_ = build([], **down(agent__state_dir=str(cfg.agent.state_dir)))
    assert service.run_once() == []                                  # still down: waits, retry not used
    assert failures(cfg)["group/demo#1"]["used"] == {}

    service, *_ = build(DONE, agent__state_dir=str(cfg.agent.state_dir))
    (o,) = service.run_once()                                        # gateway back: retried and finished
    assert o.status == "mr_opened"
    assert any("Retrying automatically (attempt 1 of 3)" in c for c in gitlab.comments(1, 1))
    assert "group/demo#1" not in failures(cfg)                       # success clears the record


def test_retry_waits_for_its_time(build, gitlab):
    gitlab.add_issue(1, 1, "Add x")
    service, _, _, cfg, _ = build([], **down())
    service.run_once()
    service, _, _, _, llm = build(DONE, agent__state_dir=str(cfg.agent.state_dir))
    assert service.run_once() == [] and llm.requests == []          # only a minute later


def test_budget_failure_is_retried_once_then_left_for_a_person(build, gitlab):
    gitlab.add_issue(1, 1, "Add x")
    loop = [[("list_files", {"path": "."})]] * 3 + ["Notes: looked around."]
    service, _, _, cfg, _ = build(loop, runner__max_iterations=2)
    (o,) = service.run_once()
    assert o.status == "failed"
    assert "in about 30 minutes, from these notes" in gitlab.comments(1, 1)[-1]

    age(cfg, "group/demo#1", 31)
    service, *_ = build(loop, runner__max_iterations=2, agent__state_dir=str(cfg.agent.state_dir))
    (o,) = service.run_once()                                        # retried, fails the same way
    assert o.status == "failed"
    assert "already retried this automatically 1 time(s)" in gitlab.comments(1, 1)[-1]
    age(cfg, "group/demo#1", 120)
    service, *_, llm = build([], agent__state_dir=str(cfg.agent.state_dir))
    assert service.run_once() == [] and llm.requests == []


def test_failure_that_needs_a_person_is_never_retried(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add x")
    setup = tmp_path / "tasking" / "global"
    setup.mkdir(parents=True)
    (setup / "config.yaml").write_text("setup:\n  - \"exit 3\"\n")
    service, _, _, cfg, _ = build([])
    service.run_once()
    assert "This needs a person" in gitlab.comments(1, 1)[-1]
    age(cfg, "group/demo#1", 10_000)
    service, *_, llm = build(DONE, agent__state_dir=str(cfg.agent.state_dir))
    assert service.run_once() == [] and llm.requests == []


def test_human_retry_resets_the_counts(build, gitlab):
    gitlab.add_issue(1, 1, "Add x")
    loop = [[("list_files", {"path": "."})]] * 3 + ["Notes."]
    service, _, _, cfg, _ = build(loop, runner__max_iterations=2)
    service.run_once()
    age(cfg, "group/demo#1", 31)
    service, *_ = build(loop, runner__max_iterations=2, agent__state_dir=str(cfg.agent.state_dir))
    service.run_once()                                               # automatic retry used up
    gitlab.issues[(1, 1)]["labels"].remove("agent::failed")         # a person retries it
    service, *_ = build(loop, runner__max_iterations=2, agent__state_dir=str(cfg.agent.state_dir))
    service.run_once()
    assert "automatic retry 1 of 1" in gitlab.comments(1, 1)[-1]    # a fresh automatic retry is available


def test_older_failures_and_human_override_are_left_alone(build, gitlab):
    gitlab.add_issue(1, 1, "Old failure", labels=["agent::failed"])            # no recorded reason
    gitlab.add_issue(1, 2, "Add x")
    service, _, _, cfg, _ = build([], **down())
    service.run_once()
    gitlab.issues[(1, 2)]["labels"].append("agent::human_override")
    age(cfg, "group/demo#2", 60)
    service, *_, llm = build(DONE, agent__state_dir=str(cfg.agent.state_dir))
    assert service.run_once() == [] and llm.requests == []
    for iid in (1, 2):                                               # labels and comments untouched
        assert "agent::failed" in gitlab.issues[(1, iid)]["labels"]
        assert not any("Retrying automatically" in c for c in gitlab.comments(1, iid))


# ----------------------------------------------------------------------------- follow-ups
def test_follow_up_attempts_are_not_used_up_while_the_gateway_is_down(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    state = str(tmp_path / "state-fu")
    for _ in range(4):                                               # more than followup.max_attempts (3)
        service, *_ = build([], **down(agent__state_dir=state))
        (o,) = service.run_once()
        assert o.status == "retry"
    assert not any("couldn't complete" in n["body"] for n in mr["notes"])


def test_model_gateway_errors_reported_by_the_loop():
    assert classify_result(ERROR, "Model gateway error: APIConnectionError: Connection error.")[0] == TEMPORARY
    assert classify_result(ERROR, "Model gateway error: InternalServerError: Error code: 502")[0] == TEMPORARY
    assert classify_result(ERROR, "Model gateway error: RateLimitError: Error code: 429")[0] == TEMPORARY
    assert classify_result(ERROR, "Model gateway error: NotFoundError: Error code: 404 - model x")[0] == HUMAN
    assert classify_result(ERROR, "Model gateway error: BadRequestError: Error code: 400")[0] == HUMAN
    assert classify_exception(RuntimeError("Model gateway error: APITimeoutError: Request timed out."))[0] == TEMPORARY
