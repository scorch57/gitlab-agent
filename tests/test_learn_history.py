"""`gitlab-agent learn-history`: learn from human comments on merged merge requests ("pre-learning")."""

from __future__ import annotations

import argparse

from gitlab_agent.cli import cmd_learn_history
from gitlab_agent.learning import LearningStore, learn_from_history
from gitlab_agent.llm import LLMClient

from .test_review import gl, open_mr, reviewer  # noqa: F401  (gl is a fixture)

CHECK = "Check that secret values are compared in constant time."
LESSON = "Use `thiserror` for library error types."


def learn(*adds):
    return [("update_lessons", {"add": [{"lesson": a} for a in adds], "update": [], "remove": []})]


def merged_history(gl, tmp_path):
    a = open_mr(gl, tmp_path, "feature/a", {"a.py": "x = 1\n"}, title="Add login")
    b = open_mr(gl, tmp_path, "feature/b", {"b.py": "y = 2\n"}, title="Add tokens")
    c = open_mr(gl, tmp_path, "feature/c", {"c.py": "z = 3\n"}, title="Tidy")
    d = open_mr(gl, tmp_path, "feature/d", {"d.py": "w = 4\n"}, title="Still open")
    gl.add_thread(a, gl.alice, "The password check uses ==; compare in constant time.")
    gl.add_thread(b, gl.alice, "Token comparison leaks timing here too.")
    c["notes"].append(gl.note(gl.user, "🤖 Looks fine."))                     # agent note: not human feedback
    gl.add_thread(d, gl.alice, "Not merged yet: ignore me.")
    for mr in (a, b, c):
        mr["state"] = "merged"
    return a, b, c, d


def setup(build, gl, tmp_path, script, **extra):
    service, worker, forge, cfg, llm = reviewer(build, script, learning__enabled=True,
                                                learning__dir=str(tmp_path / "learn"), **extra)
    return forge, cfg, llm


def test_reviewer_learns_from_merged_merge_requests(build, gl, tmp_path):
    merged_history(gl, tmp_path)
    forge, cfg, llm = setup(build, gl, tmp_path, [learn(CHECK)])
    lines: list[str] = []
    stats = learn_from_history(cfg, forge, LLMClient(cfg.llm), report=lines.append)
    assert stats["merge_requests"] == 3 and stats["with_comments"] == 2 and stats["batches"] == 1
    assert LearningStore(cfg).load("reviewer", "group/demo").lessons() == [CHECK]
    text = LearningStore(cfg).path("reviewer", "group/demo").read_text()
    assert "_(history !1 !2)_" in text
    (request,) = llm.requests                                                 # both merged MRs in one call
    assert "human reviewers made on merge requests that have since been merged" in request["messages"][0]["content"]
    user = request["messages"][1]["content"]
    assert "compare in constant time" in user and "leaks timing" in user
    assert "Looks fine" not in user and "Not merged yet" not in user

    _, _, llm2 = setup(build, gl, tmp_path, [learn()])
    assert learn_from_history(cfg, forge, LLMClient(cfg.llm.model_copy(update={"base_url": llm2.url})),
                              report=lines.append)["skipped_seen"] == 3
    assert llm2.requests == []                                                # each merge request learned from once


def test_dry_run_writes_nothing(build, gl, tmp_path):
    merged_history(gl, tmp_path)
    forge, cfg, llm = setup(build, gl, tmp_path, [learn(CHECK)])
    stats = learn_from_history(cfg, forge, LLMClient(cfg.llm), dry_run=True, report=lambda _: None)
    assert stats["changes"] == [f"group/demo: would add: {CHECK}"]
    assert LearningStore(cfg).load("reviewer", "group/demo").lessons() == []
    assert LearningStore(cfg).seen("history:reviewer:group/demo!1") is None   # not marked as learned


def test_batches_and_force(build, gl, tmp_path):
    merged_history(gl, tmp_path)
    forge, cfg, llm = setup(build, gl, tmp_path, [learn(CHECK), learn(), learn(), learn()])
    learn_from_history(cfg, forge, LLMClient(cfg.llm), batch_size=1, report=lambda _: None)
    assert len(llm.requests) == 2                                             # one call per merged MR with comments
    learn_from_history(cfg, forge, LLMClient(cfg.llm), batch_size=8, force=True, report=lambda _: None)
    assert len(llm.requests) == 3


def test_developer_builds_lessons_from_the_same_history(build, gl, tmp_path):
    a, *_ = merged_history(gl, tmp_path)
    service, worker, forge, cfg, llm = build([learn(LESSON)], learning__enabled=True,
                                             learning__dir=str(tmp_path / "learn"))
    learn_from_history(cfg, forge, LLMClient(cfg.llm), report=lambda _: None)
    assert LearningStore(cfg).load("developer", "group/demo").lessons() == [LESSON]
    assert "general** lessons a developer" in llm.requests[0]["messages"][0]["content"]


def test_command(build, gl, tmp_path, capsys):
    merged_history(gl, tmp_path)
    _, cfg, _ = setup(build, gl, tmp_path, [learn(CHECK)])
    args = argparse.Namespace(project="group/demo", since=None, limit=50, batch_size=8, dry_run=False, force=False)
    assert cmd_learn_history(cfg, args) == 0
    out = capsys.readouterr().out
    assert "Learning (review checklist) from merged merge requests in group/demo" in out
    assert "2 with human comments, 1 reflection call(s), 1 change(s)" in out
