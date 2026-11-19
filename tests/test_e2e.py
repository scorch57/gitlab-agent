"""End-to-end: real python-gitlab + openai clients against HTTP fakes, real git pushes."""

from __future__ import annotations

import json
from pathlib import Path

from .conftest import GITLAB_TOKEN, LLM_KEY
from .fakes import git

BRANCH = "agent/1-add-a-greet-function"


def _happy_script():
    return [
        [("list_files", {})],
        # Two calls in one turn: a real edit, and an attempt to push directly (must be refused).
        [("write_file", {"path": "greet.py", "content": "def greet(name):\n    return f'hi {name}'\n"}),
         ("run_command", {"command": "git push origin HEAD:main"})],
        [("run_command", {"command": "python3 -c 'import greet; print(greet.greet(\"bob\"))'; env"})],
        # Touch a forbidden path: must be reverted before commit.
        [("write_file", {"path": ".gitlab-ci.yml", "content": "steal:\n  script: env\n"})],
        [("finish", {"summary": "Added `greet()`.", "commit_message": "feat: add greet function (#1)"})],
    ]


def test_merge_request_flow(build, gitlab, monkeypatch, tmp_path):
    monkeypatch.setenv("GITLAB_TOKEN", GITLAB_TOKEN)  # must not leak into agent commands
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).")
    service, worker, forge, cfg, llm = build(_happy_script())

    outcomes = service.run_once()

    assert [o.status for o in outcomes] == ["mr_opened"], outcomes[0].detail
    bare = Path(gitlab.projects[1]["http_url_to_repo"])

    # Branch pushed with the change; default branch untouched; forbidden path reverted.
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare).split()
    assert sorted(branches) == sorted(["main", BRANCH])
    assert git("rev-list", "--count", "main", cwd=bare) == "1"
    assert "def greet" in git("show", f"{BRANCH}:greet.py", cwd=bare)
    assert "steal" not in git("show", f"{BRANCH}:.gitlab-ci.yml", cwd=bare)
    log = git("log", "-1", "--format=%an <%ae>%n%B", BRANCH, cwd=bare)
    assert log.startswith("Agent Bot <agent@example.com>")
    assert "feat: add greet function (#1)" in log

    # Merge request opened against main, as draft, closing the issue, with reviewer + label.
    (mr,) = gitlab.mrs
    assert mr["source_branch"] == BRANCH and mr["target_branch"] == "main"
    assert mr["title"].startswith("Draft: ")
    assert "Closes group/demo#1" in mr["description"]
    assert ".gitlab-ci.yml" in mr["description"]  # reverted-path note
    assert mr["reviewer_ids"] == [7]
    assert mr["source_project_id"] == mr["target_project_id"] == 1

    # Issue state labels and comments.
    labels = gitlab.issues[(1, 1)]["labels"]
    assert "agent::review" in labels and "agent::in-progress" not in labels
    comments = gitlab.comments(1, 1)
    assert "picked this up" in comments[0]
    assert mr["web_url"] in comments[-1]

    # Model gateway: auth, model alias, tools, metadata for LiteLLM spend tracking.
    first = llm.requests[0]
    assert first["model"] == "coding-agent"
    headers = {k.lower(): v for k, v in llm.headers[0].items()}
    assert headers["authorization"] == f"Bearer {LLM_KEY}"
    assert {t["function"]["name"] for t in first["tools"]} >= {"read_file", "edit_file", "finish", "give_up"}
    assert first["metadata"]["issue"] == "group/demo#1"
    assert "Use four-space indentation." in first["messages"][0]["content"]  # AGENTS.md

    # Guardrails visible to the model: push refused, secrets scrubbed from command env.
    results = llm.tool_results()
    assert any("refused by policy" in r for r in results)
    env_out = next(r for r in results if "hi bob" in r)
    assert GITLAB_TOKEN not in env_out and LLM_KEY not in env_out

    # Workspace cleaned, transcript kept, nothing in flight.
    assert not list(cfg.agent.workspace_dir.iterdir())
    transcripts = list((cfg.agent.state_dir / "runs").rglob("*.jsonl"))
    assert transcripts and '"kind": "result"' in transcripts[0].read_text()
    assert service.state.inflight() == {}
    assert GITLAB_TOKEN in gitlab.auth_headers


def test_pull_request_mode_uses_fork(build, gitlab):
    gitlab.add_issue(1, 1, "Add a greet function")
    service, *_ = build(
        [[("write_file", {"path": "greet.py", "content": "x = 1\n"})],
         [("finish", {"summary": "done", "commit_message": "feat: greet"})]],
        submission__mode="pull_request",
    )
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened", outcome.detail

    upstream = Path(gitlab.projects[1]["http_url_to_repo"])
    fork = next(p for p in gitlab.projects.values() if p.get("forked_from_project"))
    assert fork["path_with_namespace"] == "agent-bot/demo"
    assert git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=upstream) == "main"
    assert BRANCH in git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=fork["http_url_to_repo"])
    (mr,) = gitlab.mrs
    assert mr["source_project_id"] == fork["id"] and mr["target_project_id"] == 1


def test_give_up_marks_needs_info(build, gitlab):
    gitlab.add_issue(1, 1, "Make it better")
    service, *_ = build([[("give_up", {"reason": "The issue is too vague.", "questions": ["Better how?"]})]])
    (outcome,) = service.run_once()
    assert outcome.status == "needs_info"
    assert "agent::needs-info" in gitlab.issues[(1, 1)]["labels"]
    assert "Better how?" in gitlab.comments(1, 1)[-1]
    assert not gitlab.mrs


def test_verify_failure_is_fed_back_until_it_passes(build, gitlab, tmp_path):
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True)
    (layer / "config.yaml").write_text("verify:\n  - test -f CHANGELOG.md\n")
    gitlab.add_issue(1, 1, "Add a greet function")
    service, _, _, _, llm = build([
        [("write_file", {"path": "greet.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: greet"})],          # verify fails
        [("write_file", {"path": "CHANGELOG.md", "content": "- greet\n"})],
        [("finish", {"summary": "done + changelog", "commit_message": "feat: greet"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened", outcome.detail
    assert any("Verification failed" in r for r in llm.tool_results())
    assert "done + changelog" in gitlab.mrs[0]["description"]


def test_no_changes_does_not_open_mr(build, gitlab):
    gitlab.add_issue(1, 1, "Check whether hello works")
    service, *_ = build([[("finish", {"summary": "It already works.", "commit_message": "noop"})]])
    (outcome,) = service.run_once()
    assert outcome.status == "no_changes"
    assert not gitlab.mrs
    assert "agent::needs-info" in gitlab.issues[(1, 1)]["labels"]


def test_tasking_scripts_and_python_tools_are_callable(build, gitlab, tmp_path):
    g = tmp_path / "tasking" / "global"
    (g / "scripts").mkdir(parents=True)
    (g / "tools").mkdir()
    script = g / "scripts" / "make-marker.sh"
    script.write_text("#!/bin/sh\n# description: write a marker file\necho \"$AGENT_ISSUE_IID $1\" > marker.txt\necho wrote\n")
    script.chmod(0o755)
    (g / "tools" / "t.py").write_text(
        "from gitlab_agent.sdk import tool\n"
        "@tool(description='shout', parameters={'type':'object','properties':{'s':{'type':'string'}},'required':['s']})\n"
        "def shout(ctx, s):\n    return s.upper() + ' ' + ctx.issue.ref\n"
    )
    gitlab.add_issue(1, 1, "Add a greet function")
    service, _, _, _, llm = build([
        [("script_make_marker", {"args": ["hello"]}), ("shout", {"s": "hey"})],
        [("finish", {"summary": "done", "commit_message": "chore: marker"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened", outcome.detail
    names = {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert {"script_make_marker", "shout"} <= names
    assert "HEY group/demo#1" in llm.tool_results()
    bare = gitlab.projects[1]["http_url_to_repo"]
    assert git("show", f"{BRANCH}:marker.txt", cwd=bare) == "1 hello"


def test_eligibility_and_recovery(build, gitlab):
    gitlab.add_issue(1, 1, "a", labels=["agent::review"])
    gitlab.add_issue(1, 2, "b", labels=["blocked"])
    gitlab.add_issue(1, 3, "c", labels=["agent-ok"])
    gitlab.add_issue(1, 4, "d", labels=["agent::in-progress"])  # stale claim from a crash
    service, worker, forge, cfg, llm = build(
        [[("give_up", {"reason": "x"})]],
        selection__exclude_labels=["blocked"], selection__required_labels=["agent-ok"],
    )
    stale = forge.get_issue(1, 4)
    service.state.mark_inflight(stale)
    gitlab.issues[(1, 4)]["labels"].append("agent-ok")

    outcomes = service.run_once()
    # Recovery released #4, so both #3 and #4 are eligible; max_concurrent_tasks=1 picks one.
    assert len(outcomes) == 1
    assert "agent::in-progress" not in gitlab.issues[(1, 4)]["labels"] or outcomes[0].issue_ref.endswith("#4")
    assert any("restarted" in c for c in gitlab.comments(1, 4))
    assert gitlab.issues[(1, 1)]["labels"] == ["agent::review"]
    hb = json.loads((cfg.agent.state_dir / "heartbeat.json").read_text())
    assert hb["cycle"] == 1


def test_model_gateway_error_marks_failed(build, gitlab):
    gitlab.add_issue(1, 1, "Add a greet function")
    service, _, _, cfg, llm = build([])
    llm.close()  # gateway down
    (outcome,) = service.run_once()
    assert outcome.status == "failed"
    assert "agent::failed" in gitlab.issues[(1, 1)]["labels"]
    assert "Model gateway error" in gitlab.comments(1, 1)[-1]
    assert not gitlab.mrs


def test_dry_run_changes_nothing_remote(build, gitlab):
    gitlab.add_issue(1, 1, "Add a greet function")
    _, worker, forge, *_ = build([
        [("write_file", {"path": "greet.py", "content": "x = 1\n"})],
        [("finish", {"summary": "done", "commit_message": "feat: greet"})],
    ])
    outcome = worker.process(forge.get_issue("group/demo", 1), dry_run=True)
    assert outcome.status == "dry_run" and "greet.py" in outcome.detail
    assert outcome.workspace and (outcome.workspace / "greet.py").exists()
    assert gitlab.issues[(1, 1)]["labels"] == [] and gitlab.comments(1, 1) == []
    assert git("for-each-ref", "--format=%(refname:short)", "refs/heads",
               cwd=gitlab.projects[1]["http_url_to_repo"]) == "main"
