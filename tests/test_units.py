from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from gitlab_agent.agent.tools.base import ToolContext, ToolError, scrubbed_env
from gitlab_agent.config import ConfigError, load_config
from gitlab_agent.forge.base import Issue
from gitlab_agent.git_ops import GitIdentity, GitWorkspace, GuardrailViolation, branch_name_for
from gitlab_agent.tasking import resolve_tasking

from .fakes import git, make_bare_repo


def _issue(labels=None) -> Issue:
    return Issue(project_id=1, project_path="grp/sub/proj", iid=5, title="Fix: the Thing!", description="",
                 labels=labels or [], web_url="", author_id=1, author_username="a")


# ----------------------------------------------------------------------------- config
def test_config_env_interpolation_and_file_secrets(tmp_path, monkeypatch):
    secret = tmp_path / "token"
    secret.write_text("from-file\n")
    monkeypatch.setenv("GL_URL", "https://gitlab.example.com/")
    monkeypatch.delenv("GL_TOKEN", raising=False)
    monkeypatch.setenv("GL_TOKEN_FILE", str(secret))
    cfg_file = tmp_path / "agent.yaml"
    cfg_file.write_text(
        "gitlab: {url: '${GL_URL}', token: '${GL_TOKEN}'}\n"
        "llm: {model: '${MODEL:-coding-agent}'}\n"
        "poll: {interval_seconds: '${POLL:-42}'}\n"
        "submission: {mode: pull_request}\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.gitlab.url == "https://gitlab.example.com"
    assert cfg.gitlab.token.get_secret_value() == "from-file"
    assert cfg.llm.model == "coding-agent" and cfg.poll.interval_seconds == 42
    assert cfg.submission.mode == "pull_request"


def test_config_errors_are_friendly(tmp_path, monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    f = tmp_path / "a.yaml"
    f.write_text("gitlab: {url: x, token: '${NOPE}'}\nllm: {model: m}\n")
    with pytest.raises(ConfigError, match="NOPE"):
        load_config(f)
    f.write_text("gitlab: {url: x, token: t}\nllm: {model: m}\nsubmission: {mode: yolo}\n")
    with pytest.raises(ConfigError, match="mode"):
        load_config(f)


def test_shipped_example_config_is_valid(monkeypatch):
    monkeypatch.setenv("GITLAB_URL", "https://gitlab.example.com")
    monkeypatch.setenv("GITLAB_TOKEN", "x")
    cfg = load_config(Path(__file__).parent.parent / "config" / "agent.yaml")
    assert cfg.submission.branch_prefix == "agent/" and cfg.agent.role == "developer"
    assert cfg.followup.enabled and cfg.followup.max_consecutive_failed_pipelines == 3
    monkeypatch.setenv("REVIEWER_GITLAB_TOKEN", "y")
    rcfg = load_config(Path(__file__).parent.parent / "config" / "reviewer.yaml")
    assert rcfg.agent.role == "reviewer" and rcfg.review.approve_when_clean and not rcfg.review.allow_shell


# ----------------------------------------------------------------------------- git guardrails
@pytest.fixture
def ws(tmp_path) -> GitWorkspace:
    bare = make_bare_repo(tmp_path, "r", {"a.txt": "a\n"})
    w = GitWorkspace(tmp_path / "w", branch_prefix="agent/", identity=GitIdentity("Bot", "bot@x"),
                     credentials=("oauth2", "s3cret"), helper_dir=tmp_path / "bin")
    w.clone(str(bare), "main")
    w.bare = bare  # type: ignore[attr-defined]
    return w


def test_branch_name():
    assert branch_name_for("agent/", 12, "Fix: the Thing!  now") == "agent/12-fix-the-thing-now"


def test_refuses_non_agent_branches(ws):
    with pytest.raises(GuardrailViolation):
        ws.create_branch("main")
    with pytest.raises(GuardrailViolation):
        ws.create_branch("agent/")


def test_push_refused_when_head_moved_off_branch(ws):
    ws.create_branch("agent/1-x")
    ws.git("checkout", "main")
    with pytest.raises(GuardrailViolation, match="HEAD is on 'main'"):
        ws.push(str(ws.bare))


def test_push_refused_when_history_rewritten(ws):
    ws.create_branch("agent/1-x")
    ws.git("checkout", "--orphan", "agent/1-x-tmp")
    ws.git("commit", "--allow-empty", "-m", "orphan")
    ws.git("branch", "-M", "agent/1-x")
    with pytest.raises(GuardrailViolation, match="descend"):
        ws.push(str(ws.bare))


def test_pre_push_hook_blocks_manual_push_to_main(ws):
    ws.create_branch("agent/1-x")
    (ws.path / "b.txt").write_text("b")
    ws.commit_all("b")
    proc = subprocess.run(["git", "push", str(ws.bare), "HEAD:main"], cwd=ws.path, capture_output=True, text=True)
    assert proc.returncode != 0 and "refusing to push" in proc.stderr
    assert git("rev-list", "--count", "main", cwd=ws.bare) == "1"


def test_push_and_revert_forbidden(ws):
    ws.create_branch("agent/1-x")
    (ws.path / "a.txt").write_text("changed\n")
    (ws.path / "secret.env").write_text("X=1\n")
    (ws.path / "ok.txt").write_text("ok\n")
    assert ws.revert_paths(["a.txt", "*.env"]) == ["a.txt", "secret.env"]
    assert ws.commit_all("ok")
    ws.push(str(ws.bare))
    assert git("ls-tree", "--name-only", "agent/1-x", cwd=ws.bare).split() == ["a.txt", "ok.txt"]
    assert "s3cret" not in (ws.path / ".git" / "config").read_text()


def test_git_errors_redact_credentials(ws):
    ws.create_branch("agent/1-x")
    with pytest.raises(Exception) as exc:
        ws.git("push", "https://oauth2:s3cret@127.0.0.1:1/x.git", "HEAD:refs/heads/agent/1-x", authenticated=True)
    assert "s3cret" not in str(exc.value)


# ----------------------------------------------------------------------------- tools
def test_tool_context_blocks_path_escape(tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    ctx = ToolContext(workspace=tmp_path / "repo", issue=_issue(), env={}, command_timeout=5, max_output_chars=1000)
    assert ctx.resolve("src/x.py") == (tmp_path / "repo" / "src" / "x.py").resolve()
    for bad in ("../outside", "/etc/passwd", ".git/config"):
        with pytest.raises(ToolError):
            ctx.resolve(bad)


def test_command_timeout_kills_process_tree(tmp_path):
    ctx = ToolContext(workspace=tmp_path, issue=_issue(), env={"PATH": "/usr/bin:/bin"}, command_timeout=1,
                      max_output_chars=1000)
    res = ctx.run("echo start; sleep 30 & sleep 30")
    assert res.timed_out and "start" in res.output


def test_scrubbed_env(monkeypatch):
    monkeypatch.setenv("GITLAB_TOKEN", "a")
    monkeypatch.setenv("MY_API_KEY", "b")
    monkeypatch.setenv("NPM_TOKEN", "c")
    monkeypatch.setenv("HARMLESS", "d")
    env = scrubbed_env(["NPM_TOKEN"], {"EXTRA": "e"})
    assert "GITLAB_TOKEN" not in env and "MY_API_KEY" not in env
    assert env["NPM_TOKEN"] == "c" and env["HARMLESS"] == "d" and env["EXTRA"] == "e"


# ----------------------------------------------------------------------------- tasking
def test_tasking_layers_precedence(tmp_path):
    t = tmp_path / "tasking"
    for rel, content in {
        "global/prompt.md": "G",
        "global/config.yaml": "model: base\nsetup: [g]\nenv: {A: '1', B: '1'}\n",
        "global/scripts/lint.sh": "#!/bin/sh\n# description: global lint\n",
        "projects/grp__sub__proj/prompt.md": "P",
        "projects/grp__sub__proj/config.yaml": "model: proj\nsetup: [p]\nenv: {B: '2'}\n",
        "projects/grp__sub__proj/scripts/lint.sh": "#!/bin/sh\n# description: project lint\n",
        "labels/type-docs/prompt.md": "L",
        "labels/type-docs/config.yaml": "disabled_tools: [run_command]\nbogus: 1\n",
        "labels/other/prompt.md": "nope",
        "projects/grp__sub__proj/issues/5/prompt.md": "I",
    }.items():
        p = t / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("R")

    ctx = resolve_tasking(t, _issue(["Type::Docs"]), repo, ["AGENTS.md", "missing.md"])
    assert [l.name for l in ctx.layers] == ["global", "project:grp/sub/proj", "label:Type::Docs", "issue:grp/sub/proj#5"]
    assert [txt for l in ctx.layers for _, txt in l.prompt_parts] == ["G", "P", "L", "I"]
    assert ctx.model == "proj" and ctx.setup == ["g", "p"] and ctx.env == {"A": "1", "B": "2"}
    assert ctx.disabled_tools == {"run_command"}
    (lint,) = ctx.scripts
    assert lint.description == "project lint"
    assert ctx.repo_instructions == [("AGENTS.md", "R")]


def _runner(**kw):
    from types import SimpleNamespace
    from gitlab_agent.agent.loop import AgentRunner
    r = AgentRunner.__new__(AgentRunner)
    r.cfg = SimpleNamespace(max_context_chars=kw.get("chars", 1000), max_context_tokens=kw.get("tokens", 0))
    return r


def _history():
    import json
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": str(i), "type": "function", "function": {"name": "write", "arguments": json.dumps({"x": "a" * 1500})}}]})
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": "o" * 800})
    msgs += [{"role": "user", "content": "recent"}] * 8
    return msgs


def test_compact_counts_tool_call_arguments_and_elides():
    r, msgs = _runner(chars=3000), _history()
    r._compact(msgs)
    assert sum(r._chars(m) for m in msgs) <= 3000 + 100 * 2
    assert msgs[3]["content"].startswith("[elided")


def test_compact_uses_gateway_token_count_to_tighten_budget():
    r, msgs = _runner(chars=10**9, tokens=1000), _history()
    r._compact(msgs, last_prompt_tokens=0)
    assert not msgs[3]["content"].startswith("[elided")      # no signal, big char budget: untouched
    total = sum(r._chars(m) for m in msgs)
    r._compact(msgs, last_prompt_tokens=total // 2)           # 2 chars/token: dense tokenizer
    assert msgs[3]["content"].startswith("[elided")
