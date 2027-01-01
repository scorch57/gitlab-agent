from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from gitlab_agent.app import build_app
from gitlab_agent.config import Config

from .fakes import FakeGitLab, FakeLLM, make_bare_repo

GITLAB_TOKEN = "glpat-super-secret-token-123"
LLM_KEY = "sk-gateway-virtual-key-456"


@pytest.fixture
def gitlab(tmp_path: Path):
    srv = FakeGitLab(tmp_path)
    bare = make_bare_repo(tmp_path, "demo", {
        "README.md": "# Demo\n",
        "hello.py": "def hello():\n    return 'hello'\n",
        ".gitlab-ci.yml": "test:\n  script: echo ok\n",
        "AGENTS.md": "Use four-space indentation.\n",
    })
    srv.add_project(1, "group/demo", bare)
    yield srv
    srv.close()


@pytest.fixture
def make_config(tmp_path: Path, gitlab: FakeGitLab) -> Callable[..., Config]:
    def _make(llm_url: str, **overrides: Any) -> Config:
        raw: dict[str, Any] = {
            "agent": {"name": "test-agent", "instance_id": "t1", "workspace_dir": str(tmp_path / "ws"),
                      "state_dir": str(tmp_path / "state"), "tasking_dir": str(tmp_path / "tasking")},
            "gitlab": {"url": gitlab.url, "token": GITLAB_TOKEN},
            "poll": {"interval_seconds": 5},
            "llm": {"base_url": f"{llm_url}/v1", "api_key": LLM_KEY, "model": "coding-agent",
                    "send_metadata": True, "max_retries": 0},
            "runner": {"forbidden_paths": [".gitlab-ci.yml"], "max_iterations": 20, "command_timeout_seconds": 30},
        }
        for dotted, value in overrides.items():
            section, key = dotted.split("__", 1)
            raw.setdefault(section, {})[key] = value
        return Config.model_validate(raw)

    return _make


@pytest.fixture
def build(make_config):
    """Wire the real components against the fakes. Returns (service, worker, forge, cfg, llm)."""
    servers: list[FakeLLM] = []

    def _build(script: list, **overrides: Any):
        llm = FakeLLM(script)
        servers.append(llm)
        overrides.setdefault("learning__enabled", False)   # covered in test_learning.py
        overrides.setdefault("review__check_claims", False)   # covered in test_crypto_run_faults.py
        cfg = make_config(llm.url, **overrides)
        app = build_app(cfg)
        return app.service, app.worker, app.forge, cfg, llm

    yield _build
    for s in servers:
        s.close()


@pytest.fixture(autouse=True)
def _no_reference_downloads(monkeypatch):
    """Tasks that mention an RFC fetch it before the run; tests must not reach the internet."""
    from gitlab_agent.agent import references

    def offline(url, cfg):
        raise references.ToolError("no downloads in tests")
    monkeypatch.setattr(references, "fetch_text", offline)
