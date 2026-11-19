"""Wire up the components for the configured role."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent import AgentRunner
from .config import Config
from .forge.gitlab import GitLabForge
from .llm import LLMClient
from .service import AgentService
from .state import StateStore


@dataclass
class App:
    config: Config
    forge: GitLabForge
    state: StateStore
    worker: Any  # IssueWorker | ReviewWorker
    service: AgentService

    def load_item(self, project: str | int, iid: int) -> Any:
        """Fetch a single work item for `gitlab-agent process`."""
        if self.config.agent.role == "reviewer":
            mr = self.forge.get_merge_request(project, iid)
            mr.notes = self.forge.load_mr_notes(mr)
            return mr
        return self.forge.get_issue(project, iid)


def build_app(cfg: Config) -> App:
    cfg.agent.workspace_dir.mkdir(parents=True, exist_ok=True)
    state = StateStore(cfg.agent.state_dir)
    forge = GitLabForge(cfg)
    runner = AgentRunner(LLMClient(cfg.llm), cfg.runner, cfg.agent.name, cfg.agent.instance_id)
    if cfg.agent.role == "reviewer":
        from .review import ReviewSource, ReviewWorker

        worker: Any = ReviewWorker(cfg, forge, runner, state)
        source: Any = ReviewSource(cfg, forge, state)
    else:
        from .sources import IssueSource
        from .worker import IssueWorker

        worker = IssueWorker(cfg, forge, runner, state)
        source = IssueSource(cfg, forge, state)
    service = AgentService(cfg, source, worker.process, state)
    return App(cfg, forge, state, worker, service)
