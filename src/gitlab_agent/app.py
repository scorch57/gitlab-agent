"""Wire up the components for the configured role."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .agent import AgentRunner
from .config import Config
from .context import context_budget
from .forge.gitlab import GitLabForge
from .llm import LLMClient
from .service import AgentService
from .service import NO_REPOLL_STATUSES
from .spending import metered, tracker_for
from .state import StateStore


@dataclass
class App:
    config: Config
    forge: GitLabForge
    state: StateStore
    worker: Any  # IssueWorker | ReviewWorker
    service: AgentService

    followup_worker: Any = None

    def load_item(self, project: str | int, iid: int, *, merge_request: bool = False) -> Any:
        """Fetch a single work item for `gitlab-agent process`.

        Returns an Issue (developer), a MergeRequest (reviewer), or for the developer with
        ``merge_request=True`` a FollowUp, or a string explaining why no follow-up is needed.
        """
        if self.config.agent.role == "manager":
            from .manager import ManagerSource

            goal = ManagerSource(self.config, self.forge, self.state).goal(project, iid)
            if goal is None:
                raise SystemExit(f"{project} has no goal {iid} (0 = the project goal file, otherwise an active "
                                 "milestone's iid with a description)")
            return goal
        if self.config.agent.role == "reviewer":
            mr = self.forge.get_merge_request(project, iid)
            mr.notes = self.forge.load_mr_notes(mr)
            return mr
        if merge_request:
            from .followup import FollowUpSource

            mr = self.forge.get_merge_request(project, iid)
            fu, why = FollowUpSource(self.config, self.forge, self.state).analyze(mr, self.forge.list_mr_discussions(mr))
            return fu if fu is not None else why
        return self.forge.get_issue(project, iid)

    def handler_for(self, item: Any) -> Any:
        from .followup import FollowUp

        return self.followup_worker if isinstance(item, FollowUp) else self.worker


def build_app(cfg: Config) -> App:
    cfg.agent.workspace_dir.mkdir(parents=True, exist_ok=True)
    state = StateStore(cfg.agent.state_dir)
    forge = GitLabForge(cfg)
    llm = LLMClient(cfg.llm)
    spending = llm.spending = tracker_for(cfg)
    from .model_select import catalog_for
    catalog_for(cfg, llm)

    def service_for(source: Any, handler: Any, kind_of: Any) -> AgentService:
        return AgentService(cfg, source, metered(spending, kind_of, handler, NO_REPOLL_STATUSES | {"needs_info", "partial"}), state, llm)

    runner = AgentRunner(llm, cfg.runner, cfg.agent.name, cfg.agent.instance_id,
                         permission_label=cfg.labels.allow_test_changes, references=cfg.references,
                         budget_for=lambda model: context_budget(cfg, model))
    if cfg.agent.role == "manager":
        from .manager import ManagerSource, ManagerWorker

        source = ManagerSource(cfg, forge, state)
        worker = ManagerWorker(cfg, forge, runner, state, source)
        service = service_for(source, worker.process, lambda _item: "manager")
        return App(cfg, forge, state, worker, service)
    if cfg.agent.role == "reviewer":
        from .review import ReviewSource, ReviewWorker

        worker: Any = ReviewWorker(cfg, forge, runner, state)
        source: Any = ReviewSource(cfg, forge, state, llm)
        service = service_for(source, worker.process, lambda _item: "review")
        return App(cfg, forge, state, worker, service)

    from .followup import FollowUp, FollowUpWorker
    from .grouping import IssueGrouper
    from .sources import DeveloperSource
    from .worker import IssueWorker

    grouper = IssueGrouper(cfg, forge, llm)        # shared, so the queue and the worker act on the same decision
    worker = IssueWorker(cfg, forge, runner, state, grouper)
    followup_worker = FollowUpWorker(cfg, forge, runner, state)

    def dispatch(item: Any) -> Any:
        return followup_worker.process(item) if isinstance(item, FollowUp) else worker.process(item)

    service = service_for(DeveloperSource(cfg, forge, state, llm, grouper), dispatch,
                          lambda item: "followup" if isinstance(item, FollowUp) else "issue")
    return App(cfg, forge, state, worker, service, followup_worker)
