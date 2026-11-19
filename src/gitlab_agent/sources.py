"""Work sources for the developer role (issues assigned to the agent)."""

from __future__ import annotations

import logging

from .config import Config
from .forge.base import Forge, Issue
from .state import StateStore

log = logging.getLogger(__name__)


class IssueSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore):
        self.cfg = config
        self.forge = forge
        self.state = state

    def is_eligible(self, issue: Issue, active: set[str]) -> tuple[bool, str]:
        L, sel = self.cfg.labels, self.cfg.selection
        labels = set(issue.labels)
        state = labels & set(L.state_labels())
        if state:
            return False, f"has state label {sorted(state)}"
        missing = [l for l in sel.required_labels if l not in labels]
        if missing:
            return False, f"missing required labels {missing}"
        excluded = [l for l in sel.exclude_labels if l in labels]
        if excluded:
            return False, f"has excluded labels {excluded}"
        if issue.ref in active:
            return False, "already running"
        return True, ""

    def find_work(self, active: set[str], limit: int) -> list[Issue]:
        ready = []
        for issue in self.forge.list_assigned_issues():
            ok, why = self.is_eligible(issue, active)
            if not ok:
                log.debug("Skipping %s: %s", issue.ref, why)
                continue
            ready.append(issue)
            if len(ready) >= limit:
                break
        return ready

    def recover(self) -> None:
        """Release claims left behind by a previous run of this deployment that was killed mid-task."""
        for ref, info in self.state.inflight().items():
            log.warning("Releasing stale claim on %s from a previous run", ref)
            try:
                issue = self.forge.get_issue(info["project_id"], info["iid"])
                self.forge.update_labels(issue, add=[], remove=[self.cfg.labels.in_progress])
                if self.cfg.agent.post_status_comments:
                    self.forge.comment(issue, "🔄 The agent restarted while working on this issue; it will be retried.")
            except Exception:
                log.exception("Could not release claim on %s", ref)
            self.state.clear_inflight(ref)


class DeveloperSource:
    """Developer role work: follow-ups on the agent's own open MRs first, then new issues.

    Finishing in-flight merge requests (failed pipelines, review feedback) takes priority over
    starting new work, so one issue's MR is driven to green before the next issue starts.
    """

    def __init__(self, config: Config, forge: Forge, state: StateStore):
        from .followup import FollowUpSource

        self.issues = IssueSource(config, forge, state)
        self.followups = FollowUpSource(config, forge, state)

    def recover(self) -> None:
        self.issues.recover()
        self.followups.recover()

    def find_work(self, active: set[str], limit: int) -> list:
        items: list = []
        try:
            items = self.followups.find_work(active, limit)
        except Exception:
            log.exception("Failed to check merge requests for follow-up work")
        if len(items) < limit:
            items += self.issues.find_work(active | {i.ref for i in items}, limit - len(items))
        return items
