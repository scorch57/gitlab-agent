"""Work sources for the developer role (issues assigned to the agent)."""

from __future__ import annotations

import logging
import time
from typing import Any

from .config import Config
from .forge.base import Forge, Issue, MergeRequest
from .state import StateStore

log = logging.getLogger(__name__)


class IssueSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore, llm: Any = None):
        self.cfg = config
        self.forge = forge
        self.state = state
        self.llm = llm                      # used to check the model gateway before retrying temporary failures

    def auto_retry(self, issues: list[Issue]) -> list[Issue]:
        """Take `agent::failed` off issues whose failure looked recoverable, once their wait is over.

        Uses the kind recorded when the issue failed (failures.json). Temporary failures are only retried once the
        model gateway answers again; until then they keep waiting without using up a retry. Returns the issues
        released for another attempt (their labels are updated in place, so they're picked up this poll).
        """
        from .failures import KIND_TEXT, FailureLog, plan

        R, L = self.cfg.auto_retry, self.cfg.labels
        if not R.enabled:
            return []
        failures = FailureLog(self.cfg.agent.state_dir)
        released: list[Issue] = []
        gateway_up: bool | None = None
        for issue in issues:
            if L.failed not in issue.labels or L.human_override in issue.labels:
                continue
            rec = failures.get(issue.ref)
            if rec is None or rec.pending_retry:
                continue                                   # no recorded reason (older failure), or already released
            used = rec.used.get(rec.kind, 0)
            will_retry, wait = plan(R, rec.kind, used)
            if not will_retry or time.time() < rec.at + wait * 60:
                continue
            if rec.kind == "temporary" and R.check_services_first and self.llm is not None:
                if gateway_up is None:
                    gateway_up = self.llm.reachable()
                if not gateway_up:
                    log.info("Not retrying %s yet: the model gateway still isn't answering", issue.ref)
                    continue
            policy = getattr(R, rec.kind)
            rec.used[rec.kind] = used + 1
            rec.pending_retry = True
            failures.put(issue.ref, rec)
            self.forge.update_labels(issue, add=[], remove=[L.failed])
            issue.labels = [l for l in issue.labels if l != L.failed]
            self.forge.comment(issue, (
                f"🔁 Retrying automatically (attempt {used + 1} of {policy.retries}): the last failure looked "
                f"recoverable ({KIND_TEXT[rec.kind]}: {rec.reason or 'see above'})."))
            log.info("Auto-retrying %s (%s, attempt %d of %d)", issue.ref, rec.kind, used + 1, policy.retries)
            released.append(issue)
        return released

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
        if L.awaiting_test_permission in labels and L.allow_test_changes not in labels:
            return False, f"waiting for a maintainer to add `{L.allow_test_changes}`"
        if issue.ref in active:
            return False, "already running"
        return True, ""

    def find_work(self, active: set[str], limit: int) -> list[Issue]:
        ready = []
        issues = self.forge.list_assigned_issues()
        try:
            self.auto_retry(issues)
        except Exception:
            log.exception("Automatic retry check failed")
        for issue in issues:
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

    def __init__(self, config: Config, forge: Forge, state: StateStore, llm: Any = None):
        from .followup import FollowUpSource

        self.cfg = config
        self.forge = forge
        self.llm = llm
        self.issues = IssueSource(config, forge, state, llm)
        self.followups = FollowUpSource(config, forge, state, queued_for=self.queued_for)
        self._grouping_cache: dict[tuple[str, str, str], bool] = {}

    def queued_for(self, mr: MergeRequest) -> list[Issue]:
        """Eligible issues that haven't been started yet and that grouping would put on `mr`'s branch.

        Asked before taking a draft out of draft, so related issues land before the review starts. Each
        decision is cached per (issue, MR head commit): a poll doesn't repeat the model call, a new commit does.
        """
        if self.cfg.grouping.mode == "off" or (self.cfg.grouping.mode == "auto" and self.llm is None):
            return []
        from .grouping import IssueGrouper

        grouper = IssueGrouper(self.cfg, self.forge, self.llm)
        queued = []
        try:
            pending = [i for i in self.forge.list_assigned_issues()
                       if i.project_id == mr.project_id and self.issues.is_eligible(i, set())[0]]
        except Exception:
            log.exception("Could not list queued issues for %s", mr.ref)
            return []
        for issue in pending:
            key = (issue.ref, mr.ref, mr.sha)
            if key not in self._grouping_cache:
                try:
                    home = grouper.find_home(issue)
                    self._grouping_cache[key] = bool(home and home.mr.project_id == mr.project_id
                                                     and home.mr.iid == mr.iid)
                except Exception:
                    log.exception("Grouping check of %s against %s failed", issue.ref, mr.ref)
                    self._grouping_cache[key] = False
            if self._grouping_cache[key]:
                queued.append(issue)
        return queued

    def recover(self) -> None:
        from .progress import salvage

        try:
            salvage(self.cfg, self.forge, self.issues.state)
        except Exception:
            log.exception("Could not check for unfinished work left by a previous run")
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
