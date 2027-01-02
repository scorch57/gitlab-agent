"""Work sources for the developer role (issues assigned to the agent)."""

from __future__ import annotations

import logging
import time
from typing import Any

from .config import Config
from .forge.base import Forge, Issue, MergeRequest
from .model_select import selector_for
from .spending import tracker_for
from .state import StateStore

log = logging.getLogger(__name__)


class IssueSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore, llm: Any = None, grouper: Any = None):
        self.cfg = config
        self.forge = forge
        self.state = state
        self.grouper = grouper              # finds the merge request an issue builds on; None = don't look
        self._waiting: dict[str, str] = {}  # issue -> why it waits, as last logged
        self.llm = llm                      # used to check the model gateway before retrying temporary failures

    def auto_retry(self, issues: list[Issue]) -> list[Issue]:
        """Take `agent::failed` off issues whose failure looked recoverable, once their wait is over.

        Uses the kind recorded when the issue failed (failures.json). Temporary failures are only retried once the
        model gateway answers again; until then they keep waiting without using up a retry. Returns the issues
        released for another attempt (their labels are updated in place, so they're picked up this poll).
        """
        from .failures import KIND_TEXT, SPEND, FailureLog, plan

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
            if rec.kind == SPEND and (tracker := tracker_for(self.cfg)) and not tracker.can_work(self.llm, self.cfg.agent.role):
                continue                                   # waits for the budget without using up a retry
            policy = getattr(R, rec.kind)
            try:
                self.forge.update_labels(issue, add=[], remove=[L.failed])
            except Exception:
                log.exception("Could not remove %s from %s for auto-retry", L.failed, issue.ref)
                continue
            issue.labels = [l for l in issue.labels if l != L.failed]
            rec.used[rec.kind] = used + 1
            rec.pending_retry = True
            failures.put(issue.ref, rec)
            try:
                self.forge.comment(issue, (
                    f"🔁 Retrying automatically (attempt {used + 1} of {policy.retries}): the last failure looked "
                    f"recoverable ({KIND_TEXT[rec.kind]}: {rec.reason or 'see above'})."))
            except Exception:
                log.exception("Could not post auto-retry comment on %s", issue.ref)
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

    def must_wait(self, issue: Issue, active: set[str], claimed_mrs: set[str] | None = None, *,
                  _out_mr: list[str] | None = None) -> bool:
        """Does the issue belong with an open merge request that can't be built on yet? It's left alone until then,
        and other issues go first. When a failed pipeline is the reason, the issue gets one comment saying so."""
        if self.grouper is None:
            return False
        try:
            home = self.grouper.find_home(issue)
        except Exception:
            log.exception("Could not check %s against open merge requests", issue.ref)
            return False
        why = home.wait if home else ""
        if home and not why and home.mr.ref in active:
            why = "I'm still working on it"
        if home and not home.stack and not why and claimed_mrs and home.mr.ref in claimed_mrs:
            why = "another issue is already being added to it"
        if not (home and why):
            self._waiting.pop(issue.ref, None)
            if home and not home.stack and _out_mr is not None:
                _out_mr.append(home.mr.ref)
            return False
        if self._waiting.get(issue.ref) != why:
            log.info("%s waits for %s: %s", issue.ref, home.mr.ref, why)
            self._waiting[issue.ref] = why
            p = home.mr.head_pipeline
            if p and p.status in ("failed", "canceled") and self.cfg.agent.post_status_comments:
                self._say_waiting(issue, home, why)
        return True

    def _say_waiting(self, issue: Issue, home: Any, why: str) -> None:
        mark = f"<!-- gitlab-agent-waiting mr={home.mr.iid} -->"
        try:
            me = self.forge.whoami().username
            if any(mark in n.body and n.author_username == me for n in self.forge.load_notes(issue, 100)):
                return
            self.forge.comment(issue, (
                f"⏸️ This belongs with {home.mr.web_url} ({home.reason}), and {why}. I'll start once that merge request "
                f"passes, instead of building the same foundation a second time.\n\n{mark}"))
        except Exception:
            log.exception("Could not comment on %s", issue.ref)

    def over_budget(self, issue: Issue) -> bool:
        """Would the issue probably need more than is left of the gateway's budget? It then waits for the next budget
        cycle, and what is left goes to follow-ups on open merge requests. The issue gets one comment per cycle."""
        tracker = tracker_for(self.cfg)
        if tracker is None or tracker.status.limit is None:
            return False
        model = None
        try:
            if selector := selector_for(self.cfg, self.llm):
                model = selector.select("developer.execute").model
            need = tracker.too_large_now("issue", issue.ref, model or self.cfg.llm.model)
        except Exception:
            log.exception("Could not compare %s with the model budget", issue.ref)
            return False
        status = tracker.status
        if need is None:
            self._waiting.pop(f"budget:{issue.ref}", None)
            return False
        if f"budget:{issue.ref}" not in self._waiting:
            why = f"it may need ${need:.2f} and {status.describe()}"
            self._waiting[f"budget:{issue.ref}"] = why
            log.info("%s waits for the next budget cycle: %s", issue.ref, why)
            if self.cfg.agent.post_status_comments:
                self._say_over_budget(issue, need, status)
        return True

    def _say_over_budget(self, issue: Issue, need: float, status: Any) -> None:
        mark = f"<!-- gitlab-agent-budget cycle={int(status.resets_at or 0)} -->"
        try:
            me = self.forge.whoami().username
            if any(mark in n.body and n.author_username == me for n in self.forge.load_notes(issue, 100)):
                return
            self.forge.comment(issue, (
                f"⏸️ This is probably too large for what's left of my model budget: work like this can cost up to about "
                f"${need:.2f}, and ${status.left:.2f} of ${status.limit:.2f} is left. I'll start it {status.resets()}, and "
                f"keep what's left for open merge requests.\n\n{mark}"))
        except Exception:
            log.exception("Could not comment on %s", issue.ref)

    def find_work(self, active: set[str], limit: int) -> list[Issue]:
        ready = []
        claimed_mrs: set[str] = set()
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
            ext_mr: list[str] = []
            if self.must_wait(issue, active, claimed_mrs, _out_mr=ext_mr) or self.over_budget(issue):
                continue
            claimed_mrs.update(ext_mr)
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
                self.state.clear_inflight(ref)
                if self.cfg.agent.post_status_comments:
                    try:
                        self.forge.comment(issue, "🔄 The agent restarted while working on this issue; it will be retried.")
                    except Exception:
                        log.exception("Could not post recovery comment on %s", ref)
            except Exception as exc:
                if getattr(exc, "response_code", None) == 404:
                    self.state.clear_inflight(ref)
                log.exception("Could not release claim on %s", ref)


class DeveloperSource:
    """Developer role work, in order of priority:

    1. failed pipelines on the agent's own open merge requests,
    2. other follow-ups on them (review feedback, comments),
    3. new issues. One that builds on an open merge request waits until that one's pipeline has passed.

    Within 1 and 2, a merge request goes before the ones stacked on it, and older ones go first.
    """

    def __init__(self, config: Config, forge: Forge, state: StateStore, llm: Any = None, grouper: Any = None):
        from .followup import FollowUpSource
        from .grouping import IssueGrouper

        self.cfg = config
        self.forge = forge
        self.llm = llm
        self.grouper = grouper or IssueGrouper(config, forge, llm)
        self.issues = IssueSource(config, forge, state, llm, self.grouper)
        self.followups = FollowUpSource(config, forge, state, queued_for=self.queued_for)

    def queued_for(self, mr: MergeRequest) -> list[Issue]:
        """Eligible issues that haven't been started yet and that grouping would put on `mr`'s branch.

        Asked before taking a draft out of draft, so related issues land before the review starts. Issues that will be
        stacked on it get their own merge request, so they don't hold it back.
        """
        if self.cfg.grouping.mode == "off" or (self.cfg.grouping.mode == "auto" and self.llm is None):
            return []
        queued = []
        try:
            pending = [i for i in self.forge.list_assigned_issues()
                       if i.project_id == mr.project_id and self.issues.is_eligible(i, set())[0]]
        except Exception:
            log.exception("Could not list queued issues for %s", mr.ref)
            return []
        for issue in pending:
            try:
                home = self.grouper.find_home(issue)
            except Exception:
                log.exception("Grouping check of %s against %s failed", issue.ref, mr.ref)
                continue
            if home and not home.stack and home.mr.ref == mr.ref:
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
