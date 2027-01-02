"""Work source for the project manager: decides which goals need a planning cycle."""

from __future__ import annotations

import logging
from typing import Any

from ..config import Config
from ..forge.base import Issue, MergeRequest
from ..grouping import implements, not_ready, stacking_on, top_of
from ..state import StateStore
from .answers import Question, find_questions
from .duplicates import DuplicateReview, find_reviews
from .prompts import approval_request
from .goals import Goal, ManagerState, depends_on, fingerprint, load_goals, now

log = logging.getLogger(__name__)


def permission_reviewers(cfg: Config, forge: Any, project_id: int | str) -> tuple[list[int], list[str]]:
    """Who reviews an issue that needs permission to adapt existing tests: the configured users, else the project's
    maintainers (never the agents themselves). Returns (user ids, usernames)."""
    m = cfg.manager
    skip = {u.lstrip("@").lower() for u in m.assign_to}
    try:
        if m.test_permission_reviewers:
            names = [u.lstrip("@") for u in m.test_permission_reviewers]
            ids = forge.user_ids(names)
            return (ids, names) if ids else ([], [])
        me = forge.whoami().username.lower()
        found = [(i, n) for i, n in forge.project_maintainers(project_id) if n.lower() not in skip | {me}]
    except Exception:
        log.exception("Could not look up who may approve test changes")
        return [], []
    found = found[:m.max_permission_reviewers]
    return [i for i, _ in found], [n for _, n in found]


class ManagerSource:
    def __init__(self, config: Config, forge: Any, state: StateStore):
        self.cfg = config
        self.forge = forge
        self.state = state
        self.store = ManagerState(config.agent.state_dir / "manager.json")
        self._assignees: list[int] | None = None

    def recover(self) -> None:
        if not self.cfg.manager.projects:
            log.warning("agent.role is manager but manager.projects is empty: there is nothing to manage")

    def assignee_ids(self) -> list[int]:
        if self._assignees is None:
            self._assignees = self.forge.user_ids(self.cfg.manager.assign_to) if self.cfg.manager.assign_to else []
        return self._assignees

    # ------------------------------------------------------------------ dependencies
    def release_unblocked(self, issues: list[Issue]) -> list[Issue]:
        """Issues created with open dependencies wait unassigned under the blocked label. Hand each one to
        the assignees once every issue it depends on is closed or, with stacking, is implemented by an open merge
        request of the developers that is ready to be built on. Cheap: no model call."""
        m, released = self.cfg.manager, []
        mrs: list[MergeRequest] | None = None
        by_iid = {i.iid: i for i in issues}
        for issue in issues:
            if issue.state != "opened" or m.blocked_label not in issue.labels:
                continue
            if self.cfg.labels.human_override in issue.labels:
                continue
            deps = depends_on(issue)
            if not deps:
                continue
            waiting = [d for d in deps if d in by_iid and by_iid[d].state != "closed"]
            base = None
            if waiting:
                if not stacking_on(self.cfg):
                    continue
                try:
                    if mrs is None:
                        mrs = self._developer_mrs(issue.project_id)
                    base = self._base_for(waiting, mrs)
                except Exception:
                    log.exception("Could not check the merge requests %s depends on", issue.ref)
                if base is None:
                    continue
            try:
                ids = list(self.assignee_ids())
                reviewers: list[str] = []
                if self.cfg.labels.awaiting_test_permission in issue.labels:
                    rids, reviewers = permission_reviewers(self.cfg, self.forge, issue.project_id)
                    ids += [i for i in rids if i not in ids]
                if ids:
                    self.forge.assign_issue(issue, ids)
                self.forge.update_labels(issue, add=[], remove=[m.blocked_label])
                issue.labels = [l for l in issue.labels if l != m.blocked_label]
                issue.assignees = list(m.assign_to) + reviewers
                text = ((f"🤖 The work this one depends on is in {base.web_url}, which is ready to be built on, so this "
                         "can start as a merge request stacked on it." if base else
                         "🤖 Every issue this one depends on is closed, so it's ready to be worked.") +
                        (f" Assigned to {', '.join('@' + u.lstrip('@') for u in m.assign_to)}." if m.assign_to else ""))
                if reviewers:
                    text += ("\n\n" + approval_request(self.cfg, reviewers))
                self.forge.comment(issue, text)
                released.append(issue)
                log.info("%s: %s; released", issue.ref, f"can be stacked on {base.ref}" if base else "dependencies closed")
            except Exception:
                log.exception("Could not release %s", issue.ref)
        return released

    def _developer_mrs(self, project_id: int) -> list[MergeRequest]:
        """The project's open merge requests that a developer agent could stack on: its own."""
        team = {u.lstrip("@").lower() for u in self.cfg.manager.assign_to}
        return [mr for mr in self.forge.list_open_merge_requests(project=project_id)
                if mr.project_id == project_id and mr.author_username.lower() in team
                and mr.source_branch.startswith(self.cfg.submission.branch_prefix)]

    def _base_for(self, deps: list[int], mrs: list[MergeRequest]) -> MergeRequest | None:
        """The merge request that has the work of all these issues and is ready to be built on, or None."""
        found = [next((mr for mr in mrs if d in implements(mr)), None) for d in deps]
        if None in found:
            return None
        top = top_of({mr.iid: mr for mr in found}.values(), mrs)
        if top is None:
            return None
        mr = self.forge.get_merge_request(top.project_id, top.iid)
        return None if not_ready(self.cfg, mr) else mr

    # ------------------------------------------------------------------ discovery
    def scan(self, project: str | int) -> tuple[list[Goal], list[Issue]]:
        goals = load_goals(self.cfg, self.forge, project)
        if not goals:
            return [], []
        issues = self.forge.list_project_issues(goals[0].project_id, state="all")
        return goals, issues

    def find_work(self, active: set[str], limit: int) -> list[Goal | Question | DuplicateReview]:
        """Goals due for a planning cycle; before those the developer's open questions, because it is waiting for them,
        and possible duplicates, so that planning sees a clean list."""
        ready: list[Goal] = []
        questions: list[Question] = []
        reviews: list[DuplicateReview] = []
        me = self.forge.whoami().username
        t = now()
        for project in self.cfg.manager.projects:
            try:
                goals, issues = self.scan(project)
            except Exception:
                log.exception("Could not read the goals of %s", project)
                continue
            if not goals:
                log.info("%s: no goal (no %s and no active milestone with a description)", project,
                         self.cfg.manager.goal_file)
                continue
            self.release_unblocked(issues)
            try:
                questions += [q for q in find_questions(self.cfg, self.forge, self.store, goals, issues)
                              if q.ref not in active]
            except Exception:
                log.exception("Could not look for questions in %s", project)
            asked = {q.ref for q in questions}
            reviews += [r for r in find_reviews(self.cfg, self.store, goals, issues) if r.ref not in active | asked]
            for goal in goals:
                if goal.ref in active:
                    continue
                status = next((i for i in issues if goal.is_status_issue(i, me)), None)
                if status and self.cfg.labels.human_override in status.labels:
                    log.info("%s: paused (%s on the status issue %s)", goal.ref, self.cfg.labels.human_override,
                             status.ref)
                    continue
                why = self.store.due(goal.state_key, fingerprint(goal, issues, status, me=me), t, self.cfg)
                if why:
                    log.info("%s: planning cycle due (%s)", goal.ref, why)
                    ready.append(goal)
        return [*questions, *reviews, *ready][:limit]

    def goal(self, project: str | int, iid: int) -> Goal | None:
        """For ``gitlab-agent process <project> <iid>``: 0 = the project goal, otherwise a milestone iid."""
        return next((g for g in load_goals(self.cfg, self.forge, project) if g.iid == iid), None)
