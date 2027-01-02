"""Finds the developer agent's own open merge requests that need another round of work.

An MR needs attention when, for its current head commit:
* the head pipeline **failed** and the agent hasn't already handled that pipeline, or
* a **review thread** is unresolved and its last note is from someone other than the agent, or
* a **general comment** from someone else is newer than the last comment the agent handled.

While the head pipeline is still running the MR is left alone, so pipeline results and review
feedback are handled together in one round.

All bookkeeping lives in GitLab: each follow-up note the agent posts carries a hidden marker
``<!-- gitlab-agent-followup action=… pipeline=… sha=… upto=… -->``. ``pipeline`` records which
pipeline was handled and ``upto`` the newest general-comment id that was taken into account.
Only markers in notes written by the agent user count.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, ClassVar

from ..config import Config
from ..forge.base import Discussion, DiscussionNote, Forge, MergeRequest, Pipeline
from ..grouping import BUSY_PIPELINE_STATUSES, not_ready
from ..review.prompts import MARKER_RX as REVIEW_MARKER_RX
from ..state import StateStore

log = logging.getLogger(__name__)

FOLLOWUP_MARKER_RX = re.compile(r"<!--\s*gitlab-agent-followup\s+([^>]*?)\s*-->")


REVIEW_LIMIT = "the automated review has had its rounds; what is left is for a person"


def parse_markers(body: str) -> list[dict[str, str]]:
    out = []
    for m in FOLLOWUP_MARKER_RX.finditer(body):
        out.append(dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv))
    return out


def followup_marker(**fields: object) -> str:
    return "<!-- gitlab-agent-followup " + " ".join(f"{k}={v}" for k, v in fields.items() if v not in (None, "")) + " -->"


@dataclass
class FollowUp:
    """A unit of follow-up work on one merge request."""

    TASKING_DIR: ClassVar[str] = "merge_requests"

    mr: MergeRequest
    pipeline: Pipeline | None = None                     # failed head pipeline that needs handling
    pipeline_actions: set[str] = field(default_factory=set)  # actions already taken on that pipeline
    failed_streak: int = 0                               # consecutive head commits with failed pipelines
    threads: list[Discussion] = field(default_factory=list)
    comments: list[DiscussionNote] = field(default_factory=list)
    conflict: bool = False      # GitLab can't merge it into its target; not yet tried on this commit
    conflict_tried: bool = False   # said in the note, so the same commit isn't tried again without an answer
    merged: str = ""            # what this round merged in locally; pushed together with the round's own changes
    unmet: str = ""             # acceptance criteria that merge broke, for the task
    settled: int = 0            # newest general comment that was dealt with and taken out of `comments`
    rebase_waiting: bool = False    # a rebase stopped at a question to a person, and this is the answer
    rebased_upto: int = 0       # newest request note id already rebased for (prevents repeat rebase loops)
    rebase_done: str = ""       # said in the task when a rebase was asked for along with other things
    base_conflict: str = ""     # newer commits of the branch below that couldn't be merged in, for the note and the task

    @property
    def ref(self) -> str:
        return self.mr.ref

    def mr_discussions(self, forge: Forge) -> list[Discussion]:
        """Everything said on the merge request, or what this round is about if that can't be loaded."""
        try:
            return forge.list_mr_discussions(self.mr)
        except Exception:
            log.warning("Could not load the discussions of %s", self.ref, exc_info=True)
            return self.threads

    def describe(self) -> str:
        bits = []
        if self.pipeline:
            bits.append(f"failed pipeline #{self.pipeline.id}")
        if self.conflict:
            bits.append(f"conflicts with {self.mr.target_branch}")
        if self.threads:
            bits.append(f"{len(self.threads)} open thread(s)")
        if self.comments:
            bits.append(f"{len(self.comments)} new comment(s)")
        return ", ".join(bits) or "nothing"


class FollowUpSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore,
                 queued_for: Callable[[MergeRequest], list[Any]] | None = None):
        self.cfg = config
        self.forge = forge
        self.state = state
        # Issues waiting to be started that will be added to this MR's branch (see grouping). The MR stays a
        # draft until they're in, so the reviewer doesn't review a commit that's about to change.
        self.queued_for = queued_for

    def recover(self) -> None:
        """Nothing to release: follow-up rounds don't claim anything and simply run again."""

    # ------------------------------------------------------------------ analysis
    def analyze(self, mr: MergeRequest, discussions: list[Discussion]) -> tuple[FollowUp | None, str]:
        F = self.cfg.followup
        me = self.forge.whoami()
        others_ignored = {me.username, *F.ignore_comment_authors}

        agent_markers = [m for d in discussions for n in d.notes
                         if n.author_username == me.username and not n.system for m in parse_markers(n.body)]
        upto = max((int(m["upto"]) for m in agent_markers if m.get("upto", "").isdigit()), default=0)

        p = mr.head_pipeline
        if p and p.sha == mr.sha and p.status in BUSY_PIPELINE_STATUSES:
            return None, f"pipeline #{p.id} is {p.status}"

        fu = FollowUp(mr=mr)
        if F.fix_failed_pipelines and p and p.sha == mr.sha and p.status == "failed":
            actions = {m.get("action", "") for m in agent_markers if m.get("pipeline") == str(p.id)}
            # A pipeline that was only retried and has failed again needs handling again.
            if actions <= {"retried"}:
                fu.pipeline, fu.pipeline_actions = p, actions

        notes = [n for d in discussions for n in d.notes if not n.system and n.author_username != me.username]
        reviews = [(n, m.group(2)) for n in notes if (m := REVIEW_MARKER_RX.search(n.body))]
        rounds = sum(n.id <= upto and verdict not in ("approved", "clean") for n, verdict in reviews)
        done_with = ({n.author_username for n, _v in reviews}      # the reviewer agent has had its rounds
                     if F.max_automated_review_rounds and rounds >= F.max_automated_review_rounds else set())
        left = 0
        if F.address_review_comments:
            for d in discussions:
                last = d.last_note
                if d.individual_note or not d.unresolved or not last:
                    continue
                if last.author_username in done_with:
                    left += 1
                elif last.author_username not in others_ignored:
                    fu.threads.append(d)
            for d in discussions:
                # Individual notes, plus non-resolvable multi-note discussions that aren't handled as threads above.
                if not d.individual_note and d.resolvable:
                    continue
                for n in d.notes:
                    if n.system or n.author_username in others_ignored or n.id <= upto:
                        continue
                    review = REVIEW_MARKER_RX.search(n.body)
                    if review and review.group(2) in ("approved", "clean"):
                        continue  # an automated approval needs no response
                    if n.author_username in done_with:
                        left += 1
                        continue
                    fu.comments.append(n)

        if F.resolve_conflicts and mr.has_conflicts and not self._idle(mr) and mr.source_project_id in (None, mr.project_id):
            tried = any(m.get("conflict") and m.get("sha") == mr.sha for m in agent_markers)
            fu.conflict = not tried or any(not REVIEW_MARKER_RX.search(n.body) for n in fu.comments)  # maybe the decision
        if not (fu.pipeline or fu.threads or fu.comments or fu.conflict):
            return None, REVIEW_LIMIT if left else "nothing to follow up"
        action_markers = [m for m in agent_markers if m.get("sha") == mr.sha and m.get("action")]
        fu.rebase_waiting = bool(action_markers and action_markers[-1].get("rebase"))
        fu.rebased_upto = max((int(m["rebased_upto"]) for m in agent_markers
                               if m.get("rebased_upto", "").isdigit()), default=0)
        if fu.pipeline:
            progress = {m["sha"] for m in agent_markers
                        if m.get("sha") and (m.get("action") == "updated"      # only merged the branch below in
                                             or m.get("fixes", "").isdigit() and int(m["fixes"]) > 0)}
            fu.failed_streak = self._failed_streak(mr, progress)
        return fu, fu.describe()

    def _failed_streak(self, mr: MergeRequest, progress_shas: set[str] | None = None) -> int:
        """Number of most recent distinct commits whose latest pipeline failed.

        A commit from which the agent pushed confirmed error fixes (`fixes=N` in its marker) ends the count:
        the commits after it are new attempts that started from measurable progress. That only applies
        to `followup.max_partial_fix_rounds` such commits in a row, so the count can't be reset forever.
        """
        latest_by_sha: dict[str, str] = {}
        for p in self.forge.list_mr_pipelines(mr):  # newest first
            latest_by_sha.setdefault(p.sha, p.status)
        failed = []
        for sha, status in latest_by_sha.items():
            if status != "failed":
                break
            failed.append(sha)
        progress_shas = progress_shas or set()
        if sum(sha in progress_shas for sha in failed) > self.cfg.followup.max_partial_fix_rounds:
            return len(failed)
        streak = 0
        for sha in failed:
            if sha in progress_shas:
                break
            streak += 1
        return streak

    # ------------------------------------------------------------------ human override
    def acknowledge_override(self, mr: MergeRequest) -> bool:
        """Say once that the agent has stopped (again after each time the label is removed and re-added)."""
        if not self.cfg.agent.post_status_comments:
            return False
        me = self.forge.whoami()
        mine = [m for d in self.forge.list_mr_discussions(mr) for n in d.notes
                if n.author_username == me.username and not n.system for m in parse_markers(n.body)]
        if mine and mine[-1].get("action") == "override":
            return False
        label = self.cfg.labels.human_override
        self.forge.comment_mr(mr, (
            f"### 🤖 Stopped: a human has taken over\n\n`{label}` is set, so I've stopped working on this merge "
            "request: no follow-up rounds, pushes, replies or draft/ready changes, and I won't add other issues to "
            f"its branch. Remove the label to hand it back to me.\n\n"
            + followup_marker(action="override", sha=mr.sha)))
        log.info("Acknowledged the human override on %s", mr.ref)
        return True

    # ------------------------------------------------------------------ automated review limit
    def acknowledge_review_limit(self, mr: MergeRequest, discussions: list[Discussion]) -> bool:
        """Say once that what the reviewer agent still raises is left to a person."""
        if not self.cfg.agent.post_status_comments:
            return False
        me = self.forge.whoami()
        if any(m.get("action") == "review_limit" for d in discussions for n in d.notes
               if n.author_username == me.username and not n.system for m in parse_markers(n.body)):
            return False
        n = self.cfg.followup.max_automated_review_rounds
        self.forge.comment_mr(mr, (
            f"### 🤖 Left for a person\n\nI've answered {n} rounds of automated review on this merge request, so I'm not "
            "starting another one. Someone should decide whether the points that are still open matter. If I should "
            "work on one, say so in a comment: I still act on people's comments and on failed pipelines.\n\n"
            + followup_marker(action="review_limit", sha=mr.sha)))
        log.info("Left the rest of the automated review of %s to a person", mr.ref)
        return True

    # ------------------------------------------------------------------ draft -> ready
    def mark_ready_if_green(self, mr: MergeRequest, discussions: list[Discussion]) -> bool:
        """Take a draft MR out of draft once its head commit's pipeline passed and nothing is left to do.

        Called only when `analyze` found no follow-up work. Skipped when the agent asked for help or
        gave up on this commit (a human needs to look first), or already marked this commit ready.
        """
        if not (self.cfg.followup.mark_ready_when_pipeline_passes and mr.draft) or mr.has_conflicts:
            return False
        p = mr.head_pipeline
        if not (p and p.sha == mr.sha and p.status == "success"):
            return False
        me = self.forge.whoami()
        mine = [m for d in discussions for n in d.notes
                if n.author_username == me.username and not n.system for m in parse_markers(n.body)]
        if any(m.get("sha") == mr.sha and m.get("action") in ("ready", "gave_up", "error", "limit") for m in mine):
            return False
        queued = self.queued_for(mr) if self.queued_for else []
        if queued:
            log.info("Keeping %s as a draft: related issue(s) %s will be added to it first", mr.ref,
                     ", ".join(i.ref for i in queued))
            return False
        title = self.forge.mark_mr_ready(mr)
        self.forge.comment_mr(mr, (f"### 🤖 Ready for review\n\n[Pipeline #{p.id}]({p.web_url}) passed for "
                                   f"{mr.sha[:8]}, so I've marked this merge request as ready for review.\n\n"
                                   + followup_marker(action="ready", pipeline=p.id, sha=mr.sha)))
        log.info("Marked %s ready for review (pipeline #%s passed): %s", mr.ref, p.id, title)
        return True

    # ------------------------------------------------------------------ work source
    def find_work(self, active: set[str], limit: int) -> list[FollowUp]:
        """Merge requests that need a round, failed pipelines first (see `_by_priority`)."""
        if not self.cfg.followup.enabled:
            return []
        prefix = self.cfg.submission.branch_prefix
        ready: list[FollowUp] = []
        mine = self.forge.list_my_open_merge_requests()
        for summary in mine:
            if summary.ref in active or not summary.source_branch.startswith(prefix):
                continue
            if self.cfg.labels.human_override in summary.labels:
                log.debug("Skipping %s: %s is set", summary.ref, self.cfg.labels.human_override)
                try:
                    self.acknowledge_override(summary)
                except Exception:
                    log.exception("Could not acknowledge the human override on %s", summary.ref)
                continue
            try:
                mr = self.forge.get_merge_request(summary.project_id, summary.iid)
                discussions = self.forge.list_mr_discussions(mr)
                fu, why = self.analyze(mr, discussions)
            except Exception:
                log.exception("Could not inspect %s for follow-up work", summary.ref)
                continue
            if fu is None:
                log.debug("No follow-up for %s: %s", mr.ref, why)
                try:
                    if why == REVIEW_LIMIT:
                        self.acknowledge_review_limit(mr, discussions)
                    self.mark_ready_if_green(mr, discussions)
                except Exception:
                    log.exception("Could not mark %s ready for review", mr.ref)
                continue
            try:
                if self._base_not_ready(fu, mine, active):
                    continue
            except Exception:
                log.exception("Could not check base merge request for %s", mr.ref)
                continue
            ready.append(fu)
        ready = self._by_priority(ready, mine)
        by_branch = {(m.project_id, m.source_branch): m for m in mine}
        picked: list[FollowUp] = []
        picked_refs: set[str] = set()
        later: list[FollowUp] = []
        for fu in ready:
            below = by_branch.get((fu.mr.project_id, fu.mr.target_branch))
            if below is not None and (below.ref in active or (fu.conflict and below.ref in picked_refs)):
                later.append(fu)
                continue
            if len(picked) < limit:
                picked.append(fu)
                picked_refs.add(fu.ref)
            else:
                later.append(fu)
        for fu in picked:
            log.info("Follow-up needed on %s: %s", fu.ref, fu.describe())
        if later:
            log.info("Follow-up needed later on %s", ", ".join(fu.ref for fu in later))
        return picked

    def _idle(self, mr: MergeRequest) -> bool:
        days = self.cfg.followup.conflict_max_idle_days
        try:
            changed = datetime.fromisoformat(mr.updated_at.replace("Z", "+00:00"))
            return bool(days) and datetime.now(timezone.utc) - changed > timedelta(days=days)
        except (ValueError, TypeError):
            return True                     # unknown: leave it alone

    def _base_not_ready(self, fu: FollowUp, mine: list[MergeRequest], active: set[str] | None = None) -> bool:
        """A conflict with a merge request below that is about to change is left until that one is ready; True if that was
        all there was to do."""
        below = next((m for m in mine if (m.project_id, m.source_branch) == (fu.mr.project_id, fu.mr.target_branch)), None)
        if below is None:
            return False
        if active and below.ref in active:
            log.info("%s waits for %s, which is currently active", fu.ref, below.ref)
            return True
        if not fu.conflict:
            return False
        why = not_ready(self.cfg, self.forge.get_merge_request(below.project_id, below.iid))
        if why:
            log.info("%s conflicts with %s; waiting, because %s", fu.ref, below.ref, why)
            fu.conflict = False
        return not (fu.conflict or fu.pipeline or fu.threads or fu.comments)

    @staticmethod
    def _by_priority(ready: list[FollowUp], mine: list[MergeRequest]) -> list[FollowUp]:
        """Failed pipelines before review feedback; then a merge request before those stacked on it; then oldest first."""
        by_branch = {(m.project_id, m.source_branch): m for m in mine}

        def depth(mr: MergeRequest) -> int:
            seen, m = {mr.ref}, by_branch.get((mr.project_id, mr.target_branch))
            while m is not None and m.ref not in seen:
                seen.add(m.ref)
                m = by_branch.get((m.project_id, m.target_branch))
            return len(seen)

        return sorted(ready, key=lambda fu: (0 if fu.pipeline else 1 if fu.threads or fu.comments else 2, depth(fu.mr), fu.mr.iid))
