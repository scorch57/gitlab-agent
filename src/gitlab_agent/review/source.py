"""Finds merge requests that are ready for an automated review.

A merge request is ready when:
* it is open and visible to the agent user (``scope=all``, or the projects in ``selection.projects``),
* it isn't authored by the agent itself or a skipped author, passes label filters (and draft filter),
* its head commit hasn't been reviewed by this agent yet, and
* the head pipeline ran **for the current head commit** and has a status in ``review.pipeline_statuses``.

"Already reviewed" is recorded in GitLab itself: the agent's review note carries a hidden marker
with the reviewed commit sha. Only markers in notes written by the agent user count, so nobody
else can suppress a review by pasting one. A local cache avoids re-reading notes every poll.
"""

from __future__ import annotations

import logging

from ..config import Config
from ..forge.base import Forge, MergeRequest
from ..state import StateStore
from .prompts import MARKER_RX

log = logging.getLogger(__name__)


class ReviewSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore):
        self.cfg = config
        self.forge = forge
        self.state = state

    def recover(self) -> None:
        """Nothing to release: reviews don't claim anything, and unfinished ones simply run again."""

    def _cheap_skip(self, mr: MergeRequest, active: set[str], me_id: int) -> str | None:
        rv, sel = self.cfg.review, self.cfg.selection
        if mr.ref in active:
            return "already running"
        if mr.author_id == me_id:
            return "authored by the agent"
        if mr.author_username in rv.skip_authors:
            return "author is skipped"
        if rv.skip_drafts and mr.draft:
            return "draft"
        labels = set(mr.labels)
        if self.cfg.labels.human_override in labels:
            return "a human has taken over"
        if any(l not in labels for l in sel.required_labels):
            return "missing required label"
        if any(l in labels for l in sel.exclude_labels):
            return "excluded label"
        if mr.sha and self.state.reviewed_sha(mr.ref) == mr.sha:
            return "head commit already reviewed"
        return None

    def _pipeline_skip(self, mr: MergeRequest) -> str | None:
        rv = self.cfg.review
        p = mr.head_pipeline
        if p is None:
            return None if not rv.require_pipeline else "no pipeline yet"
        if p.sha != mr.sha:
            return f"pipeline is for {p.sha[:8]}, head is {mr.sha[:8]}"
        if p.status not in rv.pipeline_statuses:
            return f"pipeline status {p.status}"
        return None

    def find_work(self, active: set[str], limit: int) -> list[MergeRequest]:
        me = self.forge.whoami()
        ready: list[MergeRequest] = []
        for summary in self.forge.list_open_merge_requests():
            why = self._cheap_skip(summary, active, me.id)
            if why:
                log.debug("Skipping %s: %s", summary.ref, why)
                continue
            mr = self.forge.get_merge_request(summary.project_id, summary.iid)  # pipeline + diff refs
            why = self._pipeline_skip(mr)
            if not why and (not mr.diff_refs or mr.diff_refs.get("head_sha") != mr.sha):
                why = "diff not ready"
            if why:
                log.debug("Skipping %s: %s", mr.ref, why)
                continue
            mr.notes = self.forge.load_mr_notes(mr)
            if any(n.author_username == me.username and (m := MARKER_RX.search(n.body)) and m.group(1) == mr.sha
                   for n in mr.notes):
                self.state.set_reviewed(mr.ref, mr.sha)
                log.debug("Skipping %s: head commit already reviewed (marker)", mr.ref)
                continue
            ready.append(mr)
            if len(ready) >= limit:
                break
        return ready
