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

import re
from typing import Any

from ..config import Config
from ..forge.base import Forge, MergeRequest
from ..learning import LearningStore, Reflector, is_agent_note, trusted
from ..state import StateStore
from .prompts import MARKER_RX

log = logging.getLogger(__name__)


class ReviewSource:
    def __init__(self, config: Config, forge: Forge, state: StateStore, llm: Any = None):
        self.cfg = config
        self.forge = forge
        self.state = state
        self.llm = llm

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

    # ------------------------------------------------------------------ reflection
    def reflect_on_human_comments(self, summaries: list[MergeRequest], me: Any) -> int:
        """Learning step: on merge requests this reviewer has reviewed, compare new human comments with its own
        findings and add what it missed to its review checklist (learning.md). Returns how many were reflected on.

        Cheap when nothing changed: a merge request's discussions are only loaded when its `updated_at` moved.
        """
        L, rv, sel = self.cfg.learning, self.cfg.review, self.cfg.selection
        llm = getattr(self, "llm", None)
        if not (L.enabled and llm is not None):
            return 0
        store = LearningStore(self.cfg)
        done = 0
        for mr in summaries:
            if done >= L.max_reflections_per_poll:
                break
            labels = set(mr.labels)
            if (mr.author_id == me.id or mr.author_username in rv.skip_authors
                    or (rv.skip_drafts and mr.draft) or self.cfg.labels.human_override in labels
                    or any(l not in labels for l in sel.required_labels)
                    or any(l in labels for l in sel.exclude_labels)):
                continue
            key = f"reviewer:{mr.ref}"
            seen = store.seen(key) or {}
            if seen.get("updated_at") == mr.updated_at:
                continue
            try:
                discussions = self.forge.list_mr_discussions(mr)
            except Exception:
                log.warning("Could not load discussions of %s for reflection", mr.ref, exc_info=True)
                continue
            notes = [n for d in discussions for n in d.notes]
            if not any(n.author_username == me.username and MARKER_RX.search(n.body) for n in notes):
                continue                       # not reviewed yet: nothing to compare with
            upto = int(seen.get("upto") or 0)
            own, human = [], []
            for d in discussions:
                first = d.notes[0] if d.notes else None
                if not first or first.system:
                    continue
                if first.author_username == me.username:
                    body = re.sub(r"\s*<sub>.*?</sub>\s*$", "", first.body, flags=re.S).strip()
                    pos = first.position or {}
                    where = f"`{pos.get('new_path')}:{pos.get('new_line')}` " if pos.get("new_path") else ""
                    own.append(f"- {where}{body[:1500]}")
                elif (first.id > upto and not is_agent_note(first.body) and trusted(first.author_username, self.cfg)):
                    pos = first.position or {}
                    where = f" on `{pos.get('new_path')}:{pos.get('new_line')}`" if pos.get("new_path") else ""
                    human.append(f"@{first.author_username}{where}: {first.body.strip()}")
            next_seen = {"updated_at": mr.updated_at, "upto": max([upto] + [n.id for n in notes])}
            if not human:
                store.set_seen(key, next_seen)
                continue
            context = (f"Merge request {mr.ref}: {mr.title}\n\nThe automated reviewer's own findings on it:\n"
                       + ("\n".join(own) or "(none: it found nothing to raise)"))
            reflector = Reflector(self.cfg, llm, store)
            reflector.reflect("reviewer", mr.project_path, human, context, source=mr.ref)
            if reflector.last_ok:
                store.set_seen(key, next_seen)
                done += 1
        return done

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
        summaries = self.forge.list_open_merge_requests()
        try:
            self.reflect_on_human_comments(summaries, me)
        except Exception:
            log.warning("Learning from human comments failed", exc_info=True)
        for summary in summaries:
            why = self._cheap_skip(summary, active, me.id)
            if why:
                log.debug("Skipping %s: %s", summary.ref, why)
                continue
            try:
                mr = self.forge.get_merge_request(summary.project_id, summary.iid)  # pipeline + diff refs
                why = self._pipeline_skip(mr)
                if not why and (not mr.diff_refs or not mr.diff_refs.get("base_sha")
                                or not mr.diff_refs.get("start_sha") or mr.diff_refs.get("head_sha") != mr.sha):
                    why = "diff not ready"
                if why:
                    log.debug("Skipping %s: %s", mr.ref, why)
                    continue
                mr.notes = self.forge.load_mr_notes(mr)
            except Exception:
                log.exception("Could not inspect %s for review", summary.ref)
                continue
            if any(n.author_username == me.username and (m := MARKER_RX.search(n.body)) and m.group(1) == mr.sha
                   for n in mr.notes):
                self.state.set_reviewed(mr.ref, mr.sha)
                log.debug("Skipping %s: head commit already reviewed (marker)", mr.ref)
                continue
            ready.append(mr)
            if len(ready) >= limit:
                break
        return ready
