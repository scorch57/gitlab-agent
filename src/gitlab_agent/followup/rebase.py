"""A person asks for the branch to be rebased ("rebase this now that the upstream merge request has been merged").

That is a task of its own, and git does it, not the model: the model has no way to rewrite the branch, so asked to it could
only refuse or look for something else to do.

The usual reason is a merge request that was stacked on another one which was then squash-merged. The branch still has the
original commits of the one below, the target has the same work as one new commit, and git takes them for two unrelated
changes to the same lines. So only what this merge request added itself is put on the target (`GitWorkspace.start_rebase`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..decisions import Decider, predicate
from ..forge.base import Discussion, DiscussionNote, MergeRequest
from ..learning import is_agent_note, trusted

# Cheap first look, so that ordinary comments don't cost a question to the decision model.
_MAYBE = re.compile(r"\brebas\w*|\bsquash|\bup[ -]to[ -]date\b|\b(?:update|sync|bring|merge|pull)\b[^.\n]{0,60}"
                    r"\b(?:branch|main|master|target|upstream|base|latest)\b", re.I)
# Without an answer from the decision model only the plain request counts.
_PLAIN = re.compile(r"^(?:(?:please|can you|could you|now|ok|okay|and|then)[\s,]+)*rebase\b(?![^.\n]*\?\s*\w)", re.I)
_MENTION = re.compile(r"^\s*(?:@[\w.-]+[\s,:]*)+")


@dataclass
class Asked:
    """Who asked for a rebase in this round, and whether they asked for something else in the same breath."""
    threads: list[Discussion] = field(default_factory=list)          # only the rebase: settled by doing it
    comments: list[DiscussionNote] = field(default_factory=list)
    mixed: bool = False                                              # one that wants more stays open for the round
    mixed_ids: list[int] = field(default_factory=list)               # newest note IDs of mixed rebase requests

    def __bool__(self) -> bool:
        return bool(self.threads or self.comments or self.mixed)

    def max_note_id(self) -> int:
        ids = list(self.mixed_ids) + [c.id for c in self.comments]
        for d in self.threads:
            if d.last_note:
                ids.append(d.last_note.id)
        return max(ids, default=0)


def from_person(d: Discussion) -> bool:
    """Whether a person had the last word in the thread. The reviewer agent's later notes in its own threads aren't marked."""
    last, first = d.last_note, d.notes[0] if d.notes else None
    return bool(last and first) and not is_agent_note(last.body) and \
        not (is_agent_note(first.body) and last.author_username == first.author_username)


def _last_words(d: Discussion, me: str) -> str:
    """What people said in the thread since the agent last answered."""
    said: list[str] = []
    for n in d.notes:
        if n.system:
            continue
        said = [] if n.author_username == me else [*said, n.body]
    return "\n\n".join(said).strip()


def asked(decider: Decider, cfg: Any, me: str, mr: MergeRequest, threads: list[Discussion],
          comments: list[DiscussionNote], waiting: bool = False) -> Asked:
    """`waiting`: an earlier rebase stopped at a question, so whatever people say now is the answer to it."""
    out = Asked()
    if not cfg.followup.rebase_on_request:
        return out
    items: list[tuple[Any, str, bool]] = [(d, _last_words(d, me), True) for d in threads
                                          if from_person(d) and trusted(d.last_note.author_username, cfg)]
    items += [(c, c.body.strip(), False) for c in comments if not is_agent_note(c.body) and trusted(c.author_username, cfg)]
    if waiting and items:
        # Contradiction questions are posted as general MR comments; don't sweep unrelated review threads into settle().
        out.comments = [x for x, _text, is_thread in items if not is_thread]
        if not out.comments:
            out.threads = [x for x, text, is_thread in items if is_thread and (_MAYBE.search(text) or len(items) == 1)]
        return out
    items = [(x, _MENTION.sub("", text), t) for x, text, t in items if _MAYBE.search(text)]
    if not items:
        return out
    questions = []
    for i, (_x, text, _t) in enumerate(items):
        questions += [
            predicate(f"rebase_{i}", f"Someone wrote on this merge request: «{text[:1500]}». Do they ask the developer to rebase "
                      f"the branch or bring it up to date with `{mr.target_branch}` now?",
                      true="it asks for that to be done, whatever reason it gives",
                      false="it only mentions or explains a rebase or merge, asks not to do it, says it is done, or asks for "
                            "something else"),
            predicate(f"more_{i}", f"Someone wrote on this merge request: «{text[:1500]}». Besides rebasing or updating the "
                      "branch, do they also ask for a change to the code, the tests or the documents, or ask a question?",
                      true="there is a second request or a question the developer has to deal with",
                      false="the rebase or update is all they ask for; a reason for it is not a second request")]
    result = decider.ask(f"# Merge request {mr.ref}: {mr.title}", questions, purpose="followup.rebase_request", ref=mr.ref)

    def answer(name: str) -> float | None:
        a = result.get(name) if result else None
        return None if a is None or a.unusable else a.probability

    for i, (x, text, is_thread) in enumerate(items):
        wants, more = answer(f"rebase_{i}"), answer(f"more_{i}")
        if not (_PLAIN.search(text) if wants is None else wants >= 0.5):
            continue
        if (len(text) > 200 or "\n" in text) if more is None else more >= 0.5:
            out.mixed = True
            note_id = x.last_note.id if is_thread and x.last_note else (0 if is_thread else x.id)
            if note_id:
                out.mixed_ids.append(note_id)
        elif is_thread:
            out.threads.append(x)
        else:
            out.comments.append(x)
    return out
