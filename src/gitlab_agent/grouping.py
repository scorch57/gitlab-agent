"""Decide whether a newly picked-up issue belongs on the branch of a merge request already in progress.

Before starting an issue, the developer looks at its own open merge requests in the same project. If one
is clearly the same piece of work (e.g. "add MODP group 15" when "add MODP group 14" is open), the issue is
implemented on that branch and added to that merge request instead of getting its own.

If the issue instead *builds on* an open merge request (a feature on top of its setup), it is **stacked**: it gets
its own branch and merge request, starting from and targeting the other one's branch (``grouping.stack_dependents``).

Whichever it is, the developer waits while that merge request's pipeline is failing or still running: starting from
the default branch instead would build the same foundation twice.

The signals, checked in order (``grouping.mode``):

* an issue the manager created with ``depends_on``, whose dependency is implemented by an open merge request, is
  stacked on it. No model call.
* ``labels``: the issue and an issue already on the MR share a label starting with
  ``grouping.group_label_prefix`` (default ``agent-group::``). Deterministic; no model call.
* ``auto`` (labels first, then): one short model call that sees the new issue and the candidate merge
  requests (with the issues they implement) and picks one or none, and how to use it, with a confidence. Only picks at or
  above ``grouping.min_confidence`` are used.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Iterable

from .config import Config
from .forge.base import Forge, Issue, MergeRequest
from .llm import LLMClient

log = logging.getLogger(__name__)

LINKED_ISSUE_RX = re.compile(r"(?:Closes|Fixes|Resolves|Refs|Part\s+of)\s+([\w.\-/]+)?#(\d+)", re.I)
_CONFIDENCE = {"low": 0, "medium": 1, "high": 2}
_MAX_DECIDED_CACHE = 200

GROUPING_SYSTEM = """\
You manage a software developer's work queue. A new issue has been assigned. Decide whether it should be \
implemented on the same branch, and added to the same merge request, as one of the merge requests already in \
progress, instead of getting a merge request of its own.

Choose a merge request only when the work is strongly related:
- the issues are parts or variants of the same change (for example, each issue adds one more value, group or \
case of the same kind, like several parameter sets from the same RFC or standard);
- the new issue builds directly on code that merge request adds; or
- doing them separately would make the merge requests touch the same code and conflict.

Being in the same project, area or broad topic is NOT enough. If in doubt, choose 0 (a new merge request).
Answer only by calling `choose_branch`."""

CHOOSE_TOOL = {
    "type": "function",
    "function": {
        "name": "choose_branch",
        "description": "Pick the merge request whose branch the new issue should be added to, or 0 for a new one.",
        "parameters": {
            "type": "object",
            "properties": {
                "merge_request": {"type": "integer",
                                  "description": "The merge request's own number (12 for !12), or 0 for none"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string", "description": "One sentence: why they belong together (or not)"},
            },
            "required": ["merge_request", "confidence", "reason"],
        },
    },
}

# With stacking there are two ways to use an open merge request, so the question is put differently.
STACKING_SYSTEM = """\
You manage a software developer's work queue. A new issue has been assigned, and some merge requests are already in \
progress. Decide whether the new issue belongs with one of them, and how:

- `stack`: the new issue needs code that the merge request adds (a feature on top of its setup, another command of \
the command line tool it introduces), or both would have to create or change the same code and conflict. The issue \
gets its own merge request on top of that one.
- `add`: the issues are variants of one small change and are best reviewed together (for example each adds one more \
value or group of the same kind, like several parameter sets from the same standard). The issue is added to that \
merge request.

Being in the same project, area or broad topic is NOT enough for either. If in doubt, choose 0 (a new merge request \
that starts from the default branch). If several fit, choose the one that has the most of what the issue needs. \
Answer only by calling `choose_branch`."""


def _stacking_tool() -> dict[str, Any]:
    f = CHOOSE_TOOL["function"]
    p = f["parameters"]
    return {"type": "function", "function": {
        **f, "description": "Pick the merge request the new issue belongs with, and how, or 0 for none.",
        "parameters": {**p, "properties": {
            **p["properties"],
            "how": {"type": "string", "enum": ["stack", "add"],
                    "description": "stack: its own merge request on top of that one; add: put it in that one"},
        }, "required": [*p["required"], "how"]}}}


BUSY_PIPELINE_STATUSES = {"created", "waiting_for_resource", "preparing", "pending", "running", "scheduled"}
_PIPELINE_GRACE_SECONDS = 120      # a merge request without a pipeline that changed this recently may still get one


@dataclass
class Home:
    """The open merge request an issue belongs with."""
    mr: MergeRequest
    issues: list[Issue]     # issues the MR already implements
    reason: str
    how: str                # "depends" | "label" | "model"
    stack: bool = False     # True: its own merge request on top of `mr`; False: added to `mr`'s branch
    wait: str = ""          # why the work can't start yet; "" = it can


def stacking_on(cfg: Config) -> bool:
    """A fork's merge request can't target another merge request's branch, so forks can't stack."""
    G = cfg.grouping
    return G.mode != "off" and G.stack_dependents and cfg.submission.mode == "merge_request"


def not_ready(cfg: Config, mr: MergeRequest) -> str:
    """Why nothing should be built on this merge request yet, or "". Needs a single-MR fetch (for the pipeline)."""
    p = mr.head_pipeline
    if p is None:
        try:
            changed = datetime.fromisoformat(mr.updated_at.replace("Z", "+00:00"))
            age = (datetime.now(timezone.utc) - changed).total_seconds()
        except (ValueError, TypeError):
            return ""
        return "its pipeline hasn't started yet" if -300 <= age < _PIPELINE_GRACE_SECONDS else ""
    if p.status in BUSY_PIPELINE_STATUSES:
        return f"its pipeline #{p.id} is still {p.status.replace('_', ' ')}"
    if p.status in ("failed", "canceled") and cfg.grouping.skip_failed_pipelines:
        return f"its pipeline #{p.id} {'failed' if p.status == 'failed' else 'was canceled'}"
    return ""


def implements(mr: MergeRequest) -> set[int]:
    """Numbers of the issues in its own project that a merge request says it closes."""
    return {iid for project, iid in linked_issue_refs(mr.description, mr.project_path) if project == mr.project_path}


def top_of(needed: Iterable[MergeRequest], open_mrs: list[MergeRequest]) -> MergeRequest | None:
    """The one of `needed` that has the work of all the others below it in its stack, or None."""
    needed = list(needed)
    by_branch = {m.source_branch: m for m in open_mrs}
    for top in needed:
        below, m = {top.iid}, by_branch.get(top.target_branch)
        while m is not None and m.iid not in below:
            below.add(m.iid)
            m = by_branch.get(m.target_branch)
        if all(n.iid in below for n in needed):
            return top
    return None


def linked_issue_refs(description: str, default_project: int | str) -> list[tuple[int | str, int]]:
    seen: list[tuple[int | str, int]] = []
    for m in LINKED_ISSUE_RX.finditer(description or ""):
        ref = (m.group(1) or default_project, int(m.group(2)))
        if ref not in seen:
            seen.append(ref)
    return seen


def _clip(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + " …"


class IssueGrouper:
    def __init__(self, config: Config, forge: Forge, llm: LLMClient):
        self.cfg = config
        self.forge = forge
        self.llm = llm
        self._lock = threading.Lock()
        # What the model decided, per issue text and set of merge requests: a waiting issue is looked at every poll.
        self._decided: dict[Any, tuple[int, bool, str] | None] = {}

    def _cache_put(self, key: Any, value: tuple[int, bool, str] | None) -> None:
        with self._lock:
            self._decided[key] = value
            while len(self._decided) > _MAX_DECIDED_CACHE:
                self._decided.pop(next(iter(self._decided)))

    # ------------------------------------------------------------------ candidates
    def _issues_of(self, mr: MergeRequest) -> list[Issue]:
        issues = []
        for project, iid in linked_issue_refs(mr.description, mr.project_id):
            try:
                issues.append(self.forge.get_issue(project, iid))
            except Exception:
                log.debug("Could not load %s#%s linked from %s", project, iid, mr.ref)
        return issues

    def candidates(self, issue: Issue) -> list[tuple[MergeRequest, list[Issue]]]:
        G, prefix = self.cfg.grouping, self.cfg.submission.branch_prefix
        stacking = stacking_on(self.cfg)
        found = []
        for mr in self.forge.list_my_open_merge_requests():
            if mr.project_id != issue.project_id or not mr.source_branch.startswith(prefix):
                continue
            if self.cfg.labels.human_override in mr.labels:
                continue                     # a human has taken it over: don't add work to it
            issues = self._issues_of(mr)
            if not issues or any(i.project_id == issue.project_id and i.iid == issue.iid for i in issues):
                continue
            if len(issues) >= G.max_issues_per_branch:
                log.debug("%s already implements %d issues; not adding more", mr.ref, len(issues))
                continue
            if G.skip_failed_pipelines or stacking:
                full = self.forge.get_merge_request(mr.project_id, mr.iid)
                if self.cfg.labels.human_override in full.labels:
                    continue
                if not stacking and full.head_pipeline and full.head_pipeline.status == "failed":
                    log.info("%s has a failed pipeline; not adding %s to it", mr.ref, issue.ref)
                    continue                 # with stacking, an issue that belongs with it waits instead
                mr = full
            found.append((mr, issues))
        return found

    # ------------------------------------------------------------------ decision
    def find_home(self, issue: Issue) -> Home | None:
        """The open merge request this issue belongs with, or None for a branch of its own. Check `wait` first."""
        if self.cfg.grouping.mode == "off":
            return None
        if not stacking_on(self.cfg):
            return self._choose(issue)
        home = self._dependency(issue) or self._choose(issue)
        if home and not home.wait:
            home = replace(home, wait=not_ready(self.cfg, home.mr))
        return home

    def _dependency(self, issue: Issue) -> Home | None:
        """The merge request with the work this issue was created to build on (the manager's `depends_on`)."""
        from .manager.goals import depends_on      # the manager package imports this module

        deps = depends_on(issue)
        if not deps:
            return None
        prefix = self.cfg.submission.branch_prefix
        mine = [m for m in self.forge.list_my_open_merge_requests()
                if m.project_id == issue.project_id and m.source_branch.startswith(prefix)
                and issue.iid not in implements(m)]
        needed: dict[int, MergeRequest] = {}
        for d in deps:
            mr = next((m for m in mine if d in implements(m)), None)
            if mr and self.forge.get_issue(issue.project_id, d).state != "closed":
                needed[mr.iid] = mr
        if not needed:
            return None
        names = ", ".join(f"#{d}" for d in deps)
        top = top_of(needed.values(), mine)
        if top is None:
            refs = " and ".join(m.ref for m in needed.values())
            return Home(next(iter(needed.values())), [], f"it depends on {names}", "depends", stack=True,
                        wait=f"it needs both {refs}, which aren't stacked on each other, so one has to be merged first")
        mr = self.forge.get_merge_request(top.project_id, top.iid)
        return Home(mr, self._issues_of(mr), f"it depends on {names}", "depends", stack=True)

    def _choose(self, issue: Issue) -> Home | None:
        G = self.cfg.grouping
        cands = self.candidates(issue)
        if not cands:
            return None

        groups = {l for l in issue.labels if l.startswith(G.group_label_prefix)}
        if groups:
            for mr, issues in cands:
                shared = groups & {l for i in issues for l in i.labels}
                if shared:
                    return Home(mr, issues, f"it shares the label `{sorted(shared)[0]}` with "
                                            f"{', '.join(i.ref for i in issues)}", "label")
        if G.mode != "auto":
            return None
        return self._ask_model(issue, cands)

    def _ask_model(self, issue: Issue, cands: list[tuple[MergeRequest, list[Issue]]]) -> Home | None:
        G, stacking = self.cfg.grouping, stacking_on(self.cfg)
        if self.llm is None:
            return None
        text_hash = hashlib.sha256(f"{issue.title}\0{issue.description or ''}".encode()).hexdigest()
        key = (issue.ref, text_hash,
               tuple((mr.iid, tuple(i.iid for i in issues)) for mr, issues in cands))
        with self._lock:
            cached = key in self._decided
            decided = self._decided.get(key)
        if cached:
            if decided is None:
                return None
            mr, issues = next(c for c in cands if c[0].iid == decided[0])
            return Home(mr, issues, decided[2], "model", stack=decided[1])
        lines = [f"## New issue {issue.ref}: {issue.title}", f"Labels: {', '.join(issue.labels) or '(none)'}", "",
                 _clip(issue.description, 2000) or "(no description)", "", "## Merge requests in progress"]
        for mr, issues in cands:
            lines += ["", f"### Merge request {mr.iid} ({mr.ref}): {mr.title} (branch `{mr.source_branch}`)", "Implements:"]
            for i in issues:
                lines.append(f"- {i.ref}: {i.title} — {_clip(i.description, 500) or '(no description)'}")
        lines += ["", ("Does the new issue belong with one of these, and how?" if stacking else
                       "Should the new issue go on one of these branches?") + " Call `choose_branch`."]
        messages = [{"role": "system", "content": STACKING_SYSTEM if stacking else GROUPING_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
        try:
            turn = self.llm.chat(messages, [_stacking_tool() if stacking else CHOOSE_TOOL], model=G.model or None, temperature=0,
                                 metadata={"agent": self.cfg.agent.name, "role": "developer-grouping",
                                           "issue": issue.ref})
        except Exception:
            log.exception("Grouping check for %s failed; starting a new branch", issue.ref)
            return None
        args = self._choice(turn)
        if args is None:
            log.info("Grouping check for %s gave no usable answer; starting a new branch", issue.ref)
            self._cache_put(key, None)
            return None
        try:
            pick = int(str(args.get("merge_request") or 0).strip().lstrip("!"))
        except (TypeError, ValueError):
            pick = 0
        confidence = str(args.get("confidence") or "low").lower()
        reason = _clip(str(args.get("reason") or ""), 500) or "the model judged them to be the same work"
        chosen = next((c for c in cands if c[0].iid == pick), None)
        if chosen is None:
            if pick:
                log.warning("Grouping check for %s named !%d, which isn't one of the choices", issue.ref, pick)
            log.info("Grouping: %s gets its own branch (%s)", issue.ref, reason)
            self._cache_put(key, None)
            return None
        if _CONFIDENCE.get(confidence, 0) < _CONFIDENCE[G.min_confidence]:
            log.info("Grouping: %s might belong with %s, but confidence is only %s (%s)", issue.ref,
                     chosen[0].ref, confidence, reason)
            self._cache_put(key, None)
            return None
        mr, issues = chosen
        stack = stacking and str(args.get("how") or "").strip().lower() == "stack"
        log.info("Grouping: %s %s %s (%s)", "stacking" if stack else "adding", issue.ref,
                 f"on {mr.ref}" if stack else f"to {mr.ref}", reason)
        self._cache_put(key, (mr.iid, stack, reason))
        return Home(mr, issues, reason, "model", stack=stack)

    @staticmethod
    def _choice(turn: Any) -> dict[str, Any] | None:
        for call in turn.tool_calls or []:
            if call.name == "choose_branch" and isinstance(call.arguments, dict):
                return call.arguments
        from .agent.loop import parse_text_tool_calls  # models that write the call as text
        calls = parse_text_tool_calls(turn.content or "", {"choose_branch"})
        return calls[0].arguments if calls else None
