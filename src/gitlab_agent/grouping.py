"""Decide whether a newly picked-up issue belongs on the branch of a merge request already in progress.

Before starting an issue, the developer looks at its own open merge requests in the same project. If one
is clearly the same piece of work (e.g. "add MODP group 15" when "add MODP group 14" is open), the issue is
implemented on that branch and added to that merge request instead of getting its own.

Two signals, checked in order (``grouping.mode``):

* ``labels``: the issue and an issue already on the MR share a label starting with
  ``grouping.group_label_prefix`` (default ``agent-group::``). Deterministic; no model call.
* ``auto`` (labels first, then): one short model call that sees the new issue and the candidate merge
  requests (with the issues they implement) and picks one or none, with a confidence. Only picks at or
  above ``grouping.min_confidence`` are used.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from .config import Config
from .forge.base import Forge, Issue, MergeRequest
from .llm import LLMClient

log = logging.getLogger(__name__)

LINKED_ISSUE_RX = re.compile(r"(?:Closes|Fixes|Resolves|Refs)\s+([\w.\-/]+)?#(\d+)", re.I)
_CONFIDENCE = {"low": 0, "medium": 1, "high": 2}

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
                                  "description": "Number of the merge request from the list, or 0 for none"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string", "description": "One sentence: why they belong together (or not)"},
            },
            "required": ["merge_request", "confidence", "reason"],
        },
    },
}


@dataclass
class Home:
    """Where an issue will be implemented instead of a new branch."""
    mr: MergeRequest
    issues: list[Issue]     # issues the MR already implements
    reason: str
    how: str                # "label" | "model"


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
            if G.skip_failed_pipelines:
                full = self.forge.get_merge_request(mr.project_id, mr.iid)
                if self.cfg.labels.human_override in full.labels:
                    continue
                if full.head_pipeline and full.head_pipeline.status == "failed":
                    log.debug("%s has a failed pipeline; not adding work to it", mr.ref)
                    continue
                mr = full
            found.append((mr, issues))
        return found

    # ------------------------------------------------------------------ decision
    def find_home(self, issue: Issue) -> Home | None:
        G = self.cfg.grouping
        if G.mode == "off":
            return None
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
        G = self.cfg.grouping
        lines = [f"## New issue {issue.ref}: {issue.title}", f"Labels: {', '.join(issue.labels) or '(none)'}", "",
                 _clip(issue.description, 2000) or "(no description)", "", "## Merge requests in progress"]
        for n, (mr, issues) in enumerate(cands, 1):
            lines += ["", f"### {n}. {mr.ref}: {mr.title} (branch `{mr.source_branch}`)", "Implements:"]
            for i in issues:
                lines.append(f"- {i.ref}: {i.title} — {_clip(i.description, 500) or '(no description)'}")
        lines += ["", "Should the new issue go on one of these branches? Call `choose_branch`."]
        messages = [{"role": "system", "content": GROUPING_SYSTEM}, {"role": "user", "content": "\n".join(lines)}]
        try:
            turn = self.llm.chat(messages, [CHOOSE_TOOL], model=G.model or None, temperature=0,
                                 metadata={"agent": self.cfg.agent.name, "role": "developer-grouping",
                                           "issue": issue.ref})
        except Exception:
            log.exception("Grouping check for %s failed; starting a new branch", issue.ref)
            return None
        args = self._choice(turn)
        if args is None:
            log.info("Grouping check for %s gave no usable answer; starting a new branch", issue.ref)
            return None
        try:
            pick = int(args.get("merge_request") or 0)
        except (TypeError, ValueError):
            pick = 0
        confidence = str(args.get("confidence") or "low").lower()
        reason = _clip(str(args.get("reason") or ""), 500) or "the model judged them to be the same work"
        if not 1 <= pick <= len(cands):
            log.info("Grouping: %s gets its own branch (%s)", issue.ref, reason)
            return None
        if _CONFIDENCE.get(confidence, 0) < _CONFIDENCE[G.min_confidence]:
            log.info("Grouping: %s might belong with %s, but confidence is only %s (%s)", issue.ref,
                     cands[pick - 1][0].ref, confidence, reason)
            return None
        mr, issues = cands[pick - 1]
        log.info("Grouping: adding %s to %s (%s)", issue.ref, mr.ref, reason)
        return Home(mr, issues, reason, "model")

    @staticmethod
    def _choice(turn: Any) -> dict[str, Any] | None:
        for call in turn.tool_calls or []:
            if call.name == "choose_branch" and isinstance(call.arguments, dict):
                return call.arguments
        from .agent.loop import parse_text_tool_calls  # models that write the call as text
        calls = parse_text_tool_calls(turn.content or "", {"choose_branch"})
        return calls[0].arguments if calls else None
