"""Splitting a big issue into stacked merge requests.

Before starting an issue, the developer can ask a decision check (decisions.split) whether the issue would be
better delivered as several smaller merge requests. If the check is confident enough, the planning model (or the
chat model) splits it into 2..max_parts ordered parts. Each part is worked as its own branch and merge request,
stacked on the previous one:

    main <- !A  agent/12-big-thing-p1   "[1/3] …"   (targets main)
         <- !B  agent/12-big-thing-p2   "[2/3] …"   (targets agent/12-big-thing-p1)
         <- !C  agent/12-big-thing-p3   "[3/3] …"   (targets agent/12-big-thing-p2, says "Closes #12")

Reviewers see one part's diff at a time. When a lower merge request is merged (and its branch deleted), GitLab
retargets the next one onto main.

The plan, and a "don't split" answer, are kept in ``<state_dir>/splits/`` so a retry continues the same stack
instead of asking again; parts that already have an open merge request are skipped.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .decisions import Decider, customized, predicate

log = logging.getLogger(__name__)


@dataclass
class Part:
    title: str
    description: str


@dataclass
class SplitPlan:
    split: bool
    parts: list[Part] = field(default_factory=list)
    probability: float | None = None
    source: str = ""
    created: str = ""

    def outline(self, current: int | None = None) -> str:
        return "\n".join(f"{i}. {'**' if i == current else ''}{p.title}{'** ← this part' if i == current else ''}"
                         for i, p in enumerate(self.parts, 1))


SPLIT_QUESTION = predicate(
    "should_split",
    "Should this issue be delivered as several smaller merge requests stacked on each other, instead of one?",
    true=("the issue plainly contains two or more separable pieces of work (for example independent features, a "
         "refactor plus a feature, many similar items, or a change too large to review comfortably at once), and "
         "each piece could be reviewed and pass its tests on its own"),
    false=("the issue is one coherent change that fits comfortably in a single merge request, such as a bug fix, a "
        "typo or wording fix, a small feature, or a change whose parts only make sense together"))

PLANNER_SYSTEM = """\
You split one GitLab issue into {min_parts}-{max_parts} parts that will be implemented in order as stacked merge \
requests: part 1 targets the default branch, and each later part is built on top of the previous part's branch.

Rules:
- Each part is a coherent, reviewable step that leaves the code working and its tests passing.
- Put foundations first (shared structure, interfaces, helpers), then the pieces that build on them.
- Together the parts must cover everything the issue asks for, with nothing left over and no overlap.
- Write each part's description as instructions for the developer doing only that part: what to build, \
the acceptance criteria that part meets, and what is deliberately left to later parts.
- Use as few parts as make sense. Call `submit_parts` once."""

SUBMIT_PARTS = {"type": "function", "function": {
    "name": "submit_parts", "description": "Submit the ordered parts.",
    "parameters": {"type": "object", "properties": {"parts": {"type": "array", "items": {
        "type": "object", "properties": {"title": {"type": "string"}, "description": {"type": "string"}},
        "required": ["title", "description"]}}}, "required": ["parts"]}}}


class SplitStore:
    def __init__(self, state_dir: Path):
        self.dir = Path(state_dir) / "splits"

    def _path(self, key: str) -> Path:
        return self.dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ".json")

    def load(self, key: str) -> SplitPlan | None:
        try:
            data = json.loads(self._path(key).read_text())
        except (OSError, ValueError):
            return None
        return SplitPlan(split=bool(data.get("split")), parts=[Part(**p) for p in data.get("parts") or []],
                         probability=data.get("probability"), source=data.get("source", ""),
                         created=data.get("created", ""))

    def save(self, key: str, plan: SplitPlan) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path(key).write_text(json.dumps(asdict(plan), indent=2))

    def clear(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


def issue_text(issue: Any) -> str:
    notes = "\n".join(f"- @{n.author_username}: {n.body.strip()[:1500]}" for n in (issue.notes or [])
                      if not getattr(n, "system", False))
    return f"# Issue {issue.ref}: {issue.title}\n\n{issue.description or ''}" + (f"\n\n## Comments\n{notes}" if notes else "")


def decide_split(cfg: Any, decider: Decider, llm: Any, issue: Any) -> SplitPlan:
    """Ask whether to split, and if so, plan the parts. Always returns a plan (split=False when not splitting)."""
    gate = cfg.decisions.split
    text = issue_text(issue)
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if len(f"{issue.title}\n{issue.description or ''}") < gate.min_issue_chars:
        return SplitPlan(False, source="too short to split", created=now)
    result = decider.ask(text, [customized(SPLIT_QUESTION, gate)], purpose="developer.split", ref=issue.ref)
    a = result.get("should_split") if result else None
    if a is None or a.probability is None:
        why = result.why("should_split") if result else "nothing answered"
        return SplitPlan(False, source=f"no usable answer from the split check: {why}", created=now)
    if a.probability < gate.threshold:
        return SplitPlan(False, probability=a.probability, source=result.note(), created=now)
    parts = plan_parts(cfg, llm, text, gate.max_parts)
    if len(parts) < 2:
        log.info("%s: the split check said split (%.0f%%) but no usable plan came back", issue.ref, a.probability * 100)
        return SplitPlan(False, probability=a.probability, source="no usable split plan", created=now)
    return SplitPlan(True, parts=parts, probability=a.probability, source=result.note(), created=now)


def plan_parts(cfg: Any, llm: Any, text: str, max_parts: int) -> list[Part]:
    model = cfg.planning.model or None
    messages = [{"role": "system", "content": PLANNER_SYSTEM.format(min_parts=2, max_parts=max_parts)},
                {"role": "user", "content": text[: cfg.decisions.max_input_chars]}]
    try:
        turn = llm.chat(messages, [SUBMIT_PARTS], model=model)
    except Exception:
        log.warning("Planning the split failed", exc_info=True)
        return []
    args = next((c.arguments for c in turn.tool_calls if c.name == "submit_parts"), None) or {}
    parts = []
    for p in args.get("parts") or []:
        if isinstance(p, dict) and str(p.get("title", "")).strip() and str(p.get("description", "")).strip():
            parts.append(Part(str(p["title"]).strip()[:150], str(p["description"]).strip()[:6000]))
    return parts[:max_parts]


def part_branch(branch: str, k: int) -> str:
    return f"{branch}-p{k}"


def part_context(plan: SplitPlan, k: int, prev_branch: str | None, prev_mr: Any) -> str:
    n = len(plan.parts)
    part = plan.parts[k - 1]
    lines = [f"## This issue is split into {n} stacked merge requests; you are doing part {k} of {n}",
             plan.outline(current=k), "",
             f"### Part {k}: {part.title}", part.description, "",
             "Do **only this part**. Later parts are separate tasks: don't start them, and don't leave this part "
             "half-done for them. When you finish, the code must work and its tests must pass."]
    if k > 1 and prev_branch:
        lines.append(f"\nYou are working on top of part {k - 1}" + (f" ({prev_mr.web_url})" if prev_mr else "")
                     + f", branch `{prev_branch}`: its changes are already in your checkout. Build on them; don't "
                     "redo or undo them.")
    return "\n".join(lines)
