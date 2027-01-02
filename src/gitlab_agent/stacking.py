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

from .context import context_budget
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
    deliver: str = "stacked"       # "stacked" (a merge request per part) or "commits" (one branch, a commit per part)
    done: list[int] = field(default_factory=list)   # commits: parts already committed and pushed
    extend_mr: int | None = None                    # commits: MR iid if parts were staged for _extend
    cacheable: bool = True

    def outline(self, current: int | None = None) -> str:
        return "\n".join(f"{i}. {'**' if i == current else ''}{p.title}{'** ← this part' if i == current else ''}"
                         for i, p in enumerate(self.parts, 1))


SPLIT_QUESTION = predicate(
    "should_split",
    "Should this issue be delivered as several smaller merge requests stacked on each other, instead of one?",
    true=("the issue plainly contains two or more separable pieces of work (for example independent features, a "
         "refactor plus a feature, many similar items, a change too large to review comfortably at once, or more "
         "than the developer described in the input can finish within its working context), and each piece could "
         "be built and pass its tests on its own"),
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
        if not isinstance(data, dict):
            return None
        return SplitPlan(split=bool(data.get("split")), parts=[Part(**p) for p in data.get("parts") or []],
                         probability=data.get("probability"), source=data.get("source", ""),
                         created=data.get("created", ""), deliver=data.get("deliver", "stacked"),
                         done=[int(k) for k in data.get("done") or []],
                         extend_mr=int(data["extend_mr"]) if data.get("extend_mr") is not None else None)

    def save(self, key: str, plan: SplitPlan) -> None:
        import os
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        payload = asdict(plan)
        payload.pop("cacheable", None)
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(path)

    def clear(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


def issue_text(issue: Any) -> str:
    notes = "\n".join(f"- @{n.author_username}: {n.body.strip()[:1500]}" for n in (issue.notes or [])
                      if not getattr(n, "system", False))
    return f"# Issue {issue.ref}: {issue.title}\n\n{issue.description or ''}" + (f"\n\n## Comments\n{notes}" if notes else "")


def context_tokens(cfg: Any, gate: Any, model: str | None = None) -> int:
    """How much the developer model can hold in one session (tokens)."""
    return int(gate.context_tokens or context_budget(cfg, model).size)


def developer_note(tokens: int) -> str:
    return (f"## The developer\nEach piece of work is done by a model whose working context holds about {tokens:,} "
            f"tokens (roughly {tokens * 3:,} characters) at once: the instructions, every file it reads, command "
            "output and its own edits. It can't keep more than that in view.")


def decide_split(cfg: Any, decider: Decider, llm: Any, issue: Any, gate: Any = None,
                 deliver: str = "stacked", model: str | None = None, forced: bool = False) -> SplitPlan:
    """Ask whether to split, and if so, plan the parts (sized for the developer `model`). Always returns a plan (split=False when not splitting)."""
    gate = gate or cfg.decisions.split
    tokens = context_tokens(cfg, gate, model)
    text = issue_text(issue) + "\n\n" + developer_note(tokens)
    now = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    if forced:            # it used a whole budget cycle without getting finished (spending.py): no need to ask
        parts = plan_parts(cfg, llm, text, gate.max_parts, tokens=tokens, deliver=deliver)
        return SplitPlan(len(parts) > 1, parts=parts if len(parts) > 1 else [], created=now, deliver=deliver,
                         source="it needs more than one budget cycle", cacheable=len(parts) > 1)
    if len(f"{issue.title}\n{issue.description or ''}") < gate.min_issue_chars:
        return SplitPlan(False, source="too short to split", created=now)
    result = decider.ask(text, [customized(SPLIT_QUESTION, gate)], purpose="developer.split", ref=issue.ref)
    a = result.get("should_split") if result else None
    if a is None or a.probability is None:
        why = result.why("should_split") if result else "nothing answered"
        return SplitPlan(False, source=f"no usable answer from the split check: {why}", created=now,
                         cacheable=result is not None)
    if a.probability < gate.threshold:
        return SplitPlan(False, probability=a.probability, source=result.note(), created=now)
    parts = plan_parts(cfg, llm, text, gate.max_parts, tokens=tokens, deliver=deliver)
    if len(parts) < 2:
        log.info("%s: the split check said split (%.0f%%) but no usable plan came back", issue.ref, a.probability * 100)
        return SplitPlan(False, probability=a.probability, source="no usable split plan", created=now, cacheable=False)
    return SplitPlan(True, parts=parts, probability=a.probability, source=result.note(), created=now, deliver=deliver)


SIZING = """
- Size every part for the developer: {how}. It works in a session that holds about {tokens:,} tokens (roughly \
{chars:,} characters), including the instructions, every file it reads, command output and its own edits. A part \
should need only a few files read and changed, well within that; if one wouldn't fit, split it further."""


def plan_parts(cfg: Any, llm: Any, text: str, max_parts: int, *, tokens: int = 0, deliver: str = "stacked") -> list[Part]:
    model = cfg.planning.model or None
    system = PLANNER_SYSTEM.format(min_parts=2, max_parts=max_parts)
    if deliver == "commits":
        system = system.replace("implemented in order as stacked merge requests: part 1 targets the default branch, and "
                                "each later part is built on top of the previous part's branch.",
                                "implemented in order on the same branch, one commit per part, and submitted together "
                                "as one merge request.")
    if tokens:
        how = ("each part is done in its own session, with the earlier parts already in the code"
               if deliver == "commits" else "each part is its own merge request, done in its own session")
        system = system.replace("\n- Use as few parts", SIZING.format(how=how, tokens=tokens, chars=tokens * 3)
                                + "\n- Use as few parts")
    messages = [{"role": "system", "content": system},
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
    if plan.deliver == "commits":
        lines = [f"## This issue is split into {n} parts, worked one after another on this branch; you are doing "
                 f"part {k} of {n}", plan.outline(current=k), "",
                 f"### Part {k}: {part.title}", part.description, "",
                 "Do **only this part**; each part is a separate session and gets its own commit. Later parts come "
                 "after you: don't start them. When you finish, the code must work and its tests must pass."]
        if k > 1:
            done = "Part 1 is" if k == 2 else f"Parts 1 to {k - 1} are"
            lines.append(f"\n{done} already done and committed on this branch. Build on that work; don't redo or "
                         "undo it. Read only the files this part needs.")
        return "\n".join(lines)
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
