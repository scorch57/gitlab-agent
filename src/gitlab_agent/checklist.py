"""Task-list checkboxes in an issue description (``- [ ] item``), kept current by the developer.

The manager creates issues whose acceptance criteria are checkbox lists. While it works the developer
breaks a broad item into concrete sub-items (``- [ ] ffdhe2048``, ``- [ ] ffdhe3072`` ...) and ticks them as
each is finished, so a person following along sees progress on the issue itself.

Edits are deliberately narrow so a person's text is never rewritten: items can be *added* (nested under an
existing item, or in a trailing "Progress" section) and *ticked / unticked*. Nothing is removed or reworded.
Checkboxes inside fenced code blocks are ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

PROGRESS_HEADING = "### Progress (kept up to date by the developer agent)"
MAX_ADD_PER_CALL = 30
MAX_ITEM_CHARS = 200

_ITEM = re.compile(r"^(?P<indent>[ \t]*)(?P<bullet>[-*+]) \[(?P<mark>[ xX])\] ?(?P<text>.*?)\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


class ChecklistError(Exception):
    """A request that can't be applied (unknown or ambiguous item); the message is shown to the model."""


@dataclass
class Item:
    line: int       # index into the description's lines
    indent: int     # width of the leading whitespace (tabs count as 4)
    done: bool
    text: str


def _width(ws: str) -> int:
    return len(ws.replace("\t", "    "))


def _norm(s: str) -> str:
    s = re.sub(r"[`*_~]", "", s).lower()
    return re.sub(r"\s+", " ", s).strip(" .:;-")


def parse(lines: list[str]) -> list[Item]:
    items, in_fence = [], False
    for i, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _ITEM.match(line)
        if m:
            items.append(Item(i, _width(m.group("indent")), m.group("mark") != " ", m.group("text")))
    return items


def _find(items: list[Item], ref: str, what: str) -> Item:
    want = _norm(ref)
    if not want:
        raise ChecklistError(f"Empty {what} name.")
    exact = [it for it in items if _norm(it.text) == want]
    if len(exact) == 1:
        return exact[0]
    cands = exact or [it for it in items if want in _norm(it.text)]
    if len(cands) == 1:
        return cands[0]
    # A parent and its own sub-items often share words ("ffdhe" vs "ffdhe2048"): the top-most one is meant.
    top = min((c.indent for c in cands), default=0)
    shallow = [c for c in cands if c.indent == top]
    if len(cands) > 1 and len(shallow) == 1 and shallow[0].line == min(c.line for c in cands):
        return shallow[0]
    if not cands:
        known = "; ".join(f"`{it.text}`" for it in items[:25]) or "(the issue has no checklist items)"
        raise ChecklistError(f"No checklist item matches {ref!r}. Items: {known}")
    raise ChecklistError(f"{ref!r} matches several items ({'; '.join(repr(c.text) for c in cands[:6])}); "
                         "use more of the item's text.")


def _end_of_subtree(lines: list[str], items: list[Item], parent: Item) -> int:
    """Index just past the parent line and everything nested under it."""
    end = parent.line + 1
    while end < len(lines):
        line = lines[end]
        if not line.strip():
            break
        indent = _width(line[: len(line) - len(line.lstrip())])
        if indent <= parent.indent:
            break
        end += 1
    return end


def render(lines: list[str], limit: int = 60) -> str:
    items = parse(lines)
    if not items:
        return "(the issue has no checklist items yet)"
    out = [f"{'  ' * (it.indent // 2)}- [{'x' if it.done else ' '}] {it.text}" for it in items[:limit]]
    if len(items) > limit:
        out.append(f"... and {len(items) - limit} more")
    done = sum(1 for it in items if it.done)
    return f"{done}/{len(items)} done\n" + "\n".join(out)


def _clean(text: Any) -> str:
    t = re.sub(r"\s+", " ", str(text)).strip()
    t = re.sub(r"^(?:[-*+]\s*)?(?:\[[ xX]\]\s*)?", "", t)   # the model may include its own "- [ ]"
    return t[:MAX_ITEM_CHARS].strip()


def apply(description: str, *, add: list[str] | None = None, under: str | None = None,
          check: list[str] | None = None, uncheck: list[str] | None = None) -> tuple[str, str]:
    """Return ``(new_description, report)``. Raises :class:`ChecklistError` for a bad request."""
    eol = "\r\n" if "\r\n" in description else "\n"
    lines = description.replace("\r\n", "\n").split("\n")
    notes: list[str] = []

    add = [t for t in (_clean(a) for a in (add or [])) if t]
    if len(add) > MAX_ADD_PER_CALL:
        raise ChecklistError(f"Add at most {MAX_ADD_PER_CALL} items per call.")

    if add:
        items = parse(lines)
        if under:
            parent = _find(items, under, "`under`")
            indent = parent.indent + 2
            existing = {_norm(it.text) for it in items
                        if parent.line < it.line < _end_of_subtree(lines, items, parent) and it.indent >= indent}
            fresh = [t for t in add if _norm(t) not in existing]
            at = _end_of_subtree(lines, items, parent)
            lines[at:at] = [f"{' ' * indent}- [ ] {t}" for t in fresh]
        else:
            heading = next((i for i, l in enumerate(lines) if l.strip() == PROGRESS_HEADING), None)
            if heading is None:
                while lines and not lines[-1].strip():
                    lines.pop()
                lines += ["", PROGRESS_HEADING, ""]
                heading = len(lines) - 2
            end = heading + 1
            while end < len(lines) and (not lines[end].strip() or _ITEM.match(lines[end])
                                        or lines[end].startswith((" ", "\t"))):
                end += 1
            while end > heading + 1 and not lines[end - 1].strip():
                end -= 1
            existing = {_norm(it.text) for it in items if heading < it.line < end}
            fresh = [t for t in add if _norm(t) not in existing]
            lines[end:end] = [f"- [ ] {t}" for t in fresh]
        if fresh:
            notes.append(f"added {len(fresh)} item(s)" + (f" under `{under}`" if under else ""))
        if len(fresh) < len(add):
            notes.append(f"skipped {len(add) - len(fresh)} that already existed")

    for refs, want_done in ((check, True), (uncheck, False)):
        for ref in refs or []:
            it = _find(parse(lines), str(ref), "item")
            if it.done == want_done:
                notes.append(f"`{it.text}` was already {'ticked' if want_done else 'unticked'}")
                continue
            lines[it.line] = re.sub(r"\[[ xX]\]", "[x]" if want_done else "[ ]", lines[it.line], count=1)
            notes.append(f"{'ticked' if want_done else 'unticked'} `{it.text}`")

    return eol.join(lines), "; ".join(notes) or "no changes"


class _Forge(Protocol):
    def get_issue(self, project: str | int, iid: int) -> Any: ...
    def update_issue_description(self, issue: Any, description: str) -> None: ...


class IssueChecklist:
    """Reads the *current* issue description (a person may have edited it meanwhile), applies a change, writes it back."""

    def __init__(self, forge: _Forge, issue: Any):
        self.forge = forge
        self.issue = issue
        self.updates = 0

    def update(self, *, add: list[str] | None = None, under: str | None = None,
               check: list[str] | None = None, uncheck: list[str] | None = None) -> str:
        fresh = self.forge.get_issue(self.issue.project_id, self.issue.iid)
        new, report = apply(fresh.description or "", add=add, under=under, check=check, uncheck=uncheck)
        if new != (fresh.description or ""):
            self.forge.update_issue_description(fresh, new)
            self.updates += 1
        self.issue.description = new
        return f"{report}.\n\nChecklist now:\n{render(new.replace(chr(13), '').split(chr(10)))}"
