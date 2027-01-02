"""Sections of an RFC: which ones a text names, and their text.

A model that is told to follow a document it can't see invents the algorithm, so the sections a task names go into the task.
"""
from __future__ import annotations

import re

_HEADING = re.compile(r"^(?:(?:Appendix|APPENDIX)\s+)?(\d{1,2}(?:\.\d{1,2})*|[A-Z](?:\.\d{1,2})*)(?:\.|:)?[ \t]+(\S.*)$", re.M)
_CONTENTS_LINE = re.compile(r"(?:\.\s?){3,}|\s\d{1,3}\s*$")
_NUMBER = r"(?:\d{1,2}(?:\.\d{1,2})*|[A-Z](?:\.\d{1,2})+)"
_LIST = rf"{_NUMBER}(?:(?:\s*,\s*(?:and\s+)?|\s+(?:and|to|through)\s+|\s*[&–-]\s*)(?:section\s+)?{_NUMBER})*"
_RFC = r"RFC[ -]?(\d{3,5})"
_AFTER = re.compile(rf"(?i:\b{_RFC})[^.\n]{{0,40}}?(?i:\b(?:sections?|appendix|sec\.)|§+)\s*({_LIST})")
_BEFORE = re.compile(rf"(?i:\b(?:sections?|appendix|sec\.)|§+)\s*({_LIST})\s*(?:\([^)\n]*\)\s*)?(?i:of|in|from)\s+(?:the\s+)?(?i:{_RFC})")
# Standards that are only published as PDF, and the RFC with the same algorithm and its steps.
SAME_AS = [(re.compile(r"(?i)\bFIPS[ -]?(?:PUB[ -]?)?180\b"), "6234"), (re.compile(r"(?i)\bFIPS[ -]?(?:PUB[ -]?)?198\b"), "2104")]


def _key(number: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in number.split("."))


def _numbers(text: str) -> list[str]:
    """'5, 6.1 and 7 to 9' -> 5, 6.1, 7, 8, 9"""
    out: list[str] = []
    parts = re.split(rf"({_NUMBER})", text)
    for i in range(1, len(parts), 2):
        joint = parts[i - 1].strip().lower()
        if out and joint in ("to", "through", "-", "–") and out[-1].isdigit() and parts[i].isdigit() and \
                0 < int(parts[i]) - int(out[-1]) < 20:
            out += [str(n) for n in range(int(out[-1]) + 1, int(parts[i]))]
        out.append(parts[i])
    return out


def named(text: str) -> dict[str, list[str]]:
    """{RFC number: sections} that a text points to, as in 'RFC 6234, sections 5 and 6' or 'section 2 of RFC 2104'."""
    found: dict[str, list[str]] = {}
    hits = [(m.start(), m.group(1), m.group(2)) for m in _AFTER.finditer(text)]
    hits += [(m.start(), m.group(2), m.group(1)) for m in _BEFORE.finditer(text)]
    for _at, rfc, numbers in sorted(hits):
        num = rfc.lstrip("0")
        if not num:
            continue
        known = found.setdefault(num, [])
        known += [n for n in _numbers(numbers) if n not in known]
    return found


def headings(document: str) -> list[tuple[str, str, int]]:
    """(number, title, position) of the sections, without the table of contents."""
    out = []
    for m in _HEADING.finditer(document):
        number, title = m.group(1), m.group(2).strip()
        if _CONTENTS_LINE.search(title) or (number.isalpha() and "ppendix" not in m.group(0) and not re.match(r"[A-Z]\.", m.group(0))):
            continue
        out.append((number, title, m.start()))
    return out


def section(document: str, number: str) -> str:
    """The text of a section with its subsections, or ''."""
    number = re.sub(r"(?i)^(?:section|appendix|§)\s*", "", number.strip()).strip(". ")
    all_of_them = headings(document)
    best = ""
    for i, (n, _title, start) in enumerate(all_of_them):
        if n != number:
            continue
        end = next((at for other, _t, at in all_of_them[i + 1:] if _key(other)[:len(_key(n))] != _key(n)), len(document))
        if end - start > len(best):        # a number that also starts a line of text is shorter than the real section
            best = document[start:end]
    return re.sub(r"\n{3,}", "\n\n", best).strip()


def contents(document: str, limit: int = 60) -> str:
    return "\n".join(f"- {n}: {t[:90]}" for n, t, _at in headings(document)[:limit])


def excerpt(document: str, numbers: list[str], limit: int) -> tuple[str, list[str]]:
    """(the named sections, shared out over `limit` characters; the numbers that don't exist)"""
    texts = {n: section(document, n) for n in dict.fromkeys(numbers)}
    missing = [n for n, t in texts.items() if not t]
    texts = {n: t for n, t in texts.items() if t and not any(n != o and n.startswith(o + ".") and texts[o] for o in texts)}
    out, left = [], limit
    for i, (n, text) in enumerate(sorted(texts.items(), key=lambda x: len(x[1]))):      # short ones first: they leave room
        room = left // (len(texts) - i)
        if len(text) > room:
            at = max(text.rfind("\n", 0, room), 1)
            inner = [f"{h} ({t[:60]})" for h, t, _p in headings(text[at:])][:12]
            text = text[:at] + (f"\n[section {n} goes on: {len(text) - at:,} more characters"
                                + (f", with {', '.join(inner)}" if inner else "") + "]")
        left -= min(len(text), room)
        out.append((numbers.index(n), text))
    return "\n\n".join(t for _i, t in sorted(out)), missing
