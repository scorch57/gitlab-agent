"""Applying an edit whose old text differs from the file only in indentation.

Models often get the indentation of a block wrong (typically one extra level on its first line) and then repeat the
same refused edit until the run is stopped. When exactly one place in the file matches apart from indentation, and it
is clear how the new text has to shift to fit, the edit is applied there. Anything ambiguous is refused with the reason.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass


@dataclass
class IndentMatch:
    line: int                 # first matching line, 1-based
    result: str | None = None  # the whole file after the edit; None when it can't be applied safely
    problem: str = ""


def _split(line: str) -> tuple[str, str]:
    body = line.lstrip(" \t")
    return line[:len(line) - len(body)], body


def _same(a: str, b: str) -> bool:
    return _split(a)[1] == _split(b)[1]


def _shift(lines: list[str], by: int, char: str) -> list[str] | None:
    """Indent (or, for a negative number, dedent) every non-blank line; None if one of them can't be."""
    out = []
    for line in lines:
        indent, body = _split(line)
        if not body:
            out.append(line)
            continue
        if indent.strip(char) or len(indent) + by < 0:
            return None
        out.append(char * (len(indent) + by) + body)
    return out


def _reindent(old: list[str], found: list[str], new: list[str]) -> list[str] | None:
    """The new lines, moved from the indentation of `old` to that of the lines found in the file."""
    indents = [(_split(o)[0], _split(f)[0]) for o, f in zip(old, found) if _split(o)[1]]
    if indents and all(a == b for a, b in indents):
        return list(new)                                # only blank lines differed in trailing whitespace
    chars = set("".join(a + b for a, b in indents))
    if len(chars) != 1:
        return None                                     # tabs against spaces: no telling how many make a level
    char = chars.pop()
    deltas = [len(f) - len(o) for o, f in indents]
    if len(set(deltas)) == 1:
        return _shift(new, deltas[0], char)             # the whole block is off by the same amount
    if not _split(old[0])[1] or any(deltas[1:]):
        return None
    # Only the first line is off. The lines that old and new share tell how the rest of the new text was written.
    first = deltas[0]
    if len(new) == 1:
        return _shift(new, first, char)
    a, b = [_split(l)[1] for l in old[1:]], [_split(l)[1] for l in new[1:]]
    moved = {len(_split(new[1 + m.b + k])[0]) - len(_split(old[1 + m.a + k])[0])
             for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
             for k in range(m.size) if a[m.a + k]}
    if moved == {0}:                                    # the rest already fits the file
        if _split(new[0])[1] and _split(new[0])[0] == _split(found[0])[0]:
            return list(new)                            # new[0] already has the file's indentation
        head = _shift(new[:1], first, char)
        return head and head + new[1:]
    if moved == {-first}:                               # all of it was written to go with the wrong first line
        return _shift(new, first, char)
    return None


def indentation_match(text: str, old: str, new: str) -> IndentMatch | None:
    """Find `old` in the file ignoring indentation. None if it's not there; only useful once an exact match failed."""
    if not old.strip():
        return None
    newline = old.endswith("\n")
    want = (old[:-1] if newline else old).split("\n")
    lines = text.split("\n")
    starts = [i for i in range(len(lines) - len(want) + 1) if all(_same(w, l) for w, l in zip(want, lines[i:]))]
    if not starts:
        return None
    at = starts[0]
    if len(starts) > 1:
        return IndentMatch(at + 1, problem=f"Apart from indentation it matches {len(starts)} places (lines "
                                           f"{', '.join(str(s + 1) for s in starts[:10])}). Copy the indentation "
                                           "exactly, or add surrounding lines.")
    found = lines[at:at + len(want)]
    if newline and at + len(want) == len(lines):
        return None                                     # old ends in a newline that the file doesn't have
    fitted = _reindent(want, found, new.split("\n")) if new else [""]
    if fitted is None:
        n = next((k for k, (w, f) in enumerate(zip(want, found)) if _split(w)[1] and w != f), None)
        if n is None:
            n = next((k for k, (w, f) in enumerate(zip(want, found)) if w != f), 0)
        return IndentMatch(at + 1, problem=(
            f"Only the indentation is wrong: line {n + 1} of old_string starts with {_describe(want[n])}, but line "
            f"{at + n + 1} of the file starts with {_describe(found[n])}. Fix that in old_string, and indent "
            "new_string to match the file."))
    start = sum(len(l) + 1 for l in lines[:at])
    end = start + len("\n".join(found)) + newline
    replacement = "\n".join(fitted)
    if len(replacement) > end - start and text.startswith(replacement, start):
        return IndentMatch(at + 1, problem=f"new_string is already in the file (line {at + 1}). This change looks "
                                           "done already; move on to the next step.")
    return IndentMatch(at + 1, result=text[:start] + replacement + text[end:])


def _describe(line: str) -> str:
    indent = _split(line)[0]
    if not indent:
        return "no indentation"
    if "\t" not in indent:
        return f"{len(indent)} space(s)"
    return f"{len(indent)} tab(s)" if " " not in indent else "a mix of tabs and spaces"
