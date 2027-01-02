"""Edits that send a whole file again to change a few lines of it.

Such a call takes minutes to write and then rarely works: it gets cut off, arrives garbled, or its old text doesn't match. In
the recorded runs 213 of the 236 edits that this stops had failed. So an `edit_file` call is compared with the files
while it is written, and stopped once it is clear that it only repeats one of them. `write_file` is left alone: it usually works.
"""
from __future__ import annotations

import difflib
import json
import re
import subprocess
from pathlib import Path

REPEATED = 0.7            # share of the new text's lines that the file already has
_MIN_LINES = 20
SOONER = 2000             # characters, for a file that already refused a long edit
_MAX_FILE = 400_000
_MIN_LINE = 12            # shorter lines (`}`, `else {`) are in every file


def _lines(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if len(l.strip()) > _MIN_LINE]


def written_text(arguments: str) -> str:
    """The new text in the unfinished JSON of an edit_file call."""
    m = re.search(r'"new_string"\s*:\s*"((?:[^"\\]|\\.)*)', arguments, re.S)
    if not m:
        return ""
    try:
        return json.loads(f'"{m.group(1)}"', strict=False)
    except ValueError:
        return ""


def _files(workspace: Path) -> list[str]:
    res = subprocess.run(["git", "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard"], cwd=workspace,
                         capture_output=True, timeout=30)
    return list(dict.fromkeys(res.stdout.decode("utf-8", "replace").splitlines()))


def repeated_file(workspace: Path, text: str) -> tuple[str, str] | None:
    """(path, its content) of the file that `text` mostly repeats, or None."""
    new = _lines(text)
    if len(new) < _MIN_LINES:
        return None
    best, share = None, 0.0
    for name in _files(workspace):
        file = workspace / name
        try:
            if file.is_symlink() or not file.is_file() or file.stat().st_size > _MAX_FILE:
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if b"\0" in data[:8000]:
            continue
        content = data.decode("utf-8", "replace")
        have = set(_lines(content))
        part = sum(l in have for l in new) / len(new)
        if part > share:
            best, share = (name, content), part
    return best if share >= REPEATED else None


def differences(text: str, content: str, limit: int = 4) -> str:
    """The places where a partly written new text differs from the file it repeats."""
    new, old = text.splitlines()[:-1], content.splitlines()         # the last line was still being written
    spots = []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if op == "equal" or (a2 == len(old) and b2 == b1) or b1 == len(new) or b2 == 0:
            # what the text hadn't got to yet, or what comes before the passage it starts with
            continue
        if not any(l.strip() for l in (*old[a1:a2], *new[b1:b2])):
            continue
        where = f"line {a1 + 1}" if a2 - a1 <= 1 else f"lines {a1 + 1}-{a2}"
        file = "\n".join(f"      | {l}" for l in old[a1:a2][:8]) or "      (nothing)"
        yours = "\n".join(f"      | {l}" for l in new[b1:b2][:8]) or "      (nothing)"
        spots.append(f"At {where} the file has:\n{file}\n   and you wanted:\n{yours}")
        if len(spots) == limit:
            break
    return "\n".join(spots)


class RewriteWatch:
    """Looks at a tool call while the model writes it. Called with the tool's name and the JSON so far."""

    def __init__(self, workspace: Path, min_chars: int, refused: set[str] | None = None):
        self.workspace = workspace
        self.min_chars = min_chars
        self.refused = refused or set()                 # files for which a long edit was refused already: stop the next one sooner
        self.looked = 0
        self.found: tuple[str, str] | None = None       # the repeated file, once the call was stopped

    def __call__(self, name: str, arguments: str) -> bool:
        if name != "edit_file" or not self.min_chars or len(arguments) < max(min(SOONER, self.min_chars) if self.refused
                                                                                 else self.min_chars, self.looked + 1000):
            return False
        self.looked = len(arguments)
        try:
            self.found = repeated_file(self.workspace, written_text(arguments))
        except (OSError, subprocess.SubprocessError):
            return False
        if self.found and len(arguments) < self.min_chars and self.found[0] not in self.refused:
            self.found = None
        return self.found is not None

    def explain(self, arguments: str) -> str:
        """The tool result for the stopped call."""
        name, content = self.found or ("", "")
        changes = differences(written_text(arguments), content)
        return (f"Error: this `edit_file` call was stopped on purpose and not run: it was writing `{name}` again, which already has "
                "nearly all of these lines. Long calls like this get lost on the way. Change only the lines that have to change: "
                "`old_string` is the 1 to 10 lines you want to replace, copied from the file, and `new_string` is what comes in "
                "their place. Use a separate call for each place."
                + (f"\n\nSo far your text differed from the file only here:\n{changes}" if changes else
                   "\n\nSo far your text was the same as the file, so there was nothing to change in that part."))
