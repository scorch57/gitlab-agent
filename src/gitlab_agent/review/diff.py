"""Parse ``git diff`` output and map review comments onto GitLab diff positions.

GitLab only accepts an inline comment on a line that appears in the MR diff: an added
line (``new_line``) or an unchanged context line (``old_line`` + ``new_line``). Anything
else is rejected, so we work out up front which lines are commentable and fall back to
listing the rest in the summary note.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

_HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


@dataclass
class FileDiff:
    old_path: str
    new_path: str
    status: str = "modified"  # modified | added | deleted | renamed | binary
    lines: list[str] = field(default_factory=list)
    additions: int = 0
    deletions: int = 0
    # new-file line number -> old-file line number (None for added lines)
    new_lines: dict[int, int | None] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    @property
    def path(self) -> str:
        return self.old_path if self.status == "deleted" else self.new_path


@dataclass
class ParsedDiff:
    files: list[FileDiff]

    def file(self, path: str) -> FileDiff | None:
        exact = path.strip().removeprefix("./").lstrip("/")
        hit = next((f for f in self.files if exact in (f.new_path, f.old_path)), None)
        if hit is not None:
            return hit
        norm = normalize_path(path)
        return next((f for f in self.files if norm in (f.new_path, f.old_path)), None)

    def position(self, path: str, line: int, diff_refs: dict[str, str] | None) -> dict[str, Any] | None:
        """GitLab discussion position for a comment on ``path:line`` (new-file numbering), or None."""
        f = self.file(path)
        if not f or not diff_refs or not all(diff_refs.get(k) for k in ("base_sha", "start_sha", "head_sha")):
            return None
        if f.status in ("deleted", "binary") or line not in f.new_lines:
            return None
        pos: dict[str, Any] = {
            "position_type": "text",
            "base_sha": diff_refs["base_sha"],
            "start_sha": diff_refs["start_sha"],
            "head_sha": diff_refs["head_sha"],
            "old_path": f.old_path if f.status != "added" else f.new_path,
            "new_path": f.new_path,
            "new_line": line,
        }
        old = f.new_lines[line]
        if old is not None:
            pos["old_line"] = old
        return pos

    @property
    def total_chars(self) -> int:
        return sum(len(f.text) + 1 for f in self.files)


def normalize_path(path: str) -> str:
    path = path.strip()
    for prefix in ("./", "a/", "b/"):
        if path.startswith(prefix) and len(path) > len(prefix):
            path = path[len(prefix):]
            break
    return path.lstrip("/")


def _strip_prefix(p: str) -> str:
    p = p.strip().strip('"')
    return p[2:] if p[:2] in ("a/", "b/") else p


def parse_diff(text: str) -> ParsedDiff:
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    in_hunk = False
    old_ln = new_ln = 0
    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            m = re.match(r'^diff --git ("?a/.+?"?) ("?b/.+"?)$', raw)
            a, b = (_strip_prefix(m.group(1)), _strip_prefix(m.group(2))) if m else ("", "")
            cur = FileDiff(old_path=a, new_path=b, lines=[raw])
            files.append(cur)
            in_hunk = False
            continue
        if cur is None:
            continue
        cur.lines.append(raw)
        if not in_hunk:
            if raw.startswith("new file mode"):
                cur.status = "added"
            elif raw.startswith("deleted file mode"):
                cur.status = "deleted"
            elif raw.startswith("rename from "):
                cur.status, cur.old_path = "renamed", raw[len("rename from "):]
            elif raw.startswith("rename to "):
                cur.new_path = raw[len("rename to "):]
            elif raw.startswith("Binary files "):
                if cur.status != "deleted":
                    cur.status = "binary"
            elif raw.startswith("--- ") and raw[4:] != "/dev/null":
                cur.old_path = _strip_prefix(raw[4:])
            elif raw.startswith("+++ ") and raw[4:] != "/dev/null":
                cur.new_path = _strip_prefix(raw[4:])
        m = _HUNK.match(raw)
        if m:
            in_hunk = True
            old_ln, new_ln = int(m.group(1)), int(m.group(2))
            continue
        if not in_hunk:
            continue
        if raw.startswith("+"):
            cur.new_lines[new_ln] = None
            cur.additions += 1
            new_ln += 1
        elif raw.startswith("-"):
            cur.deletions += 1
            old_ln += 1
        elif raw.startswith(" ") or raw == "":
            cur.new_lines[new_ln] = old_ln
            old_ln += 1
            new_ln += 1
        # "\ No newline at end of file" and anything else: no line numbers consumed
    return ParsedDiff(files)
