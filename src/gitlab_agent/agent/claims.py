"""Check what the agent *says* it did against the files that are actually in the workspace.

Weaker models sometimes describe work that never made it into a commit ("added `src/token.rs`"), and
then defend that description when a reviewer points out it's missing. Two cheap checks catch most of it:

* ``missing_mentions``: file paths written in backticks (`src/token.rs`, `README.md:12`) that don't
  exist in the workspace. Mentions next to words like "removed" or "renamed" are ignored.
* ``check_evidence``: when the agent says a review point is already handled without changing anything,
  it must quote the line(s) that handle it; the quote has to be in that file.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

FILE_EXTENSIONS = {
    "rs", "toml", "lock", "md", "txt", "py", "pyi", "yml", "yaml", "json", "sh", "bash", "ps1", "js", "mjs",
    "cjs", "ts", "tsx", "jsx", "go", "java", "kt", "kts", "c", "h", "cc", "cpp", "hpp", "cs", "rb", "php",
    "swift", "scala", "sql", "html", "css", "scss", "xml", "gradle", "proto", "cfg", "ini", "conf", "env",
    "dockerfile", "mk", "cmake", "tf", "hcl", "rst", "adoc", "csv", "pem", "svg",
}
_BARE_FILES = {"Dockerfile", "Makefile", "Justfile", "LICENSE", "Gemfile", "Procfile", "Jenkinsfile"}
_BACKTICK_RX = re.compile(r"`([^`\s]{2,200})`")
_LINE_SUFFIX_RX = re.compile(r"(?::\d+){1,2}$|#L\d+(?:-L?\d+)?$")
_NEGATED_RX = re.compile(r"(delet|remov|renam|drop|moved? from|no longer|instead of|replac|old|former|"
                         r"doesn't exist|does not exist|not exist|missing|absent|no such)", re.I)


def _looks_like_path(token: str) -> bool:
    if "://" in token or "::" in token or "(" in token or token.startswith(("-", "$", "@", "{", "<")):
        return False
    name = token.rstrip("/").rsplit("/", 1)[-1]
    if name in _BARE_FILES:
        return True
    if "." in name:
        ext = name.rsplit(".", 1)[-1].lower()
        return ext in FILE_EXTENSIONS
    return False


def mentioned_paths(text: str) -> list[tuple[str, int]]:
    """(path, offset) for every backticked token that looks like a file path."""
    found = []
    for m in _BACKTICK_RX.finditer(text or ""):
        token = _LINE_SUFFIX_RX.sub("", m.group(1)).removeprefix("./")
        if _looks_like_path(token):
            found.append((token, m.start()))
    return found


# Kinds of files a program or its tests write when they run. Code never counts: that would hide unfinished work.
_OUTPUT_EXTENSIONS = {"csv", "json", "txt", "xml", "html", "svg", "pem", "md", "log", "out"}


def made_at_run_time(path: str, root: Path) -> bool:
    """Whether committed or new code names this data file, as in `File::create("map.csv")`: then it is something the
    program makes or uses when it runs, and it isn't expected in the repository."""
    name = path.rstrip("/").rsplit("/", 1)[-1]
    if name.rsplit(".", 1)[-1].lower() not in _OUTPUT_EXTENSIONS:
        return False
    try:
        found = subprocess.run(["git", "grep", "-lwF", "--untracked", "-e", name, "--", ".", ":!*.md", ":!*.rst", ":!*.txt",
                                ":!*.adoc"], cwd=root, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return found.returncode == 0


def missing_mentions(text: str, root: Path) -> list[str]:
    """Paths the text presents as existing that aren't in the workspace."""
    root = Path(root)
    missing: list[str] = []
    for path, offset in mentioned_paths(text):
        if path.startswith("/") or ".." in Path(path).parts:
            continue                              # absolute CI paths, or outside the repo
        before = (text or "")[max(0, offset - 60):offset]
        if _NEGATED_RX.search(before):
            continue
        if not (root / path).exists() and path not in missing and not made_at_run_time(path, root):
            missing.append(path)
    return missing


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def check_evidence(evidence: Any, root: Path, max_items: int = 5) -> tuple[bool, list[str]]:
    """(has_valid_evidence, problems). Each item: {"path": ..., "text": exact text from that file}."""
    root = Path(root).resolve()
    if not isinstance(evidence, list) or not evidence:
        return False, ["no evidence given: quote the line(s) that already handle this, with their file path"]
    problems = []
    for item in evidence[:max_items]:
        if not isinstance(item, dict):
            problems.append("each evidence entry needs `path` and `text`")
            continue
        path = _LINE_SUFFIX_RX.sub("", str(item.get("path") or "").strip()).removeprefix("./")
        quote = _norm(str(item.get("text") or ""))
        try:
            target = (root / path).resolve() if path else root
            rel_parts = target.relative_to(root).parts
        except (OSError, ValueError):
            problems.append(f"`{path or '?'}` is not a file in the repository")
            continue
        if not path or root not in target.parents or (rel_parts and rel_parts[0] == ".git"):
            problems.append(f"`{path or '?'}` is not a file in the repository")
        elif not target.is_file():
            problems.append(f"`{path}` does not exist on this branch")
        elif len(quote) < 3:
            problems.append(f"no text quoted from `{path}`")
        elif quote not in _norm(target.read_text(errors="replace")):
            problems.append(f"`{path}` does not contain: {quote[:120]}")
    return not problems, problems
