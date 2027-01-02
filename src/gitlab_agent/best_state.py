"""Remembers the state of a workspace in which the most tests passed.

A model that is stuck on the last error often breaks what already worked, and only the last state was ever kept. So each time the
checks run, the files are compared with the best run so far: a state that is at least as good is kept as a commit that no
branch points to (``refs/agent/best``). When things get worse the model is told how to get back to it, and work that is
saved for the next attempt has that state as its first commit (see progress.py).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

REF = "refs/agent/best"
_FILE = "agent-best.json"            # in the .git folder, so it stays with the workspace and never gets committed
_COUNT = re.compile(r"\b(\d+) (passed|failed)\b")


@dataclass
class Best:
    commit: str
    passed: int = 0                  # tests
    failed: int = 0                  # tests
    checks: int = 0                  # project checks that failed
    worse: int = 0                   # check runs in a row since then that did worse

    @property
    def key(self) -> tuple[int, int, int]:
        return self.passed, -self.failed, -self.checks

    def describe(self) -> str:
        tests = f"{self.passed} tests passed" + (f" and {self.failed} failed" if self.failed else "") if self.passed or self.failed else ""
        checks = "all checks passed" if not self.checks else f"{self.checks} check(s) failed"
        return f"{tests}, {checks}" if tests else checks

    def trailer(self) -> str:
        return f"{self.passed} {self.failed} {self.checks}"


def count(results: Iterable[tuple[int, str]]) -> tuple[int, int, int]:
    """(tests passed, tests failed, checks failed) from the exit codes and outputs of the checks."""
    total = {"passed": 0, "failed": 0}
    checks = 0
    for code, output in results:
        checks += code != 0
        for n, what in _COUNT.findall(output):
            total[what] += int(n)
    return total["passed"], total["failed"], checks


def _git(workspace: Path, *args: str, **env: str) -> str:
    res = subprocess.run(["git", *args], cwd=workspace, capture_output=True, timeout=120, env={**os.environ, **env})
    if res.returncode != 0:
        raise OSError(res.stderr.decode("utf-8", "replace")[:300])
    return res.stdout.decode("utf-8", "replace").strip()


def _git_dir(workspace: Path) -> Path:
    return (workspace / _git(workspace, "rev-parse", "--git-dir")).resolve()


def tree(workspace: Path) -> str:
    """The id of everything in the working tree, new files included. The index isn't touched."""
    index = str(_git_dir(workspace) / "agent-best.index")
    try:
        _git(workspace, "read-tree", "HEAD", GIT_INDEX_FILE=index)
        _git(workspace, "add", "-A", GIT_INDEX_FILE=index)
        return _git(workspace, "write-tree", GIT_INDEX_FILE=index)
    finally:
        Path(index).unlink(missing_ok=True)


def fingerprint(workspace: Path) -> str:
    try:
        return tree(workspace)
    except (OSError, subprocess.SubprocessError):
        return ""


def load(workspace: Path) -> Best | None:
    try:
        return Best(**json.loads((_git_dir(workspace) / _FILE).read_text()))
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None


def _store(workspace: Path, best: Best) -> None:
    (_git_dir(workspace) / _FILE).write_text(json.dumps(asdict(best)))


def commit_tree(workspace: Path, tree_id: str, message: str) -> str:
    who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "gitlab-agent"), ("EMAIL", "agent@localhost"))}
    return _git(workspace, "commit-tree", tree_id, "-p", "HEAD", "-m", message, **who)


def record(workspace: Path, score: tuple[int, int, int]) -> Best | None:
    """Compare the state the checks just ran on with the best one. Returns the best one; `worse` is 0 if it is this one."""
    try:
        best, now = load(workspace), Best("", *score)
        if best and now.key < best.key:
            best.worse += 1
            _store(workspace, best)
            return best
        now.commit = commit_tree(workspace, tree(workspace), f"Best state so far: {now.describe()}")
        _git(workspace, "update-ref", REF, now.commit)
        _store(workspace, now)
        return now
    except (OSError, subprocess.SubprocessError):
        return None


def adopt(workspace: Path, commit: str, trailer: str) -> Best | None:
    """Carry the best state of an earlier attempt over into this workspace."""
    try:
        best = Best(_git(workspace, "rev-parse", commit), *(int(n) for n in trailer.split()))
        _git(workspace, "update-ref", REF, best.commit)
        _store(workspace, best)
        return best
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None


def way_back(best: Any) -> str:
    return (f"It is kept as commit `{best.commit[:12]}`: `git diff {best.commit[:12]} -- <file>` shows what changed in a file since, and "
            f"`git checkout {best.commit[:12]} -- <file>` puts that file back")
