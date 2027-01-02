"""When a project check only complains about formatting, the formatter itself fixes it.

A model that has to repair a stray blank line by hand can spend many minutes on refused edits, so a failing formatter
check is answered by running the same formatter without its check option, and the check is run once more.
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import PurePosixPath
from typing import Any

from .base import CommandResult, ToolContext

STATE = "auto_format"            # in ToolContext.state: the patterns of test files to leave alone; missing = turned off

_WRAPPED = re.compile(r"^(\s*if \[ -[ef] [\w./-]+ \]; then )(.+?)(; fi\s*)$")
_RULES = [
    (re.compile(r"^cargo fmt\b.*\s--check\b"), lambda c: re.sub(r"\s--(?=\s*$)", "", re.sub(r"\s--check\b", "", c))),
    (re.compile(r"^(?:python3? -m )?(?:black|isort)\b.*\s--check(?:-only)?\b"),
     lambda c: re.sub(r"\s--(?:check-only|check|diff)\b", "", c)),
    (re.compile(r"^ruff format\b.*\s--check\b"), lambda c: re.sub(r"\s--(?:check|diff)\b", "", c)),
    (re.compile(r"^(?:npx )?prettier\b.*\s(?:--check|-c)(?=\s|$)"), lambda c: re.sub(r"\s(?:--check|-c)(?=\s|$)", " --write", c)),
]


def fixer(command: str) -> str | None:
    """The command that fixes what a formatter check complains about; None if the check is anything else."""
    head, body, tail = m.groups() if (m := _WRAPPED.match(command)) else ("", command.strip(), "")
    if re.search(r"[;&|<>`$\n]", body):
        return None                                  # does more than one thing
    for rx, fix in _RULES:
        if rx.match(body):
            return head + fix(body).strip() + tail
    return None


def _dirty(ctx: ToolContext) -> dict[str, str]:
    """Changed files and a hash of what is in them now."""
    try:
        out = subprocess.run(
            ["git", "-c", "core.quotepath=off", "ls-files", "-m", "-o", "--exclude-standard"],
            cwd=ctx.workspace, env=ctx.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60,
        )
        files = [f for f in out.stdout.splitlines() if f and (ctx.workspace / f).is_file()] if out.returncode == 0 else []
        if not files:
            return {}
        hashed = subprocess.run(
            ["git", "hash-object", "--", *files],
            cwd=ctx.workspace, env=ctx.env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60,
        )
        if hashed.returncode != 0:
            return {}
        hashes = hashed.stdout.splitlines()
        return dict(zip(files, hashes))
    except (OSError, subprocess.SubprocessError):
        return {}


def run_check(ctx: ToolContext, command: str) -> tuple[CommandResult, str]:
    """Run one check. If only formatting is wrong, format and run it again; the note says what that changed."""
    res = ctx.run(command)
    fix = fixer(command) if STATE in ctx.state and res.exit_code not in (0, 127) and not res.timed_out else None
    if not fix:
        return res, ""
    before = _dirty(ctx)
    ctx.run(fix)
    after = _dirty(ctx)
    changed = [f for f, h in after.items() if before.get(f) != h]
    patterns: Any = ctx.state[STATE] or []
    # A test file nobody touched so far isn't ours to rewrite, not even its layout.
    tests = [f for f in changed if f not in before
             and any(fnmatch.fnmatch(f, p) or fnmatch.fnmatch(PurePosixPath(f).name, p) for p in patterns)]
    if tests:
        ctx.run(["git", "checkout", "-q", "--", *tests])
        changed = [f for f in changed if f not in tests]
    if not changed:
        return res, ""
    note = (f"(Only the formatting was wrong, so `{fix.strip()}` was run for you. It changed "
            + ", ".join(f"`{f}`" for f in changed[:10]) + "; read a file again before you edit it.)")
    return ctx.run(command), note
