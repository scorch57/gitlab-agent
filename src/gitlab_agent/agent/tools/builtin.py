"""Built-in tools available to every task."""

from __future__ import annotations

import difflib
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .. import build_files
from ...best_state import count as count_results
from ..edits import indentation_match
from .base import Tool, ToolContext, ToolError
from .formatters import run_check

FINISH = "finish"
GIVE_UP = "give_up"

_SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "dist", "build"}


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": required}


# ----------------------------------------------------------------------------- file tools
def list_files(ctx: ToolContext, path: str = ".", max_depth: int = 3, max_entries: int = 400) -> str:
    root = ctx.resolve(path)
    if not root.is_dir():
        raise ToolError(f"{path} is not a directory")
    lines: list[str] = []
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        depth = len(Path(dirpath).parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        rel = Path(dirpath).relative_to(ctx.workspace.resolve())
        for d in dirnames:
            lines.append(f"{rel / d}/")
        for f in sorted(filenames):
            lines.append(str(rel / f))
        if len(lines) >= max_entries:
            lines = lines[:max_entries] + [f"... (truncated at {max_entries} entries)"]
            break
    return "\n".join(l.removeprefix("./") for l in lines) or "(empty)"


def read_file(ctx: ToolContext, path: str, start_line: int = 1, end_line: int | None = None) -> str:
    target = ctx.resolve(path)
    if not target.is_file():
        raise ToolError(f"File not found: {path}")
    data = target.read_bytes()
    if b"\0" in data[:8000]:
        return f"{path} appears to be a binary file ({len(data)} bytes)"
    lines = data.decode("utf-8", "replace").splitlines()
    start = max(start_line or 1, 1)
    end = min(end_line if end_line is not None else len(lines), len(lines))
    body = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(start, end + 1))
    header = f"{path} (lines {start}-{end} of {len(lines)})\n"
    limit = ctx.max_output_chars
    if len(body) > limit and end > start:
        # Name the lines left out: "lines 1-320 of 320" over a silent gap makes a model think code is missing.
        rows, head, used = body.split("\n"), 0, 0
        while head < len(rows) - 1 and used + len(rows[head]) + 1 <= limit * 0.6:
            used += len(rows[head]) + 1
            head += 1
        tail = len(rows)
        while tail > head + 1 and used + len(rows[tail - 1]) + 1 <= limit:
            used += len(rows[tail - 1]) + 1
            tail -= 1
        if head and tail > head:
            first, last = start + head, start + tail - 1
            gap = (f"... [lines {first}-{last} truncated: they are in the file but too long to show here; read them with "
                   f"start_line={first}, end_line={last}] ...")
            return (f"{path} (lines {start}-{end} of {len(lines)}, without {first}-{last})\n"
                    + "\n".join([*rows[:head], "", gap, "", *rows[tail:]]))
    from .base import truncate

    return header + truncate(body, limit)


CHECK_BUILT = "check_files_are_built"       # in ToolContext.state, set from the runner section
CONFIRM_REWRITES = "confirm_rewrites"       # the same
EARLIER_WORK = "earlier_work"               # uncommitted files when the run started: {path: text}
CHECK_SCORE = "check_score"                 # what the last run_checks counted, see best_state.count
CHECKS_FAILED = "checks_failed"             # whether the last run_checks failed


def uncommitted_files(workspace: Path) -> dict[str, str]:
    """Changed and new files that no commit has yet: the restored work of an earlier attempt."""
    names = []
    try:
        for args in (["diff", "--name-only", "HEAD"], ["ls-files", "-o", "--exclude-standard"]):
            res = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=workspace, capture_output=True, timeout=60)
            names += res.stdout.decode("utf-8", "replace").splitlines() if res.returncode == 0 else []
        files = [(n, workspace / n) for n in names[:500]]
        return {n: f.read_text("utf-8", "replace") for n, f in files
                if f.is_file() and not f.is_symlink() and f.stat().st_size < 400_000}
    except (OSError, subprocess.SubprocessError):
        return {}


def _significant(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if len(l.strip()) > 2]


def _loses_committed_work(ctx: ToolContext, target: Path, content: str) -> str:
    """Why overwriting a file looks like a mistake, or ''. Asked once per file: the next call goes through."""
    if not ctx.state.get(CONFIRM_REWRITES) or not target.is_file():
        return ""
    name = target.relative_to(ctx.workspace.resolve()).as_posix()
    asked = ctx.state.setdefault("rewrites_asked", set())
    if name in asked:
        return ""
    res = subprocess.run(["git", "show", f"HEAD:{name}"], cwd=ctx.workspace, capture_output=True)
    versions = [("finished, committed work", res.stdout.decode("utf-8", "replace"), 10)] if res.returncode == 0 else []
    if earlier := ctx.state.get(EARLIER_WORK, {}).get(name):
        versions.append(("work of an earlier attempt", earlier, 30))
    kept = {l.strip() for l in content.splitlines()}
    for what, text, at_least in versions:
        old = _significant(text)
        lost = sum(l not in kept for l in old)
        if len(old) >= at_least and lost >= 0.6 * len(old):
            break
    else:
        return ""
    asked.add(name)
    return (f"Not written yet: {name} is {what}, and this text would drop {lost} of its {len(old)} lines. "
            "Don't write a file again from memory to change a part of it: read it, and change only the lines you need with "
            "`edit_file`. If the whole file really has to be replaced, send the same call again and it will be written.")


def write_file(ctx: ToolContext, path: str, content: str) -> str:
    target = ctx.resolve(path)
    if why := _loses_committed_work(ctx, target, content):
        raise ToolError(why)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    if existed and target.is_file() and target.read_bytes() == content.encode():
        raise ToolError(f"Nothing changed: {path} already has exactly this content. If you meant to change something, change it "
                        "with `edit_file`; otherwise move on to the next step.")
    target.write_text(content)
    return f"{'Overwrote' if existed else 'Created'} {path} ({len(content)} chars)"


_NO_EFFECT = ("Nothing changed: old_string and new_string are the same, so {path} is as it was and an error in it is still "
              "there. Decide what the lines should say instead. If they are right, the cause is somewhere else.")


def edit_file(ctx: ToolContext, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    target = ctx.resolve(path)
    if not target.is_file():
        raise ToolError(f"File not found: {path}")
    if not old_string:
        raise ToolError("old_string is empty. Use write_file to create or replace a file, or quote real text to replace.")
    text = target.read_text()
    count = text.count(old_string)
    if count == 0:
        match = indentation_match(text, old_string, new_string)
        if match is None or match.result is None:
            hint = _not_found_hint(text, old_string, new_string)
            raise ToolError(f"{hint}\n{match.problem}" if match and "already in the file" not in hint else hint)
        if match.result == text:
            raise ToolError(_NO_EFFECT.format(path=path))
        target.write_text(match.result)
        return (f"Edited {path} (1 replacement(s)) at line {match.line}. old_string had different indentation from the "
                "file, so new_string was re-indented to fit; check it if indentation matters here.")
    if count > 1 and not replace_all:
        raise ToolError(_which_place(text, old_string, count))
    if old_string == new_string:
        raise ToolError(_NO_EFFECT.format(path=path))
    target.write_text(text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1))
    return f"Edited {path} ({count if replace_all else 1} replacement(s))"


LONG_EDIT_LINES = 25


def _which_place(text: str, old: str, count: int) -> str:
    """Where a text that isn't unique stands, and the nearest line above each place that tells them apart."""
    lines, starts, at = text.splitlines(), [], text.find(old)
    while at >= 0 and len(starts) < 6:
        starts.append(text.count("\n", 0, at))
        at = text.find(old, at + len(old))
    up = 1                                 # how far above the places differ
    while up < 60 and len({lines[s - up] if s >= up else f"(start of the file {s})" for s in starts}) < len(starts):
        up += 1
    spots = []
    for s in starts:
        above = next((lines[n].strip() for n in range(s - up, -1, -1) if lines[n].strip()), "")
        spots.append(f"- line {s + 1}" + (f", below `{above[:100]}`" if above else ""))
    return (f"Nothing changed: old_string occurs {count} times in the file:\n" + "\n".join(spots) + "\nDecide which place you mean, and start "
            "old_string at the line named above it, so it is unique. replace_all=true would change every one of them, so use it only if all "
            f"{count} are wrong in the same way.")


def _where_it_differs(lines: list[str], want: list[str], start: int) -> str:
    """For a long old_string: only the places that differ. The whole passage again would hide them."""
    lo = max(0, start - 3)
    found = lines[lo:start + len(want) + 3]
    spots = []
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(None, want, found, autojunk=False).get_opcodes():
        if op == "equal" or (op == "insert" and (a1 == 0 or a1 == len(want))):      # only the margin around the passage
            continue
        yours = "\n".join(f"      | {l}" for l in want[a1:a2][:6]) or "      (nothing)"
        file = "\n".join(f"{lo + b1 + n + 1:>6}\t{l}" for n, l in enumerate(found[b1:b2][:6])) or "      (nothing)"
        spots.append(f"In your old_string:\n{yours}\nIn the file, at line {lo + b1 + 1}:\n{file}")
    return (f"old_string was not found in the file. It is {len(want)} lines long and differs from the file in "
            f"{len(spots)} place(s):\n" + "\n".join(spots[:4]) + "\nDon't send the whole passage again: replace only the few "
            "lines that have to change, and copy them from the file (3 to 10 lines are enough).")


def _not_found_hint(text: str, old: str, new: str) -> str:
    """Explain a failed edit: already applied, or show the closest matching lines to copy from."""
    lines = text.splitlines()
    if new and new.strip() and new in text:
        line = text[: text.index(new)].count("\n") + 1
        return (f"old_string was not found, but new_string is already in the file (line {line}). "
                "This change looks done already; move on to the next step.")
    if not old.strip():
        return "old_string is empty or only whitespace. Use write_file to create a file, or quote real text to replace."
    want = old.strip("\n").splitlines() or [old]
    size = len(want)
    target = "\n".join(w.strip() for w in want)
    best, best_ratio = 0, 0.0
    for i in range(0, max(1, len(lines) - size + 1)):
        window = "\n".join(l.strip() for l in lines[i:i + size])
        ratio = difflib.SequenceMatcher(None, target, window, autojunk=False).ratio()
        if ratio > best_ratio:
            best, best_ratio = i, ratio
    if best_ratio >= 0.5 and size > LONG_EDIT_LINES:
        return _where_it_differs(lines, want, best)
    if best_ratio < 0.5 or not lines:
        return ("old_string was not found in the file, and nothing similar was found. If you already made this "
                "change, move on; otherwise re-read the file and copy the exact text.")
    lo, hi = max(0, best - 2), min(len(lines), best + size + 2)
    snippet = "\n".join(f"{n + 1:>6}\t{lines[n]}" for n in range(lo, hi))
    return ("old_string was not found in the file. The closest match (lines "
            f"{best + 1}-{best + size}) is shown below; copy the exact text from it, including whitespace, "
            f"or re-read the file:\n{snippet}")


def delete_file(ctx: ToolContext, path: str) -> str:
    root = ctx.workspace.resolve()
    raw = (root / path) if not os.path.isabs(path) else Path(path)
    parent = raw.parent.resolve()
    if parent != root and root not in parent.parents:
        raise ToolError(f"Path {path!r} is outside the repository workspace")
    link = parent / raw.name
    if link.is_symlink():
        rel = link.relative_to(root)
        if rel.parts and rel.parts[0] == ".git":
            raise ToolError("Direct access to the .git directory is not allowed")
        link.unlink()
        return f"Deleted {path}"
    target = ctx.resolve(path)
    if target == root:
        raise ToolError("Refusing to delete the repository root")
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()
    else:
        raise ToolError(f"Not found: {path}")
    return f"Deleted {path}"


def search(ctx: ToolContext, pattern: str, path: str = ".", glob: str | None = None, max_results: int = 200) -> str:
    root = ctx.resolve(path)
    workspace_root = ctx.workspace.resolve()
    if shutil.which("rg"):
        cmd = ["rg", "--line-number", "--no-heading", "--color=never", "-m", "50", "--hidden"]
        if glob:
            cmd += ["-g", glob]
        # Place .git exclusions last so user-supplied globs cannot re-include .git.
        cmd += ["-g", "!.git", "-g", "!.git/**", "-e", pattern, str(root)]
        res = ctx.run(cmd)
        out = res.output.replace(str(workspace_root) + "/", "")
    else:  # pragma: no cover - rg is installed in the image
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"Invalid regex: {exc}")
        hits = []
        for p in root.rglob(glob or "*"):
            if p.is_file() and not set(p.parts) & _SKIP_DIRS:
                try:
                    for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                        if rx.search(line):
                            hits.append(f"{p.relative_to(workspace_root)}:{i}:{line}")
                except OSError:
                    continue
        out = "\n".join(hits)
    lines = out.splitlines()
    if len(lines) > max_results:
        lines = lines[:max_results] + [f"... ({len(lines) - max_results} more matches)"]
    return "\n".join(lines) or "No matches."


def git_diff(ctx: ToolContext, stat_only: bool = False) -> str:
    status = ctx.run(["git", "status", "--short"]).output
    diff_args = ["git", "diff", "HEAD", "--stat"] if stat_only else ["git", "diff", "HEAD"]
    ctx.run(["git", "add", "-N", "."])  # include untracked files in the diff (intent-to-add)
    diff = ctx.run(diff_args).output
    return f"git status:\n{status or '(clean)'}\n\n{diff or '(no diff)'}"


# ----------------------------------------------------------------------------- shell
def make_run_command(denied: list[str]) -> Tool:
    patterns = [re.compile(p) for p in denied]

    def run_command(ctx: ToolContext, command: str, timeout_seconds: int | None = None) -> str:
        for rx in patterns:
            if rx.search(command):
                raise ToolError(
                    f"Command refused by policy (matches {rx.pattern!r}). Pushing, remotes and credentials "
                    "are handled by the orchestrator; just make your changes in the working tree."
                )
        if timeout_seconds is not None:
            if timeout_seconds <= 0:
                raise ToolError("timeout_seconds must be positive")
            timeout_seconds = min(timeout_seconds, ctx.command_timeout)
        return ctx.run(command, timeout=timeout_seconds).render()

    return Tool(
        name="run_command",
        description=(
            "Run a bash command in the repository root (e.g. build, test, lint, install deps). Non-interactive; "
            "stdout+stderr are returned. Do not push or change git remotes - the orchestrator does that."
        ),
        parameters=_obj(
            {
                "command": {"type": "string", "description": "Bash command to execute"},
                "timeout_seconds": {"type": "integer", "description": "Optional timeout override"},
            },
            ["command"],
        ),
        handler=run_command,
    )


# ----------------------------------------------------------------------------- checks
_NOISE_PREFIXES = ("Compiling ", "Checking ", "Downloaded ", "Downloading ", "Updating ", "Locking ", "Adding ",
                   "Fresh ", "Blocking ", "Building ", "Documenting ", "Installing ", "Collecting ")


def condense_output(text: str, limit: int = 4000) -> str:
    """Drop build progress noise and keep the beginning, where the first (most useful) errors are."""
    kept = [l for l in text.splitlines() if not l.strip().startswith(_NOISE_PREFIXES)]
    out = "\n".join(kept).strip()
    if len(out) > limit:
        out = out[:limit] + f"\n... ({len(out) - limit} more characters; fix the first errors and re-run)"
    return out


def make_run_checks(commands: list[str]) -> Tool:
    def run_checks(ctx: ToolContext) -> str:
        parts, failed, results = [], 0, []
        for cmd in commands:
            res, note = run_check(ctx, cmd)
            results.append((res.exit_code, res.output))
            if res.exit_code == 0:
                parts.append(f"PASS  {cmd}" + (f"\n{note}" if note else ""))
            else:
                failed += 1
                status = "TIMED OUT" if res.timed_out else f"exit {res.exit_code}"
                parts.append(f"FAIL  {cmd}  ({status})\n{condense_output(res.output)}" + (f"\n{note}" if note else ""))
        ctx.state[CHECKS_FAILED] = bool(failed)
        ctx.state[CHECK_SCORE] = count_results(results)
        if ctx.state.get(CHECK_BUILT) and (unbuilt := build_files.problem(ctx.workspace)):
            ctx.state[CHECKS_FAILED] = True
            ctx.state.pop(CHECK_SCORE)          # it says nothing about the files that were left out
            return (f"Not done: the checks {'pass' if not failed else 'ran'}, but not on everything.\n\nFAIL  files in the build\n"
                    f"{unbuilt}\n\n" + "\n\n".join(parts))
        head = "All checks pass." if not failed else f"{failed} of {len(commands)} checks failed."
        return head + "\n\n" + "\n\n".join(parts)

    return Tool(
        name="run_checks",
        description=("Run the project's required checks (the same commands verified when you finish) and get a "
                     "concise pass/fail report with the first errors. Use it after each fix."),
        parameters=_obj({}, []),
        handler=run_checks,
    )


# ----------------------------------------------------------------------------- control tools (handled by the loop)
FINISH_TOOL = Tool(
    name=FINISH,
    description=(
        "Call when the task is complete and all changes are in the working tree. The orchestrator will commit, "
        "push a branch and open the merge request. Provide a reviewer-facing summary."
    ),
    parameters=_obj(
        {
            "summary": {"type": "string", "description": "Markdown summary of what changed and why, plus how it was verified"},
            "commit_message": {"type": "string", "description": "Concise conventional commit message (first line <= 72 chars)"},
            "mr_title": {"type": "string", "description": "Optional merge request title"},
        },
        ["summary", "commit_message"],
    ),
    handler=lambda ctx, **kw: "ok",
)

GIVE_UP_TOOL = Tool(
    name=GIVE_UP,
    description=(
        "Call when the task cannot be completed: requirements are genuinely ambiguous, information or access is "
        "missing, or the request is unsafe. Not for errors in your own code: fix those. Quote what's unclear and "
        "ask specific questions the issue doesn't already answer; this is posted on the issue."
    ),
    parameters=_obj(
        {
            "reason": {"type": "string", "description": "Why the task cannot be completed"},
            "questions": {"type": "array", "items": {"type": "string"}, "description": "Questions for the issue author"},
        },
        ["reason"],
    ),
    handler=lambda ctx, **kw: "ok",
)


def readonly_tools(allow_shell: bool, denied_command_patterns: list[str]) -> list[Tool]:
    """Tools that only inspect the repository (plus an optional shell)."""
    tools = [
        Tool("list_files", "List files in a directory of the repository (skips .git, node_modules, ...).",
             _obj({"path": {"type": "string"}, "max_depth": {"type": "integer"}}, []), list_files),
        Tool("read_file", "Read a text file with line numbers. Use start_line/end_line for large files.",
             _obj({"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
                  ["path"]), read_file),
        Tool("search", "Regex search across the repository (ripgrep). Optional glob filter such as '*.py'.",
             _obj({"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}},
                  ["pattern"]), search),
    ]
    if allow_shell:
        tools.append(make_run_command(denied_command_patterns))
    return tools


def builtin_tools(allow_shell: bool, denied_command_patterns: list[str]) -> list[Tool]:
    tools = [
        Tool("list_files", "List files in a directory of the repository (skips .git, node_modules, ...).",
             _obj({"path": {"type": "string"}, "max_depth": {"type": "integer"}}, []), list_files),
        Tool("read_file", "Read a text file with line numbers. Use start_line/end_line for large files.",
             _obj({"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
                  ["path"]), read_file),
        Tool("write_file", "Create or overwrite a file with the given content.",
             _obj({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]), write_file),
        Tool("edit_file", "Replace an exact string in a file. old_string must match exactly (including whitespace).",
             _obj({"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
                   "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]), edit_file),
        Tool("delete_file", "Delete a file or directory in the repository.",
             _obj({"path": {"type": "string"}}, ["path"]), delete_file),
        Tool("search", "Regex search across the repository (ripgrep). Optional glob filter such as '*.py'.",
             _obj({"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}},
                  ["pattern"]), search),
        Tool("git_diff", "Show git status and the diff of all changes made so far.",
             _obj({"stat_only": {"type": "boolean"}}, []), git_diff),
    ]
    if allow_shell:
        tools.append(make_run_command(denied_command_patterns))
    tools += [FINISH_TOOL, GIVE_UP_TOOL]
    return tools


def make_checklist_tool() -> Tool:
    """`update_checklist`: tick / add task-list items on the issue the agent is working (needs ctx.state["checklist"])."""

    def update_checklist(ctx: ToolContext, add: list[str] | None = None, under: str | None = None,
                         check: list[str] | None = None, uncheck: list[str] | None = None) -> str:
        from ...checklist import ChecklistError
        sync = ctx.state.get("checklist")
        if sync is None:
            return "Checklist updates are not available for this task."
        if check and ctx.state.get(CHECKS_FAILED):
            raise ToolError("Nothing was ticked: the checks failed the last time they ran, so none of this is done yet. Get "
                            "`run_checks` to pass first, then tick what it confirms.")
        try:
            return sync.update(add=add, under=under, check=check, uncheck=uncheck)
        except ChecklistError as exc:
            raise ToolError(str(exc))
        except ToolError:
            raise
        except Exception as exc:    # GitLab hiccup: progress tracking must never stop the real work
            return f"Could not update the issue checklist ({type(exc).__name__}: {exc}). Carry on with the task."

    return Tool(
        "update_checklist",
        "Keep the issue's task-list checkboxes (`- [ ] item`) up to date so people can follow your progress. "
        "`add`: new sub-item texts, nested under the existing item named in `under` (or, with no `under`, listed in a "
        "Progress section). `check` / `uncheck`: items to tick or untick, by their text (a distinctive part is enough). "
        "Call with no arguments to see the current checklist. Never reword or remove existing items.",
        _obj({
            "add": {"type": "array", "items": {"type": "string"},
                    "description": "Short texts of new checklist items (one concrete deliverable each)."},
            "under": {"type": "string", "description": "Text of the existing item to nest the new items under."},
            "check": {"type": "array", "items": {"type": "string"}, "description": "Items to tick as done."},
            "uncheck": {"type": "array", "items": {"type": "string"}, "description": "Items to untick."},
        }, []),
        update_checklist,
    )
