"""Built-in tools available to every task."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError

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
    start = max(start_line, 1)
    end = min(end_line or len(lines), len(lines))
    body = "\n".join(f"{i:>6}\t{lines[i - 1]}" for i in range(start, end + 1))
    header = f"{path} (lines {start}-{end} of {len(lines)})\n"
    from .base import truncate

    return header + truncate(body, ctx.max_output_chars)


def write_file(ctx: ToolContext, path: str, content: str) -> str:
    target = ctx.resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    existed = target.exists()
    target.write_text(content)
    return f"{'Overwrote' if existed else 'Created'} {path} ({len(content)} chars)"


def edit_file(ctx: ToolContext, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
    target = ctx.resolve(path)
    if not target.is_file():
        raise ToolError(f"File not found: {path}")
    text = target.read_text()
    count = text.count(old_string)
    if count == 0:
        raise ToolError("old_string was not found in the file. Re-read the file and copy the exact text.")
    if count > 1 and not replace_all:
        raise ToolError(f"old_string occurs {count} times; add surrounding context or set replace_all=true")
    target.write_text(text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1))
    return f"Edited {path} ({count if replace_all else 1} replacement(s))"


def delete_file(ctx: ToolContext, path: str) -> str:
    target = ctx.resolve(path)
    if target == ctx.workspace.resolve():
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
    if shutil.which("rg"):
        cmd = ["rg", "--line-number", "--no-heading", "--color=never", "-m", "50", "--hidden", "-g", "!.git"]
        if glob:
            cmd += ["-g", glob]
        cmd += ["-e", pattern, str(root)]
        res = ctx.run(cmd)
        out = res.output.replace(str(ctx.workspace.resolve()) + "/", "")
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
                            hits.append(f"{p.relative_to(ctx.workspace)}:{i}:{line}")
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
        "Call when the task cannot be completed: requirements are ambiguous, information or access is missing, "
        "or the request is unsafe. Explain why and what you need; it is posted on the issue."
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
