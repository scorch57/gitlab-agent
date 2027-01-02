"""Turn tasking-directory scripts and Python files into tools."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import shlex
import sys
from pathlib import Path
from typing import Any

from ...tasking import ScriptSpec, TaskingContext
from .base import Tool, ToolContext, ToolError

log = logging.getLogger(__name__)


def _interpreter_for(path: Path) -> list[str]:
    resolved = path.resolve()
    if os.access(resolved, os.X_OK):
        return [str(resolved)]
    first = resolved.read_text(errors="ignore").split("\n", 1)[0]
    if first.startswith("#!"):
        shebang = first[2:].strip().split()
        if shebang:
            return shebang + [str(resolved)]
    if resolved.suffix == ".py":
        return [sys.executable, str(resolved)]
    return ["/bin/bash", str(resolved)]


def _argument_list(args: Any) -> list[str]:
    """The arguments as a list. Models also send one string ("--test sha"), or a list as text."""
    if isinstance(args, str):
        text = args.strip()
        try:
            args = json.loads(text) if text.startswith("[") else shlex.split(text)
        except ValueError:
            args = None
        if not isinstance(args, list):
            raise ToolError(f"`args` arrived as {text[:80]!r}, which isn't a list. Send it as a JSON list with one string per "
                            'argument, for example {"args": ["--test", "name"]}, or leave it out.')
    elif args is not None and not isinstance(args, (list, tuple)):
        raise ToolError(f"`args` arrived as {type(args).__name__}, which isn't a list. Send it as a JSON list with one string "
                        'per argument, for example {"args": ["--test", "name"]}, or leave it out.')
    out = [str(a) for a in (args or [])]
    if bad := next((a for a in out if re.search(r'"\s*,\s*"|^\[\s*"|"\]$', a)), None):
        raise ToolError(f"The argument {bad[:80]!r} looks like several arguments in one. Send `args` as a JSON list with one "
                        'string per argument, for example {"args": ["--test", "name"]}, or leave it out.')
    return out


def script_tool(spec: ScriptSpec) -> Tool:
    def handler(ctx: ToolContext, args: list[str] | None = None) -> str:
        argv = _argument_list(args)
        resolved = spec.path.resolve()
        env = {
            "AGENT_WORKSPACE": str(ctx.workspace),
            "AGENT_PROJECT_PATH": ctx.issue.project_path,
            "AGENT_ISSUE_IID": str(ctx.issue.iid),
            "AGENT_ISSUE_TITLE": ctx.issue.title,
            "AGENT_TASKING_LAYER_DIR": str(resolved.parent.parent),
        }
        return ctx.run(_interpreter_for(resolved) + argv, timeout=spec.timeout, extra_env=env).render()

    return Tool(
        name=spec.tool_name,
        description=f"{spec.description} (operator script from {spec.layer}; runs in the repository root)",
        parameters={
            "type": "object",
            "properties": {
                "args": {"type": "array", "items": {"type": "string"}, "description": "Command-line arguments"}
            },
            "required": [],
        },
        handler=handler,
        source=f"script:{spec.layer}",
    )


def load_python_tools(path: Path) -> list[Tool]:
    module_name = "gitlab_agent_user_tool_" + hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ToolError(f"Cannot import tool module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    tools = []
    for obj in vars(module).values():
        t = getattr(obj, "_agent_tool", None)
        if isinstance(t, Tool):
            t.source = f"python:{path.name}"
            tools.append(t)
    for t in getattr(module, "TOOLS", []) or []:
        if isinstance(t, Tool):
            tools.append(t)
    return tools


def tasking_tools(tasking: TaskingContext) -> list[Tool]:
    tools: dict[str, Tool] = {}
    for s in tasking.scripts:
        tools[s.tool_name] = script_tool(s)
    for f in tasking.tool_files:
        try:
            for t in load_python_tools(f):
                tools[t.name] = t
        except Exception:
            log.exception("Failed to load tools from %s; skipping", f)
    return list(tools.values())
