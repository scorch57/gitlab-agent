"""Tool primitives shared by built-in tools, tasking scripts, and operator-written tools."""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ...forge.base import Issue

ToolHandler = Callable[..., str]

_SECRET_ENV = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|CREDENTIAL)", re.I)
_SECRET_PREFIXES = ("GITLAB", "LLM_", "OPENAI", "LITELLM", "ANTHROPIC", "AZURE", "AWS_", "GOOGLE_", "GITLAB_AGENT")


class ToolError(Exception):
    """Raise from a tool to return a clean error message to the model."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    source: str = "builtin"

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


def tool(
    name: str | None = None,
    description: str | None = None,
    parameters: dict[str, Any] | None = None,
) -> Callable[[ToolHandler], ToolHandler]:
    """Decorator for operator-written tools placed in ``<tasking>/**/tools/*.py``.

    The decorated function receives a :class:`ToolContext` first, then the model's
    arguments as keyword arguments, and returns a string shown to the model::

        from gitlab_agent.sdk import tool

        @tool(description="Count TODO comments", parameters={
            "type": "object", "properties": {"path": {"type": "string"}}, "required": []})
        def count_todos(ctx, path="."):
            return ctx.run(["grep", "-rc", "TODO", path]).output
    """

    def decorator(fn: ToolHandler) -> ToolHandler:
        fn._agent_tool = Tool(  # type: ignore[attr-defined]
            name=name or fn.__name__,
            description=description or (fn.__doc__ or fn.__name__).strip(),
            parameters=parameters or {"type": "object", "properties": {}, "required": []},
            handler=fn,
            source="custom",
        )
        return fn

    return decorator


@dataclass
class CommandResult:
    exit_code: int
    output: str
    timed_out: bool = False

    def render(self) -> str:
        status = "TIMED OUT" if self.timed_out else f"exit code {self.exit_code}"
        return f"[{status}]\n{self.output}"


def scrubbed_env(passthrough: list[str], extra: dict[str, str]) -> dict[str, str]:
    """Environment for commands the model runs: host env minus anything secret-looking."""
    env = {}
    for key, value in os.environ.items():
        if key in passthrough:
            env[key] = value
        elif key.upper().startswith(_SECRET_PREFIXES) or _SECRET_ENV.search(key):
            continue
        else:
            env[key] = value
    env.update(extra)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GIT_ASKPASS", None)
    env.pop("SSH_AUTH_SOCK", None)
    return env


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n\n... [{len(text) - limit} characters truncated] ...\n\n{text[-tail:]}"


@dataclass
class ToolContext:
    workspace: Path
    issue: Issue
    env: dict[str, str]
    command_timeout: int
    max_output_chars: int
    log: logging.Logger = field(default_factory=lambda: logging.getLogger("gitlab_agent.tools"))
    state: dict[str, Any] = field(default_factory=dict)  # scratch space shared across tool calls

    def resolve(self, path: str, *, allow_git_dir: bool = False) -> Path:
        """Resolve a model-supplied path, refusing anything outside the workspace."""
        root = self.workspace.resolve()
        candidate = (root / path).resolve() if not os.path.isabs(path) else Path(path).resolve()
        if candidate != root and root not in candidate.parents:
            raise ToolError(f"Path {path!r} is outside the repository workspace")
        rel = candidate.relative_to(root)
        if not allow_git_dir and rel.parts and rel.parts[0] == ".git":
            raise ToolError("Direct access to the .git directory is not allowed")
        return candidate

    def run(
        self,
        command: str | list[str],
        *,
        timeout: int | None = None,
        cwd: Path | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> CommandResult:
        env = dict(self.env)
        if extra_env:
            env.update(extra_env)
        try:
            proc = subprocess.Popen(
                command,
                shell=isinstance(command, str),
                executable="/bin/bash" if isinstance(command, str) else None,
                cwd=str(cwd or self.workspace),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                start_new_session=True,  # own process group so a timeout kills the whole tree
            )
        except (FileNotFoundError, PermissionError) as exc:
            return CommandResult(127, str(exc))
        try:
            out, _ = proc.communicate(timeout=timeout or self.command_timeout)
            return CommandResult(proc.returncode, truncate(out or "", self.max_output_chars))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            out, _ = proc.communicate()
            return CommandResult(-1, truncate(out or "", self.max_output_chars), timed_out=True)
