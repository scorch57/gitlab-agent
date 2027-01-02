"""Tool primitives shared by built-in tools, tasking scripts, and operator-written tools."""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ...forge.base import Issue

ToolHandler = Callable[..., str]

_SECRET_ENV = re.compile(
    r"(TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|APIKEY|PRIVATE_KEY|CREDENTIAL"
    r"|GIT_HTTP_EXTRAHEADER|GIT_CONFIG_PARAMETERS|GIT_CONFIG_VALUE_|GIT_SSH_COMMAND"
    r"|DATABASE_URL|REDIS_URL|SENTRY_DSN|KUBECONFIG|DOCKER_AUTH_CONFIG"
    r"|(?:^|_)(?:AUTH|SIGNING_KEY|SSH_KEY|ENCRYPTION_KEY|MASTER_KEY|ACCESS_KEY|DSN)$)",
    re.I,
)
_SECRET_PREFIXES = ("GITLAB", "GITHUB_", "LLM_", "OPENAI", "LITELLM", "ANTHROPIC", "AZURE", "AWS_", "GOOGLE_", "GITLAB_AGENT")
_SECRET_VALUE = re.compile(
    r"^(?:"
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|gl(?:pat|dt|rt|soat|cbt|oas|imt|ptt)-[A-Za-z0-9_-]{8,}"
    r"|gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r")"
)
_PROXY_ENV = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}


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
        elif _SECRET_VALUE.match(value.strip()):
            continue
        elif key.upper() in _PROXY_ENV and "@" in value:
            continue
        else:
            env[key] = value
    env.update(extra)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env.pop("GIT_ASKPASS", None)
    env.pop("SSH_AUTH_SOCK", None)
    return env


def truncate(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    tail_part = text[-tail:] if tail > 0 else ""
    return f"{text[:head]}\n\n... [{len(text) - limit} characters truncated] ...\n\n{tail_part}"


def _read_bounded(stream: Any, max_chars: int) -> tuple[list[str], list[str], list[int], threading.Thread]:
    """Read `stream` in chunks while capping RAM usage: keeps head and tail windows plus total char count."""
    head_limit = max(int(max_chars * 0.6), 4096)
    tail_limit = max(max_chars - head_limit, 4096)
    head_chunks: list[str] = []
    head_len = 0
    tail_chunks: list[str] = []
    tail_len = 0
    total = [0]

    def drain() -> None:
        nonlocal head_len, tail_len
        try:
            while chunk := stream.read(65536):
                total[0] += len(chunk)
                if head_len < head_limit:
                    take = chunk[:head_limit - head_len]
                    head_chunks.append(take)
                    head_len += len(take)
                tail_chunks.append(chunk)
                tail_len += len(chunk)
                while tail_len > tail_limit * 2 and len(tail_chunks) > 1:
                    tail_len -= len(tail_chunks.pop(0))
        except (OSError, ValueError):
            pass

    thread = threading.Thread(target=drain, daemon=True)
    thread.start()
    return head_chunks, tail_chunks, total, thread


def _render_bounded(head_chunks: list[str], tail_chunks: list[str], total: int, limit: int) -> str:
    if limit <= 0:
        return ""
    joined_tail = "".join(tail_chunks)
    if total <= limit:
        if len(joined_tail) >= total:
            return joined_tail
        return "".join(head_chunks)
    head = int(limit * 0.6)
    tail = limit - head
    head_text = "".join(head_chunks)[:head]
    tail_text = joined_tail[-tail:] if tail > 0 else ""
    return f"{head_text}\n\n... [{total - limit} characters truncated] ...\n\n{tail_text}"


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
        effective_timeout = self.command_timeout if (timeout is None or timeout <= 0) else timeout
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
        head_chunks, tail_chunks, total, reader = _read_bounded(proc.stdout, self.max_output_chars)  # type: ignore[misc]
        try:
            proc.wait(timeout=effective_timeout)
            reader.join(timeout=5)
            if proc.stdout:
                proc.stdout.close()
            return CommandResult(proc.returncode, _render_bounded(head_chunks, tail_chunks, total[0], self.max_output_chars))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            if proc.stdout:
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            reader.join(timeout=2)
            return CommandResult(-1, _render_bounded(head_chunks, tail_chunks, total[0], self.max_output_chars), timed_out=True)
