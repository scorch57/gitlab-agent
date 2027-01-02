"""Why did a task fail, and is it worth retrying automatically?

Every `agent::failed` the developer sets now carries a kind:

* ``temporary``: the model gateway, GitLab or the network was unavailable (timeouts, refused connections, 429,
  5xx). Retried a few times with growing waits, once the services answer again.
* ``budget``: the run hit its iteration/time limit or got stuck. Retried once after a pause, from its hand-off notes.
* ``checks``: its own verification (build, lint, tests) still failed at the end. Retried once, from its notes.
* ``spend``: the gateway's dollar budget ran out. Continued from the saved work once there is budget again.
* ``human``: anything else: a protected test changed, permission denied or branch protected, a setup command
  failed, the model isn't making real tool calls, or an error it can't classify. Never retried automatically.

The kind is written as a hidden marker in the failure comment and kept in the agent's state
(``failures.json``), so checking for work doesn't cost an API call per failed issue.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .spending import is_spent

TEMPORARY, BUDGET, CHECKS, SPEND, HUMAN = "temporary", "budget", "checks", "spend", "human"
KIND_TEXT = {
    TEMPORARY: "a service was temporarily unavailable",
    BUDGET: "the run got stuck or used up its steps",
    CHECKS: "its own checks still failed",
    SPEND: "the model gateway's budget was used up",
    HUMAN: "this needs a person",
}
MARKER_RX = re.compile(r"<!-- gitlab-agent-failure (?P<attrs>[^>]*?) -->")

_NETWORK_RX = re.compile(
    r"could not resolve host|name or service not known|temporary failure in name resolution|connection (?:timed out|"
    r"refused|reset)|timed out|timeout|network is unreachable|no route to host|early eof|rpc failed|"
    r"remote end hung up|unable to access|gnutls|tls handshake|ssl_error|eof occurred|bad gateway|"
    r"service unavailable|gateway time-?out|too many requests|rate limit|\b50[0234]\b|\b429\b", re.I)
_HUMAN_GIT_RX = re.compile(r"protected branch|pre-receive hook declined|permission denied|\b40[13]\b|"
                           r"non-fast-forward|authentication failed|not allowed to push", re.I)


_GATEWAY_RX = re.compile(r"Model gateway error: (?P<name>\w+)(?P<rest>.*)", re.S)
_TEMPORARY_NAMES = {"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
                    "ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "TimeoutError",
                    "ConnectionResetError", "ConnectionRefusedError", "RemoteDisconnected"}


def classify_text(text: str) -> tuple[str, str] | None:
    """Classify an error message; None if it says nothing either way."""
    if is_spent(text):
        return SPEND, "the gateway's budget was used up"
    m = _GATEWAY_RX.search(text or "")
    if m:                                  # the agent loop's own report of a failed model call
        name, rest = m.group("name"), m.group("rest")
        code = re.search(r"Error code: (\d{3})", rest)
        if name in _TEMPORARY_NAMES or (code and (code.group(1) == "429" or code.group(1).startswith("5"))):
            return TEMPORARY, f"model gateway: {name}"
        return HUMAN, f"model gateway: {name}" + (f" (HTTP {code.group(1)})" if code else "")
    if _HUMAN_GIT_RX.search(text or ""):
        return HUMAN, _first_line(text)
    if _NETWORK_RX.search(text or ""):
        return TEMPORARY, _first_line(text)
    return None


def classify_exception(exc: BaseException) -> tuple[str, str]:
    """(kind, short reason) for an exception that ended a task."""
    name = type(exc).__name__
    text = f"{name}: {exc}"
    if is_spent(text):
        return SPEND, "the gateway's budget was used up"
    status = _status_code(exc)
    if status is not None:
        if status == 429 or status >= 500:
            return TEMPORARY, f"{name} (HTTP {status})"
        return HUMAN, f"{name} (HTTP {status})"
    if name in _TEMPORARY_NAMES:
        return TEMPORARY, name
    return classify_text(text) or (HUMAN, _first_line(text))


def classify_result(status: str, detail: str) -> tuple[str, str]:
    """(kind, reason) for a run that ended without completing (not an exception)."""
    from .agent.loop import ERROR, EXHAUSTED, STUCK, TOOL_CALLING_PROBLEM, VERIFY_FAILED
    if status in (EXHAUSTED, STUCK):
        return BUDGET, f"run ended: {status}"
    if status == VERIFY_FAILED:
        return CHECKS, "verification failed"
    if status == ERROR and detail and detail.strip() == TOOL_CALLING_PROBLEM.strip():
        return HUMAN, "the model isn't making real tool calls"
    if detail and "already exist on" not in detail:
        found = classify_text(detail)
        if found:
            return found
    return HUMAN, _first_line(detail or status)


def _status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "response_code", "code"):
        v = getattr(exc, attr, None)
        if isinstance(v, int) and 100 <= v < 600:
            return v
    resp = getattr(exc, "response", None)
    v = getattr(resp, "status_code", None)
    return v if isinstance(v, int) else None


def _first_line(text: str) -> str:
    return (text or "").strip().splitlines()[0][:200] if (text or "").strip() else ""


def marker(kind: str, attempt: int, reason: str) -> str:
    reason = re.sub(r"[^\w .:()/-]", "", reason)[:120]
    return (f"<!-- gitlab-agent-failure kind={kind} retries={attempt} "
            f"at={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} reason=\"{reason}\" -->")


# ----------------------------------------------------------------------------- state
@dataclass
class FailureRecord:
    kind: str
    reason: str
    at: float                                            # when it failed (epoch seconds)
    used: dict[str, int] = field(default_factory=dict)   # automatic retries already made, per kind
    pending_retry: bool = False                          # set when we remove the label ourselves


_FAILURE_LOCKS: dict[Path, threading.Lock] = {}
_FAILURE_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    key = path.resolve()
    with _FAILURE_LOCKS_GUARD:
        lock = _FAILURE_LOCKS.get(key)
        if lock is None:
            lock = _FAILURE_LOCKS[key] = threading.Lock()
        return lock


class FailureLog:
    def __init__(self, state_dir: Path):
        self.path = Path(state_dir) / "failures.json"
        self._lock = _lock_for(self.path)

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data: dict[str, Any]) -> None:
        import os

        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(self.path)

    def get(self, ref: str) -> FailureRecord | None:
        with self._lock:
            raw = self._read().get(ref)
        return FailureRecord(**raw) if isinstance(raw, dict) else None

    def put(self, ref: str, rec: FailureRecord) -> None:
        with self._lock:
            data = self._read()
            data[ref] = rec.__dict__
            self._write(data)

    def clear(self, ref: str) -> None:
        with self._lock:
            data = self._read()
            if data.pop(ref, None) is not None:
                self._write(data)

    def started(self, ref: str) -> None:
        """The issue is being worked again. If a human (not us) removed the label, start the counts afresh."""
        with self._lock:
            data = self._read()
            raw = data.get(ref)
            if not raw:
                return
            if raw.get("pending_retry"):
                raw["pending_retry"] = False
            else:
                data.pop(ref)
            self._write(data)


def plan(cfg: Any, kind: str, used: int) -> tuple[bool, int]:
    """(will retry, wait minutes) for the next automatic retry of `kind` after `used` retries."""
    if not cfg.enabled or kind == HUMAN:
        return False, 0
    policy = getattr(cfg, kind, None)
    if policy is None or used >= policy.retries:
        return False, 0
    waits = policy.wait_minutes or [30]
    return True, waits[min(used, len(waits) - 1)]
