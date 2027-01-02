"""Small local state store: in-flight claims (for crash recovery), heartbeat, transcripts.

GitLab labels are the source of truth for task state; this only covers what labels can't:
knowing which claims *this* deployment left behind if it was killed mid-task.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from .forge.base import Issue
from .tasking import project_dir_name


class StateStore:
    def __init__(self, state_dir: Path):
        self.dir = Path(state_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._inflight = self.dir / "inflight.json"
        self.heartbeat_path = self.dir / "heartbeat.json"

    def _atomic_write(self, path: Path, data: Any) -> None:
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, default=str))
        os.replace(tmp, path)

    def inflight(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self._inflight.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def mark_inflight(self, issue: Issue) -> None:
        with self._lock:
            data = self.inflight()
            data[issue.ref] = {"project_id": issue.project_id, "iid": issue.iid, "since": time.time()}
            self._atomic_write(self._inflight, data)

    def clear_inflight(self, ref: str) -> None:
        with self._lock:
            data = self.inflight()
            if data.pop(ref, None) is not None:
                self._atomic_write(self._inflight, data)

    # --- live workspaces: so a restart after a crash can save their unfinished work (progress.salvage)
    @property
    def _workspaces(self) -> Path:
        return self.dir / "workspaces.json"

    def workspaces(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self._workspaces.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def register_workspace(self, key: str, **info: Any) -> None:
        with self._lock:
            data = self.workspaces()
            data[key] = {**data.get(key, {}), **info, "since": time.time()}
            self._atomic_write(self._workspaces, data)

    def unregister_workspace(self, key: str) -> None:
        with self._lock:
            data = self.workspaces()
            if data.pop(key, None) is not None:
                self._atomic_write(self._workspaces, data)

    def heartbeat(self, **info: Any) -> None:
        self._atomic_write(self.heartbeat_path, {"ts": time.time(), **info})

    def read_heartbeat(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.heartbeat_path.read_text())
            return data if isinstance(data, dict) and "ts" in data else None
        except (OSError, ValueError):
            return None

    # ---------------------------------------------------------------- reviewer role
    # The authoritative "already reviewed" record is the marker in the agent's MR note; this cache
    # just avoids re-reading notes for unchanged MRs on every poll.
    def _review_state(self) -> dict[str, Any]:
        try:
            data = json.loads((self.dir / "review_state.json").read_text())
            if isinstance(data, dict):
                reviewed = data.get("reviewed")
                attempts = data.get("attempts")
                return {
                    "reviewed": reviewed if isinstance(reviewed, dict) else {},
                    "attempts": attempts if isinstance(attempts, dict) else {},
                }
        except (OSError, ValueError):
            pass
        return {"reviewed": {}, "attempts": {}}

    def _save_review_state(self, data: dict[str, Any]) -> None:
        self._atomic_write(self.dir / "review_state.json", data)

    def reviewed_sha(self, ref: str) -> str | None:
        return self._review_state()["reviewed"].get(ref)

    def set_reviewed(self, ref: str, sha: str) -> None:
        with self._lock:
            data = self._review_state()
            data["reviewed"][ref] = sha
            data["attempts"] = {k: v for k, v in data["attempts"].items() if not k.startswith(f"{ref}@")}
            self._save_review_state(data)

    def bump_attempts(self, key: str) -> int:
        with self._lock:
            data = self._review_state()
            data["attempts"][key] = data["attempts"].get(key, 0) + 1
            self._save_review_state(data)
            return data["attempts"][key]

    # ---------------------------------------------------------------- hand-off notes
    def _handoff_path(self, key: str) -> Path:
        tagged = key.replace("#", "__issue_").replace("!", "__mr_")
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in tagged)
        return self.dir / "handoffs" / f"{safe}.md"

    def save_handoff(self, key: str, text: str) -> None:
        if text:
            path = self._handoff_path(key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def load_handoff(self, key: str) -> str | None:
        try:
            return self._handoff_path(key).read_text() or None
        except OSError:
            return None

    def clear_handoff(self, key: str) -> None:
        self._handoff_path(key).unlink(missing_ok=True)

    def transcript_path(self, issue: Any) -> Path:
        stamp = time.strftime("%Y%m%dT%H%M%S")
        kind = getattr(issue, "TASKING_DIR", "issues")
        return self.dir / "runs" / project_dir_name(issue.project_path) / kind / str(issue.iid) / f"{stamp}.jsonl"
