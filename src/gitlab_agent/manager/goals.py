"""Goals for the project manager role, and the markers it leaves on the issues it creates."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ..config import Config
from ..forge.base import Issue, Milestone

CREATED_RX = re.compile(r"<!-- gitlab-agent:pm goal=(?P<goal>[\w.-]+)(?: depends=(?P<deps>[-\d,]*))? -->")
_FOOTER_RX = re.compile(r"(?:\n[ \t]*-{3,}[ \t]*)?\n?[ \t]*<sub>\s*Created by [^\n]*?\(project manager\)[^\n]*?</sub>[ \t]*")
_ANY_MARKER_RX = re.compile(r"\n?[ \t]*<!--\s*gitlab-agent:pm(?:-status)?\b.*?-->", re.S)
STATUS_RX = re.compile(r"<!-- gitlab-agent:pm-status goal=(?P<goal>[\w.-]+) -->")


@dataclass
class Goal:
    """The end goal of a project, or of one project stage (an active milestone)."""

    TASKING_DIR: ClassVar[str] = "goals"   # per-goal tasking layer: projects/<p>/goals/<iid>/

    project_id: int
    project_path: str
    default_branch: str
    clone_url: str
    kind: str                       # "project" | "milestone"
    title: str
    text: str
    source: str                     # where the goal text came from, for people
    milestone: Milestone | None = None
    project_goal: str = ""          # the overall project goal, as context for a stage goal
    labels: list[str] = field(default_factory=list)   # resolve_tasking compatibility (no label layers)

    @property
    def iid(self) -> int:
        return self.milestone.iid if self.milestone else 0

    @property
    def key(self) -> str:
        return f"milestone-{self.milestone.id}" if self.milestone else "project"

    @property
    def ref(self) -> str:
        return f"{self.project_path}%{self.milestone.iid}" if self.milestone else f"{self.project_path}#goal"

    @property
    def state_key(self) -> str:
        return f"{self.project_path}:{self.key}"

    # ---------------------------------------------------------------- which issues belong to this goal
    def owns(self, issue: Issue) -> bool:
        if self.milestone:
            return issue.milestone == self.milestone.title
        return True

    def created_by_me(self, issue: Issue) -> bool:
        m = last_marker(issue.description)
        return bool(m and m.group("goal") == self.key)

    def is_status_issue(self, issue: Issue, me: str | None = None) -> bool:
        m = STATUS_RX.search(issue.description or "")
        if not (m and m.group("goal") == self.key):
            return False
        return me is None or not issue.author_username or issue.author_username == me


def last_marker(text: str | None) -> re.Match[str] | None:
    """The marker the manager's code wrote is at the end; one before it was copied by the model from another issue."""
    return next(reversed(list(CREATED_RX.finditer(text or ""))), None)


def without_footer(text: str) -> str:
    """An issue text from the model, without footers and markers it copied: only the code may write those."""
    return _ANY_MARKER_RX.sub("", _FOOTER_RX.sub("", text)).strip()


def depends_on(issue: Issue) -> list[int]:
    m = last_marker(issue.description)
    if not m or not m.group("deps"):
        return []
    out: list[int] = []
    for x in m.group("deps").split(","):
        if x:
            try:
                out.append(int(x))
            except ValueError:
                continue
    return out


def created_marker(goal: Goal, deps: list[int]) -> str:
    dep = f" depends={','.join(str(d) for d in deps)}" if deps else ""
    return f"<!-- gitlab-agent:pm goal={goal.key}{dep} -->"


def status_marker(goal: Goal) -> str:
    return f"<!-- gitlab-agent:pm-status goal={goal.key} -->"


def norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def fingerprint(goal: Goal, issues: list[Issue], status: Issue | None, *, me: str | None = None) -> str:
    """Changes whenever the goal, the goal's issues, or the status issue (human comments) change."""
    rows = sorted((i.iid, i.state, sorted(i.labels), sorted(i.assignees), i.title)
                  for i in issues if goal.owns(i) and not goal.is_status_issue(i, me))
    data = {"goal": goal.text, "context": goal.project_goal, "issues": rows,
            "status": status.updated_at if status else None}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:24]


def load_goals(cfg: Config, forge: Any, project: str | int, *, milestones: list[Milestone] | None = None) -> list[Goal]:
    """The goals of one managed project: active milestones with a description (stages) when there are any,
    otherwise the project goal file (operator tasking folder first, then the repository)."""
    from ..tasking import project_dir_name

    m = cfg.manager
    repo = forge.get_repo(project)
    project_goal, source = "", ""
    tasking_file = Path(cfg.agent.tasking_dir) / "projects" / project_dir_name(repo.path_with_namespace) / m.goal_file
    if tasking_file.is_file():
        project_goal, source = tasking_file.read_text().strip(), f"operator tasking `{m.goal_file}`"
    else:
        text = forge.read_repo_file(repo.project_id, m.goal_file, repo.default_branch)
        if text and text.strip():
            project_goal, source = text.strip(), f"`{m.goal_file}` on `{repo.default_branch}`"

    common = dict(project_id=repo.project_id, project_path=repo.path_with_namespace,
                  default_branch=repo.default_branch, clone_url=repo.clone_url)
    goals: list[Goal] = []
    if m.use_milestones:
        if milestones is None:
            milestones = forge.list_milestones(repo.project_id)
        for ms in milestones:
            if ms.state == "active" and ms.description.strip():
                goals.append(Goal(**common, kind="milestone", title=ms.title, text=ms.description.strip(),
                                  source=f"milestone %{ms.iid} “{ms.title}”", milestone=ms,
                                  project_goal=project_goal))
    if not goals and project_goal:
        first = next((l.lstrip("# ").strip() for l in project_goal.splitlines() if l.strip()), "")
        goals.append(Goal(**common, kind="project", title=first[:80] or repo.path_with_namespace,
                          text=project_goal, source=source))
    return goals


class ManagerState:
    """Per-goal bookkeeping in ``<state_dir>/manager.json``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def get(self, key: str) -> dict[str, Any]:
        val = self._read().get(key)
        return dict(val) if isinstance(val, dict) else {}

    def update(self, key: str, **values: Any) -> None:
        import os
        with self._lock:
            data = self._read()
            prev = data.get(key)
            data[key] = {**(prev if isinstance(prev, dict) else {}), **values}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.{time.time_ns()}.tmp")
            tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
            tmp.replace(self.path)

    def due(self, key: str, fp: str, now: float, cfg: Config) -> str | None:
        """Why the goal should run now, or None."""
        rec = self.get(key)
        if not rec:
            return "first look"
        since = now - float(rec.get("last_run", 0))
        if since < cfg.manager.min_interval_minutes * 60:
            return None
        if rec.get("fingerprint") != fp:
            return "something changed"
        if rec.get("status") == "reached":
            return None
        if cfg.manager.recheck_hours and since >= cfg.manager.recheck_hours * 3600:
            return "periodic recheck"
        return None


def now() -> float:
    return time.time()
