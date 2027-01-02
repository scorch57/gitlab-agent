"""Tasking directory: where operators put prompts, instructions, scripts and tools.

Layout (every level is optional, and each layer has the same shape):

    <tasking_dir>/
      global/                                   applies to every task
      projects/<group>__<project>/              applies to one project ('/' in the path -> '__')
      labels/<label>/                           applies when the issue has that label
      projects/<group>__<project>/issues/<iid>/ applies to a single issue
      projects/<group>__<project>/merge_requests/<iid>/  a single MR (reviewer role)

    A layer directory may contain:
      prompt.md          appended to the system prompt
      instructions/*.md  appended in filename order
      scripts/*          each executable becomes a tool named script_<name>
      tools/*.py         Python tools defined with @gitlab_agent.sdk.tool
      config.yaml        per-layer overrides (model, temperature, max_iterations,
                         disabled_tools, env, setup, verify)

Layers are applied from least to most specific: global -> project -> labels -> issue.
For scalar overrides the most specific layer wins; ``env`` merges; ``setup``/``verify``
lists concatenate; scripts and tools with the same name are replaced by the more
specific layer.

The target repository can also carry instructions (``AGENTS.md``,
``.gitlab-agent/instructions.md``). These are included as context but never
override operator settings, and repository scripts are not auto-registered as tools.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

_TOOL_NAME_RX = re.compile(r"[^a-zA-Z0-9_]+")
_SKIP_SCRIPT_SUFFIXES = {".yaml", ".yml", ".md", ".txt", ".json"}
_ALLOWED_OVERRIDES = {"model", "planner_model", "temperature", "max_iterations", "disabled_tools", "env", "setup",
                      "verify", "max_verify_attempts", "max_comments", "split"}


def label_dir_name(label: str) -> str:
    return re.sub(r"[^a-z0-9._-]+", "-", label.lower()).strip("-")


def project_dir_name(path_with_namespace: str) -> str:
    return path_with_namespace.replace("/", "__")


@dataclass
class ScriptSpec:
    tool_name: str
    path: Path
    description: str
    timeout: int | None
    layer: str


@dataclass
class TaskingLayer:
    name: str
    path: Path
    prompt_parts: list[tuple[str, str]] = field(default_factory=list)  # (relative file, text)
    scripts: list[ScriptSpec] = field(default_factory=list)
    tool_files: list[Path] = field(default_factory=list)
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskingContext:
    layers: list[TaskingLayer]
    repo_instructions: list[tuple[str, str]]
    model: str | None = None
    temperature: float | None = None
    max_iterations: int | None = None
    max_verify_attempts: int = 2
    max_comments: int | None = None  # reviewer role
    disabled_tools: set[str] = field(default_factory=set)
    env: dict[str, str] = field(default_factory=dict)
    setup: list[str] = field(default_factory=list)
    verify: list[str] = field(default_factory=list)
    learned: str = ""   # lessons from learning.md (see learning.py), added after the other guidance
    planner_model: str | None = None   # tasking override of planning.model
    skills: dict[str, Any] = field(default_factory=dict)   # name -> Skill (see skills.py)
    skills_text: str = ""                                    # catalog + automatically applied skills
    # decisions.split settings for this project/label/issue: `split: false`, `split: true`, or a mapping such as
    # {deliver: commits, threshold: 0.6, criteria: {true: ...}} merged over the config's decisions.split
    split: dict[str, Any] = field(default_factory=dict)

    @property
    def scripts(self) -> list[ScriptSpec]:
        by_name: dict[str, ScriptSpec] = {}
        for layer in self.layers:
            for s in layer.scripts:
                by_name[s.tool_name] = s
        return list(by_name.values())

    @property
    def tool_files(self) -> list[Path]:
        return [p for layer in self.layers for p in layer.tool_files]

    def describe(self) -> str:
        return ", ".join(l.name for l in self.layers) or "(none)"


def _script_description(path: Path) -> tuple[str, int | None]:
    sidecar = next((path.with_name(path.name + ext) for ext in (".yaml", ".yml") if path.with_name(path.name + ext).exists()), None)
    if sidecar:
        loaded = yaml.safe_load(sidecar.read_text())
        meta = loaded if isinstance(loaded, dict) else {}
        return str(meta.get("description", f"Run {path.name}")), meta.get("timeout")
    desc_lines = []
    try:
        for line in path.read_text(errors="ignore").splitlines()[:30]:
            m = re.match(r"^\s*(?:#|//|--)\s*description:\s*(.*)$", line, re.I)
            if m:
                desc_lines.append(m.group(1).strip())
    except OSError:
        pass
    return (" ".join(desc_lines) or f"Run the operator-provided script {path.name}"), None


def _load_layer(name: str, path: Path) -> TaskingLayer | None:
    if not path.is_dir():
        return None
    layer = TaskingLayer(name=name, path=path)
    prompt = path / "prompt.md"
    if prompt.is_file():
        layer.prompt_parts.append((f"{name}/prompt.md", prompt.read_text().strip()))
    instructions = path / "instructions"
    if instructions.is_dir():
        for f in sorted(instructions.glob("*.md")):
            layer.prompt_parts.append((f"{name}/instructions/{f.name}", f.read_text().strip()))
    scripts = path / "scripts"
    if scripts.is_dir():
        for f in sorted(scripts.iterdir()):
            if f.is_file() and not f.name.startswith(".") and f.suffix not in _SKIP_SCRIPT_SUFFIXES:
                desc, timeout = _script_description(f)
                tool_name = "script_" + _TOOL_NAME_RX.sub("_", f.stem)[:56]
                layer.scripts.append(ScriptSpec(tool_name, f, desc, timeout, name))
    tools = path / "tools"
    if tools.is_dir():
        layer.tool_files = sorted(p for p in tools.glob("*.py") if not p.name.startswith("_"))
    cfg = path / "config.yaml"
    if cfg.is_file():
        loaded = yaml.safe_load(cfg.read_text())
        if loaded is not None and not isinstance(loaded, dict):
            log.warning("Ignoring non-mapping YAML in %s", cfg)
            data: dict[str, Any] = {}
        else:
            data = loaded or {}
        unknown = set(data) - _ALLOWED_OVERRIDES
        if unknown:
            log.warning("Ignoring unknown keys %s in %s", sorted(unknown), cfg)
        layer.overrides = {k: v for k, v in data.items() if k in _ALLOWED_OVERRIDES}
    return layer


def resolve_tasking(
    tasking_dir: Path,
    issue: Any,  # Issue or MergeRequest
    repo_dir: Path | None = None,
    repo_instruction_files: list[str] | None = None,
) -> TaskingContext:
    tasking_dir = Path(tasking_dir).resolve()
    project = project_dir_name(issue.project_path)
    candidates: list[tuple[str, Path]] = [
        ("global", tasking_dir / "global"),
        (f"project:{issue.project_path}", tasking_dir / "projects" / project),
    ]
    labels_root = tasking_dir / "labels"
    if labels_root.is_dir():
        wanted = {label_dir_name(l): l for l in issue.labels}
        for d in sorted(labels_root.iterdir()):
            if d.is_dir() and label_dir_name(d.name) in wanted:
                candidates.append((f"label:{wanted[label_dir_name(d.name)]}", d))
    item_dir = getattr(issue, "TASKING_DIR", "issues")
    kind = "mr" if item_dir == "merge_requests" else "issue"
    candidates.append((f"{kind}:{issue.ref}", tasking_dir / "projects" / project / item_dir / str(issue.iid)))

    layers = [l for name, path in candidates if (l := _load_layer(name, path))]

    repo_instructions: list[tuple[str, str]] = []
    if repo_dir and repo_instruction_files:
        root = Path(repo_dir).resolve()
        for rel in repo_instruction_files:
            raw = root / rel
            if raw.is_symlink():
                log.warning("Ignoring symlinked repo instruction file: %s", rel)
                continue
            try:
                f = raw.resolve()
                rel_parts = f.relative_to(root).parts
            except (OSError, ValueError):
                log.warning("Ignoring repo instruction file outside repository: %s", rel)
                continue
            if (rel_parts and rel_parts[0] == ".git") or not f.is_file():
                continue
            repo_instructions.append((rel, f.read_text(errors="replace").strip()))

    ctx = TaskingContext(layers=layers, repo_instructions=repo_instructions)
    for layer in layers:
        o = layer.overrides
        if "model" in o:
            ctx.model = str(o["model"])
        if "planner_model" in o:
            ctx.planner_model = str(o["planner_model"])
        if "temperature" in o:
            ctx.temperature = float(o["temperature"])
        if "max_iterations" in o:
            ctx.max_iterations = int(o["max_iterations"])
        if "max_comments" in o:
            ctx.max_comments = int(o["max_comments"])
        if "max_verify_attempts" in o:
            ctx.max_verify_attempts = int(o["max_verify_attempts"])
        if "split" in o:
            v = o["split"]
            if isinstance(v, bool):
                ctx.split["enabled"] = v
            elif isinstance(v, dict):
                for sk, sv in v.items():
                    if sk == "criteria" and isinstance(sv, dict) and isinstance(ctx.split.get("criteria"), dict):
                        ctx.split["criteria"] = {**ctx.split["criteria"], **sv}
                    else:
                        ctx.split[sk] = sv
        ctx.disabled_tools |= set(o.get("disabled_tools") or [])
        ctx.env.update({str(k): str(v) for k, v in (o.get("env") or {}).items()})
        ctx.setup += [str(c) for c in (o.get("setup") or [])]
        ctx.verify += [str(c) for c in (o.get("verify") or [])]
    return ctx
