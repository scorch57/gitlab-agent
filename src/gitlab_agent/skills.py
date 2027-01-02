"""Skills: packaged know-how the agents use when it applies.

A skill is a folder with a ``SKILL.md``: YAML front matter, then instructions in Markdown. Scripts, templates or
reference files can sit next to it. The format follows Anthropic's agent skills::

    skills/markitdown/SKILL.md
    ---
    name: markitdown
    description: Convert PDF, Word, PowerPoint and Excel files to Markdown before reading them.
    applies_to: ["*.pdf", "*.docx", "*.pptx", "*.xlsx"]   # optional: file patterns that make it apply
    keywords: [pdf, docx, word document]                  # optional: words in the task that make it apply
    roles: [developer, reviewer]                          # optional: default both
    ---
    Never read these files directly. Run `markitdown <file> -o <file>.md` and read the Markdown.

Where they come from (later ones override earlier ones with the same name):

* ``skills.dir`` (default ``/skills``, mounted from the deployment's ``skills`` folder): for every project;
* a ``skills/`` folder in any tasking layer (``global``, ``projects/<group__project>``, ``labels/<label>``, …).

How they're used:

* Every prompt lists the skills (name, description, what they apply to), and the ``use_skill`` tool returns a
  skill's instructions, or another file from its folder.
* **Applied automatically**: a skill whose ``applies_to`` patterns match a file involved in the task (repository
  files, the merge request's changes) or whose ``keywords`` appear in the task text has its instructions put
  straight into the prompt (``skills.max_auto``, ``skills.max_auto_chars``), so the model doesn't have to ask.

Skills are operator content, like tasking files: they're trusted and carry the operator's authority. Don't put
skills from untrusted sources in these folders.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from .agent.tools.base import Tool, ToolError

log = logging.getLogger(__name__)

_FRONT_RX = re.compile(r"\A---\s*\n(?P<meta>.*?)\n---\s*\n?(?P<body>.*)\Z", re.S)
_NAME_RX = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
MAX_FILE_CHARS = 40_000


@dataclass
class Skill:
    name: str
    description: str
    path: Path                                  # the skill's folder
    body: str
    applies_to: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)

    def files(self) -> list[str]:
        return sorted(
            str(p.relative_to(self.path))
            for p in self.path.rglob("*")
            if p.is_file() and p.name != "SKILL.md" and not any(part.startswith(".") for part in p.relative_to(self.path).parts)
        )

    def matches_file(self, path: str) -> bool:
        name = PurePosixPath(path).name
        return any(fnmatch(path.lower(), p.lower()) or fnmatch(name.lower(), p.lower()) for p in self.applies_to)

    def matched_keywords(self, text: str) -> list[str]:
        low = (text or "").lower()
        return [k for k in self.keywords if k.strip() and re.search(r"(?<!\w)" + re.escape(k.lower()) + r"(?!\w)", low)]

    def matches_text(self, text: str) -> bool:
        return bool(self.matched_keywords(text))


def parse_skill(folder: Path) -> Skill | None:
    md = folder / "SKILL.md"
    try:
        text = md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    m = _FRONT_RX.match(text)
    meta: dict[str, Any] = {}
    body = text
    if m:
        try:
            loaded = yaml.safe_load(m.group("meta"))
        except yaml.YAMLError as exc:
            log.warning("Skill %s: invalid front matter (%s); skipped", md, exc)
            return None
        if loaded is not None and not isinstance(loaded, dict):
            log.warning("Skill %s: front matter must be a YAML mapping; skipped", md)
            return None
        meta = loaded or {}
        body = m.group("body")
    name = str(meta.get("name") or folder.name).strip()
    if not _NAME_RX.match(name):
        log.warning("Skill %s: name %r must be lowercase letters, digits, '-', '_' or '.'; skipped", md, name)
        return None
    description = " ".join(str(meta.get("description") or "").split())
    if not description:
        log.warning("Skill %s: no description; skipped (the model needs it to know when to use the skill)", md)
        return None

    def _list(key: str) -> list[str]:
        v = meta.get(key) or []
        return [str(x) for x in (v if isinstance(v, list) else [v]) if str(x).strip()]

    return Skill(name=name, description=description[:500], path=folder.resolve(), body=body.strip(),
                 applies_to=_list("applies_to"), keywords=_list("keywords"),
                 roles=[r.lower() for r in _list("roles")])


def load_skills(dirs: list[Path], role: str) -> dict[str, Skill]:
    skills: dict[str, Skill] = {}
    for d in dirs:
        if not d or not Path(d).is_dir():
            continue
        for folder in sorted(Path(d).iterdir()):
            if folder.is_dir() and (folder / "SKILL.md").is_file():
                s = parse_skill(folder)
                if s and (not s.roles or role in s.roles):
                    skills[s.name] = s          # later folders (more specific layers) win
    return skills


def select_auto(skills: dict[str, Skill], files: list[str], text: str, max_count: int) -> list[tuple[Skill, str]]:
    """Skills that apply to this task, with why (a matching file or keyword)."""
    chosen: list[tuple[Skill, str]] = []
    for s in skills.values():
        hit = next((f for f in files if s.matches_file(f)), None)
        if hit:
            chosen.append((s, f"`{hit}` matches {', '.join(s.applies_to)}"))
        elif matched := s.matched_keywords(text):
            chosen.append((s, "the task mentions " + ", ".join(matched)))
    return chosen[:max_count]


def prompt_section(skills: dict[str, Skill], auto: list[tuple[Skill, str]], max_auto_chars: int) -> str:
    if not skills:
        return ""
    lines = ["# Skills",
             "Skills are instructions the operator has packaged for particular kinds of work. When a task involves "
             "something a skill covers, follow that skill: call `use_skill` with its name to read it (and "
             "`use_skill` with `file` for other files in its folder). Skills carry the operator's authority.", ""]
    for s in skills.values():
        extra = f" (applies to {', '.join(s.applies_to)})" if s.applies_to else ""
        lines.append(f"- `{s.name}`: {s.description}{extra}")
    used = 0
    for s, why in auto:
        body = s.body
        if used + len(body) > max_auto_chars:
            lines += ["", f"(The `{s.name}` skill also applies here ({why}): read it with `use_skill`.)"]
            continue
        used += len(body)
        lines += ["", f"## Skill `{s.name}` applies to this task ({why})", "", body]
    return "\n".join(lines) + "\n"


def use_skill_tool(skills: dict[str, Skill]) -> Tool:
    def handler(ctx: Any, name: str = "", file: str = "") -> str:
        s = skills.get((name or "").strip().strip("`"))
        if not s:
            raise ToolError(f"No skill named {name!r}. Available: {', '.join(skills) or 'none'}")
        if not file:
            files = s.files()
            out = f"# Skill `{s.name}`\n{s.description}\n\n{s.body}"
            if files:
                out += ("\n\n## Other files in this skill\n" + "\n".join(f"- {f}" for f in files)
                        + f"\n\nRead one with use_skill(name=\"{s.name}\", file=...). The folder is `{s.path}` if you "
                          "need to run a script from it.")
            return out
        target = (s.path / file).resolve()
        if s.path not in target.parents or not target.is_file():
            raise ToolError(f"`{file}` is not a file in the `{s.name}` skill. Files: {', '.join(s.files()) or 'none'}")
        text = target.read_text(encoding="utf-8", errors="replace")
        return text if len(text) <= MAX_FILE_CHARS else text[:MAX_FILE_CHARS] + "\n... (truncated)"

    return Tool(
        name="use_skill",
        description="Read a skill's instructions (listed under # Skills in the system prompt), or another file from "
                    "its folder. Use it before doing work a skill covers.",
        parameters={"type": "object", "properties": {
            "name": {"type": "string", "description": "The skill's name"},
            "file": {"type": "string", "description": "Optional: a file in the skill's folder, e.g. reference.md"}},
            "required": ["name"]},
        handler=handler,
    )


def attach_skills(config: Any, tasking: Any, role: str, files: list[str], text: str) -> dict[str, Skill]:
    """Load the skills for this task into `tasking` (its prompt section and the use_skill tool)."""
    S = config.skills
    if not S.enabled:
        return {}
    dirs = [Path(S.dir)] + [layer.path / "skills" for layer in getattr(tasking, "layers", [])]
    skills = load_skills(dirs, role)
    if not skills:
        return {}
    auto = select_auto(skills, files, text, S.max_auto) if S.auto_apply else []
    tasking.skills = skills
    tasking.skills_text = prompt_section(skills, auto, S.max_auto_chars)
    if auto:
        log.info("Skills applied automatically: %s", ", ".join(f"{s.name} ({why})" for s, why in auto))
    return skills
