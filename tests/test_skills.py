"""Skills: SKILL.md folders listed in prompts, readable with use_skill, applied automatically when they match."""

from __future__ import annotations

from pathlib import Path

import pytest

from gitlab_agent.agent.tools.base import ToolError
from gitlab_agent.skills import load_skills, parse_skill, select_auto, use_skill_tool

from .test_review import gl, open_mr, push_branch, reviewer  # noqa: F401  (gl is a fixture)

REPO_SKILLS = Path(__file__).resolve().parents[1] / "skills"


def skill(root: Path, folder: str, front: str, body: str = "Do the thing.", files: dict | None = None) -> Path:
    d = root / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\n{front}\n---\n{body}\n")
    for name, text in (files or {}).items():
        (d / name).parent.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(text)
    return d


# ----------------------------------------------------------------------------- loading
def test_parse_and_validate(tmp_path):
    s = parse_skill(skill(tmp_path, "pdf-reader", "description: Read PDFs.\napplies_to: '*.pdf'\nkeywords: [pdf]"))
    assert (s.name, s.description, s.applies_to, s.keywords, s.roles) == ("pdf-reader", "Read PDFs.", ["*.pdf"],
                                                                         ["pdf"], [])
    assert parse_skill(skill(tmp_path, "nodesc", "name: nodesc")) is None              # description is required
    assert parse_skill(skill(tmp_path, "bad", "name: Bad Name!\ndescription: x")) is None
    assert parse_skill(skill(tmp_path, "broken", "description: [unclosed")) is None


def test_layers_override_and_roles(tmp_path):
    skill(tmp_path / "global", "style", "description: Global style.")
    skill(tmp_path / "global", "dev-only", "description: Dev.\nroles: [developer]")
    skill(tmp_path / "project", "style", "description: Project style.")
    dev = load_skills([tmp_path / "global", tmp_path / "project", tmp_path / "missing"], "developer")
    assert dev["style"].description == "Project style." and "dev-only" in dev
    assert "dev-only" not in load_skills([tmp_path / "global"], "reviewer")


def test_automatic_matching(tmp_path):
    skills = load_skills([REPO_SKILLS], "developer")
    assert [s.name for s, _ in select_auto(skills, ["src/lib.rs", "docs/Spec.PDF"], "", 3)] == ["markitdown"]
    assert [s.name for s, _ in select_auto(skills, ["src/lib.rs"], "See the attached Word document.", 3)] == ["markitdown"]
    assert select_auto(skills, ["src/lib.rs"], "Fix the parser.", 3) == []
    assert select_auto(skills, ["notes/pdfs.txt"], "pdfsplit tool", 3) == []      # whole words and real patterns


def test_use_skill_tool(tmp_path):
    skill(tmp_path, "crypto", "description: Crypto review notes.", body="Use constant-time comparison.",
          files={"reference.md": "RFC 3526 notes", "scripts/check.sh": "echo ok"})
    tool = use_skill_tool(load_skills([tmp_path], "developer"))
    out = tool.handler(None, name="crypto")
    assert "Use constant-time comparison." in out and "- reference.md" in out and "- scripts/check.sh" in out
    assert tool.handler(None, name="crypto", file="reference.md") == "RFC 3526 notes"
    (tmp_path / "outside.txt").write_text("not part of the skill")
    with pytest.raises(ToolError):
        tool.handler(None, name="crypto", file="../outside.txt")          # an existing file outside the skill
    with pytest.raises(ToolError, match="No skill named"):
        tool.handler(None, name="nope")


# ----------------------------------------------------------------------------- in the agents' prompts
def test_developer_sees_skills_and_matching_ones_are_applied(build, gitlab, tmp_path):
    push_branch(gitlab, "main", {"docs/spec.pdf": "%PDF-1.4 fake"}, tmp_path)
    gitlab.add_issue(1, 1, "Implement the handshake from the spec", "Details are in docs/spec.pdf.")
    service, _, _, _, llm = build([[("use_skill", {"name": "markitdown"})],
                                   [("write_file", {"path": "h.py", "content": "x = 1\n"})],
                                   [("finish", {"summary": "Done.", "commit_message": "feat: handshake"})]],
                                  skills__dir=str(REPO_SKILLS))
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    system = llm.requests[0]["messages"][0]["content"]
    assert "# Skills" in system and "- `markitdown`: Read PDF" in system
    assert "## Skill `markitdown` applies to this task (`docs/spec.pdf` matches" in system
    assert "Never read them with `read_file`" in system
    assert "use_skill" in [t["function"]["name"] for t in llm.requests[0]["tools"]]
    assert "# Reading documents with markitdown" in llm.tool_results()[0]          # what use_skill returned


def test_skills_are_listed_but_not_applied_when_nothing_matches(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add greet()", "Return a greeting.")
    service, _, _, _, llm = build([[("finish", {"summary": "n/a", "commit_message": "x"})]],
                                  skills__dir=str(REPO_SKILLS))
    service.run_once()
    system = llm.requests[0]["messages"][0]["content"]
    assert "- `markitdown`" in system and "## Skill `markitdown` applies" not in system


def test_tasking_layer_skills_and_reviewer_matching(build, gl, tmp_path):
    layer = tmp_path / "tasking" / "projects" / "group__demo" / "skills"
    skill(layer, "crypto-review", "description: How to review crypto code here.\napplies_to: ['*/crypto/*']\n"
                                  "roles: [reviewer]", body="Check every comparison of secrets is constant-time.")
    open_mr(gl, tmp_path, "feature/c", {"src/crypto/dh.py": "P = 23\n"})
    service, _, _, _, llm = reviewer(build, [[("submit_review", {"summary": "ok"})]],
                                     skills__dir=str(tmp_path / "no-global-skills"))
    service.run_once()
    system = llm.requests[0]["messages"][0]["content"]
    assert "## Skill `crypto-review` applies to this task (`src/crypto/dh.py` matches" in system
    assert "markitdown" not in system


def test_skills_can_be_turned_off(build, gitlab, tmp_path):
    push_branch(gitlab, "main", {"docs/spec.pdf": "%PDF"}, tmp_path)
    gitlab.add_issue(1, 1, "Read the spec")
    service, _, _, _, llm = build([[("finish", {"summary": "n/a", "commit_message": "x"})]],
                                  skills__dir=str(REPO_SKILLS), skills__enabled=False)
    service.run_once()
    assert "# Skills" not in llm.requests[0]["messages"][0]["content"]
    assert "use_skill" not in [t["function"]["name"] for t in llm.requests[0]["tools"]]
