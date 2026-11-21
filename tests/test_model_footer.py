"""Comments name the model that actually ran: the tasking override, and the gateway's served model."""

from __future__ import annotations

from pathlib import Path

from .test_followup import agent_mr
from .test_review import REVIEWER_TOKEN, open_mr

SERVED = "ollama_chat/qwen2.5-coder:7b"


def override_model(tmp_path: Path, model: str) -> None:
    layer = tmp_path / "tasking" / "projects" / "group__demo"
    layer.mkdir(parents=True, exist_ok=True)
    (layer / "config.yaml").write_text(f"model: {model}\n")


def test_issue_comments_show_override_and_served_model(build, gitlab, tmp_path):
    override_model(tmp_path, "coding-agent-rust")
    gitlab.add_issue(1, 1, "Add calc")
    service, *_, llm = build([[("write_file", {"path": "calc.py", "content": "x = 1\n"})],
                              [("finish", {"summary": "done", "commit_message": "feat: calc"})]])
    llm.served_model = SERVED
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    assert llm.requests[0]["model"] == "coding-agent-rust"
    label = f"model `coding-agent-rust` → `{SERVED}`"
    assert label in gitlab.mrs[0]["description"]
    assert label in gitlab.comments(1, 1)[-1]
    assert "model `coding-agent`" not in gitlab.comments(1, 1)[-1]


def test_default_model_shown_once_when_gateway_echoes_it(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add calc")
    service, *_ = build([[("give_up", {"reason": "unclear"})]])
    service.run_once()
    footer = gitlab.comments(1, 1)[-1]
    assert "model `coding-agent`" in footer and "→" not in footer


def test_follow_up_note_shows_served_model(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path)
    service, *_, llm = build([
        [("edit_file", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})],
        [("finish", {"summary": "fixed", "commit_message": "fix", "pipeline_assessment": "fixed"})]])
    llm.served_model = SERVED
    service.run_once()
    assert f"model `coding-agent` → `{SERVED}`" in mr["notes"][-1]["body"]


def test_review_note_shows_served_model(build, gitlab, tmp_path):
    gitlab.tokens[REVIEWER_TOKEN] = {"id": 100, "username": "review-bot", "name": "Review Bot", "email": "r@x"}
    mr = open_mr(gitlab, tmp_path, "feature/greet", {"greet.py": "def greet():\n    return 'hi'\n"})
    service, *_, llm = build([[("submit_review", {"summary": "fine"})]],
                             agent__role="reviewer", gitlab__token=REVIEWER_TOKEN,
                             review__final_check=False)
    llm.served_model = SERVED
    service.run_once()
    assert f"model `coding-agent` → `{SERVED}`" in mr["notes"][-1]["body"]
