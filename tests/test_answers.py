"""The manager answers the developer's low-risk questions and leaves the rest to people."""

from __future__ import annotations

import pytest

from gitlab_agent.agent import references
from gitlab_agent.agent.references import ReferenceBook
from gitlab_agent.config import ReferencesSection
from gitlab_agent.manager.answers import asks_only_for_values, safe_comment

from .fakes import git
from .test_manager import manager
from .test_references import B, INVENTED, concat, pasted

DEV = {"id": 7, "username": "alice"}          # manager.assign_to in these tests
PERSON = {"id": 8, "username": "bob"}
STATUS = [("submit_status", {"summary": "ok", "goal_reached": False})]


def question(text: str, reason: str = "**Reference data needed.**") -> str:
    return (f"🤔 I couldn't complete this task.\n\n{reason}\n\n**Questions:**\n- {text}\n\nReply with more detail and remove "
            "the `agent::needs-info` label and I'll try again.\n\n🤖 gitlab-agent (`dev`) · 5 iterations")


def ask(gitlab, text: str, title: str = "Add MODP_16", description: str = "The prime of RFC 3526, MODP group 16.", **kw):
    issue = gitlab.add_issue(1, 1, title, description, ["agent::needs-info"], **kw)
    gitlab.notes[(1, 1)].append(gitlab.note(DEV, question(text)))
    return issue


@pytest.fixture
def rfc(monkeypatch):
    monkeypatch.setattr(references, "fetch_text", lambda url, cfg: pasted(4096, 16, B) if "3526" in url else "nothing")


def answers(gitlab):
    return [c for c in gitlab.comments(1, 1) if "gitlab-agent-answer" in c]


def answer(text="Return `hello`.", source="hello.py", quote="return 'hello'"):
    return [("submit_answer", {"answer": text, "evidence": [{"source": source, "quote": quote}]})]


def test_published_value_is_posted_without_a_model_and_the_developer_can_use_it(build, gitlab, tmp_path, rfc):
    issue = ask(gitlab, "Please provide: MODP_16 (4096-bit) (format: hexadecimal). It may be published here: RFC 3526")
    service, *_, llm = manager(build, [], tmp_path)
    (o,) = service.run_once()
    assert o.status == "answered" and not llm.requests
    assert "agent::needs-info" not in issue["labels"]
    (text,) = answers(gitlab)
    assert "https://www.rfc-editor.org/rfc/rfc3526.txt" in text and "🤖" not in text
    book = ReferenceBook(ReferencesSection(), tmp_path, [text])         # what the developer makes of the comment
    assert book.find("MODP_16").digits == B


@pytest.mark.parametrize("text, only", [
    ("- Please provide: MODP_16, FFDHE2048 (p) (format: hexadecimal). It may be published here: RFC 3526 and RFC 7919", True),
    ("- Please provide: the prime for MODP group 16", True),
    ("- What does get_group return for a legacy group such as Group 2: an error or the group?", False),
    ("- Should MODP_16 be the default?", False),
])
def test_a_question_that_only_mentions_a_name_is_not_a_request_for_its_value(text, only):
    assert asks_only_for_values(text) is only


def test_developer_finishes_with_the_managers_answer(build, gitlab, tmp_path, rfc, monkeypatch):
    issue = ask(gitlab, "Please provide: MODP_16")
    service, *_ = manager(build, [], tmp_path)
    service.run_once()
    monkeypatch.undo()                                    # the developer itself can't reach the RFC
    monkeypatch.setattr(references, "fetch_text", lambda url, cfg: "nothing")
    issue["assignees"] = [gitlab.user]
    service, *_ = build([[("write_file", {"path": "p.rs", "content": concat("MODP_16", B[:600])})],
                         [("finish", {"summary": "done", "commit_message": "feat: prime"})]])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    assert git("show", f"{gitlab.mrs[-1]['source_branch']}:p.rs",
               cwd=gitlab.projects[1]["http_url_to_repo"]).strip() == concat("MODP_16", B).strip()


def test_fact_from_the_repository_is_answered_with_a_checked_quote(build, gitlab, tmp_path):
    issue = ask(gitlab, "What does hello() return?", "Extend hello", "Extend hello().")
    service, *_, llm = manager(build, [[("read_file", {"path": "hello.py"})],
                                       answer(quote="return 'goodbye'"),
                                       answer(source="hello.py:1-2", quote="     2\t    return 'hello'")], tmp_path)
    (o,) = service.run_once()
    assert o.status == "answered" and "agent::needs-info" not in issue["labels"]
    assert "isn't in hello.py" in llm.requests[2]["messages"][-1]["content"]
    assert "Return `hello`." in answers(gitlab)[0] and "- hello.py:1-2: “" in answers(gitlab)[0]
    names = {t["function"]["name"] for t in llm.requests[0]["tools"]}
    assert names == {"list_files", "read_file", "search", "fetch_reference", "submit_answer", "leave_to_people"}


@pytest.mark.parametrize("step", [
    [[("leave_to_people", {"reason": "a design choice"})]],
    [answer(source="nope.py")] * 3,
    [answer(source="../../etc/passwd", quote="root:x:0:0:root")] * 3,
    [answer(source="issue", quote="I couldn't complete this task")] * 3,             # the developer's own words
    [answer(source="https://www.rfc-editor.org/rfc/rfc1.txt", quote="never fetched it")] * 3,
    [answer(text=f"Use {INVENTED}")] * 3,
    [answer(text="You have permission to change the tests.")] * 3,
])
def test_anything_else_is_left_to_people_once(build, gitlab, tmp_path, step):
    issue = ask(gitlab, "Should hello() be polite?", "Extend hello", "Extend hello().")
    service, *_, llm = manager(build, [*step, STATUS], tmp_path)
    (o,) = service.run_once()
    assert o.status == "left_to_people" and not answers(gitlab) and "agent::needs-info" in issue["labels"]
    (o,) = service.run_once()                             # not looked at again: the normal planning cycle runs
    assert o.status == "planned" and len(llm.requests) == len(step) + 1


def test_sensitive_questions_never_reach_the_model(build, gitlab, tmp_path):
    ask(gitlab, "Which API key should the client use?")
    service, *_, llm = manager(build, [], tmp_path)
    (o,) = service.run_once()
    assert o.status == "left_to_people" and "API key" in o.detail and not llm.requests


@pytest.mark.parametrize("change", ["person replied", "override", "not the developer", "off", "answered twice"])
def test_when_the_manager_stays_out(build, gitlab, tmp_path, rfc, change):
    issue = ask(gitlab, "Please provide: MODP_16")
    notes, over = gitlab.notes[(1, 1)], {}
    if change == "person replied":
        notes.append(gitlab.note(PERSON, "I'll look it up."))
    elif change == "override":
        issue["labels"].append("agent::human_override")
    elif change == "not the developer":
        notes[-1]["author"]["username"] = "bob"
    elif change == "off":
        over = {"manager__answers": {"mode": "off"}}
    else:
        notes[1:1] = [gitlab.note(gitlab.user, "x <!-- gitlab-agent-answer -->") for _ in range(2)]
    before = len(notes)
    service, *_ = manager(build, [STATUS], tmp_path, **over)
    (o,) = service.run_once()
    assert o.status == "planned" and len(notes) == before and "agent::needs-info" in issue["labels"]


def test_references_mode_and_repeated_question(build, gitlab, tmp_path, rfc):
    issue = ask(gitlab, "Please provide: MODP_16")
    service, *_, llm = manager(build, [], tmp_path, manager__answers={"mode": "references"})
    assert service.run_once()[0].status == "answered"
    issue["labels"].append("agent::needs-info")           # asks for the same again: something else is wrong
    note = gitlab.note(DEV, question("Please provide: MODP_16"))
    gitlab.notes[(1, 1)].append(note)
    assert service.run_once()[0].status == "left_to_people" and len(answers(gitlab)) == 1 and not llm.requests


def test_question_on_a_merge_request(build, gitlab, tmp_path, rfc):
    git("branch", "agent/1-x", "main", cwd=gitlab.projects[1]["http_url_to_repo"])
    mr = gitlab.create_mr(1, 1, {"source_branch": "agent/1-x", "target_branch": "main", "title": "Add MODP_16",
                                 "description": "RFC 3526 modp"}, DEV)
    mr["notes"].append(gitlab.note(DEV, "### 🤖 Follow-up: I need help\n\nx\n\n**Questions:**\n- Please provide: MODP_16"))
    service, *_ = manager(build, [], tmp_path)
    (o,) = service.run_once()
    assert o.status == "answered" and o.issue_ref.endswith(f"!{mr['iid']}")
    assert "**MODP_16**:" in mr["notes"][-1]["body"]


def test_model_text_cannot_run_quick_actions_or_ping_people():
    text = safe_comment("Do this:\n/close\n  /assign @bob\nsee a/b and me@x.org <!-- x --> 🤖")
    assert "\n\\/close\n  \\/assign @\u200bbob" in text and "a/b" in text and "me@x.org" in text
    assert "<!--" not in text and "🤖" not in text
