"""The developer keeps the issue's task-list checkboxes current (adds sub-items, ticks them as it goes)."""

from __future__ import annotations

import pytest

from gitlab_agent.checklist import ChecklistError, apply, parse

DESC = """Set up the DH parameters.

- [ ] Complete all ffdhe curve parameters
- [ ] Document the API
  - [x] README section
```
- [ ] not a real item
```
"""


def test_add_sub_items_under_existing_item_and_tick():
    new, report = apply(DESC, add=["ffdhe2048", "`ffdhe3072`", "- [ ] ffdhe4096"], under="all ffdhe")
    lines = new.splitlines()
    i = lines.index("- [ ] Complete all ffdhe curve parameters")
    assert lines[i + 1:i + 4] == ["  - [ ] ffdhe2048", "  - [ ] `ffdhe3072`", "  - [ ] ffdhe4096"]
    assert lines[i + 4] == "- [ ] Document the API"          # inserted before the next sibling, nothing reworded
    new, _ = apply(new, check=["ffdhe2048"])
    assert "  - [x] ffdhe2048" in new and "  - [ ] `ffdhe3072`" in new
    assert "added 3" in report


def test_add_is_idempotent_and_uncheck_works():
    once, _ = apply(DESC, add=["ffdhe2048"], under="ffdhe")
    twice, report = apply(once, add=["FFDHE2048"], under="ffdhe")
    assert twice == once and "already existed" in report
    ticked, _ = apply(twice, check=["README section"])
    assert ticked == twice                                   # already ticked: no change
    assert "- [ ] README section" in apply(twice, uncheck=["README section"])[0]


def test_without_under_goes_to_a_progress_section_once():
    a, _ = apply("Do the thing.\n", add=["step one"])
    b, _ = apply(a, add=["step two"])
    assert b.count("### Progress") == 1
    assert b.splitlines()[-2:] == ["- [ ] step one", "- [ ] step two"]


def test_code_fences_ignored_and_errors_are_clear():
    assert [i.text for i in parse(DESC.splitlines())] == [
        "Complete all ffdhe curve parameters", "Document the API", "README section"]
    with pytest.raises(ChecklistError, match="No checklist item matches"):
        apply(DESC, check=["not a real item"])
    with pytest.raises(ChecklistError, match="several"):
        apply(DESC, check=["a"])                              # 'a' is in more than one item


def test_crlf_description_is_preserved():
    new, _ = apply("- [ ] one\r\n- [ ] two\r\n", check=["one"])
    assert new == "- [x] one\r\n- [ ] two\r\n"


def test_issue_checklist_reads_fresh_description_and_writes_back():
    from types import SimpleNamespace
    from gitlab_agent.checklist import IssueChecklist
    live = SimpleNamespace(project_id=1, iid=5, description="- [ ] one\n- [ ] two (edited by a person)\n")
    wrote = []

    class F:
        def get_issue(self, project, iid):
            return live
        def update_issue_description(self, issue, description):
            wrote.append(description)

    stale = SimpleNamespace(project_id=1, iid=5, description="- [ ] one\n")
    out = IssueChecklist(F(), stale).update(check=["one"])
    assert wrote == ["- [x] one\n- [ ] two (edited by a person)\n"]      # the person's edit survives
    assert "1/2 done" in out


def test_developer_updates_issue_checklist_end_to_end(build, gitlab):
    gitlab.add_issue(1, 1, "Add a greet function", "Please add greet(name).\n\n- [ ] Support all greetings\n")
    script = [
        [("update_checklist", {"add": ["hello", "goodbye"], "under": "all greetings"})],
        [("write_file", {"path": "greet.py", "content": "def greet(n):\n    return 'hi ' + n\n"})],
        [("update_checklist", {"check": ["hello", "goodbye", "all greetings"]})],
        [("finish", {"summary": "Added `greet.py`.", "commit_message": "feat: greet"})],
        [("run_command", {"command": "cat greet.py"})],                        # the acceptance check (test_acceptance.py)
        [("submit_acceptance", {"results": [{"criterion": 1, "verdict": "met", "evidence": "greet() is in greet.py"}]})],
    ]
    service, worker, forge, cfg, llm = build(script)
    outcomes = service.run_once()
    assert [o.status for o in outcomes] == ["mr_opened"], outcomes[0].detail
    desc = gitlab.issues[(1, 1)]["description"]
    assert "- [x] Support all greetings\n  - [x] hello\n  - [x] goodbye" in desc
    assert "Please add greet(name)." in desc
    assert any("update_checklist" in json_tools for json_tools in
               [str(r.get("tools", "")) for r in llm.requests])
