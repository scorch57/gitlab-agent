"""Project manager role: knows the goal, creates the issues needed to reach it, keeps a status issue."""

from __future__ import annotations

import json

from gitlab_agent.app import build_app

from .fakes import FakeLLM, make_bare_repo

GOAL = """# Greeting service
Provide `greet(name)` in greet.py returning `Hello, <name>!`, and a CLI `python -m greet <name>`.
Acceptance: both work and are unit tested."""

ISSUE_A = {"title": "Add greet() to greet.py",
           "description": "Part of the greeting goal. Create greet.py with greet(name) returning 'Hello, <name>!'.\n\n"
                          "- [ ] greet('Ann') == 'Hello, Ann!'\n- [ ] unit test in tests/test_greet.py",
           "labels": ["feature", "agent::in-progress"]}
ISSUE_B = {"title": "Add the greet command line",
           "description": "Part of the greeting goal. Add a __main__ so `python -m greet Ann` prints the greeting.\n\n"
                          "- [ ] prints Hello, Ann!\n- [ ] test for the CLI entry point",
           "depends_on": [1]}
STATUS = {"summary": "Nothing of the goal exists yet; created the first two issues.",
          "done": [], "remaining": ["greet() (#1)", "CLI (#2)"], "goal_reached": False}
QUIET = {**STATUS, "remaining": []}


def manager(build, script, tmp_path, goal=GOAL, **overrides):
    if goal is not None:
        d = tmp_path / "tasking" / "projects" / "group__demo"
        d.mkdir(parents=True, exist_ok=True)
        (d / "goal.md").write_text(goal)
    overrides = {"agent__role": "manager", "manager__projects": ["group/demo"], "manager__assign_to": ["alice"],
                 "manager__duplicate_issues": "off",         # covered in test_duplicates.py
                 **overrides}
    return build(script, **overrides)


def tool_results(request) -> list[str]:
    return [m["content"] for m in request["messages"] if m.get("role") == "tool"]


def tool_names(request) -> list[str]:
    return [t["function"]["name"] for t in request["tools"]]


def status_issue(gitlab):
    return next(i for i in gitlab.issues.values() if "gitlab-agent:pm-status" in i["description"])


def test_manager_creates_missing_issues_and_a_status_issue(build, gitlab, tmp_path):
    script = [[("list_files", {"path": "."})],
              [("create_issue", ISSUE_A)],
              [("create_issue", ISSUE_B)],
              [("submit_status", STATUS)]]
    service, _, _, cfg, llm = manager(build, script, tmp_path)
    (o,) = service.run_once()
    assert o.status == "planned" and o.created == ["#1", "#2"]

    first = llm.requests[0]
    assert "project manager" in first["messages"][0]["content"]
    assert "Greeting service" in first["messages"][1]["content"]
    assert {"create_issue", "list_issues", "read_issue", "submit_status", "read_file"} <= set(tool_names(first))
    assert not {"write_file", "edit_file", "run_command", "finish"} & set(tool_names(first))   # never writes code

    a, b = gitlab.issues[(1, 1)], gitlab.issues[(1, 2)]
    assert [u["username"] for u in a["assignees"]] == ["alice"]
    assert "agent-pm::created" in a["labels"] and "feature" in a["labels"]
    assert "agent::in-progress" not in a["labels"]                       # state labels are the agents' own
    assert "<!-- gitlab-agent:pm goal=project -->" in a["description"]
    # B depends on the open A: held back, unassigned, until A closes
    assert b["assignees"] == [] and "agent-pm::blocked" in b["labels"]
    assert "depends=1" in b["description"]
    assert "held back" in tool_results(llm.requests[3])[-1]

    st = status_issue(gitlab)
    assert st["labels"] == ["agent-pm::status"] and st["assignees"] == []
    assert "🚧 In progress" in st["description"] and "#1 Add greet() to greet.py" in st["description"]
    saved = json.loads((tmp_path / "state" / "manager.json").read_text())["group/demo:project"]
    assert saved["status"] == "active" and saved["fingerprint"]


def test_blocked_issue_is_released_when_its_dependency_closes(build, gitlab, tmp_path):
    script = [[("create_issue", ISSUE_A)], [("create_issue", ISSUE_B)], [("submit_status", STATUS)]]
    service, *_ = manager(build, script, tmp_path)
    service.run_once()
    b = gitlab.issues[(1, 2)]
    assert b["assignees"] == []
    service.run_once()                                   # A still open: nothing changes (and no model call)
    assert b["assignees"] == []
    gitlab.issues[(1, 1)]["state"] = "closed"
    service.run_once()
    assert [u["username"] for u in b["assignees"]] == ["alice"]
    assert "agent-pm::blocked" not in b["labels"]
    assert "ready to be worked" in gitlab.comments(1, 2)[-1]


def test_guards_caps_duplicates_and_thin_issues(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add greet() to greet.py", assigned=False, state="closed")
    script = [[("create_issue", ISSUE_A)],                                       # duplicate of closed #1
              [("create_issue", {"title": "Do stuff", "description": "stuff"})],  # too thin
              [("create_issue", ISSUE_B | {"depends_on": [42]})],                # unknown dependency
              [("create_issue", ISSUE_B | {"depends_on": []})],
              [("create_issue", {**ISSUE_A, "title": "Another one"})],          # over the per-cycle cap
              [("submit_status", STATUS)]]
    service, _, _, _, llm = manager(build, script, tmp_path, manager__max_new_issues_per_cycle=1)
    (o,) = service.run_once()
    results = tool_results(llm.requests[-1])
    assert "#1 (closed) already has this title" in results[0]
    assert "too thin" in results[1]
    assert "Unknown issue number(s) in depends_on: #42" in results[2]
    assert results[3].startswith("Created #2")
    assert "maximum of 1 issue(s)" in results[4]
    assert o.created == ["#2"]


def test_open_issue_limit_stops_new_issues(build, gitlab, tmp_path):
    for n in (1, 2):
        gitlab.add_issue(1, n, f"Old {n}", "x\n<!-- gitlab-agent:pm goal=project -->", ["agent-pm::created"])
    service, _, _, _, llm = manager(build, [[("create_issue", ISSUE_B | {"depends_on": []})],
                                            [("submit_status", STATUS)]], tmp_path,
                                    manager__max_open_created_issues=2)
    service.run_once()
    assert "can create up to 0 issue(s)" in llm.requests[0]["messages"][1]["content"]
    assert "2 of your issues for this goal are still open" in tool_results(llm.requests[1])[0]


def test_runs_only_when_something_changes_and_reads_human_steering(build, gitlab, tmp_path):
    service, _, _, _, llm = manager(build, [[("submit_status", QUIET)], [("submit_status", QUIET)]], tmp_path,
                                    manager__min_interval_minutes=0)
    service.run_once()
    service.run_once()
    assert len(llm.requests) == 1                        # nothing changed: no second cycle
    st = status_issue(gitlab)
    gitlab.notes[(1, st["iid"])].append({"id": 9, "body": "Use argparse for the CLI please.", "system": False,
                                         "author": {"username": "alice"}, "created_at": "t9"})
    st["updated_at"] = "2026-02-02T00:00:00Z"            # GitLab bumps it on a new comment
    service.run_once()
    assert len(llm.requests) == 2
    task = llm.requests[1]["messages"][1]["content"]
    assert "Use argparse for the CLI please." in task and "Your previous status report" in task


def test_goal_reached_needs_closed_issues_then_stops(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add greet()", "x\n<!-- gitlab-agent:pm goal=project -->", ["agent-pm::created"])
    reached = {"summary": "All done.", "done": ["greet", "cli"], "goal_reached": True}
    service, _, _, _, llm = manager(build, [[("submit_status", reached)], [("submit_status", reached)],
                                            [("submit_status", reached)]], tmp_path, manager__min_interval_minutes=0)
    (o,) = service.run_once()
    assert "can't be reached while issues for it are open: #1" in tool_results(llm.requests[1])[0]
    assert o.status == "planned"                         # pushed back twice, then forced to false
    gitlab.issues[(1, 1)]["state"] = "closed"
    service2, _, _, _, llm2 = manager(build, [[("submit_status", reached)]], tmp_path, goal=None,
                                      manager__min_interval_minutes=0)
    (o2,) = service2.run_once()
    assert o2.status == "reached"
    st = status_issue(gitlab)
    assert "🎉 Goal reached" in st["description"]
    assert "looks reached" in gitlab.comments(1, st["iid"])[-1]
    assert service2.run_once() == []                     # reached and unchanged: stays quiet


def test_human_override_on_status_issue_pauses_the_goal(build, gitlab, tmp_path):
    service, _, _, _, llm = manager(build, [[("submit_status", QUIET)]], tmp_path, manager__min_interval_minutes=0,
                                    manager__recheck_hours=0.0001)
    service.run_once()
    st = status_issue(gitlab)
    st["labels"].append("agent::human_override")
    st["updated_at"] = "changed"
    assert service.run_once() == []
    assert len(llm.requests) == 1


def test_milestones_are_stage_goals_with_the_project_goal_as_context(build, gitlab, tmp_path):
    ms = gitlab.add_milestone(1, "v0.1", "Stage 1: greet() exists and is tested.")
    gitlab.add_milestone(1, "Someday", "")                         # no description: not a goal
    gitlab.add_issue(1, 1, "Unrelated", "not in the milestone")
    service, _, _, _, llm = manager(build, [[("list_issues", {})], [("create_issue", ISSUE_A)],
                                            [("submit_status", STATUS)]], tmp_path)
    (o,) = service.run_once()
    assert o.issue_ref == "group/demo%1"
    task = llm.requests[0]["messages"][1]["content"]
    assert "Stage 1: greet()" in task and "Overall project goal" in task and "Greeting service" in task
    assert "Unrelated" not in task and tool_results(llm.requests[1])[0] == "No matching issues."
    created = gitlab.issues[(1, 2)]
    assert created["milestone"]["id"] == ms["id"]
    assert f"goal=milestone-{ms['id']}" in created["description"]
    assert status_issue(gitlab)["milestone"]["id"] == ms["id"]


def test_goal_file_can_live_in_the_repository(build, gitlab, tmp_path):
    bare = make_bare_repo(tmp_path, "svc", {"README.md": "# svc\n", "goal.md": "# Ship svc v1\nA working svc.\n"})
    gitlab.add_project(2, "group/svc", bare)
    service, _, _, _, llm = manager(build, [[("submit_status", STATUS)]], tmp_path, goal=None,
                                    manager__projects=["group/svc"])
    (o,) = service.run_once()
    assert o.issue_ref == "group/svc#goal"
    assert "Ship svc v1" in llm.requests[0]["messages"][1]["content"]
    assert "`goal.md` on `main`" in llm.requests[0]["messages"][1]["content"]


def test_no_goal_means_no_work(build, gitlab, tmp_path):
    service, _, _, _, llm = manager(build, [], tmp_path, goal=None)
    assert service.run_once() == []
    assert llm.requests == []


def test_dry_run_creates_nothing(make_config, gitlab, tmp_path):
    d = tmp_path / "tasking" / "projects" / "group__demo"
    d.mkdir(parents=True)
    (d / "goal.md").write_text(GOAL)
    llm = FakeLLM([[("create_issue", ISSUE_A)], [("read_issue", {"iid": -1})], [("submit_status", STATUS)]])
    try:
        cfg = make_config(llm.url, agent__role="manager", manager__projects=["group/demo"], learning__enabled=False)
        app = build_app(cfg)
        goal = app.load_item("group/demo", 0)
        o = app.handler_for(goal).process(goal, dry_run=True)
        assert o.status == "planned" and o.created == ["#-1"]
        assert gitlab.issues == {}
        assert "would be created by you" in tool_results(llm.requests[-1])[-1]
    finally:
        llm.close()


# ---------------------------------------------------------------- retiring obsolete issues
def _own(gitlab, iid, title, labels=(), assignees=()):
    gitlab.add_issue(1, iid, title, "Part of the goal. " + "x" * 80 + "\n\n---\n<sub>Created by 🤖</sub>\n"
                     "<!-- gitlab-agent:pm goal=project -->", labels=list(labels))


def test_manager_closes_an_obsolete_issue_it_created(build, gitlab, tmp_path):
    _own(gitlab, 1, "Add greet()")
    _own(gitlab, 2, "Add greet() function")
    script = [[("close_issue", {"iid": 2, "reason": "Duplicate of #1, which covers greet()."})],
              [("submit_status", STATUS)]]
    service, _, _, cfg, llm = manager(build, script, tmp_path)
    service.run_once()
    assert gitlab.issues[(1, 2)]["state"] == "closed" and gitlab.issues[(1, 1)]["state"] == "opened"
    assert any("looks obsolete" in c and "Duplicate of #1" in c for c in gitlab.comments(1, 2))
    first = llm.requests[0]
    assert {"update_issue", "close_issue"} <= set(tool_names(first))
    assert "#1 and #2" in first["messages"][1]["content"]
    assert "Closed #2" in tool_results(llm.requests[1])[-1]


def test_manager_cannot_touch_started_foreign_or_depended_on_issues(build, gitlab, tmp_path):
    _own(gitlab, 1, "Started work", labels=["agent::in-progress"])
    gitlab.add_issue(1, 2, "Written by a person", "Not ours")
    _own(gitlab, 3, "Foundation")
    gitlab.add_issue(1, 4, "Needs foundation", "Part of the goal. " + "y" * 80 +
                     "\n<!-- gitlab-agent:pm goal=project depends=3 -->", labels=["agent-pm::created"])
    reason = "No longer needed for the goal."
    script = [[("close_issue", {"iid": 1, "reason": reason})], [("close_issue", {"iid": 2, "reason": reason})],
              [("close_issue", {"iid": 3, "reason": reason})], [("submit_status", STATUS)]]
    service, _, _, cfg, llm = manager(build, script, tmp_path)
    service.run_once()
    assert all(gitlab.issues[(1, i)]["state"] == "opened" for i in (1, 2, 3))
    assert "work on it has started" in tool_results(llm.requests[1])[-1]
    assert "didn't create it" in tool_results(llm.requests[2])[-1]
    assert "depend on #3" in tool_results(llm.requests[3])[-1]


def test_manager_flags_instead_of_closing_in_flag_mode(build, gitlab, tmp_path):
    _own(gitlab, 1, "Add greet()")
    script = [[("close_issue", {"iid": 1, "reason": "The code on main already provides greet()."})],
              [("submit_status", STATUS)]]
    service, _, _, cfg, llm = manager(build, script, tmp_path, manager__obsolete_issues="flag")
    service.run_once()
    issue = gitlab.issues[(1, 1)]
    assert issue["state"] == "opened" and "agent-pm::obsolete" in issue["labels"]
    assert any("maintainer should confirm" in c for c in gitlab.comments(1, 1))


def test_manager_rewords_an_untouched_issue_and_keeps_its_marker(build, gitlab, tmp_path):
    _own(gitlab, 1, "Add greet()")
    new = "Part of the goal. Provide greet(name) returning 'Hello, <name>!' and also handle empty names.\n\n- [ ] works"
    script = [[("update_issue", {"iid": 1, "reason": "The goal now requires empty-name handling.",
                                 "description": new, "title": "Add greet() with empty-name handling"})],
              [("submit_status", STATUS)]]
    service, _, _, cfg, llm = manager(build, script, tmp_path)
    service.run_once()
    issue = gitlab.issues[(1, 1)]
    assert issue["title"] == "Add greet() with empty-name handling" and "empty names" in issue["description"]
    assert "<!-- gitlab-agent:pm goal=project -->" in issue["description"]
    assert any("revised this issue" in c for c in gitlab.comments(1, 1))


def test_issue_maintenance_can_be_turned_off(build, gitlab, tmp_path):
    _own(gitlab, 1, "Add greet()")
    service, _, _, cfg, llm = manager(build, [[("submit_status", STATUS)]], tmp_path, manager__obsolete_issues="off")
    service.run_once()
    assert not {"update_issue", "close_issue"} & set(tool_names(llm.requests[0]))
