"""Developer: a decision check splits a big issue into stacked merge requests, one part at a time."""

from __future__ import annotations

import json
from pathlib import Path

from .fakes import git

ON = {"decisions__enabled": True, "decisions__model": "decider"}
BIG = ("Build the greeting toolkit.\n\n" + "1. A `greet(name)` helper in greet.py returning 'hi <name>', with tests.\n"
       "2. A `farewell(name)` helper in farewell.py returning 'bye <name>', with tests.\n"
       + "Both are needed by the CLI team; keep them small and documented. " * 6)
BRANCH = "agent/1-greeting-toolkit"
PARTS = {"parts": [
    {"title": "Add greet()", "description": "Create greet.py with greet(name) and its tests. Leave farewell for later."},
    {"title": "Add farewell()", "description": "Create farewell.py with farewell(name) and its tests."}]}


def write(path, text):
    return [("write_file", {"path": path, "content": text})]


def finish(summary):
    return [("finish", {"summary": summary, "commit_message": summary})]


def split_says(p):
    return lambda req: {"answers": [{"type": "predicate", "name": "should_split", "probability": p}]}


def bare(gitlab) -> Path:
    return Path(gitlab.projects[1]["http_url_to_repo"])


def files_on(gitlab, branch):
    return git("ls-tree", "--name-only", branch, cwd=bare(gitlab)).split()


def task_of(request) -> str:
    return request["messages"][1]["content"]


def test_big_issue_becomes_a_stack_of_merge_requests(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    script = [[("submit_parts", PARTS)],
              write("greet.py", "def greet(n):\n    return f'hi {n}'\n"), finish("Add greet()"),
              write("farewell.py", "def farewell(n):\n    return f'bye {n}'\n"), finish("Add farewell()")]
    service, worker, forge, cfg, llm = build(script, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail

    asked = llm.decision_requests[0]
    assert asked["_path"] == "/v1/systemone" and asked["questions"]["should_split"]["type"] == "noul"
    assert "a typo or wording fix" in asked["questions"]["should_split"]["criteria"]["false"]
    assert "Build the greeting toolkit" in asked["state"]
    one, two = gitlab.mrs
    assert (one["source_branch"], one["target_branch"]) == (f"{BRANCH}-p1", "main")
    assert (two["source_branch"], two["target_branch"]) == (f"{BRANCH}-p2", f"{BRANCH}-p1")
    assert "[1/2] Add greet()" in one["title"] and "[2/2] " in two["title"]
    assert one["description"].startswith("Part of group/demo#1") and "Closes" not in one["description"]
    assert two["description"].startswith("Closes group/demo#1") and "review and merge that first" in two["description"]
    assert files_on(gitlab, f"{BRANCH}-p1").count("farewell.py") == 0
    assert {"greet.py", "farewell.py"} <= set(files_on(gitlab, f"{BRANCH}-p2"))   # stacked on part 1

    tasks = [task_of(r) for r in llm.requests if r["messages"][0]["role"] == "system"
             and "submit_parts" not in str(r.get("tools"))]
    part1 = next(t for t in tasks if "you are doing part 1 of 2" in t)
    part2 = next(t for t in tasks if "you are doing part 2 of 2" in t)
    assert "Leave farewell for later" in part1 and "You are working on top of part 1" in part2

    comments = gitlab.comments(1, 1)
    assert any("as a stack" in c and "1. Add greet()" in c for c in comments)
    assert any("Part 1 of 2 is up for review" in c for c in comments)
    assert "all 2 parts are now up for review" in comments[-1]
    assert "agent::review" in gitlab.issues[(1, 1)]["labels"]
    assert not (tmp_path / "state" / "splits").exists() or not list((tmp_path / "state" / "splits").iterdir())


def test_unsure_check_means_one_merge_request(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([write("greet.py", "x = 1\n"), finish("All of it")], **ON)
    llm.decide = split_says(0.4)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 1
    assert gitlab.mrs[0]["source_branch"] == BRANCH and gitlab.mrs[0]["target_branch"] == "main"
    saved = json.loads((tmp_path / "state" / "splits" / "group_demo_1.json").read_text())
    assert saved["split"] is False and saved["probability"] == 0.4      # not asked again on a retry


def test_a_failed_part_is_retried_without_redoing_the_stack(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)],
                              write("greet.py", "def greet(n):\n    return n\n"), finish("Add greet()"),
                              write("farewell.py", "def farewell(n):\n    return n\n")],   # part 2 runs out
                             runner__max_iterations=2, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "failed" and len(gitlab.mrs) == 1
    assert "agent/wip/issue-1-p2" in git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare(gitlab))

    gitlab.issues[(1, 1)]["labels"] = []
    service2, *_, llm2 = build([finish("Add farewell()")], **ON)
    llm2.decide = split_says(0.0)                    # would say "don't split" now: must not be asked
    (o2,) = service2.run_once()
    assert o2.status == "mr_opened", o2.detail
    assert llm2.decision_requests == [] and len(gitlab.mrs) == 2
    assert gitlab.mrs[1]["target_branch"] == f"{BRANCH}-p1"
    assert "Unfinished work from the previous attempt" in task_of(llm2.requests[0])
    assert "farewell.py" in files_on(gitlab, f"{BRANCH}-p2")


def test_a_merged_part_is_not_redone_and_the_next_part_targets_main(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)],
                              write("greet.py", "def greet(n):\n    return n\n"), finish("Add greet()"),
                              write("farewell.py", "x\n")], runner__max_iterations=2, **ON)
    llm.decide = split_says(0.9)
    service.run_once()
    one = gitlab.mrs[0]
    one["state"] = "merged"                          # part 1 merged and its branch deleted
    git("update-ref", "refs/heads/main", f"refs/heads/{BRANCH}-p1", cwd=bare(gitlab))
    git("update-ref", "-d", f"refs/heads/{BRANCH}-p1", cwd=bare(gitlab))

    gitlab.issues[(1, 1)]["labels"] = []
    service2, *_ = build([finish("Add farewell()")], **ON)
    (o2,) = service2.run_once()
    assert o2.status == "mr_opened", o2.detail
    assert len(gitlab.mrs) == 2 and gitlab.mrs[1]["target_branch"] == "main"
    assert "review and merge that first" not in gitlab.mrs[1]["description"]


def test_short_issues_and_disabled_checks_never_ask(build, gitlab):
    gitlab.add_issue(1, 1, "Tiny fix", "Fix the typo in README.")
    service, *_, llm = build([write("README.md", "# demo\n"), finish("Typo")], **ON)
    llm.decide = split_says(0.99)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert llm.decision_requests == []

    gitlab.add_issue(1, 2, "Greeting toolkit", BIG)
    gitlab.issues[(1, 1)]["state"] = "closed"
    service, *_, llm = build([write("greet.py", "x = 1\n"), finish("All")], decisions__split={"enabled": False},
                             grouping__mode="off", **ON)      # issue 1's MR is open: don't ask about grouping
    llm.decide = split_says(0.99)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert llm.decision_requests == []


def test_a_plan_with_one_part_is_not_a_split(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", {"parts": PARTS["parts"][:1]})],
                              write("greet.py", "x = 1\n"), finish("All")], **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 1 and gitlab.mrs[0]["source_branch"] == BRANCH


def test_dry_run_plans_the_stack_but_creates_nothing(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, worker, forge, cfg, llm = build([[("submit_parts", PARTS)], write("greet.py", "x = 1\n"),
                                              finish("Add greet()")], **ON)
    llm.decide = split_says(0.9)
    o = worker.process(forge.get_issue(1, 1), dry_run=True)
    assert o.status == "dry_run" and gitlab.mrs == []
    assert gitlab.comments(1, 1) == [] and not (tmp_path / "state" / "splits").exists()


def test_fork_mode_never_splits(build):
    _, worker, *_ = build([], submission__mode="pull_request", **ON)
    assert worker._may_split() is False                 # a fork's MR can't target another MR's branch
    _, worker, *_ = build([], **ON)
    assert worker._may_split() is True


def test_split_wording_comes_from_the_config(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([write("greet.py", "x = 1\n"), finish("All")], decisions__split={
        "criteria": {"true": "it lists several items that can each be built and tested alone, even small ones"}}, **ON)
    llm.decide = split_says(0.1)
    service.run_once()
    q = llm.decision_requests[0]["questions"]["should_split"]
    assert q["criteria"]["true"] == "it lists several items that can each be built and tested alone, even small ones"
    assert "a typo or wording fix" in q["criteria"]["false"]          # not overridden: built-in wording
    assert q["instructions"].startswith("Should this issue be delivered as several")


def test_split_criteria_only_take_true_and_false(make_config):
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="only 'true' and 'false'"):
        make_config("http://x", decisions__split={"criteria": {"yes": "x"}})
