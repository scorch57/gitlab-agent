"""Developer: a decision check splits a big issue into stacked merge requests, one part at a time."""

from __future__ import annotations

import json
from pathlib import Path

from .fakes import git
from .test_review import push_branch

OFF_CHECKS = {f"decisions__{k}": {"enabled": False} for k in ("review_check", "plan", "result", "new_issues")}
ON = {"decisions__enabled": True, "decisions__model": "decider", **OFF_CHECKS}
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


def test_fork_mode_splits_as_commits(build):
    _, worker, _, cfg, _ = build([], submission__mode="pull_request", **ON)
    assert worker._deliver(cfg.decisions.split) == "commits"     # a fork's MR can't target another MR's branch
    _, worker, _, cfg, _ = build([], **ON)
    assert worker._deliver(cfg.decisions.split) == "stacked"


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


# ----------------------------------------------------------------------------- parts as commits on one branch
COMMITS = {"decisions__split": {"deliver": "commits"}}


def branch_log(gitlab, branch, base="main"):
    return git("log", "--format=%s", f"{base}..{branch}", cwd=bare(gitlab)).splitlines()


def test_parts_as_commits_on_one_branch_make_one_merge_request(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    seen = {}

    def part_two(req):
        seen["branch_files"] = files_on(gitlab, BRANCH)      # part 1 was pushed before part 2 started
        return write("farewell.py", "def farewell(n):\n    return f'bye {n}'\n")
    service, *_, llm = build([[("submit_parts", PARTS)],
                              write("greet.py", "def greet(n):\n    return f'hi {n}'\n"), finish("Add greet()"),
                              part_two, finish("Add farewell()")], **COMMITS, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail

    assert "greet.py" in seen["branch_files"] and "farewell.py" not in seen["branch_files"]
    (mr,) = gitlab.mrs
    assert (mr["source_branch"], mr["target_branch"]) == (BRANCH, "main")
    assert "[1/2]" not in mr["title"] and mr["description"].startswith("Closes group/demo#1")
    assert "Done in 2 parts, one commit each" in mr["description"]
    assert "**Part 1: Add greet()**" in mr["description"] and "**Part 2: Add farewell()**" in mr["description"]
    assert branch_log(gitlab, BRANCH) == ["Part 2/2: Add farewell()", "Part 1/2: Add greet()"]

    planner = llm.requests[0]["messages"][0]["content"]
    assert "on the same branch, one commit per part" in planner
    tasks = [task_of(r) for r in llm.requests[1:] if r["messages"][0]["role"] == "system"]
    assert any("worked one after another on this branch; you are doing part 1 of 2" in t for t in tasks)
    assert any("Part 1 is already done and committed on this branch" in t for t in tasks)
    comments = gitlab.comments(1, 1)
    assert any("one commit per part, submitted together" in c for c in comments)
    assert any(c.startswith("✅ Part 1 of 2 done (Add greet()), committed to") for c in comments)
    assert not list((tmp_path / "state" / "splits").glob("*.json"))


def test_a_failed_part_resumes_after_the_finished_ones(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)],
                              write("greet.py", "def greet(n):\n    return n\n"), finish("Add greet()"),
                              write("farewell.py", "def farewell(n):\n    return n\n")],      # part 2 runs out
                             runner__max_iterations=2, **COMMITS, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "failed" and "part 2 of 2" in o.detail and gitlab.mrs == []
    assert branch_log(gitlab, BRANCH) == ["Part 1/2: Add greet()"]            # finished part is on the remote

    gitlab.issues[(1, 1)]["labels"] = []
    service2, *_, llm2 = build([finish("Add farewell()")], **COMMITS, **ON)
    llm2.decide = split_says(0.0)
    (o2,) = service2.run_once()
    assert o2.status == "mr_opened", o2.detail
    assert llm2.decision_requests == [] and len(llm2.requests) == 1          # only part 2 ran
    task = task_of(llm2.requests[0])
    assert "you are doing part 2 of 2" in task and "Unfinished work from the previous attempt" in task
    assert branch_log(gitlab, BRANCH) == ["Part 2/2: Add farewell()", "Part 1/2: Add greet()"]
    assert "(done in an earlier attempt)" in gitlab.mrs[0]["description"]


def test_a_grouped_issue_is_split_into_commits_on_the_shared_branch(build, gitlab):
    from .test_grouping import choose, first_mr
    mr = first_mr(build, gitlab, title=("Greeting basics", "Add a hello() helper in hello.py."))
    gitlab.add_issue(1, 2, "Greeting toolkit", BIG)
    service, *_, llm = build([choose(1, reason="both add greeting helpers"), [("submit_parts", PARTS)],
                              write("greet.py", "x = 1\n"), finish("Add greet()"),
                              write("farewell.py", "y = 2\n"), finish("Add farewell()")], **ON)   # deliver: stacked
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "mr_extended", o.detail
    assert len(gitlab.mrs) == 1                                              # no stack: the shared branch
    log = branch_log(gitlab, mr["source_branch"])
    assert log[:2] == ["Part 2/2: Add farewell()", "Part 1/2: Add greet()"] and len(log) == 3
    side = "agent/2-greeting-toolkit"
    assert side not in git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare(gitlab)).split()
    assert any("one after another on the branch of" in c for c in gitlab.comments(1, 2))
    assert "Closes group/demo#2" in mr["description"]


def test_projects_can_turn_splitting_off_or_choose_how(build, gitlab, tmp_path):
    proj = tmp_path / "tasking" / "projects" / "group__demo"
    proj.mkdir(parents=True)
    (proj / "config.yaml").write_text("split: false\n")
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([write("greet.py", "x = 1\n"), finish("All")], **ON)
    llm.decide = split_says(0.99)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and llm.decision_requests == []

    (proj / "config.yaml").write_text("split:\n  deliver: commits\n  threshold: 0.5\n")
    gitlab.issues[(1, 1)]["state"] = "closed"
    gitlab.add_issue(1, 2, "Greeting toolkit two", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)], write("a.py", "a = 1\n"), finish("A"),
                              write("b.py", "b = 1\n"), finish("B")], grouping__mode="off", **ON)
    llm.decide = split_says(0.6)                     # above the project's 0.5, below the config's 0.75
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert gitlab.mrs[-1]["source_branch"] == "agent/2-greeting-toolkit-two"   # one MR, parts as commits


def test_parts_are_sized_to_the_developer_context(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)], write("a.py", "a = 1\n"), finish("A"),
                              write("b.py", "b = 1\n"), finish("B")], runner__max_context_tokens=30000, **ON)
    llm.decide = split_says(0.9)
    service.run_once()
    assert "about 30,000 tokens" in llm.decision_requests[0]["state"]
    assert "more than the developer described in the input can finish within its working context" in \
        llm.decision_requests[0]["questions"]["should_split"]["criteria"]["true"]
    planner = llm.requests[0]["messages"][0]["content"]
    assert "holds about 30,000 tokens (roughly 90,000 characters)" in planner
    assert "each part is its own merge request, done in its own session" in planner


def test_a_grouped_split_resumes_on_top_of_a_moved_merge_request(build, gitlab, tmp_path):
    from .test_grouping import choose, first_mr
    mr = first_mr(build, gitlab, title=("Greeting basics", "Add a hello() helper in hello.py."))
    gitlab.add_issue(1, 2, "Greeting toolkit", BIG)
    service, *_, llm = build([choose(1, reason="both add greeting helpers"), [("submit_parts", PARTS)],
                              write("greet.py", "x = 1\n"), finish("Add greet()"),
                              write("farewell.py", "y = 2\n")], runner__max_iterations=2, **ON)
    llm.decide = split_says(0.9)
    (o,) = service.run_once()
    assert o.status == "failed"
    side = "agent/2-greeting-toolkit"
    assert branch_log(gitlab, side, mr["source_branch"]) == ["Part 1/2: Add greet()"]   # kept off the MR
    assert len(branch_log(gitlab, mr["source_branch"])) == 1

    work = tmp_path / "person"                                           # a person pushes to the MR: it moved
    git("clone", "-q", "-b", mr["source_branch"], str(bare(gitlab)), str(work))
    (work / "notes.md").write_text("a person pushed this\n")
    git("add", "-A", cwd=work)
    git("-c", "user.name=Alice", "-c", "user.email=alice@example.com", "commit", "-qm", "notes from a person", cwd=work)
    git("push", "-q", "origin", "HEAD", cwd=work)
    gitlab.issues[(1, 2)]["labels"] = []
    service2, *_, llm2 = build([choose(1, reason="both add greeting helpers"), finish("Add farewell()")], **ON)
    (o2,) = service2.run_once()
    assert o2.status == "mr_extended", o2.detail
    log = branch_log(gitlab, mr["source_branch"])
    assert log[:2] == ["Part 2/2: Add farewell()", "Part 1/2: Add greet()"] and len(log) == 4
    assert "notes.md" in files_on(gitlab, mr["source_branch"])          # the person's commit is kept
    assert side not in git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare(gitlab)).split()
