"""An issue that builds on an open merge request is stacked on it, and waits until that one passes (!12 and !13)."""

from __future__ import annotations

import pytest

from gitlab_agent.grouping import top_of

from .fakes import git
from .test_grouping import bare, do_issue, green
from .test_manager import ISSUE_A, ISSUE_B, STATUS, manager

CLI = ("Set up the CLI with a demo mode", "Create cli.py with a `demo` command.")
MAP = ("Add the map mode", "Add a `map` command to the CLI.")
BASE_BRANCH, TOP_BRANCH = "agent/1-set-up-the-cli-with-a-demo-mode", "agent/2-add-the-map-mode"


def pick(n: int = 1, how: str = "stack", reason: str = "it adds a command to that CLI"):
    return [("choose_branch", {"merge_request": n, "confidence": "high", "reason": reason, "how": how})]


def after(*deps: int) -> str:
    return f"{MAP[1]}\n<!-- gitlab-agent:pm goal=project depends={','.join(map(str, deps))} -->"


MAP_WORK = do_issue("map.py", "import cli\n", "Added the map mode.")


def base_mr(build, gitlab):
    gitlab.add_issue(1, 1, *CLI)
    service, *_ = build(do_issue("cli.py", "def demo(): ...\n", "Set up the CLI."))
    service.run_once()
    gitlab.refresh_mr(gitlab.mrs[-1])
    return gitlab.mrs[-1]


def asked(llm) -> int:
    return sum("choose_branch" in str(r.get("tools")) for r in llm.requests)


def notes(gitlab, iid=2) -> list[str]:
    return [c for c in gitlab.comments(1, iid) if "gitlab-agent-waiting" in c]


@pytest.mark.parametrize("by", ["depends_on", "model"])
def test_dependent_issue_gets_its_own_mr_on_top(build, gitlab, by):
    base = base_mr(build, gitlab)
    green(gitlab, base)
    gitlab.add_issue(1, 2, MAP[0], after(1) if by == "depends_on" else MAP[1])
    service, *_, llm = build(([] if by == "depends_on" else [pick()]) + MAP_WORK)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and asked(llm) == (by == "model")
    top = gitlab.mrs[-1]
    assert (top["source_branch"], top["target_branch"]) == (TOP_BRANCH, BASE_BRANCH)
    assert base["target_branch"] == "main" and "#2" not in base["description"]
    # One commit on top of the base branch, which has its work.
    assert len(git("log", "--format=%s", f"{BASE_BRANCH}..{TOP_BRANCH}", cwd=bare(gitlab)).splitlines()) == 1
    assert "demo" in git("show", f"{TOP_BRANCH}:cli.py", cwd=bare(gitlab))
    assert top["description"].startswith("Closes group/demo#2\n\n**Stacked on group/demo!1**")
    assert "merged first" in gitlab.comments(1, 2)[-1]
    task = llm.requests[-2]["messages"]
    assert "builds on a merge request that isn't merged yet" in task[1]["content"]
    assert f"created from `{BASE_BRANCH}`" in task[0]["content"]


@pytest.mark.parametrize("status", ["failed", "running", "pending"])
def test_waits_until_the_base_passes(build, gitlab, status):
    base = base_mr(build, gitlab)
    gitlab.set_pipeline(base, status, jobs=[])
    gitlab.add_issue(1, 2, MAP[0], MAP[1])
    service, *_, llm = build([pick()] + MAP_WORK, followup__enabled=False)
    for _ in range(3):
        assert service.run_once() == []
    assert asked(llm) == len(llm.requests) == 1                       # asked once, not every poll
    assert gitlab.issues[(1, 2)]["labels"] == []                       # never claimed
    assert len(notes(gitlab)) == (status == "failed")
    green(gitlab, base)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and gitlab.mrs[-1]["target_branch"] == BASE_BRANCH


def test_the_waiting_comment_is_not_repeated_after_a_restart(build, gitlab):
    gitlab.set_pipeline(base_mr(build, gitlab), "failed", jobs=[])
    gitlab.add_issue(1, 2, MAP[0], after(1))
    for _ in range(2):
        service, *_ = build([], followup__enabled=False)
        assert service.run_once() == []
    assert len(notes(gitlab)) == 1


def test_a_failing_mr_does_not_hold_up_unrelated_work(build, gitlab):
    gitlab.set_pipeline(base_mr(build, gitlab), "failed", jobs=[])
    gitlab.add_issue(1, 2, MAP[0], after(1))
    gitlab.add_issue(1, 3, "Add logging", "Log requests.")
    service, *_ = build([pick(0)] + do_issue("log.py", "x = 1\n", "Added logging."), followup__enabled=False)
    (o,) = service.run_once()                                        # one slot: the waiting issue doesn't use it up
    assert o.issue_ref == "group/demo#3" and gitlab.mrs[-1]["target_branch"] == "main"


def test_related_variant_also_waits_and_is_then_added(build, gitlab):
    base = base_mr(build, gitlab)
    gitlab.set_pipeline(base, "failed", jobs=[])
    gitlab.add_issue(1, 2, *MAP)
    service, *_ = build([pick(how="add")] + MAP_WORK, followup__enabled=False)
    assert service.run_once() == []
    green(gitlab, base)
    (o,) = service.run_once()
    assert o.status == "mr_extended" and len(gitlab.mrs) == 1


def test_worker_releases_the_issue_if_the_base_changed_meanwhile(build, gitlab):
    base = base_mr(build, gitlab)
    gitlab.add_issue(1, 2, MAP[0], after(1))
    _, worker, forge, _, llm = build([])
    issue = forge.get_issue(1, 2)
    gitlab.set_pipeline(base, "running", jobs=[])
    o = worker.process(issue)
    assert o.status == "waiting" and "group/demo!1" in o.detail
    assert gitlab.issues[(1, 2)]["labels"] == [] and llm.requests == []


@pytest.mark.parametrize("gone", ["merged", "closed issue"])
def test_starts_from_main_once_the_dependency_is_done(build, gitlab, gone):
    base = base_mr(build, gitlab)
    if gone == "merged":
        base["state"] = "merged"
    gitlab.issues[(1, 1)]["state"] = "closed"
    gitlab.add_issue(1, 2, MAP[0], after(1))
    service, *_ = build(([] if gone == "merged" else [pick(0)]) + MAP_WORK, followup__enabled=False)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and gitlab.mrs[-1]["target_branch"] == "main"


def test_stacking_can_be_turned_off_and_is_off_for_forks(build, gitlab):
    base_mr(build, gitlab)
    gitlab.add_issue(1, 2, MAP[0], after(1))
    for off in ({"grouping__stack_dependents": False}, {"submission__mode": "pull_request"}):
        _, worker, forge, _, llm = build([pick(0)], **off)
        assert worker.grouper.find_home(forge.get_issue(1, 2)) is None
        assert "how" not in str(llm.requests[0]["tools"][0]["function"]["parameters"]["required"])


def test_tests_of_the_base_are_protected(build, gitlab):
    gitlab.add_issue(1, 1, *CLI)
    service, *_ = build(do_issue("test_cli.py", "def test_demo():\n    assert True\n", "Set up the CLI."))
    service.run_once()
    green(gitlab, gitlab.mrs[-1])
    gitlab.add_issue(1, 2, MAP[0], after(1))
    service, *_, llm = build([[("write_file", {"path": "test_cli.py", "content": "def test_map():\n    assert True\n"})],
                              [("finish", {"summary": "x", "commit_message": "x"})]] + MAP_WORK * 2)
    service.run_once()
    refused = [m["content"] for r in llm.requests for m in r["messages"] if m.get("role") == "tool"
               and "test_demo" in (m["content"] or "")]
    assert refused and BASE_BRANCH in refused[0]


def test_the_model_picks_a_merge_request_by_its_own_number(build, gitlab):
    """It answered 12 for !12 while its place in the list was expected, so every pick was dropped."""
    base = base_mr(build, gitlab)
    base["iid"], base["references"] = 12, {"full": "group/demo!12"}
    gitlab.add_issue(1, 2, *MAP)
    _, worker, forge, _, llm = build([pick(12)])
    home = worker.grouper.find_home(forge.get_issue(1, 2))
    assert home and home.stack and home.mr.iid == 12
    assert "### Merge request 12 (group/demo!12)" in llm.requests[0]["messages"][1]["content"]


# ----------------------------------------------------------------------------- the order of work
def stub(iid, source, target="main"):
    return type("MR", (), {"iid": iid, "source_branch": source, "target_branch": target})()


def test_top_of_a_stack():
    a, b, c, other = stub(1, "a"), stub(2, "b", "a"), stub(3, "c", "b"), stub(4, "d")
    everything = [a, b, c, other]
    assert top_of([a, c], everything) is c and top_of([a], everything) is a
    assert top_of([a, other], everything) is None
    loop = [stub(1, "a", "b"), stub(2, "b", "a")]
    assert top_of(loop, loop) is loop[0]


def test_failed_pipelines_come_first_then_the_bottom_of_a_stack(build, gitlab):
    base = base_mr(build, gitlab)
    green(gitlab, base)
    gitlab.add_issue(1, 2, MAP[0], after(1))
    build(MAP_WORK)[0].run_once()
    top = gitlab.mrs[-1]
    gitlab.refresh_mr(top)
    gitlab.add_thread(base, gitlab.alice, "Rename this.")
    gitlab.set_pipeline(top, "failed", jobs=[])
    gitlab.add_issue(1, 3, "Add logging", "Log requests.")
    service, *_ = build([])
    order = lambda: [i.ref for i in service.source.find_work(set(), 2)]
    assert order() == ["group/demo!2", "group/demo!1"]               # a failed pipeline before a review thread
    gitlab.set_pipeline(base, "failed", jobs=[])
    assert order() == ["group/demo!1", "group/demo!2"]               # both failed: the lower one first


# ----------------------------------------------------------------------------- the manager
def test_manager_releases_once_the_dependency_can_be_stacked_on(build, gitlab, tmp_path):
    base = base_mr(build, gitlab)
    gitlab.issues[(1, 1)]["description"] += "\n<!-- gitlab-agent:pm goal=project -->"
    gitlab.set_pipeline(base, "failed", jobs=[])
    service, *_ = manager(build, [[("create_issue", ISSUE_B)], [("submit_status", STATUS)]], tmp_path,
                          manager__assign_to=["agent-bot"])
    service.run_once()
    b = gitlab.issues[(1, 2)]
    service.source.find_work(set(), 1)
    assert b["assignees"] == [] and "agent-pm::blocked" in b["labels"]          # the base is red
    green(gitlab, base)
    service.source.find_work(set(), 1)
    assert [u["username"] for u in b["assignees"]] == ["agent-bot"] and "agent-pm::blocked" not in b["labels"]
    assert base["web_url"] in gitlab.comments(1, 2)[-1] and "stacked" in gitlab.comments(1, 2)[-1]


def test_manager_waits_for_closing_when_stacking_is_off(build, gitlab, tmp_path):
    green(gitlab, base_mr(build, gitlab))
    gitlab.add_issue(1, 2, MAP[0], after(1), ["agent-pm::blocked"], assigned=False)
    service, *_ = manager(build, [], tmp_path, manager__assign_to=["agent-bot"], grouping__stack_dependents=False)
    service.source.find_work(set(), 1)
    assert gitlab.issues[(1, 2)]["assignees"] == []


def test_forgotten_dependency_is_added_and_group_label_repaired(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, *CLI)
    gitlab.add_issue(1, 5, "Old work", state="closed")
    issue = ISSUE_B | {"depends_on": [], "labels": ["agent-group:cli"]}
    service, *_, llm = manager(build, [[("create_issue", issue)], [("submit_status", STATUS)]], tmp_path)
    llm.overlap = lambda req: [("report_overlap", {"deliverable": "x", "issue": 0, "relation": "different",
                                                   "reason": "new", "builds_on": [1, "#5", 77]})]
    service.run_once()
    made = gitlab.issues[(1, 6)]
    assert "depends=1 -->" in made["description"]                    # only open, existing issues
    assert made["assignees"] == [] and {"agent-pm::blocked", "agent-group::cli"} <= set(made["labels"])
