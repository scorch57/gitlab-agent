"""Closely related issues go on one branch / merge request (grouping)."""

from __future__ import annotations

from pathlib import Path

from .fakes import git, make_bare_repo

G14 = ("Add MODP group 14 (2048-bit)", "Implement the 2048-bit MODP group from RFC 3526 section 3.")
G15 = ("Add MODP group 15 (3072-bit)", "Implement the 3072-bit MODP group from RFC 3526 section 4.")
LOGGING = ("Add structured logging", "Log every authentication attempt as JSON.")


def do_issue(path: str, content: str, summary: str):
    return [[("write_file", {"path": path, "content": content})],
            [("finish", {"summary": summary, "commit_message": f"feat: {summary}"})]]


def choose(n: int, confidence: str = "high", reason: str = "both add MODP groups from RFC 3526"):
    return [("choose_branch", {"merge_request": n, "confidence": confidence, "reason": reason})]


def bare(gitlab) -> Path:
    return Path(gitlab.projects[1]["http_url_to_repo"])


def branches(gitlab) -> list[str]:
    return sorted(git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=bare(gitlab)).split())


def first_mr(build, gitlab, title=G14, labels=None):
    gitlab.add_issue(1, 1, *title, labels=labels)
    service, *_ = build(do_issue("dh/modp14.py", "P14 = 0xFFFF\n", "Added MODP group 14 in `dh/modp14.py`."))
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    return gitlab.mrs[-1]


def test_related_issue_is_added_to_the_open_merge_request(build, gitlab):
    mr = first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    service, *_, llm = build([choose(1)] + do_issue("dh/modp15.py", "P15 = 0xEEEE\n",
                                                    "Added MODP group 15 in `dh/modp15.py`."))
    (o,) = service.run_once()
    assert o.status == "mr_extended" and o.mr_url == mr["web_url"]
    assert len(gitlab.mrs) == 1 and branches(gitlab) == ["agent/1-add-modp-group-14-2048-bit", "main"]

    # Both issues' work is on the one branch, as two fast-forward commits.
    log = git("log", "--format=%s", f"main..{mr['source_branch']}", cwd=bare(gitlab)).splitlines()
    assert len(log) == 2 and "MODP group 15" in log[0]
    assert git("show", f"{mr['source_branch']}:dh/modp14.py", cwd=bare(gitlab)) == "P14 = 0xFFFF"

    # The merge request closes both and describes both.
    desc = mr["description"]
    assert "Closes group/demo#1\nCloses group/demo#2" in desc
    assert "## group/demo#2: Add MODP group 15 (3072-bit)" in desc and desc.rstrip().splitlines()[-1].startswith("🤖")
    assert "Added group/demo#2" in mr["notes"][-1]["body"]
    assert "agent::review" in gitlab.issues[(1, 2)]["labels"]
    note = gitlab.comments(1, 2)[-1]
    assert "added this to" in note and "both add MODP groups" in note

    # The grouping question showed the candidate; the agent was told it's on an existing branch.
    question = llm.requests[0]["messages"][1]["content"]
    assert "New issue group/demo#2" in question and "group/demo#1: Add MODP group 14" in question
    task = llm.requests[1]["messages"][1]["content"]
    assert "This issue goes on an existing branch" in task and "group/demo#1: Add MODP group 14" in task


def test_follow_up_on_a_grouped_merge_request_sees_every_issue(build, gitlab):
    mr = first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    service, *_ = build([choose(1)] + do_issue("dh/modp15.py", "P15 = 1\n", "Added group 15."))
    service.run_once()
    gitlab.refresh_mr(mr)
    gitlab.set_pipeline(mr, "success", jobs=[])
    mr["notes"].append(gitlab.note(gitlab.alice, "Please add a test for each group."))
    service, *_, llm = build([[("finish", {"summary": "Will add.", "pipeline_assessment": "not_applicable"})]] * 2)
    service.run_once()
    task = llm.requests[0]["messages"][1]["content"]
    assert "## Original issue group/demo#1" in task and "## Also implements group/demo#2" in task


def test_unrelated_issue_gets_its_own_merge_request(build, gitlab):
    first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *LOGGING)
    service, *_ = build([choose(0, reason="logging is unrelated to MODP groups")]
                        + do_issue("log.py", "x = 1\n", "Added logging."))
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 2


def test_unsure_pick_is_not_used(build, gitlab):
    first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    service, *_ = build([choose(1, "medium")] + do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 2


def test_unusable_answer_falls_back_to_a_new_merge_request(build, gitlab):
    first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    service, *_ = build(["I think they're related!"] + do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_opened"


def test_text_tool_call_answer_is_understood(build, gitlab):
    first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    text = '{"name": "choose_branch", "arguments": {"merge_request": 1, "confidence": "high", "reason": "same RFC"}}'
    service, *_ = build([text] + do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_extended"


def test_shared_group_label_groups_without_asking_the_model(build, gitlab):
    first_mr(build, gitlab, labels=["agent-group::modp"])
    gitlab.add_issue(1, 2, *LOGGING, labels=["agent-group::modp"])     # the label decides, not the title
    service, *_, llm = build(do_issue("dh/modp15.py", "x = 1\n", "Added."), grouping__mode="labels")
    (o,) = service.run_once()
    assert o.status == "mr_extended" and "agent-group::modp" in o.detail
    assert all(r["tools"][0]["function"]["name"] != "choose_branch" for r in llm.requests)


def test_no_grouping_when_turned_off_or_full_or_red(build, gitlab):
    mr = first_mr(build, gitlab)
    gitlab.add_issue(1, 2, *G15)
    for overrides in ({"grouping__mode": "off"}, {"grouping__max_issues_per_branch": 1}):
        _, worker, forge, _, llm = build(do_issue("dh/modp15.py", "x = 1\n", "Added group 15."), **overrides)
        assert worker.process(forge.get_issue(1, 2), dry_run=True).status == "dry_run"
        assert not any("choose_branch" in str(r.get("tools")) for r in llm.requests), overrides
    gitlab.set_pipeline(mr, "failed", jobs=[])
    _, worker, forge, _, llm = build(do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    worker.process(forge.get_issue(1, 2), dry_run=True)
    assert not any("choose_branch" in str(r.get("tools")) for r in llm.requests)


def test_other_projects_merge_requests_are_not_candidates(build, gitlab, tmp_path):
    first_mr(build, gitlab)
    gitlab.add_project(2, "group/other", make_bare_repo(tmp_path / "other", "other", {"README.md": "x\n"}))
    gitlab.add_issue(2, 1, *G15)
    service, *_, llm = build(do_issue("dh/modp15.py", "x = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    assert not any("choose_branch" in str(r.get("tools")) for r in llm.requests)


# ----------------------------------------------------------------------------- ready only after related issues land
def ready_notes(mr) -> list[str]:
    return [n["body"] for n in mr["notes"] if "Ready for review" in n["body"]]


def green(gitlab, mr):
    gitlab.refresh_mr(mr)
    gitlab.set_pipeline(mr, "success", jobs=[])


def test_draft_stays_draft_while_a_related_issue_is_queued(build, gitlab):
    mr = first_mr(build, gitlab)
    green(gitlab, mr)
    gitlab.add_issue(1, 2, *G15)
    service, *_, llm = build([choose(1),                     # ready check: G15 belongs on this MR
                              choose(1)]                     # the issue worker's own grouping check
                             + do_issue("dh/modp15.py", "P15 = 1\n", "Added group 15."))
    (o,) = service.run_once()
    assert o.status == "mr_extended"
    assert mr["draft"] and not ready_notes(mr)              # not marked ready before G15 was added

    green(gitlab, mr)                                         # CI passes on the commit with both groups
    service, *_, llm = build([])
    assert service.run_once() == []
    assert not mr["draft"] and len(ready_notes(mr)) == 1     # nothing queued any more: ready now
    assert llm.requests == []


def test_unrelated_queued_issue_does_not_hold_the_draft(build, gitlab):
    mr = first_mr(build, gitlab)
    green(gitlab, mr)
    gitlab.add_issue(1, 2, *LOGGING)
    service, *_ = build([choose(0, reason="unrelated"), choose(0, reason="unrelated")]
                        + do_issue("log.py", "x = 1\n", "Added logging."))
    service.run_once()
    assert not mr["draft"] and ready_notes(mr)


def test_queued_check_is_asked_once_per_commit(build, gitlab):
    mr = first_mr(build, gitlab)
    green(gitlab, mr)
    gitlab.add_issue(1, 2, *G15)
    service, _, forge, _, llm = build([choose(1)])
    full = forge.get_merge_request(1, mr["iid"])
    assert [i.ref for i in service.source.queued_for(full)] == ["group/demo#2"]
    assert [i.ref for i in service.source.queued_for(full)] == ["group/demo#2"]   # cached
    assert len(llm.requests) == 1


def test_shared_group_label_holds_the_draft_without_a_model_call(build, gitlab):
    mr = first_mr(build, gitlab, labels=["agent-group::modp"])
    green(gitlab, mr)
    gitlab.add_issue(1, 2, *G15, labels=["agent-group::modp"])
    service, _, forge, _, llm = build([], grouping__mode="labels")
    assert service.source.followups.mark_ready_if_green(forge.get_merge_request(1, mr["iid"]), []) is False
    assert mr["draft"] and llm.requests == []
