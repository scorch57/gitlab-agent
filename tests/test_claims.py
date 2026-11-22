"""Review findings are presumed correct; what the agent says is checked against the files on the branch."""

from __future__ import annotations

from gitlab_agent.agent.claims import check_evidence, mentioned_paths, missing_mentions

from .test_followup import agent_mr

MISSING = "The MR description says `src/token.py` was added, but it isn't in the diff."
WRITE_TOKEN = ("write_file", {"path": "src/token.py", "content": "def issue_token():\n    return 'abc'\n"})


def finish(summary="Done.", replies=None, **kw):
    return [("finish", {"summary": summary, "pipeline_assessment": "not_applicable",
                        "thread_responses": replies or [], **kw})]


def reviewer_thread(gitlab, mr, body=MISSING):
    return gitlab.add_thread(mr, gitlab.alice, body)


# ----------------------------------------------------------------------------- checks
def test_mentioned_paths():
    text = ("Updated `src/lib.rs:42`, `Cargo.toml` and `./README.md`; see `docs/guide.md#L3-L9`. "
            "Not paths: `self.key`, `v1.2.3`, `std::fmt`, `foo()`, `https://x.io/a.md`, `--release`.")
    assert [p for p, _ in mentioned_paths(text)] == ["src/lib.rs", "Cargo.toml", "README.md", "docs/guide.md"]


def test_missing_mentions_ignore_removed_files(tmp_path):
    (tmp_path / "calc.py").write_text("x = 1\n")
    text = "Changed `calc.py`, added `src/token.py`, and removed `old.py`. Renamed `a.py` to `calc.py`."
    assert missing_mentions(text, tmp_path) == ["src/token.py"]


def test_check_evidence(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    assert check_evidence([{"path": "calc.py", "text": "return   a + b"}], tmp_path) == (True, [])
    assert check_evidence([{"path": "calc.py:2", "text": "def add(a, b): return a + b"}], tmp_path)[0]
    ok, why = check_evidence([{"path": "calc.py", "text": "return a * b"}], tmp_path)
    assert not ok and "does not contain" in why[0]
    assert "does not exist" in check_evidence([{"path": "nope.py", "text": "x"}], tmp_path)[1][0]
    assert "not a file in the repository" in check_evidence([{"path": "../etc/passwd", "text": "root"}], tmp_path)[1][0]
    assert not check_evidence([], tmp_path)[0]


# ----------------------------------------------------------------------------- follow-up rounds
def test_missing_work_is_done_when_the_reviewer_points_it_out(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    mr["description"] = "Adds `src/token.py` with `issue_token()`."
    thread = reviewer_thread(gitlab, mr)
    service, *_, llm = build([
        [WRITE_TOKEN],
        finish("Added `src/token.py`; it was missing from the branch.", commit_message="feat: add token module",
               replies=[{"discussion_id": thread["id"], "reply": "You're right, it was never committed. Added.",
                         "resolved": True}]),
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "fixed" and outcome.pushed_sha
    task = llm.requests[0]["messages"][1]["content"]
    assert "## What this merge request actually changes" in task and "- added: `calc.py`" in task
    assert "src/token.py" not in task.split("## What this merge request actually changes")[1].split("<details>")[0]
    assert "claims, not evidence" in task
    assert "assume the reviewer is right" in llm.requests[0]["messages"][0]["content"]
    assert "✅ Addressed in" in thread["notes"][-1]["body"] and not thread["notes"][0]["resolved"]


def test_insisting_it_is_done_without_changes_is_pushed_back(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    thread = reviewer_thread(gitlab, mr)
    claim = finish("`src/token.py` is already there.",
                   replies=[{"discussion_id": thread["id"], "reply": "It's already done.", "resolved": True}])
    service, *_, llm = build([claim, claim, [WRITE_TOKEN],
                              finish("Added `src/token.py`.", commit_message="feat: token",
                                     replies=[{"discussion_id": thread["id"], "reply": "Added now.",
                                               "resolved": True}])])
    (outcome,) = service.run_once()
    assert outcome.status == "fixed"
    steers = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert any("you haven't changed any files. Assume they are right" in s for s in steers)
    assert any("don't exist on the branch: `src/token.py`" in s and "no evidence given" in s for s in steers)


def test_reply_backed_by_the_files_is_accepted_without_changes(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    thread = reviewer_thread(gitlab, mr, "add() must return the sum of a and b.")
    reply = {"discussion_id": thread["id"], "reply": "It returns `a - b`... checking.", "resolved": False}
    evidence = {"discussion_id": thread["id"], "reply": "The file shows the current code; you're right, fixing.",
                "resolved": False, "evidence": [{"path": "calc.py", "text": "return a - b"}]}
    service, *_, llm = build([finish(replies=[reply]), finish("Explained.", replies=[evidence])])
    (outcome,) = service.run_once()
    assert outcome.status == "responded"
    assert "you're right" in thread["notes"][-1]["body"] and "⚠️" not in thread["notes"][-1]["body"]


def test_made_up_evidence_is_refused(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    thread = reviewer_thread(gitlab, mr, "add() subtracts.")
    fake = finish("Already fixed.", replies=[{"discussion_id": thread["id"], "reply": "Already fixed.",
                                              "resolved": True,
                                              "evidence": [{"path": "calc.py", "text": "return a + b"}]}])
    service, *_, llm = build([fake, fake, fake, fake])
    (outcome,) = service.run_once()
    steers = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert any("`calc.py` does not contain: return a + b" in s for s in steers)
    assert "couldn't point to where this is handled" in thread["notes"][-1]["body"]
    assert not thread["notes"][0]["resolved"]          # never resolved on an unproven claim


def test_presuming_the_reviewer_correct_can_be_turned_off(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    thread = reviewer_thread(gitlab, mr, "Please explain the algorithm.")
    service, *_, llm = build([finish("Explained.", replies=[{"discussion_id": thread["id"],
                                                             "reply": "It's a plain sum.", "resolved": True}])],
                             followup__presume_reviewer_correct=False)
    (outcome,) = service.run_once()
    assert outcome.status == "responded" and len(llm.requests) == 1


# ----------------------------------------------------------------------------- issue runs
def test_issue_summary_naming_files_that_were_never_written_is_refused(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add a token module")
    service, *_, llm = build([
        [("finish", {"summary": "Added `src/token.py` with `issue_token()`.", "commit_message": "feat: token"})],
        [WRITE_TOKEN],
        [("finish", {"summary": "Added `src/token.py` with `issue_token()`.", "commit_message": "feat: token"})],
    ])
    (outcome,) = service.run_once()
    assert outcome.status == "mr_opened"
    steers = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert any("names files that don't exist in the repository: `src/token.py`" in s for s in steers)
