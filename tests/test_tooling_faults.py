"""Faults seen while watching real runs: claims nothing had checked, refused evidence, repeated concerns, endless reviews."""

from __future__ import annotations

import pytest

from gitlab_agent.agent.claims import missing_mentions
from gitlab_agent.checklist import ChecklistError, apply
from gitlab_agent.followup.errors import FORMAT, split_errors
from gitlab_agent.followup.source import FollowUpSource, followup_marker
from gitlab_agent.review.worker import ReviewWorker

from .fakes import git
from .test_acceptance import ISSUE, RIGHT, verdicts
from .test_followup import agent_mr
from .test_one_error import FIX_ADD, FIX_MUL, setup, tool_outputs
from .test_stacking import finish, write

FINISH = [("finish", {"summary": "Fixed both.", "pipeline_assessment": "fixed", "pipeline_explanation": "bugs"})]


def commit(message="fix"):
    return ("commit_fix", {"commit_message": message})


# ----------------------------------------------------------------------------- pipeline errors
def test_every_formatting_place_in_a_file_is_shown():
    log = ("Diff in /builds/a/b/src/x.rs:3:\n-a\n+b\nDiff in /builds/a/b/src/x.rs:40:\n-c\n+d\n"
           "Diff in /builds/a/b/src/y.rs:1:\n-e\n+f\nDiff in /builds/a/b/src/x.rs:3:\n-a\n+b\n")
    x, y = split_errors(log)
    assert (x.kind, y.kind) == (FORMAT, FORMAT) and "+d" in x.text and x.text.count("+b") == 1 and "+f" not in x.text


def test_without_check_commands_nothing_is_called_fixed(build, gitlab, tmp_path):
    mr = setup(gitlab, tmp_path, "true")
    (tmp_path / "tasking" / "projects" / "group__demo" / "config.yaml").write_text("verify: []\n")
    service, *_, llm = build([[FIX_ADD], [commit()], [FIX_MUL], [commit()], FINISH])
    service.run_once()
    out = "\n".join(tool_outputs(llm))
    assert "Nothing has checked it" in out and "is fixed" not in out and "run_checks" not in out
    note = mr["notes"][-1]["body"]
    assert "fixed 0 of 2" in note and "couldn't check here" in note and "✅ fixed" not in note and "fixes=0" in note


def test_a_fix_that_solves_the_next_error_too_can_be_recorded(build, gitlab, tmp_path):
    setup(gitlab, tmp_path, "true")
    (tmp_path / "tasking" / "projects" / "group__demo" / "config.yaml").write_text("verify: []\n")
    service, *_, llm = build([[FIX_ADD], [FIX_MUL], [commit()], [commit()], [commit()], FINISH])
    service.run_once()
    first, again = tool_outputs(llm)[-2:]
    assert "If that fix solved this error too" in first and "No listed errors are left" in again


# ----------------------------------------------------------------------------- claims and evidence
def test_files_the_program_writes_may_be_named(tmp_path):
    git("init", "-q", cwd=tmp_path)
    (tmp_path / "main.rs").write_text('File::create("map.csv")?; // also util.rs\n')
    (tmp_path / "README.md").write_text("See other.csv\n")
    assert missing_mentions("Writes `map.csv`, `other.csv` and `util.rs`.", tmp_path) == ["other.csv", "util.rs"]


@pytest.mark.parametrize("name, accepted", [("out.csv", True), ("extra_test.py", False)])
def test_program_output_is_evidence_and_the_checkers_own_code_is_not(build, gitlab, name, accepted):
    gitlab.add_issue(1, 1, "Greet", ISSUE)
    results = verdicts("met", "met")
    results[0][1]["results"][0]["evidence"] = f"Ran it and {name} had the right rows"
    service, *_, llm = build(_do() +
                             [[("run_command", {"command": f"echo x > {name}"})], results, verdicts("met", "met")])
    service.run_once()
    said = [m["content"] for r in llm.requests for m in r["messages"] if m["role"] == "tool"]
    assert any("your evidence relies on" in s for s in said) is not accepted


def _do():
    return [write("greet.py", RIGHT), finish("Added greet()")]


def test_checklist_items_can_go_under_a_heading():
    text = "### Acceptance Criteria\nAll of:\n- [ ] one\n  - [ ] sub\n\n### Tests\nUnit tests.\n"
    new, _ = apply(text, add=["two"], under="Acceptance Criteria")
    assert "  - [ ] sub\n- [ ] two\n\n### Tests" in new
    assert "### Tests\n- [ ] t\nUnit" in apply(text, add=["t"], under="### Tests")[0]
    with pytest.raises(ChecklistError):
        apply(text, add=["x"], under="Nowhere")


# ----------------------------------------------------------------------------- reviews
A = ("The use of hardcoded ANSI escape codes in `src/bin/dh_tool.rs` might not work across all terminals and can lead to garbled "
     "output if the output is redirected to a file. Although the `anstream` crate is already in `Cargo.toml` and `Cargo.lock`, "
     "it is currently not being used. Using a crate like `anstream` would make the output more robust across different environments.")
B = ("The use of hardcoded ANSI escape codes might not work across all terminals and can lead to garbled output if the terminal "
     "doesn't support them or if the output is redirected to a file. Consider using a crate like `anstream` or `colored` (though "
     "`anstream` is already in the Cargo.lock, it's not being used in the code). (Missed earlier: still hardcoded.)")
C = ("The test `test_dh_tool_valid_group` and others depend on the environment having `cargo` installed and available in the path, "
     "which is standard for integration tests but worth noting. (Checked: Tests still depend on `cargo` being in the path.)")


def test_a_rephrased_concern_is_recognised():
    same = ReviewWorker._same_concern
    assert same(A, B) and same(B, A) and not same(A, C) and not same(B, C)
    assert not same("Missing test.", "Missing test for add.")          # too short to tell


def _analyze(build, mr, **overrides):
    _, _, forge, cfg, _ = build([], **overrides)
    source = FollowUpSource(cfg, forge, None)
    m = forge.get_merge_request(1, mr["iid"])
    return source, m, source.analyze(m, forge.list_mr_discussions(m))


def _review(gitlab, mr, n):
    bot = {**gitlab.alice, "id": 8, "username": "review-bot"}
    mr["notes"].append(gitlab.note(bot, f"### 🤖 Automated review {n}\n"
                                        f"<!-- gitlab-agent-review sha={'a' * 39}{n} verdict=concerns -->"))
    return mr["notes"][-1]


def test_automated_review_rounds_are_limited_but_people_are_heard(build, gitlab, tmp_path):
    mr = agent_mr(gitlab, tmp_path, pipeline="success", jobs=[])
    for n in range(2):
        last = _review(gitlab, mr, n)
    mr["notes"].append(gitlab.note(gitlab.user, "done " + followup_marker(action="pushed", upto=last["id"])))
    _review(gitlab, mr, 3)
    assert _analyze(build, mr)[2][0]                    # third round: still answered
    source, m, (fu, why) = _analyze(build, mr, followup__max_automated_review_rounds=2)
    assert fu is None and "for a person" in why
    source.find_work(set(), 1)
    source.find_work(set(), 1)
    assert sum("Left for a person" in x["body"] for x in mr["notes"]) == 1       # said once
    mr["notes"].append(gitlab.note(gitlab.alice, "Please rename add()."))
    fu, _ = source.analyze(m, source.forge.list_mr_discussions(m))
    assert [c.author_username for c in fu.comments] == ["alice"]
