"""Faults seen while shepherding the agents through AES, GCM and ML-DSA (1 and 2 January 2027)."""

from __future__ import annotations

import json
import logging
import threading

import pytest

from gitlab_agent import best_state
from gitlab_agent.agent import build_files
from gitlab_agent.agent.rewrites import RewriteWatch
from gitlab_agent.agent.tools import ToolError
from gitlab_agent.agent.tools.builtin import edit_file

from .fakes import git
from .test_acceptance import ISSUE, LOOK, RIGHT, checks, verdicts
from .test_crypto_run_faults import CRATE, add, context, repo
from .test_manager import ISSUE_A, STATUS, _own, manager, tool_results
from .test_progress import retry, task_text
from .test_references import book, commit, digits, grouped
from .test_robustness import tasking_verify
from .test_spending import client, headers  # noqa: F401  (client is a fixture)
from .test_stacking import finish, write

DONE = [("finish", {"summary": "Done.", "commit_message": "feat: x"})]
CHECK = [("run_checks", {})]


def sh(command):
    return [("run_command", {"command": command})]


def steers(llm) -> list[str]:
    """What the loop itself told the model in the last session."""
    return [str(m["content"]) for m in llm.requests[-1]["messages"][2:] if m["role"] == "user"]


def seen(llm) -> str:
    return "\n".join(str(m.get("content")) for m in llm.requests[-1]["messages"])


# ------------------------------------------------------------------------------------ the acceptance check
def test_the_check_cannot_change_committed_files(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_, llm = build([write("greet.py", RIGHT), finish("Added"), sh("echo broken > greet.py; rm README.md"), LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    told = llm.tool_results()
    assert "changed committed files: `README.md`, `greet.py`" in told[0] and "Hello" in told[1] and "broken" not in told[1]


def test_evidence_from_the_checks_own_file_ends_as_not_met_instead_of_using_up_the_session(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    claim = [("submit_acceptance", {"results": [{"criterion": 1, "verdict": "met", "evidence": "test_mine.py covers it and passes"},
                                                {"criterion": 2, "verdict": "met", "evidence": "read the docstring"}]})]
    service, *_, llm = build([write("greet.py", RIGHT), finish("Added"), sh("echo 'def test(): pass' > test_mine.py"), claim, claim, claim,
                              write("test_greet.py", "def test_a():\n    assert True\n"), finish("Tested"), LOOK, verdicts("met", "met")])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert len(checks(llm)) == 2
    assert any("Add a committed test for it" in str(m["content"]) for r in llm.requests for m in r["messages"])


def test_an_incomplete_verdict_is_shown_how_to_write_it(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting", ISSUE)
    service, *_, llm = build([write("greet.py", RIGHT), finish("Added"), LOOK, verdicts("met"), verdicts("met", "met")])
    service.run_once()
    assert '{"criterion": 2, "evidence"' in llm.tool_results()[1]


# ------------------------------------------------------------------------------------ finishing
def test_a_finish_with_nothing_changed_uses_up_no_attempt(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "test -f good.txt")
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    service, *_, llm = build([write("a.txt", "a"), DONE, DONE, DONE, DONE, write("b.txt", "b"), DONE, write("good.txt", "x"), DONE],
                             tasking__max_verify_attempts=2)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert seen(llm).count("nothing was changed since the last time this was refused") == 3


def test_repeating_finish_still_ends_the_run(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "false")
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    service, *_, llm = build([write("a.txt", "a"), *[DONE] * 20])
    (o,) = service.run_once()
    assert o.status == "failed" and len(llm.requests) < 12


# ------------------------------------------------------------------------------------ checks that come too late
def test_many_writes_without_a_check_are_noticed(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "true")
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    service, *_, llm = build([*[write("a.py", f"x = {n}\n") for n in range(6)], CHECK, *[write("a.py", f"y = {n}\n") for n in range(5)], DONE])
    service.run_once()
    (note,) = [t for t in steers(llm) if "since anything was last built or tested" in t]
    assert "6 times" in note and "wrote `a.py` whole 6 times" in note


def test_a_long_text_without_a_tool_call_is_stopped(build, gitlab):
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    text = "".join(f"Step {i}: think about {i * 7919}, then about {i * 104729}.\n" for i in range(1500))
    service, *_, llm = build([text, write("a.py", "x = 1\n"), DONE])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    sent = str(llm.requests[1]["messages"])
    assert "had no tool call yet" in sent and len(sent) < len(text)
    assert llm.hung_up >= 1


# ------------------------------------------------------------------------------------ the best state
def test_the_best_state_is_kept_and_found_again(tmp_path):
    repo(tmp_path, {"a.txt": "one\n"})
    add(tmp_path, {"a.txt": "two\n", "new.txt": "n\n"})
    good = best_state.record(tmp_path, (15, 0, 0))
    add(tmp_path, {"a.txt": "three\n"})
    assert [best_state.record(tmp_path, (0, 0, 1)).worse for _ in range(3)] == [1, 2, 3]
    assert best_state.load(tmp_path).commit == good.commit
    assert git("show", f"{good.commit}:new.txt", cwd=tmp_path).strip() == "n" and git("diff", "--cached", "--name-only", cwd=tmp_path) == ""
    assert best_state.record(tmp_path, (16, 0, 0)).worse == 0


def test_counts_come_from_the_usual_test_runners():
    cargo = "test result: ok. 12 passed; 0 failed; 0 ignored\ntest result: FAILED. 3 passed; 2 failed; 0 ignored"
    assert best_state.count([(0, ""), (101, cargo)]) == (15, 2, 1)
    assert best_state.count([(1, "=== 1 failed, 4 passed in 0.1s ===")]) == (4, 1, 1)


SCORE = "cat score.txt; grep -q ' 0 failed' score.txt"


def test_work_that_got_worse_can_be_taken_back_now_and_in_the_next_attempt(build, gitlab, tmp_path):
    tasking_verify(tmp_path, SCORE)
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    bad = [s for n in range(4) for s in (write("score.txt", f"1 passed, {5 + n} failed\n"), CHECK)]
    service, *_, llm = build([write("score.txt", "9 passed, 0 failed\n"), write("code.py", "right = 1\n"), CHECK, write("code.py", "wrong = 1\n"),
                              *bad], runner__max_iterations=13, runner__handoff_on_exhaustion=False)
    (o,) = service.run_once()
    assert o.status == "failed"
    assert any("9 tests passed, all checks passed" in t and "git checkout" in t for t in steers(llm))

    o, llm, _ = retry(build, gitlab, [sh("git checkout refs/agent/best -- code.py score.txt; cat code.py"), DONE])
    assert "An earlier state of this work was better" in task_text(llm) and "9 tests passed" in task_text(llm)
    assert "right = 1" in llm.tool_results()[0]
    assert o.status == "mr_opened", o.detail


# ------------------------------------------------------------------------------------ edits
TWINS = "fn shift(s: u8) {\n    a();\n    b();\n}\n\nfn inv_shift(s: u8) {\n    a();\n    b();\n}\n"


def test_a_text_that_occurs_twice_is_told_apart(tmp_path):
    (tmp_path / "a.rs").write_text(TWINS)
    with pytest.raises(ToolError) as e:
        edit_file(context(tmp_path), "a.rs", "    b();\n", "    c();\n")
    text = str(e.value)
    assert "line 3, below `fn shift(s: u8) {`" in text and "line 8, below `fn inv_shift(s: u8) {`" in text
    assert (tmp_path / "a.rs").read_text() == TWINS


def test_refused_edits_are_mentioned_once_with_the_way_back(build, gitlab):
    gitlab.add_issue(1, 1, "Greet", "Add it.")
    bad = [("edit_file", {"path": "README.md", "old_string": "no such line anywhere", "new_string": "x"})]
    other = [("read_file", {"path": "missing.py"})]
    service, *_, llm = build([write("README.md", "gone\n"), write("README.md", "gone\n"), *[[(n, {**a, "new_string": str(i)}) for n, a in bad] for i in range(3)], other, other, DONE])
    service.run_once()
    (note,) = [t for t in steers(llm) if "in a row were refused" in t]
    assert "`git checkout HEAD -- README.md` brings it back" in note and "-" in note


def test_the_second_long_edit_of_a_file_is_stopped_sooner(tmp_path):
    text = "".join(f"let value_number_{i} = compute({i});\n" for i in range(60))
    repo(tmp_path, {"a.rs": text, "b.rs": "x\n"})
    call = json.dumps({"path": "a.rs", "old_string": "x", "new_string": text})[:-2]
    assert 2000 < len(call) < 6000
    assert not RewriteWatch(tmp_path, 6000)("edit_file", call)
    assert RewriteWatch(tmp_path, 6000, {"a.rs"})("edit_file", call)
    assert not RewriteWatch(tmp_path, 6000, {"b.rs"})("edit_file", call)
    assert not RewriteWatch(tmp_path, 0, {"a.rs"})("edit_file", call)


def test_a_lost_mod_line_is_named_with_its_file(tmp_path):
    repo(tmp_path, {**CRATE, "src/error.rs": "pub mod kinds;\n", "src/error/kinds.rs": "\n"})
    add(tmp_path, {"src/error.rs": "// rewritten\n"})
    text = build_files.problem(tmp_path)
    assert "`src/error.rs` lost `pub mod kinds;`" in text and "src/lib.rs" not in text


# ------------------------------------------------------------------------------------ published values
TABLE = digits("table", 24 * 16)
WORDS = [TABLE[i:i + 16] for i in range(0, len(TABLE), 16)]


def array(words):
    return "const RC: [u64; 24] = [" + ", ".join("0x" + w.lower() for w in words) + "];\n"


def test_a_value_goes_in_as_an_array(tmp_path):
    b = book(tmp_path, "The constants:\n" + "\n".join(grouped(TABLE)))
    problem, args = b.prepare("write_file", {"path": "k.rs", "content": "const RC: [u64; 24] = [{{ref:issue-1|u64}}];\n"})
    assert problem is None
    assert "".join(args["content"].split()) == "".join(array(WORDS).split())
    problem, _ = b.prepare("write_file", {"path": "k.rs", "content": "{{ref:nope|u64}}"})
    assert "unknown reference nope" in problem
    odd = book(tmp_path, "v = " + digits("odd", 165))
    assert "doesn't divide evenly" in odd.prepare("write_file", {"path": "k.rs", "content": "{{ref:issue-1|u32}}"})[0]


def test_a_wrong_copy_is_answered_with_the_value_that_is_there(tmp_path):
    b = book(tmp_path, "The constants:\n" + "\n".join(grouped(TABLE)))
    wrong = ["0123456789ABCDEF", *WORDS[1:]]
    problem, _ = b.prepare("write_file", {"path": "k.rs", "content": array(wrong)})
    assert "You have this value" in problem and "{{ref:issue-1|u64}}" in problem and "of 384 digits are wrong" in problem
    assert b.mistyped == {"RC": "{{ref:issue-1|u64}}"}


def test_nobody_is_asked_for_a_value_that_was_only_copied_wrong(build, gitlab):
    gitlab.add_issue(1, 1, "Table", "The constants:\n" + "\n".join(grouped(TABLE)))
    tries = [write("k.rs", array([digits(f"w{i}", 16), *WORDS[1:]])) for i in range(4)]
    service, *_ = build(tries + ["note"] * 2)
    (o,) = service.run_once()
    assert o.status == "failed" and "the issue already has" in o.detail


def test_a_mistyped_short_value_is_pointed_out(tmp_path):
    key = digits("key", 64)
    b = book(tmp_path, f"Key = {key}")
    typed = key[:40] + ("0" if key[40] != "0" else "1") + key[41:]
    as_bytes = ", ".join("0x" + typed[i:i + 2] for i in range(0, 64, 2))
    note = b.short_near_misses({"content": f"let key = [{as_bytes}];"})
    assert "(32 bytes) differs in 1 digit(s)" in note and "first at byte 21" in note
    assert b.short_near_misses({"content": f"let key = [{as_bytes}];"}) == ""        # said once
    assert b.short_near_misses({"content": f"{key} {digits('other', 64)}"}) == ""


GCM_TASK = "Implement AES-GCM (NIST SP 800-38D) with every case of tests/vectors/gcm.txt."
GCM_CODE = "// GHASH for GCM\npub fn ghash_gcm() {\n" + "    step();\n" * 10 + "}\n"


def test_code_for_an_algorithm_nobody_defined_is_held_once(tmp_path):
    b = book(tmp_path, GCM_TASK)
    commit_files(tmp_path, {"goal.md": "AES-GCM " * 9 + "\n" + "x = y\n" * 9, "src/error.rs": "// a bad GCM tag\n" + "let a = 1;\n" * 9})
    assert "Nothing here defines GCM (NIST SP 800-38D)" in b.task_section(GCM_TASK)
    args = {"path": "src/aes/gcm.rs", "content": GCM_CODE}
    problem, _ = b.prepare("write_file", args)
    assert "request_reference" in problem and "SP 800-38D" in problem
    assert b.prepare("write_file", args)[0] is None                       # it says it has it: then it goes through


def commit_files(path, files):
    add(path, files)
    commit(path)


@pytest.mark.parametrize("where", ["issue", "repository"])
def test_no_hold_when_the_definition_is_there(tmp_path, where):
    text = "GCM works like this:\nH = E_K(0^128)\nX_i = (X_{i-1} xor A_i) * H\nT = X_n xor E_K(J0)\nJ0 = IV || 0^31 || 1\nC = P xor E_K(inc(J0))\n"
    sources = [GCM_TASK, text] if where == "issue" else [GCM_TASK]
    b = book(tmp_path, *sources)
    commit_files(tmp_path, {"docs/gcm.md" if where == "repository" else "notes.md": text if where == "repository" else "nothing"})
    assert "Nothing here defines" not in b.task_section(GCM_TASK)
    assert b.prepare("write_file", {"path": "src/gcm.rs", "content": GCM_CODE})[0] is None


def test_a_standard_that_only_uses_an_algorithm_does_not_define_it(tmp_path):
    uses = "SHAKE256 is used here:\n" + "".join(f"c{i} = SHAKE256(x{i} || y, 64)\n" for i in range(9))
    b = book(tmp_path, "Implement SHAKE256.")
    commit_files(tmp_path, {"docs/fips204.md": uses})
    assert "FIPS 202" in b.task_section("Implement SHAKE256.")
    commit_files(tmp_path, {"docs/keccak.md": uses + "Keccak-f has 24 rounds, in each: theta: C[x] = A[x,0] ^ A[x,1]\n"})
    assert "FIPS 202" not in book(tmp_path, "Implement SHAKE256.").task_section("Implement SHAKE256.")


def test_ordinary_work_is_not_held(tmp_path):
    b = book(tmp_path, "Add a greeting with a macro.")
    commit_files(tmp_path, {"a": "b"})
    assert b.task_section("Add a greeting with a macro.") == ""
    assert b.prepare("write_file", {"path": "src/gcm.rs", "content": GCM_CODE})[0] is None


# ------------------------------------------------------------------------------------ the manager
def test_a_status_that_leaves_the_project_standing_still_is_sent_back(build, gitlab, tmp_path):
    _own(gitlab, 8, "Redundant fix", labels=["agent::needs-info"])
    service, *_, llm = manager(build, [[("submit_status", STATUS)], [("create_issue", ISSUE_A)], [("submit_status", STATUS)]], tmp_path)
    (o,) = service.run_once()
    assert len(o.created) == 1
    assert "the project would stand still" in tool_results(llm.requests[1])[0]


@pytest.mark.parametrize("label, questions", [("", []), ("agent::needs-info", ["Which cipher first?"])])
def test_a_status_goes_through_when_someone_works_or_a_person_is_asked(build, gitlab, tmp_path, label, questions):
    _own(gitlab, 8, "Some work", labels=[label] if label else [])
    status = {**STATUS, "questions": questions}
    service, *_, llm = manager(build, [[("submit_status", status)], [("submit_status", status)]], tmp_path)
    (o,) = service.run_once()
    assert o.status == "planned" and len(llm.requests) == (2 if questions else 1)


@pytest.mark.parametrize("person", [True, False])
def test_an_issue_waiting_for_an_answer_can_be_closed_once_a_person_answered(build, gitlab, tmp_path, person):
    _own(gitlab, 8, "Redundant fix", labels=["agent::needs-info"])
    _own(gitlab, 9, "Other work")
    gitlab.notes[(1, 8)] = [{"id": 1, "body": "Nothing to fix here." if person else "🤖 I need more detail.", "system": False,
                             "author": {"username": "alice"}, "created_at": "2027-01-01T00:00:00Z"}]
    service, *_, llm = manager(build, [[("close_issue", {"iid": 8, "reason": "A person said there is nothing to fix."})],
                                       [("submit_status", STATUS)]], tmp_path)
    service.run_once()
    assert gitlab.issues[(1, 8)]["state"] == ("closed" if person else "opened")


# ------------------------------------------------------------------------------------ budget and comments while busy
def test_the_budget_is_looked_at_while_a_task_runs(build, gitlab):
    service, *_ = build([])
    asked = []
    service._has_budget = lambda: asked.append(1) or True
    gate = threading.Event()
    service._active["x"] = service._executor.submit(gate.wait, 5)
    service.poll_once()
    gate.set()
    assert asked == [1]


def test_a_reset_is_logged(client, caplog):  # noqa: F811
    chat, tracker, llm, _ = client(["a"])
    tracker.status.limit, tracker.status.spend = 5.0, 4.0
    llm.extra_headers = headers(0.0, 5)
    with caplog.at_level(logging.INFO):
        chat.chat([{"role": "user", "content": "hi"}])
    assert "Budget reset: $5.00 of $5.00 left" in caplog.text


def test_a_comment_written_during_the_run_reaches_the_model(build, gitlab, monkeypatch):
    from gitlab_agent.agent import loop
    monkeypatch.setattr(loop, "INBOX_SECONDS", 0)
    gitlab.add_issue(1, 1, "Greet", "Add it.")

    def comment(body, when):
        def step(req):
            gitlab.notes.setdefault((1, 1), []).append({"id": len(body), "body": body, "system": False, "author": {"username": "alice"},
                                                        "created_at": when})
            return write("a.py", f"x = '{when}'\n")
        return step
    service, *_, llm = build([comment("Use orange, please.", "2027-01-01T10:00:00Z"), comment("🤖 automatic", "2027-01-01T10:01:00Z"), DONE])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    (note,) = [t for t in steers(llm) if "New on the issue since you started" in t]
    assert "@alice wrote:\nUse orange, please." in note


def test_scripts_keep_their_linux_line_endings():
    from pathlib import Path
    assert "*.sh text eol=lf" in (Path(__file__).resolve().parents[1] / ".gitattributes").read_text()
