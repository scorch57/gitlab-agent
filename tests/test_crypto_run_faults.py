"""Faults seen while the agents built a cryptography library (1 January 2027)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from gitlab_agent.agent import build_files, references, sections
from gitlab_agent.agent.loop import commands_not_in
from gitlab_agent.agent.references import clean_document
from gitlab_agent.agent.tools import ToolError
from gitlab_agent.agent.tools.base import ToolContext
from gitlab_agent.agent.tools.builtin import CHECK_BUILT, CONFIRM_REWRITES, make_run_checks, write_file
from gitlab_agent.agent.tools.loader import _argument_list
from gitlab_agent.checklist import _find, parse
from gitlab_agent.forge.base import Issue
from gitlab_agent.manager.goals import depends_on, without_footer

from .fakes import git
from .test_grouping import bare
from .test_manager import ISSUE_A, STATUS, manager, tool_results
from .test_planning import PLAN
from .test_references import PRIME, book, commit, write
from .test_review import gl, open_mr, reviewer  # noqa: F401  (gl is a fixture)
from .test_review_complete import CALC, comment, submit
from .test_robustness import tasking_verify
from .test_stacking import BIG, BRANCH, COMMITS, ON, PARTS, finish, split_says, task_of, write as write_step

SCRIPT = Path(__file__).resolve().parents[1] / "tasking/global/scripts/run-tests.sh"
DONE = [("finish", {"summary": "Done.", "commit_message": "feat: x"})]


def context(path, **state):
    return ToolContext(workspace=path, issue=None, env={"PATH": "/usr/bin:/bin"}, command_timeout=30, max_output_chars=20_000, state=state)


def repo(path, files: dict[str, str]):
    git("init", "-q", ".", cwd=path)
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)
    commit(path)
    git("update-ref", "refs/remotes/origin/main", "HEAD", cwd=path)
    return path


def add(path, files: dict[str, str]):
    for name, text in files.items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)


# ------------------------------------------------------------------------------------ files outside the build
CRATE = {"Cargo.toml": "[package]\nname = 'x'\n", "src/lib.rs": "pub mod error;\n", "src/error.rs": "\n"}


def test_new_rust_files_without_a_mod_line_are_found(tmp_path):
    repo(tmp_path, CRATE)
    add(tmp_path, {"src/hash/mod.rs": "pub mod sha1;\n", "src/hash/sha1.rs": "nonsense", "tests/hash.rs": "mod common;\n",
                   "tests/common/mod.rs": "\n", "src/bin/tool.rs": "\n"})
    assert build_files.not_built(tmp_path) == ["src/hash/mod.rs", "src/hash/sha1.rs"]
    commit(tmp_path)                                     # also when they're in this branch's own commits
    assert build_files.not_built(tmp_path) == ["src/hash/mod.rs", "src/hash/sha1.rs"]
    add(tmp_path, {"src/lib.rs": "pub mod error;\n// pub mod nothing;\n#[cfg(test)]\nmod inner { }\npub mod hash;\n"})
    assert build_files.not_built(tmp_path) == []


@pytest.mark.parametrize("parent, files", [
    ("#[path = \"odd/name.rs\"]\nmod x;\n", {"src/odd/name.rs": ""}),
    ("include!(\"table.rs\");\n", {"src/table.rs": ""}),
    ("mod a { pub mod b; }\n", {"src/a/b.rs": ""}),
    ("mod a;\n", {"src/a.rs": "mod b;\n", "src/a/b.rs": ""}),
    ("mod r#type;\n", {"src/type.rs": ""}),
])
def test_other_ways_into_the_build_count(tmp_path, parent, files):
    repo(tmp_path, CRATE)
    add(tmp_path, {"src/lib.rs": parent, **files})
    assert build_files.not_built(tmp_path) == []


def test_files_that_were_there_before_are_not_reported(tmp_path):
    repo(tmp_path, {**CRATE, "src/old.rs": "", "fixtures/demo.rs": ""})
    assert build_files.problem(tmp_path) == ""


def test_checks_do_not_pass_while_a_new_file_is_outside_the_build(tmp_path):
    repo(tmp_path, CRATE)
    add(tmp_path, {"src/hash.rs": "nonsense"})
    ctx = context(tmp_path, **{CHECK_BUILT: True})
    out = make_run_checks(["true"]).handler(ctx)
    assert out.startswith("Not done") and "`src/hash.rs`" in out and "All checks pass" not in out
    add(tmp_path, {"src/lib.rs": "mod error;\nmod hash;\n"})
    assert make_run_checks(["true"]).handler(ctx).startswith("All checks pass")


def test_finish_is_refused_until_the_file_is_compiled(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "true")
    gitlab.add_issue(1, 1, "Hash", "Add a hash.")
    files = [("write_file", {"path": p, "content": c}) for p, c in {**CRATE, "src/hash.rs": "// hash\n"}.items()]
    service, *_, llm = build([files, DONE, [("write_file", {"path": "src/lib.rs", "content": "pub mod error;\npub mod hash;\n"})], DONE])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "`src/hash.rs`" in str(llm.requests[2]["messages"]) and len(llm.requests) == 4


# ------------------------------------------------------------------------------------ saved work of a split issue
def test_work_saved_after_finished_parts_survives_a_second_failure(build, gitlab, tmp_path):
    """Attempt 2 finished part 1 before; its own save must start after that part, or attempt 3 throws everything away."""
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    limits = {"runner__max_iterations": 2, **COMMITS, **ON}
    service, *_, llm = build([[("submit_parts", PARTS)], write_step("greet.py", "def greet(n):\n    return n\n"), finish("Add greet()"),
                              write_step("farewell.py", "one = 1\n")], **limits)
    llm.decide = split_says(0.9)
    service.run_once()

    for text in ("one = 1\ntwo = 2\n", "one = 1\ntwo = 2\nthree = 3\n"):
        gitlab.issues[(1, 1)]["labels"] = []
        service, *_, llm = build([write_step("farewell.py", text)], **limits)
        llm.decide = split_says(0.0)
        (o,) = service.run_once()
        assert o.status == "failed"
        assert "Unfinished work from the previous attempt" in task_of(llm.requests[0])
        assert "no longer apply" not in task_of(llm.requests[0])
        wip = git("log", "-1", "--format=%B", "agent/wip/issue-1", cwd=bare(gitlab))
        assert f"Progress-Base: {git('rev-parse', BRANCH, cwd=bare(gitlab)).strip()}" in wip

    gitlab.issues[(1, 1)]["labels"] = []
    service, *_, llm = build([finish("Add farewell()")], **COMMITS, **ON)
    llm.decide = split_says(0.0)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "three" in git("show", f"{BRANCH}:farewell.py", cwd=bare(gitlab))


def test_a_save_that_still_has_finished_parts_in_it_is_restored_too(build, gitlab):
    """Saves written before the fix start at the fork point."""
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)], write_step("greet.py", "x = 1\n"), finish("Add greet()"),
                              write_step("farewell.py", "one = 1\n")], runner__max_iterations=2, **COMMITS, **ON)
    llm.decide = split_says(0.9)
    service.run_once()
    at = bare(gitlab)
    tree, tip = git("rev-parse", "agent/wip/issue-1^{tree}", cwd=at).strip(), git("rev-parse", BRANCH, cwd=at).strip()
    fork = git("rev-parse", "main", cwd=at).strip()
    old = git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit-tree", tree, "-p", tip, "-m",
              f"WIP\n\nProgress-Base: {fork}", cwd=at).strip()
    git("update-ref", "refs/heads/agent/wip/issue-1", old, cwd=at)
    gitlab.issues[(1, 1)]["labels"] = []
    service, *_, llm = build([finish("Add farewell()")], **COMMITS, **ON)
    llm.decide = split_says(0.0)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "no longer apply" not in task_of(llm.requests[0])
    assert "one" in git("show", f"{BRANCH}:farewell.py", cwd=at)


def test_a_resumed_branch_takes_over_what_was_merged_meanwhile(build, gitlab, tmp_path):
    from .test_review import push_branch
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([[("submit_parts", PARTS)], write_step("greet.py", "x = 1\n"), finish("Add greet()"),
                              write_step("farewell.py", "one = 1\n")], runner__max_iterations=2, **COMMITS, **ON)
    llm.decide = split_says(0.9)
    service.run_once()
    push_branch(gitlab, "main", {"error.py": "class E(Exception): ...\n"}, tmp_path)
    gitlab.issues[(1, 1)]["labels"] = []
    service, *_, llm = build([[("read_file", {"path": "error.py"})], finish("Add farewell()")], **COMMITS, **ON)
    llm.decide = split_says(0.0)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "class E" in str(llm.requests[1]["messages"][-1])
    assert "one" in git("show", f"{BRANCH}:farewell.py", cwd=bare(gitlab))
    assert "error.py" not in gitlab.mrs[0]["description"]           # main's change isn't this request's


# ------------------------------------------------------------------------------------ the text of a standard
STANDARD = clean_document("""RFC 6234   Hashes   May 2011

Table of Contents

   1. Overview ........................................................3
   5. Functions .......................................................9
   6.1. Padding .......................................................10

1.  Overview

   Nothing much.

5.  Functions

   CH( x, y, z) = (x AND y) XOR ( (NOT x) AND z)

6.  Computing

   6 steps follow.

6.1.  Padding

   Append a one bit.

7.  Security

   None.
""")


@pytest.mark.parametrize("text, found", [
    ("as in RFC 6234, sections 5 and 6.1", {"6234": ["5", "6.1"]}),
    ("see section 2 of RFC 2104.", {"2104": ["2"]}),
    ("RFC 9999 Sections 3 to 5", {"9999": ["3", "4", "5"]}),
    ("RFC 6234 and 64 rounds", {}),
])
def test_named_sections(text, found):
    assert sections.named(text) == found


def test_section_text_without_the_table_of_contents():
    assert "XOR" in sections.section(STANDARD, "5") and "one bit" not in sections.section(STANDARD, "5")
    assert "6 steps" in sections.section(STANDARD, "6") and "one bit" in sections.section(STANDARD, "6")
    text, missing = sections.excerpt(STANDARD, ["5", "9"], 5000)
    assert missing == ["9"] and "None." not in text


def test_the_task_has_the_sections_it_names_and_the_others_can_be_read(build, gitlab, monkeypatch):
    monkeypatch.setattr(references, "fetch_text", lambda url, cfg: STANDARD)
    gitlab.add_issue(1, 1, "SHA-256", "Implement the hash as in RFC 6234, section 5.")
    service, *_, llm = build([[("fetch_reference", {"url": "https://www.rfc-editor.org/rfc/rfc6234.txt", "section": "6.1"})], DONE])
    service.run_once()
    task = llm.requests[0]["messages"][1]["content"]
    assert "(NOT x) AND z" in task and "Append a one bit" not in task and "You have seen only" in task
    assert "Append a one bit" in llm.requests[1]["messages"][-1]["content"]


def test_a_standard_without_sections_shows_its_contents(build, gitlab, monkeypatch):
    monkeypatch.setattr(references, "fetch_text", lambda url, cfg: STANDARD)
    gitlab.add_issue(1, 1, "SHA-256", "Implement SHA-256 as per FIPS 180-4.")
    service, *_, llm = build([DONE])
    service.run_once()
    task = llm.requests[0]["messages"][1]["content"]
    assert "rfc6234.txt" in task and "- 6.1: Padding" in task


# ------------------------------------------------------------------------------------ questions about what is in the repository
def test_people_are_not_asked_for_what_the_last_commit_has(tmp_path):
    b = book(tmp_path, "task")
    add(tmp_path, {"src/sha512.rs": f'const K512: &str = "{PRIME}";\n'})
    commit(tmp_path)
    (tmp_path / "src/sha512.rs").write_text("// rewritten\n")         # the working copy lost it
    for asked in ("k512", "K384 or `K512`", f"the value starting {PRIME[:16]}"):
        b._asked_repo.clear()
        assert "`src/sha512.rs`" in b.have_already(asked), asked
        assert b.have_already(asked) == "", "asking again is allowed"
    assert b.have_already("Which port should the server use?") == ""


# ------------------------------------------------------------------------------------ rewriting finished files
def test_replacing_most_of_a_committed_file_is_questioned_once(tmp_path):
    old = "".join(f"let value_{i} = {i};\n" for i in range(60))
    repo(tmp_path, {"a.rs": old, "short.rs": "fn a() {}\n"})
    ctx = context(tmp_path, **{CONFIRM_REWRITES: True})
    write_file(ctx, "a.rs", old + "more();\n")
    write_file(ctx, "short.rs", "fn other() {}\n")
    with pytest.raises(ToolError, match="Not written yet.*60 of its 60"):
        write_file(ctx, "a.rs", "fn nothing() {}\n")
    assert "value_1" in (tmp_path / "a.rs").read_text()
    write_file(ctx, "a.rs", "fn nothing() {}\n")
    assert (tmp_path / "a.rs").read_text() == "fn nothing() {}\n"


def test_switching_between_two_versions_ends_the_round(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "X", "Do x.")
    a, b = ([("write_file", {"path": "x.py", "content": c})] for c in ("x = 1\n", "x = 2\n"))
    service, *_, llm = build([a, b] * 12, runner__max_iterations=24)
    (o,) = service.run_once()
    assert o.status == "failed" and "earlier version of itself 6 times" in o.detail
    assert "going round in" in str(llm.requests[-1]["messages"])


# ------------------------------------------------------------------------------------ stuck, but the work is fine
CRITERIA = "Do it.\n\n- [ ] x.py exists\n"
STUCK_RUN = [[("write_file", {"path": "x.py", "content": "x = 1\n"})]] + [[("read_file", {"path": "x.py"})]] * 8


def test_stuck_work_that_passes_the_checks_goes_to_the_acceptance_check(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "test -f x.py")
    gitlab.add_issue(1, 1, "X", CRITERIA)
    checked = []

    def verdict(req):
        if "submit_acceptance" not in str(req.get("tools")):
            return "x.py is written."                         # the hand-off note
        if len(req["messages"]) == 2:
            return [("run_command", {"command": "ls x.py"})]
        checked.append(req)
        return [("submit_acceptance", {"results": [{"criterion": 1, "verdict": "met", "evidence": "`ls x.py` lists it"}]})]

    service, *_ = build(STUCK_RUN[:7] + [verdict] * 12)
    (o,) = service.run_once()
    assert o.status == "mr_opened" and checked, o.detail
    assert "stopped before it reported the work as finished" in gitlab.mrs[0]["description"]


def test_stuck_work_without_criteria_or_passing_checks_still_fails(build, gitlab, tmp_path):
    tasking_verify(tmp_path, "false")
    gitlab.add_issue(1, 1, "X", CRITERIA)
    service, *_ = build(STUCK_RUN)
    (o,) = service.run_once()
    assert o.status == "failed" and gitlab.mrs == []


# ------------------------------------------------------------------------------------ planning
def note(body, system=False):
    return SimpleNamespace(body=body, system=system)


def test_commands_from_the_last_comment_are_carried_past_the_plan():
    notes = [note("Run `git restore old`"), note("First `git checkout HEAD -- src/hash`, then:\n```bash\ncargo test --test sha\n```"),
             note("🤖 picked up"), note("assigned", True)]
    assert commands_not_in("1. Write code", notes) == ["cargo test --test sha", "git checkout HEAD -- src/hash"]
    assert commands_not_in("run git checkout HEAD  -- src/hash and cargo test --test sha", notes) == []


def test_restored_work_is_not_planned_again(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "X", "Do x.")
    service, *_ = build([[("submit_plan", {"plan": PLAN})], write_step("x.py", "x = 1\n")], planning__model="planner", runner__max_iterations=1)
    service.run_once()
    gitlab.issues[(1, 1)]["labels"] = []
    service, *_, llm = build([DONE], planning__model="planner")
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "planner" not in [r["model"] for r in llm.requests]


# ------------------------------------------------------------------------------------ the reviewer's claims
def claims(*verdicts):
    return [("submit_verdicts", {"verdicts": [{"claim": i, "reason": f"reason {i}", "verdict": v,
                                               **({"input": "2, 1", "actual": "1", "expected": "3"} if v == "shown" else {})}
                                              for i, v in enumerate(verdicts, 1)]})]


def proving(build, script, **kw):
    return reviewer(build, script, review__check_claims=True, **kw)


def test_mistaken_claims_open_no_thread(build, gl, tmp_path):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    service, *_, llm = proving(build, [submit(comments=[comment(2, "add() subtracts."), comment(6, "Padding may be wrong.", severity="minor")]),
                                       claims("shown", "mistaken")])
    (o,) = service.run_once()
    assert o.status == "concerns" and len(mr["discussions"]) == 1
    body = mr["discussions"][0]["notes"][0]["body"]
    assert "add() subtracts" in body and "**Case:** 2, 1: the code gives 1" in body
    note = mr["notes"][-1]["body"]
    assert "didn't confirm 1" in note and "Padding may be wrong" in note.split("**Not confirmed:**")[1]
    assert "submit_verdicts" in str(llm.requests[1]["tools"]) and "write_file" not in str(llm.requests[1]["tools"])


@pytest.mark.parametrize("verdict, severity", [("mistaken", "minor"), ("unproven", "minor"), ("mistaken", "major")])
def test_unsettled_claims_go_to_a_person_not_to_the_developer(build, gl, tmp_path, verdict, severity):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    service, *_ = proving(build, [submit(comments=[comment(2, "The length might be split.", severity=severity)]), claims(verdict)])
    service.run_once()
    assert mr["discussions"] == [] and not mr.get("approved_by")
    assert "**Not confirmed:**" in mr["notes"][-1]["body"] and "reason 1" in mr["notes"][-1]["body"]
    assert "agent-review::needs-human" in mr["labels"]
    assert "verdict=concerns" not in mr["notes"][-1]["body"]


def test_a_failed_claim_check_hides_nothing(build, gl, tmp_path):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    service, *_ = proving(build, [submit(comments=[comment(2, "add() subtracts.")])] + ["no idea"] * 6)
    (o,) = service.run_once()
    assert o.status == "concerns" and len(mr["discussions"]) == 1


def test_shown_needs_a_complete_case(build, gl, tmp_path):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    bare_claim = [("submit_verdicts", {"verdicts": [{"claim": 1, "reason": "looks wrong", "verdict": "shown"}]})]
    service, *_, llm = proving(build, [submit(comments=[comment(2, "It is wrong.")]), bare_claim, bare_claim])
    service.run_once()
    assert "give `input`, `actual` and `expected`" in str(llm.requests[2]["messages"]) and mr["discussions"] == []


# ------------------------------------------------------------------------------------ the manager
FOOTER = ("\n\n---\n<sub>Created by 🤖 gitlab-pm (project manager) for the goal “X” · starts after #3</sub>\n"
          "<!-- gitlab-agent:pm goal=project depends=3 -->")


def an_issue(description):
    return Issue(project_id=1, project_path="g/p", iid=6, title="t", description=description, labels=[], web_url="", author_id=1, author_username="a")


def test_a_copied_footer_is_removed_and_the_last_marker_counts():
    assert without_footer("Build CBC.\n\n---\nA rule stays." + FOOTER) == "Build CBC.\n\n---\nA rule stays."
    assert depends_on(an_issue("Build CBC." + FOOTER + "\n\n---\n<!-- gitlab-agent:pm goal=project depends=3,5 -->")) == [3, 5]


def test_created_issues_have_one_footer(build, gitlab, tmp_path):
    service, *_ = manager(build, [[("create_issue", {**ISSUE_A, "description": ISSUE_A["description"] + FOOTER})], [("submit_status", STATUS)]], tmp_path)
    service.run_once()
    text = gitlab.issues[(1, 1)]["description"]
    assert text.count("gitlab-agent:pm goal") == 1 and text.count("Created by") == 1 and "depends=3" not in text


FIX = {"title": "Fix the hello() greeting", "description": "hello.py returns the wrong text according to the comments on #1. " * 3}


@pytest.mark.parametrize("verdict, created", [("mistaken", False), ("unproven", False), ("shown", True)])
def test_a_fix_issue_needs_a_case_on_the_default_branch(build, gitlab, tmp_path, verdict, created):
    service, *_, llm = manager(build, [[("create_issue", FIX)], claims(verdict), [("submit_status", STATUS)]], tmp_path)
    (o,) = service.run_once()
    assert bool(o.created) == created
    if not created:
        assert "Don't propose this fix" in tool_results(llm.requests[2])[-1]


def test_comments_from_before_the_merge_are_left_out(build, gitlab, tmp_path):
    gitlab.add_issue(1, 1, "Add hashes", "Do it.")
    gitlab.issues[(1, 1)]["state"] = "closed"
    gitlab.notes[(1, 1)] += [{**gitlab.note({"id": 5, "username": "alice"}, "The rotations are wrong"), "created_at": "2027-01-01T03:00:00Z"},
                       {**gitlab.note({"id": 5, "username": "alice"}, "Broken again"), "created_at": "2027-01-01T09:00:00Z"}]
    merged = SimpleNamespace(iid=2, source_branch="agent/1-add-hashes", description="", merged_at="2027-01-01T07:00:00Z", updated_at="")
    service, worker, *_, llm = manager(build, [[("read_issue", {"iid": 1})], [("submit_status", STATUS)]], tmp_path)
    worker.forge.list_merged_merge_requests = lambda *a, **k: [merged]
    service.run_once()
    out = tool_results(llm.requests[1])[-1]
    assert "!2 was merged for this issue" in out and "rotations" not in out and "Broken again" in out


# ------------------------------------------------------------------------------------ smaller ones
def test_an_approval_that_stands_is_not_given_again(build, gl, tmp_path):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    service, worker, *_ = reviewer(build, [submit()])
    worker.forge.mr_approved_by = lambda m: [worker.forge.whoami().id]

    def refuse(*a):
        raise RuntimeError("401 Unauthorized")
    worker.forge.approve_mr = refuse
    (o,) = service.run_once()
    assert o.status == "approved" and "agent-review::approved" in mr["labels"]


@pytest.mark.parametrize("given, args", [
    (None, []), (["--test", "x"], ["--test", "x"]), ("--test x", ["--test", "x"]), ('["--test", "x"]', ["--test", "x"]), (["a b"], ["a b"])])
def test_script_arguments(given, args):
    assert _argument_list(given) == args


@pytest.mark.parametrize("given", ['["--test', ['--test", "sha_tests'], ['["--test"']])
def test_garbled_script_arguments_are_explained(given):
    with pytest.raises(ToolError, match="JSON list"):
        _argument_list(given)


def test_checklist_items_with_the_same_words_are_taken_in_turn():
    lines = ["- [x] Run the tests", "- [ ] Write", "- [ ] Run the tests"]
    assert _find(parse(lines), "Run the tests", "item").line == 2


def test_the_test_script_says_when_nothing_ran(tmp_path):
    cargo = tmp_path / "bin" / "cargo"
    cargo.parent.mkdir()
    cargo.write_text('#!/bin/sh\necho "args: $*"\nn=0; case "$*" in *--test*) n=3;; esac\necho "running $n tests"\necho "test result: ok."\n')
    cargo.chmod(0o755)
    (tmp_path / "Cargo.toml").write_text("")

    def run(*args):
        p = subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, text=True,
                           capture_output=True, env={"PATH": f"{cargo.parent}:/usr/bin:/bin"})
        return p.returncode, p.stdout
    code, out = run("sha_tests")
    assert code == 1 and "NO TESTS RAN" in out
    code, out = run("tests/sha_tests.rs")
    assert code == 0 and "args: test --test sha_tests" in out
    assert run()[0] == 0



def test_a_claim_check_that_goes_in_circles_still_gives_its_verdicts(build, gl, tmp_path):  # noqa: F811
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    circle = [[("list_files", {"path": "."})]] * 6
    asked = []

    def verdict(req):
        asked.append([t["function"]["name"] for t in req["tools"]])
        return claims("shown")
    service, *_ = proving(build, [submit(comments=[comment(2, "add() subtracts.")])] + circle[:5] + [verdict])
    service.run_once()
    assert asked == [["submit_verdicts"]] and "**Case:**" in mr["discussions"][0]["notes"][0]["body"]


def test_a_busy_gateway_is_tried_again(build, gl, tmp_path, monkeypatch):  # noqa: F811
    from gitlab_agent.review import proof
    monkeypatch.setattr(proof, "BUSY_WAITS", (0, 0))
    mr = open_mr(gl, tmp_path, "feature/calc", {"calc.py": CALC}, title="Add calc")
    busy = (429, {"error": {"message": "all slots in use"}})
    service, *_ = proving(build, [submit(comments=[comment(2, "add() subtracts.")]), busy, busy, claims("shown")])
    service.run_once()
    assert "**Case:**" in mr["discussions"][0]["notes"][0]["body"]
