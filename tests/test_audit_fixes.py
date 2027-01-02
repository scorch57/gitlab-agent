"""Regression tests for bugs and security issues addressed from the codebase audit."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from gitlab_agent.agent.acceptance import MET, Verdict, _about_colours
from gitlab_agent.agent.claims import check_evidence
from gitlab_agent.agent.edits import _reindent, indentation_match
from gitlab_agent.agent.references import ReferenceBook, check_url
from gitlab_agent.agent.test_guard import (
    migration_problem,
    parse_permission,
    permission_section,
    protected_test_changes,
)
from gitlab_agent.agent.tools.base import ToolContext, ToolError, scrubbed_env, truncate
from gitlab_agent.agent.tools.builtin import builtin_tools
from gitlab_agent.agent.tools.loader import _argument_list, load_python_tools
from gitlab_agent.checklist import Criterion, criteria, mark_criteria, unticked
from gitlab_agent.config import Config, LoggingSection, SubmissionSection, _lookup_env
from gitlab_agent.decisions import Decider, predicate
from gitlab_agent.followup.errors import FORMAT, TEST, ErrorTracker, _test_name, split_errors
from gitlab_agent.followup.prompts import build_followup_task
from gitlab_agent.followup.source import FollowUpSource, followup_marker
from gitlab_agent.forge.base import Discussion, DiscussionNote, Issue, Job, MergeRequest, Pipeline
from gitlab_agent.git_ops import GitError, GitIdentity, GitWorkspace
from gitlab_agent.grouping import LINKED_ISSUE_RX, not_ready
from gitlab_agent.learning import screen
from gitlab_agent.llm import ToolCall
from gitlab_agent.manager.duplicates import linked_mr
from gitlab_agent.manager.goals import Goal, status_marker
from gitlab_agent.manager.worker import ManagerWorker
from gitlab_agent.model_select import _as_list
from gitlab_agent.progress import salvage
from gitlab_agent.review.diff import parse_diff
from gitlab_agent.review.worker import ReviewWorker, marker as review_marker
from gitlab_agent.skills import Skill, select_auto
from gitlab_agent.stacking import decide_split
from gitlab_agent.state import StateStore
from gitlab_agent.tasking import resolve_tasking


def _issue(**kw) -> Issue:
    defaults = dict(project_id=1, project_path="g/p", iid=1, title="T", description="D",
                    labels=[], web_url="https://gl.invalid/g/p/-/issues/1", author_id=1, author_username="alice")
    defaults.update(kw)
    return Issue(**defaults)


def _mr(**kw) -> MergeRequest:
    defaults = dict(project_id=1, project_path="g/p", iid=1, title="T", description="",
                    source_branch="agent/1", target_branch="main", sha="deadbeef1234",
                    web_url="https://gl.invalid/g/p/-/merge_requests/1",
                    labels=[], author_id=99, author_username="bot")
    defaults.update(kw)
    return MergeRequest(**defaults)


# ------------------------------------------------------------------ C1 / C2 / C4 security
def test_git_ops_rejects_dangerous_repo_config(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "config", "core.sshCommand", "touch /tmp/pwned"], cwd=repo, check=True)
    gw = GitWorkspace(repo, branch_prefix="agent/", identity=GitIdentity("Bot", "b@e"),
                      credentials=None, helper_dir=tmp_path / "helpers")
    with pytest.raises(GitError, match=r"unsafe \.git/config"):
        gw._assert_safe_git_config(repo)


def test_tasking_blocks_symlinked_repo_instruction_file(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_PROMPT")
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").symlink_to(secret)
    issue = _issue()
    ctx = resolve_tasking(tmp_path / "tasking", issue, repo, ["AGENTS.md"])
    assert not ctx.repo_instructions


def test_salvage_refuses_empty_or_outside_workspace_path(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    keep = outside / "important.txt"
    keep.write_text("do not delete")
    monkeypatch.chdir(outside)

    cfg = Config(gitlab={"url": "https://gl.invalid", "token": "t"}, llm={"base_url": "http://x", "api_key": "k", "model": "m"},
                 agent={"workspace_dir": tmp_path / "ws", "state_dir": tmp_path / "state"})
    state = StateStore(tmp_path / "state")
    state.register_workspace("bad1", kind="issue", project_id=1, iid=1, path="", base="abc", url="u", wip="w")
    state.register_workspace("bad2", kind="issue", project_id=1, iid=2, path=str(outside), base="abc", url="u", wip="w")
    forge = SimpleNamespace(git_credentials=lambda: None, whoami=lambda: SimpleNamespace(id=1, username="bot", name="Bot", email="b@e"))
    assert salvage(cfg, forge, state) == 0
    assert keep.exists()


# ------------------------------------------------------------------ edits & tools
def test_edits_blank_line_diff_and_reindent_first_line():
    content = "def f():\n    x = 1\n\n    return x\n"
    # Only blank-line whitespace differs: must not raise StopIteration
    m = indentation_match(content, "    x = 1\n  \n    return x\n", "    x = 2\n\n    return x\n")
    assert m is not None and m.result is not None and "x = 2" in m.result
    # First line in old is off, rest matches, and new[0] already has target indent: must not double-indent
    out = _reindent(["a = 1", "    b = 2"], ["    a = 1", "    b = 2"], ["    a = 1", "    b = 2", "    c = 3"])
    assert out == ["    a = 1", "    b = 2", "    c = 3"]


def test_truncate_zero_and_scrubbed_env(monkeypatch):
    assert truncate("hello world", 0) == ""
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret123")
    monkeypatch.setenv("GIT_ASKPASS", "/evil")
    monkeypatch.setenv("HTTPS_PROXY", "http://user:pass@proxy:8080")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/db")
    monkeypatch.setenv("MY_CUSTOM_GATEWAY", "sk-proj-1234567890abcdef1234")
    monkeypatch.setenv("MY_CUSTOM_CI", "glpat-abcdef1234567890")
    monkeypatch.setenv("MY_LOCALE", "sk-SK")
    env = scrubbed_env([], {})
    for k in ("AWS_SECRET_ACCESS_KEY", "GIT_ASKPASS", "HTTPS_PROXY", "DATABASE_URL",
              "MY_CUSTOM_GATEWAY", "MY_CUSTOM_CI"):
        assert k not in env
    assert env["MY_LOCALE"] == "sk-SK"


def test_builtin_tools_edge_cases(tmp_path):
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\n")
    target = tmp_path / "real.txt"
    target.write_text("keep me")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    issue = _issue()
    ctx = ToolContext(workspace=tmp_path, issue=issue, env=os.environ.copy(), command_timeout=5, max_output_chars=1000)
    tools = {t.name: t for t in builtin_tools(allow_shell=True, denied_command_patterns=[])}

    # read_file with start_line=None and end_line=0
    assert "one" in tools["read_file"].handler(ctx, path="a.txt", start_line=None, end_line=2)
    empty_slice = tools["read_file"].handler(ctx, path="a.txt", start_line=1, end_line=0)
    assert "(lines 1-0 of 3)" in empty_slice and "one" not in empty_slice
    # edit_file rejects empty old_string
    with pytest.raises(ToolError, match="empty"):
        tools["edit_file"].handler(ctx, path="a.txt", old_string="", new_string="x")
    # delete_file unlinks symlink without touching target
    tools["delete_file"].handler(ctx, path="link.txt")
    assert not link.exists() and target.exists()


def test_loader_dataclass_future_annotations_and_argument_list(tmp_path):
    mod_file = tmp_path / "my_tool.py"
    mod_file.write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "from gitlab_agent.agent.tools.base import Tool\n"
        "@dataclass\n"
        "class Box:\n"
        "    x: int\n"
        "TOOLS = [Tool('box_tool', 'test', {'type': 'object', 'properties': {}}, lambda ctx: str(Box(7).x))]\n"
    )
    loaded = load_python_tools(mod_file)
    assert [t.name for t in loaded] == ["box_tool"]
    with pytest.raises(ToolError, match="isn't a list"):
        _argument_list({"a": "b"})


# ------------------------------------------------------------------ test_guard / claims / acceptance / refs / checklist
def test_test_guard_fixes(tmp_path):
    # Python triple-quoted string containing def does not truncate test span
    old_py = 'def test_demo():\n    s = """\ndef fake():\n    pass\n"""\n    assert len(s) > 0\n'
    new_py = 'def test_demo():\n    s = """\ndef fake():\n    pass\n"""\n    assert len(s) > 100\n'
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_demo.py").write_text(new_py)
    found = protected_test_changes(tmp_path, [("M", "tests/test_demo.py")], lambda p: old_py, ["tests/**"], additive=True)
    assert [v.test for v in found] == ["test_demo"]

    # Rust #[cfg(false)] and early return bypasses caught
    rs_old = "#[test]\nfn t() {\n    assert_eq!(1, 1);\n}\n"
    assert migration_problem(rs_old, "#[cfg(false)]\n" + rs_old, []) is not None
    assert migration_problem(rs_old, "#[test]\nfn t() {\n    if true { return; }\n    assert_eq!(1, 1);\n}\n", []) is not None
    # Value mutation inside call caught
    assert migration_problem("fn t() { f(100); }", "fn t() { f(200); }", []) is not None
    # permission_section prefers => over -> in Rust/Python return arrows
    sec = permission_section(["t.py::test_a"], ["fn f() -> u32 => fn f(x: u32) -> u32"], "agent::allow-test-api-changes")
    perm = parse_permission(sec)
    assert perm is not None and perm.subs == [("fn f() -> u32", "fn f(x: u32) -> u32")]


def test_claims_blocks_git_dir(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n\trepositoryformatversion = 0\n")
    ok, why = check_evidence([{"path": ".git/config", "text": "repositoryformatversion"}], tmp_path)
    assert not ok and any(".git" in w for w in why)


def test_acceptance_colours_and_references_and_checklist(tmp_path):
    # non-colour phrases excluded from _about_colours
    v1 = Verdict(criterion=Criterion(text="Use black-box testing on red-black tree"), verdict=MET, evidence="done", number=1)
    assert not _about_colours(v1, [{"criterion": 1, "details": [{"required": "black-box", "actual": "done", "matches": True}]}])
    # grey/gray equivalence in _wrong_detail
    from gitlab_agent.agent.acceptance import _wrong_detail
    assert _wrong_detail({"required": "grey", "actual": "gray", "matches": True}) == ""
    # RFC 0000 doesn't crash; check_url rejects whitespace
    cfg_refs = Config(gitlab={"url": "https://gl.invalid", "token": "t"}, llm={"base_url": "http://x", "api_key": "k", "model": "m"}).references
    book = ReferenceBook(cfg_refs, tmp_path, ["See RFC 0000 for nothing."])
    assert book.task_section("RFC 0000") == ""
    with pytest.raises(ToolError):
        check_url("https://www.rfc-editor.org/rfc/rfc 3526.txt", ["www.rfc-editor.org"])
    # checklist: PROGRESS_HEADING under ## Acceptance criteria excluded; numbered checkbox ticked/unticked
    from gitlab_agent.checklist import PROGRESS_HEADING
    desc = f"## Acceptance criteria\n1. [ ] First item\n\n{PROGRESS_HEADING}\n- [ ] internal step\n"
    items = criteria(desc)
    assert [c.text for c in items] == ["First item"]
    ticked = mark_criteria(desc, {"First item": True})
    assert "1. [x] First item" in ticked
    assert "1. [ ] First item" in unticked(ticked)


# ------------------------------------------------------------------ config / state / skills / learning / model_select
def test_core_infra_fixes(tmp_path, monkeypatch):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n")
    monkeypatch.setenv("TEST_SECRET_FILE", str(empty))
    assert _lookup_env("TEST_SECRET") is None
    with pytest.raises(ValidationError):
        LoggingSection(level="VERBOSE")
    with pytest.raises(ValidationError):
        SubmissionSection(branch_prefix="agent/../bad/")

    store = StateStore(tmp_path / "state")
    assert store._handoff_path("g/p#1") != store._handoff_path("g/p!1")

    assert _as_list("alpha") == ["alpha"]
    assert screen("Use a no-op fallback when cache is cold", 200) is not None

    # Skill inside hidden parent directory still finds its files; select_auto reports only matched keywords
    hidden = tmp_path / ".hidden" / "my-skill"
    hidden.mkdir(parents=True)
    (hidden / "SKILL.md").write_text("---\nname: demo\ndescription: demo\n---\nbody\n")
    (hidden / "helper.py").write_text("pass\n")
    sk = Skill(name="demo", description="demo", body="body", path=hidden, keywords=["alpha", "beta"])
    assert sk.files() == ["helper.py"]
    picked = select_auto({"demo": sk}, [], "only alpha is mentioned", max_count=5)
    assert picked and picked[0][1] == "the task mentions alpha"


# ------------------------------------------------------------------ grouping / decisions / stacking
def test_grouping_decisions_stacking(tmp_path):
    assert LINKED_ISSUE_RX.search("Part of group/demo#42") is not None
    # Slight positive clock skew still within grace period
    future = (datetime.now(timezone.utc) + timedelta(seconds=30)).isoformat()
    mr = _mr(source_branch="a", sha="12345678", updated_at=future)
    cfg = Config(gitlab={"url": "https://gl.invalid", "token": "t"}, llm={"base_url": "http://x", "api_key": "k", "model": "m"})
    assert "hasn't started yet" in not_ready(cfg, mr)

    # Decider._chat treats unrecognized predicate answer as refusal
    fake_llm = SimpleNamespace(chat=lambda *a, **kw: SimpleNamespace(
        content="", model="m", usage={},
        tool_calls=[ToolCall("1", "answer_questions", {"q": {"answer": "maybe", "confidence": 0.9}}, "{}")]))
    dec = Decider(cfg, fake_llm)
    res = dec._chat("hello", [predicate("q", "is it?")])
    assert res.answers["q"].refused

    # decide_split marks transient failure uncacheable
    issue = _issue(title="Big task " + "x" * 200, description="y" * 600)
    failing_decider = SimpleNamespace(ask=lambda *a, **kw: None)
    plan = decide_split(cfg, failing_decider, fake_llm, issue)
    assert not plan.split and not plan.cacheable


# ------------------------------------------------------------------ followup / review / manager
def test_followup_fixes(tmp_path):
    # _FMT_RX doesn't swallow subsequent test failure
    log = (
        "Diff in src/lib.rs:10:\n"
        "-fn a(){}\n"
        "+fn a() {}\n"
        "test tests::boom ... FAILED\n"
    )
    items = split_errors(log)
    assert [i.kind for i in items] == [FORMAT, TEST]
    # _test_name preserves dotted params
    assert _test_name("tests/test_u.py::TestU::test_fetch[http://a.b.com]") == "test_fetch[http://a.b.com]"
    # Distinct keys for same test function name in different pytest files
    py_items = split_errors("FAILED tests/test_a.py::test_init\nFAILED tests/test_b.py::test_init\n")
    assert len(py_items) == 2 and py_items[0].key != py_items[1].key

    # Unparsed failed job log still shown alongside parsed ErrorTracker
    j1 = Job(id=1, name="fmt", stage="lint", status="failed", failure_reason="script_failure", web_url="u1")
    j2 = Job(id=2, name="custom-lint", stage="lint", status="failed", failure_reason="script_failure", web_url="u2")
    mr = _mr(iid=5)
    tracker = ErrorTracker.from_logs(["Diff in src/a.rs:1:\n-x\n+x \n"])
    task = build_followup_task(mr, None, [(j1, "Diff in src/a.rs:1:\n-x\n+x \n"), (j2, "FATAL: custom lint failed")],
                               [], [], [], [], errors=tracker)
    assert "## Other failed pipeline jobs" in task and "custom-lint" in task

    # rebase_waiting cleared by newer action marker; mark_ready_if_green rejects conflicts
    cfg = Config(gitlab={"url": "https://gl.invalid", "token": "t"}, llm={"base_url": "http://x", "api_key": "k", "model": "m"},
                 agent={"state_dir": tmp_path / "st"})
    forge = SimpleNamespace(whoami=lambda: SimpleNamespace(id=99, username="bot", name="Bot", email="b@e"), list_mr_pipelines=lambda m: [])
    src = FollowUpSource(cfg, forge, StateStore(tmp_path / "st"))
    d1 = Discussion("d1", individual_note=True, notes=[
        DiscussionNote(1, "bot", "q\n" + followup_marker(action="gave_up", sha="deadbeef1234", rebase=1), "t1"),
        DiscussionNote(2, "bot", "done\n" + followup_marker(action="responded", sha="deadbeef1234", upto=1), "t2"),
        DiscussionNote(3, "alice", "new note", "t3"),
    ])
    fu, _ = src.analyze(mr, [d1])
    assert fu is not None and not fu.rebase_waiting
    mr_conflict = _mr(iid=5, title="Draft: T", draft=True, has_conflicts=True,
                      head_pipeline=Pipeline(id=1, sha="deadbeef1234", status="success", web_url="p"))
    assert not src.mark_ready_if_green(mr_conflict, [])


def test_review_and_manager_fixes():
    # ParsedDiff.file matches real a/foo.py and preserves deleted binary status
    diff = parse_diff(
        "diff --git a/a/foo.py b/a/foo.py\n"
        "--- a/a/foo.py\n+++ b/a/foo.py\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/img.png b/img.png\n"
        "deleted file mode 100644\nBinary files a/img.png and /dev/null differ\n"
    )
    assert diff.file("a/foo.py") is not None and diff.file("a/foo.py").new_path == "a/foo.py"
    assert diff.file("img.png") is not None and diff.file("img.png").status == "deleted"

    # Multiline concern bullet has no bare blank lines
    bullet = ReviewWorker._bullet("Line one.\n\nLine two.")
    assert "\n\n" not in bullet and bullet == "Line one.\n  Line two."

    # Manager status issue verifies author
    goal = Goal(project_id=1, project_path="g/p", default_branch="main", clone_url="u",
                kind="project", title="G", text="T", source="s")
    spoof = _issue(iid=9, title="Fake", description=status_marker(goal), author_username="attacker")
    real = _issue(iid=10, title="Real", description=status_marker(goal), author_username="pm-bot")
    assert not goal.is_status_issue(spoof, me="pm-bot")
    assert goal.is_status_issue(real, me="pm-bot")

    # linked_mr ignores bare #12 mentions
    mr_mention = _mr(iid=3, title="Other", description="See #12 for context", source_branch="agent/99-other", sha="abc")
    mr_closes = _mr(iid=4, title="Fix", description="Closes #12", source_branch="agent/12-fix", sha="abc")
    assert linked_mr(12, [mr_mention]) is None
    assert linked_mr(12, [mr_mention, mr_closes]) is mr_closes

    # ManagerWorker._as_bool handles string booleans
    assert ManagerWorker._as_bool("false") is False
    assert ManagerWorker._as_bool("False") is False
    assert ManagerWorker._as_bool("0") is False
    assert ManagerWorker._as_bool("true") is True
    assert ManagerWorker._as_bool(True) is True
    assert review_marker("abcdef12", "error") == "<!-- gitlab-agent-review sha=abcdef12 verdict=error -->"
