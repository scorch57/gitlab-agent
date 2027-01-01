"""A person asks for a rebase after the merge request below was squash-merged (!16 on top of !14)."""

from __future__ import annotations

import pytest

from .fakes import git
from .test_decisions import ON, answers, questions_of
from .test_grouping import bare, green
from .test_stack_dependents import BASE_BRANCH, MAP, TOP_BRANCH, after, base_mr, do_issue
from .test_update_from_base import show, stack  # noqa: F401  (stack is a fixture)

WHO = ("-c", "user.name=x", "-c", "user.email=x@x")
ASK = "@bot, rebase this MR now that the upstream MR has been merged."
REPLY = [("finish", {"summary": "Implemented the map mode.", "pipeline_assessment": "not_applicable"})]


def on_main(gitlab, tmp_path, files, message, squash_of=None):
    """Commit to main; with `squash_of`, everything of that branch as one new commit, like GitLab's squash merge."""
    work = tmp_path / f"m{len(list(tmp_path.iterdir()))}"
    git("clone", "-q", "-b", "main", str(bare(gitlab)), str(work), cwd=tmp_path)
    if squash_of:
        git(*WHO, "merge", "-q", "--squash", f"origin/{squash_of}", cwd=work)
    for path, text in files.items():
        (work / path).write_text(text)
    git("add", "-A", cwd=work)
    git(*WHO, "commit", "-qm", message, cwd=work)
    git("push", "-q", "origin", "main", cwd=work)


@pytest.fixture
def squashed(build, gitlab, stack, tmp_path):
    """The lower merge request changed a line the upper one still has in its old form, and was then squash-merged."""
    base, top, commit = stack
    commit("cli.py", "def demo(): return 'orange'\n")
    gitlab.refresh_mr(base)
    on_main(gitlab, tmp_path, {}, "Set up the CLI (squashed)", squash_of=BASE_BRANCH)
    base["state"], top["target_branch"] = "merged", "main"
    git("branch", "-D", BASE_BRANCH, cwd=bare(gitlab))
    green(gitlab, top)
    return top


def run(build, script=(), judge=None, **cfg):
    service, *_, llm = build(list(script), **(ON if judge else {}), **cfg)
    if judge:
        llm.decide = judge
    return service.run_once(), llm


def says(rebase, more):
    return lambda req: answers(**{q["name"]: rebase if q["name"].startswith("rebase_") else more if q["name"].startswith("more_")
                                  else 0.02 for q in questions_of(req)})(req)


def log(gitlab, spec, *fmt):
    return git("log", *(fmt or ("--format=%s",)), spec, cwd=bare(gitlab)).splitlines()


@pytest.mark.parametrize("how", ["thread", "comment"])
@pytest.mark.parametrize("judge", [None, says(0.99, 0.01)], ids=["plain words", "decision model"])
def test_a_rebase_request_is_carried_out_without_the_model(build, gitlab, squashed, how, judge):
    if how == "thread":
        d = gitlab.add_thread(squashed, gitlab.alice, ASK)
    else:
        squashed["notes"].append(gitlab.note(gitlab.alice, ASK))
    (o,), llm = run(build, judge=judge)
    assert o.status == "updated", o.detail
    assert not llm.requests
    assert "orange" in show(gitlab, "cli.py") and "import cli" in show(gitlab, "map.py")     # both sides' work
    assert len(log(gitlab, f"main..{TOP_BRANCH}")) == 1                     # the lower one's commits are gone
    assert not git("log", "--merges", "--format=%h", f"main..{TOP_BRANCH}", cwd=bare(gitlab))
    assert git("merge-base", "main", TOP_BRANCH, cwd=bare(gitlab)) == git("rev-parse", "main", cwd=bare(gitlab))
    note = squashed["notes"][-1]["body"]
    assert "rebased onto `main`" in note and "stacked on group/demo!1, which has been merged" in note
    if how == "thread":
        assert "✅ Rebased onto `main`" in d["notes"][-1]["body"]
    gitlab.refresh_mr(squashed)
    green(gitlab, squashed)
    assert run(build, judge=judge)[0] == []                                 # and it is done


def test_own_commits_are_kept(build, gitlab, squashed, tmp_path):
    work = tmp_path / "own"
    git("clone", "-q", "-b", TOP_BRANCH, str(bare(gitlab)), str(work), cwd=tmp_path)
    (work / "more.py").write_text("x = 1\n")
    git("add", "-A", cwd=work)
    git(*WHO, "commit", "-qm", "second own commit", cwd=work)
    git("push", "-q", "origin", TOP_BRANCH, cwd=work)
    green(gitlab, squashed)
    gitlab.add_thread(squashed, gitlab.alice, ASK)
    (o,), _ = run(build)
    own = log(gitlab, f"main..{TOP_BRANCH}")
    assert o.status == "updated" and len(own) == 2 and own[0] == "second own commit"


def test_conflicts_are_resolved_from_what_both_really_started_from(build, gitlab, squashed, tmp_path):
    on_main(gitlab, tmp_path, {"map.py": "import cli, os\n"}, "map uses os")
    gitlab.add_thread(squashed, gitlab.alice, ASK)
    both = [("write_file", {"path": "map.py", "content": "import cli  # both\nimport os\n"})]
    done = [("merge_done", {"summary": "Kept both imports."})]
    (o,), llm = run(build, [both, done, done])
    assert o.status == "updated", o.detail
    assert "`map.py`" in llm.requests[0]["messages"][1]["content"] and "`cli.py` as it is" not in llm.requests[0]["messages"][1]["content"]
    assert "# both" in show(gitlab, "map.py") and "orange" in show(gitlab, "cli.py")
    assert len(log(gitlab, f"main..{TOP_BRANCH}")) == 1 and "Kept both imports." in squashed["notes"][-1]["body"]


def test_without_a_working_result_the_branch_stays_and_the_thread_says_so(build, gitlab, squashed, tmp_path):
    on_main(gitlab, tmp_path, {"map.py": "import cli, os\n"}, "map uses os")
    d = gitlab.add_thread(squashed, gitlab.alice, ASK)
    before = git("rev-parse", TOP_BRANCH, cwd=bare(gitlab))
    (o,), _ = run(build, ["I can't."] * 3)
    assert o.status == "gave_up" and git("rev-parse", TOP_BRANCH, cwd=bare(gitlab)) == before
    assert "The branch is unchanged" in d["notes"][-1]["body"] and "Needs a person" in squashed["notes"][-1]["body"]


def test_the_answer_to_a_contradiction_finishes_the_rebase(build, gitlab, squashed, tmp_path):
    on_main(gitlab, tmp_path, {"map.py": "import cli, os\n"}, "map uses os")
    gitlab.add_thread(squashed, gitlab.alice, ASK)
    clash = [("report_contradiction", {"this_branch": "Its issue says `only cli`.", "branch_below": "Main's issue says `use os`.",
                                       "question": "Should map import os?"})]
    (o,), _ = run(build, [clash])
    assert o.status == "gave_up" and "finish the rebase that way" in squashed["notes"][-1]["body"]
    squashed["notes"].append(gitlab.note(gitlab.alice, "Yes, import os."))
    done = [("merge_done", {"summary": "Imports os, as decided."})]
    (o,), llm = run(build, [[("write_file", {"path": "map.py", "content": "import cli, os, re\n"})], done, done])
    assert o.status == "updated" and "Yes, import os." in llm.requests[0]["messages"][1]["content"]


def test_a_second_request_in_the_same_comment_gets_its_own_round(build, gitlab, squashed):
    d = gitlab.add_thread(squashed, gitlab.alice, "Rebase this, and add a docstring to map.py.")
    (o,), llm = run(build, judge=says(0.99, 0.99))
    assert o.status == "updated" and not llm.requests and len(d["notes"]) == 1          # still open
    gitlab.refresh_mr(squashed)
    green(gitlab, squashed)
    work = [[("write_file", {"path": "map.py", "content": '"""Map."""\nimport cli\n'})],
            [("finish", {"summary": "Docstring.", "commit_message": "docs", "thread_responses": [
                {"discussion_id": d["id"], "reply": "Rebased, and added it.", "addressed": True}]})]]
    (o,), llm = run(build, work, judge=says(0.99, 0.99))
    assert o.status == "fixed" and "already has every commit of `main`" in llm.requests[0]["messages"][1]["content"]


def test_nothing_to_rebase_is_said_plainly(build, gitlab, stack):
    _, top, _ = stack
    green(gitlab, top)
    d = gitlab.add_thread(top, gitlab.alice, "Please rebase")
    (o,), llm = run(build)
    assert o.status == "responded" and not llm.requests and "Nothing to rebase" in d["notes"][-1]["body"]


@pytest.mark.parametrize("text, judge", [
    ("I rebased this myself, please add a docstring.", None), ("Don't rebase, add a docstring.", None),
    ("Update the main loop.", says(0.02, 0.98))])
def test_other_comments_that_mention_it_are_ordinary_feedback(build, gitlab, squashed, text, judge):
    d = gitlab.add_thread(squashed, gitlab.alice, text)
    before = git("rev-parse", "main", cwd=bare(gitlab))
    work = [[("write_file", {"path": "map.py", "content": '"""Map."""\nimport cli\n'})],
            [("finish", {"summary": "Done.", "commit_message": "docs", "thread_responses": [
                {"discussion_id": d["id"], "reply": "Done.", "addressed": True}]})]]
    (o,), llm = run(build, work, judge=judge)
    assert o.status == "fixed" and llm.requests
    assert git("merge-base", "main", TOP_BRANCH, cwd=bare(gitlab)) != before


def test_commits_pushed_meanwhile_are_never_replaced(build, gitlab, squashed, monkeypatch):
    from gitlab_agent.git_ops import GitWorkspace
    gitlab.add_thread(squashed, gitlab.alice, ASK)
    real = GitWorkspace.finish_rebase

    def someone_pushes(self, message):
        out = real(self, message)
        tree = git("rev-parse", f"{TOP_BRANCH}^{{tree}}", cwd=bare(gitlab))
        new = git(*WHO, "commit-tree", tree, "-p", TOP_BRANCH, "-m", "by a person", cwd=bare(gitlab))
        git("update-ref", f"refs/heads/{TOP_BRANCH}", new, cwd=bare(gitlab))
        return out
    monkeypatch.setattr(GitWorkspace, "finish_rebase", someone_pushes)
    (o,), _ = run(build)
    assert o.status == "retry" and log(gitlab, TOP_BRANCH)[0] == "by a person"


def test_an_unanswered_person_is_noticed(build, gitlab, squashed):
    """What happened on !16: the reply got lost, and the round ended with "see my summary comment"."""
    d = gitlab.add_thread(squashed, gitlab.alice, "Why is this called map?")
    (o,), llm = run(build, [REPLY] * 5)
    told = [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert any("You didn't answer what people wrote" in t and "Why is this called map?" in t for t in told)
    assert o.status == "responded" and "**not done**" in d["notes"][-1]["body"]


def test_a_clean_rebase_that_breaks_the_code_is_fixed_before_the_push(build, gitlab, squashed, tmp_path):
    """!16: git saw no conflict, but main had dropped an import the branch still used."""
    from .test_update_from_base import verify
    verify(tmp_path, "grep -q orange map.py")
    d = gitlab.add_thread(squashed, gitlab.alice, ASK)
    fix = [[("write_file", {"path": "map.py", "content": "import cli  # orange\n"})],
           [("finish", {"summary": "Fits main now.", "commit_message": "fix: map after the rebase", "thread_responses": [
               {"discussion_id": d["id"], "reply": "Rebased, and fixed map.py for it.", "addressed": True}]})]]
    (o,), llm = run(build, fix)
    task = llm.requests[0]["messages"][1]["content"]
    assert "checks fail on the rebased code" in task and "already rebased onto `main`" in task
    assert o.status == "fixed", o.detail
    assert log(gitlab, f"main..{TOP_BRANCH}")[0] == "fix: map after the rebase" and "orange" in show(gitlab, "map.py")
    assert "also rebases the branch onto `main`, as asked" in squashed["notes"][-1]["body"]
