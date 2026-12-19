"""A maintainer can let the developer adapt existing tests to an API change (label + scoped section), mechanically."""

from __future__ import annotations

from pathlib import Path

from gitlab_agent.agent.test_guard import migration_problem, parse_permission, permission_section, protected_test_changes

from .fakes import git
from .test_protected_tests import PATTERNS, check
from .test_review import push_branch

LABEL = "agent::allow-test-api-changes"
AWAIT = "agent::awaiting-test-permission"

RS_OLD = '''#[test]
fn test_key_exchange() {
    let g = get_group(Group::Ffdhe2048);
    let (a, b) = exchange(&g, 2048);
    assert_eq!(a.shared(), b.shared());
    assert!(a.public().len() == 256);
}
'''
RS_NEW = RS_OLD.replace("get_group(Group::Ffdhe2048)", "get_group(Group::Ffdhe2048, &cfg)").replace(
    "exchange(&g, 2048)", "exchange(&g, &cfg, 2048)")


# ----------------------------------------------------------------------------- the section and the check
def test_permission_section_round_trips_through_the_parser():
    text = permission_section(["tests/it.rs::test_key_exchange — get_group takes &Config", "tests/other.rs::t2"],
                              ["get_group(g) => get_group(g, &cfg)"], LABEL)
    perm = parse_permission("Build X.\n\n- [ ] done\n\n" + text + "\n\n---\nfooter")
    assert perm.covers("tests/it.rs", "test_key_exchange") and perm.covers("tests/other.rs", "t2")
    assert not perm.covers("tests/it.rs", "something_else")
    assert perm.subs == [("get_group(g)", "get_group(g, &cfg)")]
    assert parse_permission("- [ ] no section here") is None
    assert parse_permission("## Allowed test edits\nplain prose, no bullets") is None


def test_migration_accepts_call_site_changes_only():
    assert migration_problem(RS_OLD, RS_NEW, []) is None
    weak = {
        "assert_ne": RS_NEW.replace("assert_eq!", "assert_ne!"),
        "expected value": RS_NEW.replace("256", "255"),
        "dropped assert": RS_NEW.replace("    assert!(a.public().len() == 256);\n", ""),
        "or true": RS_NEW.replace("== 256", "== 256 || true"),
        "arithmetic": RS_NEW.replace("== 256", "== 256 - 100"),
        "changed input": RS_NEW.replace("&cfg, 2048", "&cfg, 1024"),
        "ignored": "#[ignore]\n" + RS_NEW,
        "early return": RS_NEW.replace("    let (a, b)", "    return;\n    let (a, b)"),
    }
    for name, new in weak.items():
        assert migration_problem(RS_OLD, new, []), name


def test_declared_substitutions_define_the_edit_exactly():
    subs = [("get_group(Group::Ffdhe2048)", "get_group(Group::Ffdhe2048, &cfg)"),
            ("exchange(&g, 2048)", "exchange(&g, &cfg, 2048)")]
    assert migration_problem(RS_OLD, RS_NEW, subs) is None
    assert migration_problem(RS_OLD, RS_NEW.replace("== 256", "== 255"), subs) is not None   # still can't weaken


def test_guard_only_permits_named_tests(tmp_path):
    perm = parse_permission("## Allowed test edits\n- `tests/it.rs::test_key_exchange` — signature\n")
    other = RS_OLD.replace("test_key_exchange", "test_other")
    base = {"tests/it.rs": RS_OLD + "\n" + other}
    new = {"tests/it.rs": RS_NEW + "\n" + other.replace("2048", "4096")}
    for path, content in new.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(content)
    done: list = []
    found = protected_test_changes(tmp_path, [("M", "tests/it.rs")], base.get, PATTERNS, additive=True,
                                   permit=perm, permitted_out=done)
    assert done == [("tests/it.rs", "test_key_exchange")]
    assert [v.test for v in found] == ["test_other"]          # not named: still refused


# ----------------------------------------------------------------------------- developer, end to end
CALC = "def add(a, b):\n    return a + b\n"
CALC_NEW = "def add(a, b, mode):\n    return a + b\n"
TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"
SECTION = permission_section(["tests/test_calc.py::test_add — add() gains a `mode` argument"], [], LABEL)
ISSUE_TEXT = "Give add() a required `mode` argument.\n\n- [ ] add takes mode\n\n" + SECTION

WRITE_CODE = ("write_file", {"path": "calc.py", "content": CALC_NEW})
MIGRATE = ("edit_file", {"path": "tests/test_calc.py", "old_string": "add(2, 3)", "new_string": 'add(2, 3, "sum")'})
WEAKEN = ("edit_file", {"path": "tests/test_calc.py", "old_string": "== 5", "new_string": "== 6"})
FINISH = ("finish", {"summary": "add() takes mode; adapted `test_add`.", "commit_message": "feat: add mode"})


def seed(gitlab, tmp_path, labels):
    push_branch(gitlab, "main", {"calc.py": CALC, "tests/test_calc.py": TEST_CALC}, tmp_path)
    gitlab.add_issue(1, 1, "Add mode to add()", ISSUE_TEXT, labels=list(labels))


def test_approved_issue_lets_the_developer_adapt_the_named_test(build, gitlab, tmp_path):
    seed(gitlab, tmp_path, [LABEL])
    service, *_, llm = build([[WRITE_CODE], [MIGRATE], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    first = llm.requests[0]["messages"]
    assert "Maintainer-approved edits to existing tests" in first[1]["content"]
    assert "`tests/test_calc.py::test_add`" in first[1]["content"]
    (mr,) = gitlab.mrs
    assert "Existing tests edited with a maintainer's permission" in mr["description"]
    assert "`tests/test_calc.py::test_add`" in mr["description"]


def branch_file(gitlab, path):
    (mr,) = gitlab.mrs
    return git("show", f"{mr['source_branch']}:{path}", cwd=gitlab.projects[1]["http_url_to_repo"])


def test_section_without_the_label_grants_nothing(build, gitlab, tmp_path):
    seed(gitlab, tmp_path, [])
    service, *_, llm = build([[WRITE_CODE], [MIGRATE], [FINISH], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert "Maintainer-approved" not in llm.requests[0]["messages"][1]["content"]
    assert LABEL in llm.requests[0]["messages"][0]["content"]                 # told how to ask for permission
    assert 'add(2, 3, "sum")' not in branch_file(gitlab, "tests/test_calc.py")   # the edit was undone
    assert "maintainer's permission" not in gitlab.mrs[0]["description"]


def test_approved_but_not_mechanical_is_undone(build, gitlab, tmp_path):
    seed(gitlab, tmp_path, [LABEL])
    service, *_, llm = build([[WRITE_CODE], [MIGRATE, WEAKEN], [FINISH], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    pushed = branch_file(gitlab, "tests/test_calc.py")
    assert "== 5" in pushed and "== 6" not in pushed and '"sum"' not in pushed     # back to the original, whole
    assert "maintainer's permission" not in gitlab.mrs[0]["description"]


def test_other_tests_stay_protected_even_when_approved(build, gitlab, tmp_path):
    more = "from calc import add\n\n\ndef test_more():\n    assert add(1, 1) == 2\n"
    push_branch(gitlab, "main", {"calc.py": CALC, "tests/test_calc.py": TEST_CALC, "tests/test_more.py": more},
                tmp_path)
    gitlab.add_issue(1, 1, "Add mode to add()", ISSUE_TEXT, labels=[LABEL])
    sneaky = ("edit_file", {"path": "tests/test_more.py", "old_string": "add(1, 1)", "new_string": 'add(1, 1, "x")'})
    service, *_ = build([[WRITE_CODE], [MIGRATE, sneaky], [FINISH], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert '"sum"' in branch_file(gitlab, "tests/test_calc.py")               # the approved test keeps its edit
    assert branch_file(gitlab, "tests/test_more.py").strip() == more.strip()  # the unlisted one is put back


def test_issue_waits_until_a_maintainer_adds_the_label(build, gitlab, tmp_path):
    seed(gitlab, tmp_path, [AWAIT])
    service, *_, llm = build([[WRITE_CODE], [MIGRATE], [FINISH]])
    assert service.run_once() == [] and llm.requests == []          # held: nothing started
    gitlab.issues[(1, 1)]["labels"].append(LABEL)
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail


# ----------------------------------------------------------------------------- manager asks a maintainer
def test_manager_assigns_a_maintainer_and_holds_the_issue(build, gitlab, tmp_path):
    from .test_manager import GOAL, ISSUE_A, STATUS, manager
    gitlab.tokens["mina-token"] = {"id": 8, "username": "mina", "name": "Mina", "email": "mina@example.com"}
    gitlab.members[1] = [
        {"id": 8, "username": "mina", "access_level": 40, "state": "active"},
        {"id": 7, "username": "alice", "access_level": 30, "state": "active"},          # developer, not maintainer
        {"id": 99, "username": "agent-bot", "access_level": 50, "state": "active"},     # the agent itself
    ]
    issue = {**ISSUE_A, "existing_test_changes": ["tests/test_greet.py::test_greet — greet() gains a `greeting` argument"],
             "test_substitutions": ["greet(name) => greet(name, greeting)"]}
    service, _, _, cfg, llm = manager(build, [[("create_issue", issue)], [("submit_status", STATUS)]], tmp_path)
    (o,) = service.run_once()
    assert o.status == "planned", o.detail
    made = gitlab.issues[(1, 1)]
    assert AWAIT in made["labels"] and LABEL not in made["labels"]                   # the agent never approves itself
    assert sorted(u["username"] for u in made["assignees"]) == ["alice", "mina"]
    perm = parse_permission(made["description"])
    assert perm.covers("tests/test_greet.py", "test_greet") and perm.subs == [("greet(name)", "greet(name, greeting)")]
    ask = gitlab.comments(1, 1)[-1]
    assert "@mina" in ask and LABEL in ask and "Allowed test edits" in ask
    assert "needs a maintainer's approval" in llm.requests[1]["messages"][-1]["content"]


def test_manager_rejects_malformed_test_change_requests(build, gitlab, tmp_path):
    from .test_manager import ISSUE_A, STATUS, manager, tool_results
    bad = {**ISSUE_A, "existing_test_changes": ["test_greet needs changing"]}
    service, _, _, cfg, llm = manager(build, [[("create_issue", bad)], [("submit_status", STATUS)]], tmp_path)
    service.run_once()
    assert "path::test_name" in tool_results(llm.requests[1])[-1]
    assert not any("greet" in i["title"].lower() and "Project status" not in i["title"] for i in gitlab.issues.values())
