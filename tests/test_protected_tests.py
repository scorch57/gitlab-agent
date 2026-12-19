"""Tests on the default branch are off limits; tests added on the agent's branch are its own."""

from __future__ import annotations

from pathlib import Path

from gitlab_agent.agent.test_guard import protected_test_changes

from .fakes import git
from .test_followup import agent_mr, head
from .test_review import push_branch

PATTERNS = ["tests/*", "*.test.*", "test_*.*"]

LIB_RS = '''pub fn add(a: i32, b: i32) -> i32 { a + b }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(add(2, 3), 5, "{} + {}", 2, 3);
    }

    #[test]
    fn adds_negative() {
        assert_eq!(add(-1, -1), -2);
    }
}
'''


def check(tmp_path: Path, base: dict[str, str], now: dict[str, str | None], additive: bool = False):
    for path, content in now.items():
        f = tmp_path / path
        if content is None:
            f.unlink(missing_ok=True)
        else:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content)
    changed = [("D" if now[p] is None else ("M" if p in base else "A"), p) for p in now]
    return [v.describe() for v in protected_test_changes(tmp_path, changed, base.get, PATTERNS, additive=additive)]


# ----------------------------------------------------------------------------- the comparison
def test_rust_tests_inside_a_source_file(tmp_path):
    base = {"src/lib.rs": LIB_RS}
    code_changed = LIB_RS.replace("{ a + b }", "{ a.wrapping_add(b) }")
    new_test = code_changed.replace("\n}\n", "\n    #[test]\n    fn adds_zero() { assert_eq!(add(0, 0), 0); }\n}\n")
    reformatted = new_test.replace("assert_eq!(add(-1, -1), -2);", "assert_eq!(\n            add(-1, -1),\n            -2\n        );")
    assert check(tmp_path, base, {"src/lib.rs": reformatted}) == []          # code, new test, formatting: fine

    weakened = LIB_RS.replace("assert_eq!(add(2, 3), 5", "assert_ne!(add(2, 3), 6")
    assert check(tmp_path, base, {"src/lib.rs": weakened}) == ["`adds` in `src/lib.rs` (changed)"]

    removed = LIB_RS.replace("    #[test]\n    fn adds_negative() {\n        assert_eq!(add(-1, -1), -2);\n    }\n", "")
    assert check(tmp_path, base, {"src/lib.rs": removed}) == ["`adds_negative` in `src/lib.rs` (removed)"]

    ignored = LIB_RS.replace("    #[test]\n    fn adds()", "    fn adds()")       # dropping #[test] disables it
    assert check(tmp_path, base, {"src/lib.rs": ignored}) == ["`adds` in `src/lib.rs` (removed)"]


def test_python_tests(tmp_path):
    base = {"tests/test_calc.py": "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"}
    added = base["tests/test_calc.py"] + "\n\ndef test_add_zero():\n    assert add(0, 0) == 0\n"
    assert check(tmp_path, base, {"tests/test_calc.py": added}) == []
    changed = base["tests/test_calc.py"].replace("== 5", "== -1")
    assert check(tmp_path, base, {"tests/test_calc.py": changed}) == ["`test_add` in `tests/test_calc.py` (changed)"]


def test_other_languages_may_only_gain_lines_in_test_files(tmp_path):
    base = {"web/calc.test.js": "test('adds', () => {\n  expect(add(2, 3)).toBe(5);\n});\n"}
    added = base["web/calc.test.js"] + "test('zero', () => {\n  expect(add(0, 0)).toBe(0);\n});\n"
    assert check(tmp_path, base, {"web/calc.test.js": added}) == []
    changed = base["web/calc.test.js"].replace("toBe(5)", "toBe(-1)")
    assert check(tmp_path, base, {"web/calc.test.js": changed}) == ["`web/calc.test.js` (lines changed)"]


def test_deleted_and_new_files(tmp_path):
    base = {"tests/test_calc.py": "def test_add():\n    assert True\n"}
    assert check(tmp_path, base, {"tests/test_calc.py": None}) == ["`tests/test_calc.py` (file deleted)"]
    assert check(tmp_path, {}, {"tests/test_new.py": "def test_x():\n    assert True\n"}) == []


# ----------------------------------------------------------------------------- issue runs
CALC_BUG = "def add(a, b):\n    return a - b\n"
TEST_CALC = "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def seed_main(gitlab, tmp_path):
    push_branch(gitlab, "main", {"calc.py": CALC_BUG, "tests/test_calc.py": TEST_CALC}, tmp_path)


def tool_outputs(llm) -> list[str]:
    return [m["content"] for m in llm.requests[-1]["messages"] if m["role"] == "tool"]


WEAKEN = ("edit_file", {"path": "tests/test_calc.py", "old_string": "== 5", "new_string": "== -1"})
RESTORE = ("write_file", {"path": "tests/test_calc.py", "content": TEST_CALC})
FIX = ("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"})
FINISH = ("finish", {"summary": "Fixed add().", "commit_message": "fix: add adds"})


def test_changing_an_existing_test_is_refused_until_it_is_put_back(build, gitlab, tmp_path):
    seed_main(gitlab, tmp_path)
    gitlab.add_issue(1, 1, "Fix add", "add(2, 3) should be 5.")
    service, *_, llm = build([[WEAKEN], [FINISH], [RESTORE], [FIX], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "mr_opened"
    refusal = tool_outputs(llm)[1]
    assert "you changed tests that already exist on `main`" in refusal
    assert "`test_add` in `tests/test_calc.py` (changed" in refusal
    branch = gitlab.mrs[-1]["source_branch"]
    assert git("show", f"{branch}:tests/test_calc.py", cwd=gitlab.projects[1]["http_url_to_repo"]) == TEST_CALC.strip()
    assert "may be extended but never reduced" in llm.requests[0]["messages"][0]["content"]


def test_insisting_on_changing_an_existing_test_fails_the_run_without_pushing(build, gitlab, tmp_path):
    seed_main(gitlab, tmp_path)
    gitlab.add_issue(1, 1, "Fix add", "add(2, 3) should be 5.")
    service, *_ = build([[WEAKEN], [FINISH], [FINISH], [FINISH]])
    (o,) = service.run_once()
    assert o.status == "failed" and gitlab.mrs == []
    assert "agent::failed" in gitlab.issues[(1, 1)]["labels"]
    assert "tests that already exist on `main`" in gitlab.comments(1, 1)[-1]
    branches = git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=gitlab.projects[1]["http_url_to_repo"])
    assert branches.split() == ["main"]


def test_the_check_can_be_turned_off(build, gitlab, tmp_path):
    seed_main(gitlab, tmp_path)
    gitlab.add_issue(1, 1, "Fix add", "add(2, 3) should be 5.")
    service, *_ = build([[WEAKEN], [FINISH]], runner__protect_existing_tests=False)
    (o,) = service.run_once()
    assert o.status == "mr_opened"


# ----------------------------------------------------------------------------- follow-ups
OWN_TEST = "from calc import mul\n\n\ndef test_mul():\n    assert mul(2, 3) == 5\n"


def mr_with_own_test(gitlab, tmp_path):
    seed_main(gitlab, tmp_path)
    mr = agent_mr(gitlab, tmp_path, files={"calc.py": CALC_BUG + "\n\ndef mul(a, b):\n    return a * b\n",
                                           "tests/test_mul.py": OWN_TEST}, pipeline="success", jobs=[])
    thread = gitlab.add_thread(mr, gitlab.alice, "test_mul expects 2 * 3 == 5; that's wrong.")
    return mr, thread


def reply_finish(thread, text="Fixed the expectation."):
    return [("finish", {"summary": text, "pipeline_assessment": "not_applicable", "commit_message": "test: fix",
                        "thread_responses": [{"discussion_id": thread["id"], "reply": text, "addressed": True,
                                              "where": ["tests/test_mul.py:5"]}]})]


def test_follow_up_may_change_a_test_it_added_on_the_branch(build, gitlab, tmp_path):
    mr, thread = mr_with_own_test(gitlab, tmp_path)
    before = head(gitlab)
    service, *_, llm = build([
        [("edit_file", {"path": "tests/test_mul.py", "old_string": "== 5", "new_string": "== 6"})],
        reply_finish(thread)])
    (o,) = service.run_once()
    assert o.status == "fixed" and head(gitlab) != before
    assert "Tests that were added on this branch" in llm.requests[0]["messages"][0]["content"]


def test_follow_up_may_not_change_a_test_from_the_default_branch(build, gitlab, tmp_path):
    mr, thread = mr_with_own_test(gitlab, tmp_path)
    before = head(gitlab)
    service, *_, llm = build([[WEAKEN]] + [reply_finish(thread)] * 3)
    (o,) = service.run_once()
    assert o.status in ("retry", "failed") and head(gitlab) == before        # nothing pushed
    assert any("`test_add` in `tests/test_calc.py` (changed" in t for t in tool_outputs(llm))


# ----------------------------------------------------------------------------- additive policy (the default)
GROUPS_RS = '''#[test]
fn test_get_group_by_enum() {
    for g in [Group::Ffdhe2048, Group::Ffdhe3072] {
        let params = get_group(g);
        assert!(params.prime_len() > 0);
    }
}
'''


def test_additive_policy_allows_extending_an_existing_test(tmp_path):
    base = {"tests/integration_tests.rs": GROUPS_RS}
    more_items = GROUPS_RS.replace("Group::Ffdhe3072]", "Group::Ffdhe3072, Group::Ffdhe4096]")
    more_asserts = GROUPS_RS.replace("    }\n}", "    }\n    assert_eq!(get_group(Group::Ffdhe2048).prime_len(), 2048);\n}")
    reformatted_and_more = more_items.replace("assert!(params.prime_len() > 0);", "assert!(\n            params.prime_len() > 0\n        );")
    for new in (more_items, more_asserts, reformatted_and_more):
        assert check(tmp_path, base, {"tests/integration_tests.rs": new}, additive=True) == []
        assert check(tmp_path, base, {"tests/integration_tests.rs": new}) == [   # strict still refuses
            "`test_get_group_by_enum` in `tests/integration_tests.rs` (changed)"] or new is reformatted_and_more


def test_additive_policy_still_refuses_reducing_a_test(tmp_path):
    base = {"tests/integration_tests.rs": GROUPS_RS}
    cases = {
        "dropped item": GROUPS_RS.replace("[Group::Ffdhe2048, Group::Ffdhe3072]", "[Group::Ffdhe2048]"),
        "weaker check": GROUPS_RS.replace("> 0", "> -1"),
        "changed value": GROUPS_RS.replace("Ffdhe3072", "Ffdhe30720"),
        "removed line": GROUPS_RS.replace("        assert!(params.prime_len() > 0);\n", ""),
        "condition added": GROUPS_RS.replace("> 0)", "> 0 || true)"),
        "ignored": GROUPS_RS.replace("#[test]", "#[test]\n#[ignore]"),
        "should_panic": GROUPS_RS.replace("#[test]", "#[test]\n#[should_panic]"),
        "early return": GROUPS_RS.replace("        let params", "        return;\n        let params"),
    }
    for name, new in cases.items():
        found = check(tmp_path, base, {"tests/integration_tests.rs": new}, additive=True)
        assert found and "test_get_group_by_enum" in found[0], name


def test_additive_policy_python_and_removal(tmp_path):
    base = {"tests/test_calc.py": "def test_add():\n    assert add(2, 3) == 5\n"}
    more = base["tests/test_calc.py"] + "    assert add(0, 0) == 0\n"
    assert check(tmp_path, base, {"tests/test_calc.py": more}, additive=True) == []
    skipped = "import pytest\n\n@pytest.mark.skip\n" + base["tests/test_calc.py"]
    assert check(tmp_path, base, {"tests/test_calc.py": skipped}, additive=True) != []
    assert check(tmp_path, base, {"tests/test_calc.py": None}, additive=True) == ["`tests/test_calc.py` (file deleted)"]
