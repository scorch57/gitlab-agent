"""Tables, helpers and fixtures in test files are protected like the tests that use them."""

from __future__ import annotations

import pytest

from gitlab_agent.agent.test_guard import Permission, protected_test_changes, restore_protected_tests

from .test_protected_tests import PATTERNS

RS = '''use demo::{get, load};

#[test]
fn first() {
    assert!(get("x").is_none());
}

// (name, bits). Checked against the RFC.
const GROUPS: [(&str, u64); 2] = [
    ("a; {", 768),
    ("b", 1024),
];

fn bits_of(name: &str) -> u64 {
    get(name).unwrap().bits
}

#[test]
fn all_groups() {
    for (name, bits) in GROUPS {
        assert_eq!(bits_of(name), bits);
    }
}
'''
TABLE = RS[RS.index("// (name"):RS.index("fn bits_of")]
HELPER = RS[RS.index("fn bits_of"):RS.index("#[test]\nfn all_groups")]
P = "tests/it.rs"


def found(root, old, new, path=P, permit=None, additive=True):
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(new)
    return [(v.test, v.kind) for v in protected_test_changes(root, [("M", path)], {path: old}.get, PATTERNS,
                                                              additive=additive, permit=permit)]


def restored(root, old, new, path=P):
    assert found(root, old, new, path)
    names = restore_protected_tests(root, [("M", path)], {path: old}.get, PATTERNS, additive=True)
    text = (root / path).read_text()
    assert found(root, old, text, path) == []            # the next `finish` passes
    return names, text


def test_a_deleted_table_and_helper_come_back_where_they_were(tmp_path):
    names, text = restored(tmp_path, RS, RS.replace(TABLE, "").replace(HELPER, ""))
    assert names == [f"{P}::GROUPS", f"{P}::bits_of"]
    assert text.index("fn first") < text.index("// (name") < text.index("const GROUPS") < text.index("fn bits_of") \
        < text.index("fn all_groups")
    assert text.count("const GROUPS") == text.count("fn bits_of") == 1


def test_a_table_with_other_values_gets_its_own_back(tmp_path):
    names, text = restored(tmp_path, RS, RS.replace("768", "13317"))
    assert names == [f"{P}::GROUPS"] and text == RS


def test_adding_is_fine(tmp_path):
    more = RS.replace("; 2] =", "; 3] =").replace('    ("b", 1024),\n', '    ("b", 1024),\n    ("c", 2048),\n')
    more = more.replace("{get, load}", "{get, load, map}") + "\nconst NEW: u8 = 1;\n\nfn helper() {}\n"
    assert found(tmp_path, RS, more) == []
    assert found(tmp_path, RS, RS.replace("    ", "  ")) == []                     # formatting
    assert found(tmp_path, RS, more, additive=False) != []                         # strict


def test_only_in_test_files(tmp_path):
    assert found(tmp_path, RS, RS.replace("768", "1"), path="src/lib.rs") == []


def test_a_broken_file_does_not_get_a_second_copy(tmp_path):
    broken = RS.replace('    assert!(get("x").is_none());\n}', '    assert!(get("x").is_none());')   # `}` lost
    assert ("GROUPS", "removed") not in found(tmp_path, RS, broken)


def test_inside_a_module_and_other_items(tmp_path):
    old = ("mod common {\n    pub static mut N: u8 = 1;\n    pub struct S {\n        a: u8,\n    }\n    impl S {\n"
           "        fn a(&self) {}\n    }\n    macro_rules! m {\n        () => {};\n    }\n}\n\n#[test]\nfn t() {}\n")
    names, _ = restored(tmp_path, old, old.replace("u8 = 1", "u8 = 2").replace("() => {};", "(x) => {};"))
    assert names == [f"{P}::N", f"{P}::m"]


def test_a_permission_lets_helpers_follow_the_api_but_keep_their_values(tmp_path):
    permit = Permission(scope=[(P, "all_groups", "")])
    assert found(tmp_path, RS, RS.replace("get(name).unwrap()", "get(name, true).unwrap()"), permit=permit) == []
    assert found(tmp_path, RS, RS.replace("768", "13317"), permit=permit)[0][0] == "GROUPS"
    elsewhere = Permission(scope=[("tests/other.rs", None, "")])
    assert found(tmp_path, RS, RS.replace("get(name).unwrap()", "get(name, 1).unwrap()"), permit=elsewhere)


PY = '''import pytest
from calc import add

CASES = [
    (1, 2, 3),
]


@pytest.fixture
def one():
    return 1


@pytest.mark.parametrize("a,b,c", CASES)
def test_add(a, b, c):
    assert add(a, b) == c


class TestMore:
    def test_x(self, one):
        assert one


def tail():
    return 2
'''
GO = '''package calc

var cases = []struct{ a, b int }{
	{1, 2},
}

func helper(t *testing.T) int { return 1 }

func TestAdd(t *testing.T) {
	helper(t)
}
'''


@pytest.mark.parametrize("path, old, new, names", [
    ("tests/test_calc.py", PY, PY.replace("(1, 2, 3)", "(1, 2, 4)"), ["CASES"]),
    ("tests/test_calc.py", PY, PY.replace("@pytest.fixture\ndef one():\n    return 1\n", ""), ["one"]),
    ("tests/test_calc.py", PY, PY.replace("def tail():\n    return 2\n", ""), ["tail"]),
    ("tests/conftest.py", "import os\nX = 1\n", "import os\n", ["X"]),
    ("pkg/calc_test.go", GO, GO.replace("{1, 2},", "{1, 3},").replace("return 1", "return 2"), ["cases", "helper"]),
])
def test_python_and_go(tmp_path, path, old, new, names, monkeypatch):
    monkeypatch.setattr("tests.test_shared_test_code.PATTERNS", [*PATTERNS, "*_test.*"])
    got, text = restored(tmp_path, old, new, path)
    assert got == [f"{path}::{n}" for n in names]
    if path.endswith(".py"):
        compile(text, path, "exec")


def test_python_that_does_not_parse_says_nothing_about_helpers(tmp_path):
    assert found(tmp_path, PY, PY.replace("CASES = [", "CASES = "), path="tests/test_calc.py") == []
