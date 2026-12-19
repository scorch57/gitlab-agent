"""Keep the developer's hands off tests that already exist on the default branch.

Tests the agent added on its own branch are its work, and it may change them (for example to address
review findings). Tests that already exist on the target branch are the project's: the agent must not change,
weaken or delete them. If one fails, the code is what needs fixing.

``protected_test_changes(root, base, read_base, changed)`` compares the workspace with ``base`` (the merge-base
with the target branch) and reports every pre-existing test that was changed or removed:

* Test functions are compared one by one, ignoring whitespace (so reformatting is fine): Rust ``#[test]``
  functions (also in ``mod tests`` inside source files), Python ``test_*`` functions, Go ``TestXxx`` functions.
* Other test files (by path, see ``runner.test_file_patterns``) may only gain lines: any existing line
  removed or changed counts.
* A test file deleted, or a file whose tests disappeared, counts too.

New tests are always fine, also in existing test files.

Policy ``additive`` (``runner.existing_test_policy``, the default) relaxes "changed": a pre-existing test may be
*extended* as long as nothing it already checks is lost. Every original line must survive in order; new lines
may be added (extra assertions, extra cases), and a line may gain extra list/argument items (another entry in a
table of curves). Replacing or removing a line, or adding something that switches the test off (``#[ignore]``,
``#[should_panic]``, a skip, an early ``return``), is still a violation. Policy ``strict`` keeps the old rule.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Callable

_RUST_TEST_ATTR = re.compile(r"#\[\s*(?:[\w:]+::)?(?:test|rstest|test_case|quickcheck)\b[^\]]*\]")
_RUST_FN = re.compile(r"\bfn\s+(\w+)")
_PY_TEST = re.compile(r"^([ \t]*)(?:async[ \t]+)?def[ \t]+(test\w*)[ \t]*\(", re.M)
_GO_TEST = re.compile(r"^func\s+((?:Test|Benchmark|Fuzz|Example)\w*)\s*\(", re.M)


@dataclass
class Violation:
    path: str
    test: str | None      # test function name, or None for file-level problems
    kind: str             # "changed" | "removed" | "file deleted" | "lines changed"

    def describe(self) -> str:
        if self.test:
            return f"`{self.test}` in `{self.path}` ({self.kind})"
        return f"`{self.path}` ({self.kind})"


# ----------------------------------------------------------------------------- extracting test functions
def _skip_rust_literal(src: str, i: int) -> int:
    """If a comment/string/char literal starts at i, return the index just after it; else i."""
    if src.startswith("//", i):
        j = src.find("\n", i)
        return len(src) if j == -1 else j
    if src.startswith("/*", i):
        j = src.find("*/", i + 2)
        return len(src) if j == -1 else j + 2
    m = re.match(r'b?r(#*)"', src[i:i + 40])
    if m:
        end = src.find('"' + m.group(1), i + m.end())
        return len(src) if end == -1 else end + 1 + len(m.group(1))
    if src[i] == '"' or src.startswith('b"', i):
        j = i + (2 if src[i] == "b" else 1)
        while j < len(src):
            if src[j] == "\\":
                j += 2
                continue
            if src[j] == '"':
                return j + 1
            j += 1
        return len(src)
    if src[i] == "'":
        m = re.match(r"'(?:\\(?:x[0-9a-fA-F]{2}|u\{[0-9a-fA-F]+\}|.)|[^\\'])'", src[i:i + 12])
        if m:                       # a char literal; a lifetime ('a) has no closing quote
            return i + m.end()
    return i


def _brace_body(src: str, start: int, skip: Callable[[str, int], int]) -> tuple[int, int] | None:
    """(open, close) of the first {...} block at or after `start`, skipping literals and comments."""
    i, depth, open_at = start, 0, -1
    while i < len(src):
        j = skip(src, i)
        if j != i:
            i = j
            continue
        c = src[i]
        if c == "{":
            if depth == 0:
                open_at = i
            depth += 1
        elif c == "}" and depth:
            depth -= 1
            if depth == 0:
                return open_at, i
        elif c == ";" and depth == 0:
            return None              # a declaration without a body
        i += 1
    return None


def _skip_go_literal(src: str, i: int) -> int:
    if src.startswith("//", i):
        j = src.find("\n", i)
        return len(src) if j == -1 else j
    if src.startswith("/*", i):
        j = src.find("*/", i + 2)
        return len(src) if j == -1 else j + 2
    if src[i] == "`":
        j = src.find("`", i + 1)
        return len(src) if j == -1 else j + 1
    if src[i] in "\"'":
        q, j = src[i], i + 1
        while j < len(src) and src[j] != q:
            j += 2 if src[j] == "\\" else 1
        return j + 1
    return i


def _rust_preamble_start(src: str, attr_start: int) -> int:
    """Start of the attribute / doc-comment lines directly above (and including) the `#[test]` line."""
    start = src.rfind("\n", 0, attr_start) + 1
    while start > 0:
        prev_start = src.rfind("\n", 0, start - 1) + 1
        line = src[prev_start:start].strip()
        if line.startswith(("#[", "///", "//")):
            start = prev_start
        else:
            break
    return start


def _rust_tests(src: str) -> dict[str, str]:
    tests: dict[str, str] = {}
    for m in _RUST_TEST_ATTR.finditer(src):
        fn = _RUST_FN.search(src, m.end())
        if not fn:
            continue
        span = _brace_body(src, fn.end(), _skip_rust_literal)
        if span:
            _add(tests, fn.group(1), src[_rust_preamble_start(src, m.start()):span[1] + 1])
    return tests


def _python_tests(src: str) -> dict[str, str]:
    tests: dict[str, str] = {}
    lines = src.splitlines()
    starts = {src[:m.start()].count("\n"): m for m in _PY_TEST.finditer(src)}
    for idx, m in starts.items():
        indent = len(m.group(1).expandtabs())
        end = idx + 1
        while end < len(lines):
            line = lines[end]
            if line.strip() and len(line) - len(line.lstrip()) <= indent and not line.lstrip().startswith(")"):
                break
            end += 1
        top = idx
        while top > 0 and lines[top - 1].strip().startswith("@"):      # decorators (pytest marks ...)
            top -= 1
        _add(tests, m.group(2), "\n".join(lines[top:end]))
    return tests


def _go_tests(src: str) -> dict[str, str]:
    tests: dict[str, str] = {}
    for m in _GO_TEST.finditer(src):
        span = _brace_body(src, m.end(), _skip_go_literal)
        if span:
            _add(tests, m.group(1), src[m.start():span[1] + 1])
    return tests


def _add(tests: dict[str, str], name: str, body: str) -> None:
    key, n = name, 2
    while key in tests:          # same name in two modules of one file
        key, n = f"{name}#{n}", n + 1
    tests[key] = body


EXTRACTORS: dict[str, Callable[[str], dict[str, str]]] = {".rs": _rust_tests, ".py": _python_tests, ".go": _go_tests}


def test_functions(path: str, src: str) -> dict[str, str] | None:
    """Test functions in a file, by name, or None if the language isn't understood."""
    extract = EXTRACTORS.get(PurePosixPath(path).suffix.lower())
    return extract(src) if extract else None


def _same(a: str, b: str) -> bool:
    return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


_SWITCHES_OFF = re.compile(
    r"#\[\s*(?:ignore|should_panic)|pytest\.mark\.(?:skip|xfail)|pytest\.(?:skip|xfail)\(|unittest\.(?:skip|expectedFailure)"
    r"|\.Skip(?:Now)?\(|\btodo!|\bunimplemented!|^return\b[^;]*;?$|^return$")
_ITEM_CHARS = re.compile(r"^[\w,.:\"'()\[\]<>&_\-]*$")


def _compact(line: str) -> str:
    return re.sub(r"\s+", "", line)


def _extends(old: str, new: str) -> bool:
    """`new` is `old` plus inserted list/argument items (no operator, no value changed, no word split)."""
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op != "insert":
            return False
        ins = new[j1:j2]
        if not _ITEM_CHARS.match(ins):
            return False
        if (i1 > 0 and old[i1 - 1].isalnum() and ins[0].isalnum()) or \
           (i1 < len(old) and old[i1].isalnum() and ins[-1].isalnum()):
            return False                    # would alter a word or number rather than add an item
    return True


def additive_problem(old: str, new: str) -> str | None:
    """None if `new` only adds to the test `old` (nothing it checked is lost), else what is wrong."""
    first = _additive_problem(old.splitlines(), new.splitlines())
    if first and "{" in old:        # brace languages: a formatter may have re-wrapped lines, so compare statements
        second = _additive_problem(_statements(old), _statements(new))
        return None if second is None else first
    return first


def _statements(src: str) -> list[str]:
    src = re.sub(r"//[^\n]*", "", src)
    return [p for p in re.split(r"(?<=[;{}])", re.sub(r"\s+", " ", src)) if p.strip()]


def _additive_problem(old_lines: list[str], new_lines: list[str]) -> str | None:
    o = [_compact(l) for l in old_lines if l.strip()]
    n_raw = [l.strip() for l in new_lines if l.strip()]
    n = [_compact(l) for l in n_raw]
    added: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, o, n, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op == "insert":
            added += n_raw[j1:j2]
        elif op == "replace" and (i2 - i1) == (j2 - j1) and all(_extends(o[i1 + k], n[j1 + k]) for k in range(i2 - i1)):
            added += n_raw[j1:j2]
        else:
            return "changed: existing lines were altered or removed, not just added to"
    for line in added:
        if _SWITCHES_OFF.search(line):
            return f"weakened: `{line[:60]}` can switch the test off"
    return None


def is_test_file(path: str, patterns: list[str]) -> bool:
    name = PurePosixPath(path).name
    return any(fnmatch(path, p) or fnmatch(name, p) for p in patterns)


# ----------------------------------------------------------------------------- the check
def protected_test_changes(
    root: Path,
    changed: list[tuple[str, str]],
    read_base: Callable[[str], str | None],
    patterns: list[str],
    additive: bool = False,
) -> list[Violation]:
    """Pre-existing tests that the workspace changed or removed.

    `changed`: (status, path) of files that differ from the base (A/M/D…, as `git diff --name-status`);
    `read_base(path)`: the file's content on the base, or None if it didn't exist there.
    """
    out: list[Violation] = []
    for status, path in changed:
        if status.startswith("A"):
            continue                                   # a new file can't change an existing test
        old = read_base(path)
        if old is None:
            continue
        new_file = Path(root) / path
        new = new_file.read_text(errors="replace") if new_file.is_file() else None
        old_tests = test_functions(path, old)
        if new is None:                                # deleted
            if is_test_file(path, patterns) or old_tests:
                out.append(Violation(path, None, "file deleted"))
            continue
        if old_tests is not None:
            new_tests = test_functions(path, new) or {}
            for name, body in old_tests.items():
                if name not in new_tests:
                    out.append(Violation(path, name.split("#")[0], "removed"))
                elif not _same(body, new_tests[name]):
                    why = additive_problem(body, new_tests[name]) if additive else "changed"
                    if why:
                        out.append(Violation(path, name.split("#")[0], why))
        elif is_test_file(path, patterns):             # language we don't parse: existing lines must stay
            old_lines = [l.strip() for l in old.splitlines() if l.strip()]
            new_lines = [l.strip() for l in new.splitlines() if l.strip()]
            sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
            if any(op in ("replace", "delete") for op, *_ in sm.get_opcodes()):
                out.append(Violation(path, None, "lines changed"))
    return out


TESTS_RULE = (
    "**Tests.** Tests that were added on this branch (they aren't on `{target}`) are yours: you may change or "
    "remove them, for example to address review findings. Tests that already exist on `{target}` are not: never "
    "change, weaken, skip or delete them. If one fails, fix the code. If you believe it is wrong, say so (in your "
    "reply or with `give_up`) and leave it unchanged. Adding new tests, also to existing test files, is always fine. "
    "This is checked when you finish."
)

TESTS_RULE_ADDITIVE = (
    "**Tests.** Tests that were added on this branch (they aren't on `{target}`) are yours: change them freely. "
    "Tests that already exist on `{target}` may only be *extended*, never reduced: you may add assertions, extra "
    "cases or extra items to an existing test's table or list (for example a new curve) when that covers what you "
    "are building, but every line they already have must stay as it is, and you must not skip, ignore, or add an "
    "early return to one. If an existing test fails, fix the code. If you believe it is wrong, say so (in your reply "
    "or with `give_up`) and leave it unchanged. Adding new tests, also to existing test files, is always fine. "
    "This is checked when you finish."
)

PROTECTED_TESTS_REFUSAL = (
    "Not finished: you changed tests that already exist on `{target}` in a way that isn't allowed:\n\n{items}\n\n"
    "{policy}"
    "Remove the offending edit (`git diff {base} -- <file>` shows your changes; `git checkout {base} -- <file>` "
    "restores a whole file, but also drops anything else you changed in it) and fix the code instead. "
    "If you believe one of these tests is wrong, say so in your summary and leave it unchanged."
)

POLICY_NOTE_ADDITIVE = (
    "Existing tests may be extended (more assertions, cases or list items) but every line they already have must "
    "stay, and nothing may skip or ignore them.\n\n"
)
