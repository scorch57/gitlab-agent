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
* In test files, the shared code tests rely on (tables of expected values, helpers, fixtures) is compared the same
  way, see ``shared_test_code``. Without it a restored test doesn't compile, or checks made-up values.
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
from collections import Counter
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Callable

from .shared_test_code import shared_spans, still_defined, without_length

_SHARED = "shared:"          # key prefix of protected items that aren't tests
_RUST_TEST_ATTR = re.compile(r"#\[\s*(?:[\w:]+::)?(?:test|rstest|test_case|quickcheck)\b[^\]]*\]")
_RUST_FN = re.compile(r"\bfn\s+(\w+)")
_PY_TEST = re.compile(r"^([ \t]*)(?:async[ \t]+)?def[ \t]+(test\w*)[ \t]*\(", re.M)
_GO_TEST = re.compile(r"^func\s+((?:Test|Benchmark|Fuzz|Example)\w*)\s*\(", re.M)


@dataclass
class Violation:
    path: str
    test: str | None      # test function name, or None for file-level problems
    kind: str             # "changed" | "removed" | "file deleted" | "lines changed"
    key: str | None = None    # the test's key in the file (name, or name#2 for a repeated name)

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


def _rust_spans(src: str) -> list[tuple[str, int, int]]:
    out = []
    seen_ends: set[int] = set()
    for m in _RUST_TEST_ATTR.finditer(src):
        fn = _RUST_FN.search(src, m.end())
        if not fn:
            continue
        span = _brace_body(src, fn.end(), _skip_rust_literal)
        if span and span[1] not in seen_ends:
            seen_ends.add(span[1])
            out.append((fn.group(1), _rust_preamble_start(src, m.start()), span[1] + 1))
    return out


def _py_triple_quote_lines(text_lines: list[str]) -> set[int]:
    """Line indices that start inside an open triple-quoted string."""
    inside: set[int] = set()
    delim: str | None = None
    for idx, line in enumerate(text_lines):
        if delim is not None:
            inside.add(idx)
        i, n = 0, len(line)
        while i < n:
            if delim is not None:
                if line[i] == "\\":
                    i += 2
                    continue
                if line.startswith(delim, i):
                    delim = None
                    i += 3
                    continue
                i += 1
            else:
                ch = line[i]
                if ch == "#":
                    break
                if line.startswith('"""', i) or line.startswith("'''", i):
                    delim = line[i:i + 3]
                    i += 3
                    continue
                if ch in ('"', "'"):
                    i += 1
                    while i < n and line[i] != ch:
                        i += 2 if line[i] == "\\" else 1
                i += 1
    return inside


def _python_spans(src: str) -> list[tuple[str, int, int]]:
    out = []
    lines = src.splitlines(keepends=True)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    text_lines = [l.rstrip("\r\n") for l in lines]
    in_string = _py_triple_quote_lines(text_lines)
    starts = {src[:m.start()].count("\n"): m for m in _PY_TEST.finditer(src) if src[:m.start()].count("\n") not in in_string}
    for idx, m in starts.items():
        indent = len(m.group(1).expandtabs())
        end = idx + 1
        while end < len(text_lines):
            line = text_lines[end]
            if end not in in_string:
                lead = len(line[:len(line) - len(line.lstrip())].expandtabs())
                if line.strip() and lead <= indent and not line.lstrip().startswith(")"):
                    break
            end += 1
        while end > idx + 1 and not text_lines[end - 1].strip():      # trailing blank lines aren't the test's
            end -= 1
        top = idx
        while top > 0:                                                # single-line and multi-line decorators
            prev = text_lines[top - 1].strip()
            if prev.startswith("@"):
                top -= 1
            elif prev.endswith(")"):
                # Walk back to see if this closes a multi-line @decorator(...)
                depth, scan = 0, top - 1
                while scan >= 0:
                    s = text_lines[scan]
                    depth += s.count(")") - s.count("(")
                    if depth <= 0:
                        break
                    scan -= 1
                if scan >= 0 and text_lines[scan].strip().startswith("@"):
                    top = scan
                else:
                    break
            else:
                break
        out.append((m.group(2), offsets[top], offsets[end - 1] + len(text_lines[end - 1])))
    return out


def _go_spans(src: str) -> list[tuple[str, int, int]]:
    out = []
    for m in _GO_TEST.finditer(src):
        span = _brace_body(src, m.end(), _skip_go_literal)
        if span:
            out.append((m.group(1), m.start(), span[1] + 1))
    return out


def _add(tests: dict[str, str], name: str, body: str) -> None:
    key, n = name, 2
    while key in tests:          # same name in two modules of one file
        key, n = f"{name}#{n}", n + 1
    tests[key] = body


SPANNERS: dict[str, Callable[[str], list[tuple[str, int, int]]]] = {
    ".rs": _rust_spans, ".py": _python_spans, ".go": _go_spans}


def test_spans(path: str, src: str) -> dict[str, tuple[int, int]] | None:
    """Test functions in a file: key (name, or name#2 for a repeated name) -> (start, end) offsets; None if the
    language isn't understood. The span includes attributes / decorators above the function."""
    spanner = SPANNERS.get(PurePosixPath(path).suffix.lower())
    if not spanner:
        return None
    seen: dict[str, tuple[int, int]] = {}
    for name, a, b in spanner(src):
        key, n = name, 2
        while key in seen:
            key, n = f"{name}#{n}", n + 1
        seen[key] = (a, b)
    return seen


def test_functions(path: str, src: str) -> dict[str, str] | None:
    """Test functions in a file, by name, or None if the language isn't understood."""
    spans = test_spans(path, src)
    return None if spans is None else {k: src[a:b] for k, (a, b) in spans.items()}


def protected_spans(path: str, src: str, patterns: list[str]) -> dict[str, tuple[int, int]] | None:
    """`test_spans` plus, in a test file, the shared code beside the tests (keys start with ``shared:``), in file
    order. None if the language isn't understood."""
    spans = test_spans(path, src)
    if spans is None or not is_test_file(path, patterns):
        return spans
    tests = list(spans.values())
    for name, a, b in shared_spans(path, src) or []:
        if any(a < d and c < b for c, d in tests):
            continue                                   # a test, or a class of tests
        key, n = _SHARED + name, 2
        while key in spans:
            key, n = f"{_SHARED}{name}#{n}", n + 1
        spans[key] = (a, b)
    return dict(sorted(spans.items(), key=lambda kv: kv[1]))


def _name(key: str) -> str:
    return key.removeprefix(_SHARED).split("#")[0]


def _indent(src: str, at: int) -> int:
    return at - (src.rfind("\n", 0, at) + 1)


def _same(a: str, b: str) -> bool:
    return re.sub(r"\s+", "", a) == re.sub(r"\s+", "", b)


_SWITCHES_OFF = re.compile(
    r"#\[\s*(?:ignore|should_panic|cfg\s*\(\s*(?:any\s*\(\s*\)|false|not\s*\(\s*test\s*\)))"
    r"|pytest\.mark\.(?:skip|xfail)|pytest\.(?:skip|xfail)\(|unittest\.(?:skip|expectedFailure)"
    r"|\.Skip(?:Now)?\(|\btodo!|\bunimplemented!|^return\b[^;]*;?$|^return$"
    r"|\bif\s+(?:true|True|1)\b[^\n]*\breturn\b")
_ITEM_CHARS = re.compile(r"^[\w,.:\"'()\[\]<>&_\-]*$")


def _compact(line: str) -> str:
    return re.sub(r"\s+", "", line)


def _innermost_open(prefix: str) -> str:
    """The innermost bracket still open at the end of `prefix` ('' if none)."""
    stack: list[str] = []
    for ch in prefix:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}" and stack:
            stack.pop()
    return stack[-1] if stack else ""


def _in_string(prefix: str) -> bool:
    """Whether the end of `prefix` is inside a single- or double-quoted string literal."""
    quote: str | None = None
    i = 0
    while i < len(prefix):
        ch = prefix[i]
        if quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        i += 1
    return quote is not None


def _extends(old: str, new: str) -> bool:
    """`new` is `old` plus items inserted into a list / table literal (`[...]` or `{...}`): no operator, no value
    changed, no word split, and not into a call's arguments (adding an argument changes what is called)."""
    sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
    for op, i1, _i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        if op != "insert":
            return False
        ins = new[j1:j2]
        if not _ITEM_CHARS.match(ins) or _innermost_open(old[:i1]) not in ("[", "{") or _in_string(old[:i1]):
            return False
        if (i1 > 0 and (old[i1 - 1].isalnum() or old[i1 - 1] in "_.") and (ins[0].isalnum() or ins[0] in "_.-")) or \
           (i1 < len(old) and (old[i1].isalnum() or old[i1] in "_.") and (ins[-1].isalnum() or ins[-1] in "_.-")):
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


# ----------------------------------------------------------------------------- maintainer permission
PERMISSION_HEADING = "Allowed test edits"
_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
_CODE = r"`([^`]+)`"
_SUBST = re.compile(rf"^{_CODE}\s*(?:=>|->|→)\s*{_CODE}\s*$")
_SCOPE = re.compile(rf"^{_CODE}\s*(?:[—–:\-]+\s*(.*))?$")


@dataclass
class Permission:
    """What a maintainer allowed: existing tests that may be adapted to an API change, and how."""
    scope: list[tuple[str, str | None, str]] = field(default_factory=list)    # (path or "", test or None, reason)
    subs: list[tuple[str, str]] = field(default_factory=list)                 # code substitutions (old, new)

    def covers(self, path: str, test: str) -> bool:
        for p, t, _ in self.scope:
            if (not p or p == path or path.endswith("/" + p)) and (t is None or t == test):
                return True
        return False

    def touches(self, path: str) -> bool:
        """Does it cover any test in this file?"""
        return any(p and (p == path or path.endswith("/" + p)) for p, _, _ in self.scope)

    def merge(self, other: "Permission") -> "Permission":
        return Permission(self.scope + [x for x in other.scope if x not in self.scope],
                          self.subs + [x for x in other.subs if x not in self.subs])

    def describe(self) -> str:
        lines = [f"- `{p + '::' if p else ''}{t or '*'}`" + (f": {why}" if why else "") for p, t, why in self.scope]
        lines += [f"- `{a}` becomes `{b}`" for a, b in self.subs]
        return "\n".join(lines)


def parse_permission(description: str) -> Permission | None:
    """The `## Allowed test edits` section of an issue: bullets of `path::test` (or `path`, or `test`) with a reason,
    and optional substitutions written as `old` => `new`. None when the issue has no such section."""
    perm, inside = Permission(), False
    for line in (description or "").replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if re.match(r"^#{1,6}\s", stripped):
            inside = PERMISSION_HEADING.lower() in stripped.lower()
            continue
        if stripped == "---":
            inside = False
        if not inside:
            continue
        m = _BULLET.match(line)
        if not m:
            continue
        item = m.group(1).strip()
        sub = _SUBST.match(item)
        if sub:
            perm.subs.append((sub.group(1).strip(), sub.group(2).strip()))
            continue
        sc = _SCOPE.match(item)
        if sc:
            target = sc.group(1).strip()
            path, _, test = target.rpartition("::") if "::" in target else ("", "", target)
            if not path and ("/" in test or "." in test.split("/")[-1]):
                path, test = test, ""
            perm.scope.append((path, test or None, (sc.group(2) or "").strip()))
    return perm if perm.scope else None


def permission_section(entries: list[str], subs: list[str], label: str) -> str:
    """The `## Allowed test edits` section the manager writes into an issue that needs a maintainer's permission."""
    lines = [f"## {PERMISSION_HEADING} (needs maintainer approval)", "",
             f"A maintainer must add the label `{label}` before the developer starts. With it, the developer may adapt "
             "only the existing tests below to the API change this issue requires (new arguments, renamed items, "
             "changed signatures), keeping every assertion, expected value and input as it is. Review the list "
             "before approving; removing the label withdraws the permission.", ""]
    lines += [f"- `{e.split(' — ')[0].split(': ')[0].strip('` ')}`" + (f" — {e.split(' — ', 1)[1].strip()}"
                                                                    if " — " in e else "") for e in entries]
    if subs:
        pairs = [re.split(r"=>|→", x, maxsplit=1) if ("=>" in x or "→" in x) else x.split("->", 1) for x in subs]
        valid = [(a.strip("` "), b.strip("` ")) for p in pairs if len(p) == 2 for a, b in [p] if a.strip("` ") and b.strip("` ")]
        if valid:
            lines += ["", "Substitutions the developer will apply:"]
            lines += [f"- `{a}` => `{b}`" for a, b in valid]
    return "\n".join(lines)


_ASSERT_WORD = re.compile(r"\b(assert\w*|expect\w*|require\w*|ensure\w*|verify\w*|panic\w*)\b|\.(?:Error|Errorf|Fatal|Fatalf)\(|\bt\.(?:Error|Fatal)")
_STRING = re.compile(r'b?r?(#*)"(?:\\.|[^"\\])*"\1|\'(?:\\.|[^\'\\])\'')
_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\b0x[0-9a-fA-F_]+\b|\b\d[\d_]*(?:\.\d+)?\b|\b(?:true|false|True|False|None|nil|null)\b')
_OPERATOR = re.compile(r"\|\||&&|==|!=|<=|>=|<|>|(?<![\w)\]])!(?!=)|[+\-*/%]|\bnot\b|\bor\b|\band\b|\bis\b|\bin\b")


def _py_statements(src: str) -> list[str]:
    out, buf, depth = [], "", 0
    for line in src.splitlines():
        code = re.sub(r"#.*$", "", line).rstrip()
        if not code.strip():
            continue
        buf += " " + code.strip()
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth <= 0:
            out.append(buf.strip())
            buf, depth = "", 0
    if buf.strip():
        out.append(buf.strip())
    return out


def _stmts(src: str) -> list[str]:
    return _statements(src) if "{" in src else _py_statements(src)


def _signature(stmt: str) -> tuple | None:
    """What an assertion checks, ignoring the call it makes: its macro, the literals and the logic operators."""
    m = _ASSERT_WORD.search(stmt)
    if not m:
        return None
    name = (m.group(1) or m.group(0)).strip(".(")
    literals = sorted(_LITERAL.findall(stmt))
    bare = re.sub(r"\b\w+!", "", _STRING.sub('""', stmt))
    return name, tuple(literals), tuple(sorted(_OPERATOR.findall(bare)))


def _apply_subs(text: str, subs: list[tuple[str, str]]) -> str:
    for old, new in subs:
        compact = _compact(old)
        if compact:
            text = re.sub(r"\s*".join(re.escape(c) for c in compact), lambda _m, n=new: n, text)
    return text


def migration_problem(old: str, new: str, subs: list[tuple[str, str]], *, shared: bool = False) -> str | None:
    """None if `new` is `old` adapted to an API change without weakening it, else why not.

    Accepted: `new` is `old` after the declared substitutions (optionally extended as in additive_problem), or a
    rewrite in which every assertion survives with the same macro, expected literals and logic operators, no input
    literal is lost, and nothing switches the test off. Only call sites and signatures may differ. `shared` code
    needn't contain an assertion."""
    if subs:
        adapted = _apply_subs(old, subs)
        if _same(adapted, new) or additive_problem(adapted, new) is None:
            return None
    old_sigs = [s for s in map(_signature, _stmts(old)) if s]
    new_sigs = [s for s in map(_signature, _stmts(new)) if s]
    if not old_sigs and not shared:
        return "has no assertions to compare, so the edit can't be verified as mechanical"
    def same_check(a: tuple, b: tuple) -> bool:     # same macro and logic; every original literal kept (new ones may appear)
        return a[0] == b[0] and a[2] == b[2] and not (Counter(a[1]) - Counter(b[1]))

    it = iter(new_sigs)
    for sig in old_sigs:
        if not any(same_check(sig, cand) for cand in it):
            return (f"an assertion (`{sig[0]}` with {list(sig[1])}) was removed or changed; migration edits must keep "
                    "every assertion, its expected values and its logic")
    lost = Counter(_LITERAL.findall(_STRING.sub(lambda m: m.group(0), old))) - Counter(_LITERAL.findall(new))
    if lost:
        return f"literal value(s) {sorted(lost)} were dropped or changed; test inputs and expectations must stay"
    old_lines = {_compact(l) for l in old.splitlines()}
    for line in new.splitlines():
        if line.strip() and _compact(line) not in old_lines and _SWITCHES_OFF.search(line.strip()):
            return f"`{line.strip()[:60]}` can switch the test off"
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
    permit: "Permission | None" = None,
    permitted_out: list[tuple[str, str]] | None = None,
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
        old_spans = protected_spans(path, old, patterns)
        old_tests = None if old_spans is None else {k: old[a:b] for k, (a, b) in old_spans.items()}
        if new is None:                                # deleted
            if is_test_file(path, patterns) or old_tests:
                out.append(Violation(path, None, "file deleted"))
            continue
        if old_tests is not None:
            new_tests = {k: new[a:b] for k, (a, b) in (protected_spans(path, new, patterns) or {}).items()}
            readable = shared_spans(path, new) is not None
            for name, body in old_tests.items():
                shared = name.startswith(_SHARED)
                if shared and not readable:
                    continue
                if name not in new_tests:
                    if shared and still_defined(path, new, _name(name)):
                        continue
                    out.append(Violation(path, _name(name), "removed", name))
                elif not _same(body, new_tests[name]):
                    before, after = body, new_tests[name]
                    if shared:
                        before, after = without_length(before), without_length(after)
                    why = additive_problem(before, after) if additive else "changed"
                    # a permitted test may need the helper it calls adapted too
                    if why and permit and (permit.touches(path) if shared else permit.covers(path, _name(name))):
                        mig = migration_problem(body, new_tests[name], permit.subs, shared=shared)
                        if mig is None:
                            if permitted_out is not None:
                                permitted_out.append((path, _name(name)))
                            continue
                        why = f"not a mechanical API migration: {mig}"
                    if why:
                        out.append(Violation(path, _name(name), why, name))
        elif is_test_file(path, patterns):             # language we don't parse: existing lines must stay
            old_lines = [l.strip() for l in old.splitlines() if l.strip()]
            new_lines = [l.strip() for l in new.splitlines() if l.strip()]
            sm = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
            if any(op in ("replace", "delete") for op, *_ in sm.get_opcodes()):
                out.append(Violation(path, None, "lines changed"))
    return out


def restore_protected_tests(
    root: Path,
    changed: list[tuple[str, str]],
    read_base: Callable[[str], str | None],
    patterns: list[str],
    additive: bool = False,
    permit: "Permission | None" = None,
) -> list[str]:
    """Put pre-existing tests that were removed or changed back exactly as they are on the base.

    A removed test is re-inserted where it was (after the nearest earlier test that survives, else before the
    next one, else at the end of the file); a changed one is replaced by its original text; a deleted test file is
    brought back. Nothing else in a file is touched, so the agent's other work survives. Returns what was
    restored, as `path::test` strings. Violations that can't be repaired this way (a language whose tests aren't
    parsed) are left for the normal refusal."""
    restored: list[str] = []
    by_file: dict[str, list[Violation]] = {}
    for v in protected_test_changes(root, changed, read_base, patterns, additive=additive, permit=permit):
        by_file.setdefault(v.path, []).append(v)
    for path, violations in by_file.items():
        old = read_base(path)
        if old is None:
            continue
        target = Path(root) / path
        if any(v.kind == "file deleted" for v in violations):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(old)
            restored.append(f"{path} (whole file)")
            continue
        old_spans, new_text = protected_spans(path, old, patterns), target.read_text(errors="replace") if target.is_file() else None
        if old_spans is None or new_text is None:
            continue
        new_spans = protected_spans(path, new_text, patterns) or {}
        bad = {v.key for v in violations if v.key}
        order = list(old_spans)
        edits: list[tuple[int, int, int, str]] = []            # (start, end, seq, text)
        for seq, key in enumerate(order):
            if key not in bad:
                continue
            a, b = old_spans[key]
            body = old[a:b]
            if key in new_spans:                                # changed: swap the original back in
                edits.append((new_spans[key][0], new_spans[key][1], seq, body))
                continue
            level = _indent(old, a)
            near = [k for k in order if k in new_spans and (not key.startswith(_SHARED)
                                                            or _indent(new_text, new_spans[k][0]) == level)]
            before = next((k for k in reversed(order[:seq]) if k in near), None)
            after = next((k for k in order[seq + 1:] if k in near), None)
            if before:
                pos, text = new_spans[before][1], "\n\n" + body
            elif after:
                pos, text = new_spans[after][0], body + "\n\n"
            else:
                pos, text = len(new_text), ("" if new_text.endswith("\n\n") else "\n" if new_text.endswith("\n") else "\n\n") + body + "\n"
            edits.append((pos, pos, seq, text))
        if not edits:
            continue
        out, at = [], 0
        for start, end, _seq, text in sorted(edits, key=lambda e: (e[0], e[1], e[2])):
            if start < at:
                continue
            out += [new_text[at:start], text]
            at = end
        out.append(new_text[at:])
        target.write_text("".join(out))
        restored += [f"{path}::{_name(k)}" for k in order if k in bad]
    return restored


TESTS_RULE = (
    "**Tests.** Tests that were added on this branch (they aren't on `{target}`) are yours: you may change or "
    "remove them, for example to address review findings. Tests that already exist on `{target}` are not: never "
    "change, weaken, skip or delete them, or the tables, constants and helpers beside them in test files. If one fails, fix the code. If you believe it is wrong, say so (in your "
    "reply or with `give_up`) and leave it unchanged. Adding new tests, also to existing test files, is always fine. "
    "This is checked when you finish."
)

TESTS_RULE_ADDITIVE = (
    "**Tests.** Tests that were added on this branch (they aren't on `{target}`) are yours: change them freely. "
    "Tests that already exist on `{target}` may only be *extended*, never reduced: you may add assertions, extra "
    "cases or extra items to an existing test's table or list (for example a new curve) when that covers what you "
    "are building, but every line they already have must stay as it is, and you must not skip, ignore, or add an "
    "early return to one. The same goes for the tables, constants and helpers beside them in test files. If an existing test fails, fix the code. If you believe it is wrong, say so (in your reply "
    "or with `give_up`) and leave it unchanged. Adding new tests, also to existing test files, is always fine. "
    "This is checked when you finish."
)

RESTORED_NOTICE = (
    "Not finished yet: I put these tests that already exist on `{target}` back exactly as they are there, because "
    "you {what}:\n\n{items}\n\n"
    "This includes tables, constants and helpers the tests use. If you had moved or imported one under the same "
    "name, remove your version from the test file. "
    "Don't rewrite whole test files, and never remove or change an existing test; add new tests or extend the "
    "existing ones instead. Run the checks again and fix the code, not the tests, then call `finish` again. If you "
    "believe one of them is wrong, say so in your summary and leave it as it is."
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
