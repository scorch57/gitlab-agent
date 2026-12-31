"""The code in a test file that its tests rely on: tables of expected values, helper functions, fixtures, types.

``shared_spans(path, src)`` finds these items so that test_guard can protect them like the tests themselves. A test
put back without the table it reads doesn't compile, and one with a rewritten table checks nothing.
"""

from __future__ import annotations

import ast
import re
from pathlib import PurePosixPath
from typing import Callable

_RUST_ITEM = re.compile(
    r"(?:pub(?:\s*\([^)]*\))?\s+)?(?:"
    r"(?P<value>const|static|type)\s+(?:mut\s+)?(?P<vname>\w+)\s*[:=<]"
    r"|(?:(?:const|async|unsafe|extern(?:\s*\"[^\"]*\")?)\s+)*fn\s+(?P<fn>\w+)"
    r"|(?:struct|enum|union|trait)\s+(?P<type>\w+)"
    r"|macro_rules!\s*(?P<macro>\w+)"
    r"|(?P<impl>impl\b[^{;]*)"
    r"|(?P<use>use\b|extern\s+crate\b)"
    r"|mod\s+(?P<mod>\w+)\s*(?=[{;]))")
_GO_ITEM = re.compile(r"^(?:func\s+(?P<recv>\([^)]*\)\s*)?(?P<fn>\w+)|(?P<kind>type|var|const)\s*(?:(?P<name>\w+)|\())", re.M)

Skip = Callable[[str, int], int]


def _item_end(src: str, i: int, skip: Skip, *, block: bool, newline: bool = False) -> int:
    """Index just after the item starting at i: its `;`, with `block` also its closing `}`, or its line end."""
    depth = 0
    while i < len(src):
        j = skip(src, i)
        if j != i:
            i = j
            continue
        c = src[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                return i
            if depth == 0 and c == "}" and block:
                return i + 1
        elif depth == 0 and c == ";":
            return i + 1
        elif depth == 0 and c == "\n" and newline:
            return i
        i += 1
    return len(src)


def _rust(src: str) -> list[tuple[str, int, int]]:
    from .test_guard import _rust_preamble_start, _skip_rust_literal as skip

    out: list[tuple[str, int, int]] = []

    def scan(i: int, end: int) -> None:
        while i < end:
            j = skip(src, i)
            if j != i:
                i = j
                continue
            c = src[i]
            if c in "([{":                               # an attribute or a macro call's body: not items
                i = max(_closing(src, i, skip), i + 1)
                continue
            m = _RUST_ITEM.match(src, i) if c.isalpha() and (i == 0 or not re.match(r"[\w#]", src[i - 1])) else None
            if not m:
                i += 1
                continue
            if m.group("mod"):
                if src[m.end():m.end() + 1] == "{":
                    close = _closing(src, m.end(), skip)
                    scan(m.end() + 1, close - 1)
                    i = close
                else:
                    i = m.end()
                continue
            stop = _item_end(src, i, skip, block=not (m.group("value") or m.group("use")))
            name = (m.group("vname") or m.group("fn") or m.group("type") or m.group("macro")
                    or " ".join((m.group("impl") or "").split()))
            if name:
                out.append((name, _rust_preamble_start(src, i), stop))
            i = max(stop, i + 1)

    scan(0, len(src))
    return out


def _closing(src: str, i: int, skip: Skip) -> int:
    """Index just after the bracket that closes the one at i."""
    depth = 0
    while i < len(src):
        j = skip(src, i)
        if j != i:
            i = j
            continue
        if src[i] in "([{":
            depth += 1
        elif src[i] in ")]}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(src)


def _go(src: str) -> list[tuple[str, int, int]]:
    from .test_guard import _skip_go_literal as skip

    out, at = [], 0
    for m in _GO_ITEM.finditer(src):
        if m.start() < at:
            continue
        at = _item_end(src, m.start(), skip, block=False, newline=True)
        name = " ".join(((m.group("recv") or "") + (m.group("fn") or m.group("name") or m.group("kind"))).split())
        out.append((name, m.start(), at))
    return out


def _python(src: str) -> list[tuple[str, int, int]] | None:
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return None
    offsets = [0]
    for line in src.split("\n"):
        offsets.append(offsets[-1] + len(line) + 1)
    out = []
    for node in tree.body:
        first = node.lineno
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            first = min([first, *(d.lineno for d in node.decorator_list)])
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name = node.target.id
        else:
            continue
        out.append((name, offsets[first - 1], offsets[node.end_lineno or first] - 1))
    return out


def shared_spans(path: str, src: str) -> list[tuple[str, int, int]] | None:
    """(name, start, end) of every top-level item, tests included (the caller leaves those out); None if the source
    can't be read, in which case nothing can be said about it."""
    finder = {".rs": _rust, ".go": _go, ".py": _python}.get(PurePosixPath(path).suffix.lower())
    return finder(src) if finder else None


def still_defined(path: str, src: str, name: str) -> bool:
    """Is `name` defined anywhere in `src`? Unbalanced brackets can hide an item from the scan above, and putting it
    back would then define it twice."""
    if PurePosixPath(path).suffix.lower() == ".py":
        return False                                     # parsed exactly
    if not re.fullmatch(r"\w+", name):                   # `impl X for Y`, a Go method
        return re.sub(r"\s+", "", name) in re.sub(r"\s+", "", src)
    return bool(re.search(rf"\b(?:const|static(?:\s+mut)?|type|fn|struct|enum|union|trait|func|var)\s+{name}\b"
                          rf"|macro_rules!\s*{name}\b", src))


def without_length(src: str) -> str:
    """A Rust array's declared length changes when a row is added to it: `[T; 13] =` -> `[T; N] =`."""
    return re.sub(r";\s*\d+\s*\]\s*=", "; N] =", src, count=1)
