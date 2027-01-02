"""New source files that the build never compiles, and existing ones it no longer does.

Cargo ignores a file that no `mod` line leads to, so its errors stay invisible and "all checks pass" says nothing about it.
Only Rust needs this: Go compiles whole directories, and a Python file without an import is often meant to be that way.
"""
from __future__ import annotations

import io
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

_COMMENT_OR_STR = re.compile(r'b?r(#*)".*?"\1|b?"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.S)
_MOD = re.compile(r"\bmod\s+(?:r#)?(\w+)\s*;")
_INLINE_MOD = re.compile(r"\bmod\s+\w+\s*\{")
_PATH = re.compile(r"#\[\s*path\s*=\s*\"([^\"]+)\"\s*\]")
_INCLUDE = re.compile(r"\binclude(?:_str|_bytes)?!\s*\(\s*\"([^\"]+)\"")
_TARGET_PATH = re.compile(r"^\s*path\s*=\s*\"([^\"]+\.rs)\"", re.M)


def _strip_comments(text: str) -> str:
    """Strip Rust // and /* */ comments while leaving string literals intact."""
    return _COMMENT_OR_STR.sub(lambda m: "" if m.group(0).startswith("/") else m.group(0), text)


def _git(workspace: Path, *args: str) -> list[str]:
    res = subprocess.run(["git", "-c", "core.quotepath=off", *args], cwd=workspace, capture_output=True, timeout=60)
    return [l for l in res.stdout.decode("utf-8", "replace").splitlines() if l] if res.returncode == 0 else []


def _remote_filter(workspace: Path) -> list[str]:
    if _git(workspace, "for-each-ref", "--format=%(refname)", "refs/remotes/origin"):
        return ["--not", "--remotes=origin"]
    if _git(workspace, "for-each-ref", "--format=%(refname)", "refs/remotes"):
        return ["--not", "--remotes"]
    return []


def _new_files(workspace: Path) -> list[str]:
    """Files this branch adds: untracked, staged, or in commits that no remote branch had when the work started."""
    names = _git(workspace, "ls-files", "-o", "--exclude-standard")
    names += _git(workspace, "diff", "--name-only", "--diff-filter=A", "HEAD")
    names += _git(workspace, "log", "--name-only", "--diff-filter=A", "--format=", "HEAD", *_remote_filter(workspace))
    return sorted({n for n in names if n.endswith(".rs") and (workspace / n).is_file()})


def _compiled(package: Path) -> set[Path]:
    """Every file that the package's crate roots lead to."""
    src = package / "src"
    roots = [src / "lib.rs", src / "main.rs", package / "build.rs", *(src / "bin").glob("*.rs"), *(src / "bin").glob("*/main.rs")]
    for folder in ("tests", "benches", "examples"):
        roots += [*(package / folder).glob("*.rs"), *(package / folder).glob("*/main.rs")]
    roots += [package / p for p in _TARGET_PATH.findall((package / "Cargo.toml").read_text("utf-8", "replace"))]
    crate_roots = {r.resolve() for r in roots if r.is_file()}
    seen: set[Path] = set()
    todo = list(crate_roots)
    while todo:
        file = todo.pop()
        if file in seen or not file.is_file():
            continue
        seen.add(file)
        text = _strip_comments(file.read_text("utf-8", "replace"))
        folder = file.parent if file in crate_roots or file.name == "mod.rs" else file.parent / file.stem
        for name in _MOD.findall(text):
            found = [folder / f"{name}.rs", folder / name / "mod.rs"]
            if _INLINE_MOD.search(text) and folder.is_dir():      # `mod a { mod b; }` is a/b.rs: any depth will do
                found += [*folder.rglob(f"{name}.rs"), *folder.rglob(f"{name}/mod.rs")]
            todo += [p.resolve() for p in found]
        for p in _PATH.findall(text):
            todo.append((folder / p).resolve())
            if folder != file.parent:
                todo.append((file.parent / p).resolve())
        todo += [(file.parent / p).resolve() for p in _INCLUDE.findall(text)]
    return seen


def _not_compiled(workspace: Path, names: list[str]) -> list[str]:
    """Those of the files under a package's src/ that no `mod` line leads to."""
    root = workspace.resolve()
    out, packages = [], {}
    for name in names:
        file = (root / name).resolve()
        package = next((d for d in file.parents if (d / "Cargo.toml").is_file() and (d == root or root in d.parents)), None)
        if package is None or package / "src" not in file.parents:
            continue
        if package not in packages:
            packages[package] = _compiled(package)
        if file not in packages[package]:
            out.append(name)
    return out


def not_built(workspace: Path) -> list[str]:
    """New Rust files that the build doesn't compile."""
    return _not_compiled(workspace, _new_files(workspace))


def dropped(workspace: Path) -> list[str]:
    """Rust files that the build compiled before this branch's work and no longer does, although they are still there."""
    if not _git(workspace, "ls-files", "--", "*.rs"):
        return []
    new = set(_new_files(workspace))
    now = _not_compiled(workspace, [n for n in _git(workspace, "ls-files", "--", "*.rs")
                                    if n not in new and (workspace / n).is_file()])
    if not now:
        return []
    rf = _remote_filter(workspace)
    own = _git(workspace, "rev-list", "HEAD", *rf) if rf else []
    base = f"{own[-1]}~1" if own else "HEAD"
    if not _git(workspace, "rev-parse", "--verify", "-q", base):
        return []
    res = subprocess.run(["git", "archive", base], cwd=workspace, capture_output=True, timeout=60)
    if res.returncode != 0:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(res.stdout)) as tar:
            wanted = [m for m in tar.getmembers() if m.isfile() and (m.name.endswith(".rs") or m.name.endswith("Cargo.toml"))]
            tar.extractall(tmp, members=wanted, filter="data")
        before = [n for n in now if (Path(tmp) / n).is_file()]
        never = set(_not_compiled(Path(tmp), before))
    return [n for n in before if n not in never]


def lost_mod_lines(workspace: Path) -> dict[str, list[str]]:
    """{file: the `mod` lines it had before this branch's work and has no more}"""
    rf = _remote_filter(workspace)
    own = _git(workspace, "rev-list", "HEAD", *rf) if rf else []
    bases = ["HEAD", *([f"{own[-1]}~1"] if own else [])]
    for base in bases:
        out = {}
        for name in _git(workspace, "diff", "--name-only", base, "--", "*.rs"):
            old = _git(workspace, "show", f"{base}:{name}")
            now = (workspace / name).read_text("utf-8", "replace") if (workspace / name).is_file() else ""
            have = set(_MOD.findall(_strip_comments(now)))
            if gone := [l.strip() for l in old if (m := _MOD.search(_strip_comments(l))) and m.group(1) not in have]:
                out[name] = gone
        if out:
            return out
    return {}


def _copy_of(workspace: Path, name: str) -> str:
    """Another source file with nearly the same lines, or ''."""
    def lines(file: str) -> set[str]:
        try:
            return {l.strip() for l in (workspace / file).read_text("utf-8", "replace").splitlines() if len(l.strip()) > 12}
        except OSError:
            return set()

    mine = lines(name)
    others = [n for n in _git(workspace, "ls-files", "-co", "--exclude-standard", "--", "*.rs") if n != name]
    return next((n for n in others if len(mine) >= 20 and len(mine & lines(n)) >= 0.9 * len(mine)), "")


def problem(workspace: Path) -> str:
    """What to tell the model about them, or ''."""
    try:
        files, gone = not_built(workspace), dropped(workspace)
        copies = [(f, c) for f in files[:20] if (c := _copy_of(workspace, f))]
    except (OSError, subprocess.SubprocessError, tarfile.TarError):
        return ""
    text = ""
    if gone:
        text = ("Your changes took files out of the build that were part of it before: " + ", ".join(f"`{f}`" for f in gone[:20])
                + ". Their code and tests no longer run, and `crate::` paths to them no longer exist. ")
        lost = lost_mod_lines(workspace)
        text += ("Put back the `mod` lines that lead to them, and keep everything else that is there: " + "; ".join(
            f"`{f}` lost " + ", ".join(f"`{l}`" for l in ls[:8]) + (f" (`git diff HEAD -- {f}` shows the change)" if (workspace / f).is_file()
                                                                       else " (the file itself is gone: `git checkout HEAD -- " + f + "`)")
            for f, ls in list(lost.items())[:5]) + ". " if lost else
            "Put the `mod` lines that lead to them back (`git diff HEAD` shows what was lost) and keep everything else that is there. ")
    if not files:
        return text.strip()
    if copies:
        text += "".join(f"`{f}` is nearly the same as `{c}`: if it's a leftover copy, delete one of the two and keep the other in "
                        "the build. " for f, c in copies)
    return text + ("These new files are not part of the build, so nothing in them was compiled, linted or tested, and the checks say "
            "nothing about them: " + ", ".join(f"`{f}`" for f in files[:20]) + ". Declare each one with a `mod` line in its "
            "parent module (for example `pub mod hash;` in `src/lib.rs`), or delete it if it isn't needed. Then run the "
            "checks again: errors that were hidden so far will show up.")
