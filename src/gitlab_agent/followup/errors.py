"""Split CI and local check output into individual errors, and track working through them one at a time.

Used by follow-up rounds on a failed pipeline when ``followup.one_error_at_a_time`` is on: instead of
handing the model every log at once, it gets one error, fixes it, and `commit_fix` confirms the error
is gone (by re-running the tasking `verify` commands) before committing and handing out the next one.

Recognised formats (anything else falls back to the whole log):
* Rust / cargo diagnostics: ``error[E0308]: …`` / ``error: …`` blocks with a ``--> file:line:col`` location
  (clippy and ``-D warnings`` lints are tagged as lints)
* cargo test failures: ``---- name stdout ----`` blocks, or ``test name ... FAILED`` lines
* rustfmt ``--check`` diffs: ``Diff in path:line:`` / ``Diff in path at line N:`` (one item per file)
* gcc/clang-style ``path:line[:col]: error: …`` lines, and pytest ``FAILED path::test - msg`` lines
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath

_ANSI_RX = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_RUST_HEAD_RX = re.compile(r"^error(?:\[(?P<code>E\d{4})\])?: (?P<msg>.+)$")
_RUST_LOC_RX = re.compile(r"^\s*--> (?P<file>[^:\s]+):(?P<line>\d+)(?::\d+)?")
_RUST_SUMMARY_RX = re.compile(
    r"^error: (could not compile|aborting due to|process didn't exit successfully|test failed|"
    r"\d+ targets? failed|Recipe|failed to run custom build command|could not document)", re.I)
_LINT_RX = re.compile(r"clippy::|#\[(?:deny|forbid)\(|`-D [\w:-]+`|implied by `-D")
_TEST_BLOCK_RX = re.compile(r"^---- (?P<name>\S+) stdout ----$")
_TEST_LINE_RX = re.compile(r"^test (?P<name>\S+) \.\.\. FAILED$")
_PANIC_LOC_RX = re.compile(r"panicked at (?:'[^']*', )?(?P<file>[^:\s]+):(?P<line>\d+)")
_FMT_RX = re.compile(r"^Diff in (?P<file>.+?)(?::(?P<line>\d+):| at line (?P<line2>\d+):)\s*$")
_GCC_RX = re.compile(r"^(?P<file>[\w./\\-]+\.\w+):(?P<line>\d+)(?::\d+)?: (?:fatal )?error: (?P<msg>.+)$")
_PYTEST_SECTION_RX = re.compile(r"^_{3,} (?P<name>\S+) _{3,}$")
_PYTEST_RX = re.compile(r"^FAILED (?P<file>[\w./\\-]+\.py)::(?P<name>\S+)(?: - (?P<msg>.+))?$")
_MAX_ITEM_CHARS = 3000

COMPILE, LINT, TEST, FORMAT = "compile", "lint", "test", "format"


@dataclass
class ErrorItem:
    kind: str            # compile | lint | test | format
    headline: str        # one line, shown in the overview
    text: str            # the full block, shown when it's the current error
    file: str = ""       # as reported (may be an absolute CI path)
    line: int | None = None
    code: str = ""
    test_file: str = ""  # test source file when known (e.g. pytest FAILED file::name)

    @property
    def short_file(self) -> str:
        """Last two path components: matches `/builds/group/proj/src/lib.rs` with local `src/lib.rs`."""
        return "/".join(PurePosixPath(self.file.replace("\\", "/")).parts[-2:]) if self.file else ""

    @property
    def key(self) -> str:
        """Identity across CI and local runs: ignores line numbers, which shift as code is edited."""
        if self.kind == TEST:
            if self.test_file:
                short = "/".join(PurePosixPath(self.test_file.replace("\\", "/")).parts[-2:])
                return f"{TEST}|{short}|{self.code or self.headline}"
            return f"{TEST}|{self.code or self.headline}"   # a test is its name, wherever it panicked
        return "|".join((self.kind, self.code, self.headline if self.kind != FORMAT else "", self.short_file))

    @property
    def where(self) -> str:
        return f"{self.short_file}:{self.line}" if self.file and self.line else self.short_file


def _clip(text: str) -> str:
    text = text.strip("\n")
    return text if len(text) <= _MAX_ITEM_CHARS else text[:_MAX_ITEM_CHARS] + "\n... (truncated)"


def _test_name(raw: str) -> str:
    """`tests/test_x.py::TestA::test_b[1]` and `TestA.test_b[1]` both become `test_b[1]`."""
    if "[" in raw:
        head, params = raw.split("[", 1)
        return re.split(r"::|\.", head)[-1] + "[" + params
    return re.split(r"::|\.", raw)[-1]


def _is_fmt_boundary(line: str) -> bool:
    stripped = line.strip()
    return bool(
        _FMT_RX.match(stripped)
        or _RUST_HEAD_RX.match(stripped)
        or _TEST_BLOCK_RX.match(stripped)
        or _TEST_LINE_RX.match(stripped)
        or _GCC_RX.match(stripped)
        or _PYTEST_SECTION_RX.match(stripped)
        or _PYTEST_RX.match(stripped)
        or line.startswith(("warning:", "running ", "test result:", "=====", "ERROR: "))
    )


def split_errors(log: str) -> list[ErrorItem]:
    """Individual errors in `log`, in order of appearance, without duplicates."""
    lines = [_ANSI_RX.sub("", l).rstrip("\r") for l in (log or "").splitlines()]
    items: list[ErrorItem] = []
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        m = _RUST_HEAD_RX.match(stripped)
        if m and not _RUST_SUMMARY_RX.match(stripped):
            block = [line]
            j = i + 1
            while j < n and lines[j].strip() and not _RUST_HEAD_RX.match(lines[j].strip()) \
                    and not lines[j].startswith(("warning:", "test ", "running ", "----")):
                block.append(lines[j])
                j += 1
            text = "\n".join(block)
            loc = next((_RUST_LOC_RX.match(b) for b in block if _RUST_LOC_RX.match(b)), None)
            items.append(ErrorItem(kind=LINT if _LINT_RX.search(text) else COMPILE, headline=m.group("msg").strip(),
                                   text=_clip(text), file=loc.group("file") if loc else "",
                                   line=int(loc.group("line")) if loc else None, code=m.group("code") or ""))
            i = j
            continue

        m = _TEST_BLOCK_RX.match(stripped)
        if m:
            block = [line]
            j = i + 1
            while j < n and not _TEST_BLOCK_RX.match(lines[j].strip()) \
                    and lines[j].strip() != "failures:" and not lines[j].startswith("test result:"):
                block.append(lines[j])
                j += 1
            text = "\n".join(block)
            panic = _PANIC_LOC_RX.search(text)
            items.append(ErrorItem(kind=TEST, headline=f"test `{m.group('name')}` failed", text=_clip(text),
                                   file=panic.group("file") if panic else "",
                                   line=int(panic.group("line")) if panic else None, code=m.group("name")))
            i = j
            continue

        m = _TEST_LINE_RX.match(stripped)
        if m:
            items.append(ErrorItem(kind=TEST, headline=f"test `{m.group('name')}` failed", text=stripped,
                                   code=m.group("name")))
            i += 1
            continue

        m = _FMT_RX.match(stripped)
        if m:
            block = [line]
            j = i + 1
            while j < n and not _is_fmt_boundary(lines[j]):
                if not lines[j].strip() and j + 1 < n and not re.match(r"^(?:\d+|[+-]| )", lines[j + 1]):
                    break
                block.append(lines[j])
                j += 1
            items.append(ErrorItem(kind=FORMAT, headline="formatting differs from rustfmt/formatter output",
                                   text=_clip("\n".join(block)), file=m.group("file"),
                                   line=int(m.group("line") or m.group("line2"))))
            i = j
            continue

        m = _GCC_RX.match(stripped) or None
        if m:
            items.append(ErrorItem(kind=COMPILE, headline=m.group("msg").strip(), text=stripped,
                                   file=m.group("file"), line=int(m.group("line"))))
            i += 1
            continue

        m = _PYTEST_SECTION_RX.match(stripped)
        if m:
            block = [line]
            j = i + 1
            while j < n and not _PYTEST_SECTION_RX.match(lines[j].strip()) and not lines[j].startswith("====="):
                block.append(lines[j])
                j += 1
            name = _test_name(m.group("name"))
            items.append(ErrorItem(kind=TEST, headline=f"test `{name}` failed", text=_clip("\n".join(block)),
                                   code=name))
            i = j
            continue

        m = _PYTEST_RX.match(stripped)
        if m:
            context = []
            k = i - 1
            while k >= 0 and len(context) < 15 and lines[k].startswith(("E ", ">", "    ")):
                context.insert(0, lines[k])
                k -= 1
            name = _test_name(m.group("name"))
            items.append(ErrorItem(kind=TEST, headline=f"test `{name}` failed"
                                   + (f": {m.group('msg')}" if m.group("msg") else ""),
                                   text="\n".join(context + [stripped]), file=m.group("file"),
                                   code=name, test_file=m.group("file")))
            i += 1
            continue
        i += 1

    # A test with both a stdout block and a FAILED line, or the same compile error from two jobs: keep the first.
    seen: dict[str, ErrorItem] = {}
    for item in items:
        if item.kind == TEST and item.test_file:
            unscoped_key = f"{TEST}|{item.code or item.headline}"
            if unscoped_key in seen and not seen[unscoped_key].test_file:
                prev = seen.pop(unscoped_key)
                if len(prev.text) > len(item.text):
                    item.text = prev.text
                seen[item.key] = item
                continue
        if item.key not in seen:
            seen[item.key] = item
        elif item.kind == FORMAT:                  # one error per file, with every place in it
            kept = seen[item.key]
            if item.text not in kept.text:
                kept.text = _clip(kept.text + "\n" + item.text)
        elif item.kind == TEST and len(item.text) > len(seen[item.key].text):
            kept = seen[item.key]  # prefer the detailed stdout block over the one-line `... FAILED` summary
            kept.text, kept.file, kept.line = item.text, item.file or kept.file, item.line or kept.line
    return list(seen.values())


# ----------------------------------------------------------------------------- tracking a round
PENDING, FIXED, SKIPPED = "pending", "fixed", "skipped"


@dataclass
class TrackedError:
    item: ErrorItem
    status: str = PENDING
    note: str = ""        # commit sha (fixed) or reason (skipped)
    found_locally: bool = False  # appeared during the round (masked in CI by earlier errors)
    confirmed: bool = True       # fixed: the checks ran and no longer show it (False: committed, nothing checked it)


@dataclass
class ErrorTracker:
    errors: list[TrackedError]
    max_fixes: int = 0                       # per round; 0 = no limit
    commits: list[str] = field(default_factory=list)

    @classmethod
    def from_logs(cls, logs: list[str], max_fixes: int = 0) -> ErrorTracker | None:
        items = split_errors("\n".join(logs))
        return cls([TrackedError(i) for i in items], max_fixes) if items else None

    # -------------------------------------------------------------- state
    @property
    def current(self) -> TrackedError | None:
        return next((e for e in self.errors if e.status == PENDING), None)

    @property
    def fixed(self) -> list[TrackedError]:
        return [e for e in self.errors if e.status == FIXED]

    @property
    def confirmed(self) -> list[TrackedError]:
        return [e for e in self.fixed if e.confirmed]

    @property
    def skipped(self) -> list[TrackedError]:
        return [e for e in self.errors if e.status == SKIPPED]

    @property
    def pending(self) -> list[TrackedError]:
        return [e for e in self.errors if e.status == PENDING]

    @property
    def limit_reached(self) -> bool:
        return bool(self.max_fixes) and len(self.fixed) >= self.max_fixes

    def position(self, e: TrackedError) -> str:
        return f"{self.errors.index(e) + 1} of {len(self.errors)}"

    # -------------------------------------------------------------- rendering
    def render_current(self) -> str:
        e = self.current
        if e is None:
            return "No errors left to work on."
        where = f" in `{e.item.where}`" if e.item.where else ""
        origin = " (found by the local checks after earlier fixes)" if e.found_locally else ""
        return (f"### Current error: {self.position(e)}{origin}\n**{e.item.kind}**{where}: {e.item.headline}\n\n"
                f"```\n{e.item.text}\n```")

    def render_overview(self) -> str:
        mark = {FIXED: "[fixed]", SKIPPED: "[skipped]", PENDING: "[ ]"}
        rows = []
        for idx, e in enumerate(self.errors, 1):
            where = f" `{e.item.where}`" if e.item.where else ""
            arrow = "  <- current" if e is self.current else ""
            shown = "[changed, not checked]" if e.status == FIXED and not e.confirmed else mark[e.status]
            rows.append(f"{idx}. {shown} {e.item.kind}{where}: {e.item.headline[:160]}{arrow}")
        return "\n".join(rows)

    def render_summary(self) -> str:
        """For the merge request note."""
        unsure = len(self.fixed) - len(self.confirmed)
        parts = [f"**Pipeline errors:** fixed {len(self.confirmed)} of {len(self.errors)}"
                 + (f", changed the code for {unsure} more that I couldn't check here (the new pipeline will tell)"
                    if unsure else "")
                 + (f", skipped {len(self.skipped)}" if self.skipped else "")
                 + (f", {len(self.pending)} still to do" if self.pending else "") + "."]
        for e in self.errors:
            where = f" `{e.item.where}`" if e.item.where else ""
            status = {FIXED: f"✅ fixed in {e.note[:8]}" if e.confirmed else f"🔧 changed in {e.note[:8]}, not checked", SKIPPED: f"⏭️ skipped: {e.note}", PENDING: "⬜ not yet"}[e.status]
            parts.append(f"- {status} — {e.item.kind}{where}: {e.item.headline[:200]}")
        return "\n".join(parts)

    # -------------------------------------------------------------- transitions
    def still_present(self, local: list[ErrorItem]) -> bool:
        cur = self.current
        return cur is not None and any(i.key == cur.item.key for i in local)

    def introduced(self, local: list[ErrorItem], changed_files: list[str]) -> list[ErrorItem]:
        """New compile errors in files the agent changed: most likely caused by the fix (e.g. a syntax error,
        which would also hide the original error). New lints/tests elsewhere were usually masked before."""
        known = {e.item.key for e in self.errors}
        changed = {"/".join(PurePosixPath(f).parts[-2:]) for f in changed_files}
        return [i for i in local if i.key not in known and i.kind == COMPILE and i.short_file in changed]

    def add_new(self, local: list[ErrorItem]) -> list[ErrorItem]:
        known = {e.item.key for e in self.errors}
        new = [i for i in local if i.key not in known]
        self.errors.extend(TrackedError(i, found_locally=True) for i in new)
        return new

    def resolve_gone(self, local: list[ErrorItem]) -> list[TrackedError]:
        """Pending errors (other than the current one) that the local checks no longer show; fixed as a side effect."""
        present = {i.key for i in local}
        cur = self.current
        return [e for e in self.pending if e is not cur and e.item.key not in present]

    def mark_fixed(self, sha: str, also: list[TrackedError] = (), confirmed: bool = True) -> None:
        cur = self.current
        if cur:
            cur.status, cur.note, cur.confirmed = FIXED, sha, confirmed
        for e in also:
            e.status, e.note = FIXED, sha
        if sha not in self.commits:
            self.commits.append(sha)

    def skip(self, reason: str) -> None:
        cur = self.current
        if cur:
            cur.status, cur.note = SKIPPED, reason.strip() or "no reason given"
