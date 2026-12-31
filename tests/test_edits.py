"""Edits whose old text differs from the file only in indentation (issue #25: the same edit refused 15 times)."""

from __future__ import annotations

import pytest

from gitlab_agent.agent.edits import indentation_match
from gitlab_agent.agent.tools.base import ToolContext, ToolError
from gitlab_agent.agent.tools.builtin import edit_file

from .test_references import INVENTED, book

BLOCK = "pub fn get(name: &str) -> Group {\n    match name {\n        _ => other(),\n    }\n}"
SRC = f"use x;\n\n{BLOCK}\n"
ADDED = "pub fn period() -> u8 {\n    1\n}"


def indent(text: str, by: str = "    ") -> str:
    return "\n".join(by + l if l else l for l in text.split("\n"))


def result(text: str, old: str, new: str) -> str | None:
    match = indentation_match(text, old, new)
    return match and match.result


def edit(tmp_path, text: str, old: str, new: str, **kw) -> tuple[str, str]:
    (tmp_path / "f").write_text(text)
    ctx = ToolContext(workspace=tmp_path, issue=None, env={}, command_timeout=5, max_output_chars=5000)
    try:
        out = edit_file(ctx, "f", old, new, **kw)
    except ToolError as exc:
        out = f"Error: {exc}"
    return out, (tmp_path / "f").read_text()


def test_wrong_first_line_is_fitted_to_the_file(tmp_path):
    out, text = edit(tmp_path, SRC, "    " + BLOCK, f"    {BLOCK}\n\n{ADDED}")
    assert text == f"use x;\n\n{BLOCK}\n\n{ADDED}\n"
    assert out.startswith("Edited f") and "re-indented" in out


def test_new_text_written_to_match_the_wrong_first_line_is_moved_as_a_whole():
    assert result(SRC, "    " + BLOCK, indent(f"{BLOCK}\n\n{ADDED}")) == f"use x;\n\n{BLOCK}\n\n{ADDED}\n"


@pytest.mark.parametrize("by", ["    ", "\t"])
def test_whole_block_off_by_the_same_amount(by):
    old, new = "if a:\n    b()", "if a:\n    c()\n\n    d()"
    if by == "\t":
        old, new = old.replace("    ", by), new.replace("    ", by)
    deep, flat = f"def f():\n{indent(old, by)}\n", f"{old}\nend\n"
    assert result(deep, old, new) == f"def f():\n{indent(new, by)}\n"
    assert result(flat, indent(old, by), indent(new, by)) == f"{new}\nend\n"


def test_mixed_indentation_in_the_new_text_is_refused_and_named(tmp_path):
    out, text = edit(tmp_path, SRC, "    " + BLOCK, f"{indent(BLOCK)}\n\n{ADDED}")
    assert text == SRC
    assert "line 1 of old_string starts with 4 space(s)" in out and "line 3 of the file starts with no indentation" in out


@pytest.mark.parametrize("replace_all", [False, True])
def test_several_places_are_refused(tmp_path, replace_all):
    src = "if a:\n  x()\n  y()\nif b:\n  x()\n  y()\n"
    out, text = edit(tmp_path, src, "   x()\n   y()", "   z()", replace_all=replace_all)
    assert text == src and "matches 2 places (lines 2, 5)" in out


@pytest.mark.parametrize("old,new", [("\tx()\n\ty()", "\tz()"),               # tabs against the file's spaces
                                     ("   x()\n   y()", "z()"),               # new text can't be moved that far
                                     ("  x()\n      y()", "  x()\n      z()")])  # a later line is off
def test_unclear_shift_changes_nothing(tmp_path, old, new):
    src = "if a:\n  x()\n  y()\n"
    out, text = edit(tmp_path, src, old, new)
    assert text == src and out.startswith("Error")


def test_other_differences_are_not_tolerated():
    assert indentation_match(SRC, "    " + BLOCK.replace("other", "another"), "x") is None
    assert indentation_match(SRC, "  \n", "x") is None


def test_repeating_an_applied_edit_does_not_add_it_twice(tmp_path):
    old, new = "    " + BLOCK, f"    {BLOCK}\n\n{ADDED}"
    _, once = edit(tmp_path, SRC, old, new)
    out, twice = edit(tmp_path, once, old, new)
    assert twice == once and "already in the file" in out


def test_trailing_newline_is_kept():
    assert result("a\n  b\nc\n", "    b\n", "    d\n") == "a\n  d\nc\n"


def test_values_guard_sees_the_reindented_edit(tmp_path):
    b = book(tmp_path)
    (tmp_path / "p.py").write_text(f'P = (\n  "{INVENTED[:120]}"\n)\n')
    old = f'    "{INVENTED[:120]}"\n)'
    problem, _ = b.prepare("edit_file", {"path": "p.py", "old_string": old,
                                         "new_string": f'    "{INVENTED[:120]}"\n  "{INVENTED[120:240]}"\n)'})
    assert problem and "240 digits" in problem
