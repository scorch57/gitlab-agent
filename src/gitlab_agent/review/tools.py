"""Reviewer-specific tools. The parsed diff is stored in ``ctx.state["diff"]`` by the worker."""

from __future__ import annotations

from ..agent.tools.base import Tool, ToolContext, ToolError, truncate
from .diff import ParsedDiff
from .prompts import changed_files_table

SUBMIT_REVIEW = "submit_review"


def _diff(ctx: ToolContext) -> ParsedDiff:
    diff = ctx.state.get("diff")
    if not isinstance(diff, ParsedDiff):
        raise ToolError("No diff is loaded for this review")
    return diff


def list_changed_files(ctx: ToolContext) -> str:
    return changed_files_table(_diff(ctx))


def get_mr_diff(ctx: ToolContext, path: str | None = None) -> str:
    diff = _diff(ctx)
    if path:
        f = diff.file(path)
        if not f:
            raise ToolError(f"{path} is not changed in this merge request. Use list_changed_files.")
        return truncate(f.text, ctx.max_output_chars)
    return truncate("\n".join(f.text for f in diff.files), ctx.max_output_chars)


def review_tools() -> list[Tool]:
    return [
        Tool("list_changed_files", "List files changed by the merge request with status and +/- line counts.",
             {"type": "object", "properties": {}, "required": []}, list_changed_files),
        Tool("get_mr_diff", "Show the merge request diff, for one file (path) or all files.",
             {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}, get_mr_diff),
    ]


SUBMIT_REVIEW_TOOL = Tool(
    name=SUBMIT_REVIEW,
    description=(
        "Submit your review. If `comments` and `general_concerns` are empty and no earlier finding is still open, "
        "the merge request is approved automatically, so include every real problem and nothing else. If you're "
        "asked to call it again, send only what's new: what you already submitted is kept."
    ),
    parameters={
        "type": "object",
        "properties": {
            "summary": {"type": "string", "description": "2-6 sentence overall assessment for the human reviewer"},
            "comments": {
                "type": "array",
                "description": "Faults on specific changed lines. Empty if you found none",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path (new path for renames)"},
                        "line": {"type": "integer", "description": "Line number in the new version of the file"},
                        "severity": {"type": "string", "enum": ["blocker", "major", "minor", "question"]},
                        "body": {"type": "string", "description": "What is wrong, in which case, and what to do about it. "
                                                                   "Never for what is right: put that in `summary`"},
                    },
                    "required": ["path", "line", "body"],
                },
            },
            "general_concerns": {
                "type": "array", "items": {"type": "string"},
                "description": "Concerns not tied to a single line",
            },
            "previous_findings": {
                "type": "array",
                "description": "Re-reviews: the status of each of your earlier findings listed in the task message",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "status": {"type": "string", "enum": ["fixed", "not_fixed", "obsolete"]},
                        "note": {"type": "string", "description": "One sentence: what you checked"},
                    },
                    "required": ["id", "status"],
                },
            },
        },
        "required": ["summary"],
    },
    handler=lambda ctx, **kw: "ok",
)
