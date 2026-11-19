"""Example operator-written tools.

Any function decorated with @tool in a tasking `tools/*.py` file becomes available to the
model. The first argument is a ToolContext (workspace path, issue, a sandboxed `run`
helper, path resolution); the rest come from the model as keyword arguments.
"""

from gitlab_agent.sdk import ToolContext, ToolError, tool


@tool(
    description="List TODO/FIXME comments in the repository, optionally under a sub-path.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string", "description": "Sub-path to scan (default: repo root)"}},
        "required": [],
    },
)
def find_todos(ctx: ToolContext, path: str = ".") -> str:
    target = ctx.resolve(path)
    res = ctx.run(["rg", "--line-number", "--no-heading", "-e", r"\b(TODO|FIXME)\b", str(target)])
    if res.exit_code not in (0, 1):
        raise ToolError(res.output)
    return res.output.replace(str(ctx.workspace.resolve()) + "/", "") or "No TODO/FIXME comments found."


@tool(description="Show the issue this task is working on (reference, labels and URL).")
def current_issue(ctx: ToolContext) -> str:
    i = ctx.issue
    return f"{i.ref} - {i.title}\nlabels: {', '.join(i.labels) or '(none)'}\n{i.web_url}"
