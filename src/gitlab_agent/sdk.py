"""Stable import surface for operator-written tools in the tasking directory.

    from gitlab_agent.sdk import tool, ToolContext, ToolError
"""

from .agent.tools.base import CommandResult, Tool, ToolContext, ToolError, tool

__all__ = ["tool", "Tool", "ToolContext", "ToolError", "CommandResult"]
