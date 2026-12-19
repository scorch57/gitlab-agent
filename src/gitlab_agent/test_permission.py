"""A maintainer's permission to adapt existing tests to an API change (label + `## Allowed test edits` section).

The permission is granted by a person adding the label ``labels.allow_test_changes`` to the issue; what it covers is
written in the issue's ``Allowed test edits`` section (see :func:`gitlab_agent.agent.test_guard.parse_permission`).
Text alone grants nothing, and neither does the label without a scope. The check is made against the live issue, so
removing the label withdraws the permission immediately.
"""

from __future__ import annotations

import logging
from typing import Any

from .agent.test_guard import Permission, parse_permission

log = logging.getLogger(__name__)


def current_permission(forge: Any, issue: Any, label: str) -> Permission | None:
    """The permission in force on `issue`, or None."""
    try:
        live = forge.get_issue(issue.project_id, issue.iid)
        labels, description = live.labels, live.description
    except Exception:
        log.warning("Could not re-read %s to check test permissions; using what was fetched earlier", issue.ref,
                    exc_info=True)
        labels, description = issue.labels, issue.description
    if label not in labels:
        return None
    perm = parse_permission(description)
    if perm is None:
        log.warning("%s has the %s label but no 'Allowed test edits' section, so nothing is permitted", issue.ref, label)
    return perm


def permission_note(permitted: list[tuple[str, str]], label: str) -> str:
    """Merge request text listing existing tests that were edited under a maintainer's permission."""
    if not permitted:
        return ""
    items = "\n".join(f"- `{path}::{name}`" for path, name in sorted(set(permitted)))
    return (f"\n### Existing tests edited with a maintainer's permission (`{label}`)\n\n{items}\n\n"
            "Reviewers: check that each edit only adapts calls or signatures to the API change, and that every "
            "assertion and expected value is unchanged.\n")
