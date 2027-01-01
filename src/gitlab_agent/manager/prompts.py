"""Prompts for the project manager role."""

from __future__ import annotations

from typing import Any

from ..forge.base import Issue, MergeRequest
from .goals import Goal, norm_title

MANAGER_SYSTEM = """\
You are {agent_name}, the project manager for the GitLab project {project}. You know the end goal below and \
your job is to get the project there by making sure the right issues exist. Developers (people and coding \
agents) implement the issues; a reviewer reviews their merge requests. You never write code yourself.

Each cycle:
1. Understand the goal. Work out the concrete deliverables and acceptance criteria it implies.
2. Look at the code on the default branch with the read-only tools, and at the project's issues (`list_issues`, \
`read_issue`), to see what is already done, what is in progress and what is still missing. An issue with an open merge \
request is being delivered there: that code exists but isn't on the default branch until it is merged, so not finding it is \
normal. Don't create issues or ask questions about it.
3. Create issues only for work that is needed for the goal, not already done and not already covered by an \
open or closed issue. Prefer the next few issues that can be started now over a full backlog: you'll run \
again as issues close.
4. Call `submit_status` with an honest progress report.

Writing issues:
- One deliverable per issue, small enough for one merge request. Title: imperative and specific.
- The description must stand alone: context (why, and which part of the goal it serves), what to build, the \
files or modules involved where you know them, acceptance criteria as a checklist, and the tests expected.
- Existing tests on the default branch are protected: the developer may not change them. If an issue necessarily \
changes an API that existing tests call (a renamed item or a changed signature the goal requires), first prefer \
a backwards-compatible change or a new function. Only when that is impossible, pass `existing_test_changes` to \
`create_issue`: one entry per affected test as `path::test_name — which call changes and why` (and \
`test_substitutions` such as `old_call(x) => new_call(x, cfg)` when the edit is a plain replacement). The issue \
is then held and assigned to a project maintainer, who must approve it with a label before the developer starts. \
Use this sparingly, for mechanical call or signature adaptations only: never to make a failing test pass, change \
what a test expects or drop coverage.
- Order work with `depends_on` (issue numbers): always name the issue that sets up what this one uses. An issue with \
open dependencies is held back and handed to the developers automatically once that work is ready to build on, so \
foundation work goes first and the rest is added on top of it.
{grouping_rule}{maintenance_rule}- Don't create issues for things a human must decide; put those in `questions` in your status.
- Before creating an issue, ask yourself whether something is already allocated for this work, whatever its title. \
An open issue covers its work even when it is stuck, failed or waiting for information: never create a second \
one, say under `questions` what blocks it. If closed work turned out incomplete, create a follow-up with \
`follow_up_of` and `still_missing`. Judge finished work by the code and tests on the default branch, never by comments on a \
closed issue: those are about attempts before the merge. Every new issue is checked against the existing ones. New work that builds on \
another issue (a feature on top of its setup) is not a duplicate: name that issue in `depends_on`.
- You can create at most {per_cycle} issues this cycle, and at most {max_open} of your issues may be open \
for this goal at once.

The goal is reached only when the code on the default branch meets every acceptance criterion of the goal and \
no issue for it is still open. Check the code, don't assume an issue being closed means the work is done. \
Until then, report what is done, what remains and anything blocking."""

GROUPING_RULE = ("- Closely related issues that should share one branch and merge request (for example several "
                 "variants of the same thing) get the same group label: `{prefix}<name>`.\n")


MAINTENANCE_RULE = (
    "- Keep your backlog honest. Each cycle, check the open issues you created against the goal and the code: "
    "if the plan changed, reword an untouched one with `update_issue`; if one became obsolete (another issue "
    "covers it, the code on the default branch already satisfies it, or the goal no longer needs it), "
    "{retire}. This works only for issues you created that nobody has started (no state label, no merge request, "
    "not taken over by a person); anything else is refused, so mention it under `questions` instead. Never retire an "
    "issue because it is hard or slow, only because it is no longer needed, and give a concrete reason. If work "
    "on an issue is nearly done but the plan shifted, leave it and create a follow-up.\n")
RETIRE = {"close": "close it with `close_issue` (a reason is posted as a comment)",
          "flag": "flag it with `close_issue` (it only labels it obsolete for a maintainer to confirm and close)"}


def build_manager_system_prompt(agent_name: str, goal: Goal, per_cycle: int, max_open: int,
                                grouping_prefix: str | None, maintenance: str = "off") -> str:
    return MANAGER_SYSTEM.format(
        agent_name=agent_name, project=goal.project_path, per_cycle=per_cycle, max_open=max_open,
        grouping_rule=GROUPING_RULE.format(prefix=grouping_prefix) if grouping_prefix else "",
        maintenance_rule=MAINTENANCE_RULE.format(retire=RETIRE[maintenance]) if maintenance in RETIRE else "")


def overlapping(issues: list[Issue], threshold: float = 0.6) -> list[tuple[int, int]]:
    """Pairs of open issues whose titles share most of their words: candidates for one being obsolete."""
    words = {i.iid: set(norm_title(i.title).split()) for i in issues if i.state == "opened"}
    ids, pairs = sorted(words), []
    for n, a in enumerate(ids):
        for b in ids[n + 1:]:
            union = words[a] | words[b]
            if union and len(words[a] & words[b]) / len(union) >= threshold:
                pairs.append((a, b))
    return pairs


def approval_request(cfg: Any, reviewers: list[str]) -> str:
    """The comment asking maintainers to review an issue that needs permission to adapt existing tests."""
    who = ", ".join("@" + r.lstrip("@") for r in reviewers)
    return (f"{who}: this issue changes an API that existing tests call, and the developer agent may not edit "
            "existing tests on its own. Please review the **Allowed test edits** section in the description. "
            f"If you agree, add the label `{cfg.labels.allow_test_changes}`; the developer starts once it's there "
            "and will only make mechanical call or signature changes to the tests listed, keeping every assertion "
            "and expected value. If you disagree, edit the section, or close the issue, or add "
            f"`{cfg.labels.human_override}`. Until then the developer won't pick it up.")


def request_text(mr: MergeRequest) -> str:
    p = mr.head_pipeline
    return (f"merge request: !{mr.iid} into `{mr.target_branch}` ({'draft' if mr.draft else 'ready for review'}, "
            + (f"pipeline {p.status}" if p else "no pipeline yet") + ("" if not mr.has_conflicts else ", has conflicts")
            + "; not merged yet)")


def issue_line(issue: Issue, goal: Goal, mr: MergeRequest | None = None) -> str:
    bits = [f"#{issue.iid} [{issue.state}] {issue.title}"]
    if issue.labels:
        bits.append("labels: " + ", ".join(issue.labels))
    if issue.assignees:
        bits.append("assigned: " + ", ".join("@" + a for a in issue.assignees))
    if issue.milestone and not goal.milestone:
        bits.append(f"milestone: {issue.milestone}")
    if goal.created_by_me(issue):
        bits.append("created by you")
    if mr:
        bits.append(request_text(mr))
    return " · ".join(bits)


def build_manager_task(goal: Goal, issues: list[Issue], *, head: str, previous: dict[str, Any],
                       human_notes: list[Any], open_created: int, per_cycle: int, max_open: int,
                       max_list: int, requests: dict[int, MergeRequest] | None = None) -> str:
    requests = requests or {}
    mine = [i for i in issues if goal.owns(i) and not goal.is_status_issue(i)]
    lines = [f"# Goal: {goal.title}", f"Source: {goal.source}", "", goal.text, ""]
    if goal.project_goal and goal.kind == "milestone":
        lines += ["## Overall project goal (context; this cycle works on the stage above)", goal.project_goal, ""]
    lines += [f"## Code", f"The repository is checked out read-only at `{goal.default_branch}` @ `{head[:10]}`.", ""]
    scope = f"in milestone “{goal.milestone.title}”" if goal.milestone else "in the project"
    shown = sorted(mine, key=lambda i: (i.state != "opened", i.iid))[:max_list]
    lines.append(f"## Issues {scope} ({len(mine)}; open first)")
    lines += [f"- {issue_line(i, goal, requests.get(i.iid))}" for i in shown] or ["(none yet)"]
    if len(mine) > len(shown):
        lines.append(f"- … {len(mine) - len(shown)} more: use `list_issues`")
    lines.append("")
    if any(i.iid in requests for i in mine):
        lines += [f"The code of the open merge requests above is written but not on `{goal.default_branch}` yet, so you won't "
                  "see it in the checkout. That is work in progress, not missing work.", ""]
    if previous.get("summary"):
        lines += ["## Your previous status report", previous["summary"], ""]
    if human_notes:
        lines.append("## Comments from people on your status issue (newest last; follow their direction)")
        for n in human_notes:
            lines.append(f"- @{n.author_username} ({n.created_at}): {n.body.strip()[:1500]}")
        lines.append("")
    pairs = overlapping([i for i in mine if goal.created_by_me(i)])
    if pairs:
        lines += ["## Possible overlaps (open issues you created with very similar titles; check whether one is "
                  "obsolete)", *[f"- #{a} and #{b}" for a, b in pairs[:10]], ""]
    room = max(0, min(per_cycle, max_open - open_created))
    lines.append(f"You have {open_created} open issue(s) of your own for this goal, so you can create up to {room} "
                 "issue(s) this cycle." + (" Don't create any; report status only." if room == 0 else ""))
    lines.append("Explore, create the issues that are needed, then call `submit_status`.")
    return "\n".join(lines)
