"""One project-manager cycle for one goal: read-only checkout -> compare goal, code and issues -> create the
missing issues (guarded) -> update the goal's status issue."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..agent import DONE, TEXT_ONLY, AgentRunner, Control, Transcript, merge_tools
from ..agent.loop import TOOL_CALLING_PROBLEM
from ..agent.test_guard import permission_section
from ..agent.tools import Tool, ToolError, readonly_tools
from ..config import Config
from ..forge.base import Issue
from ..git_ops import GitIdentity, GitWorkspace
from ..learning import LearningStore
from ..llm import ToolCall
from ..state import StateStore
from ..tasking import project_dir_name, resolve_tasking
from .goals import Goal, ManagerState, created_marker, fingerprint, norm_title, now, status_marker
from .prompts import approval_request, build_manager_system_prompt, build_manager_task, issue_line
from .source import permission_reviewers

log = logging.getLogger(__name__)

PLANNED = "planned"        # cycle finished, goal not reached yet
REACHED = "reached"        # the goal is reached
PAUSED = "stopped"         # a human paused the manager for this goal
INCOMPLETE = "incomplete"  # the model never sent a status report
FAILED = "failed"

SUBMIT_STATUS = "submit_status"
SUBMIT_STATUS_TOOL = Tool(
    name=SUBMIT_STATUS,
    description="Finish the cycle with a progress report on the goal. Call it once, at the end.",
    parameters={"type": "object", "properties": {
        "summary": {"type": "string", "description": "Markdown: where the project stands against the goal"},
        "done": {"type": "array", "items": {"type": "string"},
                 "description": "Parts of the goal that are met by the code on the default branch"},
        "remaining": {"type": "array", "items": {"type": "string"},
                      "description": "Parts of the goal still to do (mention the issue covering each, if any)"},
        "questions": {"type": "array", "items": {"type": "string"},
                      "description": "Decisions or information you need from people"},
        "goal_reached": {"type": "boolean",
                         "description": "True only when every acceptance criterion is met and no issue is open"},
    }, "required": ["summary", "goal_reached"]},
    handler=lambda ctx, **kw: "",
)
LIST_ISSUES_SCHEMA = {"type": "object", "properties": {
    "state": {"type": "string", "enum": ["opened", "closed", "all"], "description": "Default: all"},
    "search": {"type": "string", "description": "Only issues whose title contains this text"},
    "whole_project": {"type": "boolean", "description": "Include issues outside this goal's milestone"},
}, "required": []}
READ_ISSUE_SCHEMA = {"type": "object", "properties": {"iid": {"type": "integer"}}, "required": ["iid"]}
CREATE_ISSUE_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"},
    "description": {"type": "string", "description": "Markdown: context, what to build, acceptance criteria, tests"},
    "labels": {"type": "array", "items": {"type": "string"}},
    "depends_on": {"type": "array", "items": {"type": "integer"},
                   "description": "Issue numbers that must be closed before this one can start"},
    "existing_test_changes": {"type": "array", "items": {"type": "string"},
                              "description": "Only if existing tests must be adapted to an API change this issue "
                                             "makes: one entry per test, `path::test_name — which call changes and "
                                             "why`. The issue is held for a maintainer's approval."},
    "test_substitutions": {"type": "array", "items": {"type": "string"},
                           "description": "Optional exact replacements for those tests: `old code => new code`"},
}, "required": ["title", "description"]}


@dataclass
class ManagerOutcome:
    status: str
    issue_ref: str                      # the goal's ref (CLI compatibility)
    mr_url: str | None = None
    workspace: Path | None = None
    detail: str = ""
    created: list[str] = field(default_factory=list)
    status_issue: str | None = None


class ManagerWorker:
    def __init__(self, config: Config, forge: Any, runner: AgentRunner, state: StateStore, source: Any = None):
        self.cfg = config
        self.forge = forge
        self.runner = runner
        self.state = state
        self.store = ManagerState(config.agent.state_dir / "manager.json")
        self.source = source

    def _redact(self, text: str) -> str:
        for secret in (self.cfg.gitlab.token.get_secret_value(), self.cfg.llm.api_key.get_secret_value()):
            if secret and len(secret) > 4:
                text = text.replace(secret, "****")
        return text

    def _assignee_ids(self) -> list[int]:
        if self.source is not None:
            return self.source.assignee_ids()
        return self.forge.user_ids(self.cfg.manager.assign_to) if self.cfg.manager.assign_to else []

    def _footer(self, iterations: int, usage: dict[str, int], model_text: str) -> str:
        bits = [f"🤖 {self.cfg.agent.name} (`{self.cfg.agent.instance_id}`) · project manager"]
        if model_text:
            bits.append(model_text)
        if iterations:
            bits.append(f"{iterations} iterations")
        tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        if tokens:
            bits.append(f"{tokens:,} tokens")
        return "<sub>" + " · ".join(bits) + "</sub>"

    # ------------------------------------------------------------------ entry point
    def process(self, goal: Goal, *, dry_run: bool = False) -> ManagerOutcome:
        log.info("Project manager cycle for %s: %s", goal.ref, goal.title)
        holder: dict[str, GitWorkspace] = {}
        try:
            outcome = self._cycle(goal, dry_run, holder)
        except Exception as exc:
            log.exception("Project manager cycle for %s failed", goal.ref)
            outcome = ManagerOutcome(FAILED, goal.ref, detail=self._redact(f"{type(exc).__name__}: {exc}"))
            if not dry_run:
                self.store.update(goal.state_key, last_run=now(), last_error=outcome.detail[-500:])
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Project manager cycle for %s: %s (%d issue(s) created)", goal.ref, outcome.status,
                 len(outcome.created))
        return outcome

    # ------------------------------------------------------------------ the cycle
    def _cycle(self, goal: Goal, dry_run: bool, holder: dict[str, GitWorkspace]) -> ManagerOutcome:
        cfg, m = self.cfg, self.cfg.manager
        issues = self.forge.list_project_issues(goal.project_id, state="all")
        status_issue = next((i for i in issues if goal.is_status_issue(i)), None)
        if status_issue and cfg.labels.human_override in status_issue.labels:
            return ManagerOutcome(PAUSED, goal.ref, detail="paused by a human on the status issue")
        me = self.forge.whoami()
        human_notes = []
        if status_issue:
            human_notes = [n for n in self.forge.load_notes(status_issue, 0)
                           if not n.system and n.author_username != me.username][-m.human_notes:] if m.human_notes else []

        host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
        gw = GitWorkspace(
            cfg.agent.workspace_dir / f"pm-{project_dir_name(goal.project_path)}-{goal.iid}-{int(time.time())}",
            branch_prefix=cfg.submission.branch_prefix,
            identity=GitIdentity(me.name or me.username, me.email or f"{me.username}@noreply.{host}"),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
            read_only=True,
        )
        holder["gw"] = gw
        gw.clone(goal.clone_url, goal.default_branch)
        head = gw.git("rev-parse", "HEAD").strip()

        tasking = resolve_tasking(cfg.agent.tasking_dir, goal, gw.path,
                                  cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None)
        tasking.learned = LearningStore(cfg).prompt_section("manager", goal.project_path)

        created: list[Issue] = []
        dropped_labels: set[str] = set()

        def open_created() -> int:
            return sum(1 for i in issues if i.state == "opened" and goal.created_by_me(i))

        # ---------------------------------------------------------- issue tools
        def list_issues(ctx: Any, state: str = "all", search: str = "", whole_project: bool = False) -> str:
            rows = [i for i in issues if (whole_project or goal.owns(i)) and not goal.is_status_issue(i)
                    and state in ("all", i.state) and search.lower() in i.title.lower()]
            if not rows:
                return "No matching issues."
            return "\n".join(issue_line(i, goal) for i in sorted(rows, key=lambda i: i.iid)[:300])

        def read_issue(ctx: Any, iid: int) -> str:
            issue = next((i for i in issues if i.iid == int(iid)), None)
            if issue is None:
                raise ToolError(f"There is no issue #{iid} in {goal.project_path}.")
            if issue.iid < 0:
                return f"#{issue.iid} would be created by you this cycle (dry run).\n\n{issue.description}"
            notes = self.forge.load_notes(issue, 10)
            out = [issue_line(issue, goal), f"URL: {issue.web_url}", "", (issue.description or "(no description)")[:6000]]
            if notes:
                out += ["", "## Latest comments"] + [f"- @{n.author_username}: {n.body.strip()[:800]}" for n in notes]
            return "\n".join(out)

        def create_issue(ctx: Any, title: str, description: str, labels: list[str] | None = None,
                         depends_on: list[int] | None = None, existing_test_changes: list[str] | None = None,
                         test_substitutions: list[str] | None = None) -> str:
            title, description = (title or "").strip(), (description or "").strip()
            if not title or len(title) > 200:
                raise ToolError("Give a specific title of at most 200 characters.")
            if len(description) < 80:
                raise ToolError("The description is too thin. Include context, what to build, acceptance "
                                "criteria and the tests expected.")
            if len(created) >= m.max_new_issues_per_cycle:
                raise ToolError(f"You've created the maximum of {m.max_new_issues_per_cycle} issue(s) for this "
                                f"cycle. Finish with `{SUBMIT_STATUS}`; list the rest under `remaining`.")
            if open_created() >= m.max_open_created_issues:
                raise ToolError(f"{open_created()} of your issues for this goal are still open (the limit is "
                                f"{m.max_open_created_issues}). Don't create more until some close; finish with "
                                f"`{SUBMIT_STATUS}`.")
            dup = next((i for i in issues if norm_title(i.title) == norm_title(title)), None)
            if dup:
                raise ToolError(f"Issue #{dup.iid} ({dup.state}) already has this title: {dup.title}. Don't "
                                "duplicate it; if closed work is incomplete, create a follow-up with a new title "
                                "that says what is missing.")
            deps = sorted({int(d) for d in (depends_on or [])})
            by_iid = {i.iid: i for i in issues}
            unknown = [d for d in deps if d not in by_iid]
            if unknown:
                raise ToolError("Unknown issue number(s) in depends_on: " + ", ".join(f"#{d}" for d in unknown))
            blocked = [d for d in deps if by_iid[d].state != "closed"]

            test_entries = [str(e).strip() for e in (existing_test_changes or []) if str(e).strip()]
            subs = [str(x).strip() for x in (test_substitutions or []) if str(x).strip()]
            if test_entries:
                bad = [e for e in test_entries if "::" not in e.split(" — ")[0].split(": ")[0]]
                if bad:
                    raise ToolError("Write each existing_test_changes entry as `path::test_name — which call changes "
                                    "and why`. Not understood: " + "; ".join(bad[:3]))
                if len(test_entries) > 10:
                    raise ToolError("At most 10 existing tests per issue; split the work.")
                if any("=>" not in x for x in subs):
                    raise ToolError("Write each test_substitutions entry as `old code => new code`.")
                description = f"{description}\n\n{permission_section(test_entries, subs, cfg.labels.allow_test_changes)}"
            kept = []
            protected = ("agent::", "agent-pm::")
            for label in labels or []:
                label = str(label).strip()
                if not label:
                    continue
                if (label.startswith(protected) or label == cfg.labels.human_override
                        or (m.allowed_labels and label not in m.allowed_labels
                            and not (cfg.grouping.mode != "off" and label.startswith(cfg.grouping.group_label_prefix)))):
                    dropped_labels.add(label)
                    continue
                kept.append(label)
            final_labels = list(dict.fromkeys([*m.labels, *kept, m.created_label]
                                              + ([m.blocked_label] if blocked else [])
                                              + ([cfg.labels.awaiting_test_permission] if test_entries else [])))
            assignees = [] if blocked else self._assignee_ids()
            reviewers: list[str] = []
            if test_entries and not blocked:
                reviewer_ids, reviewers = permission_reviewers(cfg, self.forge, goal.project_id)
                assignees = list(assignees) + [i for i in reviewer_ids if i not in assignees]
            dep_text = (" · starts after " + ", ".join(f"#{d}" for d in deps)) if deps else ""
            body = (f"{description}\n\n---\n<sub>Created by 🤖 {cfg.agent.name} (project manager) for the goal "
                    f"“{goal.title}”{dep_text}</sub>\n{created_marker(goal, deps)}")
            if dry_run:
                issue = Issue(project_id=goal.project_id, project_path=goal.project_path, iid=-(len(created) + 1),
                              title=title, description=body, labels=final_labels, web_url="", author_id=me.id, author_username=me.username,
                              milestone=goal.milestone.title if goal.milestone else "")
            else:
                issue = self.forge.create_issue(goal.project_id, title, self._redact(body), final_labels,
                                                milestone_id=goal.milestone.id if goal.milestone else None,
                                                assignee_ids=assignees or None)
                if goal.milestone and not issue.milestone:
                    issue.milestone = goal.milestone.title
            if test_entries and not blocked and not dry_run:
                try:
                    self.forge.comment(issue, approval_request(cfg, reviewers) if reviewers else
                                       "🤖 This issue needs a maintainer's approval to adapt existing tests, but I "
                                       "couldn't find a maintainer to assign. Please review the **Allowed test edits** "
                                       f"section and, if you agree, add the label `{cfg.labels.allow_test_changes}`.")
                except Exception:
                    log.exception("Could not ask for approval on %s", issue.ref)
            issues.append(issue)
            created.append(issue)
            transcript.write("issue_created", {"iid": issue.iid, "title": title, "labels": final_labels,
                                               "depends_on": deps, "blocked": blocked})
            note = f"Created #{issue.iid}: {title}"
            if blocked:
                note += (" — held back (unassigned, labelled " f"`{m.blocked_label}`) until "
                         + ", ".join(f"#{d}" for d in blocked) + " close; it's handed over automatically then.")
            elif m.assign_to:
                note += " — assigned to " + ", ".join("@" + u.lstrip("@") for u in m.assign_to)
            if test_entries:
                note += (f" — needs a maintainer's approval first (label `{cfg.labels.awaiting_test_permission}`"
                         + (f"; asked {', '.join('@' + r for r in reviewers)}" if reviewers else "") + "); the developer "
                         "won't start until it's approved.")
            if dropped_labels:
                note += ". Labels you may not set were dropped: " + ", ".join(sorted(dropped_labels))
            return note

        base = readonly_tools(False, cfg.runner.denied_command_patterns) + [
            Tool("list_issues", "List the project's issues (this goal's by default).", LIST_ISSUES_SCHEMA, list_issues),
            Tool("read_issue", "Read one issue: description and latest comments.", READ_ISSUE_SCHEMA, read_issue),
            Tool("create_issue", "Create an issue for work the goal still needs.", CREATE_ISSUE_SCHEMA, create_issue),
            SUBMIT_STATUS_TOOL,
        ]
        tools = merge_tools(base, tasking, {SUBMIT_STATUS, "create_issue", "list_issues", "read_issue"})
        report: dict[str, Any] = {}
        pushback = {"left": 2}

        def on_status(call: ToolCall) -> Control:
            args = call.arguments
            summary = str(args.get("summary") or "").strip()
            if not summary:
                return Control("The summary is empty. Describe where the project stands, then call it again.", False)
            if args.get("goal_reached"):
                still_open = [i for i in issues if goal.owns(i) and i.state == "opened" and not goal.is_status_issue(i)]
                if still_open and pushback["left"] > 0:
                    pushback["left"] -= 1
                    return Control("The goal can't be reached while issues for it are open: "
                                   + ", ".join(f"#{i.iid}" for i in still_open[:20])
                                   + ". Set goal_reached to false (or explain in the summary why those don't matter "
                                   "and leave goal_reached false for a human to decide).", False)
                if still_open:
                    args = {**args, "goal_reached": False}
            report.update(args, summary=summary)
            return Control("Status recorded.", True)

        transcript = Transcript(self.state.transcript_path(goal))
        transcript.write("start", {"role": "manager", "item": goal.ref, "head": head, "tools": list(tools),
                                   "tasking": tasking.describe()})
        previous = self.store.get(goal.state_key)
        system = "\n\n".join([build_manager_system_prompt(
            cfg.agent.name, goal, m.max_new_issues_per_cycle, m.max_open_created_issues,
            cfg.grouping.group_label_prefix if cfg.grouping.mode != "off" else None),
            *self._guidance(tasking)])
        task = build_manager_task(goal, issues, head=head, previous=previous, human_notes=human_notes,
                                  open_created=open_created(), per_cycle=m.max_new_issues_per_cycle,
                                  max_open=m.max_open_created_issues, max_list=m.max_issue_list)
        loop = self.runner.run_loop(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": task}],
            tools=tools, controls={SUBMIT_STATUS: on_status}, ctx=self.runner.make_context(gw.path, goal, tasking),
            transcript=transcript, max_iterations=tasking.max_iterations or m.max_iterations,
            model=tasking.model or m.model, temperature=tasking.temperature if tasking.temperature is not None
            else m.temperature,
            metadata={"agent": cfg.agent.name, "role": "manager", "instance": cfg.agent.instance_id,
                      "goal": goal.ref, "tags": [cfg.agent.name, "manager", goal.project_path]},
            user=f"{cfg.agent.name}:{goal.ref}",
            nudge=f"Continue with the tools, create any issues that are needed, then call `{SUBMIT_STATUS}`.",
        )

        refs = [f"#{i.iid}" for i in created]
        if not report:
            detail = loop.detail or f"model stopped without calling {SUBMIT_STATUS} ({loop.status})"
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                detail = TOOL_CALLING_PROBLEM
            if not dry_run:
                self.store.update(goal.state_key, last_run=now(), last_error=detail[-500:])
                if created:
                    self._post_status(goal, status_issue, {"summary": f"⚠️ This cycle ended without a status "
                                      f"report ({detail[:300]})."}, created, issues, head,
                                      self._footer(loop.iterations, loop.usage, loop.model_text))
            return ManagerOutcome(INCOMPLETE, goal.ref, detail=detail, created=refs)

        reached = bool(report.get("goal_reached"))
        footer = self._footer(loop.iterations, loop.usage, loop.model_text)
        status_ref = None
        if not dry_run:
            status_issue = self._post_status(goal, status_issue, report, created, issues, head, footer)
            status_ref = status_issue.ref if status_issue else None
            self._notify(goal, status_issue, report, previous, reached)
            fresh = self.forge.list_project_issues(goal.project_id, state="all")
            fresh_status = next((i for i in fresh if goal.is_status_issue(i)), None)
            self.store.update(goal.state_key, last_run=now(), fingerprint=fingerprint(goal, fresh, fresh_status),
                              status="reached" if reached else "active", summary=report["summary"][:4000],
                              questions=list(report.get("questions") or []), head=head, last_error="")
        transcript.write("result", {"status": REACHED if reached else PLANNED, "created": refs, "report": report})
        return ManagerOutcome(REACHED if reached else PLANNED, goal.ref, created=refs, status_issue=status_ref,
                              detail=report["summary"][:2000])

    @staticmethod
    def _guidance(tasking: Any) -> list[str]:
        from ..agent.prompts import guidance_sections
        return guidance_sections(tasking)

    # ------------------------------------------------------------------ status issue
    def _post_status(self, goal: Goal, status_issue: Issue | None, report: dict[str, Any], created: list[Issue],
                     issues: list[Issue], head: str, footer: str) -> Issue | None:
        m = self.cfg.manager
        reached = bool(report.get("goal_reached"))
        open_issues = [i for i in issues if goal.owns(i) and i.state == "opened" and not goal.is_status_issue(i)]

        def bullets(items: Any) -> str:
            items = [str(x).strip() for x in (items or []) if str(x).strip()]
            return "\n".join(f"- {x}" for x in items) if items else "_None._"

        body = "\n".join([
            f"# 🤖 Project status: {goal.title}",
            "",
            f"**Goal:** {goal.source} · **Code:** `{goal.default_branch}` @ `{head[:10]}` · "
            f"**Updated:** {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}",
            "",
            "### 🎉 Goal reached" if reached else "### 🚧 In progress",
            "",
            report.get("summary", ""),
            "", "## Done", bullets(report.get("done")),
            "", "## Remaining", bullets(report.get("remaining")),
            "", "## Open issues for this goal",
            "\n".join(f"- #{i.iid} {i.title}" + (f" ({', '.join(i.labels)})" if i.labels else "")
                      for i in open_issues) or "_None._",
            "", "## Created this cycle", "\n".join(f"- #{i.iid} {i.title}" for i in created) or "_None._",
            "", "## Questions for people", bullets(report.get("questions")),
            "", "---",
            f"Comment here to steer me (I read the latest comments every cycle). Add `{self.cfg.labels.human_override}` "
            "to this issue to pause me for this goal.",
            "", footer, status_marker(goal),
        ])
        body = self._redact(body)
        try:
            if status_issue:
                self.forge.update_issue_description(status_issue, body)
                return status_issue
            return self.forge.create_issue(goal.project_id, f"🤖 Project status: {goal.title}"[:200], body,
                                           [m.status_label],
                                           milestone_id=goal.milestone.id if goal.milestone else None)
        except Exception:
            log.exception("Could not update the status issue for %s", goal.ref)
            return status_issue

    def _notify(self, goal: Goal, status_issue: Issue | None, report: dict[str, Any], previous: dict[str, Any],
                reached: bool) -> None:
        """Comment (so people get notified) when the goal is first reached or there are new questions."""
        if not status_issue:
            return
        lines = []
        if reached and previous.get("status") != "reached":
            lines.append(f"🎉 The goal “{goal.title}” looks reached: the code on `{goal.default_branch}` meets it and "
                         "no issue for it is open. Please confirm; I'll look again if anything changes.")
        questions = [str(q).strip() for q in (report.get("questions") or []) if str(q).strip()]
        new = [q for q in questions if q not in (previous.get("questions") or [])]
        if new:
            lines.append("❓ I need input on:\n" + "\n".join(f"- {q}" for q in new))
        if lines:
            try:
                self.forge.comment(status_issue, self._redact("\n\n".join(lines)))
            except Exception:
                log.exception("Could not comment on %s", status_issue.ref)
