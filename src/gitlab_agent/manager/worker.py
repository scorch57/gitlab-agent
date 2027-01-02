"""One project-manager cycle for one goal: read-only checkout -> compare goal, code and issues -> create the
missing issues (guarded) -> update the goal's status issue."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..agent import ERROR, TEXT_ONLY, AgentRunner, Control, Transcript, merge_tools
from ..agent.loop import TOOL_CALLING_PROBLEM
from ..agent.references import FETCH, ReferenceBook
from ..agent.test_guard import permission_section
from ..agent.tools import Tool, ToolError, readonly_tools
from ..checks import ISSUE_ADVANCES, run_check
from ..config import Config
from ..decisions import Decider
from ..forge.base import Issue, MergeRequest
from ..git_ops import GitIdentity, GitWorkspace
from ..grouping import implements, stacking_on
from ..learning import LearningStore
from ..llm import ToolCall
from ..spending import is_spent
from ..state import StateStore
from ..model_select import apply_selection
from ..tasking import project_dir_name, resolve_tasking
from ..review import proof
from . import answers
from .answers import Question
from .duplicates import (DuplicateCheck, DuplicateReview, NoAnswer, duplicate_comment, find_original, linked_mr,
                         refusal)
from .goals import (STATUS_RX, Goal, ManagerState, created_marker, depends_on as issue_deps, fingerprint, last_marker, norm_title, now,
                    status_marker, without_footer)
from .prompts import approval_request, build_manager_system_prompt, build_manager_task, issue_line
from .source import permission_reviewers

log = logging.getLogger(__name__)

PLANNED = "planned"        # cycle finished, goal not reached yet
REACHED = "reached"        # the goal is reached
PAUSED = "stopped"         # a human paused the manager for this goal
INCOMPLETE = "incomplete"  # the model never sent a status report
FAILED = "failed"
ANSWERED = "answered"      # answered a developer question
LEFT = "left_to_people"    # a question that a person has to answer
DUPLICATE = "duplicate"    # closed an issue that an older one covers
FLAGGED = "flagged"        # labelled one as a duplicate, but left it open
UNIQUE = "not_a_duplicate"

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
UPDATE_ISSUE_SCHEMA = {"type": "object", "properties": {
    "iid": {"type": "integer"},
    "title": {"type": "string", "description": "New title (omit to keep it)"},
    "description": {"type": "string", "description": "The complete new description (omit to keep it). Replaces "
                    "the old text, so include everything that still applies."},
    "reason": {"type": "string", "description": "Why the issue changes; posted as a comment"},
}, "required": ["iid", "reason"]}
CLOSE_ISSUE_SCHEMA = {"type": "object", "properties": {
    "iid": {"type": "integer"},
    "reason": {"type": "string", "description": "Why the issue is obsolete: superseded by #N, already satisfied by "
               "the code on the default branch (name the file), or no longer needed for the goal"},
}, "required": ["iid", "reason"]}
CREATE_ISSUE_SCHEMA = {"type": "object", "properties": {
    "title": {"type": "string"},
    "description": {"type": "string", "description": "Markdown: context, what to build, acceptance criteria, tests"},
    "labels": {"type": "array", "items": {"type": "string"}},
    "depends_on": {"type": "array", "items": {"type": "integer"},
                   "description": "Issue numbers whose work this one builds on; it starts after them"},
    "follow_up_of": {"type": "integer", "description": "Only when a closed issue covered this work but left "
                     "something out: that issue's number"},
    "still_missing": {"type": "string", "description": "With follow_up_of: exactly what is still missing on the "
                      "default branch, and in which file"},
    "existing_test_changes": {"type": "array", "items": {"type": "string"},
                              "description": "Only if existing tests must be adapted to an API change this issue "
                                             "makes: one entry per test, `path::test_name — which call changes and "
                                             "why`. The issue is held for a maintainer's approval."},
    "test_substitutions": {"type": "array", "items": {"type": "string"},
                           "description": "Optional exact replacements for those tests: `old code => new code`"},
}, "required": ["title", "description"]}


# An issue that says finished code is wrong: the developer would change that code, so the fault has to be real.
FIX_TITLE = re.compile(r"(?i)^\W*(?:bug\s*)?(?:re-?)?(?:fix|correct|repair|debug|resolve)\b")

ISSUE_CLAIM = "to move the goal forward without duplicating open or finished work"
ISSUE_ADVICE = ("Look at the goal and the existing issues again (`list_issues`), then either rework it into a specific, "
                "needed step that no open or closed issue already covers and call `create_issue` again, or leave it "
                "out if it isn't needed.")


def new_issue_input(goal: Goal, title: str, description: str, issues: list[Issue]) -> str:
    """What the goal check judges: the goal, the issues that exist, and the proposed issue."""
    lines = [f"# Goal: {goal.title}", "", (goal.text or "")[:6000]]
    if goal.project_goal:
        lines += ["", "## The overall project goal", "", goal.project_goal[:3000]]
    existing = [i for i in issues if goal.owns(i) and not goal.is_status_issue(i)]
    lines += ["", "# Existing issues for this goal"]
    lines += [f"- #{i.iid} ({i.state}): {i.title}" for i in sorted(existing, key=lambda i: i.iid)[-200:]] or ["(none)"]
    lines += ["", f"# The proposed new issue: {title}", "", description]
    return "\n".join(lines)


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
        self.decider = Decider(config, getattr(runner, "llm", None))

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
    def process(self, goal: Goal | Question | DuplicateReview, *, dry_run: bool = False) -> ManagerOutcome:
        if isinstance(goal, Question):
            return self.answer(goal)
        if isinstance(goal, DuplicateReview):
            return self.review_duplicate(goal)
        log.info("Project manager cycle for %s: %s", goal.ref, goal.title)
        holder: dict[str, GitWorkspace] = {}
        try:
            outcome = self._cycle(goal, dry_run, holder)
        except Exception as exc:
            log.exception("Project manager cycle for %s failed", goal.ref)
            outcome = ManagerOutcome(FAILED, goal.ref, detail=self._redact(f"{type(exc).__name__}: {exc}"))
            if not dry_run and not is_spent(exc):        # without budget the cycle is simply still due
                self.store.update(goal.state_key, last_run=now(), last_error=outcome.detail[-500:])
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Project manager cycle for %s: %s (%d issue(s) created)", goal.ref, outcome.status,
                 len(outcome.created))
        return outcome

    def _checkout(self, goal: Goal, holder: dict[str, GitWorkspace], name: str = "") -> GitWorkspace:
        """A read-only clone of the default branch."""
        cfg, me = self.cfg, self.forge.whoami()
        host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
        gw = GitWorkspace(
            cfg.agent.workspace_dir / f"pm-{project_dir_name(goal.project_path)}-{goal.iid}{name}-{int(time.time())}",
            branch_prefix=cfg.submission.branch_prefix,
            identity=GitIdentity(me.name or me.username, me.email or f"{me.username}@noreply.{host}"),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
            read_only=True,
        )
        holder["gw"] = gw
        gw.clone(goal.clone_url, goal.default_branch)
        return gw

    # ------------------------------------------------------------------ the developer's questions
    def answer(self, q: Question) -> ManagerOutcome:
        """Answer a low-risk question of the developer agent, or leave it to people (see answers.py)."""
        rec = self.store.get(q.state_key)
        tries = (rec.get("tries", 0) if rec.get("asked_at") == q.asked_at else 0) + 1
        self.store.update(q.state_key, asked_at=q.asked_at, tries=tries, result="")
        holder: dict[str, GitWorkspace] = {}
        try:
            text, why = self._find_answer(q, holder)
            if text and not self._still_open(q):
                text, why = "", "someone reacted to it in the meantime"
            if text:
                self._post_answer(q, text)
        except Exception as exc:
            log.exception("Could not answer the question on %s", q.ref)
            return ManagerOutcome(FAILED, q.ref, detail=self._redact(f"{type(exc).__name__}: {exc}"))
        finally:
            if (gw := holder.get("gw")) and not self.cfg.runner.keep_workspaces:
                gw.cleanup()
        self.store.update(q.state_key, result="answered" if text else "left", why=why[:500])
        log.info("%s: %s", q.ref, "answered the developer's question" if text else f"question left to people ({why})")
        return ManagerOutcome(ANSWERED if text else LEFT, q.ref, detail=why)

    @staticmethod
    def _as_bool(v: Any) -> bool:
        if isinstance(v, bool):
            return v
        return str(v or "").strip().lower() in ("true", "1", "yes")

    def _find_answer(self, q: Question, holder: dict[str, GitWorkspace]) -> tuple[str, str]:
        """(comment text or '', why not)"""
        cfg, a = self.cfg, self.cfg.manager.answers
        if word := q.for_people:
            return "", f"it mentions {word!r}"
        sources = [q.goal.text, q.goal.project_goal, q.item.description or "",
                   *(n.body for n in q.item.notes if not n.system and "🤖" not in n.body)]
        book = ReferenceBook(cfg.references, cfg.agent.workspace_dir, [s for s in sources if s])
        if cfg.references.enabled:
            book.task_section(f"{q.item.title}\n{q.item.description}\n{q.body}")      # fetches the RFCs it points to
            if text := answers.reference_answer(q, book):
                return text, ""
        if a.mode != "facts":
            return "", "it asks for more than published values"

        gw = self._checkout(q.goal, holder, f"-{'mr' if isinstance(q.item, MergeRequest) else 'issue'}{q.item.iid}")
        book.workspace = gw.path
        tasking = resolve_tasking(cfg.agent.tasking_dir, q.goal, gw.path,
                                  cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None)
        apply_selection(cfg, tasking, "manager.plan")
        tools = {t.name: t for t in [*readonly_tools(False, cfg.runner.denied_command_patterns),
                                     *(t for t in book.tools() if t.name == FETCH and cfg.references.enabled),
                                     answers.ANSWER_TOOL, answers.LEAVE_TOOL]}
        found = {"text": "", "why": ""}
        refused = [0]

        def on_answer(call: ToolCall) -> Control:
            problem, text = answers.check_answer(call.arguments, q, book, gw.path)
            if problem:
                refused[0] += 1
                found["why"] = f"no verifiable answer: {problem}"
                return Control(f"Not posted: {problem}", refused[0] >= 3)
            found.update(text=text, why="")
            return Control("Answer accepted.", True)

        def on_leave(call: ToolCall) -> Control:
            found["why"] = str(call.arguments.get("reason") or "no reason given").strip()
            return Control("Left to people.", True)

        loop = self.runner.run_loop(
            messages=[{"role": "system", "content": answers.SYSTEM},
                      {"role": "user", "content": answers.build_task(q, book)}],
            tools=tools, controls={answers.ANSWER: on_answer, answers.LEAVE: on_leave},
            ctx=self.runner.make_context(gw.path, q.goal, tasking), transcript=Transcript(self.state.transcript_path(q.item)),
            max_iterations=a.max_iterations, model=tasking.model or cfg.manager.model, temperature=tasking.temperature,
            metadata={"agent": cfg.agent.name, "role": "manager", "instance": cfg.agent.instance_id,
                      "question": q.ref, "tags": [cfg.agent.name, "manager", q.goal.project_path]},
            user=f"{cfg.agent.name}:{q.ref}",
            nudge=f"Call `{answers.ANSWER}` with evidence, or `{answers.LEAVE}`.")
        if loop.status == ERROR:
            raise RuntimeError(loop.detail)      # tried once more at the next poll
        return found["text"], found["why"] or loop.detail or "the model gave no answer"

    def _still_open(self, q: Question) -> bool:
        L, item = self.cfg.labels, q.item
        if isinstance(item, MergeRequest):
            fresh: Any = self.forge.get_merge_request(item.project_id, item.iid)
            notes = self.forge.load_mr_notes(fresh)
        else:
            fresh = self.forge.get_issue(item.project_id, item.iid)
            notes = self.forge.load_notes(fresh, 0)
            if fresh.state != "opened" or L.needs_info not in fresh.labels:
                return False
        return L.human_override not in fresh.labels and bool(notes) and notes[-1].created_at == q.asked_at

    def _post_answer(self, q: Question, text: str) -> None:
        # No robot sign: the developer takes comments with one as another agent's status, not as input.
        body = self._redact(f"{text}\n\n<sub>Answered automatically by {self.cfg.agent.name} (project manager). If this is wrong, "
                            f"reply with a correction.</sub>\n{answers.ANSWER_MARKER}")
        if isinstance(q.item, MergeRequest):
            self.forge.comment_mr(q.item, body)      # a new comment starts the developer's next round
            return
        self.forge.comment(q.item, body)
        self.forge.update_labels(q.item, add=[], remove=[self.cfg.labels.needs_info])

    # ------------------------------------------------------------------ duplicates among existing issues
    def review_duplicate(self, r: DuplicateReview) -> ManagerOutcome:
        """Close (or flag) an open issue that an older one already covers (see duplicates.py)."""
        cfg, m = self.cfg, self.cfg.manager
        self.store.update(r.state_key, tries=self.store.get(r.state_key).get("tries", 0) + 1)
        try:
            tasking = resolve_tasking(cfg.agent.tasking_dir, r.goal)
            apply_selection(cfg, tasking, "manager.plan")
            check = DuplicateCheck(self.runner.llm, model=tasking.model or m.model,
                                   metadata={"agent": cfg.agent.name, "role": "manager-duplicates", "issue": r.ref})
            match = find_original(check, r.issue, r.older)
            if match is None:
                self.store.update(r.state_key, result=UNIQUE)
                log.info("%s: not a duplicate", r.ref)
                return ManagerOutcome(UNIQUE, r.ref)
            # Both may have changed while the model was thinking.
            issue = self.forge.get_issue(r.issue.project_id, r.issue.iid)
            match.issue = self.forge.get_issue(match.issue.project_id, match.issue.iid)
            if (issue.state != "opened" or cfg.labels.human_override in issue.labels
                    or (issue.title, issue.description) != (r.issue.title, r.issue.description)):
                return ManagerOutcome(LEFT, r.ref, detail="the issue changed in the meantime")
            keep = "" if m.duplicate_issues == "close" else "I'm set up to only flag duplicates"
            keep = keep or self._keep_open(issue, match.issue)
            status = FLAGGED if keep else DUPLICATE
            self.store.update(r.state_key, result=status, original=match.issue.iid)     # first: never comment twice
            self.forge.comment(issue, self._redact(duplicate_comment(match, keep_open=keep, agent=cfg.agent.name,
                                                                     label=m.duplicate_label)))
            self.forge.update_labels(issue, add=[m.duplicate_label], remove=[])
            if not keep:
                self.forge.close_issue(issue)
        except Exception as exc:
            log.exception("Could not finish the duplicate check of %s", r.ref)
            return ManagerOutcome(FAILED, r.ref, detail=self._redact(f"{type(exc).__name__}: {exc}"))
        log.info("%s: duplicate of #%d; %s", r.ref, match.issue.iid, f"left open because {keep}" if keep else "closed")
        return ManagerOutcome(status, r.ref, detail=f"duplicate of #{match.issue.iid}" + (f"; left open: {keep}" if keep else ""))

    def _keep_open(self, issue: Issue, original: Issue) -> str:
        """Why a duplicate should not be closed automatically, or ''."""
        L = self.cfg.labels
        if original.state != "opened":
            return f"#{original.iid} is closed and this may be about something it left out"
        if {L.in_progress, L.review} & set(issue.labels):
            return "work on it has started"
        if {L.allow_test_changes, L.awaiting_test_permission} & set(issue.labels):
            return "a maintainer is judging its test edits"
        mrs = [mr for mr in self.forge.list_open_merge_requests(project=issue.project_id) if mr.project_id == issue.project_id]
        if mr := linked_mr(issue.iid, mrs + self.forge.list_merged_merge_requests(issue.project_path, limit=200)):
            return f"it already has a merge request (!{mr.iid})"
        waiting = [i.iid for i in self.forge.list_project_issues(issue.project_id, state="opened")
                   if issue.iid in issue_deps(i)]
        return f"#{waiting[0]} is waiting for it" if waiting else ""

    # ------------------------------------------------------------------ the cycle
    def _open_requests(self, goal: Goal, issues: list[Issue], me: str | None = None) -> dict[int, MergeRequest]:
        """The open merge request of each open issue, with its pipeline: work that isn't on the default branch yet."""
        out: dict[int, MergeRequest] = {}
        try:
            mrs = [mr for mr in self.forge.list_open_merge_requests(project=goal.project_id) if mr.project_id == goal.project_id]
            full: dict[int, MergeRequest] = {}
            for i in issues:
                if i.state != "opened" or goal.is_status_issue(i, me):
                    continue
                mr = next((m for m in mrs if i.iid in implements(m)), None) or linked_mr(
                    i.iid, [m for m in mrs if not implements(m)])
                if mr:
                    if mr.iid not in full:
                        full[mr.iid] = self.forge.get_merge_request(mr.project_id, mr.iid)
                    out[i.iid] = full[mr.iid]
        except Exception:
            log.warning("Could not load the open merge requests of %s", goal.project_path, exc_info=True)
        return out

    def _cycle(self, goal: Goal, dry_run: bool, holder: dict[str, GitWorkspace]) -> ManagerOutcome:
        cfg, m = self.cfg, self.cfg.manager
        me = self.forge.whoami()
        issues = self.forge.list_project_issues(goal.project_id, state="all")
        status_issue = next((i for i in issues if goal.is_status_issue(i, me.username)), None)
        if status_issue and cfg.labels.human_override in status_issue.labels:
            return ManagerOutcome(PAUSED, goal.ref, detail="paused by a human on the status issue")
        requests = self._open_requests(goal, issues, me.username)
        human_notes = []
        if status_issue:
            human_notes = [n for n in self.forge.load_notes(status_issue, 0)
                           if not n.system and n.author_username != me.username][-m.human_notes:] if m.human_notes else []

        gw = self._checkout(goal, holder)
        head = gw.git("rev-parse", "HEAD").strip()

        tasking = resolve_tasking(cfg.agent.tasking_dir, goal, gw.path,
                                  cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None)
        apply_selection(cfg, tasking, "manager.plan")
        tasking.learned = LearningStore(cfg).prompt_section("manager", goal.project_path)

        checks_usage: dict[str, int] = {}
        created: list[Issue] = []
        tried = [0]                                # calls of create_issue, also refused ones
        goal_check = {"retry_pending": False}      # gate mode: the draft after a refused one is created either way

        duplicates = DuplicateCheck(self.runner.llm, model=tasking.model or m.model,
                                    metadata={"agent": cfg.agent.name, "role": "manager-duplicates", "goal": goal.ref})

        def open_created() -> int:
            return sum(1 for i in issues if i.state == "opened" and goal.created_by_me(i))

        # ---------------------------------------------------------- issue tools
        def list_issues(ctx: Any, state: str = "all", search: str = "", whole_project: bool = False) -> str:
            rows = [i for i in issues if (whole_project or goal.owns(i)) and not goal.is_status_issue(i, me.username)
                    and state in ("all", i.state) and search.lower() in i.title.lower()]
            if not rows:
                return "No matching issues."
            return "\n".join(issue_line(i, goal, requests.get(i.iid)) for i in sorted(rows, key=lambda i: i.iid)[:300])

        def read_issue(ctx: Any, iid: int) -> str:
            issue = next((i for i in issues if i.iid == int(iid)), None)
            if issue is None:
                raise ToolError(f"There is no issue #{iid} in {goal.project_path}.")
            if issue.iid < 0:
                return f"#{issue.iid} would be created by you this cycle (dry run).\n\n{issue.description}"
            notes = self.forge.load_notes(issue, 10)
            out = [issue_line(issue, goal, requests.get(issue.iid)), f"URL: {issue.web_url}", "", (issue.description or "(no description)")[:6000]]
            if issue.state == "closed" and (mr := merged_request(issue)):
                when = mr.merged_at or mr.updated_at
                old = [n for n in notes if n.created_at <= when]
                notes = [n for n in notes if n.created_at > when]
                out += ["", f"Done: !{mr.iid} was merged for this issue on {when[:16]}. " + (
                    f"{len(old)} earlier comment(s) are left out: they are about attempts before the merge, not about the code that "
                    "is on the default branch now. " if old else "") + "Read the code there to see how it works today."]
            if notes:
                out += ["", "## Latest comments"] + [f"- @{n.author_username}: {n.body.strip()[:800]}" for n in notes]
            return "\n".join(out)

        merged_cache: list[list[MergeRequest]] = []

        def merged_request(issue: Issue) -> MergeRequest | None:
            try:
                if not merged_cache:
                    merged_cache.append(self.forge.list_merged_merge_requests(goal.project_path, limit=200))
                return linked_mr(issue.iid, merged_cache[0])
            except Exception:
                log.warning("Could not look up the merged requests of %s", goal.project_path, exc_info=True)
                return None

        def not_proven(title: str, description: str) -> str:
            """Why an issue to fix finished code isn't created: nobody showed that the code on the default branch is wrong."""
            if not m.prove_fixes or not FIX_TITLE.match(title):
                return ""
            proof_tasking = replace(
                tasking,
                model=tasking.model or m.model,
                temperature=tasking.temperature if tasking.temperature is not None else m.temperature,
            )
            (v,), _n, used = proof.check_claims(
                self.runner, cfg, goal, gw.path, proof_tasking, [("", f"{title}\n\n{description}")], [], transcript, role="manager",
                title=f"Code on the default branch of {goal.project_path}. A project manager wants to open an issue that says it is wrong "
                      "(whether its pipeline passes isn't known here)")
            for k, n in used.items():
                checks_usage[k] = checks_usage.get(k, 0) + n
            transcript.write("fix_check", {"title": title, "verdict": v.verdict, "reason": v.reason, "case": v.case})
            if v.verdict == proof.MISTAKEN or (v.verdict == proof.UNPROVEN and not human_notes):
                log.info("%s: did not create %r: the fault isn't on the default branch (%s)", goal.ref, title, v.verdict)
                return ("Not created: a check of the code on the default branch "
                        + ("found that it is right" if v.verdict == proof.MISTAKEN else "couldn't find a case where it goes wrong")
                        + f". {v.reason[:600]}\nComments on closed issues are often about earlier attempts. Don't propose this fix "
                        "again; if you still doubt the code, say what exactly under `questions` in your status.")
            return ""

        def create_issue(ctx: Any, title: str, description: str, labels: list[str] | None = None,
                         depends_on: list[int] | None = None, existing_test_changes: list[str] | None = None,
                         test_substitutions: list[str] | None = None, follow_up_of: int | None = None,
                         still_missing: str = "") -> str:
            tried[0] += 1
            title, description = (title or "").strip(), without_footer(description or "")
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
                raise ToolError(f"Issue #{dup.iid} ({dup.state}) already has this title: {dup.title}. " + (
                    "It covers this work, so don't propose it again under another title. If it is stuck, say so under "
                    "`questions` in your status." if dup.state == "opened" else
                    f"If something is really still missing, pass `follow_up_of: {dup.iid}`, say what in "
                    "`still_missing` and use a title that names it."))
            before = None
            if follow_up_of:
                before = next((i for i in issues if i.iid == int(follow_up_of)), None)
                if before is None or before.state == "opened":
                    raise ToolError(f"#{follow_up_of} is " + ("still open, so it covers its own work; there is nothing to "
                                    "follow up yet." if before else "not an issue of this project."))
                if len((still_missing or "").strip()) < 40:
                    raise ToolError("Say in `still_missing` exactly what is missing on the default branch and in which file.")
                description = f"{description}\n\nFollow-up of #{before.iid}. Still missing: {still_missing.strip()}"
            deps = sorted({int(d) for d in (depends_on or [])})
            by_iid = {i.iid: i for i in issues}
            unknown = [d for d in deps if d not in by_iid or goal.is_status_issue(by_iid[d], me.username)]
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
            if m.duplicate_check:
                # A follow-up says what a closed issue left out, so only open issues can already cover it.
                others = [i for i in issues if not STATUS_RX.search(i.description or "")
                          and (before is None or i.state == "opened")]
                try:
                    match = duplicates.find(title, description, others, builds_on=deps)
                except NoAnswer as exc:
                    transcript.write("steer", {"kind": "duplicate_check", "title": title, "error": str(exc)})
                    raise ToolError("Not created: I couldn't check whether an existing issue already covers this. Don't "
                                    f"retry now; finish with `{SUBMIT_STATUS}` and list it under `remaining`.")
                if match:
                    log.info("%s: did not create %r: #%d (%s) %s it", goal.ref, title, match.issue.iid, match.issue.state,
                             "covers" if match.relation == "covered" else "overlaps")
                    transcript.write("steer", {"kind": "duplicate_check", "title": title, "issue": match.issue.iid,
                                               "relation": match.relation, "reason": match.reason})
                    raise ToolError(refusal(match))
                # The planner often forgets depends_on; without it the work would start from the default branch.
                missed = [d for d in duplicates.needs if d not in deps]
                if missed:
                    log.info("%s: %r builds on %s; adding depends_on", goal.ref, title, ", ".join(f"#{d}" for d in missed))
                    transcript.write("steer", {"kind": "depends_on_added", "title": title, "issues": missed})
                    deps = sorted({*deps, *missed})
                    blocked = [d for d in deps if by_iid[d].state != "closed"]
            if problem := not_proven(title, description):
                raise ToolError(problem)
            kept = []
            dropped_labels: set[str] = set()
            protected = ("agent::", "agent-pm::")
            protected_exact = {
                cfg.labels.human_override, cfg.labels.allow_test_changes, cfg.labels.awaiting_test_permission,
                *cfg.labels.state_labels(), m.created_label, m.status_label, m.blocked_label,
                m.obsolete_label, m.duplicate_label,
            }
            if cfg.decisions.flag_label:
                protected_exact.add(cfg.decisions.flag_label)
            for label in labels or []:
                label = str(label).strip()
                prefix = cfg.grouping.group_label_prefix
                if prefix.endswith("::") and label.startswith(prefix[:-1]) and not label.startswith(prefix):
                    label = prefix + label[len(prefix) - 1:].strip()      # `agent-group:x`: one colon short
                if not label:
                    continue
                if (label.startswith(protected) or label in protected_exact
                        or (m.allowed_labels and label not in m.allowed_labels
                            and not (cfg.grouping.mode != "off" and label.startswith(cfg.grouping.group_label_prefix)))):
                    dropped_labels.add(label)
                    continue
                kept.append(label)
            rc = run_check(self.decider, cfg, "new_issues", "this issue", ISSUE_ADVANCES,
                           new_issue_input(goal, title, description, issues),
                           purpose="manager.new_issue", ref=goal.ref, retried=goal_check["retry_pending"])
            if rc and rc.retry:
                goal_check["retry_pending"] = True
                transcript.write("steer", {"kind": "new_issue_check", "title": title, "score": rc.score()})
                raise ToolError("Not created. " + rc.feedback(ISSUE_CLAIM, ISSUE_ADVICE))
            goal_check["retry_pending"] = False
            flag = [cfg.decisions.flag_label] if rc and rc.flagged and cfg.decisions.flag_label else []
            final_labels = list(dict.fromkeys([*m.labels, *kept, m.created_label]
                                              + ([m.blocked_label] if blocked else [])
                                              + ([cfg.labels.awaiting_test_permission] if test_entries else [])
                                              + flag))
            assignees = [] if blocked else self._assignee_ids()
            reviewers: list[str] = []
            if test_entries and not blocked:
                reviewer_ids, reviewers = permission_reviewers(cfg, self.forge, goal.project_id)
                assignees = list(assignees) + [i for i in reviewer_ids if i not in assignees]
            dep_text = (" · starts after " + ", ".join(f"#{d}" for d in deps)) if deps else ""
            check_text = ""
            if rc and rc.low and rc.public:
                head = "Goal check" if rc.flagged else "Goal check (advisory)"
                check_text = (f"\n\n> ⚠️ **{head}:** {rc.doubt(ISSUE_CLAIM)}. It gives a number, not reasons; a "
                              "human may want to look at this issue before it's worked on.")
            score = f" · {rc.score()}" if rc and rc.public else ""
            body = (f"{description}{check_text}\n\n---\n<sub>Created by 🤖 {cfg.agent.name} (project manager) for "
                    f"the goal “{goal.title}”{dep_text}{score}</sub>\n{created_marker(goal, deps)}")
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
                         + ", ".join(f"#{d}" for d in blocked)
                         + (" are closed or in an open merge request that it can be stacked on" if stacking_on(cfg)
                            else " close") + "; it's handed over automatically then.")
            elif m.assign_to:
                note += " — assigned to " + ", ".join("@" + u.lstrip("@") for u in m.assign_to)
            if test_entries:
                note += (f" — needs a maintainer's approval first (label `{cfg.labels.awaiting_test_permission}`"
                         + (f"; asked {', '.join('@' + r for r in reviewers)}" if reviewers else "") + "); the developer "
                         "won't start until it's approved.")
            if dropped_labels:
                note += ". Labels you may not set were dropped: " + ", ".join(sorted(dropped_labels))
            if rc and rc.low:
                note += (f" — flagged for a human ({rc.score()})" if rc.flagged else f" — note: {rc.score()}")
            return note

        # ---------------------------------------------------------- changing issues the manager created
        changes = {"left": m.max_issue_changes_per_cycle}
        work_cache: dict[str, list[Any]] = {}

        def people_wrote(issue: Issue) -> bool:
            try:
                return any("🤖" not in n.body and not n.system and n.author_username != me.username
                           for n in self.forge.load_notes(issue, 20))
            except Exception:
                log.warning("Could not read the comments on %s", issue.ref, exc_info=True)
                return False

        def work_started(issue: Issue, closing: bool = False) -> str | None:
            """Why an issue can't be changed any more, or None when it is still untouched. One that stopped with a question or a
            failure may still be closed when a person commented on it: that is often the answer that it isn't needed."""
            if not goal.created_by_me(issue):
                return "you didn't create it; only issues created by you can be changed"
            if issue.iid < 0:
                return None
            if cfg.labels.human_override in issue.labels:
                return f"a person took it over (`{cfg.labels.human_override}`)"
            if closing and m.obsolete_label in issue.labels:
                return f"it is already flagged obsolete (`{m.obsolete_label}`)"
            started = [l for l in issue.labels if l in cfg.labels.state_labels()]
            if started and not (closing and set(started) <= {cfg.labels.needs_info, cfg.labels.failed} and people_wrote(issue)):
                return "work on it has started (" + ", ".join(f"`{l}`" for l in started) + ")"
            if cfg.labels.allow_test_changes in issue.labels or cfg.labels.awaiting_test_permission in issue.labels:
                return "a maintainer is reviewing or has approved its allowed test edits; leave it as written"
            if "mrs" not in work_cache:
                found = [mr for mr in self.forge.list_open_merge_requests(project=goal.project_id)
                         if mr.project_id == goal.project_id]
                found += self.forge.list_merged_merge_requests(goal.project_path, limit=200)
                work_cache["mrs"] = found
            mr = linked_mr(issue.iid, work_cache["mrs"])
            return f"it already has a merge request (!{mr.iid})" if mr else None

        def change_target(iid: Any, reason: str, closing: bool = False) -> Issue:
            idx = next((idx for idx, i in enumerate(issues) if i.iid == int(iid)), None)
            if idx is None:
                raise ToolError(f"There is no issue #{iid} in {goal.project_path}.")
            issue = issues[idx]
            if not (reason or "").strip() or len(reason.strip()) < 15:
                raise ToolError("Give a specific reason (what makes this change necessary).")
            if issue.iid > 0 and not dry_run:
                try:
                    live = self.forge.get_issue(issue.project_id, issue.iid)
                    issues[idx] = issue = live
                except Exception:
                    log.warning("Could not re-read %s before editing; using cached state", issue.ref, exc_info=True)
            if issue.state != "opened":
                raise ToolError(f"#{issue.iid} is already closed.")
            if goal.is_status_issue(issue, me.username):
                raise ToolError("That is the status issue; you can't change it this way.")
            why = work_started(issue, closing)
            if why:
                raise ToolError(f"You can't change #{issue.iid}: {why}. If it is wrong, say so under `questions` "
                                "in your status report and a person will decide.")
            if changes["left"] <= 0:
                raise ToolError(f"You've changed the maximum of {m.max_issue_changes_per_cycle} issue(s) this "
                                f"cycle. Mention the rest under `remaining` or `questions`.")
            return issue

        def update_issue(ctx: Any, iid: int, reason: str, title: str = "", description: str = "") -> str:
            issue = change_target(iid, reason)
            title, description = (title or "").strip(), without_footer(description or "")
            if not title and not description:
                raise ToolError("Nothing to change: give a new title and/or a new description.")
            if title and (len(title) > 200 or (norm_title(title) != norm_title(issue.title) and any(
                    norm_title(o.title) == norm_title(title) for o in issues if o is not issue))):
                raise ToolError("Give a specific title of at most 200 characters that no other issue has.")
            body = issue.description or ""
            if description:
                if len(description) < 80:
                    raise ToolError("The description is too thin. Include context, what to build, acceptance "
                                    "criteria and the tests expected.")
                if "## Allowed test edits" in body:
                    raise ToolError("This issue asks for permission to adapt existing tests; don't rewrite it. "
                                    "Create a new issue instead if the plan changed.")
                cut = body.rfind("\n---\n<sub>Created by")
                tail = body[cut:] if cut >= 0 else "\n\n" + created_marker(goal, issue_deps(issue))
                if not last_marker(tail):
                    tail += "\n" + created_marker(goal, issue_deps(issue))
                body = f"{description}\n{tail}"
            if not dry_run:
                if title:
                    self.forge.update_issue_title(issue, title)
                if description:
                    self.forge.update_issue_description(issue, self._redact(body))
                self.forge.comment(issue, self._redact(f"🤖 I revised this issue before any work started: {reason.strip()}"))
            else:
                issue.title, issue.description = title or issue.title, body
            changes["left"] -= 1
            transcript.write("issue_updated", {"iid": issue.iid, "title": title, "reason": reason})
            return f"Updated #{issue.iid}" + (f" (new title: {title})" if title else "") + "."

        def close_issue(ctx: Any, iid: int, reason: str) -> str:
            issue = change_target(iid, reason, closing=True)
            dependents = [o.iid for o in issues if o.state == "opened" and o is not issue and issue.iid in issue_deps(o)]
            if dependents:
                raise ToolError(f"Open issue(s) {', '.join('#' + str(d) for d in dependents)} depend on #{issue.iid}; "
                                "closing it would hand them to the developers early. Leave it and explain under "
                                "`questions`.")
            flag = m.obsolete_issues == "flag"
            text = (f"🤖 This issue looks obsolete: {reason.strip()}\n\n" + (
                f"A maintainer should confirm and close it (I added `{m.obsolete_label}`)." if flag else
                "I closed it. Reopen it if I got that wrong."))
            if not dry_run:
                self.forge.comment(issue, self._redact(text))
                if flag:
                    self.forge.update_labels(issue, [m.obsolete_label], [])
                    if m.obsolete_label not in issue.labels:
                        issue.labels.append(m.obsolete_label)
                else:
                    self.forge.close_issue(issue)
            elif not flag:
                issue.state = "closed"
            changes["left"] -= 1
            transcript.write("issue_closed", {"iid": issue.iid, "reason": reason, "flag": flag})
            return (f"Flagged #{issue.iid} as obsolete for a maintainer to close." if flag
                    else f"Closed #{issue.iid}.")

        base = readonly_tools(False, cfg.runner.denied_command_patterns) + [
            Tool("list_issues", "List the project's issues (this goal's by default).", LIST_ISSUES_SCHEMA, list_issues),
            Tool("read_issue", "Read one issue: description and latest comments.", READ_ISSUE_SCHEMA, read_issue),
            Tool("create_issue", "Create an issue for work the goal still needs.", CREATE_ISSUE_SCHEMA, create_issue),
            SUBMIT_STATUS_TOOL,
        ]
        if m.obsolete_issues != "off" and m.max_issue_changes_per_cycle > 0:
            base[-1:-1] = [
                Tool("update_issue", "Reword an issue you created, before any work on it has started.",
                     UPDATE_ISSUE_SCHEMA, update_issue),
                Tool("close_issue", "Retire an obsolete issue you created (superseded, already satisfied, or no "
                     "longer needed), before any work on it has started.", CLOSE_ISSUE_SCHEMA, close_issue)]
        tools = merge_tools(base, tasking, {SUBMIT_STATUS, "create_issue", "list_issues", "read_issue",
                                            "update_issue", "close_issue"})
        report: dict[str, Any] = {}
        pushback = {"left": 2}
        idle_pushback = [2]

        def nobody_busy() -> bool:
            stopped = {cfg.labels.needs_info, cfg.labels.failed, cfg.labels.human_override, cfg.labels.awaiting_test_permission,
                       m.blocked_label, m.obsolete_label}
            return not any(i.state == "opened" and goal.owns(i) and not goal.is_status_issue(i, me.username)
                           and not stopped & set(i.labels) for i in issues)

        def on_status(call: ToolCall) -> Control:
            args = dict(call.arguments)
            summary = str(args.get("summary") or "").strip()
            if not summary:
                return Control("The summary is empty. Describe where the project stands, then call it again.", False)
            goal_reached = self._as_bool(args.get("goal_reached"))
            args["goal_reached"] = goal_reached
            if goal_reached:
                still_open = [i for i in issues if goal.owns(i) and i.state == "opened" and not goal.is_status_issue(i, me.username)]
                if still_open and pushback["left"] > 0:
                    pushback["left"] -= 1
                    return Control("The goal can't be reached while issues for it are open: "
                                   + ", ".join(f"#{i.iid}" for i in still_open[:20])
                                   + ". Set goal_reached to false (or explain in the summary why those don't matter "
                                   "and leave goal_reached false for a human to decide).", False)
                if still_open:
                    args["goal_reached"] = False
            left = [str(r).strip() for r in args.get("remaining") or [] if str(r).strip()] \
                if isinstance(args.get("remaining"), list) else [str(args.get("remaining") or "").strip()]
            if not args["goal_reached"] and any(left) and not tried[0] and idle_pushback[0] > (1 if args.get("questions") else 0) and nobody_busy() \
                    and open_created() < m.max_open_created_issues:
                idle_pushback[0] -= 1
                transcript.write("steer", {"kind": "idle_project", "remaining": left[:10]})
                return Control("Not recorded yet: you list work that remains (" + "; ".join(l[:100] for l in left[:5] if l) + "), but there is no open "
                               "issue that anyone can work on and you didn't propose one, so the project would stand still. Call "
                               f"`create_issue` for the next of it now (up to {m.max_new_issues_per_cycle}), each with its acceptance "
                               "criteria. If it really can't go on without a person, say under `questions` what you need from them, "
                               "and submit again.", False)
            report.update(args, summary=summary)
            return Control("Status recorded.", True)

        transcript = Transcript(self.state.transcript_path(goal))
        transcript.write("start", {"role": "manager", "item": goal.ref, "head": head, "tools": list(tools),
                                   "tasking": tasking.describe()})
        previous = self.store.get(goal.state_key)
        system = "\n\n".join([build_manager_system_prompt(
            cfg.agent.name, goal, m.max_new_issues_per_cycle, m.max_open_created_issues,
            cfg.grouping.group_label_prefix if cfg.grouping.mode != "off" else None,
            maintenance=m.obsolete_issues if m.max_issue_changes_per_cycle > 0 else "off"),
            *self._guidance(tasking)])
        task = build_manager_task(goal, issues, head=head, previous=previous, human_notes=human_notes,
                                  open_created=open_created(), per_cycle=m.max_new_issues_per_cycle,
                                  max_open=m.max_open_created_issues, max_list=m.max_issue_list, requests=requests)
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

        for k, n in checks_usage.items():
            loop.usage[k] = loop.usage.get(k, 0) + n
        refs = [f"#{i.iid}" for i in created]
        if not report:
            detail = loop.detail or f"model stopped without calling {SUBMIT_STATUS} ({loop.status})"
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                detail = TOOL_CALLING_PROBLEM
            if not dry_run:
                if not is_spent(detail):
                    self.store.update(goal.state_key, last_run=now(), last_error=detail[-500:])
                if created:
                    self._post_status(goal, status_issue, {"summary": f"⚠️ This cycle ended without a status "
                                      f"report ({detail[:300]})."}, created, issues, head,
                                      self._footer(loop.iterations, loop.usage, loop.model_text), me.username)
            return ManagerOutcome(INCOMPLETE, goal.ref, detail=detail, created=refs)

        reached = self._as_bool(report.get("goal_reached"))
        raw_q = report.get("questions")
        questions_list = [raw_q] if isinstance(raw_q, str) else list(raw_q or [])
        questions_clean = [str(q).strip() for q in questions_list if str(q).strip()]
        footer = self._footer(loop.iterations, loop.usage, loop.model_text)
        status_ref = None
        if not dry_run:
            status_issue = self._post_status(goal, status_issue, report, created, issues, head, footer, me.username)
            status_ref = status_issue.ref if status_issue else None
            self._notify(goal, status_issue, report, previous, reached)
            fresh = self.forge.list_project_issues(goal.project_id, state="all")
            fresh_status = next((i for i in fresh if goal.is_status_issue(i, me.username)), None)
            self.store.update(goal.state_key, last_run=now(), fingerprint=fingerprint(goal, fresh, fresh_status, me=me.username),
                              status="reached" if reached else "active", summary=report["summary"][:4000],
                              questions=questions_clean, head=head, last_error="")
        transcript.write("result", {"status": REACHED if reached else PLANNED, "created": refs, "report": report})
        return ManagerOutcome(REACHED if reached else PLANNED, goal.ref, created=refs, status_issue=status_ref,
                              detail=report["summary"][:2000])

    @staticmethod
    def _guidance(tasking: Any) -> list[str]:
        from ..agent.prompts import guidance_sections
        return guidance_sections(tasking)

    # ------------------------------------------------------------------ status issue
    def _post_status(self, goal: Goal, status_issue: Issue | None, report: dict[str, Any], created: list[Issue],
                     issues: list[Issue], head: str, footer: str, me: str | None = None) -> Issue | None:
        m = self.cfg.manager
        reached = self._as_bool(report.get("goal_reached"))
        open_issues = [i for i in issues if goal.owns(i) and i.state == "opened" and not goal.is_status_issue(i, me)]

        def bullets(items: Any) -> str:
            seq = [items] if isinstance(items, str) else list(items or [])
            cleaned = [str(x).strip() for x in seq if str(x).strip()]
            return "\n".join(f"- {x}" for x in cleaned) if cleaned else "_None._"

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
        raw_q = report.get("questions")
        q_seq = [raw_q] if isinstance(raw_q, str) else list(raw_q or [])
        questions = [str(q).strip() for q in q_seq if str(q).strip()]
        new = [q for q in questions if q not in (previous.get("questions") or [])]
        if new:
            lines.append("❓ I need input on:\n" + "\n".join(f"- {q}" for q in new))
        if lines:
            try:
                self.forge.comment(status_issue, self._redact("\n\n".join(lines)))
            except Exception:
                log.exception("Could not comment on %s", status_issue.ref)
