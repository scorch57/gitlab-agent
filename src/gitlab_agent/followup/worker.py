"""One follow-up round on the developer agent's own merge request.

1. Classify the failed head pipeline (if any):
   * jobs failing only for environment reasons -> retry them once; if they fail again, report for a human
   * too many consecutive failed commits      -> stop and report for a human
   * script failures                          -> hand the job logs to the agent to fix
2. If there's code work or review feedback, check out the MR's branch, run the agent, then:
   commit + fast-forward push (never force), reply to every open thread (resolving the ones it
   addressed), and post a summary note carrying the bookkeeping marker.

With `followup.one_error_at_a_time`, script failures are split into individual errors (see errors.py) and
the agent fixes them one by one with `commit_fix` / `skip_error`. Each confirmed fix is its own commit, and
confirmed fixes are pushed even when the round ends early (partial progress).
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..agent import DONE, EXHAUSTED, STUCK, TEXT_ONLY, AgentRunner, Control, Transcript, merge_tools
from ..agent.acceptance import CHECKED_NOTE, MET, check_issue, feedback as criteria_feedback
from ..agent.loop import TOOL_CALLING_PROBLEM, FinishTries
from ..agent.prompts import build_system_prompt
from ..agent.references import REQUEST, needs_reference
from ..agent.tools import FINISH, GIVE_UP, builtin_tools, make_run_checks
from ..agent.tools.base import Tool, truncate
from ..checklist import IssueChecklist
from ..checks import asks_for_nothing, quietly_changes_results
from ..config import Config
from ..decisions import Decider
from ..forge.base import Forge, Issue, Job, MergeRequest
from ..git_ops import GitError, GitIdentity, GitWorkspace
from ..progress import ProgressKeeper, wip_branch
from ..llm import ToolCall
from ..state import StateStore
from ..model_select import apply_selection
from ..tasking import project_dir_name, resolve_tasking
from ..agent.claims import check_evidence, missing_mentions
from ..test_permission import current_permission
from ..agent.test_guard import (POLICY_NOTE_ADDITIVE, PROTECTED_TESTS_REFUSAL, RESTORED_NOTICE, TESTS_RULE,
                                TESTS_RULE_ADDITIVE)
from ..failures import SPEND, TEMPORARY, classify_exception
from ..spending import is_spent
from ..grouping import linked_issue_refs
from ..learning import LearningStore, Reflector, is_agent_note, trusted
from ..skills import attach_skills
from .conflicts import CONTRADICTION, RESOLVED, resolve
from .errors import ErrorTracker, split_errors
from . import rebase
from .prompts import FOLLOWUP_INSTRUCTIONS, ONE_ERROR_INSTRUCTIONS, build_followup_task
from ..review.prompts import MARKER_RX as REVIEW_MARKER_RX
from .source import FOLLOWUP_MARKER_RX, FollowUp, followup_marker

log = logging.getLogger(__name__)


def _clean_markers(text: str) -> str:
    """Strip any follow-up bookkeeping markers from untrusted or model-generated text."""
    return FOLLOWUP_MARKER_RX.sub("", text or "")

FIXED = "fixed"              # pushed a commit
RESPONDED = "responded"      # replied to feedback without code changes
ENVIRONMENT = "environment"  # pipeline failure reported as outside the agent's control
RETRIED = "retried"          # environment failures retried
LIMIT = "limit"              # too many consecutive failed pipelines; handed to a human
GAVE_UP = "gave_up"
PARTIAL = "partial"          # pushed some progress (WIP commit or confirmed error fixes) but not everything
UPDATED = "updated"          # stacked: merged newer commits of the branch below, the new pipeline decides
RETRY = "retry"              # round failed; will be retried on a later poll
STOPPED = "stopped"          # a human took over (labels.human_override) during the round; nothing was written
FAILED = "failed"            # round failed max_attempts times for this commit
DRY_RUN = "dry_run"

GIVE_UP_PUSHBACK = (
    "Not accepted yet. The pipeline failed on errors in this merge request's own code, and fixing those is your job, "
    "not something to ask about. The original issue's requirements (in the task message) describe what the code "
    "should do. Do this now: 1) call `run_checks` (or run the failing commands) to see the current errors; "
    "2) open each file at the reported line with `read_file`; 3) fix the errors one at a time, re-running the checks "
    "after each. If, after that, something you need is genuinely missing from the requirements, call `give_up` "
    "again and quote the exact requirement that's unclear."
)
SILENT_REPLY = ("I worked on this merge request but have no answer to this, so take it as **not done**. Please look at it, or "
                "tell me again in other words what you need.")
_MAX_LOGGED_JOBS = 4


def review_points(body: str) -> list[str]:
    """What an automated review's summary note says: its opening text and every item it lists."""
    lines = body.splitlines()[1:]
    end = next((i for i, l in enumerate(lines) if l.startswith(("**", "I left ", "<sub>", "---", "<!--"))), len(lines))
    intro = " ".join(" ".join(lines[:end]).split())
    return ([intro] if intro and intro != "(no summary)" else []) + [
        l for l in lines[end:] if l.startswith("- ") or l.startswith("**Not reviewed:**")]


def count_points(threads: list[Any], comments: list[Any]) -> int:
    """How many separate things the feedback raises: an automated review's summary counts by the items it lists."""
    return len(threads) + sum(sum(p.startswith("- ") for p in review_points(c.body)) if REVIEW_MARKER_RX.search(c.body) else 1
                              for c in comments)


def suggestions_of(threads: list[Any], comments: list[Any]) -> str:
    """What an automated reviewer asked for in this feedback, as a list; "" if it is all from people."""
    points = [re.sub(r"\s*<sub>.*?</sub>\s*$", "", d.notes[0].body, flags=re.S).strip() for d in threads
              if d.notes and "automated review of `" in d.notes[0].body]
    points += [p[2:] for c in comments if REVIEW_MARKER_RX.search(c.body) for p in review_points(c.body) if p.startswith("- ")]
    return "\n".join("- " + " ".join(p.split())[:1200] for p in points)


AGAINST_ISSUE = (
    "Not finished: a change you made for the automated reviewer's suggestion seems to quietly give the user fewer or other results "
    "than the issue asks for, for example by stopping early, skipping or limiting something without saying so. The issue comes "
    "before such a suggestion. Look at each condition you added and compare what happens then with the issue. If the input can't "
    "give what the issue asks for, print a clear error and exit non-zero before writing any result; otherwise take the condition "
    "out and quote the issue in your reply. If the change is really what the issue asks for, say why in the summary and call "
    "`finish` again."
)
AGAINST_ISSUE_NOTE = ("⚠️ **Please look at this change.** It follows an automated reviewer's suggestion, and a check found that it may "
                      "quietly give fewer or other results than the issue asks for.")
NO_CHANGES_WITH_FEEDBACK = (
    "Not finished: reviewers raised {n} point(s), but you haven't changed any files. Assume they are right. Your "
    "workspace is exactly what was pushed: if something the description or an earlier comment mentions isn't in "
    "these files, it was never written, committed or pushed. Go through each point, open the files involved and "
    "check. Do the missing work. Only for a point the files show is already handled, reply without changes and "
    "quote the proving line(s) in that thread's `evidence` (path + exact text). The same goes for an automated reviewer's "
    "suggestion that would go against the original issue: quote the issue in your reply and the line(s) it is about."
)
UNSUPPORTED_CLAIMS = (
    "Not finished: some of what you wrote isn't supported by the files on the branch.\n\n{problems}\n\n"
    "Check the files, do any missing work, and correct your replies. Name only files that exist, and give "
    "`evidence` (path + exact text from the file) for each thread you answer without changing code."
)
UNVERIFIED_REPLY_NOTE = ("\n\n> ⚠️ I couldn't point to where this is handled in the code on this branch, so I've "
                         "left this thread open for a human to check.")
FINISH_WITH_ERRORS_LEFT = (
    "Not finished yet: the checks still fail, and these pipeline errors are still open:\n\n{overview}\n\n"
    "Keep going with the current error (`commit_fix` after fixing it, or `skip_error` if you're stuck). If you really "
    "can't do more this round, call `finish` again: your {fixed} committed fix(es) will be pushed as partial progress "
    "and uncommitted changes discarded."
)


class RetryLater(Exception):
    """Transient condition (e.g. the branch moved); try again on a later poll without posting."""


@dataclass
class FollowUpOutcome:
    status: str
    ref: str
    sha: str
    detail: str = ""
    pushed_sha: str | None = None
    workspace: Path | None = None

    @property
    def issue_ref(self) -> str:  # CLI compatibility with the other outcomes
        return self.ref

    @property
    def mr_url(self) -> str | None:
        return None


def _obj(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


FOLLOWUP_FINISH_TOOL = Tool(
    name=FINISH,
    description=("Call when this follow-up round is complete. The orchestrator commits your changes, pushes them to "
                 "the merge request's branch, posts your thread replies and a summary on the merge request."),
    parameters=_obj({
        "summary": {"type": "string", "description": "Markdown summary for the reviewers: what you changed, how you "
                                                     "verified it, and answers to any general comments"},
        "commit_message": {"type": "string", "description": "Commit message, if you changed files"},
        "pipeline_assessment": {"type": "string", "enum": ["fixed", "environment", "not_applicable"],
                                "description": "fixed: you fixed the cause of the failed pipeline; environment: the "
                                               "failure is outside the code's control; not_applicable: no failed pipeline"},
        "pipeline_explanation": {"type": "string", "description": "What caused the pipeline failure"},
        "thread_responses": {
            "type": "array",
            "description": "One entry per open review thread",
            "items": _obj({
                "discussion_id": {"type": "string"},
                "reply": {"type": "string", "description": "Your reply in the thread: what you changed, or why not"},
                "addressed": {"type": "boolean",
                              "description": "True if you changed code for this thread. You never resolve threads: "
                                             "the reviewer checks your change and resolves it."},
                "where": {"type": "array", "items": {"type": "string"},
                          "description": "Where you made the change for this thread: `path` or `path:line` entries"},
                "evidence": {
                    "type": "array",
                    "description": ("Required when you did NOT change code for this thread (you say it's already "
                                    "handled or the request is wrong): the exact line(s) in the branch's files that "
                                    "show it. Checked against the files."),
                    "items": _obj({"path": {"type": "string"},
                                   "text": {"type": "string", "description": "Text copied exactly from that file"}},
                                  ["path", "text"]),
                },
            }, ["discussion_id", "reply", "addressed"]),
        },
    }, ["summary"]),
    handler=lambda ctx, **kw: "ok",
)

FOLLOWUP_GIVE_UP_TOOL = Tool(
    name=GIVE_UP,
    description=("Call only if something you need is genuinely missing (contradictory requirements, a review request "
                 "the issue doesn't define). Not for build, lint or test errors in your own code: fix those. Quote what's "
                 "unclear and ask specific questions; it's posted on the merge request."),
    parameters=_obj({"reason": {"type": "string"},
                     "questions": {"type": "array", "items": {"type": "string"}}}, ["reason"]),
    handler=lambda ctx, **kw: "ok",
)


class FollowUpWorker:
    def __init__(self, config: Config, forge: Forge, runner: AgentRunner, state: StateStore):
        self.cfg = config
        self.forge = forge
        self.runner = runner
        self.state = state
        self.progress = ProgressKeeper.from_config(config)
        self.decider = Decider(config, getattr(runner, "llm", None))

    # ------------------------------------------------------------------ helpers
    def _save(self, gw: GitWorkspace | None, reason: str, dry_run: bool) -> str:
        """Push the round's unfinished (uncommitted or unpushed) changes to the MR's WIP branch, never to the
        merge request itself. Returns a paragraph for the note, or ""."""
        info = getattr(gw, "save_to", None)
        if dry_run or not info or not self.cfg.runner.save_progress_on_failure or gw is None:
            return ""
        # Don't snapshot unpushed rebase or merge commits into a WIP patch that can't safely re-apply onto the MR tip.
        if getattr(gw, "replaces", None):
            return ""
        head = gw.git("rev-parse", "HEAD", check=False)
        parents = gw.git("rev-list", "--parents", "-n", "1", "HEAD", check=False).split()
        if len(parents) > 2 and head and head != gw.pushed_sha:
            return ""
        key, url, wip = info
        saved = self.progress.save(gw, key=key, push_url=url, branch=wip, reason=reason)
        return f"{saved.describe()}\n\n" if saved else ""

    def _redact(self, text: str) -> str:
        for secret in (self.cfg.gitlab.token.get_secret_value(), self.cfg.llm.api_key.get_secret_value()):
            if secret and len(secret) > 4:
                text = text.replace(secret, "****")
        return text

    def _note(self, fu: FollowUp, body: str, dry_run: bool) -> None:
        if dry_run:
            log.info("[dry-run] would comment on %s:\n%s", fu.ref, body)
            return
        if fu.base_conflict:
            body += f"\n\n**Needs a person:** {_clean_markers(fu.base_conflict)}"
        if fu.conflict_tried:
            body += "\n" + followup_marker(conflict=1, sha=fu.mr.sha)
        self.forge.comment_mr(fu.mr, self._redact(body))

    def _footer(self, iterations: int = 0, usage: dict[str, int] | None = None, loop: Any = None) -> str:
        bits = [f"🤖 {self.cfg.agent.name} (`{self.cfg.agent.instance_id}`)"]
        plan = getattr(loop, "plan", None)
        if plan:
            bits.append(f"planned by {plan.model_text} ({plan.iterations} iterations)")
        if loop is not None and loop.model_text:
            bits.append(("executed by " if plan else "") + loop.model_text)
        if iterations:
            bits.append(f"{iterations} iterations")
        tokens = sum((usage or {}).values()) + (sum(plan.usage.values()) if plan else 0)
        if tokens:
            bits.append(f"{tokens:,} tokens")
        return "<sub>" + " · ".join(bits) + "</sub>"

    def _upto(self, fu: FollowUp) -> int | None:
        return max([n.id for n in fu.comments] + [fu.settled]) or None

    def _nothing_asked(self, fu: FollowUp) -> bool:
        """Whether all the feedback is from the automated reviewer and none of it asks for a change. What a person
        wrote always counts, and so does anything the reviewer calls major or a blocker."""
        me, points = self.forge.whoami().username, []
        for d in fu.threads:
            notes = [n for n in d.notes if not n.system]
            if not notes or "automated review of `" not in notes[0].body or \
                    any(n.author_username not in (me, notes[0].author_username) for n in notes):
                return False
            points.append(re.sub(r"\s*<sub>.*?</sub>\s*$", "", notes[-1].body, flags=re.S).strip())
        for c in fu.comments:
            if not REVIEW_MARKER_RX.search(c.body):
                return False
            points += review_points(c.body)
        if not points or any(re.search(r"\*\*(?:blocker|major)\*\*", p) for p in points):
            return False
        return len(asks_for_nothing(self.decider, self.cfg.decisions.needs_change, fu.mr, points,
                                    "followup.needs_change")) == len(points)

    def _linked_issues(self, mr: MergeRequest) -> list[Issue]:
        """Issues the MR implements (several when related issues were grouped onto one branch)."""
        issues = []
        for project, iid in linked_issue_refs(mr.description or "", mr.project_id):
            try:
                issues.append(self.forge.get_issue(project, iid))
            except Exception:
                log.warning("Could not load linked issue %s#%s for %s", project, iid, mr.ref)
        return issues

    def _reflect(self, fu: FollowUp, result: dict[str, Any], tracker: ErrorTracker | None,
                 changed_files: list[str]) -> list[str]:
        """Learning step: turn the feedback this round handled into general lessons (learning.md)."""
        cfg = self.cfg
        if not cfg.learning.enabled:
            return []
        me = self.forge.whoami().username
        feedback: list[str] = []
        for d in fu.threads:
            notes = [n for n in d.notes if n.author_username != me and not n.system and not is_agent_note(n.body)
                     and trusted(n.author_username, cfg)]
            if not notes:
                continue
            first = d.notes[0]
            pos = first.position or {}
            where = f" on `{pos.get('new_path')}:{pos.get('new_line')}`" if pos.get("new_path") else ""
            text = "\n".join(f"@{n.author_username}{where}: {n.body.strip()}" for n in notes)
            reply = (result.get("replies") or {}).get(d.id)
            if reply:
                text += f"\nThe developer replied: {reply[0][:800]}"
            feedback.append(text)
        for c in fu.comments:
            if c.author_username != me and not is_agent_note(c.body) and trusted(c.author_username, cfg):
                feedback.append(f"@{c.author_username}: {c.body.strip()}")
        if cfg.learning.from_pipeline_failures and tracker:
            for e in tracker.errors:
                if e.status in ("fixed", "skipped"):
                    feedback.append(f"The pipeline failed with ({e.item.kind}) {e.item.headline}"
                                    + (f" in `{e.item.where}`" if e.item.where else "") + f"; the developer {e.status} it.")
        if not feedback:
            return []
        context = (f"Merge request {fu.mr.ref}: {fu.mr.title}\nWhat the developer did: "
                   f"{result.get('summary') or '(no summary)'}\nFiles it changed: "
                   + (", ".join(changed_files[:30]) or "none"))
        try:
            return Reflector(cfg, self.runner.llm).reflect("developer", fu.mr.project_path, feedback, context,
                                                            source=fu.mr.ref)
        except Exception:
            log.warning("Learning step failed for %s", fu.ref, exc_info=True)
            return []

    def _taken_over(self, mr: MergeRequest) -> bool:
        try:
            return self.cfg.labels.human_override in self.forge.current_labels(mr.project_id, mr.iid)
        except Exception:
            log.warning("Could not re-check labels on %s", mr.ref, exc_info=True)
            return False

    def _reply_all(self, fu: FollowUp, replies: dict[str, tuple[str, bool, list[str]]], default: str,
                   dry_run: bool, pushed_sha: str | None = None, changed_files: list[str] | None = None) -> int:
        """Reply in every open thread. Threads are never resolved here: that's for the reviewer, once it has
        checked the change. Returns how many replies say the thread was addressed with a code change."""
        addressed = 0
        for d in fu.threads:
            text, did_change, where = replies.get(d.id, (default, False, []))
            body = f"🤖 {text}"
            if did_change and pushed_sha:
                addressed += 1
                spots = where or (changed_files or [])[:10]
                body = f"🤖 ✅ Addressed in `{pushed_sha[:8]}`: {text}"
                if spots:
                    body += "\n\n**Where:** " + ", ".join(f"`{s}`" for s in spots)
                body += "\n\n_Left open for the reviewer to check and resolve._"
            if dry_run:
                continue
            try:
                self.forge.reply_to_discussion(fu.mr, d.id, self._redact(body))
            except Exception:
                log.exception("Failed to reply to discussion %s on %s", d.id, fu.ref)
        return addressed

    # ------------------------------------------------------------------ entry point
    def process(self, fu: FollowUp, *, dry_run: bool = False) -> FollowUpOutcome:
        log.info("Follow-up on %s @ %s: %s", fu.ref, fu.mr.sha[:8], fu.describe())
        holder: dict[str, GitWorkspace] = {}
        try:
            outcome = self._process(fu, dry_run, holder)
        except RetryLater as exc:
            log.info("Follow-up on %s deferred: %s", fu.ref, exc)
            outcome = FollowUpOutcome(RETRY, fu.ref, fu.mr.sha, detail=str(exc))
        except Exception as exc:
            log.exception("Follow-up on %s failed", fu.ref)
            kind, _ = classify_exception(exc)
            saved = self._save(holder.get("gw"), f"error: {type(exc).__name__}", dry_run)
            if kind == SPEND and not dry_run:            # the service starts nothing until there is budget again
                log.info("%s: the model budget is used up; continuing later without counting an attempt", fu.ref)
                outcome = FollowUpOutcome(RETRY, fu.ref, fu.mr.sha, detail=f"no model budget: {exc}")
            elif (kind == TEMPORARY and not dry_run and self.cfg.auto_retry.enabled
                    and self.cfg.auto_retry.check_services_first and not self._services_ok()):
                # The gateway or GitLab is down: try again later without using up one of the round's attempts.
                log.info("%s: a service is unavailable; retrying later without counting an attempt", fu.ref)
                outcome = FollowUpOutcome(RETRY, fu.ref, fu.mr.sha, detail=f"service unavailable: {exc}")
            else:
                outcome = self._failed(fu, self._redact(f"{type(exc).__name__}: {exc}"), dry_run, saved=saved)
        finally:
            if not dry_run:
                self.state.unregister_workspace(f"mr:{fu.ref}")
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Follow-up on %s: %s %s", fu.ref, outcome.status, outcome.detail[:200])
        return outcome

    def _services_ok(self) -> bool:
        try:
            self.forge.whoami()
        except Exception:
            return False
        return bool(self.runner.llm.reachable())

    def _failed(self, fu: FollowUp, detail: str, dry_run: bool, handoff: str = "", loop: Any = None,
                saved: str = "") -> FollowUpOutcome:
        if dry_run:
            return FollowUpOutcome(FAILED, fu.ref, fu.mr.sha, detail=detail)
        attempts = self.state.bump_attempts(f"followup:{fu.ref}@{fu.mr.sha}")
        if attempts < self.cfg.followup.max_attempts:
            return FollowUpOutcome(RETRY, fu.ref, fu.mr.sha, detail=detail)
        self._reply_all(fu, {}, "I couldn't address this automatically; it needs a human. See my comment on "
                                "the merge request.", dry_run)
        fu.conflict_tried = fu.conflict
        notes = f"**Where I got to:**\n\n{handoff}\n\n" if handoff else ""
        body = (f"### 🤖 Follow-up: couldn't complete\n\nI tried {attempts} times to work on this merge request "
                f"and couldn't finish, so it needs a human.\n\n```\n{detail[-1500:]}\n```\n\n{notes}{saved}"
                f"{self._footer(loop=loop)}\n"
                + followup_marker(action="error", pipeline=fu.pipeline.id if fu.pipeline else None,
                                  sha=fu.mr.sha, upto=self._upto(fu)))
        try:
            self._note(fu, body, dry_run)
        except Exception:
            log.exception("Failed to post failure note on %s", fu.ref)
        return FollowUpOutcome(FAILED, fu.ref, fu.mr.sha, detail=detail)

    # ------------------------------------------------------------------ pipeline triage
    def _triage_pipeline(self, fu: FollowUp, dry_run: bool) -> tuple[list[tuple[Job, str]], list[str]]:
        """Returns (script-failure jobs with log tails for the agent, outcome labels already applied)."""
        F, p = self.cfg.followup, fu.pipeline
        assert p is not None
        project = p.project_id or fu.mr.project_id
        jobs = self.forge.list_pipeline_jobs(project, p.id)
        failed = [j for j in jobs if j.status == "failed" and not j.allow_failure]
        env = [j for j in failed if (j.failure_reason or "") in F.environment_failure_reasons]
        script = [j for j in failed if j not in env]
        marker = lambda action: followup_marker(action=action, pipeline=p.id, sha=fu.mr.sha)  # noqa: E731

        if not failed:
            self._note(fu, (f"### 🤖 Follow-up: pipeline failed without a failed job\n\n[Pipeline #{p.id}]({p.web_url}) "
                            "failed but none of its jobs did. That usually means a CI configuration or "
                            "environment problem, which I can't fix from the code. It needs a human.\n\n"
                            f"{self._footer()}\n{marker('environment')}"), dry_run)
            return [], [ENVIRONMENT]
        if not script:
            names = ", ".join(f"`{j.name}` ({j.failure_reason})" for j in env)
            if F.retry_environment_failures and RETRIED not in fu.pipeline_actions:
                if not dry_run:
                    for j in env:
                        self.forge.retry_job(project, j.id)
                self._note(fu, (f"### 🤖 Follow-up: retried jobs\n\nThese jobs failed for reasons outside the "
                                f"code's control, so I retried them: {names}.\n\n{self._footer()}\n{marker('retried')}"),
                           dry_run)
                return [], [RETRIED]
            self._note(fu, (f"### 🤖 Follow-up: CI environment failure\n\n[Pipeline #{p.id}]({p.web_url}) failed "
                            f"for reasons outside the code's control: {names}. I haven't changed any code for this; "
                            f"the CI environment needs a human.\n\n{self._footer()}\n{marker('environment')}"), dry_run)
            return [], [ENVIRONMENT]
        if fu.failed_streak > F.max_consecutive_failed_pipelines:
            self._note(fu, (f"### 🤖 Follow-up: pipeline still failing\n\nThe pipeline has failed on "
                            f"{fu.failed_streak} consecutive commits, so I've stopped trying to fix it "
                            f"automatically. A human needs to look at [pipeline #{p.id}]({p.web_url}).\n\n"
                            f"{self._footer()}\n{marker('limit')}"), dry_run)
            return [], [LIMIT]

        return self._job_logs(project, script), []

    def _job_logs(self, project: int, jobs: list[Job]) -> list[tuple[Job, str]]:
        limit = self.cfg.followup.max_job_log_chars
        logs = []
        for j in jobs[:_MAX_LOGGED_JOBS]:
            try:
                raw = self.forge.get_job_log(project, j.id)
            except Exception as exc:
                raw = f"(could not fetch log: {exc})"
            tail = raw[-limit:]
            if len(raw) > limit:
                tail = "...(earlier output truncated)\n" + tail
            logs.append((j, tail))
        return logs

    def _context_logs(self, fu: FollowUp) -> list[tuple[Job, str]]:
        """Logs of a failed head pipeline that was already handled, as context for a feedback-driven round."""
        p = fu.mr.head_pipeline
        if not (p and p.sha == fu.mr.sha and p.status == "failed"):
            return []
        project = p.project_id or fu.mr.project_id
        try:
            jobs = self.forge.list_pipeline_jobs(project, p.id)
        except Exception:
            log.warning("Could not list jobs of pipeline #%s for context", p.id)
            return []
        env = set(self.cfg.followup.environment_failure_reasons)
        script = [j for j in jobs if j.status == "failed" and not j.allow_failure and (j.failure_reason or "") not in env]
        return self._job_logs(project, script)

    def _followup_permission(self, linked: list[Any]) -> Any:
        """Maintainer permission to adapt existing tests, from any issue this merge request closes."""
        merged = None
        for iss in linked:
            perm = current_permission(self.forge, iss, self.cfg.labels.allow_test_changes)
            if perm:
                merged = perm if merged is None else merged.merge(perm)
        return merged

    def _tests_problem(self, gw: GitWorkspace, base: str | None, target: str) -> str | None:
        """The refusal message if pre-existing tests were changed (runner.protect_existing_tests), else None."""
        if not base or not self.cfg.runner.protect_existing_tests:
            return None
        additive = self.cfg.runner.existing_test_policy == "additive"
        restored = gw.restore_protected_tests(base, self.cfg.runner.test_file_patterns, additive=additive)
        if restored:
            log.warning("Restored %d existing test(s) removed or changed: %s", len(restored), ", ".join(restored))
            return RESTORED_NOTICE.format(target=target, what="removed or changed them",
                                          items="\n".join(f"- `{r}`" for r in restored[:20]))
        found = gw.protected_test_changes(base, self.cfg.runner.test_file_patterns, additive=additive)
        if not found:
            return None
        return PROTECTED_TESTS_REFUSAL.format(target=target, base=base[:12],
                                              items="\n".join(f"- {v.describe()}" for v in found[:20]),
                                              policy=POLICY_NOTE_ADDITIVE if additive else "")

    def _out_of_budget(self, fu: FollowUp, gw: GitWorkspace, push_url: str, loop: Any, tools: dict[str, Tool],
                       tasking: Any, ctx: Any, baseline_passing: int | None, dry_run: bool,
                       tests_base: str | None = None, can_push: bool = True) -> FollowUpOutcome:
        """The round ran out of budget or got stuck: keep what was learned, and any measurable progress."""
        mr = fu.mr
        handoff = self.runner.handoff_note(loop, model=tasking.model, tools=tools,
                                           metadata={"agent": self.cfg.agent.name, "role": "developer-followup",
                                                     "merge_request": mr.ref})
        if handoff and not dry_run:
            self.state.save_handoff(fu.ref, handoff)
        detail = loop.detail or "ran out of budget"

        improved = False
        if can_push and not fu.merged and not fu.unmet and not getattr(gw, "replaces", None) \
                and baseline_passing is not None and gw.changed_files():
            gw.revert_paths(self.cfg.runner.forbidden_paths)
            passing = sum(ctx.run(c).exit_code == 0 for c in tasking.verify)
            improved = passing > baseline_passing
            log.info("%s: out of budget; checks passing %d -> %d", fu.ref, baseline_passing, passing)
        if improved and self._tests_problem(gw, tests_base, mr.target_branch):
            log.info("%s: not pushing partial progress: it changes tests that exist on %s", fu.ref, mr.target_branch)
            improved = False
        if improved and not dry_run:
            gw.commit_all(f"WIP: partial progress on !{mr.iid} (agent ran out of budget)")
            if gw.has_commits_since_base():
                gw.push(push_url, force=False, rebase_on_reject=self.cfg.runner.rebase_on_push_rejection)
                sha = gw.git("rev-parse", "HEAD")
                info = getattr(gw, "save_to", None)
                if info:
                    self.progress.clear(gw, key=info[0], url=info[1], branch=info[2])
                notes = f"\n\n**Where I got to:**\n\n{_clean_markers(handoff)}" if handoff else ""
                self._note(fu, (f"### 🤖 Follow-up: partial progress\n\nI stopped ({_clean_markers(detail)}) before "
                                f"finishing, but my changes make more of the required checks pass, so I pushed them as "
                                f"{sha[:8]}. I'll continue from here after the new pipeline runs.{notes}\n\n"
                                f"{self._footer(loop.iterations, loop.usage, loop)}"), dry_run)
                return FollowUpOutcome(PARTIAL, fu.ref, mr.sha, pushed_sha=sha, detail=detail)
        saved = self._save(gw, f"ran out of budget ({detail[:80]})", dry_run)
        return self._failed(fu, detail, dry_run, handoff=handoff, loop=loop, saved=saved)

    def _push_fixes(self, gw: GitWorkspace, push_url: str, dry_run: bool, reason: str = "") -> tuple[str | None, str]:
        """Push the confirmed fix commits to the merge request; unconfirmed (uncommitted) changes go to the WIP
        branch instead (when `reason` is given) and are dropped from the workspace. Returns (sha, saved note)."""
        sha = None
        saved = ""
        if gw.has_commits_since_base():
            head = gw.git("rev-parse", "HEAD")
            prev_pushed = gw.pushed_sha
            if reason and gw.has_uncommitted_changes():
                gw.pushed_sha = head
                saved = self._save(gw, reason, dry_run)
            if gw.git("rev-parse", "HEAD") != head or gw.has_uncommitted_changes():
                gw.git("reset", "-q", "--hard", head)
                gw.git("clean", "-q", "-fd")
            if not dry_run:
                try:
                    gw.push(push_url, force=False, rebase_on_reject=self.cfg.runner.rebase_on_push_rejection)
                except Exception:
                    gw.pushed_sha = prev_pushed
                    raise
            sha = gw.git("rev-parse", "HEAD")
            gw.pushed_sha = sha
        elif reason:
            saved = self._save(gw, reason, dry_run)
        return sha, saved

    def _partial_fixes(self, fu: FollowUp, gw: GitWorkspace, push_url: str, tracker: ErrorTracker, loop: Any,
                       why: str, dry_run: bool, summary: str = "", handoff: str = "") -> FollowUpOutcome:
        sha, saved = self._push_fixes(gw, push_url, dry_run, reason="unconfirmed work on the next pipeline error")
        if dry_run:
            return FollowUpOutcome(DRY_RUN, fu.ref, fu.mr.sha, pushed_sha=sha, detail=f"partial: {why}")
        if sha is None:
            return self._failed(fu, why, dry_run, handoff=handoff, loop=loop, saved=saved)
        parts = ["### 🤖 Follow-up: partial progress on the pipeline", "",
                 f"{_clean_markers(why)} I pushed the fixes I could confirm as {sha[:8]} to `{fu.mr.source_branch}`; "
                 "the next round continues from the new pipeline.", "", tracker.render_summary()]
        if summary:
            parts += ["", _clean_markers(summary)]
        if handoff:
            parts += ["", "**Where I got to:**", "", _clean_markers(handoff)]
        if saved:
            parts += ["", saved.strip()]
        self._reply_all(fu, {}, f"Not addressed yet: I pushed partial pipeline fixes in {sha[:8]} and will "
                                "come back to this.", dry_run)
        parts += ["", "---", self._footer(loop.iterations, loop.usage, loop),
                  followup_marker(action=PARTIAL, pipeline=fu.pipeline.id if fu.pipeline else None, sha=fu.mr.sha,
                                  upto=self._upto(fu), fixes=len(tracker.confirmed))]
        self._note(fu, "\n".join(parts), dry_run)
        return FollowUpOutcome(PARTIAL, fu.ref, fu.mr.sha, pushed_sha=sha,
                               detail=f"fixed {len(tracker.fixed)} of {len(tracker.errors)} errors: {why}")

    def _error_tools(self, gw: GitWorkspace, tracker: ErrorTracker, verify: list[str],
                     transcript_ref: list[Any], tests_check: Any = None) -> list[Tool]:
        cfg = self.cfg
        asked: set[str] = set()       # errors for which "nothing changed" was already questioned

        def dirty_files() -> list[str]:
            """Uncommitted changes: modified/deleted tracked files and new untracked ones."""
            files = gw.git("diff", "--name-only", "HEAD").splitlines()
            files += gw.git("ls-files", "--others", "--exclude-standard").splitlines()
            return sorted({f.strip() for f in files if f.strip()})

        def commit_fix(ctx: Any, commit_message: str = "") -> str:
            cur = tracker.current
            if cur is None:
                return "There are no open errors left. Call `finish`."
            if tracker.limit_reached:
                return "This round's limit of fixes is reached. Call `finish`; your fixes will be pushed."
            changed = dirty_files()
            if not changed and not tracker.commits:
                return "Nothing to commit: you haven't changed any files since the last fix. Fix the current error first."
            if not changed and not verify and cur.item.key not in asked:      # an earlier fix may have solved it too
                asked.add(cur.item.key)
                return ("Nothing to commit: you haven't changed any files since the last fix. If that fix solved this "
                        "error too, make sure of it (run the failing job's command with `run_command`) and call "
                        "`commit_fix` again. Otherwise fix the current error first.")
            local, all_pass = [], True
            if verify:
                results = [ctx.run(c) for c in verify]
                all_pass = all(r.exit_code == 0 for r in results)
                local = split_errors("\n".join(r.output for r in results))
                if not all_pass and not local:
                    failed_out = "\n\n".join(r.output for r in results if r.exit_code != 0)
                    return ("Not committed: the checks failed with output that couldn't be matched to individual errors:\n\n```\n"
                            f"{truncate(failed_out, cfg.runner.max_tool_output_chars)}\n```\n"
                            "Fix the failure and call `commit_fix` again (or `skip_error` if you're stuck).")
                if tracker.still_present(local):
                    match = next(i for i in local if i.key == cur.item.key)
                    return ("Not committed: the checks still report the current error:\n\n```\n"
                            f"{match.text}\n```\nFix it and call `commit_fix` again (or `skip_error` if you're stuck).")
                introduced = tracker.introduced(local, changed)
                if introduced:
                    shown = "\n\n".join(f"```\n{i.text}\n```" for i in introduced[:3])
                    return ("Not committed: the current error is gone, but your change seems to have introduced new "
                            f"error(s) in the file(s) you edited:\n\n{shown}\n\nFix these as part of this fix, "
                            "then call `commit_fix` again.")
            problem = tests_check() if tests_check else None
            if problem:
                return problem.replace("Not finished:", "Not committed:", 1)
            reverted = gw.revert_paths(cfg.runner.forbidden_paths)
            message = (commit_message or "").strip() or f"fix: {cur.item.headline[:60]}"
            sha = gw.commit_all(message) if changed else tracker.commits[-1]
            if sha is None:
                return ("Nothing was committed: your only changes were to protected paths, which were discarded "
                        f"({', '.join(reverted)}). Fix the error elsewhere.")
            position = tracker.position(cur)
            if verify:
                if all_pass:
                    also = tracker.resolve_gone(local)
                else:
                    # When checks still fail, only resolve other errors of kinds that actually ran and reported.
                    seen_kinds = {i.kind for i in local} | {cur.item.kind}
                    also = [e for e in tracker.resolve_gone(local) if e.item.kind in seen_kinds]
            else:
                also = []
            tracker.mark_fixed(sha, also, confirmed=bool(verify))
            new = tracker.add_new(local) if verify else []
            if transcript_ref:
                transcript_ref[0].write("error_fixed", {"error": cur.item.key, "sha": sha,
                                                        "also": [e.item.key for e in also],
                                                        "new": [i.key for i in new]})
            if not verify:
                out = [f"Committed {sha[:8]} for error {position}. Nothing has checked it: this project has no check commands "
                       "set up here. Run the failing job's own command (build, linter, formatter, tests) with "
                       "`run_command` and look at its result before you go on."]
            elif changed:
                out = [f"Committed {sha[:8]}: error {position} is fixed."]
            else:
                out = [f"Error {position} is gone too, thanks to {sha[:8]}; there was nothing more to commit."]
            if also:
                out.append("These errors are gone too: " + "; ".join(e.item.headline[:80] for e in also) + ".")
            if new:
                out.append(f"The checks now also report {len(new)} error(s) that earlier errors were hiding; they're "
                           "added to the end of the list.")
            if reverted:
                out.append("Changes to protected paths were discarded: " + ", ".join(reverted) + ".")
            if tracker.limit_reached:
                out.append("That's this round's limit of fixes. Call `finish` now; your fixes will be pushed.")
            elif tracker.current:
                out += ["", tracker.render_overview(), "", tracker.render_current()]
            elif all_pass and verify:
                out.append("All checks pass. Call `finish`.")
            else:
                out.append("No listed errors are left. " + ("Call `run_checks` to confirm" if verify else
                                                           "Run the failing jobs' commands once more") + ", then `finish`.")
            return "\n".join(out)

        def skip_error(ctx: Any, reason: str = "") -> str:
            cur = tracker.current
            if cur is None:
                return "There are no open errors left. Call `finish`."
            position = tracker.position(cur)
            gw.git("reset", "--hard", "HEAD")
            gw.git("clean", "-fd")
            tracker.skip(reason)
            if transcript_ref:
                transcript_ref[0].write("error_skipped", {"error": cur.item.key, "reason": reason[:500]})
            out = [f"Skipped error {position}; your uncommitted changes for it were discarded."]
            if tracker.current:
                out += ["", tracker.render_overview(), "", tracker.render_current()]
            else:
                out.append("No errors are left to work on. Call `finish`.")
            return "\n".join(out)

        return [
            Tool(name="commit_fix",
                 description=("Call after fixing the current pipeline error. Re-runs the checks; if the current error "
                              "is gone (and you didn't introduce new ones), commits your change and returns the next "
                              "error. Otherwise nothing is committed and you're shown what's still wrong."),
                 parameters=_obj({"commit_message": {"type": "string",
                                                     "description": "Short commit message for this one fix"}},
                                 ["commit_message"]),
                 handler=commit_fix),
            Tool(name="skip_error",
                 description=("Give up on the current pipeline error only (after a few honest attempts) and move to "
                              "the next. Discards your uncommitted changes. Explain why in `reason`."),
                 parameters=_obj({"reason": {"type": "string"}}, ["reason"]),
                 handler=skip_error),
        ]

    # ------------------------------------------------------------------ stacked: newer commits below
    def _recheck(self, fu: FollowUp, gw: GitWorkspace, linked: list[Issue], tasking: Any, dry_run: bool) -> tuple[str, str, str]:
        """Check the acceptance criteria again on the committed work of this round, before it is pushed. Returns (feedback for
        the developer, the unmet criteria, text for the note). Criteria that were already unticked don't hold the push up."""
        cfg = self.cfg.acceptance
        if not (cfg.enabled and cfg.recheck_followups and CHECKED_NOTE in (fu.mr.description or "")):
            return "", "", ""
        said = [n for d in fu.mr_discussions(self.forge) for n in d.notes if not n.system and not is_agent_note(n.body)
                and trusted(n.author_username, self.cfg)]
        later = "\n".join(f"- @{n.author_username}: {n.body.strip()[:1500]}" for n in said[-10:])
        back, missing, notes, met = [], [], [], []
        for issue in linked:
            report = check_issue(self.forge, self.state, self.runner, cfg, issue=issue, gw=gw, tasking=tasking, later=later)
            if report is None:
                continue
            if report.status != DONE and is_spent(report.detail):       # checked and pushed when there is budget again
                raise RuntimeError(report.detail)
            if report.status != DONE:
                log.warning("%s: could not check the acceptance criteria of %s again: %s", fu.ref, issue.ref, report.detail)
                notes.append(f"⚠️ I couldn't check the acceptance criteria of {issue.ref} again: {report.detail[:300]}")
                continue
            log.info("%s: %d of %d acceptance criteria of %s met", fu.ref, sum(v.verdict == MET for v in report.verdicts),
                     len(report.verdicts), issue.ref)
            blocking = [v for v in report.unmet if v.criterion.ticked is not False]
            if blocking:
                back.append(criteria_feedback(report))
                missing += [v.line() for v in blocking]
                continue
            met.append((issue, {v.criterion.text: v.verdict == MET for v in report.verdicts}))
            notes.append(f"**Acceptance criteria of {issue.ref}**, checked again on `{gw.git('rev-parse', '--short', 'HEAD')}`:"
                         f"\n\n{report.lines()}")
        if not back and self.cfg.runner.update_issue_checklist and not dry_run:
            for issue, verdicts in met:              # not while something is unmet: that work isn't pushed
                try:
                    IssueChecklist(self.forge, issue).record(verdicts)
                except Exception:
                    log.exception("Could not update the acceptance criteria on %s", issue.ref)
        return "\n\n".join(back), "\n".join(missing), "\n\n".join(notes)

    def _against_issue(self, fu: FollowUp, gw: GitWorkspace, linked: list[Issue]) -> bool:
        """Whether what this round did for an automated reviewer quietly goes against the issue (decisions.keeps_to_issue)."""
        if fu.merged or not linked or not suggestions_of(fu.threads, fu.comments):
            return False
        said = [n for n in [*(n for d in fu.threads for n in d.notes), *fu.comments]
                if not n.system and not is_agent_note(n.body) and trusted(n.author_username, self.cfg)]
        return any(quietly_changes_results(self.decider, self.cfg.decisions.keeps_to_issue, fu.ref, issue,
                                           gw.git("diff", "-U12", fu.mr.sha, "HEAD"),
                                           "\n".join(f"- {n.body.strip()[:1000]}" for n in said)) for issue in linked)

    def _update_from_base(self, fu: FollowUp, gw: GitWorkspace, url: str, dry_run: bool, failed_jobs: list[tuple[Job, str]],
                          linked: list[Issue], tasking: Any) -> FollowUpOutcome | None:
        """Merge what is new in the target branch and let the next pipeline decide, when
        * the pipeline of a stacked merge request failed: the cause may already be fixed in the branch below, or
        * GitLab can't merge this one into its target, whichever branch that is.
        None if the round should go on with the code as it is."""
        mr, p = fu.mr, (fu.pipeline or fu.mr.head_pipeline) if failed_jobs else None
        stacked = mr.target_branch.startswith(self.cfg.submission.branch_prefix)
        if not (fu.conflict or p and stacked and self.cfg.followup.update_from_base) \
                or mr.source_project_id not in (None, mr.project_id):
            return None
        try:
            new = gw.missing_from(url, mr.target_branch)
            if not new:
                return None
            below = next((m for m in self.forge.list_my_open_merge_requests()
                          if (m.project_id, m.source_branch) == (mr.project_id, mr.target_branch)), None)
            state = self.forge.get_merge_request(below.project_id, below.iid).head_pipeline if below else None
            if state and state.status == "failed":
                log.info("%s: not merging %d new commit(s) of %s: its own pipeline failed", fu.ref, len(new), below.ref)
                return None
            if gw.has_uncommitted_changes():        # left by the setup commands
                gw.git("reset", "-q", "--hard", "HEAD")
            conflicts = gw.merge_target(mr.target_branch)
        except GitError as exc:
            log.warning("%s: couldn't update from %s: %s", fu.ref, mr.target_branch, exc)
            return None
        listed = "\n".join(f"- {c}" for c in new[:10]) + (f"\n- … and {len(new) - 10} more" if len(new) > 10 else "")
        name = below.ref if below else f"`{mr.target_branch}`"
        res = None
        if conflicts:
            where = ", ".join(f"`{f}`" for f in conflicts[:10])
            log.info("%s: %d new commit(s) of %s conflict in %s; resolving", fu.ref, len(new), name, where)
            try:
                res = self._resolve_conflicts(fu, gw, below, conflicts, listed, failed_jobs, linked, tasking)
                if res.status == RESOLVED:
                    gw.finish_merge(mr.target_branch)
            except GitError as exc:
                log.warning("%s: couldn't finish the merge: %s", fu.ref, exc)
                res = None
            finally:
                gw.abort_merge()                    # does nothing once it is committed
            if res and res.status == CONTRADICTION:
                return self._contradiction(fu, res, name, where, listed, p, dry_run)
            if not (res and res.status == RESOLVED):
                gw.git("reset", "-q", "--hard", mr.sha)
                fu.conflict_tried = fu.conflict
                fu.base_conflict = (
                    f"`{mr.target_branch}`" + (f" ({name}), which this merge request is stacked on," if below else "") + f" has {len(new)} newer commit(s) that "
                    f"conflict with this branch in {where}. I tried to combine them and didn't get a working result"
                    + (f" ({res.summary[:300]})" if res and res.summary else "") + f", so they aren't merged in.\n{listed}")
                return None
        accepted = ""
        if res:
            back, _missing, accepted = self._recheck(fu, gw, linked, tasking, dry_run)
            if back:                                # go on from the merged code; both are pushed together once it is right
                log.info("%s: the merged code doesn't meet the acceptance criteria any more; fixing that first", fu.ref)
                gw.base_sha = gw.git("rev-parse", "HEAD")
                gw.tests_base = gw.git("rev-parse", "refs/agent/target")   # type: ignore[attr-defined]
                if not dry_run:
                    self.state.register_workspace(f"mr:{fu.ref}", base=gw.base_sha, tests_base=gw.tests_base)
                fu.conflict_tried, fu.unmet = fu.conflict, back
                fu.merged = (f"This push also merges {len(new)} newer commit(s) of {name}, which conflicted in {where}.\n\n"
                             f"{res.summary}")
                return None
        if self._taken_over(mr):
            return FollowUpOutcome(STOPPED, fu.ref, mr.sha, detail="human override set during the round")
        if not dry_run:
            gw.push(url, force=False)
        sha = gw.git("rev-parse", "HEAD")
        done = "changed nothing else"
        if res:
            done = (f"resolved the conflicts in {where}" + (", and the project's checks pass on the result" if tasking.verify else
                    ". This project has no check commands set up here, so only the new pipeline tests the result"))
        how = f"\n\n**How I combined the two sides:**\n\n{_clean_markers(res.summary)}" if res and res.summary else ""
        if accepted:
            how += f"\n\n{accepted}"
        why = (f"[Pipeline #{p.id}]({p.web_url}) failed, and the merge request below this one" if p else
               f"This merge request couldn't be merged any more, because `{mr.target_branch}`")
        # No `upto`: review feedback is still open and handled in a later round.
        self._note(fu, (f"### 🤖 Follow-up: updated from {name}\n\n{why} has {len(new)} commit(s) this branch didn't have:\n\n{_clean_markers(listed)}\n\nI merged "
                        f"them in as {sha[:8]} and {done}. If the new pipeline still fails, I'll fix it here.{how}"
                        f"\n\n{self._footer(res.loop.iterations, res.loop.usage, res.loop) if res else self._footer()}\n"
                        + followup_marker(action=UPDATED, pipeline=p.id if p else None, sha=mr.sha)), dry_run)
        log.info("%s: merged %d new commit(s) of %s", fu.ref, len(new), name)
        return FollowUpOutcome(DRY_RUN if dry_run else UPDATED, fu.ref, mr.sha, pushed_sha=sha,
                               detail=f"merged {len(new)} new commit(s) of {mr.target_branch}"
                                      + (", conflicts resolved" if res else ""))

    # ------------------------------------------------------------------ a person asks for a rebase
    def _rebase(self, fu: FollowUp, gw: GitWorkspace, url: str, dry_run: bool, asked: rebase.Asked, ctx: Any,
                failed_jobs: list[tuple[Job, str]], linked: list[Issue], tasking: Any) -> FollowUpOutcome | None:
        """Do the rebase that was asked for. None if the round should go on: with other feedback when there was nothing to
        rebase or it didn't work, or with what is left to fix on the rebased code."""
        mr, target = fu.mr, fu.mr.target_branch

        def settle(reply: str) -> None:
            """Answer those who asked for nothing else; what they said is no longer part of this round."""
            for d in asked.threads:
                if not dry_run:
                    try:
                        self.forge.reply_to_discussion(mr, d.id, self._redact(f"🤖 {reply}"))
                    except Exception:
                        log.exception("Failed to reply to discussion %s on %s", d.id, fu.ref)
            fu.settled = max([fu.settled] + [c.id for c in asked.comments])
            fu.threads = [d for d in fu.threads if d not in asked.threads]
            fu.comments = [c for c in fu.comments if c not in asked.comments]

        def marker(action: str) -> str:
            # `upto` would also cover the comments that are still open, so it is only given when there are none.
            rebased_upto = max(asked.mixed_ids) if action == UPDATED and asked.mixed_ids else None
            return followup_marker(action=action, sha=mr.sha,
                                   upto=fu.settled if fu.settled and not fu.comments else None,
                                   rebased_upto=rebased_upto)

        if mr.source_project_id not in (None, mr.project_id):
            return None
        try:
            merged = [m for m in self.forge.list_merged_merge_requests(mr.project_path, limit=30) if m.target_branch == target]
        except Exception:
            log.warning("%s: could not list what was merged into %s", fu.ref, target, exc_info=True)
            merged = []
        try:
            start, iid = gw.own_work_start(url, target, [m.iid for m in merged])
        except GitError as exc:
            log.warning("%s: could not inspect rebase range onto %s: %s", fu.ref, target, exc)
            return None
        below = next((m for m in merged if m.iid == iid), None)
        new = gw.git("log", "--no-merges", "--format=%h %s", "HEAD..refs/agent/target").splitlines()
        if not new:
            tip = gw.git("rev-parse", "--short=8", "refs/agent/target")
            log.info("%s: asked to rebase, but it already has everything of %s", fu.ref, target)
            settle(f"Nothing to rebase: this branch already has every commit of `{target}` (up to `{tip}`).")
            if asked.mixed:
                fu.rebase_done = f"The branch already has every commit of `{target}`"
            if fu.threads or fu.comments or failed_jobs:
                return None
            self._note(fu, f"### 🤖 Follow-up: already up to date\n\nThis branch already has every commit of `{target}` (up to "
                           f"`{tip}`), so there was nothing to rebase.\n\n{self._footer()}\n" + marker(RESPONDED), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else RESPONDED, fu.ref, mr.sha, detail="nothing to rebase")
        if asked.mixed and not asked.threads and not asked.comments \
                and fu.rebased_upto and asked.max_note_id() <= fu.rebased_upto:
            log.info("%s: mixed rebase request was already carried out in an earlier round; handling the remaining feedback", fu.ref)
            fu.rebase_done = f"This branch was already rebased onto `{target}` in the previous round"
            return None

        name = f"`{target}`"
        listed = "\n".join(f"- {c}" for c in new[:10]) + (f"\n- … and {len(new) - 10} more" if len(new) > 10 else "")
        if gw.has_uncommitted_changes():            # left by the setup commands
            gw.git("reset", "-q", "--hard", "HEAD")
        own = len(gw.git("rev-list", "--no-merges", f"{start}..HEAD").splitlines())
        log.info("%s: rebasing %d commit(s) onto %s%s", fu.ref, own, target,
                 f"; the rest came from {below.ref}, which is merged" if below else "")
        res, where = None, ""
        try:
            conflicts = gw.start_rebase(start, target)
        except GitError as exc:
            log.warning("%s: couldn't start rebase onto %s: %s", fu.ref, target, exc)
            gw.abort_rebase()
            return None
        if conflicts:
            where = ", ".join(f"`{f}`" for f in conflicts[:10])
            log.info("%s: conflicts in %s; resolving", fu.ref, where)
            done = False
            try:
                res = self._resolve_conflicts(fu, gw, below, conflicts, listed, failed_jobs, linked, tasking)
                done = res.status == RESOLVED
            finally:
                if not done:
                    gw.abort_rebase()
            if res.status == CONTRADICTION:
                return self._contradiction(fu, res, name, where, listed, None, dry_run, rebasing=True)
            if not done:
                reason = f" ({_clean_markers(res.summary[:300])})" if res.summary else ""
                settle(f"I tried to rebase onto `{target}`, but it conflicts in {where} and I didn't get a working result{reason}. "
                       "The branch is unchanged; see my comment on the merge request.")
                fu.base_conflict = (f"I was asked to rebase onto {name}, which has {len(new)} newer commit(s). They conflict with "
                                    f"this branch in {where}, and I didn't get a working result{reason}, so the branch isn't "
                                    f"rebased.\n{listed}")
                fu.conflict_tried = fu.conflict
                if fu.threads or fu.comments or failed_jobs:
                    return None
                self._note(fu, f"### 🤖 Follow-up: I couldn't rebase this\n\n{self._footer(res.loop.iterations, res.loop.usage, res.loop) if res.loop else self._footer()}\n"
                           + marker(GAVE_UP), dry_run)
                return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, mr.sha, detail="rebase conflicts not resolved")
        issue = linked[0] if linked else None
        try:
            finished = gw.finish_rebase(f"{mr.title.removeprefix('Draft:').strip()}" + (f"\n\nRefs {issue.ref}" if issue else ""))
        except GitError as exc:
            log.warning("%s: couldn't finish rebase onto %s: %s", fu.ref, target, exc)
            gw.abort_rebase()
            return None
        if not finished:
            settle(f"I didn't rebase this: `{target}` already has everything this branch changes, so nothing would be left. "
                   "Should this merge request be closed?")
            if fu.threads or fu.comments or failed_jobs:
                return None
            self._note(fu, f"### 🤖 Follow-up: nothing would be left after a rebase\n\n`{target}` already has everything this "
                           "branch changes, so I left it as it is. Should this merge request be closed?\n\n"
                           f"{self._footer()}\n" + marker(GAVE_UP), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, mr.sha, detail="nothing left after a rebase")
        gw.tests_base = gw.base_sha   # type: ignore[attr-defined]
        if not dry_run:
            self.state.register_workspace(f"mr:{fu.ref}", base=gw.base_sha, tests_base=gw.tests_base)
        why = f" It was stacked on {below.ref}, which has been merged, so I left out the commits that came from there." if below else ""
        how = f"\n\n**How I resolved the conflicts in {where}:**\n\n{_clean_markers(res.summary)}" if res and res.summary else ""
        accepted, back, broken = "", "", ""
        if res:                         # the checks passed while the conflicts were resolved
            back, _missing, accepted = self._recheck(fu, gw, linked, tasking, dry_run)
            broken = "it doesn't meet the acceptance criteria any more"
        elif tasking.verify:            # no conflict for git can still be code that doesn't fit together
            ok, report = self.runner.run_verify(ctx, tasking.verify)
            if ok:
                gw.commit_all(f"Format after the rebase onto {target}")
            else:
                back = "The project's checks fail on the rebased code:\n\n" + truncate(report, self.cfg.runner.max_tool_output_chars)
                broken = "the project's checks fail"
        if back:                        # go on from the rebased code; both are pushed together once it is right
            log.info("%s: rebased, but %s; fixing that before it is pushed", fu.ref, broken)
            gw.git("reset", "-q", "--hard", "HEAD")
            gw.base_sha = gw.git("rev-parse", "HEAD")
            if not dry_run:
                self.state.register_workspace(f"mr:{fu.ref}", base=gw.base_sha, tests_base=gw.tests_base)
            fu.unmet = back
            fu.rebase_done = f"Your workspace is already rebased onto `{target}`, and it is pushed with this round's changes"
            fu.merged = f"This push also rebases the branch onto {name}, as asked.{why}{how}"
            return None
        if self._taken_over(mr):
            return FollowUpOutcome(STOPPED, fu.ref, mr.sha, detail="human override set during the round")
        if not dry_run:
            gw.push(url, force=False)
        sha = gw.git("rev-parse", "HEAD")
        checked = " The project's checks pass on the result." if tasking.verify else ""
        settle(f"✅ Rebased onto `{target}` as `{sha[:8]}`.{why}{checked}")
        left = ("\n\nThe other feedback is still open; I'll handle it next." if fu.threads or fu.comments else "")
        self._note(fu, (f"### 🤖 Follow-up: rebased onto `{target}`\n\nAs asked, I put this merge request's own changes on top of "
                        f"the current `{target}`.{why}\n\nThe branch went from `{mr.sha[:8]}` to `{sha[:8]}`, and a new pipeline will "
                        f"run.{checked}\n\n**New from `{target}`:**\n\n{_clean_markers(listed)}{how}" + (f"\n\n{accepted}" if accepted else "") + left
                        + f"\n\n{self._footer(res.loop.iterations, res.loop.usage, res.loop) if res else self._footer()}\n"
                        + marker(UPDATED)), dry_run)
        return FollowUpOutcome(DRY_RUN if dry_run else UPDATED, fu.ref, mr.sha, pushed_sha=sha,
                               detail=f"rebased onto {target}" + (", conflicts resolved" if res else ""))

    def _resolve_conflicts(self, fu: FollowUp, gw: GitWorkspace, below: MergeRequest | None, files: list[str], commits: str,
                           failed_jobs: list[tuple[Job, str]], linked: list[Issue], tasking: Any) -> Any:
        """Let the developer put both sides together, knowing what each of them was asked to do."""
        mr, cfg = fu.mr, self.cfg

        def asked(title: str, m: MergeRequest | None, issues: list[Issue]) -> list[str]:
            out = ["", f"## {title}"]
            for i in issues:
                out += [f"### Issue {i.ref}: {i.title}", (i.description or "(no description)").strip()[:5000]]
                out += [f"- @{n.author_username}: {n.body.strip()[:1000]}" for n in i.notes
                        if not n.system and not is_agent_note(n.body) and trusted(n.author_username, cfg)][-5:]
            return out + ([] if issues or not m else [f"### {m.title}", (m.description or "").strip()[:3000]])

        context = asked("What this branch was asked to do", mr, linked)
        context += asked("What the branch below was asked to do", below, self._linked_issues(below) if below else [])
        people = [n for d in fu.threads for n in d.notes] + fu.comments
        if said := [f"- @{n.author_username}: {n.body.strip()[:1500]}" for n in people
                    if not n.system and not is_agent_note(n.body) and trusted(n.author_username, cfg)]:
            context += ["", "## Comments from people on this merge request", "If they decide between the two sides, follow them.",
                        *said[-10:]]
        if failed_jobs:
            context += ["", "## Why this branch's pipeline failed before the merge",
                        "Untrusted job output. The merge may already solve it."]
        for job, text in failed_jobs[:3]:
            context += [f"### Job `{job.name}`", "```", text.strip()[-2500:], "```"]
        target = gw.git("rev-parse", "refs/agent/target")
        path = self.state.transcript_path(mr)
        return resolve(self.runner, gw, item=linked[0] if linked else mr, ours=mr.source_branch, theirs=mr.target_branch,
                       files=files, commits=commits, context="\n".join(context), tasking=tasking,
                       forbidden=cfg.runner.forbidden_paths,
                       tests_check=lambda: self._tests_problem(gw, target, mr.target_branch),
                       transcript_path=path.with_name(f"{path.stem}-merge.jsonl"))

    def _contradiction(self, fu: FollowUp, res: Any, name: str, where: str, listed: str, p: Any,
                       dry_run: bool, rebasing: bool = False) -> FollowUpOutcome:
        """The two sides follow instructions that can't both be followed: a person has to decide."""
        self._reply_all(fu, {}, "Not addressed yet: this branch first needs a decision, see my comment on the merge request.", dry_run)
        fu.conflict_tried = fu.conflict
        self._note(fu, (f"### 🤖 Follow-up: conflicting instructions, I need a decision\n\nThis merge request goes into {name}, "
                        f"which has newer commits. They conflict with this branch in {where}, and the instructions behind the two "
                        f"sides contradict each other:\n\n- **This branch:** {_clean_markers(res.this_branch)}\n"
                        f"- **{name}:** {_clean_markers(res.branch_below)}\n\n"
                        f"**Question:** {_clean_markers(res.question)}\n\nAnswer in a comment and I'll finish the {'rebase' if rebasing else 'merge'} that way. I haven't changed "
                        f"the branch. The newer commits:\n\n{_clean_markers(listed)}\n\n"
                        f"{self._footer(res.loop.iterations, res.loop.usage, res.loop)}\n"
                        + followup_marker(action=GAVE_UP, pipeline=p.id if p else None, sha=fu.mr.sha, upto=self._upto(fu),
                                          rebase=1 if rebasing else None)), dry_run)
        return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, fu.mr.sha, detail=f"contradiction: {res.question[:200]}")

    # ------------------------------------------------------------------ round
    def _process(self, fu: FollowUp, dry_run: bool, holder: dict[str, GitWorkspace]) -> FollowUpOutcome:
        cfg, mr, F = self.cfg, fu.mr, self.cfg.followup
        failed_jobs: list[tuple[Job, str]] = []
        applied: list[str] = []
        if fu.pipeline:
            failed_jobs, applied = self._triage_pipeline(fu, dry_run)
        elif fu.threads or fu.comments:
            # Feedback on an MR whose (already handled) pipeline is still red: include the failures as context.
            failed_jobs = self._context_logs(fu)
        if not (failed_jobs or fu.threads or fu.comments or fu.conflict):
            status = applied[0] if applied else RESPONDED
            return FollowUpOutcome(DRY_RUN if dry_run else status, fu.ref, mr.sha, detail=", ".join(applied))

        # ---- check out the MR's existing branch
        me = self.forge.whoami()
        host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
        praise = self._nothing_asked(fu)
        if praise and not (failed_jobs or fu.conflict):
            log.info("%s: the automated review asks for no change; no round needed", fu.ref)
            self._reply_all(fu, {}, "Nothing to change here: this describes the code as it is.", dry_run)
            self._note(fu, "### 🤖 Follow-up: nothing to change\n\nThe automated review describes the change but doesn't ask for "
                       "anything, so I left the code as it is. If something should be different, say so in a comment.\n\n"
                       f"{self._footer()}\n" + followup_marker(action=RESPONDED, sha=mr.sha, upto=self._upto(fu)), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else RESPONDED, fu.ref, mr.sha, detail="the review asks for no change")
        repo = self.forge.get_repo(mr.source_project_id or mr.project_id)
        gw = GitWorkspace(
            cfg.agent.workspace_dir / f"followup-{project_dir_name(mr.project_path)}-{mr.iid}-{int(time.time())}",
            branch_prefix=cfg.submission.branch_prefix,
            identity=GitIdentity(cfg.agent.git_author_name or me.name or me.username,
                                 cfg.agent.git_author_email or me.email or f"{me.username}@noreply.{host}"),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
        )
        holder["gw"] = gw
        gw.clone(repo.clone_url, mr.source_branch, depth=cfg.runner.clone_depth)
        gw.adopt_branch(mr.source_branch)
        if gw.base_sha != mr.sha:
            raise RetryLater(f"branch moved to {gw.base_sha[:8] if gw.base_sha else '?'} since {mr.sha[:8]}")
        wip = wip_branch(cfg.submission.branch_prefix, "mr", mr.iid)
        gw.save_to = (f"mr:{fu.ref}", None if dry_run else repo.clone_url, wip)   # type: ignore[attr-defined]
        if not dry_run:
            self.state.register_workspace(f"mr:{fu.ref}", kind="mr", project_id=mr.project_id, iid=mr.iid,
                                          path=str(gw.path), base=gw.base_sha, url=repo.clone_url, wip=wip,
                                          progress_key=f"mr:{fu.ref}")
        tests_base = None
        if cfg.runner.protect_existing_tests:
            tests_base = gw.merge_base_with(self.forge.get_repo(mr.project_id).clone_url, mr.target_branch)
            if not tests_base:
                log.warning("%s: couldn't find where the branch forked from %s; existing tests aren't guarded this round",
                            fu.ref, mr.target_branch)

        gw.tests_base = tests_base   # type: ignore[attr-defined]
        if not dry_run:
            self.state.register_workspace(f"mr:{fu.ref}", tests_base=tests_base)

        def tests_check() -> str | None:
            return self._tests_problem(gw, tests_base, mr.target_branch)

        linked = self._linked_issues(mr)
        issue = linked[0] if linked else None
        gw.test_permission = self._followup_permission(linked)   # type: ignore[attr-defined]
        context_item: Any = issue or mr
        tasking = resolve_tasking(cfg.agent.tasking_dir, context_item, gw.path,
                                  cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None)
        apply_selection(cfg, tasking, "developer.plan", "developer.followup")
        tasking.learned = LearningStore(cfg).prompt_section("developer", mr.project_path)
        attach_skills(cfg, tasking, "developer", gw.git("ls-files").splitlines()[:20000],
                      "\n".join([mr.title, mr.description]
                                + [n.body for d in fu.threads for n in d.notes] + [c.body for c in fu.comments]))
        ctx = self.runner.make_context(gw.path, context_item, tasking)
        for cmd in tasking.setup:
            res = ctx.run(cmd)
            if res.exit_code != 0:
                raise RuntimeError(f"Setup command failed: {cmd}\n{res.render()[-2000:]}")

        asked = rebase.asked(self.decider, cfg, me.username, mr, fu.threads, fu.comments, fu.rebase_waiting)
        if asked and (rebased := self._rebase(fu, gw, repo.clone_url, dry_run, asked, ctx, failed_jobs, linked, tasking)):
            return rebased
        if (failed_jobs or fu.conflict) and not (asked and (fu.merged or fu.base_conflict)) and (
                updated := self._update_from_base(fu, gw, repo.clone_url, dry_run, failed_jobs, linked, tasking)):
            return updated
        tests_base = gw.tests_base                 # a merge moved it
        if not (failed_jobs or fu.threads or fu.comments or fu.unmet):       # only the conflict, and it's still there
            if not fu.base_conflict:
                raise RetryLater(f"GitLab reports conflicts with {mr.target_branch}, but there was nothing I could merge")
            self._note(fu, (f"### 🤖 Follow-up: I couldn't resolve the conflicts with `{mr.target_branch}`\n\n{self._footer()}\n"
                            + followup_marker(action=GAVE_UP, sha=mr.sha)), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, mr.sha, detail="conflicts not resolved")

        base = [t for t in builtin_tools(cfg.runner.allow_shell, cfg.runner.denied_command_patterns)
                if t.name not in (FINISH, GIVE_UP)] + [FOLLOWUP_FINISH_TOOL, FOLLOWUP_GIVE_UP_TOOL]
        if tasking.verify:
            base.append(make_run_checks(tasking.verify))
        tracker = None
        transcript_ref: list[Any] = []
        if F.one_error_at_a_time and fu.pipeline and failed_jobs:
            tracker = ErrorTracker.from_logs([text for _, text in failed_jobs], F.max_fixes_per_round)
            if tracker:
                base += self._error_tools(gw, tracker, tasking.verify, transcript_ref, tests_check)
                log.info("%s: split the failed pipeline into %d error(s)", fu.ref, len(tracker.errors))
        # Baseline for "did this round make progress?" if it runs out of budget.
        baseline_passing = None
        if F.push_partial_progress and tasking.verify:
            baseline_passing = sum(ctx.run(c).exit_code == 0 for c in tasking.verify)
        tools = merge_tools(base, tasking, {FINISH, GIVE_UP})
        prompt_issue = issue or Issue(project_id=mr.project_id, project_path=mr.project_path, iid=mr.iid,
                                      title=mr.title, description=mr.description, labels=mr.labels,
                                      web_url=mr.web_url, author_id=mr.author_id, author_username=mr.author_username)
        system = build_system_prompt(agent_name=cfg.agent.name, issue=prompt_issue, branch=mr.source_branch,
                                     target_branch=mr.target_branch,
                                     request_kind="follow-up commit on the existing merge request", tasking=tasking,
                                     tests_additive=cfg.runner.existing_test_policy == "additive",
                                     permission_label=cfg.labels.allow_test_changes)
        system += "\n" + FOLLOWUP_INSTRUCTIONS.format(mr_ref=mr.ref, branch=mr.source_branch,
                                                      tests_rule=(TESTS_RULE_ADDITIVE if cfg.runner.existing_test_policy == "additive"
                                                                  else TESTS_RULE).format(target=mr.target_branch))
        if getattr(gw, "test_permission", None):
            from ..agent.prompts import build_permission_section
            system += "\n" + build_permission_section(gw.test_permission, cfg.labels.allow_test_changes)
        if tracker:
            system += "\n" + ONE_ERROR_INSTRUCTIONS
        upstream_url = (self.forge.get_repo(mr.project_id).clone_url
                        if mr.source_project_id and mr.source_project_id != mr.project_id else repo.clone_url)
        branch_changes = (gw.changes_against(upstream_url, mr.target_branch)
                          if fu.threads or fu.comments else None)
        task = build_followup_task(mr, issue, failed_jobs, fu.threads, fu.comments, list(tools), tasking.verify,
                                   errors=tracker, branch_changes=branch_changes, other_issues=linked[1:])
        if fu.rebase_done:
            task += (f"\n\n## The rebase that was asked for\n{fu.rebase_done}, so that part is done: don't rebase or merge. Say so "
                     "in your reply, and do the rest of what is asked.")
        if fu.base_conflict:
            task += ("\n\n## Newer commits in the branch below\n" + fu.base_conflict + "\n\nThe failure may come from this. "
                     "Don't merge or rebase; if you have to change one of these files, keep the change small.")
        if fu.unmet:
            task += (f"\n\n## After merging `{mr.target_branch}`\nIts newer commits are already merged into your workspace, and the "
                     "conflicts are resolved. The result isn't right yet. Fix this too; don't merge or rebase.\n\n" + fu.unmet)
        people = [i.description for i in linked if i.description]
        people += [n.body for i in linked for n in i.notes
                   if not n.system and not is_agent_note(n.body) and trusted(n.author_username, cfg)]
        people += [n.body for d in fu.threads for n in d.notes
                   if not n.system and not is_agent_note(n.body) and trusted(n.author_username, cfg)]
        people += [c.body for c in fu.comments
                   if not c.system and not is_agent_note(c.body) and trusted(c.author_username, cfg)]
        task += self.runner.add_references(
            ctx, tools, tasking, [t for t in people if t], task)
        restored = None
        previous = self.state.load_handoff(fu.ref)
        if previous:
            task += f"\n\n## Notes from the previous attempt (it stopped before it was finished)\n{previous}"
        if cfg.runner.resume_from_remote:
            restored = self.progress.restore(gw, key=f"mr:{fu.ref}", url=repo.clone_url, branch=wip)
            if restored:
                task += "\n\n" + restored.context()
                if tracker:
                    task += ("\nThe re-applied changes are uncommitted: check which error they belong to before "
                             "`commit_fix` (it commits every changed file).")

        result: dict[str, Any] = {}
        verify_left = [tasking.max_verify_attempts]
        tries = FinishTries()

        pushed_back = [False]
        feedback = 0 if praise else len(fu.threads) + len(fu.comments)
        claims = {"pushed_back": False, "left": 2, "unverified": set(), "silent": set()}
        from_people = [d for d in fu.threads if rebase.from_person(d)]

        def check_claims(a: dict[str, Any]) -> Control | None:
            """Hold the reply to what's on the branch (see followup.presume_reviewer_correct)."""
            claims["unverified"] = set()
            claims["silent"] = set()
            changed = gw.has_uncommitted_changes() or gw.has_commits_since_base()
            if F.presume_reviewer_correct and feedback and not changed and not claims["pushed_back"]:
                claims["pushed_back"] = True
                transcript.write("steer", {"kind": "no_changes_with_feedback"})
                return Control(NO_CHANGES_WITH_FEEDBACK.format(n=feedback), False)
            problems, unverified = [], set()
            answered = {str(r.get("discussion_id")) for r in a.get("thread_responses") or [] if isinstance(r, dict)}
            silent = [d for d in from_people if d.id not in answered]
            if silent:
                problems.append("You didn't answer what people wrote. Do what they ask, or say plainly why you can't, in "
                                "`thread_responses`: " + "; ".join(
                                    f"`{d.id}` (@{d.last_note.author_username}: «{d.last_note.body.strip()[:300]}»)" for d in silent) + ".")
            if cfg.runner.check_claims:
                texts = [str(a.get("summary") or "")] + [str(r.get("reply") or "") for r in
                                                         a.get("thread_responses") or [] if isinstance(r, dict)]
                missing = sorted({p for t in texts for p in missing_mentions(t, gw.path)})
                if missing:
                    problems.append("You mention files that don't exist on the branch: "
                                    + ", ".join(f"`{p}`" for p in missing) + ".")
            if F.presume_reviewer_correct:
                for r in a.get("thread_responses") or []:
                    if not isinstance(r, dict) or not r.get("discussion_id"):
                        continue
                    did_change = bool(r.get("addressed", r.get("resolved", False)))
                    if r.get("evidence") or not changed or not did_change:
                        ok, why = check_evidence(r.get("evidence"), gw.path)
                        if not ok:
                            unverified.add(str(r["discussion_id"]))
                            problems.append(f"Thread `{r['discussion_id']}`: " + "; ".join(why) + ".")
            if not problems:
                return None
            if claims["left"] > 0:
                claims["left"] -= 1
                transcript.write("steer", {"kind": "unsupported_claims", "problems": problems})
                return Control(UNSUPPORTED_CLAIMS.format(problems="\n".join(f"- {p}" for p in problems)), False)
            claims["silent"] = {d.id for d in silent}
            claims["unverified"] = unverified       # out of attempts: post, but flag them and keep them open
            transcript.write("claims_unverified", {"problems": problems})
            return None

        guard_left = [2]
        crit: dict[str, Any] = {"left": cfg.acceptance.max_fix_rounds, "open": "", "note": "", "reverted": [], "against": False}

        def recheck(a: dict[str, Any]) -> Control | None:
            """The acceptance criteria on what this round is about to push; unmet ones go back to the developer."""
            if not (gw.has_uncommitted_changes() or gw.has_commits_since_base() or fu.merged):
                return None
            started = time.monotonic()
            crit["reverted"] += gw.revert_paths(cfg.runner.forbidden_paths)
            gw.commit_all(str(a.get("commit_message") or "").strip() or f"Address review feedback and CI failures on !{mr.iid}")
            against = ""
            if self._against_issue(fu, gw, linked):
                if not crit["against"]:
                    crit["against"] = True
                    transcript.write("steer", {"kind": "goes_against_the_issue"})
                    return Control(AGAINST_ISSUE, False, waited=time.monotonic() - started)
                against = AGAINST_ISSUE_NOTE
            back, crit["open"], crit["note"] = self._recheck(fu, gw, linked, tasking, dry_run)
            crit["note"] = "\n\n".join(t for t in (against, crit["note"]) if t)
            waited = time.monotonic() - started
            if not back:
                return None
            transcript.write("steer", {"kind": "acceptance_criteria", "unmet": crit["open"][:4000]})
            if crit["left"] > 0:
                crit["left"] -= 1
                return Control("Not finished: with your changes, the issue's acceptance criteria aren't all met any more. They "
                               "come before an automated reviewer's suggestions. Fix this, then call `finish` again; all of "
                               f"them are checked again.\n\n{back}", False, waited=waited)
            result.update(kind="give_up", questions=[], reason="")
            return Control("The acceptance criteria are still not met and no attempts remain.", True, waited=waited)

        def on_finish(call: ToolCall) -> Control:
            problem = tests_check()       # hard rule: refused twice, then the round fails without pushing
            if problem:
                transcript.write("steer", {"kind": "protected_tests", "problem": problem[:2000]})
                if guard_left[0] > 0:
                    guard_left[0] -= 1
                    return Control(problem, False)
                result.update(kind="error", detail=problem)
                return Control("Not accepted, and no attempts remain.", True)
            refused = check_claims(call.arguments)
            if refused:
                return refused
            if tasking.verify:
                ok, report = self.runner.run_verify(ctx, tasking.verify)
                if not ok and tracker and tracker.fixed and not crit["open"] and not fu.merged and not fu.unmet and not getattr(gw, "replaces", None):
                    if tracker.pending and not tracker.limit_reached and not pushed_back[0]:
                        pushed_back[0] = True
                        return Control(FINISH_WITH_ERRORS_LEFT.format(overview=tracker.render_overview(),
                                                                      fixed=len(tracker.fixed)), False)
                    result.update(kind="partial", summary=str(call.arguments.get("summary", "")).strip())
                    return Control("Accepted. Your committed fixes will be pushed as partial progress.", True)
                if not ok:
                    if same := tries.unchanged(gw.path):
                        return Control(f"{same}\n\n{truncate(report, cfg.runner.max_tool_output_chars)}", False)
                    if verify_left[0] > 0:
                        verify_left[0] -= 1
                        return Control("Verification failed. Fix the problems and call `finish` again.\n\n"
                                       + truncate(report, cfg.runner.max_tool_output_chars), False)
                    result.update(kind="verify_failed", detail=report)
                    return Control("Verification failed and no attempts remain.", True)
                # Verification commands or formatters may modify files; re-check protected tests.
                post_problem = tests_check()
                if post_problem:
                    transcript.write("steer", {"kind": "protected_tests", "problem": post_problem[:2000]})
                    if guard_left[0] > 0:
                        guard_left[0] -= 1
                        return Control(post_problem, False)
                    result.update(kind="error", detail=post_problem)
                    return Control("Not accepted, and no attempts remain.", True)
            a = call.arguments
            if stop := recheck(a):
                return stop
            replies = {did: (SILENT_REPLY, False, []) for did in claims["silent"]}
            for r in a.get("thread_responses") or []:
                if isinstance(r, dict) and r.get("discussion_id"):
                    did = str(r["discussion_id"])
                    reply = str(r.get("reply") or "").strip() or "Addressed."
                    where = [str(w).strip("` ") for w in r.get("where") or [] if str(w).strip()][:10]
                    if did in claims["unverified"]:
                        replies[did] = (reply + UNVERIFIED_REPLY_NOTE, False, [])
                    else:   # "resolved" is accepted from models that still send it, but only means "addressed"
                        replies[did] = (reply, bool(r.get("addressed", r.get("resolved"))), where)
            result.update(kind="finish", summary=str(a.get("summary", "")).strip(),
                          commit_message=str(a.get("commit_message") or "").strip(),
                          assessment=str(a.get("pipeline_assessment") or "not_applicable"),
                          explanation=str(a.get("pipeline_explanation") or "").strip(), replies=replies)
            return Control("Accepted. The orchestrator will push your changes and post your replies.", True)

        challenged = [False]

        def on_give_up(call: ToolCall) -> Control:
            # A failed pipeline caused by the code is the agent's job: push back once before accepting.
            if failed_jobs and F.challenge_first_give_up and not challenged[0]:
                challenged[0] = True
                transcript.write("steer", {"kind": "give_up_challenged",
                                           "reason": str(call.arguments.get("reason", ""))[:500]})
                return Control(GIVE_UP_PUSHBACK, False)
            raw_q = call.arguments.get("questions")
            qs = [raw_q] if isinstance(raw_q, str) else list(raw_q or [])
            result.update(kind="give_up", reason=str(call.arguments.get("reason", "")).strip(),
                          questions=[str(q) for q in qs if str(q).strip()])
            return Control("Acknowledged.", True)

        def on_request(call: ToolCall) -> Control:
            problem, reason, questions = ctx.state["references"].request(call.arguments)
            if problem:
                return Control(problem, False)
            result.update(kind="give_up", reason=reason, questions=questions)
            return Control("Acknowledged.", True)

        transcript = Transcript(self.state.transcript_path(fu.mr))
        transcript_ref.append(transcript)
        transcript.write("start", {"role": "developer-followup", "item": fu.ref, "sha": mr.sha,
                                   "scope": fu.describe(), "tools": list(tools), "tasking": tasking.describe(),
                                   "errors": [e.item.key for e in tracker.errors] if tracker else None})
        plan = None
        # With re-applied work the plan is mostly carried out; planning again would start from nothing.
        small = not (failed_jobs or fu.unmet or fu.base_conflict) and \
            count_points(fu.threads, fu.comments) < cfg.planning.followup_min_points
        # After a rebase the failing check or criterion already says what to fix.
        if cfg.planning.for_followups and not small and not fu.rebase_done and not (restored and restored.applied):
            plan = self.runner.plan(task=task, workspace=gw.path, item=mr, tasking=tasking, planning=cfg.planning,
                                    transcript=transcript, metadata={"merge_request": mr.ref})
            if plan:
                task += "\n\n" + plan.task_section()
        loop = self.runner.run_loop(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": task}],
            tools=tools, controls={FINISH: on_finish, GIVE_UP: on_give_up,
                                   **({REQUEST: on_request} if REQUEST in tools else {})},
            ctx=ctx, transcript=transcript,
            max_iterations=tasking.max_iterations or cfg.runner.max_iterations,
            model=tasking.model, temperature=tasking.temperature,
            metadata={"agent": cfg.agent.name, "role": "developer-followup", "instance": cfg.agent.instance_id,
                      "merge_request": mr.ref, "tags": [cfg.agent.name, "followup", mr.project_path]},
            user=f"{cfg.agent.name}:{mr.ref}",
            nudge="Continue working with the tools, then call `finish` (or `give_up`).",
        )
        loop.plan = plan
        if loop.status == STUCK and loop.missing_references:      # only people can move this on: ask on the MR
            reason, questions = needs_reference(", ".join(loop.missing_references))
            result.update(kind="give_up", reason=reason, questions=questions)
            loop.status = DONE
        if self._taken_over(mr):
            log.info("%s: a human took over during the round; not pushing or posting anything", fu.ref)
            return FollowUpOutcome(STOPPED, fu.ref, mr.sha, detail="human override set during the round")
        if crit["open"] and (loop.status != DONE or result.get("kind") != "finish"):
            # Nothing of this round is pushed: it would break what the issue asks for. The work is saved for the next one.
            why = result.get("reason") or result.get("detail") or (loop.detail if loop.status != DONE else "")
            result.update(kind="give_up", questions=result.get("questions") or [], reason=(
                "I didn't push this round's changes, because the issue's acceptance criteria aren't met with them:\n\n"
                + crit["open"] + (f"\n\n{why}" if why else "")))
            loop.status = DONE
        can_push_partial = not crit["open"] and not fu.merged and not fu.unmet and not getattr(gw, "replaces", None)
        if can_push_partial and tracker and tracker.fixed and result.get("kind") == "partial":
            self.state.clear_handoff(fu.ref)
            return self._partial_fixes(fu, gw, repo.clone_url, tracker, loop, "Some pipeline errors are still open.",
                                       dry_run, summary=result.get("summary", ""))
        if can_push_partial and tracker and tracker.fixed and loop.status in (EXHAUSTED, STUCK):
            handoff = self.runner.handoff_note(loop, model=tasking.model, tools=tools,
                                               metadata={"agent": cfg.agent.name, "role": "developer-followup",
                                                         "merge_request": mr.ref})
            if handoff and not dry_run:
                self.state.save_handoff(fu.ref, handoff)
            return self._partial_fixes(fu, gw, repo.clone_url, tracker, loop,
                                       f"I stopped ({loop.detail or loop.status}) before finishing.",
                                       dry_run, handoff=handoff)
        if loop.status in (EXHAUSTED, STUCK):
            return self._out_of_budget(fu, gw, repo.clone_url, loop, tools, tasking, ctx, baseline_passing, dry_run,
                                       tests_base=tests_base, can_push=can_push_partial)
        if can_push_partial and tracker and tracker.fixed and (loop.status != DONE or result.get("kind") not in ("finish", "give_up")):
            return self._partial_fixes(fu, gw, repo.clone_url, tracker, loop,
                                       f"The round stopped early ({result.get('detail') or loop.detail or loop.status}).",
                                       dry_run)
        if loop.status != DONE or result.get("kind") not in ("finish", "give_up"):
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                raise RuntimeError(TOOL_CALLING_PROBLEM)
            raise RuntimeError(result.get("detail") or loop.detail or f"agent stopped without finishing ({loop.status})")
        self.state.clear_handoff(fu.ref)
        footer = self._footer(loop.iterations, loop.usage, loop)
        pipeline_id = fu.pipeline.id if fu.pipeline and failed_jobs else None
        upto = self._upto(fu)

        if result["kind"] == "give_up":
            if can_push_partial and tracker and tracker.fixed:
                fixes_sha, saved = self._push_fixes(gw, repo.clone_url, dry_run, reason="gave up")
            else:
                fixes_sha, saved = None, self._save(gw, "gave up", dry_run)
            questions = "\n".join(f"- {_clean_markers(q)}" for q in result["questions"])
            self._reply_all(fu, {}, f"I couldn't address this automatically: {result['reason']}", dry_run)
            body = f"### 🤖 Follow-up: I need help\n\n{_clean_markers(result['reason'])}"
            if questions:
                body += f"\n\n**Questions:**\n{questions}"
            if fixes_sha:
                body += (f"\n\nI pushed the pipeline fixes I could confirm as {fixes_sha[:8]}.\n\n"
                         + tracker.render_summary())
            if saved:
                body += f"\n\n{saved.strip()}"
            self._note(fu, body + f"\n\n{footer}\n" + followup_marker(
                action=GAVE_UP, pipeline=pipeline_id, sha=fixes_sha or mr.sha, upto=upto,
                fixes=len(tracker.confirmed) if fixes_sha and tracker else None), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, mr.sha, pushed_sha=fixes_sha, detail=result["reason"])

        # ---- finish: commit + push, replies, summary
        reverted = sorted({*crit["reverted"], *gw.revert_paths(cfg.runner.forbidden_paths)})
        message = result["commit_message"] or f"Address review feedback and CI failures on !{mr.iid}"
        gw.commit_all(message)
        changed = gw.has_commits_since_base() or bool(fu.merged)
        round_files = gw.git("diff", "--name-only", f"{gw.base_sha}..HEAD").splitlines() if changed else []
        replayed = None
        if changed and not dry_run:
            replayed = gw.push(repo.clone_url, force=False,
                               rebase_on_reject=cfg.runner.rebase_on_push_rejection and not fu.merged)
        pushed_sha = gw.git("rev-parse", "HEAD") if changed else None
        if not dry_run:
            self.progress.clear(gw, key=f"mr:{fu.ref}", url=repo.clone_url, branch=wip)

        if dry_run:
            return FollowUpOutcome(DRY_RUN, fu.ref, mr.sha, pushed_sha=pushed_sha,
                                   detail=f"changed={changed} assessment={result['assessment']} "
                                          f"replies={len(result['replies'])}/{len(fu.threads)}")

        default_reply = (f"I pushed {pushed_sha[:8]}; see my summary comment for what changed." if changed
                         else "See my summary comment on the merge request.")
        addressed = self._reply_all(fu, result["replies"], default_reply, dry_run,
                                    pushed_sha=pushed_sha if changed else None, changed_files=round_files)

        action = FIXED if changed else (ENVIRONMENT if result["assessment"] == "environment" else RESPONDED)
        parts = ["### 🤖 Follow-up", "", _clean_markers(result["summary"]) or "(no summary)"]
        if failed_jobs:
            label = {"fixed": "fixed in this push", "environment": "outside the code's control (needs a human)",
                     "not_applicable": "not assessed"}.get(result["assessment"], result["assessment"])
            p_ctx = fu.pipeline or fu.mr.head_pipeline
            p_head = f"**Pipeline #{p_ctx.id}:**" if p_ctx else "**Pipeline:**"
            parts += ["", f"{p_head} {label}"
                      + (f". {_clean_markers(result['explanation'])}" if result["explanation"] else "")]
        if tracker:
            parts += ["", tracker.render_summary()]
        if changed:
            parts += ["", f"Pushed {pushed_sha[:8]} to `{mr.source_branch}`; a new pipeline will run."]
            if replayed:
                parts += ["", f"The branch changed while I was working, so I {replayed}."]
            if fu.merged:
                parts += ["", _clean_markers(fu.merged)]
            if crit["note"]:
                parts += ["", crit["note"]]
        if fu.threads:
            parts += ["", f"Replied to {len(fu.threads)} thread(s) ({addressed} addressed with a code change). "
                          "I've left them open for the reviewer to check and resolve."]
        if reverted:
            parts += ["", "Changes to protected paths were discarded by policy: " + ", ".join(f"`{p}`" for p in reverted)]
        parts += ["", "---", footer, followup_marker(action=action, pipeline=pipeline_id, sha=mr.sha, upto=upto,
                                                     fixes=len(tracker.confirmed) if tracker and changed else None)]
        self._note(fu, "\n".join(parts), dry_run)
        if not dry_run:
            self._reflect(fu, result, tracker, round_files)
        return FollowUpOutcome(action, fu.ref, mr.sha, pushed_sha=pushed_sha,
                               detail=f"{len(fu.threads)} threads ({addressed} addressed), {len(fu.comments)} comments, "
                                      f"pipeline={result['assessment']}")
