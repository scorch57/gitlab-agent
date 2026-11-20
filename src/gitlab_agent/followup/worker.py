"""One follow-up round on the developer agent's own merge request.

1. Classify the failed head pipeline (if any):
   * jobs failing only for environment reasons -> retry them once; if they fail again, report for a human
   * too many consecutive failed commits      -> stop and report for a human
   * script failures                          -> hand the job logs to the agent to fix
2. If there's code work or review feedback, check out the MR's branch, run the agent, then:
   commit + fast-forward push (never force), reply to every open thread (resolving the ones it
   addressed), and post a summary note carrying the bookkeeping marker.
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
from ..agent.loop import TOOL_CALLING_PROBLEM
from ..agent.prompts import build_system_prompt
from ..agent.tools import FINISH, GIVE_UP, builtin_tools, make_run_checks
from ..agent.tools.base import Tool, truncate
from ..config import Config
from ..forge.base import Forge, Issue, Job, MergeRequest
from ..git_ops import GitIdentity, GitWorkspace
from ..llm import ToolCall
from ..state import StateStore
from ..tasking import project_dir_name, resolve_tasking
from .prompts import FOLLOWUP_INSTRUCTIONS, build_followup_task
from .source import FollowUp, followup_marker

log = logging.getLogger(__name__)

FIXED = "fixed"              # pushed a commit
RESPONDED = "responded"      # replied to feedback without code changes
ENVIRONMENT = "environment"  # pipeline failure reported as outside the agent's control
RETRIED = "retried"          # environment failures retried
LIMIT = "limit"              # too many consecutive failed pipelines; handed to a human
GAVE_UP = "gave_up"
PARTIAL = "partial"          # ran out of budget but pushed an improvement as a work-in-progress commit
RETRY = "retry"              # round failed; will be retried on a later poll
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
_LINKED_ISSUE_RX = re.compile(r"(?:Closes|Fixes|Resolves|Refs)\s+([\w.\-/]+)?#(\d+)", re.I)
_MAX_LOGGED_JOBS = 4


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
                "reply": {"type": "string", "description": "Your reply in the thread"},
                "resolved": {"type": "boolean", "description": "True only if you fully addressed the thread"},
            }, ["discussion_id", "reply", "resolved"]),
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

    # ------------------------------------------------------------------ helpers
    def _redact(self, text: str) -> str:
        for secret in (self.cfg.gitlab.token.get_secret_value(), self.cfg.llm.api_key.get_secret_value()):
            if secret and len(secret) > 4:
                text = text.replace(secret, "****")
        return text

    def _note(self, fu: FollowUp, body: str, dry_run: bool) -> None:
        if dry_run:
            log.info("[dry-run] would comment on %s:\n%s", fu.ref, body)
            return
        self.forge.comment_mr(fu.mr, self._redact(body))

    def _footer(self, iterations: int = 0, usage: dict[str, int] | None = None, loop: Any = None) -> str:
        bits = [f"🤖 {self.cfg.agent.name} (`{self.cfg.agent.instance_id}`)"]
        if loop is not None and loop.model_text:
            bits.append(loop.model_text)
        if iterations:
            bits.append(f"{iterations} iterations")
        tokens = sum((usage or {}).values())
        if tokens:
            bits.append(f"{tokens:,} tokens")
        return "<sub>" + " · ".join(bits) + "</sub>"

    def _upto(self, fu: FollowUp) -> int | None:
        return max((n.id for n in fu.comments), default=None)

    def _linked_issue(self, mr: MergeRequest) -> Issue | None:
        m = _LINKED_ISSUE_RX.search(mr.description or "")
        if not m:
            return None
        try:
            return self.forge.get_issue(m.group(1) or mr.project_id, int(m.group(2)))
        except Exception:
            log.warning("Could not load linked issue %s for %s", m.group(0), mr.ref)
            return None

    def _reply_all(self, fu: FollowUp, replies: dict[str, tuple[str, bool]], default: str, dry_run: bool,
                   allow_resolve: bool) -> int:
        resolved = 0
        for d in fu.threads:
            text, resolve = replies.get(d.id, (default, False))
            if dry_run:
                continue
            try:
                self.forge.reply_to_discussion(fu.mr, d.id, self._redact(f"🤖 {text}"))
                if resolve and allow_resolve and self.cfg.followup.resolve_addressed_threads:
                    self.forge.resolve_discussion(fu.mr, d.id)
                    resolved += 1
            except Exception:
                log.exception("Failed to reply to discussion %s on %s", d.id, fu.ref)
        return resolved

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
            outcome = self._failed(fu, self._redact(f"{type(exc).__name__}: {exc}"), dry_run)
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Follow-up on %s: %s %s", fu.ref, outcome.status, outcome.detail[:200])
        return outcome

    def _failed(self, fu: FollowUp, detail: str, dry_run: bool, handoff: str = "", loop: Any = None) -> FollowUpOutcome:
        if dry_run:
            return FollowUpOutcome(FAILED, fu.ref, fu.mr.sha, detail=detail)
        attempts = self.state.bump_attempts(f"followup:{fu.ref}@{fu.mr.sha}")
        if attempts < self.cfg.followup.max_attempts:
            return FollowUpOutcome(RETRY, fu.ref, fu.mr.sha, detail=detail)
        self._reply_all(fu, {}, "I couldn't address this automatically; it needs a human. See my comment on "
                                "the merge request.", dry_run, allow_resolve=False)
        notes = f"**Where I got to:**\n\n{handoff}\n\n" if handoff else ""
        body = (f"### 🤖 Follow-up: couldn't complete\n\nI tried {attempts} times to work on this merge request "
                f"and couldn't finish, so it needs a human.\n\n```\n{detail[-1500:]}\n```\n\n{notes}{self._footer(loop=loop)}\n"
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

        if fu.failed_streak > F.max_consecutive_failed_pipelines:
            self._note(fu, (f"### 🤖 Follow-up: pipeline still failing\n\nThe pipeline has failed on "
                            f"{fu.failed_streak} consecutive commits, so I've stopped trying to fix it "
                            f"automatically. A human needs to look at [pipeline #{p.id}]({p.web_url}).\n\n"
                            f"{self._footer()}\n{marker('limit')}"), dry_run)
            return [], [LIMIT]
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

    def _out_of_budget(self, fu: FollowUp, gw: GitWorkspace, push_url: str, loop: Any, tools: dict[str, Tool],
                       tasking: Any, ctx: Any, baseline_passing: int | None, dry_run: bool) -> FollowUpOutcome:
        """The round ran out of budget or got stuck: keep what was learned, and any measurable progress."""
        mr = fu.mr
        handoff = self.runner.handoff_note(loop, model=tasking.model, tools=tools,
                                           metadata={"agent": self.cfg.agent.name, "role": "developer-followup",
                                                     "merge_request": mr.ref})
        if handoff and not dry_run:
            self.state.save_handoff(fu.ref, handoff)
        detail = loop.detail or "ran out of budget"

        improved = False
        if baseline_passing is not None and gw.changed_files():
            passing = sum(ctx.run(c).exit_code == 0 for c in tasking.verify)
            improved = passing > baseline_passing
            log.info("%s: out of budget; checks passing %d -> %d", fu.ref, baseline_passing, passing)
        if improved and not dry_run:
            gw.revert_paths(self.cfg.runner.forbidden_paths)
            gw.commit_all(f"WIP: partial progress on !{mr.iid} (agent ran out of budget)")
            if gw.has_commits_since_base():
                gw.push(push_url, force=False)
                sha = gw.git("rev-parse", "HEAD")
                notes = f"\n\n**Where I got to:**\n\n{handoff}" if handoff else ""
                self._note(fu, (f"### 🤖 Follow-up: partial progress\n\nI ran out of budget ({detail}) before "
                                f"finishing, but my changes make more of the required checks pass, so I pushed them as "
                                f"{sha[:8]}. I'll continue from here after the new pipeline runs.{notes}\n\n"
                                f"{self._footer(loop.iterations, loop.usage, loop)}"), dry_run)
                return FollowUpOutcome(PARTIAL, fu.ref, mr.sha, pushed_sha=sha, detail=detail)
        return self._failed(fu, detail, dry_run, handoff=handoff, loop=loop)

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
        if not failed_jobs and not fu.threads and not fu.comments:
            status = applied[0] if applied else RESPONDED
            return FollowUpOutcome(DRY_RUN if dry_run else status, fu.ref, mr.sha, detail=", ".join(applied))

        # ---- check out the MR's existing branch
        me = self.forge.whoami()
        host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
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

        issue = self._linked_issue(mr)
        context_item: Any = issue or mr
        tasking = resolve_tasking(cfg.agent.tasking_dir, context_item, gw.path,
                                  cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None)
        ctx = self.runner.make_context(gw.path, context_item, tasking)
        for cmd in tasking.setup:
            res = ctx.run(cmd)
            if res.exit_code != 0:
                raise RuntimeError(f"Setup command failed: {cmd}\n{res.render()[-2000:]}")

        base = [t for t in builtin_tools(cfg.runner.allow_shell, cfg.runner.denied_command_patterns)
                if t.name not in (FINISH, GIVE_UP)] + [FOLLOWUP_FINISH_TOOL, FOLLOWUP_GIVE_UP_TOOL]
        if tasking.verify:
            base.append(make_run_checks(tasking.verify))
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
                                     request_kind="follow-up commit on the existing merge request", tasking=tasking)
        system += "\n" + FOLLOWUP_INSTRUCTIONS.format(mr_ref=mr.ref, branch=mr.source_branch)
        task = build_followup_task(mr, issue, failed_jobs, fu.threads, fu.comments, list(tools), tasking.verify)
        previous = self.state.load_handoff(fu.ref)
        if previous:
            task += f"\n\n## Notes from the previous attempt (it ran out of budget)\n{previous}"

        result: dict[str, Any] = {}
        verify_left = [tasking.max_verify_attempts]

        def on_finish(call: ToolCall) -> Control:
            if tasking.verify:
                ok, report = self.runner.run_verify(ctx, tasking.verify)
                if not ok:
                    if verify_left[0] > 0:
                        verify_left[0] -= 1
                        return Control("Verification failed. Fix the problems and call `finish` again.\n\n"
                                       + truncate(report, cfg.runner.max_tool_output_chars), False)
                    result.update(kind="verify_failed", detail=report)
                    return Control("Verification failed and no attempts remain.", True)
            a = call.arguments
            replies = {}
            for r in a.get("thread_responses") or []:
                if isinstance(r, dict) and r.get("discussion_id"):
                    replies[str(r["discussion_id"])] = (str(r.get("reply") or "").strip() or "Addressed.",
                                                        bool(r.get("resolved")))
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
            result.update(kind="give_up", reason=str(call.arguments.get("reason", "")).strip(),
                          questions=[str(q) for q in call.arguments.get("questions") or []])
            return Control("Acknowledged.", True)

        transcript = Transcript(self.state.transcript_path(fu.mr))
        transcript.write("start", {"role": "developer-followup", "item": fu.ref, "sha": mr.sha,
                                   "scope": fu.describe(), "tools": list(tools), "tasking": tasking.describe()})
        loop = self.runner.run_loop(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": task}],
            tools=tools, controls={FINISH: on_finish, GIVE_UP: on_give_up}, ctx=ctx, transcript=transcript,
            max_iterations=tasking.max_iterations or cfg.runner.max_iterations,
            model=tasking.model, temperature=tasking.temperature,
            metadata={"agent": cfg.agent.name, "role": "developer-followup", "instance": cfg.agent.instance_id,
                      "merge_request": mr.ref, "tags": [cfg.agent.name, "followup", mr.project_path]},
            user=f"{cfg.agent.name}:{mr.ref}",
            nudge="Continue working with the tools, then call `finish` (or `give_up`).",
        )
        if loop.status in (EXHAUSTED, STUCK):
            return self._out_of_budget(fu, gw, repo.clone_url, loop, tools, tasking, ctx, baseline_passing, dry_run)
        if loop.status != DONE or result.get("kind") not in ("finish", "give_up"):
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                raise RuntimeError(TOOL_CALLING_PROBLEM)
            raise RuntimeError(result.get("detail") or loop.detail or f"agent stopped without finishing ({loop.status})")
        self.state.clear_handoff(fu.ref)
        footer = self._footer(loop.iterations, loop.usage, loop)
        pipeline_id = fu.pipeline.id if fu.pipeline and failed_jobs else None
        upto = self._upto(fu)

        if result["kind"] == "give_up":
            questions = "\n".join(f"- {q}" for q in result["questions"])
            self._reply_all(fu, {}, f"I couldn't address this automatically: {result['reason']}", dry_run, False)
            body = f"### 🤖 Follow-up: I need help\n\n{result['reason']}"
            if questions:
                body += f"\n\n**Questions:**\n{questions}"
            self._note(fu, body + f"\n\n{footer}\n" + followup_marker(action=GAVE_UP, pipeline=pipeline_id,
                                                                     sha=mr.sha, upto=upto), dry_run)
            return FollowUpOutcome(DRY_RUN if dry_run else GAVE_UP, fu.ref, mr.sha, detail=result["reason"])

        # ---- finish: commit + push, replies, summary
        reverted = gw.revert_paths(cfg.runner.forbidden_paths)
        message = result["commit_message"] or f"Address review feedback and CI failures on !{mr.iid}"
        gw.commit_all(message)
        changed = gw.has_commits_since_base()
        pushed_sha = gw.git("rev-parse", "HEAD") if changed else None
        if changed and not dry_run:
            gw.push(repo.clone_url, force=False)

        if dry_run:
            return FollowUpOutcome(DRY_RUN, fu.ref, mr.sha, pushed_sha=pushed_sha,
                                   detail=f"changed={changed} assessment={result['assessment']} "
                                          f"replies={len(result['replies'])}/{len(fu.threads)}")

        default_reply = (f"Addressed in {pushed_sha[:8]}; see my summary comment." if changed
                         else "See my summary comment on the merge request.")
        resolved = self._reply_all(fu, result["replies"], default_reply, dry_run, allow_resolve=True)

        action = FIXED if changed else (ENVIRONMENT if result["assessment"] == "environment" else RESPONDED)
        parts = ["### 🤖 Follow-up", "", result["summary"] or "(no summary)"]
        if failed_jobs:
            label = {"fixed": "fixed in this push", "environment": "outside the code's control (needs a human)",
                     "not_applicable": "not assessed"}.get(result["assessment"], result["assessment"])
            parts += ["", f"**Pipeline #{fu.pipeline.id if fu.pipeline else '?'}:** {label}"
                      + (f". {result['explanation']}" if result["explanation"] else "")]
        if changed:
            parts += ["", f"Pushed {pushed_sha[:8]} to `{mr.source_branch}`; a new pipeline will run."]
        if fu.threads:
            parts += ["", f"Replied to {len(fu.threads)} thread(s), resolved {resolved}."]
        if reverted:
            parts += ["", "Changes to protected paths were discarded by policy: " + ", ".join(f"`{p}`" for p in reverted)]
        parts += ["", "---", footer, followup_marker(action=action, pipeline=pipeline_id, sha=mr.sha, upto=upto)]
        self._note(fu, "\n".join(parts), dry_run)
        return FollowUpOutcome(action, fu.ref, mr.sha, pushed_sha=pushed_sha,
                               detail=f"{len(fu.threads)} threads ({resolved} resolved), {len(fu.comments)} comments, "
                                      f"pipeline={result['assessment']}")
