"""Reviews one merge request: read-only checkout -> agent review -> comments -> approve if clean."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..agent import DONE, TEXT_ONLY, AgentRunner, Control, Transcript, merge_tools
from ..agent.loop import TOOL_CALLING_PROBLEM
from ..agent.tools import readonly_tools
from ..config import Config
from ..forge.base import Forge, MergeRequest
from ..git_ops import GitIdentity, GitWorkspace
from ..llm import ToolCall
from ..state import StateStore
from ..tasking import project_dir_name, resolve_tasking
from .diff import ParsedDiff, parse_diff
from .prompts import build_review_system_prompt, build_review_task_message
from .tools import SUBMIT_REVIEW, SUBMIT_REVIEW_TOOL, review_tools

log = logging.getLogger(__name__)

APPROVED = "approved"
CONCERNS = "concerns"
CLEAN = "clean"                    # no concerns, approval disabled
APPROVAL_FAILED = "approval_failed"
RETRY = "retry"                    # failed; will be retried on a later poll
FAILED = "failed"                  # failed max_attempts times for this commit; "could not review" posted
DRY_RUN = "dry_run"

_SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2, "question": 3}


class ReviewIncomplete(Exception):
    pass


@dataclass
class ReviewComment:
    path: str
    line: int
    body: str
    severity: str = "minor"


@dataclass
class ReviewOutcome:
    status: str
    ref: str
    sha: str
    detail: str = ""
    inline_posted: int = 0
    workspace: Path | None = None
    review: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def issue_ref(self) -> str:  # CLI compatibility with the developer Outcome
        return self.ref

    @property
    def mr_url(self) -> str | None:
        return None


def marker(sha: str, verdict: str) -> str:
    return f"<!-- gitlab-agent-review sha={sha} verdict={verdict} -->"


class ReviewWorker:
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

    def _footer(self, mr: MergeRequest, iterations: int, usage: dict[str, int], model_text: str = "") -> str:
        bits = [f"reviewed commit `{mr.sha[:8]}`"]
        if mr.head_pipeline:
            bits.append(f"pipeline #{mr.head_pipeline.id} {mr.head_pipeline.status}")
        bits.append(f"🤖 {self.cfg.agent.name} (`{self.cfg.agent.instance_id}`)")
        if model_text:
            bits.append(model_text)
        if iterations:
            bits.append(f"{iterations} iterations")
        tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
        if tokens:
            bits.append(f"{tokens:,} tokens")
        return "<sub>" + " · ".join(bits) + "</sub>"

    def _set_labels(self, mr: MergeRequest, verdict_label: str) -> None:
        L = self.cfg.review.labels
        all_labels = [l for l in (L.approved, L.concerns) if l]
        add = [verdict_label] if verdict_label else []
        remove = [l for l in all_labels if l not in add]
        try:
            self.forge.update_mr_labels(mr, add=add, remove=remove)
        except Exception:
            log.exception("Failed to update labels on %s", mr.ref)

    # ------------------------------------------------------------------ entry point
    def process(self, mr: MergeRequest, *, dry_run: bool = False) -> ReviewOutcome:
        log.info("Reviewing %s @ %s: %s", mr.ref, mr.sha[:8], mr.title)
        holder: dict[str, GitWorkspace] = {}
        try:
            outcome = self._review(mr, dry_run, holder)
        except Exception as exc:
            if not isinstance(exc, ReviewIncomplete):
                log.exception("Review of %s failed", mr.ref)
            outcome = self._failed(mr, self._redact(f"{type(exc).__name__}: {exc}"), dry_run)
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Reviewed %s: %s", mr.ref, outcome.status)
        return outcome

    def _failed(self, mr: MergeRequest, detail: str, dry_run: bool) -> ReviewOutcome:
        if dry_run:
            return ReviewOutcome(FAILED, mr.ref, mr.sha, detail=detail)
        attempts = self.state.bump_attempts(f"{mr.ref}@{mr.sha}")
        if attempts < self.cfg.review.max_attempts:
            log.warning("Review of %s failed (attempt %d/%d), will retry: %s", mr.ref, attempts,
                        self.cfg.review.max_attempts, detail)
            return ReviewOutcome(RETRY, mr.ref, mr.sha, detail=detail)
        body = (f"### 🤖 Automated review: couldn't complete\n\nI tried {attempts} times to review commit "
                f"`{mr.sha[:8]}` and couldn't finish, so this merge request needs a fully human review. I'll try "
                f"again if new commits are pushed.\n\n```\n{detail[-1500:]}\n```\n\n"
                f"{self._footer(mr, 0, {})}\n{marker(mr.sha, 'error')}")
        try:
            self.forge.comment_mr(mr, self._redact(body))
        except Exception:
            log.exception("Failed to post failure note on %s", mr.ref)
        self.state.set_reviewed(mr.ref, mr.sha)
        return ReviewOutcome(FAILED, mr.ref, mr.sha, detail=detail)

    # ------------------------------------------------------------------ review
    def _review(self, mr: MergeRequest, dry_run: bool, holder: dict[str, GitWorkspace]) -> ReviewOutcome:
        cfg, rv = self.cfg, self.cfg.review
        me = self.forge.whoami()
        refs = mr.diff_refs
        if not refs:
            raise ReviewIncomplete("GitLab has not computed the diff for this merge request yet")

        repo = self.forge.get_repo(mr.project_id)
        host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
        gw = GitWorkspace(
            cfg.agent.workspace_dir / f"review-{project_dir_name(mr.project_path)}-{mr.iid}-{int(time.time())}",
            branch_prefix=cfg.submission.branch_prefix,
            identity=GitIdentity(me.name or me.username, me.email or f"{me.username}@noreply.{host}"),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
            read_only=True,
        )
        holder["gw"] = gw
        gw.clone(repo.clone_url, mr.target_branch)
        gw.checkout_merge_request(repo.clone_url, mr.iid, mr.sha)
        parsed = parse_diff(gw.git("diff", "--no-color", "--no-ext-diff", "-M", refs["base_sha"], refs["head_sha"]))

        tasking = resolve_tasking(
            cfg.agent.tasking_dir, mr, gw.path,
            cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None,
        )
        max_comments = tasking.max_comments or rv.max_comments
        base = readonly_tools(rv.allow_shell, cfg.runner.denied_command_patterns) + review_tools() + [SUBMIT_REVIEW_TOOL]
        tools = merge_tools(base, tasking, {SUBMIT_REVIEW})
        ctx = self.runner.make_context(gw.path, mr, tasking)
        ctx.state["diff"] = parsed

        submitted: dict[str, Any] = {}

        def on_submit(call: ToolCall) -> Control:
            args = call.arguments
            comments = []
            for c in args.get("comments") or []:
                if not isinstance(c, dict) or not str(c.get("body", "")).strip():
                    continue
                try:
                    line = int(c.get("line"))
                except (TypeError, ValueError):
                    line = 0
                sev = str(c.get("severity") or "minor").lower()
                comments.append(ReviewComment(str(c.get("path", "")), line, str(c["body"]).strip(),
                                              sev if sev in _SEVERITY_ORDER else "minor"))
            submitted["summary"] = str(args.get("summary", "")).strip()
            submitted["comments"] = comments
            submitted["concerns"] = [str(x).strip() for x in args.get("general_concerns") or [] if str(x).strip()]
            return Control("Review submitted.", True)

        transcript = Transcript(self.state.transcript_path(mr))
        transcript.write("start", {"role": "reviewer", "item": mr.ref, "sha": mr.sha, "tools": list(tools),
                                   "tasking": tasking.describe()})
        loop = self.runner.run_loop(
            messages=[
                {"role": "system", "content": build_review_system_prompt(
                    agent_name=cfg.agent.name, mr=mr, max_comments=max_comments, tasking=tasking)},
                {"role": "user", "content": build_review_task_message(
                    mr, parsed, rv.max_inline_diff_chars, me.username)},
            ],
            tools=tools, controls={SUBMIT_REVIEW: on_submit}, ctx=ctx, transcript=transcript,
            max_iterations=tasking.max_iterations or rv.max_iterations,
            model=tasking.model, temperature=tasking.temperature,
            metadata={"agent": cfg.agent.name, "role": "reviewer", "instance": cfg.agent.instance_id,
                      "merge_request": mr.ref, "tags": [cfg.agent.name, "review", mr.project_path]},
            user=f"{cfg.agent.name}:{mr.ref}",
            nudge="Continue reviewing with the tools, then call `submit_review`.",
        )
        # Never approve on anything other than an explicit, completed submit_review.
        if loop.status != DONE or "summary" not in submitted:
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                raise ReviewIncomplete(TOOL_CALLING_PROBLEM)
            raise ReviewIncomplete(loop.detail or f"model stopped without calling submit_review ({loop.status})")

        outcome = self._publish(mr, parsed, submitted, max_comments, loop.iterations, loop.usage, dry_run,
                                model_text=loop.model_text)
        transcript.write("result", {"status": outcome.status, "review": outcome.review})
        return outcome

    def _publish(self, mr: MergeRequest, parsed: ParsedDiff, review: dict[str, Any], max_comments: int,
                 iterations: int, usage: dict[str, int], dry_run: bool, model_text: str = "") -> ReviewOutcome:
        rv = self.cfg.review
        comments: list[ReviewComment] = sorted(review["comments"], key=lambda c: _SEVERITY_ORDER[c.severity])
        omitted = max(0, len(comments) - max_comments)
        comments = comments[:max_comments]
        concerns: list[str] = review["concerns"]
        has_concerns = bool(comments or concerns)
        approve = not has_concerns and rv.approve_when_clean

        placed, unplaced = [], []
        for c in comments:
            pos = parsed.position(c.path, c.line, mr.diff_refs) if rv.inline_comments else None
            (placed if pos else unplaced).append((c, pos))

        record = {"summary": review["summary"], "concerns": concerns,
                  "comments": [c.__dict__ for c in comments], "approve": approve}
        if dry_run:
            return ReviewOutcome(DRY_RUN, mr.ref, mr.sha, review=record,
                                 detail=f"approve={approve} inline={len(placed)} other={len(unplaced)} "
                                        f"concerns={len(concerns)}")

        posted = 0
        for c, pos in placed:
            body = f"**{c.severity}**: {c.body}\n\n<sub>🤖 automated review of `{mr.sha[:8]}`</sub>"
            try:
                self.forge.create_mr_discussion(mr, self._redact(body), pos)
                posted += 1
            except Exception:
                log.warning("Inline comment on %s:%s rejected; adding it to the summary", c.path, c.line, exc_info=True)
                unplaced.append((c, None))

        approval = ""
        handed_to: list[str] = []
        if approve:
            try:
                self.forge.approve_mr(mr, mr.sha)
                approval = "approved"
            except Exception as exc:
                approval = f"failed: {self._redact(str(exc))[:300]}"
                log.warning("Approving %s failed: %s", mr.ref, exc)
            if approval == "approved" and rv.request_reviewers_on_approve:
                try:
                    handed_to = self.forge.add_mr_reviewers(mr, rv.request_reviewers_on_approve)
                except Exception:
                    log.exception("Could not request human reviewers on %s", mr.ref)
        elif has_concerns and rv.unapprove_on_concerns:
            try:
                if self.forge.whoami().id in self.forge.mr_approved_by(mr):
                    self.forge.unapprove_mr(mr)
                    approval = "withdrawn"
            except Exception:
                log.exception("Could not check or withdraw approval on %s", mr.ref)

        n_items = len(comments) + len(concerns)
        if has_concerns:
            title, verdict, status = (f"⚠️ {n_items} item{'s' if n_items != 1 else ''} to look at", "concerns", CONCERNS)
        elif approval == "approved":
            title, verdict, status = "✅ no concerns, approved", "approved", APPROVED
        elif approval.startswith("failed"):
            title, verdict, status = "✅ no concerns (approval failed)", "clean", APPROVAL_FAILED
        else:
            title, verdict, status = "✅ no concerns", "clean", CLEAN

        parts = [f"### 🤖 Automated review: {title}", "", review["summary"] or "(no summary)"]
        if concerns:
            parts += ["", "**General concerns**", *[f"- {x}" for x in concerns]]
        if unplaced:
            parts += ["", "**Line comments**" + (" (others are posted inline)" if posted else ""),
                      *[f"- `{c.path}:{c.line}` **{c.severity}**: {c.body}" for c, _ in unplaced]]
        elif posted:
            parts += ["", f"I left {posted} inline comment{'s' if posted != 1 else ''} on the diff."]
        if omitted:
            parts += ["", f"_{omitted} lower-priority comment(s) omitted to keep this review focused._"]
        if approval == "withdrawn":
            parts += ["", "I withdrew my earlier approval because this commit raises the concerns above."]
        if approval.startswith("failed"):
            parts += ["", f"I found no concerns but couldn't approve: `{approval[8:]}`"]
        if approval == "approved" and rv.mention_on_approve:
            parts += ["", f"{' '.join(rv.mention_on_approve)}: ready for human review."]
        if handed_to:
            parts += ["", "Requested human review from " + ", ".join(f"@{u}" for u in handed_to) + "."]
        parts += ["", "---", self._footer(mr, iterations, usage, model_text), marker(mr.sha, verdict)]

        L = rv.labels
        self._set_labels(mr, L.concerns if has_concerns else (L.approved if approval == "approved" else ""))
        # The marker note is written last: once it exists, the review of this commit is complete.
        self.forge.comment_mr(mr, self._redact("\n".join(parts)))
        self.state.set_reviewed(mr.ref, mr.sha)
        return ReviewOutcome(status, mr.ref, mr.sha, inline_posted=posted, review=record,
                             detail=f"{n_items} items, {posted} inline, approval={approval or 'none'}")
