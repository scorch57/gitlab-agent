"""Processes a single issue: claim -> clone -> agent -> commit -> push branch -> open request."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from .agent import COMPLETED, GAVE_UP, AgentResult, AgentRunner
from .agent.tools.base import ToolContext, scrubbed_env
from .config import Config
from .forge.base import ChangeRequestSpec, Forge, Issue
from .git_ops import GitIdentity, GitWorkspace, branch_name_for
from .state import StateStore
from .tasking import project_dir_name, resolve_tasking

log = logging.getLogger(__name__)

MR_OPENED = "mr_opened"
MR_EXISTS = "mr_exists"
NEEDS_INFO = "needs_info"
NO_CHANGES = "no_changes"
FAILED = "failed"
DRY_RUN = "dry_run"


@dataclass
class Outcome:
    status: str
    issue_ref: str
    mr_url: str | None = None
    detail: str = ""
    workspace: Path | None = None
    agent: AgentResult | None = field(default=None, repr=False)


class IssueWorker:
    def __init__(self, config: Config, forge: Forge, runner: AgentRunner, state: StateStore):
        self.cfg = config
        self.forge = forge
        self.runner = runner
        self.state = state

    # ------------------------------------------------------------------ helpers
    @property
    def request_kind(self) -> str:
        return "merge request from the agent's fork" if self.cfg.submission.mode == "pull_request" else "merge request"

    def _redact(self, text: str) -> str:
        for secret in (self.cfg.gitlab.token.get_secret_value(), self.cfg.llm.api_key.get_secret_value()):
            if secret and len(secret) > 4:
                text = text.replace(secret, "****")
        return text

    def _comment(self, issue: Issue, body: str, dry_run: bool) -> None:
        if dry_run:
            log.info("[dry-run] would comment on %s:\n%s", issue.ref, body)
            return
        try:
            self.forge.comment(issue, self._redact(body))
        except Exception:
            log.exception("Failed to comment on %s", issue.ref)

    def _labels(self, issue: Issue, add: list[str], remove: list[str], dry_run: bool) -> None:
        if dry_run:
            return
        try:
            self.forge.update_labels(issue, add=add, remove=remove)
        except Exception:
            log.exception("Failed to update labels on %s", issue.ref)

    def _identity(self) -> GitIdentity:
        me = self.forge.whoami()
        host = urlparse(self.cfg.gitlab.url).hostname or "gitlab.local"
        return GitIdentity(
            name=self.cfg.agent.git_author_name or me.name or me.username,
            email=self.cfg.agent.git_author_email or me.email or f"{me.username}@noreply.{host}",
        )

    def _footer(self, result: AgentResult | None) -> str:
        bits = [f"🤖 {self.cfg.agent.name} (`{self.cfg.agent.instance_id}`)"]
        if result:
            bits.append(result.model_text or f"model `{self.cfg.llm.model}`")
            bits.append(f"{result.iterations} iterations")
            tokens = result.usage.get("prompt_tokens", 0) + result.usage.get("completion_tokens", 0)
            if tokens:
                bits.append(f"{tokens:,} tokens")
        return " · ".join(bits)

    # ------------------------------------------------------------------ main entry
    def process(self, issue: Issue, *, dry_run: bool = False) -> Outcome:
        L = self.cfg.labels
        log.info("Processing %s: %s", issue.ref, issue.title)
        if not dry_run:
            self._labels(issue, add=[L.in_progress], remove=[L.failed, L.needs_info, L.review], dry_run=False)
            self.state.mark_inflight(issue)
            if self.cfg.agent.post_status_comments:
                self._comment(issue, f"🤖 I've picked this up and I'm working on it. Changes will arrive as a "
                                     f"{self.request_kind} for review.", dry_run)
        holder: dict[str, GitWorkspace] = {}
        result: AgentResult | None = None
        try:
            outcome, _, result = self._process(issue, dry_run, holder)
        except Exception as exc:
            log.exception("Task %s failed", issue.ref)
            detail = self._redact(f"{type(exc).__name__}: {exc}")
            self._labels(issue, add=[L.failed], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, f"⚠️ I hit an error and couldn't finish this task.\n\n```\n{detail[:3000]}\n```\n\n"
                                 f"Remove the `{L.failed}` label to have me retry.\n\n{self._footer(result)}", dry_run)
            outcome = Outcome(FAILED, issue.ref, detail=detail)
        finally:
            if not dry_run:
                self.state.clear_inflight(issue.ref)
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Finished %s: %s %s", issue.ref, outcome.status, outcome.mr_url or "")
        return outcome

    def _process(
        self, issue: Issue, dry_run: bool, holder: dict[str, GitWorkspace]
    ) -> tuple[Outcome, GitWorkspace | None, AgentResult | None]:
        cfg, L, sub = self.cfg, self.cfg.labels, self.cfg.submission

        issue.notes = self.forge.load_notes(issue, cfg.tasking.max_issue_notes)
        repo = self.forge.get_repo(issue.project_id)
        target = sub.target_branch or repo.default_branch
        branch = branch_name_for(sub.branch_prefix, issue.iid, issue.title)

        existing = self.forge.find_open_change_request(repo, branch)
        if existing:
            self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, f"There is already an open merge request for this issue: {existing.web_url}", dry_run)
            return Outcome(MR_EXISTS, issue.ref, mr_url=existing.web_url), None, None

        push_target = None if dry_run else self.forge.prepare_push_target(repo, sub.mode)

        ws_path = cfg.agent.workspace_dir / f"{project_dir_name(issue.project_path)}-{issue.iid}-{int(time.time())}"
        gw = GitWorkspace(
            ws_path,
            branch_prefix=sub.branch_prefix,
            identity=self._identity(),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
        )
        holder["gw"] = gw
        gw.clone(repo.clone_url, target, depth=cfg.runner.clone_depth)
        gw.create_branch(branch)

        tasking = resolve_tasking(
            cfg.agent.tasking_dir, issue, gw.path,
            cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None,
        )
        log.info("%s: tasking layers: %s", issue.ref, tasking.describe())

        if tasking.setup:
            ctx = ToolContext(
                workspace=gw.path, issue=issue,
                env=scrubbed_env(cfg.runner.passthrough_env, {**cfg.runner.command_env, **tasking.env}),
                command_timeout=cfg.runner.command_timeout_seconds, max_output_chars=cfg.runner.max_tool_output_chars,
            )
            for cmd in tasking.setup:
                res = ctx.run(cmd)
                if res.exit_code != 0:
                    raise RuntimeError(f"Setup command failed: {cmd}\n{res.render()[-2000:]}")

        result = self.runner.run(
            issue=issue, workspace=gw.path, branch=branch, target_branch=target,
            request_kind=self.request_kind, tasking=tasking,
            transcript_path=self.state.transcript_path(issue),
            has_changes=lambda: bool(gw.changed_files()),
            previous_handoff=self.state.load_handoff(issue.ref),
        )
        if result.handoff and not dry_run:
            self.state.save_handoff(issue.ref, result.handoff)

        if result.status == GAVE_UP:
            questions = "\n".join(f"- {q}" for q in result.questions)
            body = f"🤔 I couldn't complete this task.\n\n{result.detail or result.summary}"
            if questions:
                body += f"\n\n**Questions:**\n{questions}"
            body += (f"\n\nReply with more detail and remove the `{L.needs_info}` label and I'll try again."
                     f"\n\n{self._footer(result)}")
            self._labels(issue, add=[L.needs_info], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return Outcome(NEEDS_INFO, issue.ref, detail=result.detail, agent=result), gw, result

        if result.status != COMPLETED:
            body = f"⚠️ I couldn't finish this task (`{result.status}`).\n\n```\n{result.detail[-3000:]}\n```\n\n"
            if result.handoff:
                body += f"**Where I got to:**\n\n{result.handoff}\n\n"
            body += (f"Remove the `{L.failed}` label to have me retry; I'll start from these notes.\n\n"
                     f"{self._footer(result)}")
            self._labels(issue, add=[L.failed], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return Outcome(FAILED, issue.ref, detail=result.detail, agent=result), gw, result

        reverted = gw.revert_paths(cfg.runner.forbidden_paths)
        commit_msg = result.commit_message or f"Resolve {issue.ref}: {issue.title}"
        if f"#{issue.iid}" not in commit_msg:
            commit_msg += f"\n\nRefs {issue.ref}"
        gw.commit_all(commit_msg)

        if not gw.has_commits_since_base():
            body = (f"I looked into this but made no changes.\n\n{result.summary}\n\n"
                    f"If changes are needed, add detail and remove the `{L.needs_info}` label.\n\n{self._footer(result)}")
            self._labels(issue, add=[L.needs_info], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return Outcome(NO_CHANGES, issue.ref, detail=result.summary, agent=result), gw, result

        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")
        if dry_run:
            return Outcome(DRY_RUN, issue.ref, detail=stat, agent=result), gw, result

        assert push_target is not None
        gw.push(push_target.push_url)

        description = (
            f"Closes {issue.ref}\n\n## Summary\n\n{result.summary or '(no summary provided)'}\n\n"
            f"## Files changed\n\n```\n{stat}\n```\n"
        )
        if reverted:
            description += ("\n> **Note:** changes to these protected paths were discarded by policy: "
                            + ", ".join(f"`{p}`" for p in reverted) + "\n")
        description += f"\n---\n{self._footer(result)}\n"
        me = self.forge.whoami()
        reviewers = [issue.author_id] if sub.request_review_from_issue_author and issue.author_id not in (0, me.id) else []
        spec = ChangeRequestSpec(
            title=result.mr_title or f"{issue.title} (#{issue.iid})",
            description=self._redact(description),
            source_branch=branch,
            target_branch=target,
            labels=list(sub.extra_labels),
            reviewer_ids=reviewers,
            draft=sub.draft,
            remove_source_branch=sub.remove_source_branch,
            squash=sub.squash,
        )
        mr = self.forge.create_change_request(repo, push_target, spec)
        self.state.clear_handoff(issue.ref)
        self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=False)
        self._comment(issue, f"✅ I've opened {mr.web_url} for review.\n\n{result.summary[:2000]}\n\n{self._footer(result)}",
                      False)
        return Outcome(MR_OPENED, issue.ref, mr_url=mr.web_url, agent=result), gw, result
