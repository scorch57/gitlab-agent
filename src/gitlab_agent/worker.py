"""Processes a single issue: claim -> clone -> agent -> commit -> push branch -> open request."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .checklist import IssueChecklist
from .test_permission import current_permission, permission_note
from .agent import COMPLETED, GAVE_UP, AgentResult, AgentRunner
from .agent.tools.base import ToolContext, scrubbed_env
from .config import Config
from .forge.base import ChangeRequestSpec, Forge, Issue
from .git_ops import GitError, GitIdentity, GitWorkspace, branch_name_for
from .progress import ProgressKeeper, wip_branch
from .agent.test_guard import POLICY_NOTE_ADDITIVE, PROTECTED_TESTS_REFUSAL, RESTORED_NOTICE
from .grouping import LINKED_ISSUE_RX, Home, IssueGrouper
from .failures import FailureLog, FailureRecord, KIND_TEXT, classify_exception, classify_result, marker, plan
from .learning import LearningStore
from .skills import attach_skills
from .state import StateStore
from .tasking import project_dir_name, resolve_tasking

log = logging.getLogger(__name__)

MR_OPENED = "mr_opened"
MR_EXISTS = "mr_exists"
STOPPED = "stopped"           # a human took over (labels.human_override) during the run; nothing was pushed
MR_EXTENDED = "mr_extended"   # added to the branch/merge request of closely related work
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
        self.failures = FailureLog(config.agent.state_dir)
        self.progress = ProgressKeeper.from_config(config)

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
            if result.plan:
                bits.append(f"planned by {result.plan.model_text} ({result.plan.iterations} iterations)")
            bits.append(("executed by " if result.plan else "") + (result.model_text or f"model `{self.cfg.llm.model}`"))
            bits.append(f"{result.iterations} iterations")
            tokens = result.usage.get("prompt_tokens", 0) + result.usage.get("completion_tokens", 0)
            if result.plan:
                tokens += sum(result.plan.usage.values())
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
            self.failures.started(issue.ref)
            if self.cfg.agent.post_status_comments:
                self._comment(issue, f"🤖 I've picked this up and I'm working on it. Changes will arrive as a "
                                     f"{self.request_kind} for review.", dry_run)
        holder: dict[str, Any] = {}
        result: AgentResult | None = None
        try:
            outcome, _, result = self._process(issue, dry_run, holder)
        except Exception as exc:
            log.exception("Task %s failed", issue.ref)
            detail = self._redact(f"{type(exc).__name__}: {exc}")
            kind, reason = classify_exception(exc)
            saved = self._save_progress(holder, f"error: {type(exc).__name__}", dry_run)
            self._labels(issue, add=[L.failed], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, f"⚠️ I hit an error and couldn't finish this task.\n\n```\n{detail[:3000]}\n```\n\n"
                                 f"{saved}{self._failure_plan(issue, kind, reason, dry_run)}\n\n{self._footer(result)}",
                          dry_run)
            outcome = Outcome(FAILED, issue.ref, detail=detail)
        finally:
            if not dry_run:
                self.state.clear_inflight(issue.ref)
                self.state.unregister_workspace(f"issue:{issue.ref}")
        if outcome.status != FAILED and not dry_run:
            self.failures.clear(issue.ref)
        if outcome.status == STOPPED and not dry_run:
            self._labels(issue, add=[], remove=[L.in_progress], dry_run=False)
            self._comment(issue, f"🛑 Stopped: `{L.human_override}` was set while I was working (on this issue, or on "
                                 "the merge request I was adding it to), so I didn't push anything or open or update "
                                 "a merge request.", False)
        gw = holder.get("gw")
        if gw and not (self.cfg.runner.keep_workspaces or dry_run):
            gw.cleanup()
        elif gw:
            outcome.workspace = gw.path
        log.info("Finished %s: %s %s", issue.ref, outcome.status, outcome.mr_url or "")
        return outcome

    def _workspace(self, name: str) -> GitWorkspace:
        cfg = self.cfg
        return GitWorkspace(
            cfg.agent.workspace_dir / f"{name}-{int(time.time())}",
            branch_prefix=cfg.submission.branch_prefix,
            identity=self._identity(),
            credentials=self.forge.git_credentials(),
            helper_dir=cfg.agent.state_dir / "bin",
            ssl_verify=cfg.gitlab.ssl_verify,
        )

    def _prepare(self, issue: Issue, gw: GitWorkspace):
        cfg = self.cfg
        tasking = resolve_tasking(
            cfg.agent.tasking_dir, issue, gw.path,
            cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None,
        )
        log.info("%s: tasking layers: %s", issue.ref, tasking.describe())
        tasking.learned = LearningStore(cfg).prompt_section("developer", issue.project_path)
        files = gw.git("ls-files").splitlines()[:20000]
        text = "\n".join([issue.title, issue.description] + [n.body for n in (issue.notes or [])])
        attach_skills(cfg, tasking, "developer", files, text)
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
        return tasking

    def _failure_plan(self, issue: Issue, kind: str, reason: str, dry_run: bool) -> str:
        """Record why it failed and say what happens next (an automatic retry, or nothing until a human acts)."""
        L = self.cfg.labels
        prev = self.failures.get(issue.ref)
        used = dict(prev.used) if prev else {}
        will_retry, wait = plan(self.cfg.auto_retry, kind, used.get(kind, 0))
        if not dry_run:
            self.failures.put(issue.ref, FailureRecord(kind=kind, reason=reason, at=time.time(), used=used))
        if will_retry:
            policy = getattr(self.cfg.auto_retry, kind)
            again = "from these notes" if kind in ("budget", "checks") else "once the services answer again"
            text = (f"**This looks recoverable** ({KIND_TEXT[kind]}), so I'll try again automatically in about "
                    f"{wait} minutes, {again} (automatic retry {used.get(kind, 0) + 1} of {policy.retries}). "
                    f"Remove the `{L.failed}` label to retry sooner, or add `{L.human_override}` to stop me.")
        elif kind == "human":
            text = (f"**This needs a person** ({reason or 'not something I can retry by myself'}), so I won't retry it "
                    f"automatically. Remove the `{L.failed}` label once it's sorted out and I'll try again.")
        else:
            text = (f"I've already retried this automatically {used.get(kind, 0)} time(s) ({KIND_TEXT[kind]}), so I'm "
                    f"leaving it for a person now. Remove the `{L.failed}` label to have me try again.")
        return text + "\n" + marker(kind, used.get(kind, 0), reason)

    def _grant(self, gw: GitWorkspace, issue: Issue) -> Any:
        """A maintainer's permission to adapt existing tests (label + scope on the live issue), recorded on `gw`."""
        perm = current_permission(self.forge, issue, self.cfg.labels.allow_test_changes)
        gw.test_permission = perm            # type: ignore[attr-defined]
        return perm

    def _permitted_note(self, gw: GitWorkspace, base: str | None) -> str:
        """Merge request text naming existing tests that were edited under such a permission."""
        if not base or not getattr(gw, "test_permission", None):
            return ""
        done: list[tuple[str, str]] = []
        try:
            gw.protected_test_changes(base, self.cfg.runner.test_file_patterns,
                                      additive=self.cfg.runner.existing_test_policy == "additive", permitted_out=done)
        except Exception:
            log.exception("Could not list the permitted test edits")
        return permission_note(done, self.cfg.labels.allow_test_changes)

    def _tests_check(self, gw: GitWorkspace, base: str | None, target: str, issue: Issue | None = None) -> Any:
        """Finish-time check that tests existing on `target` are untouched (runner.protect_existing_tests)."""
        if not base or not self.cfg.runner.protect_existing_tests:
            return None

        def check() -> str | None:
            if issue is not None:
                self._grant(gw, issue)       # re-read: a maintainer may have withdrawn the label meanwhile
            additive = self.cfg.runner.existing_test_policy == "additive"
            restored = gw.restore_protected_tests(base, self.cfg.runner.test_file_patterns, additive=additive)
            if restored:
                log.warning("Restored %d existing test(s) the agent had removed or changed: %s", len(restored),
                            ", ".join(restored))
                return RESTORED_NOTICE.format(target=target, what="removed or changed them",
                                              items="\n".join(f"- `{r}`" for r in restored[:20]))
            found = gw.protected_test_changes(base, self.cfg.runner.test_file_patterns,
                                              additive=self.cfg.runner.existing_test_policy == "additive")
            if not found:
                return None
            return PROTECTED_TESTS_REFUSAL.format(target=target, base=base[:12],
                                                  items="\n".join(f"- {v.describe()}" for v in found[:20]),
                                                  policy=POLICY_NOTE_ADDITIVE
                                                  if self.cfg.runner.existing_test_policy == "additive" else "")
        return check

    def _taken_over(self, issue: Issue, mr: Any = None) -> bool:
        """Has a human set the override label on the issue (or the MR being extended) since the run started?"""
        label = self.cfg.labels.human_override
        try:
            if label in self.forge.current_labels(issue.project_id, issue.iid, kind="issue"):
                return True
            return bool(mr) and label in self.forge.current_labels(mr.project_id, mr.iid)
        except Exception:
            log.warning("Could not re-check labels on %s", issue.ref, exc_info=True)
            return False

    # ------------------------------------------------------------------ unfinished work
    def _track(self, issue: Issue, holder: dict[str, Any], gw: GitWorkspace, url: str | None, dry_run: bool) -> None:
        """Remember where this run's unfinished work goes, here and on disk (for a restart after a crash)."""
        wip = wip_branch(self.cfg.submission.branch_prefix, "issue", issue.iid)
        holder["save"] = (issue.ref, None if dry_run else url, wip)
        if not dry_run:
            self.state.register_workspace(f"issue:{issue.ref}", kind="issue", project_id=issue.project_id,
                                          iid=issue.iid, path=str(gw.path), base=gw.base_sha, url=url,
                                          wip=wip, progress_key=issue.ref, tests_base=getattr(gw, "tests_base", None))

    def _pushed(self, issue: Issue, gw: GitWorkspace) -> None:
        self.state.register_workspace(f"issue:{issue.ref}", pushed=gw.pushed_sha)

    def _save_progress(self, holder: dict[str, Any], reason: str, dry_run: bool) -> str:
        """Push the run's unfinished changes to its WIP branch. Returns a paragraph for the comment."""
        if dry_run or not self.cfg.runner.save_progress_on_failure or "save" not in holder:
            return ""
        key, url, wip = holder["save"]
        saved = self.progress.save(holder.get("gw"), key=key, push_url=url, branch=wip, reason=reason)
        return f"{saved.describe()}\n\n" if saved else ""

    def _restore(self, issue: Issue, gw: GitWorkspace, url: str, resumed: list[str] | None) -> str | None:
        """Check the remote for earlier work on this issue and pick it up. Returns context for the model."""
        parts = []
        if resumed is not None:
            parts.append(f"## This issue's branch already exists\nThe branch `{gw.branch}` was pushed earlier (by an "
                         "earlier attempt or by a person) and has no merge request yet, so you are continuing on it. "
                         "It already has these commits (newest first); build on them, don't redo them:\n"
                         + ("\n".join(f"- {c}" for c in resumed[:30]) or "- (none)"))
        if self.cfg.runner.resume_from_remote:
            restored = self.progress.restore(gw, key=issue.ref, url=url,
                                             branch=wip_branch(self.cfg.submission.branch_prefix, "issue", issue.iid))
            if restored:
                parts.append(restored.context())
        return "\n\n".join(parts) or None

    def _closed_request_for(self, repo: Any, branch: str) -> bool:
        try:
            return self.forge.branch_had_change_request(repo, branch)
        except Exception:
            log.warning("Could not check for closed merge requests from %s", branch, exc_info=True)
            return True   # be safe: don't build on a branch that may have been rejected

    def _unfinished(self, issue: Issue, result: AgentResult, dry_run: bool,
                    holder: dict[str, Any] | None = None) -> Outcome | None:
        """Report a run that gave up or didn't complete; None if it completed."""
        L = self.cfg.labels
        saved = ""
        if result.status != COMPLETED:
            saved = self._save_progress(holder or {}, f"run ended: {result.status}", dry_run)
        if result.status == GAVE_UP:
            questions = "\n".join(f"- {q}" for q in result.questions)
            body = f"🤔 I couldn't complete this task.\n\n{result.detail or result.summary}"
            if questions:
                body += f"\n\n**Questions:**\n{questions}"
            if saved:
                body += f"\n\n{saved.strip()}"
            body += (f"\n\nReply with more detail and remove the `{L.needs_info}` label and I'll try again."
                     f"\n\n{self._footer(result)}")
            self._labels(issue, add=[L.needs_info], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return Outcome(NEEDS_INFO, issue.ref, detail=result.detail, agent=result)
        if result.status != COMPLETED:
            body = f"⚠️ I couldn't finish this task (`{result.status}`).\n\n```\n{result.detail[-3000:]}\n```\n\n"
            if result.handoff:
                body += f"**Where I got to:**\n\n{result.handoff}\n\n"
            body += saved
            kind, reason = classify_result(result.status, result.detail)
            body += f"{self._failure_plan(issue, kind, reason, dry_run)}\n\n{self._footer(result)}"
            self._labels(issue, add=[L.failed], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return Outcome(FAILED, issue.ref, detail=result.detail, agent=result)
        return None

    def _commit(self, issue: Issue, gw: GitWorkspace, result: AgentResult, dry_run: bool) -> tuple[list[str], Outcome | None]:
        """Commit the run's changes. Returns (reverted protected paths, outcome if there's nothing to submit)."""
        L = self.cfg.labels
        reverted = gw.revert_paths(self.cfg.runner.forbidden_paths)
        commit_msg = result.commit_message or f"Resolve {issue.ref}: {issue.title}"
        if f"#{issue.iid}" not in commit_msg:
            commit_msg += f"\n\nRefs {issue.ref}"
        gw.commit_all(commit_msg)
        if not gw.has_commits_since_base():
            body = (f"I looked into this but made no changes.\n\n{result.summary}\n\n"
                    f"If changes are needed, add detail and remove the `{L.needs_info}` label.\n\n{self._footer(result)}")
            self._labels(issue, add=[L.needs_info], remove=[L.in_progress], dry_run=dry_run)
            self._comment(issue, body, dry_run)
            return reverted, Outcome(NO_CHANGES, issue.ref, detail=result.summary, agent=result)
        return reverted, None

    def _process(
        self, issue: Issue, dry_run: bool, holder: dict[str, Any]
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

        home = None
        if cfg.grouping.mode != "off":
            try:
                home = IssueGrouper(cfg, self.forge, self.runner.llm).find_home(issue)
            except Exception:
                log.exception("Could not check %s against open merge requests; starting a new branch", issue.ref)
        if home:
            return self._extend(issue, home, dry_run, holder)

        push_target = None if dry_run else self.forge.prepare_push_target(repo, sub.mode)
        url = push_target.push_url if push_target else repo.clone_url

        gw = self._workspace(f"{project_dir_name(issue.project_path)}-{issue.iid}")
        holder["gw"] = gw
        # Look at the remote first: an earlier attempt (or a person) may already have pushed this branch.
        remote_tip = None
        if cfg.runner.resume_from_remote:
            try:
                remote_tip = gw.remote_sha(url, branch)
            except GitError:
                log.warning("%s: could not check the remote for %s", issue.ref, branch, exc_info=True)
            if remote_tip and self._closed_request_for(repo, branch):
                log.info("%s: %s belongs to a closed merge request; starting fresh", issue.ref, branch)
                remote_tip = None
        gw.clone(repo.clone_url, target, depth=cfg.runner.clone_depth)
        resumed: list[str] | None = None
        if remote_tip:
            try:
                gw.resume_branch(url, branch, f"refs/remotes/origin/{target}")
                resumed = gw.git("log", "--format=%h %an: %s", f"{gw.base_sha}..HEAD").splitlines()
                log.info("%s: continuing on the existing branch %s (%d commits)", issue.ref, branch, len(resumed))
            except GitError:
                log.warning("%s: could not continue on %s; starting fresh", issue.ref, branch, exc_info=True)
                remote_tip = None
                gw.git("checkout", "-q", "--detach", f"refs/remotes/origin/{target}")
                gw.base_sha = gw.git("rev-parse", "HEAD")
        if not remote_tip:
            gw.create_branch(branch)
        gw.tests_base = gw.base_sha   # type: ignore[attr-defined]
        self._track(issue, holder, gw, url, dry_run)
        resume_context = self._restore(issue, gw, url, resumed)
        tasking = self._prepare(issue, gw)

        test_permission = self._grant(gw, issue)
        result = self.runner.run(
            issue=issue, workspace=gw.path, branch=branch, target_branch=target,
            request_kind=self.request_kind, tasking=tasking,
            transcript_path=self.state.transcript_path(issue),
            has_changes=lambda: bool(gw.changed_files()),
            previous_handoff=self.state.load_handoff(issue.ref),
            branch_context=resume_context,
            test_permission=test_permission,
            finish_check=self._tests_check(gw, gw.base_sha, target, issue),
            planning=cfg.planning,
            checklist=(IssueChecklist(self.forge, issue)
                       if cfg.runner.update_issue_checklist and not dry_run else None),
        )
        if self._taken_over(issue):
            log.info("%s: a human took over during the run; not pushing anything", issue.ref)
            return Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result), gw, result
        if result.handoff and not dry_run:
            self.state.save_handoff(issue.ref, result.handoff)
        stop = self._unfinished(issue, result, dry_run, holder)
        if stop:
            return stop, gw, result
        reverted, stop = self._commit(issue, gw, result, dry_run)
        if stop:
            return stop, gw, result

        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")
        if dry_run:
            return Outcome(DRY_RUN, issue.ref, detail=stat, agent=result), gw, result

        assert push_target is not None
        # A branch that existed when we started only gets fast-forwarded (never rewrites anyone's commits).
        gw.push(push_target.push_url, force=not remote_tip, rebase_on_reject=cfg.runner.rebase_on_push_rejection)
        self._pushed(issue, gw)
        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")

        description = (
            f"Closes {issue.ref}\n\n## Summary\n\n{result.summary or '(no summary provided)'}\n\n"
            f"## Files changed\n\n```\n{stat}\n```\n"
        )
        if reverted:
            description += ("\n> **Note:** changes to these protected paths were discarded by policy: "
                            + ", ".join(f"`{p}`" for p in reverted) + "\n")
        description += self._permitted_note(gw, getattr(gw, "tests_base", None))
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
        self.progress.clear(gw, key=issue.ref, url=url, branch=holder["save"][2])
        self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=False)
        self._comment(issue, f"✅ I've opened {mr.web_url} for review.\n\n{result.summary[:2000]}\n\n{self._footer(result)}",
                      False)
        return Outcome(MR_OPENED, issue.ref, mr_url=mr.web_url, agent=result), gw, result

    # ------------------------------------------------------------------ related issue -> existing branch
    def _extend(
        self, issue: Issue, home: Home, dry_run: bool, holder: dict[str, Any]
    ) -> tuple[Outcome, GitWorkspace | None, AgentResult | None]:
        """Implement `issue` on the branch of an open merge request for closely related work, and add it there."""
        cfg, L, mr = self.cfg, self.cfg.labels, home.mr
        others = ", ".join(i.ref for i in home.issues)
        src = self.forge.get_repo(mr.source_project_id or mr.project_id)

        gw = self._workspace(f"{project_dir_name(issue.project_path)}-{issue.iid}-on-{mr.iid}")
        holder["gw"] = gw
        gw.clone(src.clone_url, mr.source_branch, depth=cfg.runner.clone_depth)
        gw.adopt_branch(mr.source_branch)
        tests_base = (gw.merge_base_with(self.forge.get_repo(mr.project_id).clone_url, mr.target_branch)
                      if cfg.runner.protect_existing_tests else None)
        gw.tests_base = tests_base   # type: ignore[attr-defined]
        self._track(issue, holder, gw, src.clone_url, dry_run)
        resume_context = self._restore(issue, gw, src.clone_url, None)
        tasking = self._prepare(issue, gw)

        done = "\n".join(f"- {i.ref}: {i.title}" for i in home.issues)
        context = (
            f"## This issue goes on an existing branch\n"
            f"It is closely related to work already in progress ({home.reason}), so you are working on the branch "
            f"`{mr.source_branch}` of merge request {mr.ref} ({mr.title}), which already implements:\n{done}\n\n"
            "Build on that work: keep it, follow the structure and patterns it already uses, and add what this issue "
            "needs. Don't redo, rename or remove the earlier issues' work unless this issue asks for it. Look at the "
            "existing files before you start."
        )
        if resume_context:
            context += "\n\n" + resume_context
        test_permission = self._grant(gw, issue)
        result = self.runner.run(
            issue=issue, workspace=gw.path, branch=mr.source_branch, target_branch=mr.target_branch,
            request_kind=self.request_kind, tasking=tasking,
            transcript_path=self.state.transcript_path(issue),
            has_changes=lambda: bool(gw.changed_files()),
            previous_handoff=self.state.load_handoff(issue.ref),
            branch_context=context,
            test_permission=test_permission,
            finish_check=self._tests_check(gw, tests_base, mr.target_branch, issue),
            planning=cfg.planning,
        )
        if self._taken_over(issue, mr):
            log.info("%s: a human took over during the run; not pushing to %s", issue.ref, mr.ref)
            return Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result), gw, result
        if result.handoff and not dry_run:
            self.state.save_handoff(issue.ref, result.handoff)
        stop = self._unfinished(issue, result, dry_run, holder)
        if stop:
            return stop, gw, result
        reverted, stop = self._commit(issue, gw, result, dry_run)
        if stop:
            return stop, gw, result

        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")
        if dry_run:
            return Outcome(DRY_RUN, issue.ref, mr_url=mr.web_url, detail=f"would add to {mr.ref}\n{stat}",
                           agent=result), gw, result

        # fast-forward only: never rewrite the MR's existing commits; if someone pushed meanwhile, replay on top
        gw.push(src.clone_url, force=False, rebase_on_reject=cfg.runner.rebase_on_push_rejection)
        self._pushed(issue, gw)
        self.forge.update_mr_description(mr, self._redact(self._extended_description(
            mr, issue, result, stat, reverted, self._permitted_note(gw, tests_base))))
        self.forge.comment_mr(mr, self._redact(
            f"### 🤖 Added {issue.ref}: {issue.title}\n\nThis merge request now also implements {issue.ref}, because "
            f"{home.reason}.\n\n{result.summary[:2000]}\n\n```\n{stat}\n```\n\n---\n{self._footer(result)}"))
        self.state.clear_handoff(issue.ref)
        self.progress.clear(gw, key=issue.ref, url=src.clone_url, branch=holder["save"][2])
        self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=False)
        self._comment(issue, f"✅ I've added this to {mr.web_url}, together with {others}, because {home.reason}."
                             f"\n\n{result.summary[:2000]}\n\n{self._footer(result)}", False)
        return Outcome(MR_EXTENDED, issue.ref, mr_url=mr.web_url, agent=result,
                       detail=f"added to {mr.ref} ({home.how}): {home.reason}"), gw, result

    def _extended_description(self, mr, issue: Issue, result: AgentResult, stat: str, reverted: list[str],
                              permitted: str = "") -> str:
        desc = mr.description or ""
        refs = list(LINKED_ISSUE_RX.finditer(desc))
        line = f"Closes {issue.ref}"
        if refs:
            end = desc.find("\n", refs[-1].end())
            end = len(desc) if end == -1 else end
            desc = desc[:end] + "\n" + line + desc[end:]
        else:
            desc = line + "\n\n" + desc
        section = (f"\n\n## {issue.ref}: {issue.title}\n\n{result.summary or '(no summary provided)'}\n\n"
                   f"```\n{stat}\n```\n")
        if reverted:
            section += ("\n> **Note:** changes to these protected paths were discarded by policy: "
                        + ", ".join(f"`{p}`" for p in reverted) + "\n")
        section += permitted
        marker = "\n---\n🤖"
        cut = desc.rfind(marker)   # keep the footer last
        return (desc[:cut] + section + desc[cut:]) if cut != -1 else desc + section
