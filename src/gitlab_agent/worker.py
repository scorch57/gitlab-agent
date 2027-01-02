"""Processes a single issue: claim -> clone -> agent -> commit -> push branch -> open request."""

from __future__ import annotations

import logging
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .checklist import IssueChecklist, criteria
from .test_permission import current_permission, permission_note
from .agent import COMPLETED, DONE, GAVE_UP, VERIFY_FAILED, AgentResult, AgentRunner
from .agent.acceptance import CANNOT_CHECK, CHECKED_NOTE, MET, Report, check_issue, feedback
from .agent.tools.base import ToolContext, scrubbed_env
from .config import Config, SplitGate
from .forge.base import ChangeRequestSpec, Forge, Issue
from .git_ops import GitError, GitIdentity, GitWorkspace, branch_name_for
from .progress import RESTORED_WORK, ProgressKeeper, wip_branch
from .decisions import Decider
from .model_select import apply_selection
from .checks import CHANGES_RESOLVE, PLAN_RESOLVES, CheckResult, run_check
from .stacking import SplitPlan, SplitStore, decide_split, part_branch, part_context
from .agent.test_guard import POLICY_NOTE_ADDITIVE, PROTECTED_TESTS_REFUSAL, RESTORED_NOTICE
from .grouping import LINKED_ISSUE_RX, Home, IssueGrouper
from .failures import FailureLog, FailureRecord, KIND_TEXT, classify_exception, classify_result, marker, plan
from .learning import LearningStore
from .skills import attach_skills
from .spending import tracker_for
from .state import StateStore
from .tasking import project_dir_name, resolve_tasking

log = logging.getLogger(__name__)

MR_OPENED = "mr_opened"
MR_EXISTS = "mr_exists"
STOPPED = "stopped"           # a human took over (labels.human_override) during the run; nothing was pushed
MR_EXTENDED = "mr_extended"   # added to the branch/merge request of closely related work
WAITING = "waiting"           # it belongs with a merge request that isn't ready to be built on yet; nothing was started
NEEDS_INFO = "needs_info"
NO_CHANGES = "no_changes"
FAILED = "failed"
DRY_RUN = "dry_run"


PLAN_CLAIM = "to fully resolve the issue"
PLAN_ADVICE = ("Read the issue again and write a better plan: cover every requirement it states, with concrete steps "
               "naming the files and functions to change and the tests to add or update.")
RESULT_CLAIM = "to do what the issue asks"
RESULT_ADVICE = ("Read the issue again and compare it with what is on this branch now (`git diff` against the target "
                 "branch). Do anything that is missing or only partly done, and fix anything that doesn't match what "
                 "the issue asks; keep what is already right. If you're sure it's all done, call `finish` without "
                 "changes and say why in the summary.")


def issue_text(issue: Issue) -> str:
    return f"# Issue {issue.ref}: {issue.title}\n\n{(issue.description or '(no description)')[:8000]}"


@dataclass
class Outcome:
    status: str
    issue_ref: str
    mr_url: str | None = None
    detail: str = ""
    workspace: Path | None = None
    agent: AgentResult | None = field(default=None, repr=False)
    checks: dict[str, str] = field(default_factory=dict)    # decisions checks of the work: name -> score


class IssueWorker:
    def __init__(self, config: Config, forge: Forge, runner: AgentRunner, state: StateStore,
                 grouper: IssueGrouper | None = None):
        self.grouper = grouper or IssueGrouper(config, forge, getattr(runner, "llm", None))
        self.cfg = config
        self.forge = forge
        self.runner = runner
        self.state = state
        self.failures = FailureLog(config.agent.state_dir)
        self.progress = ProgressKeeper.from_config(config)
        self.decider = Decider(config, getattr(runner, "llm", None))
        self.splits = SplitStore(config.agent.state_dir)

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
        if outcome.status not in (FAILED, WAITING) and not dry_run:
            self.failures.clear(issue.ref)
        if outcome.status == WAITING and not dry_run:      # its merge request changed since this issue was picked
            self._labels(issue, add=[], remove=[L.in_progress], dry_run=False)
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
        apply_selection(cfg, tasking, "developer.plan", "developer.execute")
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
            tracker = tracker_for(self.cfg)
            if kind == "spend":
                when = tracker.status.resets() if tracker else "once there is budget again"
                text = (f"**My model budget ran out while I was working on this.** I'll continue by myself {when}"
                        + (", in smaller parts, because this issue has already used more than one whole budget"
                           if tracker and tracker.too_large_ever(issue.ref) and self._may_split() else "")
                        + f" (attempt {used.get(kind, 0) + 1} of {policy.retries}). Add `{L.human_override}` to stop me.")
            else:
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

    def _inbox(self, issue: Issue) -> Callable[[], str]:
        """What people write on the issue while the run is going. Its task shows only the comments from before."""
        limit = self.cfg.tasking.max_issue_notes
        seen = {(n.created_at, n.author_username) for n in issue.notes}

        def read() -> str:
            try:
                notes = self.forge.load_notes(issue, limit)
            except Exception:
                log.warning("Could not look for new comments on %s", issue.ref, exc_info=True)
                return ""
            new = [n for n in notes if (n.created_at, n.author_username) not in seen]
            seen.update((n.created_at, n.author_username) for n in new)
            new = [n for n in new if "🤖" not in n.body and not n.system and n.body.strip()]
            if not new:
                return ""
            issue.notes = [*issue.notes, *new]
            log.info("%s: %d new comment(s) passed on to the running session", issue.ref, len(new))
            return ("New on the issue since you started. Take it into account; where it corrects something, it replaces what you were "
                    "told before:\n\n" + "\n\n".join(f"@{n.author_username} wrote:\n{n.body.strip()[:8000]}" for n in new))
        return read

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
    def _progress_names(self, issue: Issue, part: int | None) -> tuple[str, str]:
        """(progress key, WIP branch) for the issue, or for one part of a split issue."""
        prefix = self.cfg.submission.branch_prefix
        if part:
            return f"{issue.ref}~p{part}", wip_branch(prefix, "issue", f"{issue.iid}-p{part}")   # type: ignore[arg-type]
        return issue.ref, wip_branch(prefix, "issue", issue.iid)

    def _track(self, issue: Issue, holder: dict[str, Any], gw: GitWorkspace, url: str | None, dry_run: bool,
               part: int | None = None) -> None:
        """Remember where this run's unfinished work goes, here and on disk (for a restart after a crash)."""
        key, wip = self._progress_names(issue, part)
        holder["save"] = (key, None if dry_run else url, wip)
        if not dry_run:
            self.state.register_workspace(f"issue:{issue.ref}", kind="issue", project_id=issue.project_id,
                                          iid=issue.iid, path=str(gw.path), base=gw.base_sha, url=url,
                                          wip=wip, progress_key=key, tests_base=getattr(gw, "tests_base", None),
                                          pushed=gw.pushed_sha)

    def _pushed(self, issue: Issue, gw: GitWorkspace) -> None:
        self.state.register_workspace(f"issue:{issue.ref}", pushed=gw.pushed_sha)

    def _save_progress(self, holder: dict[str, Any], reason: str, dry_run: bool) -> str:
        """Push the run's unfinished changes to its WIP branch. Returns a paragraph for the comment."""
        if dry_run or not self.cfg.runner.save_progress_on_failure or "save" not in holder:
            return ""
        key, url, wip = holder["save"]
        saved = self.progress.save(holder.get("gw"), key=key, push_url=url, branch=wip, reason=reason)
        return f"{saved.describe()}\n\n" if saved else ""

    def _restore(self, issue: Issue, gw: GitWorkspace, url: str, resumed: list[str] | None,
                 part: int | None = None) -> str | None:
        """Check the remote for earlier work on this issue and pick it up. Returns context for the model."""
        parts = []
        if resumed is not None:
            parts.append(f"## This issue's branch already exists\nThe branch `{gw.branch}` was pushed earlier (by an "
                         "earlier attempt or by a person) and has no merge request yet, so you are continuing on it. "
                         "It already has these commits (newest first); build on them, don't redo them:\n"
                         + ("\n".join(f"- {c}" for c in resumed[:30]) or "- (none)"))
        if self.cfg.runner.resume_from_remote:
            key, wip = self._progress_names(issue, part)
            restored = self.progress.restore(gw, key=key, url=url, branch=wip)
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

        plan = self.splits.load(issue.ref)               # an earlier attempt already split it: keep that plan
        if plan and plan.split and plan.deliver == "stacked":
            if not dry_run:
                self.failures.started(issue.ref)
            return self._stacked(issue, plan, repo, target, branch, dry_run, holder)

        home = None
        if cfg.grouping.mode != "off":
            try:
                home = self.grouper.find_home(issue)
            except Exception:
                log.exception("Could not check %s against open merge requests; starting a new branch", issue.ref)
        if home and home.wait:
            log.info("%s waits for %s: %s", issue.ref, home.mr.ref, home.wait)
            return Outcome(WAITING, issue.ref, mr_url=home.mr.web_url,
                           detail=f"waiting for {home.mr.ref}: {home.wait}"), None, None

        if not dry_run:
            self.failures.started(issue.ref)

        tracker = tracker_for(cfg)
        forced = bool(tracker and not (plan and plan.split) and tracker.too_large_ever(issue.ref))
        if plan is None or forced:
            gate = self._split_gate(issue)
            if gate is not None:
                # A grouped issue shares its merge request's branch, so its parts are commits on that branch. One
                # that is stacked on another merge request is already a stack: its parts are commits too.
                deliver = "commits" if home else self._deliver(gate)
                plan = decide_split(cfg, self.decider, self.runner.llm, issue, gate=gate, deliver=deliver,
                                    model=self._developer_model(issue), forced=forced)
                log.info("%s: split check: %s (%s)", issue.ref,
                         f"{len(plan.parts)} parts as {plan.deliver}" if plan.split else "no split", plan.source)
                if not dry_run and plan.cacheable:
                    self.splits.save(issue.ref, plan)
                if plan.split:
                    self._comment(issue, self._split_comment(plan, None if home and home.stack else home), dry_run)
        split = plan if plan and plan.split else None
        if home and home.stack:
            return self._build(issue, repo, target, branch, dry_run, holder, plan=split, start=home.mr.source_branch,
                               prev_mr=home.mr, base=home)
        if home:
            return self._extend(issue, home, dry_run, holder, plan=split)
        if split and split.deliver == "stacked":
            return self._stacked(issue, split, repo, target, branch, dry_run, holder)
        return self._build(issue, repo, target, branch, dry_run, holder, plan=split)

    # ------------------------------------------------------------------ splitting
    def _split_gate(self, issue: Issue) -> SplitGate | None:
        """The effective decisions.split settings for this issue (the config, plus any `split:` in the operator
        tasking layers for its project, labels or the issue), or None when splitting is off for it."""
        d = self.cfg.decisions
        if not (d.enabled and self.decider.enabled):
            return None
        gate = d.split
        try:
            override = resolve_tasking(self.cfg.agent.tasking_dir, issue).split
        except Exception:
            log.warning("%s: could not read tasking split settings", issue.ref, exc_info=True)
            override = {}
        if override:
            merged = gate.model_dump()
            merged.update({k: v for k, v in override.items() if k != "criteria"})
            merged["criteria"] = {**gate.criteria, **(override.get("criteria") or {})}
            gate = SplitGate.model_validate(merged)
        return gate if gate.enabled else None

    def _developer_model(self, issue: Issue) -> str | None:
        """The model that will do the work, before the run is prepared: parts are sized to its context. Only the
        gateway's limits differ per model, so it isn't looked up otherwise."""
        if self.cfg.runner.context_source != "gateway":
            return None
        try:
            tasking = resolve_tasking(self.cfg.agent.tasking_dir, issue)
            apply_selection(self.cfg, tasking, "developer.execute")
            return tasking.model
        except Exception:
            log.warning("%s: could not work out the developer model for sizing", issue.ref, exc_info=True)
            return None

    def _deliver(self, gate: SplitGate) -> str:
        # A fork's merge request can't target another merge request's branch, so forks can't stack.
        return gate.deliver if self.cfg.submission.mode == "merge_request" else "commits"

    def _may_split(self) -> bool:
        """Is splitting possible at all with this deployment's config (projects can still turn it off)?"""
        d = self.cfg.decisions
        return bool(d.enabled and d.split.enabled and self.decider.enabled)

    def _had_request(self, repo: Any, branch: str) -> bool:
        try:
            return self.forge.branch_had_change_request(repo, branch)
        except Exception:
            log.warning("Could not check for earlier merge requests from %s", branch, exc_info=True)
            return False

    def _split_comment(self, plan: SplitPlan, home: Home | None = None) -> str:
        p = f" ({plan.probability:.0%}, {plan.source})" if plan.probability is not None else ""
        if plan.deliver == "commits":
            where = f"on the branch of {home.mr.web_url}" if home else "on one branch"
            return (f"🪜 I'll do this issue in {len(plan.parts)} smaller parts{p}, one after another {where}: one "
                    f"session and one commit per part, submitted together.\n\n{plan.outline()}")
        return (f"🪜 This issue looks better as {len(plan.parts)} smaller merge requests{p}, so I'll deliver it as a "
                "stack: each part is its own merge request on top of the previous one, so each can be reviewed "
                f"on its own.\n\n{plan.outline()}\n\nMerge them in order; GitLab retargets the next one when one "
                "is merged.")

    def _run_parts(self, issue: Issue, gw: GitWorkspace, plan: SplitPlan, holder: dict[str, Any], dry_run: bool,
                   run: Any, push_part: Any, first_context: str | None, work_branch: str,
                   mr: Any = None) -> tuple[AgentResult | None, Outcome | None]:
        """Work a split issue's parts one after another in this workspace: one run and one commit per part,
        each pushed to `work_branch` (no pipeline) so a retry continues after the last finished part."""
        n = len(plan.parts)
        summaries, results = [], []
        first = True
        for k in range(1, n + 1):
            title = plan.parts[k - 1].title
            if k in plan.done:
                summaries.append(f"**Part {k}: {title}** (done in an earlier attempt)")
                continue
            context = part_context(plan, k, None, None)
            if first and first_context:
                context += "\n\n" + first_context
            first = False
            result = run(context)
            results.append(result)
            if self._taken_over(issue, mr):
                log.info("%s: a human took over during part %d; not pushing anything", issue.ref, k)
                return result, Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result)
            if result.handoff and not dry_run:
                self.state.save_handoff(issue.ref, result.handoff)
            stop = self._unfinished(issue, result, dry_run, holder)
            if stop:
                stop.detail = f"part {k} of {n} ({title}): {stop.detail}"
                return result, stop
            gw.revert_paths(self.cfg.runner.forbidden_paths)
            msg = result.commit_message or title
            msg = f"Part {k}/{n}: {msg}" if not msg.lower().startswith("part ") else msg
            if f"#{issue.iid}" not in msg:
                msg += f"\n\nRefs {issue.ref}"
            committed = gw.commit_all(msg)
            summaries.append(f"**Part {k}: {title}**" + (f": {result.summary}" if committed else
                                                         ": no changes were needed"))
            plan.done.append(k)
            if not dry_run:
                if committed:
                    push_part(k == n)
                    gw.pushed_sha = gw.git("rev-parse", "HEAD")
                    self._pushed(issue, gw)
                    if "save" in holder:
                        self.progress.clear(gw, key=holder["save"][0], url=holder["save"][1], branch=holder["save"][2])
                self.splits.save(issue.ref, plan)
                self.state.clear_handoff(issue.ref)
                if k < n:
                    self._comment(issue, f"✅ Part {k} of {n} done ({title})"
                                         + (f", committed to `{work_branch}`" if committed else ", no changes needed")
                                         + f". Next: part {k + 1}, {plan.parts[k].title}.\n\n{self._footer(result)}",
                                  False)
        last = results[-1] if results else AgentResult(status=COMPLETED)
        usage = {"prompt_tokens": sum(r.usage.get("prompt_tokens", 0) for r in results),
                 "completion_tokens": sum(r.usage.get("completion_tokens", 0) for r in results)}
        combined = replace(last, summary=f"Done in {n} parts, one commit each:\n\n" + "\n\n".join(summaries),
                           mr_title=None, commit_message="", iterations=sum(r.iterations for r in results),
                           usage=usage)
        return combined, None

    def _stacked(self, issue: Issue, plan: SplitPlan, repo: Any, target: str, branch: str, dry_run: bool,
                 holder: dict[str, Any]) -> tuple[Outcome, GitWorkspace | None, AgentResult | None]:
        """Work the parts in order. Parts that already have an open merge request are skipped, so a retry carries
        on where the last attempt stopped."""
        n = len(plan.parts)
        prev, prev_mr = target, None
        opened: list[Any] = []
        last: tuple[Outcome, GitWorkspace | None, AgentResult | None] | None = None
        for k in range(1, n + 1):
            b = part_branch(branch, k)
            existing = self.forge.find_open_change_request(repo, b)
            if existing:
                prev, prev_mr = b, existing
                opened.append(existing)
                continue
            if self._had_request(repo, b):              # merged (or closed by a person): that part is settled
                log.info("%s: part %d (%s) already had a merge request; moving on", issue.ref, k, b)
                prev, prev_mr = target, None            # merged/closed: next part starts from the target
                continue
            if last and last[1] and not (self.cfg.runner.keep_workspaces or dry_run):
                last[1].cleanup()                       # the previous part is done; process() cleans up the last
            last = self._build(issue, repo, target, b, dry_run, holder, part=k, plan=plan, start=prev,
                               prev_mr=prev_mr)
            outcome = last[0]
            if outcome.status != MR_OPENED:
                if opened and outcome.status not in (DRY_RUN,):
                    outcome.detail = (f"part {k} of {n}: {outcome.detail}" if outcome.detail else f"part {k} of {n}")
                return last
            mr = holder.get("mr")
            prev, prev_mr = b, mr
            opened.append(mr)
        if last is None:                                 # every part already has a merge request
            self._labels(issue, add=[self.cfg.labels.review], remove=[self.cfg.labels.in_progress], dry_run=dry_run)
            if not dry_run:
                self.splits.clear(issue.ref)
            return Outcome(MR_EXISTS, issue.ref, mr_url=opened[-1].web_url if opened else None), None, None
        if not dry_run:
            self.splits.clear(issue.ref)
        return last

    # ------------------------------------------------------------------ one branch -> one merge request
    def _build(self, issue: Issue, repo: Any, target: str, branch: str, dry_run: bool, holder: dict[str, Any], *,
               part: int | None = None, plan: SplitPlan | None = None, start: str | None = None,
               prev_mr: Any = None, base: Home | None = None,
               ) -> tuple[Outcome, GitWorkspace | None, AgentResult | None]:
        """Implement the issue (or one part of it) on `branch`, starting from `start` (default: the target),
        and open a merge request into `start`. `base`: the other issue's merge request that `start` belongs to. With a commits-mode `plan` (and no `part`), all the parts are
        worked here one after another and submitted as one merge request."""
        cfg, L, sub = self.cfg, self.cfg.labels, self.cfg.submission
        in_commits = bool(plan and plan.deliver == "commits" and part is None)
        n = len(plan.parts) if plan and not in_commits else 0
        final = part is None or part == n
        push_target = None if dry_run else self.forge.prepare_push_target(repo, sub.mode)
        url = push_target.push_url if push_target else repo.clone_url

        gw = self._workspace(f"{project_dir_name(issue.project_path)}-{issue.iid}" + (f"-p{part}" if part else ""))
        holder["gw"] = gw
        # Look at the remote first: an earlier attempt (or a person) may already have pushed this branch.
        remote_tip = None
        if plan and plan.extend_mr is not None:
            log.info("%s: %s was staged for !%d; starting fresh on %s", issue.ref, branch, plan.extend_mr, target)
            plan.done = []
            plan.extend_mr = None
        elif cfg.runner.resume_from_remote:
            try:
                remote_tip = gw.remote_sha(url, branch)
            except GitError:
                log.warning("%s: could not check the remote for %s", issue.ref, branch, exc_info=True)
            if remote_tip and self._closed_request_for(repo, branch):
                log.info("%s: %s belongs to a closed merge request; starting fresh", issue.ref, branch)
                remote_tip = None
        gw.clone(repo.clone_url, target, depth=cfg.runner.clone_depth)
        base_ref = f"refs/remotes/origin/{target}"
        mr_target = target
        if start and start != target:
            # A stacked part starts from the previous part's branch, unless that has been merged meanwhile.
            try:
                if gw.remote_sha(url, start):
                    gw.fetch_ref(url, start, f"refs/remotes/origin/{start}")
                    base_ref, mr_target = f"refs/remotes/origin/{start}", start
                else:
                    log.info("%s: %s is gone (merged?); %s starts from %s", issue.ref, start,
                             f"part {part}" if part else "it", target)
                    prev_mr = base = None
            except GitError:
                raise GitError(f"could not fetch {start}, the branch of "
                               + (base.mr.ref if base else "the previous part"))
            if base_ref != f"refs/remotes/origin/{target}":
                gw.git("checkout", "-q", "--detach", base_ref)
                gw.base_sha = gw.git("rev-parse", "HEAD")
        resumed: list[str] | None = None
        if remote_tip:
            try:
                gw.resume_branch(url, branch, base_ref)
                resumed = gw.git("log", "--no-merges", "--format=%h %an: %s", f"{gw.base_sha}..HEAD").splitlines()
                log.info("%s: continuing on the existing branch %s (%d commits)", issue.ref, branch, len(resumed))
                if new := gw.catch_up(base_ref, mr_target):      # merged since the last attempt, e.g. the request below it
                    log.info("%s: merged %d newer commit(s) of %s into %s", issue.ref, new, mr_target, branch)
                gw.pushed_sha = gw.git("rev-parse", "HEAD")      # only what comes after this is unfinished work
            except GitError:
                log.warning("%s: could not continue on %s; starting fresh", issue.ref, branch, exc_info=True)
                remote_tip = gw.pushed_sha = None
                gw.git("checkout", "-q", "--detach", base_ref)
                gw.base_sha = gw.git("rev-parse", "HEAD")
        if not remote_tip:
            gw.create_branch(branch)
        # Tests that exist on the target branch are protected; tests added by earlier parts aren't.
        gw.tests_base = (gw.git("merge-base", "HEAD", f"refs/remotes/origin/{target}", check=False) or gw.base_sha
                         ) if part and part > 1 else gw.base_sha   # type: ignore[attr-defined]
        self._track(issue, holder, gw, url, dry_run, part=part)
        resume_context = self._restore(issue, gw, url, resumed, part=part)
        if plan and part:
            resume_context = "\n\n".join(x for x in (part_context(plan, part, mr_target if mr_target != target
                                                                     else None, prev_mr), resume_context) if x)
        if base:
            resume_context = "\n\n".join(x for x in (self._stack_context(base), resume_context) if x)
        # Stacked on another issue's merge request, that branch is what this one is compared with and must not break.
        against = mr_target if base else target
        tasking = self._prepare(issue, gw)

        test_permission = self._grant(gw, issue)
        checks: dict[str, CheckResult | None] = {}

        inbox = self._inbox(issue)

        def run(context: str | None, fix: bool = False) -> AgentResult:
            return self.runner.run(
                issue=issue, workspace=gw.path, branch=branch, target_branch=against,
                request_kind=self.request_kind, tasking=tasking,
                transcript_path=self.state.transcript_path(issue),
                has_changes=lambda: bool(gw.changed_files()),
                previous_handoff=None if fix else self.state.load_handoff(issue.ref),
                branch_context=context,
                test_permission=test_permission,
                finish_check=self._tests_check(gw, getattr(gw, "tests_base", gw.base_sha), against, issue),
                planning=None if fix or self._continues(context) else cfg.planning,
                checklist=(IssueChecklist(self.forge, issue)
                           if cfg.runner.update_issue_checklist and not dry_run else None),
                plan_check=None if plan else self._plan_checker(issue, checks),
                checked_later=self._criteria_come_next(issue, part),
                inbox=inbox,
            )

        if in_commits:
            assert plan is not None
            if not remote_tip and plan.done:
                log.info("%s: %s isn't on the remote any more; starting the parts again", issue.ref, branch)
                plan.done = []
            result, stop = self._run_parts(
                issue, gw, plan, holder, dry_run, run,
                push_part=lambda is_final: gw.push_progress(url, branch,
                                                            skip_ci=cfg.runner.progress_skip_ci and not is_final),
                first_context=resume_context, work_branch=branch)
            if stop:
                return stop, gw, result
        else:
            result = run(resume_context)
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
        if not part:
            stop = self._result_check(issue, gw, result, run, dry_run, checks, reverted=reverted)
            if stop:
                return stop, gw, result
        accepted = ""
        if final:                    # the issue's criteria can only be met once its last part is done
            stop, accepted = self._acceptance(issue, gw, result, tasking, run, dry_run, holder, reverted=reverted)
            if stop:
                return stop, gw, stop.agent or result

        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")
        if dry_run:
            return Outcome(DRY_RUN, issue.ref, detail=stat, agent=result, checks=self._check_scores(checks)), gw, result

        assert push_target is not None
        # A branch that existed when we started only gets fast-forwarded (never rewrites anyone's commits).
        gw.push(push_target.push_url, force=not remote_tip, rebase_on_reject=cfg.runner.rebase_on_push_rejection)
        self._pushed(issue, gw)
        self.progress.clear(gw, key=holder["save"][0], url=url, branch=holder["save"][2])
        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")

        if plan and part:
            stack = (f"**Part {part} of {n}** of {issue.ref}, delivered as stacked merge requests:\n\n"
                     f"{plan.outline(current=part)}\n\n")
            if mr_target != target:
                stack += (f"This merge request targets `{mr_target}`" + (f" ({prev_mr.web_url})" if prev_mr else "")
                          + f": review and merge that first; GitLab then retargets this one to `{target}`.\n\n")
            head = (f"Closes {issue.ref}" if final else f"Part of {issue.ref}") + "\n\n" + stack
        else:
            head = f"Closes {issue.ref}\n\n"
            if base:
                head += (f"**Stacked on {base.mr.ref}** ({base.mr.web_url}): {base.reason}. This merge request targets "
                         f"`{mr_target}`, so it shows only its own changes. Review and merge that one first; GitLab "
                         f"then retargets this one to `{target}`.\n\n")
        description = (
            f"{head}## Summary\n\n{result.summary or '(no summary provided)'}\n\n"
            f"## Files changed\n\n```\n{stat}\n```\n"
        )
        if reverted:
            description += ("\n> **Note:** changes to these protected paths were discarded by policy: "
                            + ", ".join(f"`{p}`" for p in dict.fromkeys(reverted)) + "\n")
        description += self._permitted_note(gw, getattr(gw, "tests_base", None))
        description += accepted + self._check_notes(checks)
        description += f"\n---\n{self._footer(result)}\n"
        me = self.forge.whoami()
        reviewers = [issue.author_id] if sub.request_review_from_issue_author and issue.author_id not in (0, me.id) else []
        title = result.mr_title or f"{issue.title} (#{issue.iid})"
        if plan and part:
            title = f"[{part}/{n}] {result.mr_title or plan.parts[part - 1].title} (#{issue.iid})"
        spec = ChangeRequestSpec(
            title=title,
            description=self._redact(description),
            source_branch=branch,
            target_branch=mr_target,
            labels=list(sub.extra_labels) + self._flag_labels(checks),
            reviewer_ids=reviewers,
            draft=sub.draft,
            remove_source_branch=sub.remove_source_branch,
            squash=sub.squash,
        )
        mr = self.forge.create_change_request(repo, push_target, spec)
        holder["mr"] = mr
        self.state.clear_handoff(issue.ref)
        if in_commits and not dry_run:
            self.splits.clear(issue.ref)
        if not final:
            self._comment(issue, f"✅ Part {part} of {n} is up for review: {mr.web_url}\n\n{result.summary[:1500]}\n\n"
                                 f"Next: part {part + 1}, {plan.parts[part].title}.\n\n{self._footer(result)}", False)
            return Outcome(MR_OPENED, issue.ref, mr_url=mr.web_url, agent=result), gw, result
        self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=False)
        what = (f"the last part ({part} of {n}) as {mr.web_url}; all {n} parts are now up for review, in order"
                if part else f"{mr.web_url} for review"
                + (f", stacked on {base.mr.web_url}, which has to be merged first" if base else ""))
        self._comment(issue, f"✅ I've opened {what}.\n\n{result.summary[:2000]}{self._check_notes(checks, brief=True)}"
                             f"\n\n{self._footer(result)}", False)
        return Outcome(MR_OPENED, issue.ref, mr_url=mr.web_url, agent=result, checks=self._check_scores(checks)), gw, result

    @staticmethod
    def _stack_context(base: Home) -> str:
        mr = base.mr
        done = "\n".join(f"- {i.ref}: {i.title}" for i in base.issues) or f"- {mr.title}"
        return (f"## This issue builds on a merge request that isn't merged yet\n"
                f"Your branch starts from `{mr.source_branch}`, the branch of {mr.ref} ({mr.title}), because "
                f"{base.reason}. It already implements:\n{done}\n\n"
                "Read that code first and extend it: don't create a second version of anything it already provides "
                "(entry point, argument parsing, helpers, dependencies), and don't change what it does beyond what "
                "this issue needs. Your own merge request goes on top of it and shows only your changes.")

    # ------------------------------------------------------------------ related issue -> existing branch
    def _extend(
        self, issue: Issue, home: Home, dry_run: bool, holder: dict[str, Any], plan: SplitPlan | None = None
    ) -> tuple[Outcome, GitWorkspace | None, AgentResult | None]:
        """Implement `issue` on the branch of an open merge request for closely related work, and add it there.
        With a split `plan`, its parts are worked one after another on that branch, a commit each; finished
        parts are kept on the issue's own branch name until the whole issue is added to the merge request."""
        cfg, L, mr = self.cfg, self.cfg.labels, home.mr
        work = branch_name_for(cfg.submission.branch_prefix, issue.iid, issue.title)
        others = ", ".join(i.ref for i in home.issues)
        src = self.forge.get_repo(mr.source_project_id or mr.project_id)

        gw = self._workspace(f"{project_dir_name(issue.project_path)}-{issue.iid}-on-{mr.iid}")
        holder["gw"] = gw
        gw.clone(src.clone_url, mr.source_branch, depth=cfg.runner.clone_depth)
        gw.adopt_branch(mr.source_branch)
        tests_base = (gw.merge_base_with(self.forge.get_repo(mr.project_id).clone_url, mr.target_branch)
                      if cfg.runner.protect_existing_tests else None)
        gw.tests_base = tests_base   # type: ignore[attr-defined]
        if plan:
            if plan.extend_mr is not None and plan.extend_mr != mr.iid:
                plan.done = []
            plan.extend_mr = mr.iid
            self._resume_parts(issue, gw, plan, src.clone_url, mr.source_branch, work)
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
        test_permission = self._grant(gw, issue)
        checks: dict[str, CheckResult | None] = {}

        inbox = self._inbox(issue)

        def run(extra: str | None, fix: bool = False) -> AgentResult:
            return self.runner.run(
                issue=issue, workspace=gw.path, branch=mr.source_branch, target_branch=mr.target_branch,
                request_kind=self.request_kind, tasking=tasking,
                transcript_path=self.state.transcript_path(issue),
                has_changes=lambda: bool(gw.changed_files()),
                previous_handoff=None if fix else self.state.load_handoff(issue.ref),
                branch_context=context + (f"\n\n{extra}" if extra else ""),
                test_permission=test_permission,
                finish_check=self._tests_check(gw, tests_base, mr.target_branch, issue),
                planning=None if fix or self._continues(extra) else cfg.planning,
                checklist=(IssueChecklist(self.forge, issue)
                           if cfg.runner.update_issue_checklist and not dry_run else None),
                plan_check=None if plan else self._plan_checker(issue, checks),
                checked_later=self._criteria_come_next(issue, None),
                inbox=inbox,
            )

        if plan:
            result, stop = self._run_parts(
                issue, gw, plan, holder, dry_run, run,
                push_part=lambda _final: gw.push_progress(src.clone_url, work, skip_ci=cfg.runner.progress_skip_ci),
                first_context=resume_context, work_branch=work, mr=mr)
            if stop:
                return stop, gw, result
        else:
            result = run(resume_context)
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
        stop = self._result_check(issue, gw, result, run, dry_run, checks, mr=mr, reverted=reverted)
        if stop:
            return stop, gw, result
        stop, accepted = self._acceptance(issue, gw, result, tasking, run, dry_run, holder, mr=mr, reverted=reverted)
        if stop:
            return stop, gw, stop.agent or result

        stat = gw.git("diff", "--stat", f"{gw.base_sha}..HEAD")
        if dry_run:
            return Outcome(DRY_RUN, issue.ref, mr_url=mr.web_url, detail=f"would add to {mr.ref}\n{stat}",
                           agent=result, checks=self._check_scores(checks)), gw, result

        # fast-forward only: never rewrite the MR's existing commits; if someone pushed meanwhile, replay on top
        gw.push(src.clone_url, force=False, rebase_on_reject=cfg.runner.rebase_on_push_rejection)
        self._pushed(issue, gw)
        self.progress.clear(gw, key=issue.ref, url=src.clone_url, branch=holder["save"][2])
        try:
            live_mr = self.forge.get_merge_request(mr.project_id, mr.iid)
        except Exception:
            live_mr = mr
        self.forge.update_mr_description(mr, self._redact(self._extended_description(
            live_mr, issue, result, stat, list(dict.fromkeys(reverted)),
            self._permitted_note(gw, tests_base) + accepted + self._check_notes(checks))))
        self.forge.comment_mr(mr, self._redact(
            f"### 🤖 Added {issue.ref}: {issue.title}\n\nThis merge request now also implements {issue.ref}, because "
            f"{home.reason}.\n\n{result.summary[:2000]}\n\n```\n{stat}\n```{self._check_notes(checks, brief=True)}"
            f"\n\n---\n{self._footer(result)}"))
        if self._flag_labels(checks):
            try:
                self.forge.update_mr_labels(mr, add=self._flag_labels(checks), remove=[])
            except Exception:
                log.exception("Could not flag %s", mr.ref)
        self.state.clear_handoff(issue.ref)
        if plan:
            self.splits.clear(issue.ref)
            try:
                if gw.remote_sha(src.clone_url, work):
                    gw.delete_remote_branch(src.clone_url, work)    # its commits are on the MR's branch now
            except Exception:
                log.warning("%s: could not delete %s", issue.ref, work, exc_info=True)
        self._labels(issue, add=[L.review], remove=[L.in_progress], dry_run=False)
        self._comment(issue, f"✅ I've added this to {mr.web_url}, together with {others}, because {home.reason}."
                             f"\n\n{result.summary[:2000]}\n\n{self._footer(result)}", False)
        return Outcome(MR_EXTENDED, issue.ref, mr_url=mr.web_url, agent=result, checks=self._check_scores(checks),
                       detail=f"added to {mr.ref} ({home.how}): {home.reason}"), gw, result

    # ------------------------------------------------------------------ checks of the work (checks.py)
    def _plan_checker(self, issue: Issue, checks: dict[str, CheckResult | None]):
        """The runner's plan_check hook: ask decisions.plan; in gate mode a low score asks for one more plan."""
        def check(plan_text: str, retried: bool) -> str | None:
            rc = run_check(self.decider, self.cfg, "plan", "the plan", PLAN_RESOLVES,
                           f"{issue_text(issue)}\n\n# The plan\n\n{plan_text}",
                           purpose="developer.plan", ref=issue.ref, retried=retried)
            checks["plan"] = rc
            if rc and rc.low:
                log.info("%s: %s", issue.ref, rc.score())
            return rc.feedback(PLAN_CLAIM, PLAN_ADVICE) if rc and rc.retry else None
        return check

    def _result_check(self, issue: Issue, gw: GitWorkspace, result: AgentResult, run: Any, dry_run: bool,
                      checks: dict[str, CheckResult | None], mr: Any = None,
                      reverted: list[str] | None = None) -> Outcome | None:
        """Ask decisions.result about the committed changes (from the issue and the diff, not the summary). In
        gate mode a low score gets one more session on the branch with the doubt as feedback, then a second look."""
        if self.cfg.acceptance.enabled and self.cfg.decisions.result.mode == "advisory" and criteria(issue.description):
            return None     # every criterion is checked by running the code; a guess from the diff adds only noise
        def ask(retried: bool) -> CheckResult | None:
            diff = gw.git("diff", "--no-color", f"{gw.base_sha}..HEAD")
            return run_check(self.decider, self.cfg, "result", "the changes", CHANGES_RESOLVE,
                             f"{issue_text(issue)}\n\n# The changes\n\n```diff\n{diff}\n```",
                             purpose="developer.result", ref=issue.ref, retried=retried)

        rc = checks["result"] = ask(False)
        if not (rc and rc.retry):
            return None
        log.info("%s: %s; one more pass", issue.ref, rc.score())
        again = run(rc.feedback(RESULT_CLAIM, RESULT_ADVICE), fix=True)
        if self._taken_over(issue, mr):
            return Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result)
        result.iterations += again.iterations
        result.usage = {k: result.usage.get(k, 0) + again.usage.get(k, 0) for k in {*result.usage, *again.usage}}
        has_dirty = bool(gw.git("status", "--porcelain").strip())
        if again.status == COMPLETED and has_dirty:
            if again.summary:
                result.summary = f"{result.summary}\n\n**After a check of the changes:** {again.summary}".strip()
            extra, stop = self._commit(issue, gw, replace(again, commit_message=again.commit_message
                                                          or f"Complete {issue.ref} after a check of the changes"), dry_run)
            if reverted is not None:
                reverted.extend(extra)
            if stop:
                return stop
        elif has_dirty:
            gw.git("reset", "-q", "--hard", "HEAD")          # an unfinished second pass isn't kept
            gw.git("clean", "-q", "-fd")
        checks["result"] = ask(True)
        return None

    def _acceptance(self, issue: Issue, gw: GitWorkspace, result: AgentResult, tasking: Any, run: Any, dry_run: bool,
                    holder: dict[str, Any], mr: Any = None,
                    reverted: list[str] | None = None) -> tuple[Outcome | None, str]:
        """Check the issue's acceptance criteria on the committed work. Unmet ones go back to the developer; after a
        fix a new session checks all of them again. Returns (outcome if the work can't be submitted, request text)."""
        cfg = self.cfg.acceptance
        if not cfg.enabled:
            return None, ""

        def count(iterations: int, usage: dict[str, int]) -> None:
            result.iterations += iterations
            result.usage = {k: result.usage.get(k, 0) + usage.get(k, 0) for k in {*result.usage, *usage}}

        def failed(status: str, detail: str, notes: str) -> tuple[Outcome | None, str]:
            if not dry_run:
                self.state.save_handoff(issue.ref, notes)          # the next attempt starts from what was missing
            return self._unfinished(issue, replace(result, status=status, detail=detail, handoff=""), dry_run, holder), ""

        for left in range(cfg.max_fix_rounds, -1, -1):
            report = self._check_criteria(issue, gw, tasking)
            if report is None:
                return None, ""                                    # the issue has no criteria
            count(report.iterations, report.usage)
            if self._taken_over(issue, mr):
                return Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result), ""
            if report.status != DONE:
                why = f"Could not check the acceptance criteria: {report.detail}"
                return failed(report.status, why, f"The work was done, but its check didn't finish. {why}")
            unmet = report.unmet
            log.info("%s: %d of %d acceptance criteria met%s", issue.ref,
                     sum(v.verdict == MET for v in report.verdicts), len(report.verdicts),
                     f"; {len(unmet)} to fix" if unmet else "")
            if self.cfg.runner.update_issue_checklist and not dry_run:
                try:
                    IssueChecklist(self.forge, issue).record({v.criterion.text: v.verdict == MET for v in report.verdicts})
                except Exception:
                    log.exception("Could not update the acceptance criteria on %s", issue.ref)
            if not unmet:
                head = gw.git("rev-parse", "--short", "HEAD")
                note = (" Those marked ❔ depend on something outside the repository, so a person has to check them."
                        if any(v.verdict == CANNOT_CHECK for v in report.verdicts) else "")
                return None, (f"\n### Acceptance criteria\n\n{CHECKED_NOTE} `{head}` in a separate session."
                              f"{note}\n\n{report.lines()}\n")
            missing = "\n".join(v.line() for v in unmet)
            if not left:
                return failed(VERIFY_FAILED, f"{len(unmet)} of {len(report.verdicts)} acceptance criteria are still not met"
                              + (f" after {cfg.max_fix_rounds} round(s) of fixes" if cfg.max_fix_rounds else "")
                              + f", so I didn't open a request:\n{missing}",
                              f"These acceptance criteria were still not met:\n{missing}")
            again = run(feedback(report), fix=True)
            count(again.iterations, again.usage)
            if self._taken_over(issue, mr):
                return Outcome(STOPPED, issue.ref, detail="human override set during the run", agent=result), ""
            if again.status != COMPLETED:
                if not dry_run:
                    self.state.save_handoff(issue.ref, f"These acceptance criteria were still not met:\n{missing}"
                                            + (f"\n\n{again.handoff}" if again.handoff else ""))
                return self._unfinished(issue, again, dry_run, holder), ""
            if again.summary:
                result.summary = f"{result.summary}\n\n**After checking the acceptance criteria:** {again.summary}".strip()
            extra, stop = self._commit(issue, gw, replace(again, commit_message=again.commit_message
                                                          or f"Meet the acceptance criteria of {issue.ref}"), dry_run)
            if reverted is not None:
                reverted.extend(extra)
            if stop:
                return stop, ""
        raise AssertionError("unreachable")

    @staticmethod
    def _continues(context: str | None) -> bool:
        """Saved work was put back: what is left to do shows in it, and planning all of it again cost minutes on every attempt."""
        return bool(context and RESTORED_WORK in context)

    def _criteria_come_next(self, issue: Issue, part: int | None) -> bool:
        """Is this work checked against the issue's criteria before anybody gets to see it? A part with its own merge request isn't."""
        return bool(part is None and self.cfg.acceptance.enabled and criteria(issue.description))

    def _check_criteria(self, issue: Issue, gw: GitWorkspace, tasking: Any) -> Report | None:
        return check_issue(self.forge, self.state, self.runner, self.cfg.acceptance, issue=issue, gw=gw, tasking=tasking)

    def _check_scores(self, checks: dict[str, CheckResult | None]) -> dict[str, str]:
        return {k: v.score() for k, v in checks.items() if v}

    def _flag_labels(self, checks: dict[str, CheckResult | None]) -> list[str]:
        label = self.cfg.decisions.flag_label
        return [label] if label and any(v and v.flagged for v in checks.values()) else []

    @staticmethod
    def _check_notes(checks: dict[str, CheckResult | None], brief: bool = False) -> str:
        """Plain notes for people: a paragraph per check that scored low, small print for the rest."""
        claims = {"plan": PLAN_CLAIM, "result": RESULT_CLAIM}
        heads = {"plan": "Plan check", "result": "Check of the changes"}
        out, small = [], []
        for name in ("plan", "result"):
            rc = checks.get(name)
            if not rc or not rc.public:
                continue
            if rc.low:
                head = heads[name] + ("" if rc.flagged else " (advisory)")
                out.append(f"> ⚠️ **{head}:** {rc.doubt(claims[name])}. It gives a number, not reasons; a reviewer "
                           "may want to compare the changes with the issue closely.")
            elif not brief:
                small.append(rc.score())
        text = "".join(f"\n\n{x}" for x in out)
        if small:
            text += "\n\n<sub>" + " · ".join(small) + "</sub>"
        return text + ("\n" if text and not brief else "")

    def _resume_parts(self, issue: Issue, gw: GitWorkspace, plan: SplitPlan, url: str, mr_branch: str,
                      work: str) -> None:
        """A grouped, split issue: put the parts an earlier attempt finished (kept on `work`) back on top of the
        merge request's branch, replaying them if that branch moved; otherwise start the parts again."""
        tip = None
        if plan.done and self.cfg.runner.resume_from_remote:
            try:
                tip = gw.remote_sha(url, work) and gw.fetch_ref(url, work, "refs/agent/parts")
            except GitError:
                log.warning("%s: could not read %s", issue.ref, work, exc_info=True)
        if not tip:
            plan.done = []
            return
        base = gw.base_sha
        try:
            gw.git("checkout", "-q", "-B", mr_branch, tip)
            if subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=gw.path,
                              capture_output=True).returncode != 0:
                gw.rebase_onto_remote(url, mr_branch)        # the MR moved on: replay the finished parts on it
            gw.pushed_sha = gw.git("rev-parse", "HEAD")
            log.info("%s: continuing after part(s) %s from %s", issue.ref, plan.done, work)
        except GitError:
            log.warning("%s: the finished parts on %s don't apply any more; starting them again", issue.ref, work)
            gw.git("checkout", "-q", "-B", mr_branch, base)
            plan.done = []

    def _extended_description(self, mr, issue: Issue, result: AgentResult, stat: str, reverted: list[str],
                              permitted: str = "") -> str:
        desc = mr.description or ""
        line = f"Closes {issue.ref}"
        # Find the last closing/ref link outside fenced code blocks
        last_end: int | None = None
        pos, in_fence = 0, False
        for raw_line in desc.splitlines(keepends=True):
            stripped = raw_line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
            elif not in_fence and LINKED_ISSUE_RX.search(raw_line):
                last_end = pos + len(raw_line.rstrip("\r\n"))
            pos += len(raw_line)
        if last_end is not None:
            desc = desc[:last_end] + "\n" + line + desc[last_end:]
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
