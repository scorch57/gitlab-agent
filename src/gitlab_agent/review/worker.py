"""Reviews one merge request: read-only checkout -> agent review -> comments -> approve if clean."""

from __future__ import annotations

import dataclasses
import logging
import re
import time
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..agent import DONE, TEXT_ONLY, AgentRunner, Control, Transcript, merge_tools
from ..agent.loop import TOOL_CALLING_PROBLEM
from ..agent.tools import readonly_tools
from ..config import Config
from ..decisions import Decider, choice, customized, predicate
from ..checks import REVIEW_COVERS, asks_for_nothing, run_check
from ..forge.base import Forge, MergeRequest
from ..git_ops import GitError, GitIdentity, GitWorkspace
from ..learning import LearningStore
from ..skills import attach_skills
from ..llm import ToolCall
from ..state import StateStore
from ..model_select import apply_selection
from ..spending import is_spent
from ..tasking import project_dir_name, resolve_tasking
from . import proof
from .diff import ParsedDiff, parse_diff
from .prompts import (MARKER_RX, Finding, PreviousReview, build_review_system_prompt,
                      build_review_task_message)
from .tools import SUBMIT_REVIEW, SUBMIT_REVIEW_TOOL, review_tools

log = logging.getLogger(__name__)

APPROVED = "approved"
CONCERNS = "concerns"
CLEAN = "clean"                    # no concerns, approval disabled
APPROVAL_FAILED = "approval_failed"
HELD = "held"                      # no concerns, but the approval check wasn't confident enough to approve
RETRY = "retry"                    # failed; will be retried on a later poll
STOPPED = "stopped"                # a human took over (labels.human_override) mid-review; nothing was posted
FAILED = "failed"                  # failed max_attempts times for this commit; "could not review" posted
DRY_RUN = "dry_run"

_SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2, "question": 3}
_FINDING_STATUSES = {"fixed", "not_fixed", "obsolete"}
_SUMMARY_ITEM_RX = re.compile(r"^- (?:`(?P<where>[^`]+)` \*\*\w+\*\*: )?(?P<body>.+)$")

COVERAGE_PUSHBACK = (
    "Not submitted yet: the review isn't complete.\n\n{problems}\n\nDo that, then call `submit_review` again "
    "with only what's new (new comments or concerns, and `previous_findings` statuses). What you already "
    "submitted is kept."
)
FINAL_CHECK = (
    "Before this review is posted: you've reported {n} item(s). Go through the changed files once more. Is there "
    "anything you would raise on a later review of this merge request? Raise it now: anything you leave for "
    "later costs another round of fixes. Only faults count: don't add items to confirm that something is right. Call `submit_review` again with only the additional items, or with "
    "empty lists if there's nothing more. What you already submitted is kept."
)


APPROVE_QUESTION = predicate(
    "safe_to_approve",
    "Can this merge request be approved as it is?",
    true=("the change is correct, does everything its title and description say, and has no bugs, security "
         "problems or risky changes left to fix"),
    false=("anything in it is wrong, missing, insecure or risky enough that a reviewer should ask for changes or look "
        "more closely before approving"))


def approval_input(mr: MergeRequest, diff_text: str) -> str:
    """What the approval check judges: the merge request and its diff only. It is deliberately not shown the
    review, so it stays an independent opinion (the review itself is checked by decisions.review_check)."""
    return (f"# Merge request {mr.ref}: {mr.title}\n\n{(mr.description or '')[:4000]}\n\n"
            f"# Diff\n\n```diff\n{diff_text}\n```")


REVIEW_CLAIM = "to cover the changes in this merge request"
REVIEW_ADVICE = ("Go back over the diff: make sure your review covers every changed file and every significant "
                 "change, that your summary says what the changes actually do, and that each comment points at real "
                 "code in the diff. Then call `submit_review` again with anything you add (earlier items are kept).")


def review_check_input(mr: MergeRequest, acc: dict[str, Any], opened: list[str], not_opened: list[str],
                       diff_text: str) -> str:
    """What the review check judges: the review (first, so a long diff is cut rather than the review) and the diff."""
    lines = [f"# Merge request {mr.ref}: {mr.title}", "", (mr.description or "")[:3000], "",
             "# The automated review", "", "## Summary", "", acc.get("summary") or "(no summary)"]
    if acc.get("comments"):
        lines += ["", "## Line comments"] + [f"- `{c.path}:{c.line}` ({c.severity}): {c.body}" for c in acc["comments"]]
    if acc.get("concerns"):
        lines += ["", "## General concerns"] + [f"- {x}" for x in acc["concerns"]]
    if acc.get("previous"):
        lines += ["", "## Earlier findings re-checked"] + [f"- {k}: {st}" + (f" ({n})" if n else "")
                                                           for k, (st, n) in acc["previous"].items()]
    lines += ["", "## Changed files the reviewer opened", ", ".join(f"`{p}`" for p in opened) or "(none)"]
    if not_opened:
        lines += ["", "## Changed files it didn't open", ", ".join(f"`{p}`" for p in not_opened)]
    return "\n".join(lines) + f"\n\n# Diff\n\n```diff\n{diff_text}\n```"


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
        self.decider = Decider(config, getattr(runner, "llm", None))

    # ------------------------------------------------------------------ decision checks
    def _confirm_fixed(self, mr: MergeRequest, fixed: list[tuple[Finding, tuple[str, str]]],
                       previous: PreviousReview | None, diff_text: str) -> dict[str, str]:
        """Second check on findings the review marks fixed. Returns {finding id: why it isn't confirmed}."""
        gate = self.cfg.decisions.resolved
        if not (gate.enabled and fixed and self.decider.enabled):
            return {}
        changes = (previous.interdiff if previous and previous.interdiff is not None else diff_text) or ""
        text = (f"# Merge request {mr.ref}: {mr.title}\n\n# Changes since the earlier review\n\n```diff\n"
                f"{changes}\n```")
        questions = []
        for i, (f, _st) in enumerate(fixed):
            replies = " | ".join(r[:400] for r in f.replies[-3:]) or "(none)"
            questions.append(choice(
                f"finding_{i}",
                f"An earlier review raised this{f' at {f.where}' if f.where else ''}: «{f.body[:1500]}». Replies "
                f"since: {replies}. Do the changes in the input fix it?",
                [("fixed", "the problem is gone"), ("partly", "some of it is still there"),
                 ("not_fixed", "the problem is still there")]))
        result = self.decider.ask(text, questions, purpose="review.resolved", ref=mr.ref)
        if result is None:
            return {}
        doubts = {}
        for i, (f, _st) in enumerate(fixed):
            a = result.get(f"finding_{i}")
            if a is None:
                continue              # no answer: keep the review's own verdict
            p_fixed = a.p("fixed") or 0.0
            if a.choice != "fixed" or p_fixed < gate.threshold:
                doubts[f.id] = (f"The review judged this fixed, but the fix check rates it {p_fixed:.0%} likely "
                                f"fixed (needs {gate.threshold:.0%}; {result.note()}), so I'm leaving it open for "
                                "a human to confirm.")
        return doubts

    def _asks_for_nothing(self, mr: MergeRequest, points: list[str]) -> set[int]:
        """Indexes of the points that only note something normal or acceptable. A point is left out only on a clear answer:
        dropping a real problem would be worse than keeping a pointless remark, as a review without points approves."""
        gate = self.cfg.decisions.needs_change
        return asks_for_nothing(self.decider, gate, mr, points, "review.needs_change")

    def _repeats(self, mr: MergeRequest, points: list[str], earlier: list[str]) -> set[int]:
        """Indexes of the points that say the same as an earlier one of them or as one of `earlier`, also in other words."""
        out: set[int] = set()
        unsure: list[tuple[int, int, str]] = []         # (point, earlier point or -1, the other text)
        gate = self.cfg.decisions.same_point
        can_ask = gate.enabled and self.decider.enabled
        for i, p in enumerate(points):
            others = [(-1, e) for e in earlier] + [(j, points[j]) for j in range(i)]
            if any(self._same_concern(p, o, exact=can_ask or j >= 0) for j, o in others if j not in out):
                out.add(i)
            else:
                unsure += [(i, j, o) for j, o in others if j not in out]
        unsure = unsure[:60]
        if not (can_ask and unsure):
            return out
        result = self.decider.ask(f"# Merge request {mr.ref}: {mr.title}", [predicate(
            f"pair_{n}",
            f"Two points from code reviews of this merge request. First: «{o[:1000]}» Second: «{points[i][:1000]}» Do both "
            "report the very same problem, so that the second one adds nothing?",
            true="they are about the same code and the same problem, even if the wording, the detail or the suggested fix differs",
            false="they name different functions, commands, files, values or cases, such as `load` and `save`, or a user name and a "
                  "password, even if the wording is almost identical; or they report different problems in the same code")
            for n, (i, _j, o) in enumerate(unsure)], purpose="review.same_point", ref=mr.ref)
        for n, (i, j, _o) in enumerate(unsure):
            a = result.get(f"pair_{n}") if result else None
            if i not in out and j not in out and a is not None and a.probability is not None and not a.unusable \
                    and a.probability >= gate.threshold:
                out.add(i)
        return out

    def _approval_check(self, mr: MergeRequest, review: dict[str, Any], diff_text: str) -> tuple[bool, str, str, str]:
        """Second check before approving a clean review.

        Returns (approve?, technical note, plain reason when held, plain note when advisory and doubtful)."""
        gate = self.cfg.decisions.approve
        if not gate.enabled or not self.cfg.decisions.enabled:
            return True, "", "", ""
        advisory = gate.mode == "advisory"
        result = self.decider.ask(approval_input(mr, diff_text),
                                  [customized(APPROVE_QUESTION, gate)],
                                  purpose="review.approve", ref=mr.ref)
        a = result.get("safe_to_approve") if result else None
        if a is None or a.probability is None:
            why = result.why("safe_to_approve") if result else "nothing could answer it"
            note = f"the approval check couldn't give a usable answer ({why})"
            if advisory:
                return True, note, "", "it couldn't give a usable answer this time"
            if gate.when_unavailable == "hold":
                return False, note + ", so I'm not approving automatically", "it couldn't give a usable answer this time", ""
            return True, "", "", ""
        if a.probability < gate.threshold:
            note = (f"the approval check rates it {a.probability:.0%} safe to approve as is (needs "
                    f"{gate.threshold:.0%}; {result.note()})")
            if advisory:
                return True, note + ", advisory only", "", (
                    f"it rated the change {a.probability:.0%} likely to be safe to approve as it is, below the "
                    f"{gate.threshold:.0%} it would need if it were enforced")
            return False, note, (
                f"it rated the change {a.probability:.0%} likely to be safe to approve as it is, and automatic "
                f"approval needs {gate.threshold:.0%}"), ""
        return True, f"approval check: {a.probability:.0%} ({result.note()})", "", ""

    # ------------------------------------------------------------------ helpers
    def _approved_already(self, mr: MergeRequest) -> bool:
        try:
            return self.forge.whoami().id in self.forge.mr_approved_by(mr)
        except Exception:
            log.warning("Could not check who approved %s", mr.ref, exc_info=True)
            return False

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
        all_labels = [l for l in (L.approved, L.concerns, L.held) if l]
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
        if is_spent(detail):                 # reviewed once there is budget again; not a failed attempt
            return ReviewOutcome(RETRY, mr.ref, mr.sha, detail=detail)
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
        if not refs or not refs.get("base_sha") or not refs.get("start_sha") or refs.get("head_sha") != mr.sha:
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
        diff_text = gw.git("diff", "--no-color", "--no-ext-diff", "-M", refs["base_sha"], refs["head_sha"])
        parsed = parse_diff(diff_text)

        tasking = resolve_tasking(
            cfg.agent.tasking_dir, mr, gw.path,
            cfg.tasking.repo_instruction_files if cfg.tasking.read_repo_instructions else None,
        )
        apply_selection(cfg, tasking, "reviewer.review")
        tasking.learned = LearningStore(cfg).prompt_section("reviewer", mr.project_path)
        attach_skills(cfg, tasking, "reviewer", [f.path for f in parsed.files], f"{mr.title}\n{mr.description}")
        max_comments = tasking.max_comments or rv.max_comments
        complete = rv.thoroughness == "complete"
        previous = self._previous_review(mr, me.username, gw) if rv.use_previous_reviews else None
        base = readonly_tools(rv.allow_shell, cfg.runner.denied_command_patterns) + review_tools() + [SUBMIT_REVIEW_TOOL]
        tools = merge_tools(base, tasking, {SUBMIT_REVIEW})
        viewed: set[str] = set()
        if parsed.total_chars <= rv.max_inline_diff_chars:
            viewed.update(f.path for f in parsed.files)       # the whole diff is in the task message
        tools = self._track_views(tools, parsed, viewed)
        ctx = self.runner.make_context(gw.path, mr, tasking)
        ctx.state["diff"] = parsed

        def unviewed() -> list[str]:
            return [f.path for f in parsed.files
                    if f.status != "deleted" and f.path not in viewed
                    and not any(fnmatch(f.path, pat) or fnmatch(Path(f.path).name, pat) for pat in rv.coverage_ignore)]

        # Submissions accumulate: after a push-back the model sends only what's new.
        acc: dict[str, Any] = {"summary": "", "comments": [], "concerns": [], "previous": {}, "calls": 0}
        keys: set[tuple[str, ...]] = set()
        checks = {"coverage_left": 2 if (complete and rv.require_full_coverage) else 0,
                  "final_done": not (complete and rv.final_check), "review_retried": False, "lines_asked": False}
        submitted: dict[str, Any] = {}
        taken_out: list[ReviewComment] = []

        def outside() -> str | None:
            """Comments on lines their file doesn't have: asked about once, then kept without the line number."""
            wrong = []
            for c in list(acc["comments"]):
                n = gw.line_count(c.path) if c.path and c.line > 0 else None
                if n is None or c.line <= n:
                    continue
                if checks["lines_asked"]:
                    c.line = 0
                else:
                    wrong.append(f"`{c.path}:{c.line}` (the file has {n} lines): {c.body[:200]}")
                    taken_out.append(c)
                    acc["comments"].remove(c)
                    keys.discard(("c", c.path, str(c.line), " ".join(c.body.lower().split())))
            if not wrong:
                return None
            checks["lines_asked"] = True
            transcript.write("steer", {"kind": "review_lines", "problems": wrong})
            return ("Not submitted yet: these comments name lines that don't exist, so they were taken out:\n"
                    + "\n".join(f"- {w}" for w in wrong) + "\n\nOpen the file and look. Call `submit_review` again with each "
                    "one that is still true and its real line number; leave out the others. The rest of your review is kept.")

        def absorb(args: dict[str, Any]) -> None:
            acc["calls"] += 1
            if str(args.get("summary") or "").strip():
                acc["summary"] = str(args["summary"]).strip()
            for c in args.get("comments") or []:
                if not isinstance(c, dict) or not str(c.get("body", "")).strip():
                    continue
                try:
                    line = int(c.get("line"))
                except (TypeError, ValueError):
                    line = 0
                sev = str(c.get("severity") or "minor").lower()
                item = ReviewComment(str(c.get("path", "")), line, str(c["body"]).strip(),
                                     sev if sev in _SEVERITY_ORDER else "minor")
                key = ("c", item.path, str(item.line), " ".join(item.body.lower().split()))
                if key not in keys:
                    keys.add(key)
                    acc["comments"].append(item)
            raw_gc = args.get("general_concerns")
            gc_items = [raw_gc] if isinstance(raw_gc, str) else list(raw_gc or [])
            for x in gc_items:
                text = str(x).strip()
                key = ("g", " ".join(text.lower().split()))
                if text and key not in keys:
                    keys.add(key)
                    acc["concerns"].append(text)
            for pf in args.get("previous_findings") or []:
                if isinstance(pf, dict) and pf.get("id"):
                    status = str(pf.get("status") or "").lower()
                    acc["previous"][str(pf["id"]).strip("` ")] = (
                        status if status in _FINDING_STATUSES else "not_fixed", str(pf.get("note") or "").strip())

        def finalize() -> None:
            submitted.update(summary=acc["summary"], comments=acc["comments"], concerns=acc["concerns"],
                             previous=acc["previous"], not_reviewed=unviewed() if complete else [])

        def on_submit(call: ToolCall) -> Control:
            absorb(call.arguments)
            if wrong := outside():
                return Control(wrong, False)
            if checks["coverage_left"] > 0:
                problems = []
                missing = unviewed()
                if missing:
                    problems.append("You haven't looked at these changed files yet: "
                                    + ", ".join(f"`{p}`" for p in missing)
                                    + ". Read each one's diff with `get_mr_diff` (and the code around it).")
                unreported = [f.id for f in (previous.findings if previous else []) if f.id not in acc["previous"]]
                if unreported:
                    problems.append("You haven't reported on these earlier findings: "
                                    + ", ".join(f"`{i}`" for i in unreported)
                                    + ". Check each against the current code and give its status in `previous_findings`.")
                if problems:
                    checks["coverage_left"] -= 1
                    transcript.write("steer", {"kind": "review_coverage", "problems": problems})
                    return Control(COVERAGE_PUSHBACK.format(problems="\n".join(f"- {p}" for p in problems)), False)
            if not checks["final_done"]:
                checks["final_done"] = True
                transcript.write("steer", {"kind": "review_final_check"})
                return Control(FINAL_CHECK.format(n=len(acc["comments"]) + len(acc["concerns"])), False)
            opened = [f.path for f in parsed.files if f.path in viewed]
            rc = run_check(self.decider, cfg, "review_check", "the review", REVIEW_COVERS,
                           review_check_input(mr, acc, opened, [p for p in unviewed()], diff_text),
                           purpose="review.review_check", ref=mr.ref, retried=checks["review_retried"])
            if rc and rc.retry:
                checks["review_retried"] = True
                transcript.write("steer", {"kind": "review_check", "score": rc.score()})
                return Control(rc.feedback(REVIEW_CLAIM, REVIEW_ADVICE), False)
            submitted["review_check"] = rc
            finalize()
            return Control("Review submitted.", True)

        transcript = Transcript(self.state.transcript_path(mr))
        transcript.write("start", {"role": "reviewer", "item": mr.ref, "sha": mr.sha, "tools": list(tools),
                                   "tasking": tasking.describe()})
        loop = self.runner.run_loop(
            messages=[
                {"role": "system", "content": build_review_system_prompt(
                    agent_name=cfg.agent.name, mr=mr, max_comments=max_comments, tasking=tasking,
                    thoroughness=rv.thoroughness)},
                {"role": "user", "content": build_review_task_message(
                    mr, parsed, rv.max_inline_diff_chars, me.username, previous=previous,
                    max_interdiff_chars=rv.max_interdiff_chars, cfg=cfg)},
            ],
            tools=tools, controls={SUBMIT_REVIEW: on_submit}, ctx=ctx, transcript=transcript,
            max_iterations=tasking.max_iterations or rv.max_iterations,
            model=tasking.model, temperature=tasking.temperature,
            metadata={"agent": cfg.agent.name, "role": "reviewer", "instance": cfg.agent.instance_id,
                      "merge_request": mr.ref, "tags": [cfg.agent.name, "review", mr.project_path]},
            user=f"{cfg.agent.name}:{mr.ref}",
            nudge="Continue reviewing with the tools, then call `submit_review`.",
        )
        try:
            taken_over = cfg.labels.human_override in self.forge.current_labels(mr.project_id, mr.iid)
        except Exception:
            log.warning("Could not re-check labels on %s", mr.ref, exc_info=True)
            taken_over = False
        if taken_over:
            log.info("%s: a human took over during the review; not posting it", mr.ref)
            return ReviewOutcome(STOPPED, mr.ref, mr.sha, detail="human override set during the review")
        # Never approve on anything other than an explicit, completed submit_review. If the run ended during the
        # coverage/final checks after items were submitted, post those items (they never lead to an approval).
        if loop.status != DONE or "summary" not in submitted:      # it never answered about these: keep them, without the line
            acc["comments"] += [dataclasses.replace(c, line=0) for c in taken_out]
        if (loop.status != DONE or "summary" not in submitted) and acc["calls"] and (acc["comments"] or acc["concerns"]):
            finalize()
            submitted["interrupted"] = loop.detail or loop.status
        if loop.status != DONE and not submitted.get("interrupted") or "summary" not in submitted:
            if loop.status == TEXT_ONLY and loop.text_tool_call_failures:
                raise ReviewIncomplete(TOOL_CALLING_PROBLEM)
            raise ReviewIncomplete(loop.detail or f"model stopped without calling submit_review ({loop.status})")

        iterations, usage = self._check_claims(mr, parsed, submitted, gw.path, tasking, transcript)
        loop.iterations += iterations
        for k, v in usage.items():
            loop.usage[k] = loop.usage.get(k, 0) + v
        outcome = self._publish(mr, parsed, submitted, max_comments, loop.iterations, loop.usage, dry_run,
                                model_text=loop.model_text, previous=previous, diff_text=diff_text)
        transcript.write("result", {"status": outcome.status, "review": outcome.review})
        return outcome

    def _check_claims(self, mr: MergeRequest, parsed: ParsedDiff, review: dict[str, Any], workspace: Path, tasking: Any,
                      transcript: Transcript) -> tuple[int, dict[str, int]]:
        """Take out the new points that claim a bug which a second session can't show (see proof.py)."""
        comments, concerns = review["comments"], review["concerns"]
        claims = [(f"{c.path}:{c.line}" if c.line > 0 else c.path, c.body) for c in comments] + [("", c) for c in concerns]
        if not claims or not self.cfg.review.check_claims:
            return 0, {}
        transcript.write("claim_check", {"claims": claims})
        verdicts, iterations, usage = proof.check_claims(self.runner, self.cfg, mr, workspace, tasking, claims,
                                                         [f.path for f in parsed.files], transcript)
        review["unproven"] = []
        for (where, body), v, point in zip(claims, verdicts, [*comments, *concerns]):
            if v.verdict == proof.SHOWN and isinstance(point, ReviewComment) and v.case:
                point.body += f"\n\n**Case:** {v.case}"
            elif v.verdict in (proof.UNPROVEN, proof.MISTAKEN):      # the check can be wrong as well, so a person sees them
                review["unproven"].append((where, body, v.reason))
            if v.verdict in (proof.UNPROVEN, proof.MISTAKEN):
                log.info("%s: not posted as a problem (%s): %s | %s", mr.ref, v.verdict, " ".join(body.split())[:160],
                         " ".join(v.reason.split())[:200])
        keep = {id(p) for p, v in zip([*comments, *concerns], verdicts) if v.verdict not in (proof.UNPROVEN, proof.MISTAKEN)}
        taken_out = len(claims) - len(keep)
        review["comments"] = [c for c in comments if id(c) in keep]
        review["concerns"] = [c for c in concerns if id(c) in keep]
        if taken_out:            # the summary was written with those points in mind
            review["summary"] = (f"{review['summary']}\n\n_A second check followed the review's claims through the code and didn't "
                                 f"confirm {taken_out} of them, so what is said about them above may be wrong._")
        return iterations, usage

    @staticmethod
    def _track_views(tools: dict[str, Any], parsed: ParsedDiff, viewed: set[str]) -> dict[str, Any]:
        """Record which changed files the reviewer actually looked at (for review.require_full_coverage)."""
        def wrap(tool: Any, record: Any) -> Any:
            original = tool.handler

            def handler(ctx: Any, **kwargs: Any) -> Any:
                out = original(ctx, **kwargs)
                record(kwargs, str(out))
                return out
            return dataclasses.replace(tool, handler=handler)

        def on_diff(kwargs: dict[str, Any], out: str) -> None:
            path = str(kwargs.get("path") or "").removeprefix("./")
            if path:
                f = parsed.file(path)
                if f:
                    viewed.add(f.path)
            else:   # whole diff: count the files whose diff made it into the (possibly truncated) output
                viewed.update(f.path for f in parsed.files if f.text[:300] and f.text[:300] in out)

        def on_read(kwargs: dict[str, Any], out: str) -> None:
            f = parsed.file(str(kwargs.get("path") or "").removeprefix("./"))
            if f:
                viewed.add(f.path)

        tools = dict(tools)
        if "get_mr_diff" in tools:
            tools["get_mr_diff"] = wrap(tools["get_mr_diff"], on_diff)
        if "read_file" in tools:
            tools["read_file"] = wrap(tools["read_file"], on_read)
        return tools

    @staticmethod
    def _same_concern(a: str, b: str, exact: bool = False) -> bool:
        """Whether two concerns share most of their words, or with `exact` all of them. Sharing most is a weak sign: "no test
        for `map`" and "no test for `period`" do too."""
        x, y = ({w for w in re.findall(r"[a-z0-9_]{3,}", re.sub(r"\s*\((?:Missed earlier|Checked)\b.*\)\s*$", "", t).lower())}
                for t in (a, b))
        if exact:
            return bool(x) and x == y
        return bool(x and y) and min(len(x), len(y)) >= 6 and len(x & y) / min(len(x), len(y)) >= 0.7

    @staticmethod
    def _bullet(text: str) -> str:
        """Render a possibly-multiline item inside a Markdown bullet without bare blank lines."""
        lines = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
        return "\n  ".join(lines)

    def _previous_review(self, mr: MergeRequest, me: str, gw: GitWorkspace) -> PreviousReview | None:
        """The reviewer's last review of an earlier commit of this MR: its open findings and the changes since."""
        prev_sha, prev_note = None, None
        for n in mr.notes:
            m = MARKER_RX.search(n.body) if n.author_username == me else None
            if m and m.group(1) != mr.sha and m.group(2) != "error":
                prev_sha, prev_note = m.group(1), n
        if not prev_sha:
            return None
        findings: list[Finding] = []
        try:
            discussions = self.forge.list_mr_discussions(mr)
        except Exception:
            log.warning("Could not load discussions of %s", mr.ref, exc_info=True)
            discussions = []
        for d in discussions:
            if d.individual_note or not d.notes:
                continue
            first = d.notes[0]
            if first.author_username != me or "automated review of `" not in first.body:
                continue
            settled = any(n.author_username == me and n.body.startswith(("✅ Fixed", "No longer applies"))
                          for n in d.notes[1:])
            last = d.last_note
            last_settled = bool(last and last.author_username == me
                                and last.body.startswith(("✅ Fixed", "No longer applies")))
            if (settled and not d.unresolved) or last_settled:
                continue
            pos = first.position or {}
            where = f"{pos.get('new_path')}:{pos.get('new_line')}" if pos.get("new_path") else ""
            body = re.sub(r"\s*<sub>.*?</sub>\s*$", "", first.body, flags=re.S).strip()
            replies = [f"@{n.author_username}: {n.body.strip()}" for n in d.notes[1:]
                       if n.author_username != me and not n.system]
            findings.append(Finding(d.id, where, body, open=d.unresolved, replies=replies))
        # Items that were only in the summary note (general concerns, line comments that couldn't go inline).
        section, n_items = None, 0
        for line in (prev_note.body if prev_note else "").splitlines():
            if line.startswith("**General concerns") or line.startswith("**Line comments"):
                section = line
                continue
            if section and line.startswith("- "):
                m = _SUMMARY_ITEM_RX.match(line)
                if m:
                    body = re.sub(r"\s*<sub>.*?</sub>\s*$", "", m.group("body").strip())
                    plain = re.sub(r"^(?:(?:Still open|Not re-checked) from the previous review: )+", "", body)
                    if plain != body:           # older reviews added a "(note)" each time a point was carried over
                        plain = re.sub(r"(?<=[.!?`])(?:\s*\((?:[^()]|\([^()]*\))*\))+$", "", plain)
                    body = plain
                    if any(not f.thread and f.where == (m.group("where") or "") and self._same_concern(f.body, body, exact=True)
                           for f in findings):
                        continue
                    n_items += 1
                    findings.append(Finding(f"s{n_items}", m.group("where") or "", body, thread=False))
            elif section and line.startswith("  ") and line.strip() and findings and not findings[-1].thread:
                extra = re.sub(r"\s*<sub>.*?</sub>\s*$", "", line.strip())
                if extra:
                    findings[-1].body += "\n" + extra
            elif section and not line.strip():
                section = None
        interdiff, changed = None, []
        try:
            gw.git("cat-file", "-e", f"{prev_sha}^{{commit}}")
            changed = [l for l in gw.git("diff", "--name-only", prev_sha, "HEAD").splitlines() if l]
            interdiff = gw.git("diff", "--no-color", "--no-ext-diff", prev_sha, "HEAD")
        except GitError:
            log.info("%s: previously reviewed commit %s isn't available; no interdiff", mr.ref, prev_sha[:8])
        return PreviousReview(prev_sha, findings, interdiff, changed)

    def _publish(self, mr: MergeRequest, parsed: ParsedDiff, review: dict[str, Any], max_comments: int,
                 iterations: int, usage: dict[str, int], dry_run: bool, model_text: str = "",
                 previous: PreviousReview | None = None, diff_text: str = "") -> ReviewOutcome:
        rv = self.cfg.review
        complete = rv.thoroughness == "complete"
        comments: list[ReviewComment] = sorted(review["comments"], key=lambda c: _SEVERITY_ORDER[c.severity])
        concerns: list[str] = list(review["concerns"])
        statuses: dict[str, tuple[str, str]] = review.get("previous") or {}
        findings = list(previous.findings) if previous else []
        # Points that ask for no change aren't posted or carried over. Never decided for serious comments and open threads.
        asked: list[tuple[Any, str]] = [(c, c.body) for c in comments if _SEVERITY_ORDER[c.severity] > _SEVERITY_ORDER["major"]]
        asked += [(c, c) for c in concerns]
        asked += [(f, f.body) for f in findings if not f.thread and statuses.get(f.id, ("",))[0] not in ("fixed", "obsolete")]
        nothing = [asked[i] for i in sorted(self._asks_for_nothing(mr, [text for _x, text in asked]))]
        if nothing:
            gone = {id(x) for x, _text in nothing}
            comments = [c for c in comments if id(c) not in gone]
            concerns = [c for c in concerns if id(c) not in gone]
            findings = [f for f in findings if id(f) not in gone]
            log.info("%s: left out %d point(s) that ask for no change: %s", mr.ref, len(nothing),
                     " | ".join(" ".join(text.split())[:160] for _x, text in nothing))
        overflow: list[ReviewComment] = []
        omitted = 0
        if len(comments) > max_comments:
            if complete:
                comments, overflow = comments[:max_comments], comments[max_comments:]   # listed, never dropped
            else:
                omitted = len(comments) - max_comments
                comments = comments[:max_comments]

        # Earlier findings: what the reviewer reported for each, and what it didn't get to.
        settled, still_open, unchecked = [], [], []
        for f in findings:
            st = statuses.get(f.id)
            if st is None:
                unchecked.append(f)
            elif st[0] in ("fixed", "obsolete"):
                settled.append((f, st))
            else:
                still_open.append((f, st))
        # A second check on threads the review calls fixed, before they're resolved.
        doubts = self._confirm_fixed(mr, [x for x in settled if x[1][0] == "fixed" and x[0].thread], previous,
                                     diff_text)
        if doubts:
            still_open += [(f, ("not_confirmed", doubts[f.id])) for f, _st in settled if f.id in doubts]
            settled = [x for x in settled if x[0].id not in doubts]
        # Everything that will be listed is compared: threads and new line comments stay, then carried-over items, then new
        # concerns. A point that repeats an earlier one of these is left out.
        threads = [f.body for f, _st in still_open if f.thread] + [f.body for f in unchecked if f.thread]
        minor = [c for c in comments if _SEVERITY_ORDER[c.severity] > _SEVERITY_ORDER["major"]]
        if threads and minor:
            twice = self._repeats(mr, [c.body for c in minor], threads)
            dropped = {id(minor[i]) for i in twice}
            if twice:
                log.info("%s: left out %d line comment(s) that repeat an open thread", mr.ref, len(twice))
            comments = [c for c in comments if id(c) not in dropped]
        carried = [f for f, _st in still_open if not f.thread] + [f for f in unchecked if not f.thread]
        n_carried = len(carried)
        found = self._repeats(mr, [f.body for f in carried] + concerns, threads + [c.body for c in comments + overflow])
        if gone_items := {id(carried[i]) for i in found if i < n_carried}:
            log.info("%s: left out %d carried-over point(s) listed twice", mr.ref, len(gone_items))
            still_open = [x for x in still_open if id(x[0]) not in gone_items]
            unchecked = [f for f in unchecked if id(f) not in gone_items]
        again = {i - n_carried for i in found if i >= n_carried}
        if again:
            log.info("%s: left out %d repeated point(s): %s", mr.ref, len(again),
                     " | ".join(" ".join(concerns[i].split())[:160] for i in sorted(again)))
            concerns = [c for i, c in enumerate(concerns) if i not in again]
        for f, (_st, note) in still_open:          # summary-only items carry forward as concerns
            if not f.thread:
                where = f"`{f.where}` **minor**: " if f.where else ""
                concerns.append(f"{where}Still open from the previous review: {f.body}"
                                + (f" <sub>Now: {' '.join(re.sub(r'</?sub>', '', note).split())}</sub>" if note else ""))
        for f in unchecked:
            if not f.thread:
                where = f"`{f.where}` **minor**: " if f.where else ""
                concerns.append(f"{where}Not re-checked from the previous review: {f.body}")
        open_threads = [x for x in still_open if x[0].thread]
        unchecked_threads = [f for f in unchecked if f.thread]
        not_reviewed: list[str] = review.get("not_reviewed") or []
        interrupted = review.get("interrupted")

        has_concerns = bool(comments or overflow or concerns or open_threads or unchecked_threads or not_reviewed
                            or interrupted)
        approve = not has_concerns and rv.approve_when_clean
        check_note = held_reason = advisory_note = ""
        held = False
        rc = review.get("review_check")
        review_flagged = bool(rc and rc.flagged)
        unproven: list[tuple[str, str, str]] = review.get("unproven") or []
        if approve and unproven:
            approve, held = False, True            # a doubt nobody could settle: a person decides, not the developer
        elif approve and review_flagged:
            approve, held = False, True            # the review itself is in doubt: no approval on its word
        elif approve:
            approve, check_note, held_reason, advisory_note = self._approval_check(mr, review, diff_text)
            held = not approve

        placed, unplaced = [], []
        for c in comments:
            pos = parsed.position(c.path, c.line, mr.diff_refs) if rv.inline_comments else None
            (placed if pos else unplaced).append((c, pos))
        unplaced += [(c, None) for c in overflow]

        record = {"summary": review["summary"], "concerns": concerns,
                  "comments": [c.__dict__ for c in comments + overflow], "approve": approve,
                  "previous": {k: list(v) for k, v in statuses.items()}, "not_reviewed": not_reviewed,
                  "approval_check": check_note, "held": held, "advisory_doubt": bool(advisory_note),
                  "review_check": rc.score() if rc else "", "review_flagged": review_flagged,
                  "unproven": [list(u) for u in unproven], "not_confirmed_fixed": sorted(doubts), "left_out": [text for _x, text in nothing]}
        if dry_run:
            return ReviewOutcome(DRY_RUN, mr.ref, mr.sha, review=record,
                                 detail=f"approve={approve} inline={len(placed)} other={len(unplaced)} "
                                        f"concerns={len(concerns)}")

        sha8 = mr.sha[:8]
        for f, (st, note) in settled:
            if not f.thread:
                continue
            try:
                head = "✅ Fixed" if st == "fixed" else "No longer applies"
                self.forge.reply_to_discussion(mr, f.id, self._redact(f"{head} in `{sha8}`." + (f" {note}" if note else "")))
                if rv.resolve_fixed_findings or not f.open:   # a reply can reopen a thread; set the state explicitly
                    self.forge.resolve_discussion(mr, f.id, True)
            except Exception:
                log.warning("Could not update earlier finding %s on %s", f.id, mr.ref, exc_info=True)
        for f, (st, note) in open_threads:
            try:
                head = f"🤔 Not confirmed fixed in `{sha8}`." if st == "not_confirmed" else f"⚠️ Still present in `{sha8}`."
                self.forge.reply_to_discussion(mr, f.id, self._redact(head + (f" {note}" if note else "")))
                self.forge.resolve_discussion(mr, f.id, False)   # open, even if it had been marked resolved
            except Exception:
                log.warning("Could not update earlier finding %s on %s", f.id, mr.ref, exc_info=True)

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
        withdrew = False
        handed_to: list[str] = []
        if held:
            approval = "held"
            if rv.request_reviewers_on_approve:
                try:
                    handed_to = self.forge.add_mr_reviewers(mr, rv.request_reviewers_on_approve)
                except Exception:
                    log.exception("Could not request human reviewers on %s", mr.ref)
        if approve:
            try:
                # An approval that still stands can't be given again: GitLab refuses that as unauthorized.
                if not self._approved_already(mr):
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
        elif (has_concerns or held) and rv.unapprove_on_concerns:
            try:
                if self.forge.whoami().id in self.forge.mr_approved_by(mr):
                    self.forge.unapprove_mr(mr)
                    withdrew = True
                    if not held:
                        approval = "withdrawn"
            except Exception:
                log.exception("Could not check or withdraw approval on %s", mr.ref)

        n_items = (len(comments) + len(overflow) + len(concerns) + len(open_threads) + len(unchecked_threads)
                   + (1 if not_reviewed else 0))
        if has_concerns:
            title, verdict, status = (f"⚠️ {n_items} item{'s' if n_items != 1 else ''} to look at", "concerns", CONCERNS)
        elif approval == "approved":
            title, verdict, status = "✅ no concerns, approved", "approved", APPROVED
        elif approval == "held":
            title, verdict, status = "✅ no concerns, needs a human to approve", "clean", HELD
        elif approval.startswith("failed"):
            title, verdict, status = "✅ no concerns (approval failed)", "clean", APPROVAL_FAILED
        else:
            title, verdict, status = "✅ no concerns", "clean", CLEAN

        parts = [f"### 🤖 Automated review: {title}", "", review["summary"] or "(no summary)"]
        if concerns:
            parts += ["", "**General concerns**", *[f"- {self._bullet(x)}" for x in concerns]]
        if unplaced:
            parts += ["", "**Line comments**" + (" (others are posted inline)" if posted else ""),
                      *[f"- `{c.path}{f':{c.line}' if c.line > 0 else ''}` **{c.severity}**: {self._bullet(c.body)}"
                        for c, _ in unplaced]]
        elif posted:
            parts += ["", f"I left {posted} inline comment{'s' if posted != 1 else ''} on the diff."]
        if findings:
            n_fixed = sum(1 for _, (st, _n) in settled if st == "fixed")
            line = f"**Earlier findings:** {n_fixed} fixed"
            if len(settled) > n_fixed:
                line += f", {len(settled) - n_fixed} no longer apply"
            line += f", {len(still_open)} still open" + (f", {len(unchecked)} not re-checked" if unchecked else "") + "."
            parts += ["", line]
            parts += [f"- {'🤔 not confirmed fixed' if st == 'not_confirmed' else '⚠️ still open'}"
                      f"{f' `{f.where}`' if f.where else ''}: {f.body[:200]}" for f, (st, _n) in open_threads]
            parts += [f"- ❔ not re-checked{f' `{f.where}`' if f.where else ''}: {f.body[:200]}" for f in unchecked_threads]
        if not_reviewed:
            parts += ["", "**Not reviewed:** I didn't get to " + ", ".join(f"`{p}`" for p in not_reviewed)
                      + ", so I'm not approving this commit."]
        if interrupted:
            parts += ["", f"_The review ended early ({self._redact(str(interrupted))[:200]}); these are the items "
                          "found so far._"]
        if omitted:
            parts += ["", f"_{omitted} lower-priority comment(s) omitted to keep this review focused._"]
        if withdrew:
            parts += ["", ("I withdrew my earlier approval because this commit raises the concerns above."
                           if has_concerns else "I withdrew my earlier approval because this commit is held for human review.")]
        if approval.startswith("failed"):
            parts += ["", f"I found no concerns but couldn't approve: `{approval[8:]}`"]
        if rc and rc.low and rc.public:
            what_now = ("so it isn't approved; a human should review this merge request" if review_flagged and not
                        has_concerns else "so a human should check that it didn't miss anything" if review_flagged
                        else "so a human may want to check that it didn't miss anything")
            parts += ["", f"**{'Review check' if review_flagged else 'Review check (advisory)'}:** besides the "
                      f"review itself, {rc.doubt(REVIEW_CLAIM)}, {what_now}. That check gives a number, not reasons.",
                      "", f"<sub>{rc.score()}</sub>"]
        if unproven:
            parts += ["", "**Not confirmed:** the review suspected these, but a second check didn't see the code go wrong. That "
                      "check can be mistaken too, so they are listed here for a person and are no requests for a change:",
                      *[f"- {f'`{where}`: ' if where else ''}{' '.join(body.split())}" + (f" <sub>Check: {' '.join(why.split())[:400]}</sub>" if why else "")
                        for where, body, why in unproven]]
        if held and unproven:
            parts += ["", "**What to do:** someone who can approve decides whether any of them matters, and approves or comments. "
                      "Nothing is needed from the author."]
        elif held and review_flagged:
            parts += ["", "**What to do:** someone who can approve reviews the change and approves it, or comments "
                      "on anything they find. Nothing is needed from the author. A new commit gets a fresh "
                      "automated review."]
        elif held:
            parts += ["", "**Why it isn't approved:** the review found nothing for the author to change. Before "
                      "approving by itself, the reviewer asks a second model whether the change is safe to approve "
                      f"as it is, and {held_reason}. That check gives a number, not reasons, so no problems are "
                      "behind it beyond what's listed here.",
                      "", "**What to do:** someone who can approve looks over the change and approves it, or comments "
                      "on anything they find. Nothing is needed from the author. A new commit gets a fresh "
                      "automated review.",
                      "", f"<sub>{check_note}</sub>"]
        elif approval == "approved" and not self.cfg.decisions.post_advisory_scores \
                and self.cfg.decisions.approve.mode == "advisory":
            if check_note:
                log.info("%s: %s", mr.ref, check_note)
        elif approval == "approved" and advisory_note:
            parts += ["", "**Second opinion (advisory):** besides the review, a second model is asked whether the "
                      f"change is safe to approve as it is, and {advisory_note}. It gives a number, not reasons, and "
                      "doesn't block approval here; a human may want a closer look.",
                      "", f"<sub>{check_note}</sub>"]
        elif approval == "approved" and check_note:
            parts += ["", f"<sub>{check_note}</sub>"]
        if rc and not rc.low and rc.public:
            parts += ["", f"<sub>{rc.score()}</sub>"]
        if approval in ("approved", "held") and rv.mention_on_approve:
            parts += ["", f"{' '.join(rv.mention_on_approve)}: ready for human review."]
        if handed_to:
            parts += ["", "Requested human review from " + ", ".join(f"@{u}" for u in handed_to) + "."]
        parts += ["", "---", self._footer(mr, iterations, usage, model_text), marker(mr.sha, verdict)]

        L = rv.labels
        self._set_labels(mr, L.concerns if has_concerns else L.approved if approval == "approved"
                         else L.held if approval == "held" else "")
        if review_flagged and self.cfg.decisions.flag_label:
            try:
                self.forge.update_mr_labels(mr, add=[self.cfg.decisions.flag_label], remove=[])
            except Exception:
                log.exception("Could not add %s to %s", self.cfg.decisions.flag_label, mr.ref)
        # The marker note is written last: once it exists, the review of this commit is complete.
        self.forge.comment_mr(mr, self._redact("\n".join(parts)))
        self.state.set_reviewed(mr.ref, mr.sha)
        return ReviewOutcome(status, mr.ref, mr.sha, inline_posted=posted, review=record,
                             detail=f"{n_items} items, {posted} inline, approval={approval or 'none'}")
