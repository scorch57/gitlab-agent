"""Configuration loading.

Configuration comes from a YAML file (default ``/etc/gitlab-agent/agent.yaml`` or
``$GITLAB_AGENT_CONFIG``). Any string value may reference environment variables:

    ${VAR}            -> value of VAR (error if unset)
    ${VAR:-default}   -> value of VAR, or "default" if unset/empty

If ``VAR`` is unset but ``VAR_FILE`` is set, the contents of that file are used
(this is how Docker / Kubernetes secrets are mounted).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

DEFAULT_CONFIG_PATH = "/etc/gitlab-agent/agent.yaml"

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


class ConfigError(Exception):
    pass


def _lookup_env(name: str) -> str | None:
    value = os.environ.get(name)
    if value not in (None, ""):
        return value
    file_path = os.environ.get(f"{name}_FILE")
    if file_path:
        try:
            text = Path(file_path).read_text().strip()
            return text or None
        except OSError as exc:
            raise ConfigError(f"{name}_FILE points to unreadable file {file_path}: {exc}") from exc
    return None


def _interpolate(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            resolved = _lookup_env(name)
            if resolved is None:
                if default is not None:
                    return default
                raise ConfigError(f"Environment variable ${{{name}}} is referenced in config but not set")
            return resolved

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


class AgentSection(BaseModel):
    # developer: work issues assigned to the agent and open merge requests.
    # reviewer:  review open merge requests whose pipeline passed; approve when there are no concerns.
    # manager:   project manager: knows each project's goal and creates the issues needed to reach it.
    role: Literal["developer", "reviewer", "manager"] = "developer"
    name: str = "gitlab-agent"
    instance_id: str = Field(default_factory=lambda: os.environ.get("HOSTNAME", "local"))
    workspace_dir: Path = Path("/var/lib/gitlab-agent/workspaces")
    state_dir: Path = Path("/var/lib/gitlab-agent/state")
    tasking_dir: Path = Path("/tasking")
    git_author_name: str | None = None   # defaults to the GitLab user's name
    git_author_email: str | None = None  # defaults to the GitLab user's (public/commit) email
    post_status_comments: bool = True


class GitLabSection(BaseModel):
    url: str
    token: SecretStr
    ssl_verify: bool | str = True  # True/False or path to a CA bundle
    timeout_seconds: int = 60

    @field_validator("url")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.rstrip("/")


class PollSection(BaseModel):
    interval_seconds: int = Field(default=300, ge=5)
    max_concurrent_tasks: int = Field(default=1, ge=1)
    # When a task finishes successfully, check for more work right away instead of waiting for the next
    # interval (back to the normal interval once nothing is ready). Not after a task that failed, crashed or
    # will be retried, so an outage doesn't burn through the queue.
    repoll_on_completion: bool = True
    repoll_min_gap_seconds: int = Field(default=10, ge=1)   # never check more often than this
    shutdown_grace_seconds: int = 600


class SelectionSection(BaseModel):
    # Project IDs or full paths (group/project). Empty = any project the agent is assigned work in.
    projects: list[str | int] = Field(default_factory=list)
    required_labels: list[str] = Field(default_factory=list)
    exclude_labels: list[str] = Field(default_factory=list)


class LabelsSection(BaseModel):
    in_progress: str = "agent::in-progress"
    review: str = "agent::review"
    failed: str = "agent::failed"
    needs_info: str = "agent::needs-info"
    # A human is taking over. On a merge request: the agents stop working on it (no follow-up rounds, pushes,
    # replies, reviews, approvals or "ready" changes, and no new issues added to its branch) until the label
    # is removed. On an issue: the developer won't start or finish it.
    human_override: str = "agent::human_override"
    # Set by a maintainer: the developer may adapt the existing tests named in the issue's "Allowed test edits"
    # section to an API change (mechanical edits only; see README). Not a state label: it doesn't stop work.
    allow_test_changes: str = "agent::allow-test-api-changes"
    # Set by the project manager on an issue that needs that permission: the developer waits until a maintainer
    # adds allow_test_changes.
    awaiting_test_permission: str = "agent::awaiting-test-permission"

    def state_labels(self) -> list[str]:
        return [self.in_progress, self.review, self.failed, self.needs_info, self.human_override]


class SubmissionSection(BaseModel):
    # merge_request: push a branch to the upstream project and open an MR there.
    # pull_request:  push the branch to a fork owned by the agent user and open an MR
    #                from the fork into upstream (GitHub-style "pull request" workflow).
    mode: Literal["merge_request", "pull_request"] = "merge_request"
    branch_prefix: str = "agent/"
    target_branch: str | None = None  # None = project's default branch
    draft: bool = True
    remove_source_branch: bool = True
    squash: bool = False
    extra_labels: list[str] = Field(default_factory=list)
    request_review_from_issue_author: bool = True
    fork_namespace: str | None = None  # pull_request mode: namespace for forks (default: agent user)
    fork_timeout_seconds: int = 300

    @field_validator("branch_prefix")
    @classmethod
    def _prefix_ok(cls, v: str) -> str:
        if (not v or not re.fullmatch(r"[A-Za-z0-9._\-/]+", v) or v.startswith(("/", "-", "."))
                or ".." in v or "//" in v or "/." in v or v.endswith(".lock")):
            raise ValueError("branch_prefix must be a non-empty, ref-safe string such as 'agent/'")
        return v


class LLMSection(BaseModel):
    # Any OpenAI-compatible endpoint: LiteLLM proxy, vLLM, Ollama, OpenAI, Azure via LiteLLM...
    base_url: str = "http://litellm:4000/v1"
    api_key: SecretStr = SecretStr("sk-no-key")
    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_seconds: int = 300
    # Read replies while they are written, so one that is stuck repeating itself is stopped at once instead of
    # running to the output limit. Falls back by itself if the gateway can't stream.
    stream: bool = True
    max_retries: int = 3
    extra_headers: dict[str, str] = Field(default_factory=dict)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    # Send per-task metadata (issue ref, agent instance) in the request body. LiteLLM uses
    # `metadata` for spend tracking / logging; disable for backends that reject unknown fields.
    send_metadata: bool = False
    parallel_tool_calls: bool | None = None


class RunnerSection(BaseModel):
    max_iterations: int = 60
    max_runtime_minutes: int = 45
    command_timeout_seconds: int = 600
    max_tool_output_chars: int = 20000
    # When the conversation grows past this many characters, older tool outputs are elided.
    # Counts message text AND tool-call arguments. Code tokenizes at ~2.5-3 chars/token, so keep this well
    # under (model context window x 3), leaving room for tool schemas and the reply.
    max_context_chars: int = 240_000
    # Optional token ceiling (0 = off). When the gateway reports a prompt larger than this on the previous call,
    # history is compacted further, calibrated to the real chars-per-token ratio seen. Set it to ~80% of the
    # model's max input tokens (e.g. 90000 for a 131072-token window).
    max_context_tokens: int = 0
    # Where the two limits above come from (context.py). "config": the values above, for every model. "gateway":
    # each model's own input limit as the gateway reports it, times context_fraction; the values above are then used
    # only for a model the gateway gives no limit for. Use "config" to hold a deployment to a smaller size.
    context_source: Literal["config", "gateway"] = "config"
    # The share of the gateway's input limit to fill; the rest is room for tool schemas and one turn's tool output.
    context_fraction: float = Field(default=0.8, gt=0.0, le=0.95)
    # The developer keeps the issue's `- [ ]` task list current (adds sub-items, ticks them as work completes).
    update_issue_checklist: bool = True
    # Tell the model how much budget is left when it has used these fractions of max_iterations.
    budget_warning_fractions: list[float] = Field(default_factory=lambda: [0.75, 0.9])
    # The same tool call with the same result this many times -> warn the model; at the stop
    # threshold the round ends as "stuck" (with a hand-off note) instead of burning the budget.
    repeat_warning_threshold: int = 3
    repeat_stop_threshold: int = 5
    # Sooner than that if nothing was changed or newly run in between, so the result can't be another one.
    repeat_stop_unchanged: int = Field(default=6, ge=2)
    # A file put back to an earlier version of itself this often, without the checks passing in between, also ends the round.
    repeat_stop_same_version: int = Field(default=6, ge=2)
    # Lost replies (stuck repeating themselves, or cut off at the output limit before a tool call): after this many
    # the round ends as "stuck". Reading or searching a little in between doesn't start the count again.
    loop_stop_threshold: int = Field(default=3, ge=1)
    # Warn when this many tool calls in a row returned errors.
    consecutive_error_warning: int = 6
    # When a round runs out of budget or gets stuck, ask the model for a short hand-off note
    # (what it found, what's left). It's posted for humans and given to the next attempt.
    handoff_on_exhaustion: bool = True
    # Some models (often small local ones) write tool calls as text instead of using tool calling.
    # When such text is a complete, valid call to a known tool, run it as a normal tool call.
    parse_text_tool_calls: bool = True
    # Unfinished work (see progress.py). When a run fails, gives up or is interrupted, its changes are
    # committed to a separate branch <branch_prefix>wip/issue-<iid> (or wip/mr-<iid> for follow-ups) and kept
    # as a patch in <state_dir>/progress; the next attempt applies them before it continues.
    save_progress_on_failure: bool = True
    progress_skip_ci: bool = True        # push unfinished work with `-o ci.skip` (no pipeline for it)
    # Before continuing, look at the remote: resume an issue's own branch if it was already pushed (with no
    # merge request yet), and tell the model what changed there since the last attempt.
    resume_from_remote: bool = True
    # A fast-forward push rejected because the branch moved (someone pushed meanwhile): replay this run's
    # commits on the new remote commits and push again; on conflicts nothing is pushed.
    rebase_on_push_rejection: bool = True
    # Refuse a `finish` whose summary or replies name files (in backticks) that don't exist in the workspace,
    # e.g. "added `src/token.rs`" when it was never written. The model is told and can correct; after two
    # refusals the finish is accepted anyway.
    check_claims: bool = True
    # Tests that already exist on the target branch must not be changed, weakened or deleted (tests added on
    # the agent's own branch may be). Checked when the agent finishes, and before any commit is pushed.
    protect_existing_tests: bool = True
    # How existing tests are protected: "additive" lets the agent extend them (more assertions, cases, list items)
    # as long as every original line stays and nothing is skipped or ignored; "strict" allows no change at all.
    existing_test_policy: Literal["additive", "strict"] = "additive"
    # Files treated as test files, for languages whose test functions aren't parsed (Rust, Python and Go are):
    # in these, existing lines may not be removed or changed. Matched against the path and the file name.
    # A failing formatter check (cargo fmt, black, isort, ruff format, prettier) runs the formatter and checks again.
    auto_format: bool = True
    # New source files that the build doesn't include (Rust: no `mod` line leads to them) fail the checks, which would
    # otherwise pass without having looked at them.
    check_files_are_built: bool = True
    # Overwriting a committed file with a text that drops most of its lines is refused once, with the advice to edit it.
    confirm_rewrites: bool = True
    # Stop an edit_file call while it is being written once it is this long (characters) and only repeats a file, and tell the
    # model to change just the lines that differ. Needs llm.stream. 0 = never.
    stop_long_edits: int = Field(default=6000, ge=0)
    # Stop a developer's reply that has this many characters of text and no tool call yet, and ask for one small step instead.
    # Such replies nearly always run on to the output limit and are lost. Needs llm.stream. 0 = never.
    max_text_chars: int = Field(default=10_000, ge=0)
    # Tell the model to run the checks after this many changed files in a row without building or testing anything. 0 = never.
    check_after_writes: int = Field(default=6, ge=0)
    test_file_patterns: list[str] = Field(default_factory=lambda: [
        "tests/*", "test/*", "spec/*", "*/tests/*", "*/test/*", "*/__tests__/*", "*_test.*", "test_*.*",
        "*.test.*", "*.spec.*", "*Test.java", "*Tests.java", "*Test.kt", "*Tests.cs"])
    allow_shell: bool = True
    # Regexes; a run_command matching any of these is refused. The orchestrator owns all pushes.
    denied_command_patterns: list[str] = Field(
        default_factory=lambda: [
            r"\bgit\b(?:\s+-[A-Za-z]\s+\S+|\s+--[a-z-]+(?:=\S+)?)*\s+push\b",
            r"\bgit\b(?:\s+-[A-Za-z]\s+\S+|\s+--[a-z-]+(?:=\S+)?)*\s+remote\s+(add|set-url|rename)\b",
            r"\bgit\b(?:\s+-[A-Za-z]\s+\S+|\s+--[a-z-]+(?:=\S+)?)*\s+config\b.*\b(credential|url\.|remote\.|hooksPath|fsmonitor|sshCommand|proxy)",
            r"/proc/[^\s/]+/environ\b",
            r"/proc/self/environ",
        ]
    )
    # Glob patterns the agent may not change; such changes are reverted before commit.
    forbidden_paths: list[str] = Field(default_factory=list)
    # Extra environment variables exposed to commands/scripts the agent runs.
    command_env: dict[str, str] = Field(default_factory=dict)
    # Names of host environment variables passed through to agent commands (secrets are scrubbed
    # by default; list one here to deliberately expose it).
    passthrough_env: list[str] = Field(default_factory=list)
    keep_workspaces: bool = False
    clone_depth: int | None = None  # None = full clone; set e.g. 50 for very large repositories


class TaskingSection(BaseModel):
    read_repo_instructions: bool = True
    repo_instruction_files: list[str] = Field(
        default_factory=lambda: ["AGENTS.md", ".gitlab-agent/instructions.md"]
    )
    max_issue_notes: int = 50


class PlanningSection(BaseModel):
    """Developer: a planning model explores the code read-only and writes a plan; the execution model
    (llm.model, or a tasking override) then does the work following it. Off until a model is set."""
    model: str | None = None             # e.g. a stronger model through the same gateway; None = no planning step
    for_issues: bool = True
    for_followups: bool = True           # also plan follow-up rounds (pipeline failures, review feedback)
    # A round with only review feedback is planned from this many points on; for fewer, planning costs more than the work.
    followup_min_points: int = Field(default=5, ge=1)
    max_iterations: int = Field(default=15, ge=1)   # read-only exploration turns for the planner
    max_plan_chars: int = 8000
    temperature: float | None = None
    # Planning is optional, so it is kept short: past either limit the work goes ahead without a plan.
    max_runtime_minutes: int = Field(default=15, ge=1)
    max_reply_tokens: int = Field(default=6000, ge=500)   # output limit per reply (llm.max_tokens if that is lower)


class AcceptanceSection(BaseModel):
    """Developer: before a merge request is opened or extended, a separate session checks every acceptance criterion of
    the issue on the committed code (agent/acceptance.py). Unmet ones go back to the developer, and after a fix all
    of them are checked again. Issues without criteria are not affected."""
    enabled: bool = True
    max_fix_rounds: int = Field(default=3, ge=0)      # then the issue fails with the unmet criteria, without a request
    max_iterations: int = Field(default=60, ge=1)     # tool-calling turns for one check
    max_reply_tokens: int = Field(default=6000, ge=500)   # output limit per reply (llm.max_tokens if that is lower)
    # Check them again when a later round (review feedback, a failed pipeline, resolved conflicts) changes the code of a
    # merge request whose criteria were checked when it was opened, before the change is pushed.
    recheck_followups: bool = True
    model: str | None = None                          # None = the developer's model


class ReferencesSection(BaseModel):
    """Developer: published values that must be exact, such as primes and test vectors (see agent/references.py)."""
    enabled: bool = True
    guard: bool = True                   # refuse writes with long numbers that don't come from any source
    min_digits: int = Field(default=160, ge=64)   # numbers from this length on are checked and get an id
    fetch: bool = True                   # offer `fetch_reference`: HTTPS GET of text from the hosts below only
    allowed_hosts: list[str] = Field(default_factory=lambda: [
        "www.rfc-editor.org", "datatracker.ietf.org", "www.ietf.org", "www.iana.org"])
    max_fetches: int = Field(default=10, ge=0)    # per run
    max_bytes: int = 2_000_000
    # Text of the sections a task names ("RFC 6234, sections 5 and 6") that goes into the task message. 0 = only the values.
    max_section_chars: int = Field(default=24_000, ge=0)
    timeout_seconds: int = 20
    # Words in the task that mean it probably needs such data; the task message then says where to look.
    keywords: list[str] = Field(default_factory=lambda: [
        "ffdhe", "modp", "safe prime", "prime value", "primes", "modulus", "s-box", "sbox", "round constant",
        "curve parameter", "domain parameter", "test vector", "known-answer", "known answer test"])


class SkillsSection(BaseModel):
    """Skills: folders with a SKILL.md the agents use when they apply (see skills.py)."""
    enabled: bool = True
    dir: Path = Path("/skills")          # plus a skills/ folder in any tasking layer
    auto_apply: bool = True              # put matching skills' instructions straight into the prompt
    max_auto: int = 3                    # skills applied automatically per task
    max_auto_chars: int = 12_000         # instructions added automatically per task


class RetryPolicy(BaseModel):
    retries: int = Field(default=1, ge=0)            # automatic retries for this kind of failure
    wait_minutes: list[int] = Field(default_factory=lambda: [30])   # wait before retry 1, 2, … (last repeats)


class AutoRetrySection(BaseModel):
    """Developer: retry `agent::failed` issues by itself when the failure looks recoverable (see failures.py)."""
    enabled: bool = True
    temporary: RetryPolicy = Field(default_factory=lambda: RetryPolicy(retries=3, wait_minutes=[10, 30, 120]))
    budget: RetryPolicy = Field(default_factory=lambda: RetryPolicy(retries=1, wait_minutes=[30]))
    checks: RetryPolicy = Field(default_factory=lambda: RetryPolicy(retries=1, wait_minutes=[30]))
    # The gateway's dollar budget ran out during the work: continued once there is budget again (see spending.py).
    spend: RetryPolicy = Field(default_factory=lambda: RetryPolicy(retries=3, wait_minutes=[5]))
    # Before retrying a temporary failure, check the model gateway answers; while it doesn't, keep waiting
    # without using up a retry.
    check_services_first: bool = True


class LearningSection(BaseModel):
    """Reflection and continuous learning: a learning.md per project and role (see learning.py)."""
    enabled: bool = True
    dir: Path | None = None              # default: <agent.state_dir>/learning (mount it to read/edit the files)
    max_lessons: int = 30                # per project and role
    max_lesson_chars: int = 300
    max_prompt_chars: int = 6000         # lessons added to a prompt
    from_pipeline_failures: bool = True  # developer: also learn from the pipeline errors a round fixed
    trusted_authors: list[str] = Field(default_factory=list)  # if set, only learn from these users' comments
    max_reflections_per_poll: int = 3    # reviewer: merge requests reflected on per poll
    model: str | None = None             # model for reflection calls (default: llm.model)


class GroupingSection(BaseModel):
    """Put closely related issues on one branch/merge request (developer role).

    Before starting an issue, the developer checks its open merge requests in the same project. If one is
    the same piece of work, the issue is implemented on that branch and added to that merge request.
    """
    # auto: shared group label, else ask the model; labels: shared group label only; off: never group
    mode: Literal["auto", "labels", "off"] = "auto"
    group_label_prefix: str = "agent-group::"   # e.g. agent-group::modp on every MODP issue
    max_issues_per_branch: int = 10
    min_confidence: Literal["high", "medium", "low"] = "high"   # model picks below this are ignored
    model: str | None = None                    # model for the grouping check (default: llm.model)
    skip_failed_pipelines: bool = True          # don't pile new work onto a merge request that is red
    # An issue that builds on an open merge request gets its own merge request on top of it (targeting its branch)
    # and waits while that one's pipeline is failing or running. For the manager: an issue held back by `depends_on`
    # is handed over once its dependencies are in such a merge request, instead of when they close.
    # Needs submission.mode: merge_request (a fork can't target another merge request's branch).
    stack_dependents: bool = True


class FollowUpSection(BaseModel):
    """Developer role: keep working the merge requests the agent opened.

    Each poll, before picking up new issues, the developer checks its own open MRs and acts when:
    * the head pipeline (for the current head commit) failed, and/or
    * there are unresolved review threads, or general comments newer than its last MR note,
      written by someone other than the agent.
    """

    enabled: bool = True
    fix_failed_pipelines: bool = True
    address_review_comments: bool = True
    # Stop trying to fix the pipeline after this many consecutive commits with failed pipelines.
    max_consecutive_failed_pipelines: int = 3
    # Job failure reasons that are the CI environment's fault, not the code's. Jobs failing only for
    # these reasons are retried once, then reported for a human instead of being "fixed" in code.
    environment_failure_reasons: list[str] = Field(default_factory=lambda: [
        "runner_system_failure", "stuck_or_timeout_failure", "api_failure", "scheduler_failure",
        "data_integrity_failure", "runner_unsupported", "unmet_prerequisites", "missing_dependency_failure",
        "archived_failure", "forward_deployment_failure", "image_pull_failure",
    ])
    retry_environment_failures: bool = True
    max_job_log_chars: int = 12_000      # tail of each failed job's log shown to the agent
    # Ignored, kept so older configs still load: the developer never resolves review threads. It replies with
    # what it changed and where, and the reviewer (agent or human) checks that and resolves the thread.
    resolve_addressed_threads: bool = False
    ignore_comment_authors: list[str] = Field(default_factory=list)  # e.g. bots whose comments need no action
    # When the pipeline of a merge request stacked on another one fails, first look whether the branch below has newer
    # commits. If so, merge them in and let the new pipeline decide, before anything is "fixed" in the code. The
    # developer resolves conflicts itself; a person is asked only when the instructions behind the sides contradict.
    update_from_base: bool = True
    # When GitLab reports that one of the agent's merge requests conflicts with its target (another one was merged first),
    # merge the target in and resolve the conflicts the same way. Not limited to stacked merge requests.
    resolve_conflicts: bool = True
    # Only when something happened on the merge request in the last days; older ones are left alone until someone comments
    # or pushes, so turning the agent loose on a project doesn't revive everything ever left open. 0 = no limit.
    conflict_max_idle_days: int = Field(default=7, ge=0)
    # A person's comment that asks to rebase the branch (or bring it up to date with its target) is carried out as a task of
    # its own, also when the pipeline passes and nothing conflicts. The branch is replaced, but only if nobody pushed since.
    rebase_on_request: bool = True
    max_attempts: int = 3                # per MR head commit, when a round errors or hits limits
    # Rounds of answering an automated reviewer on one merge request; what it raises after that is left to a person,
    # so two agents can't keep each other busy. People's comments always count. 0 = no limit.
    max_automated_review_rounds: int = Field(default=3, ge=0)
    # When a round runs out of budget but its changes make more verify commands pass than before,
    # push them as a work-in-progress commit so the next round starts from the improved state.
    push_partial_progress: bool = True
    # When the pipeline failed on the agent's own code, its first `give_up` in a round is answered with
    # "fix your errors" guidance instead of being accepted. A second `give_up` is accepted.
    challenge_first_give_up: bool = True
    # Pipeline failures are split into individual errors and the agent works on one at a time: it fixes the
    # current error, `commit_fix` re-runs the tasking `verify` commands to confirm that error is gone, commits
    # it, and hands out the next. Confirmed fixes are pushed even if other errors remain (partial progress).
    # When one of the agent's draft merge requests has a passing pipeline for its head commit and nothing
    # left to follow up, take it out of draft so reviewers (and the reviewer agent with
    # `review.skip_drafts: true`) know it's ready. Done once per head commit, so a human who turns it
    # back into a draft isn't overridden until the agent pushes again.
    mark_ready_when_pipeline_passes: bool = True
    # Treat review findings as correct until the files on the branch prove otherwise. Finishing a round with
    # review feedback but no file changes is pushed back once, and then every thread reply must quote the
    # line(s) that already handle it (checked against the files); replies that can't are posted with a
    # warning and the thread stays open.
    presume_reviewer_correct: bool = True
    one_error_at_a_time: bool = True
    max_fixes_per_round: int = 0         # stop and push after this many confirmed fixes; 0 = as many as the budget allows
    # Rounds that push confirmed fixes don't count towards max_consecutive_failed_pipelines (they are making
    # progress), up to this many such rounds in a row.
    max_partial_fix_rounds: int = 10


class ReviewLabels(BaseModel):
    # Applied to the merge request after a review. Set to "" to disable.
    approved: str = "agent-review::approved"
    concerns: str = "agent-review::concerns"
    held: str = "agent-review::needs-human"     # no concerns, but the approval check left approval to a human


class ReviewSection(BaseModel):
    """Settings for ``agent.role: reviewer``.

    Every open merge request visible to the agent user (narrowed by ``selection.*``) is
    reviewed once per head commit, after the head commit's pipeline reaches one of
    ``pipeline_statuses``. A new push gets a fresh review; an unchanged one is never
    reviewed twice.
    """

    pipeline_statuses: list[str] = Field(default_factory=lambda: ["success"])
    require_pipeline: bool = True       # False: also review MRs in projects without CI
    skip_drafts: bool = False           # the developer agent opens drafts, so they're reviewed by default
    skip_authors: list[str] = Field(default_factory=list)  # usernames; the agent's own MRs are always skipped
    approve_when_clean: bool = True     # approve when the review raises nothing
    unapprove_on_concerns: bool = True  # withdraw an earlier agent approval if a new commit raises concerns
    # Posted in the approval note, e.g. ["@alice", "@platform/reviewers"], so humans get a mention notification.
    mention_on_approve: list[str] = Field(default_factory=list)
    # Usernames added as MR reviewers when the agent approves. "Reviewers changed" is a documented GitLab
    # email notification, so this is the dependable way to hand off to a human. (GitLab Free: one reviewer.)
    request_reviewers_on_approve: list[str] = Field(default_factory=list)
    inline_comments: bool = True        # post line comments as diff discussions where possible
    # complete: report every problem worth fixing before merge, in one pass (anything it would raise on a later
    # commit belongs in this review). focused: a quick first pass that keeps only the most important items.
    thoroughness: Literal["complete", "focused"] = "complete"
    # Inline comments posted on the diff. In `complete` mode any more are listed in the summary note, never
    # dropped; in `focused` mode the least severe beyond this are omitted.
    max_comments: int = 30
    max_inline_diff_chars: int = 60_000  # larger diffs are read file-by-file through tools
    # Send the reviewer back (up to twice) if it submits without having looked at every changed file, or
    # without reporting on each of its earlier findings. Files it still hasn't seen block the approval.
    require_full_coverage: bool = True
    coverage_ignore: list[str] = Field(default_factory=lambda: [
        "*.lock", "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "*.min.js", "*.min.css", "*.map", "*.svg"])
    # Before posting, ask once: "anything else you'd flag on a later review? add it now".
    final_check: bool = True
    # Before a review is posted, a second session works each claim that the code gives a wrong result through on a concrete
    # input. Claims it can't show are listed in the summary for a person instead of opening a thread, and the merge request isn't
    # approved automatically then.
    check_claims: bool = True
    claim_check_iterations: int = Field(default=40, ge=1)
    # Re-reviews see the earlier findings (with thread status and replies) and the changes since the last
    # reviewed commit, and report each finding as fixed / not fixed / obsolete.
    use_previous_reviews: bool = True
    resolve_fixed_findings: bool = True  # reply "fixed" and resolve the reviewer's own thread when it is
    max_interdiff_chars: int = 30_000
    max_iterations: int = 50
    allow_shell: bool = False           # running code from an MR is risky; the pipeline already ran it
    max_attempts: int = 3               # per head commit, before posting a "could not review" note
    labels: ReviewLabels = Field(default_factory=ReviewLabels)


class AnswersSection(BaseModel):
    """Manager: answer the developer agent's questions (needs-info issues, "I need help" on its merge requests)."""
    # references = only published values, looked up in the official document (no model);
    # facts = also questions whose answer is written in the repository, goal, issue or an allowed site (quotes are
    # checked before posting); off = never. Everything else waits for a person.
    mode: Literal["off", "references", "facts"] = "facts"
    max_per_item: int = Field(default=2, ge=1)       # answers per issue or merge request, then people take over
    max_iterations: int = Field(default=15, ge=1)


class ManagerSection(BaseModel):
    """Settings for ``agent.role: manager`` (the project manager; see manager/).

    A goal is either the whole project's end goal (``<tasking>/projects/<project>/goal.md``, or the same file in
    the repository) or a project stage: an active milestone with a description. Each cycle the manager compares
    the goal with the code on the default branch and the project's issues, creates the issues that are still
    missing, and keeps a status issue up to date.
    """
    projects: list[str | int] = Field(default_factory=list)   # only these projects are managed
    goal_file: str = "goal.md"
    use_milestones: bool = True        # each active milestone with a description is a stage goal
    assign_to: list[str] = Field(default_factory=list)        # usernames, e.g. the developer agent
    labels: list[str] = Field(default_factory=list)           # added to every issue it creates
    allowed_labels: list[str] = Field(default_factory=list)   # labels the model may add (empty = any but agent::*)
    created_label: str = "agent-pm::created"
    status_label: str = "agent-pm::status"
    blocked_label: str = "agent-pm::blocked"   # created with open dependencies; assigned once it can start
    max_new_issues_per_cycle: int = Field(default=3, ge=0)
    max_open_created_issues: int = Field(default=6, ge=0)   # per goal; no new issues while this many are open
    min_interval_minutes: int = Field(default=30, ge=0)     # never run a goal more often than this
    recheck_hours: float = Field(default=24, ge=0)          # run even with no changes after this long (0 = never)
    # Before creating an issue, ask in a separate model call whether an existing one already covers the work.
    duplicate_check: bool = True
    # An issue that says finished code has to be fixed is created only after a separate session has followed a concrete
    # input through the code on the default branch and seen it go wrong.
    prove_fixes: bool = True
    # Open issues that an older one already covers, whoever wrote them. Each issue is judged once:
    #   close = label it, name the original in a comment and close it (only labelled and commented on when work on it
    #   has started, another issue depends on it, or the original is closed); flag = never close; off = don't look.
    duplicate_issues: Literal["close", "flag", "off"] = "close"
    duplicate_label: str = "agent-pm::duplicate"
    max_issue_list: int = 150          # issues listed in the task message
    max_iterations: int = Field(default=30, ge=1)
    model: str | None = None           # default: llm.model (tasking config.yaml `model:` wins)
    temperature: float | None = None
    human_notes: int = 10              # latest human comments on the status issue shown to the model
    # Who reviews issues that need permission to adapt existing tests (usernames). Empty = the project's maintainers.
    test_permission_reviewers: list[str] = Field(default_factory=list)
    max_permission_reviewers: int = Field(default=3, ge=1)
    # Issues the manager created that became obsolete (superseded, already satisfied by the code, no longer needed):
    #   close = it may close them (with a comment giving the reason); flag = it only labels them
    #   `obsolete_label` and comments, and a person closes them; off = it can't change issues at all.
    # It never touches issues that have work started (state labels, an open or merged MR), `human_override` ones,
    # or issues it didn't create. It may also reword an untouched issue of its own (`update_issue`).
    obsolete_issues: Literal["close", "flag", "off"] = "close"
    obsolete_label: str = "agent-pm::obsolete"
    max_issue_changes_per_cycle: int = Field(default=5, ge=0)
    answers: AnswersSection = Field(default_factory=AnswersSection)


class DecisionGate(BaseModel):
    enabled: bool = True
    threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class YesNoGate(DecisionGate):
    """A yes/no check whose wording can be tuned: `instructions` replaces the question and `criteria` the meaning
    of each answer ({"true": "...", "false": "..."}); anything left out keeps the built-in wording."""
    instructions: str | None = None
    criteria: dict[str, str] = Field(default_factory=dict)

    @field_validator("criteria", mode="before")
    @classmethod
    def _yaml_bool_keys(cls, v):
        # YAML reads a bare `true:` / `false:` key as a boolean; take it as the word.
        if isinstance(v, dict):
            return {(str(k).lower() if isinstance(k, bool) else k): x for k, x in v.items()}
        return v

    @field_validator("criteria")
    @classmethod
    def _criteria_keys(cls, v: dict[str, str]) -> dict[str, str]:
        extra = set(v) - {"true", "false"}
        if extra:
            raise ValueError(f"criteria takes only 'true' and 'false' (got {sorted(extra)})")
        return v


class CheckGate(YesNoGate):
    """A check of a step's own work. advisory: carry on and note the score where people will see it.
    gate: below the threshold, redo the step once with the doubt as feedback; if it still scores low,
    carry on but flag it for a human (decisions.flag_label and a note)."""
    mode: Literal["advisory", "gate"] = "advisory"
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)


class ApproveGate(YesNoGate):
    # advisory: approve a clean review as before and show the score in the summary.
    # gate: below the threshold, leave approval to a human (status held, label review.labels.held).
    mode: Literal["advisory", "gate"] = "advisory"
    # gate mode, when the check can't run (no decision model and no fallback, or both failed): approve, or hold.
    when_unavailable: Literal["approve", "hold"] = "approve"


class SplitGate(YesNoGate):
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    max_parts: int = Field(default=4, ge=2, le=8)
    min_issue_chars: int = 400     # shorter issues are never split (saves the call)
    # stacked: each part is its own merge request, stacked on the previous one (smaller reviews).
    # commits: the parts are worked one after another on the same branch, one run and one commit each, and
    #          submitted as one merge request (smaller pieces of work for a model with a small context).
    # Issues grouped onto an existing merge request's branch, and fork mode, always use commits.
    deliver: Literal["stacked", "commits"] = "stacked"
    # The developer model's working context, told to the split check and the planner so parts fit in it.
    # 0 = the run's context budget: runner.max_context_tokens, else runner.max_context_chars / 3, or the
    # gateway's limit with runner.context_source: gateway.
    context_tokens: int = Field(default=0, ge=0)


class DecisionsSection(BaseModel):
    """Typed yes/no / pick-one checks with probabilities (decisions.py).

    With ``model`` set, questions go to the gateway's ``POST /v1/systemone`` or ``/v1/decisions`` (see ``endpoint``),
    e.g. a LiteLLM ``model_list`` entry for a decision model served by vLLM. Without it, or when that call fails,
    ``fallback: chat`` asks the chat model for the same typed answers with a confidence (less calibrated).
    """
    enabled: bool = False
    model: str | None = None              # decision model alias on the gateway; None = use the fallback only
    # systemone: POST /v1/systemone (System One format: yes/no questions carry `criteria: {true, false}`; vLLM's own
    # route). decisions: POST /v1/decisions (OpenAI Decisions format; criteria are written into the instructions).
    # LiteLLM serves both routes for every decision model.
    endpoint: Literal["systemone", "decisions"] = "systemone"
    base_url: str | None = None           # default: llm.base_url
    api_key: SecretStr | None = None      # default: llm.api_key
    timeout_seconds: float = 60
    fallback: Literal["chat", "none"] = "chat"
    chat_model: str | None = None         # fallback model; default llm.model
    max_input_chars: int = 60_000
    # A decision model scores the answer tokens (yes/no, the choice values). When most of its probability goes
    # to other tokens, the yes/no split is meaningless: e.g. "85% yes" built from 2% of the mass. Such answers
    # (label mass below this, or a top token that isn't an answer) count as no answer at all.
    min_label_mass: float = Field(default=0.5, ge=0.0, le=1.0)
    # Put the scores of `mode: advisory` checks into merge requests and issues. Off: they are only in the log and in
    # decisions.jsonl. A bare number without reasons is often wrong, and next to working code it misleads people.
    post_advisory_scores: bool = False
    log: bool = True                      # every decision -> <state_dir>/decisions.jsonl (for checking thresholds)
    approve: ApproveGate = Field(default_factory=ApproveGate)       # reviewer: second check before approving
    resolved: DecisionGate = Field(default_factory=DecisionGate)    # reviewer: confirm "fixed" before resolving
    # developer: answer automated feedback that asks for no change without a round of work (`needs_change`, too).
    # reviewer: leave out points that ask for no change ("X needs Y installed, which is standard"). `threshold` is how sure
    # the check has to be that nothing is asked for; without a usable answer the point stays.
    needs_change: DecisionGate = Field(default_factory=lambda: DecisionGate(threshold=0.9))
    # reviewer: whether two points say the same thing in other words, so a point isn't listed twice. Unsure: both stay.
    same_point: DecisionGate = Field(default_factory=lambda: DecisionGate(threshold=0.9))
    # developer: a change made for an automated reviewer's suggestion that quietly gives fewer or other results than the
    # issue asks for goes back once before it is pushed; if it stays, the note asks people to look at it.
    keeps_to_issue: DecisionGate = Field(default_factory=lambda: DecisionGate(threshold=0.9))
    split: SplitGate = Field(default_factory=SplitGate)             # developer: split a big issue into stacked MRs
    review_check: CheckGate = Field(default_factory=CheckGate)      # reviewer: does the review cover the changes?
    plan: CheckGate = Field(default_factory=CheckGate)              # developer: will the plan resolve the issue?
    result: CheckGate = Field(default_factory=CheckGate)            # developer: do the changes do what it asks?
    new_issues: CheckGate = Field(default_factory=CheckGate)        # manager: does a new issue advance the goal?
    # gate mode: what a step that still scores low after its second try is marked with (empty = no label)
    flag_label: str = "needs-human-check"


class LoggingSection(BaseModel):
    level: str = "INFO"
    format: Literal["text", "json"] = "text"

    @field_validator("level")
    @classmethod
    def _level_ok(cls, v: str) -> str:
        up = v.strip().upper()
        if up not in ("DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL"):
            raise ValueError(f"logging.level must be a valid log level, got {v!r}")
        return up


class ModelSelectionSection(BaseModel):
    """Choose the model per step from what the gateway offers (README "Choosing models automatically")."""
    enabled: bool = False
    rules_file: str = "models.yaml"      # in agent.tasking_dir unless absolute
    refresh_minutes: int = Field(default=30, ge=1)   # how long the catalog and probe results are kept
    probe: bool = True                   # try a tool call with a candidate before using it
    probe_timeout_seconds: int = Field(default=60, ge=5)   # a probe slower than this counts as down
    use_gateway_info: bool = True        # also read LiteLLM's /model_group/info and /model/info


class SpendingSection(BaseModel):
    """Keep to the dollar budget the gateway gives this agent's key (README "Budget from the gateway")."""
    enabled: bool = True                 # without a budget on the key this changes nothing
    recheck_minutes: int = Field(default=30, ge=1)   # how often to ask the gateway again while nothing runs
    # With model selection on: below this share of the budget, prefer the cheapest model a step's rule names.
    economy_below: float = Field(default=0.25, ge=0, le=1)


class Config(BaseModel):
    agent: AgentSection = Field(default_factory=AgentSection)
    gitlab: GitLabSection
    poll: PollSection = Field(default_factory=PollSection)
    selection: SelectionSection = Field(default_factory=SelectionSection)
    labels: LabelsSection = Field(default_factory=LabelsSection)
    submission: SubmissionSection = Field(default_factory=SubmissionSection)
    llm: LLMSection
    runner: RunnerSection = Field(default_factory=RunnerSection)
    tasking: TaskingSection = Field(default_factory=TaskingSection)
    review: ReviewSection = Field(default_factory=ReviewSection)
    followup: FollowUpSection = Field(default_factory=FollowUpSection)
    grouping: GroupingSection = Field(default_factory=GroupingSection)
    learning: LearningSection = Field(default_factory=LearningSection)
    auto_retry: AutoRetrySection = Field(default_factory=AutoRetrySection)
    skills: SkillsSection = Field(default_factory=SkillsSection)
    references: ReferencesSection = Field(default_factory=ReferencesSection)
    planning: PlanningSection = Field(default_factory=PlanningSection)
    acceptance: AcceptanceSection = Field(default_factory=AcceptanceSection)
    manager: ManagerSection = Field(default_factory=ManagerSection)
    decisions: DecisionsSection = Field(default_factory=DecisionsSection)
    model_selection: ModelSelectionSection = Field(default_factory=ModelSelectionSection)
    spending: SpendingSection = Field(default_factory=SpendingSection)
    logging: LoggingSection = Field(default_factory=LoggingSection)

    @model_validator(mode="after")
    def _labels_distinct(self) -> "Config":
        labels = self.labels.state_labels()
        if len(set(labels)) != len(labels):
            raise ValueError("labels.* values must be distinct")
        return self


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    path = Path(path or os.environ.get("GITLAB_AGENT_CONFIG") or DEFAULT_CONFIG_PATH)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Could not read config file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {path} must contain a mapping at the top level")
    try:
        return Config.model_validate(_interpolate(raw))
    except ConfigError:
        raise
    except Exception as exc:  # pydantic ValidationError -> friendly message
        raise ConfigError(f"Invalid configuration in {path}:\n{exc}") from exc
