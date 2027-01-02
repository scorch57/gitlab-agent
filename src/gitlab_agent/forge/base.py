"""Forge abstraction: everything the agent needs from the code-hosting platform.

The GitLab implementation lives in ``gitlab.py``. Keeping this interface small makes
the worker testable with a fake forge and leaves room for other platforms later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol


@dataclass
class AgentUser:
    id: int
    username: str
    name: str
    email: str | None = None


@dataclass
class Note:
    author_username: str
    body: str
    created_at: str
    system: bool = False


@dataclass
class Issue:
    TASKING_DIR: ClassVar[str] = "issues"  # per-item tasking layer: projects/<p>/issues/<iid>/

    project_id: int
    project_path: str  # full path, e.g. "group/sub/project"
    iid: int
    title: str
    description: str
    labels: list[str]
    web_url: str
    author_id: int
    author_username: str
    updated_at: str = ""
    notes: list[Note] = field(default_factory=list)
    state: str = "opened"
    assignees: list[str] = field(default_factory=list)     # usernames
    milestone: str = ""                                    # milestone title, if any
    confidential: bool = False

    @property
    def ref(self) -> str:
        return f"{self.project_path}#{self.iid}"


@dataclass
class Milestone:
    id: int
    iid: int
    title: str
    description: str
    due_date: str = ""
    state: str = "active"


@dataclass
class Pipeline:
    id: int
    status: str
    sha: str
    web_url: str = ""
    project_id: int | None = None  # project the pipeline ran in (can differ for fork MRs)


@dataclass
class Job:
    id: int
    name: str
    stage: str
    status: str
    failure_reason: str | None = None
    allow_failure: bool = False
    web_url: str = ""


@dataclass
class DiscussionNote:
    id: int
    author_username: str
    body: str
    created_at: str
    system: bool = False
    resolvable: bool = False
    resolved: bool = False
    position: dict[str, Any] | None = None  # new_path/new_line/old_path/old_line for diff comments


@dataclass
class Discussion:
    id: str
    individual_note: bool
    notes: list[DiscussionNote] = field(default_factory=list)

    @property
    def resolvable(self) -> bool:
        return any(n.resolvable for n in self.notes)

    @property
    def unresolved(self) -> bool:
        return any(n.resolvable and not n.resolved for n in self.notes)

    @property
    def last_note(self) -> DiscussionNote | None:
        human = [n for n in self.notes if not n.system]
        return human[-1] if human else None


@dataclass
class MergeRequest:
    TASKING_DIR: ClassVar[str] = "merge_requests"  # per-item tasking layer: projects/<p>/merge_requests/<iid>/

    project_id: int  # target project
    project_path: str
    iid: int
    title: str
    description: str
    labels: list[str]
    web_url: str
    author_id: int
    author_username: str
    source_branch: str
    target_branch: str
    sha: str  # current head commit
    draft: bool = False
    source_project_id: int | None = None
    updated_at: str = ""
    merged_at: str = ""
    head_pipeline: Pipeline | None = None       # only on a single-MR fetch
    diff_refs: dict[str, str] | None = None     # base_sha / start_sha / head_sha; single-MR fetch only
    has_conflicts: bool = False                 # can't be merged into its target; only reliable on a single-MR fetch
    notes: list[Note] = field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.project_path}!{self.iid}"


@dataclass
class RepoInfo:
    project_id: int
    path_with_namespace: str
    clone_url: str
    default_branch: str


@dataclass
class PushTarget:
    """Where the agent's branch is pushed, and which project the request is opened from."""

    project_id: int
    path_with_namespace: str
    push_url: str
    is_fork: bool


@dataclass
class ChangeRequest:
    iid: int
    web_url: str
    source_branch: str
    target_branch: str
    created: bool = True


@dataclass
class ChangeRequestSpec:
    title: str
    description: str
    source_branch: str
    target_branch: str
    labels: list[str] = field(default_factory=list)
    reviewer_ids: list[int] = field(default_factory=list)
    draft: bool = True
    remove_source_branch: bool = True
    squash: bool = False


class Forge(Protocol):
    def whoami(self) -> AgentUser: ...

    def list_assigned_issues(self) -> list[Issue]: ...

    def get_issue(self, project: str | int, iid: int) -> Issue: ...

    def load_notes(self, issue: Issue, limit: int) -> list[Note]: ...

    def update_labels(self, issue: Issue, add: list[str], remove: list[str]) -> None: ...

    def comment(self, issue: Issue, body: str) -> None: ...

    def get_repo(self, project_id: int) -> RepoInfo: ...

    def prepare_push_target(self, repo: RepoInfo, mode: str) -> PushTarget: ...

    def find_open_change_request(self, repo: RepoInfo, source_branch: str) -> ChangeRequest | None: ...

    def create_change_request(
        self, repo: RepoInfo, push_target: PushTarget, spec: ChangeRequestSpec
    ) -> ChangeRequest: ...

    def git_credentials(self) -> tuple[str, str] | None: ...

    # ---- merge request review (reviewer role)
    def list_open_merge_requests(self) -> list[MergeRequest]: ...

    def get_merge_request(self, project: str | int, iid: int) -> MergeRequest: ...

    def load_mr_notes(self, mr: MergeRequest) -> list[Note]: ...

    def comment_mr(self, mr: MergeRequest, body: str) -> None: ...

    def create_mr_discussion(self, mr: MergeRequest, body: str, position: dict[str, Any]) -> None: ...

    def approve_mr(self, mr: MergeRequest, sha: str) -> None: ...

    def unapprove_mr(self, mr: MergeRequest) -> None: ...

    def mr_approved_by(self, mr: MergeRequest) -> list[int]: ...

    def update_mr_labels(self, mr: MergeRequest, add: list[str], remove: list[str]) -> None: ...

    def update_mr_description(self, mr: MergeRequest, description: str) -> None: ...

    # --- project manager
    def list_project_issues(self, project: str | int, state: str = "all", limit: int | None = None) -> list[Issue]: ...
    def create_issue(self, project: str | int, title: str, description: str, labels: list[str],
                     milestone_id: int | None = None, assignee_ids: list[int] | None = None) -> Issue: ...
    def update_issue_description(self, issue: Issue, description: str) -> None: ...
    def update_issue_title(self, issue: Issue, title: str) -> None: ...
    def close_issue(self, issue: Issue) -> None: ...
    def list_milestones(self, project: str | int) -> list[Milestone]: ...
    def user_ids(self, usernames: list[str]) -> list[int]: ...
    def project_maintainers(self, project: str | int) -> list[tuple[int, str]]: ...
    def assign_issue(self, issue: Issue, assignee_ids: list[int]) -> None: ...
    def read_repo_file(self, project: str | int, path: str, ref: str) -> str | None: ...
    def branch_had_change_request(self, repo: Any, source_branch: str) -> bool: ...
    def mr_diff_text(self, mr: MergeRequest, max_chars: int = 200_000) -> str: ...

    def list_merged_merge_requests(self, project: str | None = None, since: str | None = None,
                                   limit: int = 100, state: str = "merged") -> list[MergeRequest]:
        """Merged merge requests the agent can see, newest first (limited to selection.projects if set)."""
        ...

    def current_labels(self, project_id: int | str, iid: int, kind: str = "merge_request") -> list[str]:
        """Labels as they are right now (not as they were when the item was listed)."""
        ...

    def mark_mr_ready(self, mr: MergeRequest) -> str:
        """Take the merge request out of draft. Returns the new title."""
        ...

    def add_mr_reviewers(self, mr: MergeRequest, usernames: list[str]) -> list[str]: ...

    # ---- merge request follow-up (developer role)
    def list_my_open_merge_requests(self) -> list[MergeRequest]: ...

    def list_mr_discussions(self, mr: MergeRequest) -> list[Discussion]: ...

    def reply_to_discussion(self, mr: MergeRequest, discussion_id: str, body: str) -> None: ...

    def resolve_discussion(self, mr: MergeRequest, discussion_id: str, resolved: bool = True) -> None: ...

    def list_mr_pipelines(self, mr: MergeRequest) -> list[Pipeline]: ...

    def list_pipeline_jobs(self, project_id: int, pipeline_id: int) -> list[Job]: ...

    def get_job_log(self, project_id: int, job_id: int) -> str: ...

    def retry_job(self, project_id: int, job_id: int) -> None: ...
