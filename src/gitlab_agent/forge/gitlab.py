"""GitLab implementation of the Forge interface (python-gitlab)."""

from __future__ import annotations

import logging
import re
import time
from typing import Any

import gitlab
from gitlab.exceptions import GitlabGetError

from ..config import Config
from .base import (
    Milestone,
    AgentUser,
    ChangeRequest,
    ChangeRequestSpec,
    Discussion,
    DiscussionNote,
    Issue,
    Job,
    MergeRequest,
    Note,
    Pipeline,
    PushTarget,
    RepoInfo,
)

log = logging.getLogger(__name__)


class ForgeError(Exception):
    pass


def _project_path_from_issue(obj: Any, sep: str = "#", url_part: str = "/-/issues/") -> str:
    refs = getattr(obj, "references", None) or {}
    full = refs.get("full") if isinstance(refs, dict) else None
    if full and sep in full:
        return full.rsplit(sep, 1)[0]
    # Fallback: derive from web_url  https://host/group/project/-/issues/12
    web_url: str = getattr(obj, "web_url", None) or ""
    if url_part in web_url:
        path = web_url.split(url_part)[0]
        return path.split("://", 1)[-1].split("/", 1)[-1]
    return str(obj.project_id)


def _to_pipeline(d: dict[str, Any]) -> Pipeline:
    return Pipeline(id=int(d["id"]), status=str(d.get("status", "")), sha=str(d.get("sha", "")),
                    web_url=str(d.get("web_url", "")),
                    project_id=int(d["project_id"]) if d.get("project_id") else None)


_ANSI_RX = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
_SECTION_RX = re.compile(r"section_(?:start|end):\d+:[^\r\n]*\r?")


def clean_job_log(raw: str) -> str:
    """Strip ANSI colour codes and GitLab collapsible-section markers from a job log."""
    text = _SECTION_RX.sub("", _ANSI_RX.sub("", raw))
    return "\n".join(line.split("\r")[-1] for line in text.split("\n"))


class _FollowUpMixin:
    gl: gitlab.Gitlab
    config: Config

    def _mr(self, mr: MergeRequest) -> Any:  # pragma: no cover - overridden by _ReviewMixin
        return self.gl.projects.get(mr.project_id, lazy=True).mergerequests.get(mr.iid, lazy=True)

    def list_my_open_merge_requests(self) -> list[MergeRequest]:
        me = self.whoami()  # type: ignore[attr-defined]
        selected = self.config.selection.projects
        objs: list[Any] = []
        if selected:
            for ref in selected:
                try:
                    objs += list(self.gl.projects.get(ref, lazy=True).mergerequests.list(
                        state="opened", author_id=me.id, iterator=True))
                except Exception:
                    if len(selected) == 1:
                        raise
                    log.warning("Could not list my open merge requests for %s; skipping", ref, exc_info=True)
        else:
            objs = list(self.gl.mergerequests.list(scope="created_by_me", state="opened", iterator=True))
        return [self._to_mr(o) for o in objs]  # type: ignore[attr-defined]

    def list_mr_discussions(self, mr: MergeRequest) -> list[Discussion]:
        out = []
        for d in self._mr(mr).discussions.list(iterator=True):
            notes = []
            for n in d.attributes.get("notes") or []:  # `d.notes` is a sub-API manager, not the data
                notes.append(DiscussionNote(
                    id=int(n["id"]), author_username=(n.get("author") or {}).get("username", ""),
                    body=n.get("body") or "", created_at=n.get("created_at") or "",
                    system=bool(n.get("system")), resolvable=bool(n.get("resolvable")),
                    resolved=bool(n.get("resolved")), position=n.get("position") or None))
            out.append(Discussion(id=str(d.id), individual_note=bool(d.attributes.get("individual_note")), notes=notes))
        return out

    def reply_to_discussion(self, mr: MergeRequest, discussion_id: str, body: str) -> None:
        self._mr(mr).discussions.get(discussion_id, lazy=True).notes.create({"body": body})

    def resolve_discussion(self, mr: MergeRequest, discussion_id: str, resolved: bool = True) -> None:
        self._mr(mr).discussions.update(discussion_id, {"resolved": resolved})

    def list_mr_pipelines(self, mr: MergeRequest) -> list[Pipeline]:
        pipes = [_to_pipeline(p.attributes) for p in self._mr(mr).pipelines.list(iterator=True)]
        return sorted(pipes, key=lambda p: p.id, reverse=True)

    def list_pipeline_jobs(self, project_id: int, pipeline_id: int) -> list[Job]:
        pipeline = self.gl.projects.get(project_id, lazy=True).pipelines.get(pipeline_id, lazy=True)
        return [Job(id=j.id, name=j.name, stage=j.stage, status=j.status,
                    failure_reason=getattr(j, "failure_reason", None), allow_failure=bool(getattr(j, "allow_failure", False)),
                    web_url=getattr(j, "web_url", "")) for j in pipeline.jobs.list(iterator=True)]

    def get_job_log(self, project_id: int, job_id: int) -> str:
        raw = self.gl.projects.get(project_id, lazy=True).jobs.get(job_id, lazy=True).trace()
        return clean_job_log(raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw))

    def retry_job(self, project_id: int, job_id: int) -> None:
        self.gl.projects.get(project_id, lazy=True).jobs.get(job_id, lazy=True).retry()


class _ReviewMixin(_FollowUpMixin):
    gl: gitlab.Gitlab
    config: Config

    def _mr(self, mr: MergeRequest) -> Any:
        return self.gl.projects.get(mr.project_id, lazy=True).mergerequests.get(mr.iid, lazy=True)

    def _to_mr(self, obj: Any) -> MergeRequest:
        author = getattr(obj, "author", None) or {}
        pipe = getattr(obj, "head_pipeline", None) or None
        pipeline = None
        if isinstance(pipe, dict) and pipe.get("id"):
            pipeline = _to_pipeline(pipe)
        draft = getattr(obj, "draft", None)
        if draft is None:
            draft = getattr(obj, "work_in_progress", False)
        return MergeRequest(
            project_id=int(obj.project_id),
            project_path=_project_path_from_issue(obj, "!", "/-/merge_requests/"),
            iid=int(obj.iid),
            title=obj.title or "",
            description=getattr(obj, "description", None) or "",
            labels=list(getattr(obj, "labels", []) or []),
            web_url=getattr(obj, "web_url", ""),
            author_id=int(author.get("id", 0) or 0),
            author_username=author.get("username", ""),
            source_branch=obj.source_branch,
            target_branch=obj.target_branch,
            sha=getattr(obj, "sha", "") or "",
            draft=bool(draft),
            source_project_id=getattr(obj, "source_project_id", None),
            updated_at=getattr(obj, "updated_at", "") or "",
            merged_at=getattr(obj, "merged_at", "") or "",
            head_pipeline=pipeline,
            diff_refs=getattr(obj, "diff_refs", None) or None,
            has_conflicts=getattr(obj, "has_conflicts", None) is True,
        )

    def list_open_merge_requests(self, project: str | int | None = None) -> list[MergeRequest]:
        if project is not None:
            objs = list(self.gl.projects.get(project, lazy=True).mergerequests.list(
                state="opened", iterator=True, order_by="updated_at", sort="desc"))
            return [self._to_mr(o) for o in objs]
        selected = self.config.selection.projects
        objs: list[Any] = []
        if selected:
            for ref in selected:
                try:
                    objs += list(self.gl.projects.get(ref, lazy=True).mergerequests.list(
                        state="opened", iterator=True, order_by="updated_at", sort="desc"))
                except Exception:
                    if len(selected) == 1:
                        raise
                    log.warning("Could not list open merge requests for %s; skipping", ref, exc_info=True)
        else:
            # scope=all: every open MR the agent user can see.
            objs = list(self.gl.mergerequests.list(
                scope="all", state="opened", iterator=True, order_by="updated_at", sort="desc"))
        return [self._to_mr(o) for o in objs]

    def list_merged_merge_requests(self, project: str | None = None, since: str | None = None,
                                   limit: int = 100, state: str = "merged") -> list[MergeRequest]:
        params: dict[str, Any] = {"state": state, "iterator": True, "order_by": "updated_at", "sort": "desc"}
        if since:
            params["updated_after"] = since
        found: list[MergeRequest] = []
        sources: list[str | int | None] = [project] if project else (list(self.config.selection.projects) or [None])
        for ref in sources:
            try:
                listing = (self.gl.projects.get(ref, lazy=True).mergerequests.list(**params) if ref
                           else self.gl.mergerequests.list(scope="all", **params))
                taken = 0
                for obj in listing:
                    found.append(self._to_mr(obj))
                    taken += 1
                    if taken >= limit:
                        break
            except Exception:
                if len(sources) == 1:
                    raise
                log.warning("Could not list %s merge requests for %s; skipping", state, ref, exc_info=True)
        if len(sources) > 1:
            found.sort(key=lambda m: m.updated_at or "", reverse=True)
        return found[:limit]

    def mr_diff_text(self, mr: MergeRequest, max_chars: int = 200_000) -> str:
        """The merge request's diff as unified-diff text (from GitLab's stored changes; no clone needed)."""
        data = self._mr(mr).changes()
        out, size = [], 0
        for c in (data.get("changes") if isinstance(data, dict) else None) or []:
            chunk = f"diff --git a/{c.get('old_path')} b/{c.get('new_path')}\n{c.get('diff') or ''}"
            out.append(chunk)
            size += len(chunk)
            if size > max_chars:
                break
        return "\n".join(out)[:max_chars]

    def get_merge_request(self, project: str | int, iid: int) -> MergeRequest:
        return self._to_mr(self.gl.projects.get(project, lazy=True).mergerequests.get(iid))

    def load_mr_notes(self, mr: MergeRequest) -> list[Note]:
        notes = []
        for n in self._mr(mr).notes.list(iterator=True, sort="asc", order_by="created_at"):
            if getattr(n, "system", False):
                continue
            author = getattr(n, "author", None) or {}
            notes.append(Note(author_username=author.get("username", ""), body=n.body or "", created_at=n.created_at))
        return notes

    def comment_mr(self, mr: MergeRequest, body: str) -> None:
        self._mr(mr).notes.create({"body": body})

    def create_mr_discussion(self, mr: MergeRequest, body: str, position: dict[str, Any]) -> None:
        self._mr(mr).discussions.create({"body": body, "position": position})

    def approve_mr(self, mr: MergeRequest, sha: str) -> None:
        # Passing sha makes GitLab reject the approval if the MR moved on since we reviewed it.
        self._mr(mr).approve(sha=sha)

    def unapprove_mr(self, mr: MergeRequest) -> None:
        self._mr(mr).unapprove()

    def mr_approved_by(self, mr: MergeRequest) -> list[int]:
        approvals = self._mr(mr).approvals.get()
        return [int(a["user"]["id"]) for a in (getattr(approvals, "approved_by", None) or []) if a.get("user")]

    def add_mr_reviewers(self, mr: MergeRequest, usernames: list[str]) -> list[str]:
        """Add users as reviewers (keeping existing ones). Returns the usernames that were added."""
        obj = self.gl.projects.get(mr.project_id, lazy=True).mergerequests.get(mr.iid)
        existing = [int(r["id"]) for r in (getattr(obj, "reviewers", None) or [])]
        added, ids = [], list(existing)
        for name in usernames:
            name = name.lstrip("@")
            users = self.gl.users.list(username=name)
            if not users:
                log.warning("Reviewer %s not found", name)
                continue
            if users[0].id not in ids:
                ids.append(users[0].id)
                added.append(name)
        if added:
            self.gl.projects.get(mr.project_id, lazy=True).mergerequests.update(mr.iid, {"reviewer_ids": ids})
        return added

    def update_mr_labels(self, mr: MergeRequest, add: list[str], remove: list[str]) -> None:
        data: dict[str, str] = {}
        if add:
            data["add_labels"] = ",".join(add)
        if remove:
            data["remove_labels"] = ",".join(remove)
        if data:
            self.gl.projects.get(mr.project_id, lazy=True).mergerequests.update(mr.iid, data)

    def current_labels(self, project_id: int | str, iid: int, kind: str = "merge_request") -> list[str]:
        project = self.gl.projects.get(project_id, lazy=True)
        obj = project.mergerequests.get(iid) if kind == "merge_request" else project.issues.get(iid)
        return list(obj.labels or [])

    def update_mr_description(self, mr: MergeRequest, description: str) -> None:
        self.gl.projects.get(mr.project_id, lazy=True).mergerequests.update(mr.iid, {"description": description})

    def mark_mr_ready(self, mr: MergeRequest) -> str:
        title = strip_draft_prefix(mr.title)
        self.gl.projects.get(mr.project_id, lazy=True).mergerequests.update(mr.iid, {"title": title})
        return title


_DRAFT_PREFIX_RX = re.compile(r"^\s*(?:\[draft\]|\(draft\)|draft:|draft\s+-|\[wip\]|\(wip\)|wip:)\s*", re.I)


def strip_draft_prefix(title: str) -> str:
    """`Draft: [WIP] Fix x` -> `Fix x`. GitLab derives the draft state from these title prefixes."""
    while True:
        stripped = _DRAFT_PREFIX_RX.sub("", title, count=1)
        if stripped == title or not stripped.strip():
            return title.strip()
        title = stripped


_PROJECT_CACHE_TTL = 600.0


class GitLabForge(_ReviewMixin):
    def __init__(self, config: Config, client: gitlab.Gitlab | None = None):
        import threading

        self.config = config
        self.gl = client or gitlab.Gitlab(
            config.gitlab.url,
            private_token=config.gitlab.token.get_secret_value(),
            ssl_verify=config.gitlab.ssl_verify,
            timeout=config.gitlab.timeout_seconds,
            retry_transient_errors=True,
        )
        self._lock = threading.Lock()
        self._me: AgentUser | None = None
        self._project_cache: dict[int, tuple[float, Any]] = {}

    # ------------------------------------------------------------------ identity
    def whoami(self) -> AgentUser:
        with self._lock:
            if self._me is None:
                self.gl.auth()
                u = self.gl.user
                email = getattr(u, "commit_email", None) or getattr(u, "public_email", None) or getattr(u, "email", None)
                self._me = AgentUser(id=u.id, username=u.username, name=u.name, email=email)
            return self._me

    def git_credentials(self) -> tuple[str, str] | None:
        # GitLab accepts any username with a PAT/project token as the password; "oauth2" is conventional.
        return ("oauth2", self.config.gitlab.token.get_secret_value())

    # ------------------------------------------------------------------ issues
    def _to_issue(self, obj: Any) -> Issue:
        author = getattr(obj, "author", None) or {}
        return Issue(
            project_id=int(obj.project_id),
            project_path=_project_path_from_issue(obj),
            iid=int(obj.iid),
            title=obj.title or "",
            description=getattr(obj, "description", None) or "",
            labels=list(getattr(obj, "labels", []) or []),
            web_url=getattr(obj, "web_url", ""),
            author_id=int(author.get("id", 0) or 0),
            author_username=author.get("username", ""),
            updated_at=getattr(obj, "updated_at", "") or "",
            state=getattr(obj, "state", "opened") or "opened",
            assignees=[a.get("username", "") for a in (getattr(obj, "assignees", None) or []) if isinstance(a, dict)],
            milestone=((getattr(obj, "milestone", None) or {}).get("title", "") or ""),
            confidential=bool(getattr(obj, "confidential", False)),
        )

    def list_assigned_issues(self) -> list[Issue]:
        me = self.whoami()
        issues: list[Issue] = []
        selected = self.config.selection.projects
        if selected:
            for ref in selected:
                try:
                    project = self.gl.projects.get(ref, lazy=True)
                    for obj in project.issues.list(
                        assignee_id=me.id, state="opened", iterator=True, order_by="created_at", sort="asc"
                    ):
                        issues.append(self._to_issue(obj))
                except Exception:
                    if len(selected) == 1:
                        raise
                    log.warning("Could not list assigned issues for %s; skipping", ref, exc_info=True)
        else:
            for obj in self.gl.issues.list(
                scope="assigned_to_me", state="opened", iterator=True, order_by="created_at", sort="asc"
            ):
                issues.append(self._to_issue(obj))
        return issues

    def get_issue(self, project: str | int, iid: int) -> Issue:
        obj = self.gl.projects.get(project, lazy=True).issues.get(iid)
        return self._to_issue(obj)

    def load_notes(self, issue: Issue, limit: int) -> list[Note]:
        lazy_issue = self.gl.projects.get(issue.project_id, lazy=True).issues.get(issue.iid, lazy=True)
        notes: list[Note] = []
        for n in lazy_issue.notes.list(iterator=True, sort="asc", order_by="created_at"):
            if getattr(n, "system", False):
                continue
            author = getattr(n, "author", None) or {}
            notes.append(
                Note(author_username=author.get("username", ""), body=n.body or "", created_at=n.created_at)
            )
        return notes[-limit:] if limit else notes

    # ------------------------------------------------------------------ project manager
    def list_project_issues(self, project: str | int, state: str = "all", limit: int | None = None) -> list[Issue]:
        found = []
        filters: dict[str, Any] = {} if state == "all" else {"state": state}   # no state filter = every issue
        for obj in self.gl.projects.get(project, lazy=True).issues.list(order_by="created_at", sort="asc",
                                                                          iterator=True, **filters):
            found.append(self._to_issue(obj))
            if limit and len(found) >= limit:
                break
        return found

    def create_issue(self, project: str | int, title: str, description: str, labels: list[str],
                     milestone_id: int | None = None, assignee_ids: list[int] | None = None) -> Issue:
        data: dict[str, Any] = {"title": title, "description": description, "labels": ",".join(labels)}
        if milestone_id:
            data["milestone_id"] = milestone_id
        if assignee_ids:
            data["assignee_ids"] = assignee_ids
        return self._to_issue(self.gl.projects.get(project, lazy=True).issues.create(data))

    def update_issue_description(self, issue: Issue, description: str) -> None:
        self.gl.projects.get(issue.project_id, lazy=True).issues.update(issue.iid, {"description": description})
        issue.description = description

    def update_issue_title(self, issue: Issue, title: str) -> None:
        self.gl.projects.get(issue.project_id, lazy=True).issues.update(issue.iid, {"title": title})
        issue.title = title

    def close_issue(self, issue: Issue) -> None:
        self.gl.projects.get(issue.project_id, lazy=True).issues.update(issue.iid, {"state_event": "close"})
        issue.state = "closed"

    def list_milestones(self, project: str | int) -> list[Milestone]:
        return [Milestone(id=int(m.id), iid=int(m.iid), title=m.title or "", description=m.description or "",
                          due_date=getattr(m, "due_date", "") or "", state=getattr(m, "state", "active"))
                for m in self.gl.projects.get(project, lazy=True).milestones.list(state="active", iterator=True)]

    def user_ids(self, usernames: list[str]) -> list[int]:
        ids = []
        for name in usernames:
            found = self.gl.users.list(username=name.lstrip("@"))
            if found:
                ids.append(int(found[0].id))
            else:
                log.warning("No GitLab user named %s", name)
        return ids

    def project_maintainers(self, project: str | int) -> list[tuple[int, str]]:
        """(id, username) of the active members with Maintainer access or higher, including inherited ones."""
        out: list[tuple[int, str]] = []
        for m in self.gl.projects.get(project, lazy=True).members_all.list(iterator=True):
            if int(getattr(m, "access_level", 0) or 0) >= 40 and getattr(m, "state", "active") == "active" \
                    and "_bot" not in (m.username or ""):
                out.append((int(m.id), m.username))
        return out

    def read_repo_file(self, project: str | int, path: str, ref: str) -> str | None:
        """A file's text on a branch, or None when it doesn't exist."""
        try:
            raw = self.gl.projects.get(project, lazy=True).files.raw(file_path=path, ref=ref)
        except gitlab.exceptions.GitlabGetError as exc:
            if getattr(exc, "response_code", None) == 404:
                return None
            raise
        return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)

    def assign_issue(self, issue: Issue, assignee_ids: list[int]) -> None:
        self.gl.projects.get(issue.project_id, lazy=True).issues.update(issue.iid, {"assignee_ids": assignee_ids})

    def update_labels(self, issue: Issue, add: list[str], remove: list[str]) -> None:
        data: dict[str, str] = {}
        if add:
            data["add_labels"] = ",".join(add)
        if remove:
            data["remove_labels"] = ",".join(remove)
        if not data:
            return
        self.gl.projects.get(issue.project_id, lazy=True).issues.update(issue.iid, data)
        kept = [l for l in issue.labels if l not in remove]
        issue.labels = kept + [l for l in add if l not in kept]

    def comment(self, issue: Issue, body: str) -> None:
        self.gl.projects.get(issue.project_id, lazy=True).issues.get(issue.iid, lazy=True).notes.create(
            {"body": body}
        )

    # ------------------------------------------------------------------ repos
    def _project(self, project_id: int) -> Any:
        now = time.monotonic()
        with self._lock:
            cached = self._project_cache.get(project_id)
            if cached and now - cached[0] < _PROJECT_CACHE_TTL:
                return cached[1]
        proj = self.gl.projects.get(project_id)
        with self._lock:
            self._project_cache[project_id] = (now, proj)
        return proj

    def get_repo(self, project_id: int) -> RepoInfo:
        p = self._project(project_id)
        if not getattr(p, "default_branch", None):
            raise ForgeError(f"Project {p.path_with_namespace} has no default branch (empty repository?)")
        return RepoInfo(
            project_id=p.id,
            path_with_namespace=p.path_with_namespace,
            clone_url=p.http_url_to_repo,
            default_branch=p.default_branch,
        )

    def prepare_push_target(self, repo: RepoInfo, mode: str) -> PushTarget:
        if mode == "merge_request":
            return PushTarget(repo.project_id, repo.path_with_namespace, repo.clone_url, is_fork=False)
        if mode != "pull_request":
            raise ForgeError(f"Unknown submission mode {mode!r}")
        fork = self._ensure_fork(repo)
        return PushTarget(fork.id, fork.path_with_namespace, fork.http_url_to_repo, is_fork=True)

    def _ensure_fork(self, repo: RepoInfo) -> Any:
        me = self.whoami()
        namespace = self.config.submission.fork_namespace or me.username
        upstream = self.gl.projects.get(repo.project_id, lazy=True)
        for f in upstream.forks.list(iterator=True):
            ns = (getattr(f, "namespace", None) or {}).get("full_path") or ""
            if ns.lower() == namespace.lower():
                log.debug("Using existing fork %s", f.path_with_namespace)
                return self.gl.projects.get(f.id)
        log.info("Creating fork of %s in namespace %s", repo.path_with_namespace, namespace)
        created = upstream.forks.create({"namespace_path": namespace})
        fork_id = created.id if hasattr(created, "id") else created["id"]
        deadline = time.monotonic() + self.config.submission.fork_timeout_seconds
        while True:
            fork = self.gl.projects.get(fork_id)
            status = getattr(fork, "import_status", "finished")
            if status in ("finished", "none", None):
                return fork
            if status == "failed":
                raise ForgeError(f"Fork creation failed for {repo.path_with_namespace}")
            if time.monotonic() > deadline:
                raise ForgeError(f"Timed out waiting for fork of {repo.path_with_namespace}")
            time.sleep(3)

    # ------------------------------------------------------------------ change requests
    def find_open_change_request(self, repo: RepoInfo, source_branch: str) -> ChangeRequest | None:
        me = self.whoami()
        upstream = self.gl.projects.get(repo.project_id, lazy=True)
        for mr in upstream.mergerequests.list(
            state="opened", source_branch=source_branch, author_id=me.id, iterator=True
        ):
            return ChangeRequest(
                iid=mr.iid, web_url=mr.web_url, source_branch=mr.source_branch,
                target_branch=mr.target_branch, created=False,
            )
        return None

    def branch_had_change_request(self, repo: RepoInfo, source_branch: str) -> bool:
        """Was a merge request from this branch closed or merged? (Then the branch isn't work in progress.)"""
        upstream = self.gl.projects.get(repo.project_id, lazy=True)
        for state in ("closed", "merged"):
            for _ in upstream.mergerequests.list(state=state, source_branch=source_branch, iterator=True):
                return True
        return False

    def create_change_request(
        self, repo: RepoInfo, push_target: PushTarget, spec: ChangeRequestSpec
    ) -> ChangeRequest:
        title = spec.title
        if spec.draft and not title.lower().startswith(("draft:", "[draft]")):
            title = f"Draft: {title}"
        data: dict[str, Any] = {
            "source_branch": spec.source_branch,
            "target_branch": spec.target_branch,
            "title": title,
            "description": spec.description,
            "remove_source_branch": spec.remove_source_branch,
            "squash": spec.squash,
        }
        if spec.labels:
            data["labels"] = ",".join(spec.labels)
        if spec.reviewer_ids:
            data["reviewer_ids"] = spec.reviewer_ids
        if push_target.is_fork:
            data["target_project_id"] = repo.project_id
        source_project = self.gl.projects.get(push_target.project_id, lazy=True)
        try:
            mr = source_project.mergerequests.create(data)
        except gitlab.exceptions.GitlabCreateError as exc:
            # Reviewer assignment may be unavailable (tier/permissions); retry without it.
            if "reviewer" in str(exc).lower() and "reviewer_ids" in data:
                data.pop("reviewer_ids")
                mr = source_project.mergerequests.create(data)
            else:
                raise
        return ChangeRequest(
            iid=mr.iid, web_url=mr.web_url, source_branch=mr.source_branch, target_branch=mr.target_branch
        )


def check_connectivity(forge: GitLabForge) -> AgentUser:
    try:
        return forge.whoami()
    except GitlabGetError as exc:  # pragma: no cover - network specific
        raise ForgeError(f"Unable to authenticate to GitLab: {exc}") from exc
