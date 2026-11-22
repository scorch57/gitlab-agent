"""Git workspace operations with hard guardrails.

The rule this module enforces: the agent never changes a remote except by pushing a
branch whose name starts with the configured prefix. Concretely:

* The model never gets git credentials. Remotes are stored without credentials, and
  only this module's own git invocations get them, through a GIT_ASKPASS helper that
  reads them from a per-process environment variable.
* ``push()`` refuses any branch outside the agent prefix, pushes an explicit refspec
  (``HEAD:refs/heads/<branch>``) to an explicit URL (so a modified ``.git/config``
  can't redirect it), and checks that HEAD still descends from the base commit.
* A ``pre-push`` hook is installed as a second line of defense against pushes from the
  agent's own shell commands.

Server-side protected branches in GitLab remain the authoritative control; see the README.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_ASKPASS_SCRIPT = """#!/bin/sh
case "$1" in
  Username*|username*) printf '%s\\n' "$GITLAB_AGENT_GIT_USERNAME" ;;
  *) printf '%s\\n' "$GITLAB_AGENT_GIT_PASSWORD" ;;
esac
"""

_PRE_PUSH_HOOK = """#!/bin/sh
# Installed by gitlab-agent: only branches under the agent prefix may be pushed.
prefix="refs/heads/{prefix}"
while read local_ref local_sha remote_ref remote_sha; do
  case "$remote_ref" in
    "$prefix"*) ;;
    *) echo "gitlab-agent: refusing to push to $remote_ref (only $prefix* allowed)" >&2; exit 1 ;;
  esac
done
exit 0
"""


_READ_ONLY_HOOK = """#!/bin/sh
# Installed by gitlab-agent: this is a read-only review workspace.
echo "gitlab-agent: pushing is disabled in review workspaces" >&2
exit 1
"""


class GitError(Exception):
    pass


class GuardrailViolation(GitError):
    pass


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "task"


def branch_name_for(prefix: str, iid: int, title: str) -> str:
    return f"{prefix}{iid}-{slugify(title)}"


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "****") if secret else text


@dataclass
class GitIdentity:
    name: str
    email: str


class GitWorkspace:
    def __init__(
        self,
        path: Path,
        *,
        branch_prefix: str,
        identity: GitIdentity,
        credentials: tuple[str, str] | None,
        helper_dir: Path,
        ssl_verify: bool | str = True,
        read_only: bool = False,
    ):
        self.path = Path(path)
        self.read_only = read_only
        self.branch_prefix = branch_prefix
        self.identity = identity
        self._credentials = credentials
        self._ssl_verify = ssl_verify
        self._askpass = self._write_askpass(helper_dir)
        self.branch: str | None = None
        self.base_sha: str | None = None

    # ------------------------------------------------------------------ plumbing
    @staticmethod
    def _write_askpass(helper_dir: Path) -> Path:
        helper_dir.mkdir(parents=True, exist_ok=True)
        path = helper_dir / "git-askpass.sh"
        if not path.exists() or path.read_text() != _ASKPASS_SCRIPT:
            path.write_text(_ASKPASS_SCRIPT)
        path.chmod(stat.S_IRWXU)
        return path

    def _env(self, authenticated: bool) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GITLAB_AGENT_GIT_")}
        env.update(
            GIT_TERMINAL_PROMPT="0",
            GIT_AUTHOR_NAME=self.identity.name,
            GIT_AUTHOR_EMAIL=self.identity.email,
            GIT_COMMITTER_NAME=self.identity.name,
            GIT_COMMITTER_EMAIL=self.identity.email,
        )
        if isinstance(self._ssl_verify, str):
            env["GIT_SSL_CAINFO"] = self._ssl_verify
        elif self._ssl_verify is False:
            env["GIT_SSL_NO_VERIFY"] = "1"
        if authenticated and self._credentials:
            env["GIT_ASKPASS"] = str(self._askpass)
            env["GITLAB_AGENT_GIT_USERNAME"] = self._credentials[0]
            env["GITLAB_AGENT_GIT_PASSWORD"] = self._credentials[1]
        return env

    def git(self, *args: str, authenticated: bool = False, cwd: Path | None = None, check: bool = True) -> str:
        # Disable any credential helper configured on the host so credentials never get cached.
        cmd = ["git", "-c", "credential.helper=", "-c", "core.hooksPath=.git/hooks", *args]
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or self.path),
            env=self._env(authenticated),
            capture_output=True,
            text=True,
        )
        if check and proc.returncode != 0:
            secret = self._credentials[1] if self._credentials else None
            msg = _redact(f"git {' '.join(args[:2])} failed ({proc.returncode}): {proc.stderr.strip()}", secret)
            raise GitError(msg)
        return proc.stdout.strip()

    # ------------------------------------------------------------------ lifecycle
    def clone(self, url: str, branch: str, depth: int | None = None) -> None:
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        args = ["clone", "--branch", branch, "--single-branch", "--no-tags"]
        # Full (or shallow) clone, never a partial/blobless one: a partial clone fetches
        # objects lazily, and the agent's own git commands deliberately have no credentials.
        if depth:
            args += ["--depth", str(depth)]
        args += [url, str(self.path)]
        self.git(*args, authenticated=True, cwd=self.path.parent)
        self.install_guard_hook()
        self.base_sha = self.git("rev-parse", "HEAD")

    def install_guard_hook(self) -> None:
        hooks = self.path / ".git" / "hooks"
        hooks.mkdir(parents=True, exist_ok=True)
        hook = hooks / "pre-push"
        hook.write_text(_READ_ONLY_HOOK if self.read_only else _PRE_PUSH_HOOK.format(prefix=self.branch_prefix))
        hook.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)

    def checkout_merge_request(self, url: str, iid: int, head_sha: str) -> None:
        """Fetch a merge request's head (works for MRs from forks too) and check out ``head_sha``."""
        self.git("fetch", "--no-tags", url, f"refs/merge-requests/{iid}/head", authenticated=True)
        fetched = self.git("rev-parse", "FETCH_HEAD")
        if fetched != head_sha:
            raise GitError(f"Merge request head moved during review (expected {head_sha[:12]}, got {fetched[:12]})")
        self.git("checkout", "--detach", head_sha)

    def adopt_branch(self, name: str) -> None:
        """Continue work on an existing agent branch that was cloned with ``clone(url, name)``."""
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: branches can't be adopted for pushing")
        self._assert_agent_branch(name)
        current = self.current_branch()
        if current != name:
            raise GuardrailViolation(f"Cloned branch is {current!r}, expected {name!r}")
        self.branch = name

    def create_branch(self, name: str) -> None:
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: branches can't be created")
        self._assert_agent_branch(name)
        self.git("checkout", "-B", name)
        self.branch = name

    # ------------------------------------------------------------------ inspection
    def current_branch(self) -> str:
        return self.git("rev-parse", "--abbrev-ref", "HEAD")

    def has_uncommitted_changes(self) -> bool:
        return bool(self.git("status", "--porcelain"))

    def changed_files(self) -> list[str]:
        """Files changed relative to the base commit, including uncommitted/untracked."""
        files: set[str] = set()
        if self.base_sha:
            out = self.git("diff", "--name-only", self.base_sha)
            files.update(l for l in out.splitlines() if l)
        # (Not `git status --porcelain`: its output is stripped, which would cut the first character off
        # the first entry when it starts with a space.)
        files.update(l for l in self.git("diff", "--name-only", "HEAD").splitlines() if l)
        files.update(l for l in self.git("ls-files", "--others", "--exclude-standard").splitlines() if l)
        return sorted(files)

    def changes_against(self, url: str, target_branch: str) -> list[tuple[str, str]] | None:
        """(status, path) for every file the branch changes compared with `target_branch`, from the commits as
        they are (not the working tree). None if the comparison isn't possible (e.g. a shallow clone)."""
        try:
            self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
            base = self.git("merge-base", "refs/agent/target", "HEAD")
            out = self.git("diff", "--name-status", "--no-renames", base, "HEAD")
        except GitError:
            return None
        return [tuple(l.split("\t", 1)) for l in out.splitlines() if "\t" in l]  # type: ignore[misc]

    def merge_base_with(self, url: str, target_branch: str) -> str | None:
        """The commit this branch forked from `target_branch` (fetched from `url`), or None if unknown."""
        try:
            self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
            return self.git("merge-base", "refs/agent/target", "HEAD")
        except GitError:
            return None

    def changes_since(self, base: str) -> list[tuple[str, str]]:
        """(status, path) of files that differ from `base` in the working tree, including new untracked files."""
        out = self.git("diff", "--name-status", "--no-renames", base)
        changes = [tuple(l.split("\t", 1)) for l in out.splitlines() if "\t" in l]
        changes += [("A", l) for l in self.git("ls-files", "--others", "--exclude-standard").splitlines() if l]
        return changes  # type: ignore[return-value]

    def read_at(self, ref: str, path: str) -> str | None:
        try:
            return self.git("show", f"{ref}:{path}")
        except GitError:
            return None

    def protected_test_changes(self, base: str, patterns: list[str]) -> list[Any]:
        from .agent.test_guard import protected_test_changes
        return protected_test_changes(self.path, self.changes_since(base), lambda p: self.read_at(base, p), patterns)

    def diff_stat(self) -> str:
        return self.git("diff", "--stat", self.base_sha or "HEAD") if self.base_sha else ""

    # ------------------------------------------------------------------ mutation
    def revert_paths(self, patterns: list[str]) -> list[str]:
        """Undo changes to files matching any glob pattern. Returns the reverted paths."""
        if not patterns:
            return []
        reverted = []
        for f in self.changed_files():
            if any(fnmatch.fnmatch(f, p) for p in patterns):
                exists_in_base = (
                    subprocess.run(
                        ["git", "cat-file", "-e", f"{self.base_sha}:{f}"], cwd=self.path, capture_output=True
                    ).returncode
                    == 0
                )
                if exists_in_base:
                    self.git("checkout", self.base_sha or "HEAD", "--", f)
                else:
                    self.git("rm", "-rf", "--cached", "--ignore-unmatch", "--", f)
                    target = self.path / f
                    if target.is_file() or target.is_symlink():
                        target.unlink()
                reverted.append(f)
        return reverted

    def commit_all(self, message: str) -> str | None:
        """Stage and commit everything. Returns new HEAD sha, or None if nothing to commit."""
        self.git("add", "-A")
        if not self.git("status", "--porcelain"):
            return None
        self.git("commit", "--no-verify", "-m", message)
        return self.git("rev-parse", "HEAD")

    def has_commits_since_base(self) -> bool:
        if not self.base_sha:
            return False
        return self.git("rev-list", "--count", f"{self.base_sha}..HEAD") != "0"

    # ------------------------------------------------------------------ guardrails + push
    def _assert_agent_branch(self, name: str) -> None:
        if not name.startswith(self.branch_prefix) or name == self.branch_prefix:
            raise GuardrailViolation(f"Branch {name!r} is outside the agent prefix {self.branch_prefix!r}")
        if ".." in name or name.endswith((".lock", "/")) or re.search(r"[\s~^:?*\[\\]", name):
            raise GuardrailViolation(f"Branch name {name!r} is not a safe ref name")

    def verify_before_push(self) -> None:
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: pushing is disabled")
        if not self.branch:
            raise GuardrailViolation("No agent branch was created for this workspace")
        self._assert_agent_branch(self.branch)
        current = self.current_branch()
        if current != self.branch:
            raise GuardrailViolation(f"HEAD is on {current!r}, expected agent branch {self.branch!r}")
        if self.base_sha:
            rc = subprocess.run(
                ["git", "merge-base", "--is-ancestor", self.base_sha, "HEAD"], cwd=self.path, capture_output=True
            ).returncode
            if rc != 0:
                raise GuardrailViolation("HEAD no longer descends from the base commit; refusing to push")

    def push(self, url: str, *, force: bool = True) -> None:
        """Push HEAD to the agent branch.

        ``force=True`` (new work) may replace a stale branch left by an earlier failed attempt;
        it's limited to the agent's own prefixed branch. ``force=False`` (follow-up commits on an
        open merge request) only fast-forwards, so it never discards commits someone else pushed.
        """
        self.verify_before_push()
        assert self.branch is not None
        # Re-install the hook in case the agent removed it, then push an explicit refspec
        # to an explicit URL.
        self.install_guard_hook()
        refspec = f"{'+' if force else ''}HEAD:refs/heads/{self.branch}"
        self.git("push", "--porcelain", url, refspec, authenticated=True)
        log.info("Pushed %s", self.branch)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
