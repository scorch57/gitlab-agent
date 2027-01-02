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


_REJECTED_RX = re.compile(r"rejected|non-fast-forward|fetch first|stale info", re.I)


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
        self.pushed_sha: str | None = None   # where unsaved work starts: the last commit pushed, or what the run resumed from
        self._rebase: tuple[str, str, str] = ('', '', '')    # (old tip, target, start) while one is in progress
        self.replaces: str | None = None     # after a rebase: the commit the remote branch must still be at to be replaced

    # ------------------------------------------------------------------ plumbing
    @staticmethod
    def _write_askpass(helper_dir: Path) -> Path:
        helper_dir.mkdir(parents=True, exist_ok=True)
        path = helper_dir / "git-askpass.sh"
        try:
            if path.exists() and not path.is_symlink() and path.read_text() == _ASKPASS_SCRIPT:
                path.chmod(stat.S_IRWXU)
                return path
        except OSError:
            pass
        tmp = helper_dir / f".git-askpass.{os.getpid()}.{id(helper_dir)}.tmp"
        tmp.write_text(_ASKPASS_SCRIPT)
        tmp.chmod(stat.S_IRWXU)
        os.replace(tmp, path)
        return path

    _UNSAFE_CONFIG_RX = re.compile(
        r"(?im)^\s*(?:insteadOf|pushInsteadOf|fsmonitor|sshCommand|gitProxy|uploadpack|receivepack|"
        r"hooksPath|extraHeader|askPass)\s*="
    )

    def _assert_safe_git_config(self, cwd: Path) -> None:
        """Refuse authenticated git calls if untrusted repo code tampered with .git/config."""
        cfg = cwd / ".git" / "config"
        if cfg.is_symlink():
            raise GuardrailViolation("Refusing authenticated git operation: .git/config is a symlink")
        if cfg.is_file():
            text = cfg.read_text(errors="replace")
            if m := self._UNSAFE_CONFIG_RX.search(text):
                raise GuardrailViolation(f"Refusing authenticated git operation: unsafe .git/config entry ({m.group(0).strip()})")
            if re.search(r'(?im)^\s*\[\s*(?:url|credential|include|includeIf)\b', text):
                raise GuardrailViolation("Refusing authenticated git operation: untrusted section in .git/config")
            if re.search(r'(?im)^\s*proxy\s*=', text):
                raise GuardrailViolation("Refusing authenticated git operation: proxy override in .git/config")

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
        target_cwd = cwd or self.path
        if authenticated:
            self._assert_safe_git_config(target_cwd)
            # Never execute repo-writable hooks (e.g. reference-transaction) with credentials in env;
            # push guardrails are enforced in Python by verify_before_push() / _assert_agent_branch().
            hooks_path = "/dev/null"
        else:
            hooks_path = ".git/hooks"
        # Disable any credential helper or fsmonitor configured on the host or repo.
        cmd = ["git", "-c", "credential.helper=", "-c", "core.fsmonitor=false", "-c", f"core.hooksPath={hooks_path}", *args]
        proc = subprocess.run(
            cmd,
            cwd=str(target_cwd),
            env=self._env(authenticated),
            capture_output=True,
            text=True,
        )
        if check and proc.returncode != 0:
            secret = self._credentials[1] if self._credentials else None
            msg = _redact(f"git {' '.join(args[:2])} failed ({proc.returncode}): {proc.stderr.strip()}", secret)
            raise GitError(msg)
        return proc.stdout.strip()

    def patch(self, base: str, ref: str) -> bytes:
        """The diff between two commits exactly as git wrote it. `git()` trims its output and converts line endings; a patch
        whose last context line is blank, or that has CRLF lines, no longer applies after that."""
        proc = subprocess.run(["git", "diff", "--binary", "--no-color", "--no-ext-diff", base, ref], cwd=str(self.path),
                              env=self._env(False), capture_output=True)
        if proc.returncode != 0:
            raise GitError(f"git diff failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
        return proc.stdout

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
        if hook.is_symlink():
            hook.unlink()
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
            out = self.git("-c", "core.quotePath=false", "diff", "--name-only", self.base_sha)
            files.update(l for l in out.splitlines() if l)
        # (Not `git status --porcelain`: its output is stripped, which would cut the first character off
        # the first entry when it starts with a space.)
        files.update(l for l in self.git("-c", "core.quotePath=false", "diff", "--name-only", "HEAD").splitlines() if l)
        files.update(l for l in self.git("-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard").splitlines() if l)
        return sorted(files)

    def changes_against(self, url: str, target_branch: str) -> list[tuple[str, str]] | None:
        """(status, path) for every file the branch changes compared with `target_branch`, from the commits as
        they are (not the working tree). None if the comparison isn't possible (e.g. a shallow clone)."""
        try:
            self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
            base = self.git("merge-base", "refs/agent/target", "HEAD")
            out = self.git("-c", "core.quotePath=false", "diff", "--name-status", "--no-renames", base, "HEAD")
        except GitError:
            return None
        return [tuple(l.split("\t", 1)) for l in out.splitlines() if "\t" in l]  # type: ignore[misc]

    def line_count(self, path: str) -> int | None:
        """Number of lines of a text file in the working tree, or None if there is no such file."""
        target = (self.path / path).resolve()
        if not target.is_relative_to(self.path.resolve()) or not target.is_file():
            return None
        return len(target.read_text(errors="replace").splitlines())

    def missing_from(self, url: str, target_branch: str) -> list[str]:
        """Commits of `target_branch` (fetched from `url`) that this branch doesn't have yet, newest first."""
        self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
        return self.git("log", "--no-merges", "--format=%h %s", "HEAD..refs/agent/target").splitlines()

    def merge_target(self, target_branch: str) -> list[str]:
        """Merge the commits `missing_from` fetched into this branch as a merge commit. Returns the files that conflict;
        then the merge is still in progress: end it with `finish_merge` or `abort_merge`."""
        try:
            self.git("-c", "merge.conflictStyle=diff3", "merge", "--no-ff", "--no-verify", "-m",
                     f"Merge branch '{target_branch}' into {self.branch}", "refs/agent/target")
            return []
        except GitError:
            files = self.git("diff", "--name-only", "--diff-filter=U").splitlines()
            if not files:           # not a conflict, e.g. no common history in a shallow clone
                self.abort_merge()
                raise
            return files

    def catch_up(self, ref: str, name: str) -> int:
        """Merge what `ref` (branch `name`, already fetched) has and this branch hasn't, if that works without conflicts.
        Returns the number of commits taken over; 0 leaves the branch as it was."""
        new = int(self.git("rev-list", "--count", "--no-merges", f"HEAD..{ref}"))
        if not new:
            return 0
        self.git("update-ref", "refs/agent/target", ref)
        try:
            if files := self.merge_target(name):
                self.abort_merge()
                log.info("%s has %d newer commit(s) that conflict in %s; continuing without them", name, new, ", ".join(files))
                return 0
        except GitError:
            log.warning("Could not merge the newer commits of %s; continuing without them", name, exc_info=True)
            self.abort_merge()
            return 0
        self.base_sha = self.git("merge-base", ref, "HEAD")
        return new

    def merging(self) -> bool:
        return (self.path / ".git" / "MERGE_HEAD").exists()

    def abort_merge(self) -> None:
        """Drop a merge in progress with everything in the working tree, also what was edited to resolve it."""
        if self.merging():
            self.git("reset", "-q", "--hard", "HEAD")
            self.git("clean", "-fdq")

    def finish_merge(self, target_branch: str) -> str:
        """Commit the resolved merge. Returns its sha."""
        self.git("add", "-A")
        self.git("commit", "--no-verify", "-m", f"Merge branch '{target_branch}' into {self.branch}")
        self.git("merge-base", "--is-ancestor", "refs/agent/target", "HEAD")     # raises unless it really is that merge
        return self.git("rev-parse", "HEAD")

    # ------------------------------------------------------------------ rebase
    def own_work_start(self, url: str, target_branch: str, merged: list[int]) -> tuple[str, int | None]:
        """(commit after which this branch's own work starts, the merge request below it or None).

        Usually that is where the branch left `target_branch`. If it was stacked on a merge request that has been merged since
        (one of `merged`), it is the last commit taken from that one: after a squash merge the target has the same work as a
        different commit, so git alone would count the lower merge request's commits as this one's."""
        self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
        best, below = self.git("merge-base", "refs/agent/target", "HEAD"), None
        left = int(self.git("rev-list", "--count", f"{best}..HEAD"))
        for iid in merged:
            try:
                self.git("fetch", "--no-tags", url, f"+refs/merge-requests/{iid}/head:refs/agent/below", authenticated=True)
                start = self.git("merge-base", "refs/agent/below", "HEAD")
            except GitError:
                continue                        # no longer there, or no common history
            n = int(self.git("rev-list", "--count", f"{start}..HEAD"))
            if n < left:
                best, left, below = start, n, iid
        return best, below

    def start_rebase(self, start: str, target_branch: str) -> list[str]:
        """Put what this branch changed since `start` on top of the target (fetched by `own_work_start`). Returns the files
        that conflict; then a merge is in progress. End it with `finish_rebase` or `abort_rebase`.

        Both sides are first written as one commit on `start`, so git compares them with what they really have in common."""
        old, onto = self.git("rev-parse", "HEAD"), self.git("rev-parse", "refs/agent/target")
        ours = self.git("commit-tree", "HEAD^{tree}", "-p", start, "-m", f"{self.branch}")
        theirs = self.git("commit-tree", f"{onto}^{{tree}}", "-p", start, "-m", target_branch)
        self._rebase = (old, onto, start)
        self.git("update-ref", "refs/agent/target", theirs)
        try:
            self.git("reset", "-q", "--hard", ours)
            return self.merge_target(target_branch)
        except GitError:
            self.abort_rebase()
            raise

    def finish_rebase(self, message: str) -> bool:
        """Commit the result on the target; `push` then replaces the branch. The branch's own commits are kept if replaying
        them gives the same files, otherwise the result is one commit. False if nothing of its own is left."""
        old, onto, start = self._rebase
        if not old or not onto:
            raise GitError("finish_rebase called without an active rebase")
        resolved = self.merging()
        if resolved:
            self.git("add", "-A")
            self.git("commit", "--no-verify", "-m", "rebase")
        tree = self.git("rev-parse", "HEAD^{tree}")
        self.git("update-ref", "refs/agent/target", onto)
        if tree == self.git("rev-parse", f"{onto}^{{tree}}"):
            self.abort_rebase()
            return False
        kept = False
        if not resolved:
            self.git("reset", "-q", "--hard", old)
            proc = subprocess.run(["git", "-c", "core.hooksPath=.git/hooks", "rebase", "--onto", onto, start],
                                  cwd=self.path, env=self._env(False), capture_output=True, text=True)
            if proc.returncode != 0:
                self.git("rebase", "--abort", check=False)
            kept = proc.returncode == 0 and self.git("rev-parse", "HEAD^{tree}") == tree
        if not kept:
            self.git("reset", "-q", "--hard", self.git("commit-tree", tree, "-p", onto, "-m", message))
        self.base_sha, self.replaces = onto, old
        self._rebase = ("", "", "")
        return True

    def abort_rebase(self) -> None:
        """Back to the branch as it was before `start_rebase`."""
        old, onto, _start = self._rebase
        self._rebase = ("", "", "")
        self.abort_merge()
        if onto:
            self.git("update-ref", "refs/agent/target", onto)
        if old:
            self.git("reset", "-q", "--hard", old)
            self.git("clean", "-fdq")

    def merge_base_with(self, url: str, target_branch: str) -> str | None:
        """The commit this branch forked from `target_branch` (fetched from `url`), or None if unknown."""
        try:
            self.git("fetch", "--no-tags", url, f"+refs/heads/{target_branch}:refs/agent/target", authenticated=True)
            return self.git("merge-base", "refs/agent/target", "HEAD")
        except GitError:
            return None

    def changes_since(self, base: str) -> list[tuple[str, str]]:
        """(status, path) of files that differ from `base` in the working tree, including new untracked files."""
        out = self.git("-c", "core.quotePath=false", "diff", "--name-status", "--no-renames", base)
        changes = [tuple(l.split("\t", 1)) for l in out.splitlines() if "\t" in l]
        changes += [("A", l) for l in self.git("-c", "core.quotePath=false", "ls-files", "--others", "--exclude-standard").splitlines() if l]
        return changes  # type: ignore[return-value]

    def read_at(self, ref: str, path: str) -> str | None:
        proc = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "show", f"{ref}:{path}"],
            cwd=str(self.path),
            env=self._env(False),
            capture_output=True,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", "replace")

    # Set by the worker while a maintainer's permission to adapt existing tests is in force (see test_guard).
    test_permission: Any = None

    def protected_test_changes(self, base: str, patterns: list[str], additive: bool = False,
                               permitted_out: list | None = None) -> list[Any]:
        from .agent.test_guard import protected_test_changes
        return protected_test_changes(self.path, self.changes_since(base), lambda p: self.read_at(base, p), patterns,
                                      additive=additive, permit=self.test_permission, permitted_out=permitted_out)

    def restore_protected_tests(self, base: str, patterns: list[str], additive: bool = False) -> list[str]:
        """Put existing tests that were removed or changed back as they are on `base` (see test_guard)."""
        from .agent.test_guard import restore_protected_tests
        return restore_protected_tests(self.path, self.changes_since(base), lambda p: self.read_at(base, p), patterns,
                                       additive=additive, permit=self.test_permission)

    def diff_stat(self) -> str:
        return self.git("diff", "--stat", self.base_sha or "HEAD") if self.base_sha else ""

    # ------------------------------------------------------------------ mutation
    def revert_paths(self, patterns: list[str]) -> list[str]:
        """Undo changes to files matching any glob pattern. Returns the reverted paths."""
        if not patterns:
            return []
        reverted = []
        base = self.base_sha or "HEAD"
        for f in self.changed_files():
            if any(fnmatch.fnmatch(f, p) for p in patterns):
                exists_in_base = (
                    subprocess.run(
                        ["git", "cat-file", "-e", f"{base}:{f}"], cwd=self.path, capture_output=True
                    ).returncode
                    == 0
                )
                target = self.path / f
                if exists_in_base:
                    if target.is_dir() and not target.is_symlink():
                        shutil.rmtree(target)
                    self.git("checkout", base, "--", f)
                else:
                    self.git("rm", "-rf", "--cached", "--ignore-unmatch", "--", f)
                    if target.is_dir() and not target.is_symlink():
                        shutil.rmtree(target)
                    elif target.is_file() or target.is_symlink():
                        target.unlink()
                reverted.append(f)
        return reverted

    def commit_all(self, message: str) -> str | None:
        """Stage and commit everything. Returns new HEAD sha, or None if nothing to commit."""
        self.git("add", "-A")
        # Check staged index rather than status --porcelain so dirty submodules don't make git commit fail.
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=self.path, capture_output=True).returncode == 0:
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

    def push(self, url: str, *, force: bool = True, rebase_on_reject: bool = False) -> str | None:
        """Push HEAD to the agent branch.

        ``force=True`` (new work) may replace a stale branch left by an earlier failed attempt;
        it's limited to the agent's own prefixed branch. ``force=False`` only fast-forwards, so it
        never discards commits someone else pushed. With ``rebase_on_reject``, a fast-forward push
        that is rejected because the branch moved on the remote fetches the remote branch, replays
        this run's new commits on top of it and pushes again; if they conflict, nothing is pushed
        and GitError is raised. Returns a description of what was replayed, or None.

        After a rebase the branch has to be replaced, which is only done while it is still at the commit
        that was rebased (``replaces``): commits pushed meanwhile make the push fail instead.
        """
        self.verify_before_push()
        assert self.branch is not None
        # Re-install the hook in case the agent removed it, then push an explicit refspec
        # to an explicit URL.
        self.install_guard_hook()
        refspec = f"{'+' if force else ''}HEAD:refs/heads/{self.branch}"
        lease = [f"--force-with-lease=refs/heads/{self.branch}:{self.replaces}"] if self.replaces and not force else []
        try:
            self.git("push", "--porcelain", *lease, url, refspec, authenticated=True)
        except GitError as exc:
            if force or lease or not rebase_on_reject or not _REJECTED_RX.search(str(exc)):
                raise
            prev_head = self.git("rev-parse", "HEAD")
            note = self.rebase_onto_remote(url, self.branch)
            try:
                self.verify_before_push()
                self.git("push", "--porcelain", url, refspec, authenticated=True)
            except Exception:
                self.git("reset", "-q", "--hard", prev_head, check=False)
                raise
            self.pushed_sha = self.git("rev-parse", "HEAD")
            log.info("Pushed %s after replaying onto the remote branch (%s)", self.branch, note)
            return note
        self.pushed_sha, self.replaces = self.git("rev-parse", "HEAD"), None
        log.info("Pushed %s", self.branch)
        return None

    def rebase_onto_remote(self, url: str, branch: str) -> str:
        """Replay local commits that aren't on the remote `branch` onto its current tip."""
        self.git("fetch", "--no-tags", url, f"+refs/heads/{branch}:refs/agent/remote", authenticated=True)
        theirs = self.git("log", "--format=%h %an: %s", "HEAD..refs/agent/remote").splitlines()
        has_merges = bool(self.git("rev-list", "--merges", "refs/agent/remote..HEAD", check=False))
        rebase_args = ["rebase", "--rebase-merges", "refs/agent/remote"] if has_merges else ["rebase", "refs/agent/remote"]
        proc = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *rebase_args],
                              cwd=self.path, env=self._env(False), capture_output=True, text=True)
        if proc.returncode != 0:
            self.git("rebase", "--abort", check=False)
            raise GitError(f"{branch} changed on the remote while I was working ({len(theirs)} new commit(s): "
                           f"{'; '.join(theirs[:5])}) and my commits conflict with them, so I didn't push.")
        return f"replayed onto {len(theirs)} new remote commit(s): " + "; ".join(theirs[:5])

    # ------------------------------------------------------------------ remote branches (progress, resume)
    def remote_sha(self, url: str, branch: str) -> str | None:
        """The tip of `branch` on the remote, or None if it doesn't exist. Works before cloning."""
        cwd = self.path if (self.path / ".git").exists() else self.path.parent
        cwd.mkdir(parents=True, exist_ok=True)
        out = self.git("ls-remote", "--heads", url, f"refs/heads/{branch}", authenticated=True, cwd=cwd)
        for line in out.splitlines():
            sha, _, ref = line.partition("\t")
            if ref.strip() == f"refs/heads/{branch}":
                return sha.strip()
        return None

    def fetch_ref(self, url: str, branch: str, local_ref: str) -> str:
        self.git("fetch", "--no-tags", url, f"+refs/heads/{branch}:{local_ref}", authenticated=True)
        return self.git("rev-parse", local_ref)

    def resume_branch(self, url: str, name: str, target_ref: str) -> str:
        """Continue on the existing remote agent branch `name` (cloned workspace on the target branch):
        check it out with its commits and make the base the commit it forked from the target.
        Returns the base sha."""
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: branches can't be resumed for pushing")
        self._assert_agent_branch(name)
        tip = self.fetch_ref(url, name, "refs/agent/resume")
        base = self.git("merge-base", target_ref, tip, check=False)
        if not base and (self.path / ".git" / "shallow").exists():
            self.git("fetch", "--no-tags", "--unshallow", "origin", authenticated=True, check=False)
            base = self.git("merge-base", target_ref, tip, check=False)
        if not base:
            raise GitError(f"Can't find where {name} forked from the target branch")
        self.git("checkout", "-B", name, tip)
        self.branch = name
        self.base_sha = base
        return base

    def push_progress(self, url: str, branch: str, *, skip_ci: bool = True) -> None:
        """Push HEAD to a separate agent branch (unfinished work), replacing what was there."""
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: pushing is disabled")
        self._assert_agent_branch(branch)
        self.install_guard_hook()
        args = ["push", "--porcelain"] + (["-o", "ci.skip"] if skip_ci else []) + [url, f"+HEAD:refs/heads/{branch}"]
        try:
            self.git(*args, authenticated=True)
        except GitError as exc:
            if not (skip_ci and "push options" in str(exc)):
                raise
            self.git("push", "--porcelain", url, f"+HEAD:refs/heads/{branch}", authenticated=True)
        log.info("Saved unfinished work to %s", branch)

    def delete_remote_branch(self, url: str, branch: str) -> None:
        if self.read_only:
            raise GuardrailViolation("Read-only workspace: pushing is disabled")
        self._assert_agent_branch(branch)
        self.install_guard_hook()
        self.git("push", "--porcelain", url, f":refs/heads/{branch}", authenticated=True)

    def cleanup(self) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
