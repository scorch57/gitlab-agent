"""Unfinished work: save it when a run fails, and pick it up again on the next attempt.

When a developer run fails, gives up, runs out of budget or is interrupted, its uncommitted and unpushed
changes would otherwise be thrown away with the workspace. ``ProgressKeeper.save`` commits them as one WIP
commit on top of the run's base and pushes that to a separate agent branch (``<prefix>wip/issue-<iid>`` or
``<prefix>wip/mr-<iid>``), never to a branch that has a merge request, so nothing unverified reaches a review.
A copy is also kept as a patch under ``<state_dir>/progress``, for when GitLab itself was the problem.

The next attempt calls ``ProgressKeeper.restore`` after it has checked out the current remote branch: the
saved changes are re-applied as uncommitted changes (three-way, so they survive new commits on the branch),
and the model is told what was restored and what changed on the remote since. When the work is finally
submitted, ``clear`` deletes the WIP branch and the patch.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from typing import Any
from urllib.parse import urlparse

from . import best_state
from .git_ops import GitError, GitIdentity, GitWorkspace

log = logging.getLogger(__name__)

MAX_DIFF_CHARS = 12_000
BASE_TRAILER = "Progress-Base"
BEST_TRAILER = "Progress-Best"       # test and check counts of the best state; "earlier": it is the commit before this one
_BEST_RX = re.compile(rf"^{BEST_TRAILER}: (\d+ \d+ \d+)( earlier)?$", re.M)
RESTORED_WORK = "have been re-applied to the working tree"      # in the task of an attempt that continues saved work
_BASE_RX = re.compile(rf"^{BASE_TRAILER}: ([0-9a-f]{{7,40}})$", re.M)


def gutted(gw: GitWorkspace) -> list[str]:
    """Committed files that the uncommitted changes took most lines from."""
    out = []
    for name in gw.git("-c", "core.quotepath=off", "diff", "--name-only", "--diff-filter=M", "HEAD").splitlines():
        old = [l.strip() for l in gw.git("show", f"HEAD:{name}", check=False).splitlines() if len(l.strip()) > 2]
        try:
            kept = {l.strip() for l in (gw.path / name).read_text("utf-8", "replace").splitlines()}
        except OSError:
            continue
        lost = sum(l not in kept for l in old)
        if len(old) >= 5 and lost >= 0.6 * len(old):
            out.append(f"`{name}` ({lost} of {len(old)} lines gone)")
    return out


def wip_branch(prefix: str, kind: str, iid: int) -> str:
    return f"{prefix}wip/{kind}-{iid}"


@dataclass
class Saved:
    branch: str | None          # the WIP branch it was pushed to (None if the push failed)
    patch: Path | None          # the local copy
    files: list[str] = field(default_factory=list)
    error: str = ""

    def describe(self) -> str:
        n = len(self.files)
        what = f"my unfinished changes ({n} file{'s' if n != 1 else ''})"
        if self.branch:
            return (f"💾 I saved {what} to the branch `{self.branch}` (not part of any merge request, no pipeline). "
                    "The next attempt continues from them.")
        return (f"💾 I couldn't push {what} ({self.error[:200]}), so I kept them on the agent's disk; the next "
                "attempt continues from them.")


@dataclass
class Restored:
    source: str                 # "branch `x`" or "a local copy"
    files: list[str]
    applied: bool
    saved_at: str = ""
    remote_changes: list[str] = field(default_factory=list)   # commits on the branch since the save
    error: str = ""
    diff: str = ""              # what was re-applied
    best: best_state.Best | None = None              # an earlier state of this work that did better
    gutted: list[str] = field(default_factory=list)   # committed files that the saved work lost most of

    def context(self) -> str:
        """The section added to the model's task."""
        lines = ["## Unfinished work from the previous attempt"]
        when = f" (saved {self.saved_at})" if self.saved_at else ""
        if self.applied:
            lines.append(f"The changes the previous attempt made but didn't finish{when} {RESTORED_WORK} "
                         f"as uncommitted changes, from {self.source}. Files: "
                         + ", ".join(f"`{f}`" for f in self.files[:40]) + (" …" if len(self.files) > 40 else "")
                         + ". They are unverified: read them, keep what is right, fix what isn't, and finish the "
                         "task. Don't start over unless they're wrong.")
            if self.gutted:
                lines += ["", "**Look at these first.** The saved work dropped most of these committed files, probably by mistake: "
                          + "; ".join(self.gutted) + ". Everything that is gone from them is missing now. Unless this task asks for "
                          "that, restore each one with `git checkout HEAD -- <file>` and make only the change it needs."]
            if self.best:
                lines += ["", f"**An earlier state of this work was better:** in it {self.best.describe()}. {best_state.way_back(self.best)}. "
                          "Run the checks first. If something that worked then is broken now, go back to that version of the file "
                          "instead of repairing it again."]
            if self.diff.strip():
                cut = len(self.diff) > MAX_DIFF_CHARS
                lines += ["", "What they change compared with the branch" + (" (shortened; `git_diff` shows all of it)" if cut
                                                                            else "") + ". A request may already be done by them:",
                          "~~~~diff", self.diff[:MAX_DIFF_CHARS].rstrip("\n"), "~~~~"]
        else:
            lines.append(f"The previous attempt left unfinished changes{when} on {self.source}, but they no longer "
                         f"apply to the current code ({self.error[:300]}), so you are starting from the current "
                         "branch. Use them as a reference if helpful.")
        if self.remote_changes:
            lines.append("")
            lines.append("**The branch changed on the remote since then** (newest first). Take these commits into "
                         "account; don't undo them:")
            lines += [f"- {c}" for c in self.remote_changes[:20]]
        return "\n".join(lines)


class ProgressKeeper:
    def __init__(self, state_dir: Path, *, forbidden_paths: list[str], skip_ci: bool = True,
                 test_patterns: list[str] | None = None, additive_tests: bool = False):
        self.dir = Path(state_dir) / "progress"
        self.forbidden_paths = forbidden_paths
        self.skip_ci = skip_ci
        self.additive_tests = additive_tests
        self.test_patterns = test_patterns    # set = don't keep changes to tests that exist on the target

    @classmethod
    def from_config(cls, cfg: Any) -> "ProgressKeeper":
        r = cfg.runner
        return cls(cfg.agent.state_dir, forbidden_paths=r.forbidden_paths, skip_ci=r.progress_skip_ci,
                   test_patterns=r.test_file_patterns if r.protect_existing_tests else None,
                   additive_tests=r.existing_test_policy == "additive")

    def _drop_protected_tests(self, gw: GitWorkspace) -> None:
        tests_base = getattr(gw, "tests_base", None)
        if not (tests_base and self.test_patterns):
            return
        try:
            gw.restore_protected_tests(tests_base, self.test_patterns, additive=self.additive_tests)
        except Exception:
            log.warning("Could not restore protected tests before saving progress", exc_info=True)
        attempt_base = gw.pushed_sha or gw.base_sha
        for v in gw.protected_test_changes(tests_base, self.test_patterns, additive=self.additive_tests):
            if attempt_base and attempt_base != tests_base:
                gw.git("checkout", attempt_base, "--", v.path, check=False)
                if not any(o.path == v.path for o in gw.protected_test_changes(
                        tests_base, self.test_patterns, additive=self.additive_tests)):
                    continue
            gw.git("checkout", tests_base, "--", v.path, check=False)     # what can't be repaired in place

    def _paths(self, key: str) -> tuple[Path, Path]:
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", key)
        return self.dir / f"{safe}.patch", self.dir / f"{safe}.json"

    def has_local(self, key: str) -> bool:
        return self._paths(key)[1].exists()

    # ------------------------------------------------------------------ save
    def save(self, gw: GitWorkspace | None, *, key: str, push_url: str | None, branch: str,
             reason: str) -> Saved | None:
        """Commit everything changed since the workspace's base as one WIP commit and push it to `branch`.
        None when there is nothing to save."""
        if gw is None or not gw.base_sha or not (gw.path / ".git").exists():
            return None
        try:
            gw.git("rebase", "--abort", check=False)   # in case it stopped mid-operation
            gw.abort_merge()                           # half a merge isn't work to continue from; it is simply done again
            gw.revert_paths(self.forbidden_paths)
            self._drop_protected_tests(gw)    # the next attempt would only be refused them again
            gw.git("add", "-A")
            base = gw.pushed_sha or gw.base_sha   # what the remote already has
            files = [f for f in gw.git("diff", "--cached", "--name-only", base).splitlines() if f]
            if not files:
                return None
            best = self._keep_best(gw)
            gw.git("commit", "--no-verify", "--allow-empty", "-m",
                   f"WIP (gitlab-agent): unfinished work, {reason[:120]}\n\n"
                   f"Saved automatically so the next attempt can continue from it.\n\n{BASE_TRAILER}: {base}{best}")
            patch, meta = self._paths(key)
            self.dir.mkdir(parents=True, exist_ok=True)
            patch.write_bytes(gw.patch(base, "HEAD"))
            info = {"base": base, "branch": branch, "files": files, "reason": reason[:500],
                    "saved_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "pushed": False}
            saved = Saved(branch=None, patch=patch, files=files)
            if push_url:
                try:
                    gw.push_progress(push_url, branch, skip_ci=self.skip_ci)
                    info["pushed"], saved.branch = True, branch
                except GitError as exc:
                    log.warning("Could not push unfinished work to %s: %s", branch, exc)
                    saved.error = str(exc)
            meta.write_text(json.dumps(info, indent=2))
            log.info("Saved unfinished work for %s (%d files) %s", key, len(files),
                     f"to {branch}" if saved.branch else "locally")
            return saved
        except Exception:
            log.exception("Could not save unfinished work for %s", key)
            return None

    @staticmethod
    def _keep_best(gw: GitWorkspace) -> str:
        """If an earlier state did better than the last one, commit it first, so the next attempt can go back to it.
        Returns the trailer that tells how good it was."""
        best = best_state.load(gw.path)
        if best is None:
            return ""
        earlier = ""
        if best.worse:
            try:
                commit = best_state.commit_tree(gw.path, f"{best.commit}^{{tree}}", f"WIP (gitlab-agent): the best state, {best.describe()}")
                gw.git("reset", "-q", "--soft", commit)      # the last state stays staged and is committed on top
                earlier = " earlier"
            except (OSError, GitError, subprocess.SubprocessError):
                log.warning("Could not keep the best state of the work", exc_info=True)
                return ""
        return f"\n{BEST_TRAILER}: {best.trailer()}{earlier}"

    # ------------------------------------------------------------------ restore
    def restore(self, gw: GitWorkspace, *, key: str, url: str, branch: str) -> Restored | None:
        """Re-apply saved unfinished work onto the checked-out branch as uncommitted changes."""
        patch: bytes | None = None
        known = None
        base, source, saved_at = None, "", ""
        patch_path, meta_path = self._paths(key)
        meta = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
            except ValueError:
                meta = {}
        try:
            remote = gw.remote_sha(url, branch)
        except GitError:
            log.warning("Could not check %s for unfinished work", branch, exc_info=True)
            remote = None
        if remote:
            try:
                gw.fetch_ref(url, branch, "refs/agent/progress")
                message = gw.git("log", "-1", "--format=%B", "refs/agent/progress")
                m, known = _BASE_RX.search(message), _BEST_RX.search(message)
                base = m.group(1) if m else gw.git("rev-parse", "refs/agent/progress~1")
                base = self._without_known_commits(gw, base)
                patch = gw.patch(base, "refs/agent/progress")
                source = f"the branch `{branch}`"
                saved_at = gw.git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M",
                                  "refs/agent/progress")
            except GitError:
                log.warning("Could not read unfinished work from %s", branch, exc_info=True)
                patch = None
        if patch is None and patch_path.exists():
            patch, base = patch_path.read_bytes(), meta.get("base")
            source, saved_at = "a copy the agent kept locally", meta.get("saved_at", "")
        if not patch or not patch.strip():
            return None

        files = re.findall(r"^diff --git a/(.+?) b/", patch.decode(errors="replace"), re.M)
        remote_changes: list[str] = []
        if base and subprocess.run(["git", "merge-base", "--is-ancestor", base, "HEAD"], cwd=gw.path,
                                   capture_output=True).returncode == 0:
            remote_changes = gw.git("log", "--format=%h %an: %s", f"{base}..HEAD").splitlines()
        proc = subprocess.run(["git", "apply", "--3way", "--whitespace=nowarn", "-"], cwd=gw.path,
                              input=patch, capture_output=True)
        problem = proc.stderr.decode(errors="replace").strip()
        if proc.returncode != 0:
            gw.git("reset", "-q", "--hard", "HEAD")
            gw.git("clean", "-fdq")
            log.warning("Unfinished work for %s doesn't apply any more: %s", key, problem[:300])
            return Restored(source, files, applied=False, saved_at=saved_at, remote_changes=remote_changes,
                            error=(problem.splitlines() or ["conflicts"])[-1])
        gw.git("reset", "-q")         # leave the changes unstaged, like the model's own edits
        log.info("Restored unfinished work for %s from %s (%d files)", key, source, len(files))
        best = best_state.adopt(gw.path, "refs/agent/progress" + ("~1" if known.group(2) else ""), known.group(1)) if known else None
        return Restored(source, files, applied=True, best=best if known and known.group(2) else None, saved_at=saved_at, remote_changes=remote_changes, gutted=gutted(gw),
                        diff=patch.decode(errors="replace"))

    @staticmethod
    def _without_known_commits(gw: GitWorkspace, base: str) -> str:
        """Where the saved work really starts. Commits after `base` that this branch already has (finished parts of a split
        issue) are no unfinished work: applying them a second time conflicts and would throw everything away."""
        common = gw.git("merge-base", "HEAD", "refs/agent/progress", check=False)
        if common and common != base and subprocess.run(["git", "merge-base", "--is-ancestor", base, common], cwd=gw.path,
                                                        capture_output=True).returncode == 0:
            return common
        return base

    # ------------------------------------------------------------------ clear
    def clear(self, gw: GitWorkspace | None, *, key: str, url: str | None, branch: str) -> None:
        """The work was submitted: drop the WIP branch and the local copy."""
        for path in self._paths(key):
            path.unlink(missing_ok=True)
        if gw is None or not url:
            return
        try:
            if gw.remote_sha(url, branch):
                gw.delete_remote_branch(url, branch)
                log.info("Deleted %s (its work has been submitted)", branch)
        except Exception:
            log.warning("Could not delete %s", branch, exc_info=True)


# ---------------------------------------------------------------------- after a crash
def salvage(cfg: Any, forge: Any, state: Any) -> int:
    """At startup: save the unfinished work of runs that were killed mid-task (their workspaces are still on
    disk) and tell the issue or merge request. Returns how many were saved."""
    entries = state.workspaces()
    if not entries:
        return 0
    keeper = ProgressKeeper.from_config(cfg)
    ws_root = Path(cfg.agent.workspace_dir).resolve()
    count = 0
    for key, info in entries.items():
        if not isinstance(info, dict):
            state.unregister_workspace(key)
            continue
        raw_path = str(info.get("path") or "").strip()
        if not raw_path:
            state.unregister_workspace(key)
            continue
        path = Path(raw_path)
        try:
            if cfg.runner.save_progress_on_failure and info.get("base") and (path / ".git").exists():
                me = forge.whoami()
                host = urlparse(cfg.gitlab.url).hostname or "gitlab.local"
                gw = GitWorkspace(path, branch_prefix=cfg.submission.branch_prefix,
                                  identity=GitIdentity(cfg.agent.git_author_name or me.name or me.username,
                                                       cfg.agent.git_author_email or me.email
                                                       or f"{me.username}@noreply.{host}"),
                                  credentials=forge.git_credentials(), helper_dir=cfg.agent.state_dir / "bin",
                                  ssl_verify=cfg.gitlab.ssl_verify)
                gw.base_sha, gw.pushed_sha = info["base"], info.get("pushed")
                gw.tests_base = info.get("tests_base")   # type: ignore[attr-defined]
                if info.get("kind") != "mr" and info.get("project_id") and info.get("iid"):
                    try:
                        from .test_permission import current_permission
                        issue_obj = forge.get_issue(info["project_id"], info["iid"])
                        gw.test_permission = current_permission(forge, issue_obj, cfg.labels.allow_test_changes)
                    except Exception:
                        pass
                saved = keeper.save(gw, key=info["progress_key"], push_url=info.get("url"), branch=info["wip"],
                                    reason="the agent restarted in the middle of the task")
                if saved:
                    count += 1
                    body = f"🔄 The agent restarted in the middle of this work. {saved.describe()}"
                    if info.get("kind") == "mr":
                        forge.comment_mr(forge.get_merge_request(info["project_id"], info["iid"]), body)
                    else:
                        forge.comment(forge.get_issue(info["project_id"], info["iid"]), body)
            if path.exists() and not cfg.runner.keep_workspaces:
                resolved = path.resolve()
                if resolved != ws_root and ws_root in resolved.parents:
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    log.warning("Refusing to remove workspace path outside workspace_dir: %s", path)
        except Exception:
            log.exception("Could not save the unfinished work left in %s", path)
        state.unregister_workspace(key)
    return count
