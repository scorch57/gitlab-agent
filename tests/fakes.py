"""HTTP fakes: a minimal GitLab REST API and an OpenAI-compatible model gateway.

They let the end-to-end tests drive the real python-gitlab and openai clients over HTTP.
Repositories are local bare git repos, so pushes really happen and can be inspected.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import tempfile
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit


# The container test hands repos to the container's user, and host git must still read them.
# upload-pack only honours safe.directory from global config, hence a dedicated global config file.
_GITCONFIG = Path(tempfile.gettempdir()) / "gitlab-agent-fakes.gitconfig"
_GITCONFIG.write_text("[safe]\n\tdirectory = *\n")
_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": str(_GITCONFIG)}


def git(*args: str, cwd: Path | str | None = None) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=_GIT_ENV)
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def make_bare_repo(root: Path, name: str, files: dict[str, str]) -> Path:
    bare = root / f"{name}.git"
    git("init", "--bare", "-b", "main", str(bare))
    work = root / f"{name}-seed"
    git("init", "-b", "main", str(work))
    for rel, content in files.items():
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    git("add", "-A", cwd=work)
    git("-c", "user.name=seed", "-c", "user.email=seed@x", "commit", "-m", "init", cwd=work)
    git("push", str(bare), "main", cwd=work)
    return bare


class _Server:
    def __init__(self, handler_cls: type[BaseHTTPRequestHandler]):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.httpd.app = self  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class _JSONHandler(BaseHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # quiet
        pass

    def _send(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in getattr(self.server.app, "extra_headers", {}).items():  # type: ignore[attr-defined]
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        if not raw:
            return {}
        if "json" in (self.headers.get("Content-Type") or ""):
            return json.loads(raw)
        return {k: v[0] for k, v in parse_qs(raw.decode()).items()}


# ============================================================================ GitLab
class FakeGitLab(_Server):
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.user = {"id": 99, "username": "agent-bot", "name": "Agent Bot", "email": "agent@example.com"}
        self.alice = {"id": 7, "username": "alice", "name": "Alice", "email": "alice@example.com"}
        # token -> user; unknown tokens authenticate as the default developer agent user
        self.tokens: dict[str, dict[str, Any]] = {}
        self.projects: dict[int, dict[str, Any]] = {}
        self.issues: dict[tuple[int, int], dict[str, Any]] = {}
        self.notes: dict[tuple[int, int], list[dict[str, Any]]] = {}
        self.mrs: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str]] = []
        self.auth_headers: set[str] = set()
        self._ids = itertools.count(1000)
        self._note_ids = itertools.count(5000)
        self.jobs: dict[int, list[dict[str, Any]]] = {}   # pipeline id -> jobs
        self.job_logs: dict[int, str] = {}                # job id -> log text
        self.retried_jobs: list[int] = []
        self.milestones: dict[int, list[dict[str, Any]]] = {}   # project id -> milestones
        self.members: dict[int, list[dict[str, Any]]] = {}      # project id -> members (with access_level)
        self.lock = threading.Lock()
        super().__init__(_GitLabHandler)

    # ------------------------------------------------------------- seeding helpers
    def add_project(self, pid: int, path: str, bare: Path, *, forked_from: int | None = None) -> dict[str, Any]:
        ns = path.rsplit("/", 1)[0]
        p = {
            "id": pid, "path_with_namespace": path, "path": path.rsplit("/", 1)[1],
            "http_url_to_repo": str(bare), "default_branch": "main",
            "namespace": {"full_path": ns}, "web_url": f"{self.url}/{path}",
            "import_status": "finished",
        }
        if forked_from:
            p["forked_from_project"] = {"id": forked_from}
        self.projects[pid] = p
        return p

    def add_issue(self, pid: int, iid: int, title: str, description: str = "", labels: list[str] | None = None,
                  assigned: bool = True, author_id: int = 7, state: str = "opened",
                  milestone: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.projects[pid]["path_with_namespace"]
        issue = {
            "id": next(self._ids), "iid": iid, "project_id": pid, "title": title, "description": description,
            "state": state, "labels": labels or [], "web_url": f"{self.url}/{path}/-/issues/{iid}",
            "milestone": milestone,
            "author": {"id": author_id, "username": "alice"}, "updated_at": "2026-01-01T00:00:00Z",
            "references": {"full": f"{path}#{iid}"},
            "assignees": [self.user] if assigned else [],
        }
        self.issues[(pid, iid)] = issue
        self.notes[(pid, iid)] = [
            {"id": 1, "body": "added label", "system": True, "author": {"username": "alice"}, "created_at": "t0"},
        ]
        return issue

    def add_milestone(self, pid: int, title: str, description: str = "", state: str = "active") -> dict[str, Any]:
        ms = self.milestones.setdefault(pid, [])
        m = {"id": next(self._ids), "iid": len(ms) + 1, "project_id": pid, "title": title,
             "description": description, "state": state, "due_date": None}
        ms.append(m)
        return m

    def project_by_ref(self, ref: str) -> dict[str, Any] | None:
        ref = unquote(ref)
        if ref.isdigit():
            return self.projects.get(int(ref))
        return next((p for p in self.projects.values() if p["path_with_namespace"] == ref), None)

    def user_for(self, token: str) -> dict[str, Any]:
        return self.tokens.get(token, self.user)

    # ------------------------------------------------------------- merge requests
    def create_mr(self, source_pid: int, target_pid: int, data: dict[str, Any], author: dict[str, Any]) -> dict[str, Any]:
        iid = len([m for m in self.mrs if m["target_project_id"] == target_pid]) + 1
        tp = self.projects[target_pid]
        mr = {
            "id": next(self._ids), "iid": iid, "project_id": target_pid, "state": "opened",
            "source_project_id": source_pid, "target_project_id": target_pid,
            "title": data.get("title", ""), "description": data.get("description", ""),
            "source_branch": data["source_branch"], "target_branch": data.get("target_branch", "main"),
            "labels": [l for l in str(data.get("labels", "")).split(",") if l],
            "reviewer_ids": data.get("reviewer_ids", []),
            "remove_source_branch": data.get("remove_source_branch"),
            "author": {"id": author["id"], "username": author["username"]},
            "references": {"full": f"{tp['path_with_namespace']}!{iid}"},
            "web_url": f"{self.url}/{tp['path_with_namespace']}/-/merge_requests/{iid}",
            "updated_at": "2026-01-01T00:00:00Z",
            "head_pipeline": None, "notes": [], "discussions": [], "approved_by": [], "pipelines": [],
        }
        mr["draft"] = mr["title"].lower().startswith("draft:")
        self.refresh_mr(mr)
        self.mrs.append(mr)
        return mr

    def refresh_mr(self, mr: dict[str, Any]) -> None:
        """Mirror the source branch into refs/merge-requests/<iid>/head and recompute sha/diff_refs."""
        src = self.projects[mr["source_project_id"]]["http_url_to_repo"]
        tgt = self.projects[mr["target_project_id"]]["http_url_to_repo"]
        ref = f"refs/merge-requests/{mr['iid']}/head"
        git("fetch", "-q", src, f"+refs/heads/{mr['source_branch']}:{ref}", cwd=tgt)
        head = git("rev-parse", ref, cwd=tgt)
        start = git("rev-parse", f"refs/heads/{mr['target_branch']}", cwd=tgt)
        base = git("merge-base", start, head, cwd=tgt)
        if mr.get("sha") != head:
            mr["head_pipeline"] = None
        mr["sha"] = head
        mr["diff_refs"] = {"base_sha": base, "start_sha": start, "head_sha": head}

    def set_pipeline(self, mr: dict[str, Any], status: str, sha: str | None = None,
                     jobs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Record a pipeline for the MR. ``jobs``: dicts with name/stage/status/failure_reason/log."""
        pid = next(self._ids)
        pipe = {"id": pid, "status": status, "sha": sha or mr["sha"], "project_id": mr["target_project_id"],
                "web_url": f"{self.url}/pipelines/{pid}", "source": "merge_request_event"}
        mr["head_pipeline"] = pipe
        mr.setdefault("pipelines", []).append(dict(pipe))
        self.jobs[pid] = []
        for j in jobs or []:
            jid = next(self._ids)
            self.jobs[pid].append({"id": jid, "name": j["name"], "stage": j.get("stage", "build"),
                                   "status": j.get("status", "failed"), "failure_reason": j.get("failure_reason"),
                                   "allow_failure": j.get("allow_failure", False), "web_url": f"{self.url}/jobs/{jid}"})
            self.job_logs[jid] = j.get("log", "")
        return pipe

    def note(self, author: dict[str, Any], body: str, *, system: bool = False, resolvable: bool = False,
             position: dict[str, Any] | None = None) -> dict[str, Any]:
        nid = next(self._note_ids)
        return {"id": nid, "body": body, "system": system, "resolvable": resolvable, "resolved": False,
                "author": {"id": author.get("id"), "username": author["username"]},
                "created_at": f"2026-01-01T00:{nid // 60 % 60:02d}:{nid % 60:02d}Z", "position": position}

    def add_thread(self, mr: dict[str, Any], author: dict[str, Any], body: str,
                   position: dict[str, Any] | None = None) -> dict[str, Any]:
        d = {"id": f"d{next(self._ids)}", "notes": [self.note(author, body, resolvable=True, position=position)]}
        mr["discussions"].append(d)
        return d

    def mr(self, target_pid: int, iid: int) -> dict[str, Any]:
        return next(m for m in self.mrs if m["target_project_id"] == target_pid and m["iid"] == iid)

    def comments(self, pid: int, iid: int) -> list[str]:
        return [n["body"] for n in self.notes[(pid, iid)] if not n.get("system")]


class _GitLabHandler(_JSONHandler):
    @property
    def app(self) -> FakeGitLab:
        return self.server.app  # type: ignore[attr-defined]

    def _route(self, method: str) -> None:
        app = self.app
        url = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        parts = url.path.split("/")[3:]  # strip '', 'api', 'v4'
        app.requests.append((method, url.path))
        app.auth_headers.add(self.headers.get("PRIVATE-TOKEN", ""))
        self.me = app.user_for(self.headers.get("PRIVATE-TOKEN", ""))
        body = self._body() if method in ("POST", "PUT") else {}
        with app.lock:
            try:
                status, resp = self._dispatch(method, parts, q, body)
            except Exception as exc:  # surface fake bugs quickly instead of hanging the client
                import traceback
                traceback.print_exc()
                status, resp = 400, {"message": f"fake error: {type(exc).__name__}: {exc}"}
        if isinstance(resp, str):
            data = resp.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send(status, resp)

    def _dispatch(self, method: str, parts: list[str], q: dict[str, str], body: dict[str, Any]) -> tuple[int, Any]:
        app = self.app
        me = self.me
        if parts == ["user"]:
            return 200, me
        if parts == ["users"] and method == "GET":
            everyone = [app.user, app.alice, *app.tokens.values()]
            return 200, [u for u in everyone if u["username"] == q.get("username")][:1]
        if parts == ["merge_requests"] and method == "GET":
            assert q.get("scope") in ("all", "created_by_me"), q
            mine = q.get("scope") == "created_by_me"
            return 200, [self._mr_summary(m) for m in app.mrs if m["state"] == q.get("state", "opened")
                         and (not mine or m["author"]["id"] == me["id"])]
        if parts == ["issues"] and method == "GET":
            assert q.get("scope") == "assigned_to_me"
            return 200, [i for i in app.issues.values() if i["state"] == "opened" and i["assignees"]]
        if not parts or parts[0] != "projects" or len(parts) < 2:
            return 404, {"message": "404 Not Found"}
        project = app.project_by_ref(parts[1])
        if project is None:
            return 404, {"message": "404 Project Not Found"}
        pid, rest = project["id"], parts[2:]

        if not rest and method == "GET":
            return 200, project
        if rest == ["issues"] and method == "GET" and "assignee_id" not in q:
            state = q.get("state", "all")
            return 200, [i for (p, _), i in sorted(app.issues.items()) if p == pid
                         and state in ("all", i["state"])]
        if rest == ["issues"] and method == "POST":
            iid = max([k[1] for k in app.issues if k[0] == pid] or [0]) + 1
            labels = [l for l in str(body.get("labels", "")).split(",") if l]
            issue = app.add_issue(pid, iid, body["title"], body.get("description", ""), labels, assigned=False,
                                  author_id=app.user["id"])
            issue["author"] = {"id": me["id"], "username": me["username"]}
            ids = body.get("assignee_ids") or []
            if isinstance(ids, (str, int)):
                ids = [ids]
            everyone = [app.user, app.alice, *app.tokens.values()]
            issue["assignees"] = [u for u in everyone if str(u["id"]) in {str(i) for i in ids}]
            if body.get("milestone_id"):
                issue["milestone"] = next((m for m in app.milestones.get(pid, [])
                                           if str(m["id"]) == str(body["milestone_id"])), None)
            return 201, issue
        if rest[:2] == ["repository", "files"] and rest[-1] == "raw" and method == "GET":
            path = unquote("/".join(rest[2:-1]))
            out = subprocess.run(["git", "--git-dir", project["http_url_to_repo"], "show",
                                  f"{q.get('ref', 'main')}:{path}"], capture_output=True, text=True)
            if out.returncode:
                return 404, {"message": "404 File Not Found"}
            return 200, out.stdout
        if rest == ["members", "all"] and method == "GET":
            return 200, app.members.get(pid, [])
        if rest == ["milestones"] and method == "GET":
            state = q.get("state")
            return 200, [m for m in app.milestones.get(pid, []) if not state or m["state"] == state]
        if rest == ["issues"] and method == "GET":
            return 200, [i for (p, _), i in app.issues.items() if p == pid and i["assignees"]
                         and str(app.user["id"]) == q.get("assignee_id", str(app.user["id"]))]
        if len(rest) >= 2 and rest[0] == "issues":
            issue = app.issues.get((pid, int(rest[1])))
            if issue is None:
                return 404, {"message": "404 Issue Not Found"}
            if len(rest) == 2 and method == "GET":
                return 200, issue
            if len(rest) == 2 and method == "PUT":
                if "description" in body:
                    issue["description"] = body["description"]
                if "title" in body:
                    issue["title"] = body["title"]
                if body.get("state_event") == "close":
                    issue["state"] = "closed"
                if "assignee_ids" in body:
                    ids = body["assignee_ids"] if isinstance(body["assignee_ids"], list) else [body["assignee_ids"]]
                    everyone = [app.user, app.alice, *app.tokens.values()]
                    issue["assignees"] = [u for u in everyone if str(u["id"]) in {str(i) for i in ids}]
                for l in filter(None, str(body.get("remove_labels", "")).split(",")):
                    if l in issue["labels"]:
                        issue["labels"].remove(l)
                for l in filter(None, str(body.get("add_labels", "")).split(",")):
                    if l not in issue["labels"]:
                        issue["labels"].append(l)
                return 200, issue
            if rest[2:] == ["notes"]:
                notes = app.notes[(pid, issue["iid"])]
                if method == "GET":
                    return 200, notes
                note = {"id": len(notes) + 1, "body": body["body"], "system": False,
                        "author": {"username": app.user["username"]}, "created_at": "now"}
                notes.append(note)
                return 201, note
        if len(rest) == 3 and rest[0] == "pipelines" and rest[2] == "jobs" and method == "GET":
            return 200, app.jobs.get(int(rest[1]), [])
        if len(rest) == 3 and rest[0] == "jobs" and rest[2] == "trace" and method == "GET":
            return 200, app.job_logs.get(int(rest[1]), "")
        if len(rest) == 3 and rest[0] == "jobs" and rest[2] == "retry" and method == "POST":
            jid = int(rest[1])
            app.retried_jobs.append(jid)
            for jobs in app.jobs.values():
                for j in jobs:
                    if j["id"] == jid:
                        j["status"] = "pending"
            return 201, {"id": jid, "status": "pending"}
        if rest == ["forks"] and method == "GET":
            return 200, [p for p in app.projects.values() if p.get("forked_from_project", {}).get("id") == pid]
        if rest == ["fork"] and method == "POST":
            ns = body.get("namespace_path") or app.user["username"]
            fork_path = f"{ns}/{project['path']}"
            fork_bare = Path(app.tmp) / f"fork-{project['path']}.git"
            subprocess.run(["git", "clone", "--bare", "-q", project["http_url_to_repo"], str(fork_bare)], check=True)
            fork = app.add_project(next(app._ids), fork_path, fork_bare, forked_from=pid)
            return 201, fork
        if rest == ["merge_requests"]:
            if method == "GET":
                return 200, [m for m in app.mrs if m["target_project_id"] == pid
                             and m["state"] == q.get("state", "opened")
                             and (not q.get("source_branch") or m["source_branch"] == q["source_branch"])]
            target_pid = int(body.get("target_project_id") or pid)
            mr = app.create_mr(pid, target_pid, body, me)
            return 201, mr
        if len(rest) >= 2 and rest[0] == "merge_requests":
            mr = next((m for m in app.mrs if m["target_project_id"] == pid and m["iid"] == int(rest[1])), None)
            if mr is None:
                return 404, {"message": "404 Merge Request Not Found"}
            sub = rest[2:]
            if sub == ["changes"] and method == "GET":
                if "changes" in mr:
                    return 200, {**mr, "changes": mr["changes"]}
                out = subprocess.run(["git", "--git-dir", project["http_url_to_repo"], "diff",
                                      f"{mr['target_branch']}...{mr['source_branch']}"], capture_output=True, text=True)
                files = re.findall(r"^diff --git a/(\S+) b/(\S+)$", out.stdout, re.M)
                chunks = re.split(r"^diff --git .*$", out.stdout, flags=re.M)[1:]
                return 200, {**mr, "changes": [{"old_path": a, "new_path": b, "diff": c.split("\n@@", 1)[-1]
                                                and "@@" + c.split("\n@@", 1)[-1]}
                                               for (a, b), c in zip(files, chunks)]}
            if not sub and method == "GET":
                users = {u["id"]: u for u in [app.user, app.alice, *app.tokens.values()]}
                return 200, {**mr, "reviewers": [users.get(i, {"id": i}) for i in mr["reviewer_ids"]]}
            if not sub and method == "PUT":
                if "description" in body:
                    mr["description"] = str(body["description"])
                if "title" in body:
                    mr["title"] = str(body["title"])
                    mr["draft"] = mr["title"].lower().startswith(("draft:", "[draft]", "(draft)", "draft "))
                if "reviewer_ids" in body:
                    mr["reviewer_ids"] = [int(i) for i in body["reviewer_ids"]]
                for l in filter(None, str(body.get("remove_labels", "")).split(",")):
                    if l in mr["labels"]:
                        mr["labels"].remove(l)
                for l in filter(None, str(body.get("add_labels", "")).split(",")):
                    if l not in mr["labels"]:
                        mr["labels"].append(l)
                return 200, mr
            if sub == ["notes"]:
                if method == "GET":
                    return 200, mr["notes"]
                note = app.note(me, body["body"])
                mr["notes"].append(note)
                return 201, note
            if sub == ["pipelines"] and method == "GET":
                return 200, sorted(mr.get("pipelines", []), key=lambda p: p["id"], reverse=True)
            if sub == ["discussions"] and method == "GET":
                individual = [{"id": f"n{n['id']}", "individual_note": True, "notes": [n]} for n in mr["notes"]]
                threads = [{"individual_note": False, **d} for d in mr["discussions"]]
                return 200, individual + threads
            if sub == ["discussions"] and method == "POST":
                err = self._check_position(mr, body.get("position") or {})
                if err:
                    return 400, {"message": err}
                d = {"id": f"d{next(app._ids)}", "notes": [app.note(me, body["body"], resolvable=True,
                                                                    position=body["position"])]}
                mr["discussions"].append(d)
                return 201, d
            if len(sub) >= 2 and sub[0] == "discussions":
                d = next((x for x in mr["discussions"] if x["id"] == sub[1]), None)
                if d is None:
                    return 404, {"message": "404 Discussion Not Found"}
                if sub[2:] == ["notes"] and method == "POST":
                    n = app.note(me, body["body"], resolvable=True)
                    d["notes"].append(n)
                    return 201, n
                if not sub[2:] and method == "PUT":
                    for n in d["notes"]:
                        if n.get("resolvable"):
                            n["resolved"] = bool(body.get("resolved"))
                    return 200, {"individual_note": False, **d}
            if sub == ["approve"] and method == "POST":
                if body.get("sha") and body["sha"] != mr["sha"]:
                    return 409, {"message": "SHA does not match HEAD of source branch"}
                if mr["author"]["id"] == me["id"]:
                    return 401, {"message": "401 Unauthorized"}
                if me["id"] not in mr["approved_by"]:
                    mr["approved_by"].append(me["id"])
                return 201, {"id": mr["id"], "iid": mr["iid"], "approved_by": [{"user": {"id": u}} for u in mr["approved_by"]]}
            if sub == ["unapprove"] and method == "POST":
                if me["id"] not in mr["approved_by"]:
                    return 404, {"message": "404 Not Found"}
                mr["approved_by"].remove(me["id"])
                return 201, {}
            if sub == ["approvals"] and method == "GET":
                return 200, {"id": mr["id"], "iid": mr["iid"],
                             "approved_by": [{"user": {"id": u}} for u in mr["approved_by"]]}
        return 404, {"message": f"no route {method} {'/'.join(parts)}"}

    @staticmethod
    def _mr_summary(mr: dict[str, Any]) -> dict[str, Any]:
        # The list endpoint doesn't include pipeline/diff details, like real GitLab.
        return {k: v for k, v in mr.items() if k not in ("head_pipeline", "diff_refs", "notes", "discussions",
                                                          "approved_by", "pipelines")}

    def _check_position(self, mr: dict[str, Any], pos: dict[str, Any]) -> str | None:
        """Reject positions GitLab would reject: wrong shas, or a line outside the diff hunks."""
        refs = mr["diff_refs"]
        if any(pos.get(k) != refs[k] for k in ("base_sha", "start_sha", "head_sha")):
            return "position shas do not match the merge request diff"
        tgt = self.app.projects[mr["target_project_id"]]["http_url_to_repo"]
        diff = git("diff", refs["base_sha"], refs["head_sha"], "--", pos.get("new_path", ""), cwd=tgt)
        line = int(pos.get("new_line") or 0)
        for start, count in re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.M):
            start, count = int(start), int(count or 1)
            if start <= line < start + count:
                return None
        return "line_code can't be blank (line is not part of the diff)"

    def do_GET(self) -> None:
        self._route("GET")

    def do_POST(self) -> None:
        self._route("POST")

    def do_PUT(self) -> None:
        self._route("PUT")


# ============================================================================ model gateway
Step = list[tuple[str, dict[str, Any]]] | str | Callable[[dict[str, Any]], Any]


class FakeLLM(_Server):
    """OpenAI-compatible /v1/chat/completions that replays a script of tool calls.

    Each script step is a list of (tool_name, arguments) tuples, a plain string (assistant
    text, no tool calls), or a callable(request_json) returning either.
    """

    def __init__(self, script: list[Step]):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.served_model: str | None = None  # model name to report back; default echoes the request
        self._calls = itertools.count(1)
        # POST /v1/decisions: set `decide` to a callable(request_json) -> {"answers": [...]} (or (status, body))
        # to serve it; left None, the endpoint answers 404 like a gateway without a decision model.
        self.decide: Any = None
        self.decision_requests: list[dict[str, Any]] = []
        # callable(request_json) -> prompt_tokens to report; default a fixed 100
        self.prompt_tokens: Any = None
        # Model catalog (GET /models, /model_group/info, /model/info). None = 404 for the info endpoints.
        self.model_ids: list[str] = ["fake-model"]
        self.group_info: list[dict[str, Any]] | None = None
        self.model_info: list[dict[str, Any]] | None = None
        self.catalog_gets: list[str] = []
        self.extra_headers: dict[str, str] = {}      # e.g. LiteLLM's spend and budget of the key
        self.key_info: dict[str, Any] | None = None  # GET /key/info; None: the key may not call it
        # The tool-calling probe (a request offering only `report_check`): callable(model) -> a script step,
        # answered without touching the script. None: probes are served from the script like any request.
        self.probe: Any = None
        self.probed: list[str] = []
        # The manager's duplicate check (a request offering only `report_overlap`): callable(request) -> a script
        # step, answered without touching the script. Default: no existing issue covers the new one.
        self.overlap: Any = lambda req: [("report_overlap", {"deliverable": "x", "issue": 0, "relation": "different",
                                                             "reason": "nothing similar"})]
        self.overlap_requests: list[dict[str, Any]] = []
        self.confirm: Any = lambda req: [("judge_duplicate", {"only_in_b": "nothing", "duplicate": True, "reason": "Same work."})]
        self.confirm_requests: list[dict[str, Any]] = []
        self.streams = True         # False: ignore `stream` and answer with plain JSON, as some gateways do
        self.piece = 400            # characters per streamed piece
        self.pieces_sent = self.hung_up = 0
        super().__init__(_LLMHandler)

    def next_response(self, req: dict[str, Any]) -> dict[str, Any]:
        names = [t.get("function", {}).get("name") for t in req.get("tools") or []]
        if self.probe is not None and names == ["report_check"]:
            self.probed.append(req.get("model"))
            step: Any = self.probe(req.get("model"))
        elif names == ["judge_duplicate"]:
            self.confirm_requests.append(req)
            step = self.confirm
        elif names == ["report_overlap"]:
            self.overlap_requests.append(req)
            step = self.overlap
        else:
            step = self.script.pop(0) if self.script else "I'm done."
        if callable(step):
            step = step(req)
        if isinstance(step, tuple) and len(step) == 2 and isinstance(step[0], int):
            return step             # (status, body): an HTTP error from the gateway
        if isinstance(step, dict):  # {"content": ..., "finish_reason": ...} for raw responses (e.g. cut off)
            message = {"role": "assistant", "content": step.get("content")}
            if step.get("tool_calls"):
                message["tool_calls"] = [
                    {"id": f"call_{next(self._calls)}", "type": "function",
                     "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
                    for name, args in step["tool_calls"]]
            finish = step.get("finish_reason", "stop")
        elif isinstance(step, str):
            message = {"role": "assistant", "content": step}
            finish = "stop"
        else:
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"call_{next(self._calls)}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for name, args in step
            ]}
            finish = "tool_calls"
        return {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
            "model": self.served_model or req.get("model"),
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": self.prompt_tokens(req) if self.prompt_tokens else 100,
                      "completion_tokens": 20, "total_tokens": 120},
        }

    def tool_results(self) -> list[str]:
        """Contents of tool messages the agent sent back, from the final request."""
        if not self.requests:
            return []
        return [m["content"] for m in self.requests[-1]["messages"] if m["role"] == "tool"]


class _LLMHandler(_JSONHandler):
    def do_GET(self) -> None:
        app: FakeLLM = self.server.app  # type: ignore[attr-defined]
        app.catalog_gets.append(self.path)
        if self.path.endswith("/models"):
            return self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in app.model_ids]})
        if self.path == "/model_group/info" and app.group_info is not None:
            return self._send(200, {"data": app.group_info})
        if self.path == "/key/info" and app.key_info is not None:
            return self._send(200, {"info": app.key_info})
        if self.path == "/model/info" and app.model_info is not None:
            return self._send(200, {"data": app.model_info})
        return self._send(404 if not self.path.endswith("/info") else 403, {"error": "not found"})

    def do_POST(self) -> None:
        app: FakeLLM = self.server.app  # type: ignore[attr-defined]
        if self.path.endswith("/decisions") or self.path.endswith("/systemone"):
            req = self._body()
            app.decision_requests.append({**req, "_path": self.path})
            if app.decide is None:
                return self._send(404, {"error": {"message": "no decision model"}})
            out = app.decide(req)
            status, body = out if isinstance(out, tuple) else (200, out)
            return self._send(status, {"model": req.get("model"), "usage": {"input_tokens": 50}, **body}
                              if status == 200 else body)
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        req = self._body()
        if [t.get("function", {}).get("name") for t in req.get("tools") or []] not in (["report_overlap"], ["judge_duplicate"]):
            app.requests.append(req)
        app.headers.append(dict(self.headers))
        out = app.next_response(req)
        if isinstance(out, tuple):
            return self._send(*out)
        if not (req.get("stream") and app.streams):
            return self._send(200, out)
        self._stream(app, out)

    def _stream(self, app: FakeLLM, out: dict[str, Any]) -> None:
        """The same reply as server-sent events, in small pieces."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        for k, v in app.extra_headers.items():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()
        choice, size = out["choices"][0], app.piece
        base = {"id": out["id"], "object": "chat.completion.chunk", "created": 0, "model": out["model"]}

        def send(delta: dict[str, Any], finish: str | None = None, **extra: Any) -> None:
            body = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
            self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
            app.pieces_sent += 1

        try:
            send({"role": "assistant"})
            text = choice["message"].get("content") or ""
            for i in range(0, len(text), size):
                send({"content": text[i:i + size]})
            for n, call in enumerate(choice["message"].get("tool_calls") or []):
                args = call["function"]["arguments"]
                send({"tool_calls": [{"index": n, "id": call["id"], "type": "function",
                                      "function": {"name": call["function"]["name"], "arguments": ""}}]})
                for i in range(0, len(args), size):
                    send({"tool_calls": [{"index": n, "function": {"arguments": args[i:i + size]}}]})
            send({}, choice["finish_reason"])
            self.wfile.write(f"data: {json.dumps({**base, 'choices': [], 'usage': out['usage']})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:                       # the client stopped reading
            app.hung_up += 1
        self.close_connection = True
