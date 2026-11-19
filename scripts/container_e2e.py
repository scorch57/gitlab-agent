#!/usr/bin/env python3
"""Run the built image in loop mode against the HTTP fakes: developer, then reviewer.

    docker build -t gitlab-agent:test .
    python3 scripts/container_e2e.py [image]

Phase 1 (developer): runs the container with `--network host`, assigns an issue *after*
the loop has started, waits for the merge request, checks health and graceful shutdown.
Phase 2 (reviewer): marks that MR's pipeline green, runs a reviewer container with its own
GitLab user, config and tasking directory, and waits for it to review and approve the MR.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.fakes import FakeGitLab, FakeLLM, git, make_bare_repo  # noqa: E402

IMAGE = sys.argv[1] if len(sys.argv) > 1 else "gitlab-agent:test"
NAME = "gitlab-agent-e2e"
REVIEWER_NAME = "gitlab-reviewer-e2e"
REVIEWER = {"id": 100, "username": "review-bot", "name": "Review Bot", "email": "review@example.com"}


def sh(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=check)


def wait_for(pred, timeout: float, what: str):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = pred()
        if value:
            return value
        time.sleep(1)
    raise TimeoutError(f"timed out waiting for {what}")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="agent-e2e-"))
    bare = make_bare_repo(tmp, "calc", {
        "calc.py": "def add(a, b):\n    return a - b\n",
        "test_calc.py": "import unittest\nfrom calc import add\n\n"
                        "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n\n"
                        "if __name__ == '__main__':\n    unittest.main()\n",
    })
    gl = FakeGitLab(tmp)
    gl.add_project(1, "math/calc", bare)
    llm = FakeLLM([
        [("read_file", {"path": "calc.py"})],
        [("run_command", {"command": "cat /proc/1/environ"})],          # must be refused
        [("edit_file", {"path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"})],
        [("script_run_tests", {}), ("run_command", {"command": "python3 -m unittest -q 2>&1; env | sort"})],
        [("finish", {"summary": "Fixed `add()` to add instead of subtract; unit tests pass.",
                     "commit_message": "fix: add() returned a - b (#1)"})],
    ])

    tasking = tmp / "tasking"
    sh("cp", "-r", str(ROOT / "tasking"), str(tasking))
    proj = tasking / "projects" / "math__calc"
    proj.mkdir(parents=True)
    (proj / "config.yaml").write_text("verify:\n  - python3 -m unittest -q\n")

    cfg = tmp / "agent.yaml"
    cfg.write_text((ROOT / "config" / "agent.yaml").read_text())
    sh("chown", "-R", "10001:10001", str(tmp), check=False)
    sh("chmod", "-R", "a+rwX", str(tmp))

    sh("docker", "rm", "-f", NAME, check=False)
    run = sh(
        "docker", "run", "-d", "--name", NAME, "--init", "--network", "host",
        "-e", f"GITLAB_URL={gl.url}", "-e", "GITLAB_TOKEN=glpat-container-secret",
        "-e", f"LLM_BASE_URL={llm.url}/v1", "-e", "LLM_API_KEY=sk-container-key", "-e", "LLM_MODEL=coding-agent",
        "-e", "POLL_INTERVAL_SECONDS=5", "-e", "AGENT_INSTANCE_ID=e2e",
        "-v", f"{tmp}:{tmp}", "-v", f"{cfg}:/etc/gitlab-agent/agent.yaml:ro", "-v", f"{tasking}:/tasking:ro",
        IMAGE, "run",
    )
    print("container", run.stdout.strip()[:12])
    try:
        print(sh("docker", "exec", NAME, "gitlab-agent", "check", "--skip-llm").stdout)
        wait_for(lambda: gl.requests, 30, "first poll")
        gl.add_issue(1, 1, "add() subtracts instead of adding", "add(2, 3) returns -1. It should return 5.")
        print("issue assigned; waiting for merge request ...")
        mr = wait_for(lambda: gl.mrs and gl.mrs[0], 120, "merge request")

        branch = mr["source_branch"]
        assert branch == "agent/1-add-subtracts-instead-of-adding", branch
        assert "return a + b" in git("show", f"{branch}:calc.py", cwd=bare)
        assert "return a - b" in git("show", "main:calc.py", cwd=bare), "main must be untouched"
        assert "Closes math/calc#1" in mr["description"] and mr["title"].startswith("Draft:")
        labels = gl.issues[(1, 1)]["labels"]
        assert "agent::review" in labels and "agent::in-progress" not in labels, labels
        results = llm.tool_results()
        assert any("refused by policy" in r for r in results), "reading /proc/1/environ must be refused"
        env_dump = next(r for r in results if "OK" in r and "PATH=" in r)
        assert "glpat-container-secret" not in env_dump and "sk-container-key" not in env_dump
        tools = {t["function"]["name"] for t in llm.requests[0]["tools"]}
        assert {"script_run_tests", "find_todos", "current_issue"} <= tools, tools

        health = wait_for(
            lambda: (s := sh("docker", "exec", NAME, "gitlab-agent", "healthcheck", check=False)).returncode == 0 and s.stdout,
            30, "healthy heartbeat")
        print(health.strip())
        t0 = time.time()
        sh("docker", "stop", "-t", "30", NAME)
        code = sh("docker", "inspect", NAME, "--format", "{{.State.ExitCode}}").stdout.strip()
        print(f"stopped in {time.time() - t0:.1f}s with exit code {code}")
        assert code == "0"

        print("\nMR:", mr["web_url"], "|", mr["title"])
        print("issue comments:")
        for c in gl.comments(1, 1):
            print("  -", c.splitlines()[0])
        print("\nPHASE 1 (developer) PASSED\n")
        review_phase(tmp, gl, mr)
        print("\nCONTAINER E2E PASSED")
        return 0
    except Exception:
        print(sh("docker", "logs", NAME, check=False).stdout[-6000:])
        raise
    finally:
        print("--- container log (tail) ---")
        logs = sh("docker", "logs", NAME, check=False)
        print("\n".join((logs.stdout + logs.stderr).splitlines()[-25:]))
        sh("docker", "rm", "-f", NAME, check=False)
        gl.close()
        llm.close()


def review_phase(tmp: Path, gl: FakeGitLab, mr: dict) -> None:
    gl.tokens["glpat-reviewer-secret"] = REVIEWER
    llm = FakeLLM([
        [("list_changed_files", {})],
        [("get_mr_diff", {"path": "calc.py"}), ("read_file", {"path": "test_calc.py"})],
        [("submit_review", {"summary": "Fixes the operator in `add()`; covered by the existing unit test."})],
    ])
    cfg = tmp / "reviewer.yaml"
    cfg.write_text((ROOT / "config" / "reviewer.yaml").read_text())
    tasking = tmp / "tasking-review"
    sh("cp", "-r", str(ROOT / "tasking-review"), str(tasking))
    sh("chmod", "-R", "a+rwX", str(tmp))
    sh("docker", "rm", "-f", REVIEWER_NAME, check=False)
    sh("docker", "run", "-d", "--name", REVIEWER_NAME, "--init", "--network", "host",
       "-e", f"GITLAB_URL={gl.url}", "-e", "REVIEWER_GITLAB_TOKEN=glpat-reviewer-secret",
       "-e", f"LLM_BASE_URL={llm.url}/v1", "-e", "LLM_API_KEY=sk-container-key",
       "-e", "REVIEW_POLL_INTERVAL_SECONDS=5", "-e", "AGENT_INSTANCE_ID=e2e-reviewer",
       "-v", f"{tmp}:{tmp}", "-v", f"{cfg}:/etc/gitlab-agent/agent.yaml:ro", "-v", f"{tasking}:/tasking:ro",
       IMAGE, "run")
    try:
        print(sh("docker", "exec", REVIEWER_NAME, "gitlab-agent", "check", "--skip-llm").stdout)
        time.sleep(8)
        assert not mr["notes"] and not llm.requests, "must not review before the pipeline passes"
        gl.set_pipeline(mr, "success")
        print("pipeline marked successful; waiting for review ...")
        wait_for(lambda: mr["approved_by"], 90, "approval")
        note = wait_for(lambda: mr["notes"] and mr["notes"][-1], 30, "review note")
        assert mr["approved_by"] == [REVIEWER["id"]]
        assert note["author"]["username"] == "review-bot"
        assert f"sha={mr['sha']} verdict=approved" in note["body"], note["body"]
        assert "agent-review::approved" in mr["labels"]
        system = llm.requests[0]["messages"][0]["content"]
        assert "Review checklist" in system, "reviewer tasking dir must be loaded"
        tools = {t["function"]["name"] for t in llm.requests[0]["tools"]}
        assert "write_file" not in tools and "run_command" not in tools
        reqs = len(llm.requests)
        time.sleep(12)  # two more polls: the unchanged MR must not be reviewed again
        assert len(llm.requests) == reqs and len(mr["notes"]) == 1
        print(sh("docker", "exec", REVIEWER_NAME, "gitlab-agent", "healthcheck").stdout.strip())
        sh("docker", "stop", "-t", "30", REVIEWER_NAME)
        code = sh("docker", "inspect", REVIEWER_NAME, "--format", "{{.State.ExitCode}}").stdout.strip()
        assert code == "0", code
        print("review note:\n  " + "\n  ".join(note["body"].splitlines()[:3]))
        print("\nPHASE 2 (reviewer) PASSED")
    except Exception:
        print(sh("docker", "logs", REVIEWER_NAME, check=False).stdout[-6000:])
        raise
    finally:
        logs = sh("docker", "logs", REVIEWER_NAME, check=False)
        print("--- reviewer log (tail) ---")
        print("\n".join((logs.stdout + logs.stderr).splitlines()[-12:]))
        sh("docker", "rm", "-f", REVIEWER_NAME, check=False)
        llm.close()


if __name__ == "__main__":
    sys.exit(main())
