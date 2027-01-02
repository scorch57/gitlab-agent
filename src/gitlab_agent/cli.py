"""Command-line entry point: ``gitlab-agent <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from . import __version__
from .config import Config, ConfigError, load_config
from .logging_setup import setup_logging

log = logging.getLogger("gitlab_agent")


def cmd_run(cfg: Config, _args: argparse.Namespace) -> int:
    from .app import build_app

    build_app(cfg).service.run_forever()
    return 0


def cmd_once(cfg: Config, _args: argparse.Namespace) -> int:
    from .app import build_app

    outcomes = build_app(cfg).service.run_once()
    for o in outcomes:
        print(json.dumps({"item": o.issue_ref, "status": o.status, "mr_url": o.mr_url, "detail": o.detail[-500:]}))
    return 1 if any(o.status == "failed" for o in outcomes) else 0


def cmd_process(cfg: Config, args: argparse.Namespace) -> int:
    from .app import build_app

    app = build_app(cfg)
    item = app.load_item(args.project, args.iid, merge_request=getattr(args, "mr", False))
    if isinstance(item, str):
        print(json.dumps({"item": f"{args.project}!{args.iid}", "status": "nothing_to_do", "detail": item}, indent=2))
        return 0
    outcome = app.handler_for(item).process(item, dry_run=args.dry_run)
    out = {"item": outcome.issue_ref, "status": outcome.status, "mr_url": outcome.mr_url,
           "workspace": str(outcome.workspace) if outcome.workspace else None, "detail": outcome.detail[-2000:]}
    if getattr(outcome, "review", None):
        out["review"] = outcome.review
    if getattr(outcome, "checks", None):
        out["checks"] = outcome.checks
    print(json.dumps(out, indent=2))
    return 0 if outcome.status not in ("failed",) else 1


def cmd_check(cfg: Config, args: argparse.Namespace) -> int:
    from .forge.gitlab import GitLabForge
    from .llm import LLMClient
    from .spending import tracker_for

    ok = True
    if cfg.agent.role == "manager":
        detail = (f"managing {len(cfg.manager.projects)} project(s); goal file {cfg.manager.goal_file}; "
                  f"milestones as stages: {cfg.manager.use_milestones}; assign to {cfg.manager.assign_to or 'nobody'}")
    elif cfg.agent.role == "developer":
        detail = f"submission mode {cfg.submission.mode}"
        if cfg.planning.model:
            detail += f"; planning model {cfg.planning.model}"
    else:
        detail = (f"approve when clean: {cfg.review.approve_when_clean}; "
                  f"pipeline statuses {cfg.review.pipeline_statuses}")
    print(f"Config OK. Role: {cfg.agent.role}; {detail}; poll every {cfg.poll.interval_seconds}s")
    for name, path in (("workspace_dir", cfg.agent.workspace_dir), ("state_dir", cfg.agent.state_dir)):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write-test"
            probe.write_text("ok")
            probe.unlink()
            print(f"  {name}: {path} (writable)")
        except OSError as exc:
            ok = False
            print(f"  {name}: {path} NOT WRITABLE: {exc}")
    print(f"  tasking_dir: {cfg.agent.tasking_dir} ({'present' if cfg.agent.tasking_dir.is_dir() else 'missing - only built-in behaviour'})")
    try:
        me = GitLabForge(cfg).whoami()
        print(f"GitLab OK: authenticated as @{me.username} (id {me.id}) on {cfg.gitlab.url}")
    except Exception as exc:
        ok = False
        print(f"GitLab FAILED: {type(exc).__name__}: {exc}")
    if not args.skip_llm:
        try:
            llm = LLMClient(cfg.llm)
            llm.spending = tracker = tracker_for(cfg)
            prev_limit = tracker.status.limit if tracker else None
            if tracker:
                tracker.status.refused = False       # ask the gateway, whatever it said before
                tracker.status.limit = None
            try:
                reply = llm.ping()
            finally:
                if tracker and tracker.status.limit is None and prev_limit is not None:
                    tracker.status.limit = prev_limit
            print(f"Model gateway OK: {cfg.llm.base_url} model={cfg.llm.model} replied {reply[:40]!r}")
            if tracker:
                tracker.read_key_info()
                print(f"Model budget: {tracker.status.describe()}")
        except Exception as exc:
            ok = False
            print(f"Model gateway FAILED: {type(exc).__name__}: {exc}")
        if cfg.model_selection.enabled and not getattr(args, "skip_llm", False):
            from .model_select import ROLE_STEPS, selector_for

            selector = selector_for(cfg)
            print(f"Model selection: on (rules {selector.rules_path}"
                  + ("" if selector.rules_path.is_file() else ", not found") + ")")
            for step in ROLE_STEPS.get(cfg.agent.role, ()):
                if step == "developer.plan" and not cfg.planning.model and step not in selector.rules().steps:
                    continue
                if step == "decisions" and not cfg.decisions.enabled:
                    continue
                print("  " + selector.select(step).summary())
            for note in selector.notes:
                print(f"  note: {note}")
        if not getattr(args, "skip_tool_check", False):
            from .toolcheck import check_model, default_context_tokens

            ctx_tokens = getattr(args, "context_tokens", None)
            models = [cfg.llm.model]
            if cfg.agent.role == "developer" and cfg.planning.model and cfg.planning.model not in models:
                models.append(cfg.planning.model)
            llm = LLMClient(cfg.llm)
            for model in models:
                size = default_context_tokens(cfg, model) if ctx_tokens is None else ctx_tokens
                fine, lines = check_model(llm, model, parse_text=cfg.runner.parse_text_tool_calls,
                                          context_tokens=size)
                print("\n".join(lines))
                ok = ok and fine
        if cfg.decisions.enabled:
            from .decisions import Decider

            try:
                decider = Decider(cfg, LLMClient(cfg.llm))
                status = decider.ping()
                dmodel = decider.model
            except Exception as exc:
                status, dmodel = f"FAILED: {type(exc).__name__}: {exc}", cfg.decisions.model
            target = dmodel or f"no decision model; fallback {cfg.decisions.fallback}"
            print(f"Decisions ({target}): {status}")
            if status.startswith("FAILED"):
                ok = False
            elif dmodel and "(emulated)" in status:
                print("  note: the decision model didn't answer, so the chat model stood in (see the log above)")
    return 0 if ok else 1


def context_line(cfg: Config, model: str, window: int | None) -> str:
    """The context a run on `model` works within, next to what the gateway allows."""
    from .context import context_budget, from_window

    b = context_budget(cfg, model)
    line = f"{model}: works within ~{b.size:,} tokens"
    if b.source == "gateway":
        return line + f" ({cfg.runner.context_fraction:.0%} of the gateway's {b.window:,})"
    if not window:
        return line + " (from the config; the gateway gives no limit)"
    line += f" (from the config); the gateway allows {window:,}"
    if b.size > window:
        return line + ". TOO LARGE: lower runner.max_context_tokens or set runner.context_source: gateway"
    return line + f", so runner.context_source: gateway would give {from_window(cfg, window).tokens:,}"


def cmd_models(cfg: Config, args: argparse.Namespace) -> int:
    """What the gateway offers, what the rules add, and which model each of this role's steps would use."""
    from .llm import LLMClient
    from .model_select import ROLE_STEPS, STEPS, ModelSelector

    selector = ModelSelector(cfg.model_copy(update={"model_selection": cfg.model_selection.model_copy(
        update={"enabled": True})}), LLMClient(cfg.llm))
    cat = selector.catalog(refresh=True)
    print(f"Gateway: {cfg.llm.base_url}")
    for note in selector.notes:
        print(f"  not available: {note}")
    rules = selector.rules()
    print(f"Rules: {selector.rules_path}" + ("" if selector.rules_path.is_file() else " (not found; no rules)"))
    print(f"\n{len(cat)} model(s):")
    width = max([len(n) for n in cat] + [10])
    for name in sorted(cat):
        m = cat[name]
        print(f"  {name:<{width}}  {m.describe()}  [{', '.join(m.sources)}]")
    steps = STEPS if args.all_steps else ROLE_STEPS.get(cfg.agent.role, STEPS)
    state = "on" if cfg.model_selection.enabled else "off (model_selection.enabled: false); showing what it would pick"
    print(f"\nSelection {state}:")
    used: list[str] = []
    for step in steps:
        sel = selector.select(step, probe=not args.no_probe)
        configured = selector.configured(step)
        name = (sel.model if cfg.model_selection.enabled else None) or configured
        if step != "decisions" and name and name not in used:
            used.append(name)
        print(f"  {sel.summary()}" + (f"  [configured: {configured}]" if configured and configured != sel.model else ""))
    print(f"\nContext limits (runner.context_source: {cfg.runner.context_source}) of the models in use now:")
    for name in used:
        print("  " + context_line(cfg, name, selector.window(name)))
    if not rules.steps:
        print("\nNo `steps:` in the rules, so every step keeps its configured model. See README "
              "\"Choosing models automatically\".")
    return 0


def cmd_decisions_eval(cfg: Config, args: argparse.Namespace) -> int:
    """Run the reviewer's approval check over finished merge requests to see how a threshold would behave.
    Read-only: nothing is posted or approved."""
    import csv
    import time as _time

    from .decisions import Decider, customized
    from .forge.gitlab import GitLabForge
    from .llm import LLMClient
    from .review.worker import APPROVE_QUESTION, approval_input

    if not cfg.decisions.enabled:
        print("decisions.enabled is false in the config; nothing to evaluate.", file=sys.stderr)
        return 2
    forge = GitLabForge(cfg)
    decider = Decider(cfg, LLMClient(cfg.llm))
    me = forge.whoami().username
    rows = []
    for state in ("merged", "closed"):
        for mr in forge.list_merged_merge_requests(project=args.project, limit=args.limit, state=state):
            try:
                diff = forge.mr_diff_text(mr, cfg.decisions.max_input_chars)
            except Exception as exc:
                print(f"  {mr.ref}: no diff ({exc})", file=sys.stderr)
                continue
            human = [n for n in forge.load_mr_notes(mr) if n.author_username != me]
            r = decider.ask(approval_input(mr, diff), [customized(APPROVE_QUESTION, cfg.decisions.approve)],
                            purpose="eval.approve", ref=mr.ref)
            a = r.get("safe_to_approve") if r else None
            p = a.probability if a else None
            rows.append({"ref": mr.ref, "state": state, "human_comments": len(human),
                         "p_safe": "" if p is None else round(p, 3), "source": r.source if r else "",
                         "title": mr.title[:80]})
            print(f"  {mr.ref:<40} {state:<7} comments={len(human):<3} p={'-' if p is None else f'{p:.2f}'}")
    if not rows:
        print("No merged or closed merge requests found.")
        return 0
    scored = [r for r in rows if r["p_safe"] != ""]
    merged = [r for r in scored if r["state"] == "merged"]
    closed = [r for r in scored if r["state"] == "closed"]
    print(f"\n{len(scored)} scored ({len(merged)} merged, {len(closed)} closed without merging)")
    print("threshold | merged it would approve | closed it would approve (should be low)")
    for t in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        m = sum(1 for r in merged if r["p_safe"] >= t)
        c = sum(1 for r in closed if r["p_safe"] >= t)
        print(f"  {t:.2f}    | {m}/{len(merged):<22} | {c}/{len(closed)}")
    out = Path(cfg.agent.state_dir) / f"decisions-eval-{_time.strftime('%Y%m%d-%H%M%S')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nRows: {out}\nCurrent threshold: decisions.approve.threshold = {cfg.decisions.approve.threshold}. "
          "Merged merge requests are the final, accepted versions, so treat this as a rough guide.")
    return 0


def cmd_learn_history(cfg: Config, args: argparse.Namespace) -> int:
    """Learn from what human reviewers said on merged merge requests ("pre-learning")."""
    from .forge.gitlab import GitLabForge
    from .learning import LearningStore, learn_from_history
    from .llm import LLMClient

    if not cfg.learning.enabled:
        print("learning.enabled is false in the config; nothing to do.", file=sys.stderr)
        return 2
    if cfg.agent.role == "manager":
        print("learn-history is for the developer and reviewer roles.", file=sys.stderr)
        return 2
    forge = GitLabForge(cfg)
    llm = LLMClient(cfg.llm)
    role = cfg.agent.role
    what = "review checklist" if role == "reviewer" else "developer lessons"
    print(f"Learning ({what}) from merged merge requests"
          + (f" in {args.project}" if args.project else "") + (f" updated since {args.since}" if args.since else "")
          + f", newest {args.limit}" + (" (dry run: nothing is written)" if args.dry_run else "") + " ...")
    stats = learn_from_history(cfg, forge, llm, project=args.project, since=args.since, limit=args.limit,
                               batch_size=args.batch_size, dry_run=args.dry_run, force=args.force)
    print(f"\nDone: {stats['merge_requests']} merged merge request(s) looked at, "
          f"{stats['skipped_seen']} already learned from, {stats['with_comments']} with human comments, "
          f"{stats['batches']} reflection call(s), {len(stats['changes'])} change(s).")
    if stats["changes"] and not args.dry_run:
        print(f"Files: {LearningStore(cfg).dir / role}")
    return 0


def cmd_show_tasking(cfg: Config, args: argparse.Namespace) -> int:
    from .agent.prompts import build_system_prompt, build_task_message
    from .agent.tools import builtin_tools, tasking_tools
    from .forge.base import Issue
    from .tasking import resolve_tasking

    labels = [l for l in (args.labels or "").split(",") if l]
    if cfg.agent.role == "reviewer":
        return _show_review_tasking(cfg, args, labels)
    issue = Issue(project_id=0, project_path=args.project, iid=args.iid, title=args.title or "(title)",
                  description="(description)", labels=labels, web_url="", author_id=0, author_username="someone")
    tasking_dir = Path(args.tasking_dir) if args.tasking_dir else cfg.agent.tasking_dir
    t = resolve_tasking(tasking_dir, issue, Path(args.repo) if args.repo else None,
                        cfg.tasking.repo_instruction_files)
    names = [x.name for x in builtin_tools(cfg.runner.allow_shell, [])] + [x.name for x in tasking_tools(t)]
    names = [n for n in names if n not in t.disabled_tools]
    print(f"Layers: {t.describe()}")
    print(f"Model override: {t.model or '(default ' + cfg.llm.model + ')'}")
    print(f"Tools: {', '.join(names)}")
    print(f"Setup: {t.setup}\nVerify: {t.verify}\nEnv: {sorted(t.env)}")
    if args.prompt:
        print("\n===== SYSTEM PROMPT =====\n" + build_system_prompt(
            agent_name=cfg.agent.name, issue=issue, branch="agent/x", target_branch="main",
            request_kind="merge request", tasking=t,
            tests_additive=cfg.runner.existing_test_policy == "additive",
            permission_label=cfg.labels.allow_test_changes))
        print("===== TASK MESSAGE =====\n" + build_task_message(issue, t, names))
    return 0


def _show_review_tasking(cfg: Config, args: argparse.Namespace, labels: list[str]) -> int:
    from .agent import merge_tools
    from .agent.tools import readonly_tools
    from .forge.base import MergeRequest
    from .review.diff import parse_diff
    from .review.prompts import build_review_system_prompt, build_review_task_message
    from .review.tools import SUBMIT_REVIEW, SUBMIT_REVIEW_TOOL, review_tools
    from .tasking import resolve_tasking

    mr = MergeRequest(project_id=0, project_path=args.project, iid=args.iid, title=args.title or "(title)",
                      description="(description)", labels=labels, web_url="", author_id=0, author_username="someone",
                      source_branch="feature", target_branch="main", sha="0" * 40)
    tasking_dir = Path(args.tasking_dir) if args.tasking_dir else cfg.agent.tasking_dir
    t = resolve_tasking(tasking_dir, mr, Path(args.repo) if args.repo else None, cfg.tasking.repo_instruction_files)
    tools = merge_tools(readonly_tools(cfg.review.allow_shell, []) + review_tools() + [SUBMIT_REVIEW_TOOL], t,
                        {SUBMIT_REVIEW})
    print(f"Role: reviewer\nLayers: {t.describe()}")
    print(f"Model override: {t.model or '(default ' + cfg.llm.model + ')'}")
    print(f"Max comments: {t.max_comments or cfg.review.max_comments}")
    print(f"Tools: {', '.join(tools)}")
    if args.prompt:
        print("\n===== SYSTEM PROMPT =====\n" + build_review_system_prompt(
            agent_name=cfg.agent.name, mr=mr, max_comments=t.max_comments or cfg.review.max_comments, tasking=t,
            thoroughness=cfg.review.thoroughness))
        print("===== TASK MESSAGE =====\n" + build_review_task_message(mr, parse_diff(""), 1000, "agent"))
    return 0


def cmd_healthcheck(cfg: Config, args: argparse.Namespace) -> int:
    from .state import StateStore

    hb = StateStore(cfg.agent.state_dir).read_heartbeat()
    if not hb:
        print("unhealthy: no heartbeat yet")
        return 1
    age = time.time() - hb["ts"]
    limit = args.max_age or max(120, 3 * min(cfg.poll.interval_seconds, 30) + 60)
    if age > limit:
        print(f"unhealthy: heartbeat is {age:.0f}s old (limit {limit}s)")
        return 1
    print(f"healthy: heartbeat {age:.0f}s ago, cycle {hb.get('cycle')}, active {hb.get('active')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gitlab-agent", description=__doc__)
    parser.add_argument("-c", "--config", help="Path to agent.yaml (default $GITLAB_AGENT_CONFIG or /etc/gitlab-agent/agent.yaml)")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="Run the polling loop forever")
    sub.add_parser("once", help="Poll once, work any eligible issues, then exit")
    p = sub.add_parser("process", help="Work one item now: an issue (developer) or merge request (reviewer)")
    p.add_argument("project", help="Project ID or full path")
    p.add_argument("iid", type=int, help="Issue IID (developer) or merge request IID (reviewer)")
    p.add_argument("--dry-run", action="store_true",
                   help="Run the agent but don't label, comment, push, open a request or approve")
    p.add_argument("--mr", action="store_true",
                   help="Developer: treat IID as one of the agent's merge requests and run a follow-up round "
                        "(failed pipeline, review threads and comments)")
    p = sub.add_parser("check", help="Validate config and connectivity to GitLab and the model gateway")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--skip-tool-check", action="store_true",
                   help="don't test that the model calls tools and gets a long prompt whole")
    p.add_argument("--context-tokens", type=int, default=None, metavar="N",
                   help="size of the long-prompt test (default 8000, capped by the run's context budget; 0 = skip it)")
    p = sub.add_parser("show-tasking", help="Show which tasking layers, tools and prompt apply to an issue")
    p.add_argument("--project", required=True, help="Full project path, e.g. group/project")
    p.add_argument("--iid", type=int, default=1)
    p.add_argument("--labels", help="Comma-separated issue labels")
    p.add_argument("--title")
    p.add_argument("--repo", help="Local checkout to read repository instructions from")
    p.add_argument("--tasking-dir", help="Override agent.tasking_dir (preview a local tasking directory)")
    p.add_argument("--prompt", action="store_true", help="Print the assembled prompts")
    p = sub.add_parser("learn-history", help="Learn from human review comments on merged merge requests "
                                             "(reviewer: review checklist; developer: lessons)")
    p.add_argument("--project", help="Only this project (full path); default: every project the agent can see "
                                     "(or selection.projects)")
    p.add_argument("--since", help="Only merge requests updated after this date, e.g. 2026-01-01")
    p.add_argument("--limit", type=int, default=100, help="Newest N merged merge requests (default 100)")
    p.add_argument("--batch-size", type=int, default=8, help="Merge requests per reflection call (default 8)")
    p.add_argument("--dry-run", action="store_true", help="Show what would be learned; write nothing")
    p.add_argument("--force", action="store_true", help="Also go through merge requests already learned from")
    p = sub.add_parser("decisions-eval", help="Score finished merge requests with the approval check, to choose "
                                              "decisions.approve.threshold (read-only)")
    p.add_argument("--project", help="Only this project (path or id)")
    p.add_argument("--limit", type=int, default=30, help="Newest N merged and N closed merge requests (default 30)")
    p = sub.add_parser("models", help="List the gateway's models and show which model each step would use")
    p.add_argument("--no-probe", action="store_true", help="Don't try a tool call with each candidate")
    p.add_argument("--all-steps", action="store_true", help="Every role's steps, not only this role's")
    p = sub.add_parser("healthcheck", help="Exit non-zero if the loop's heartbeat is stale (for Docker HEALTHCHECK)")
    p.add_argument("--max-age", type=int)

    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    setup_logging(cfg.logging.level, cfg.logging.format)
    handlers = {
        "run": cmd_run, "once": cmd_once, "process": cmd_process, "check": cmd_check,
        "show-tasking": cmd_show_tasking, "healthcheck": cmd_healthcheck, "learn-history": cmd_learn_history,
        "decisions-eval": cmd_decisions_eval, "models": cmd_models,
    }
    return handlers[args.command](cfg, args)


if __name__ == "__main__":
    sys.exit(main())
