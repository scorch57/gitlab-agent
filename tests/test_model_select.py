"""Choosing a model per step from the gateway's catalog and a rules file (model_select.py)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from gitlab_agent.cli import cmd_check, cmd_models
from gitlab_agent.llm import LLMClient
from gitlab_agent.model_select import ModelSelector, Rules

from .test_planning import EXECUTE, PLANNER
from .test_review import CLEAN, GREET, gl, open_mr, reviewer  # noqa: F401  (gl is a fixture)

ON = {"model_selection__enabled": True}
GROUPS = [
    {"model_group": "big", "max_input_tokens": 120000, "supports_function_calling": True, "mode": "chat"},
    {"model_group": "small", "max_input_tokens": 32768, "supports_function_calling": True, "mode": "chat"},
    {"model_group": "embed", "max_input_tokens": 8192, "mode": "embedding"},
    {"model_group": "notools", "max_input_tokens": 200000, "supports_function_calling": False, "mode": "chat"},
]
INFO = [{"model_name": "big", "model_info": {"agent_tags": ["large", "local"]}},
        {"model_name": "small", "model_info": {"agent_tags": "small, local"}}]


def rules(cfg, data) -> Path:
    path = Path(cfg.agent.tasking_dir) / "models.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data))
    return path


def gateway(llm, ids=("big", "small", "embed", "notools", "coding-agent"), groups=GROUPS, info=INFO):
    llm.model_ids, llm.group_info, llm.model_info = list(ids), groups, info
    # `notools` can't call tools: it answers the probe in text
    llm.probe = lambda model: ("I can't call tools." if model == "notools"
                               else [("report_check", {"code": "amber-7319"})])


def selector(cfg):
    return ModelSelector(cfg, LLMClient(cfg.llm))


def chat_models(llm) -> list[str]:
    """The model of each real (non-probe) chat request."""
    return [r["model"] for r in llm.requests if [t["function"]["name"] for t in r.get("tools") or []] != ["report_check"]]


# ============================================================================ catalog
def test_catalog_merges_gateway_info_custom_tags_and_rules(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    rules(cfg, {"models": {"small": {"context_tokens": 16000, "tags": ["cheap"]}, "coding-agent": {"exclude": True},
                           "alias-only": {"tags": ["large"], "tools": True}, "*o*s": {"tags": ["pattern"]}}})
    cat = selector(cfg).catalog()
    assert cat["big"].context == 120000 and cat["big"].tools is True and cat["big"].tags == {"large", "local"}
    assert cat["small"].context == 16000 and cat["small"].tags == {"small", "local", "cheap"}   # rules win on facts
    assert cat["embed"].mode == "embedding"
    assert cat["notools"].tools is None              # LiteLLM's false only means "no data": the probe decides
    assert cat["notools"].tags == {"pattern"} and "pattern" not in cat["big"].tags
    assert cat["coding-agent"].exclude and cat["alias-only"].tags == {"large"}
    assert cat["big"].sources == ["models", "model_group/info", "model/info"]
    assert "rules" in cat["small"].sources and cat["alias-only"].sources == ["rules"]
    assert {"/v1/models", "/model_group/info", "/model/info"} <= set(llm.catalog_gets)


def test_a_gateway_without_info_endpoints_still_lists_models(build):
    *_, cfg, llm = build([], **ON)
    llm.model_ids = ["big", "small"]                       # group_info/model_info stay 403/404
    s = selector(cfg)
    cat = s.catalog()
    assert sorted(cat) == ["big", "small"] and cat["big"].context is None and cat["big"].tools is None
    assert any("model_group/info" in n and "403" in n for n in s.notes)


def test_the_catalog_is_kept_until_refresh_minutes(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    s = selector(cfg)
    s.catalog()
    n = len(llm.catalog_gets)
    s.catalog()
    assert len(llm.catalog_gets) == n
    s.catalog(refresh=True)
    assert len(llm.catalog_gets) > n


# ============================================================================ choosing
def test_filters_and_preferences(build):
    *_, cfg, llm = build([], runner__max_context_tokens=60000, **ON)
    gateway(llm)
    rules(cfg, {"models": {"coding-agent": {"exclude": True}},
                "steps": {"default": {"prefer": ["small", "large"]}, "reviewer.review": {"require": ["large"]},
                          "manager.plan": {"avoid": ["local"]}}})
    s = selector(cfg)
    sel = s.select("developer.execute")
    # small is preferred but its window is below the run's 60,000-token budget
    assert sel.model == "big" and "preferred tags large" in sel.reason and "window 120,000" in sel.reason
    why = dict(sel.rejected)
    assert why["small"] == "window 32,768 < 60,000" and why["embed"] == "a embedding model"
    assert "notools" not in why                        # ranked below big, so never probed
    assert why["coding-agent"] == "excluded in the rules"
    assert s.select("reviewer.review").model == "big"
    m = s.select("manager.plan")
    assert m.model is None and "configured model" in m.reason and dict(m.rejected)["big"] == "has tag local"
    assert dict(m.rejected)["small"] == "has tag local"


def test_an_explicit_model_list_is_tried_in_order(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    rules(cfg, {"steps": {"developer.execute": {"models": ["missing", "notools", "sm*", "big"], "min_context": 0}}})
    sel = selector(cfg).select("developer.execute")
    assert sel.model == "small" and sel.reason == "#3 in the step's model list"
    assert list(dict(sel.rejected)) == ["notools"]


def test_the_configured_model_wins_a_tie(build):
    *_, cfg, llm = build([], llm__model="small", **ON)
    gateway(llm, groups=[{**g, "max_input_tokens": 50000} for g in GROUPS[:2]], info=[])
    rules(cfg, {"steps": {"default": {}}})
    assert selector(cfg).select("developer.execute").model == "small"


def test_a_candidate_that_wont_call_tools_is_passed_over_and_probes_are_cached(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    llm.probe = lambda model: "Sure, the code is amber-7319." if model == "big" else [("report_check", {"code": "amber-7319"})]
    rules(cfg, {"steps": {"default": {"prefer": ["large", "small"], "min_context": 0}}})
    s = selector(cfg)
    sel = s.select("developer.execute")
    assert sel.model == "small" and "probe failed: answered in text" in dict(sel.rejected)["big"]
    s.select("reviewer.review")
    assert llm.probed == ["big", "small"]                       # cached: not probed again
    assert s.select("developer.execute", probe=False).model == "big"


def test_tool_calls_written_as_text_still_count(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    llm.probe = lambda model: '{"name": "report_check", "arguments": {"code": "amber-7319"}}'
    rules(cfg, {"steps": {"default": {"prefer": ["large"], "min_context": 0}}})
    assert selector(cfg).select("developer.execute").model == "big"


def test_without_a_rule_or_when_off_the_configured_model_stays(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    s = selector(cfg)
    sel = s.select("developer.execute")
    assert sel.model is None and "no rule for developer.execute or default in models.yaml" in sel.reason
    rules(cfg, {"steps": {"default": {"prefer": ["large"]}}})
    d = s.select("decisions")                                   # default never picks a decision model
    assert d.model is None and "no `decisions` rule" in d.reason
    *_, cfg2, llm2 = build([])
    gateway(llm2)
    assert selector(cfg2).select("developer.execute").reason == "automatic model selection is off"
    assert llm2.catalog_gets == []


def test_followup_falls_back_to_the_execute_rule_and_unknown_steps_warn(build, caplog):
    r = Rules({"steps": {"developer.execute": {"prefer": ["x"]}, "reviewer": {}}}, "models.yaml")
    assert r.rule_for("developer.followup").prefer == ["x"]
    assert "names steps that don't exist: reviewer" in caplog.text


def test_a_broken_rules_file_is_ignored(build, caplog):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    path = Path(cfg.agent.tasking_dir) / "models.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("- just\n- a list\n")
    assert selector(cfg).select("developer.execute").model is None
    assert "Ignoring model rules" in caplog.text


# ============================================================================ in the roles
def test_the_developer_works_and_plans_with_the_chosen_models(build, gitlab):
    gitlab.add_issue(1, 1, "Add greet()", "greet(name) should return a greeting.")
    service, *_, cfg, llm = build(PLANNER + EXECUTE, runner__max_context_tokens=30000, **ON)
    gateway(llm)
    rules(cfg, {"steps": {"developer.execute": {"prefer": ["small"]}, "developer.plan": {"prefer": ["large"]}}})
    (o,) = service.run_once()
    assert o.status == "mr_opened", o.detail
    assert chat_models(llm) == ["big", "big", "small", "small"]   # planning turned on by the rule
    assert "planned by model `big`" in gitlab.comments(1, 1)[-1]


def test_a_model_pinned_in_tasking_wins(build, gitlab):
    gitlab.add_issue(1, 1, "Add greet()", "greet(name) should return a greeting.")
    service, *_, cfg, llm = build(EXECUTE, **ON)
    gateway(llm)
    rules(cfg, {"steps": {"default": {"prefer": ["large"]}}})
    g = Path(cfg.agent.tasking_dir) / "global"
    g.mkdir(parents=True, exist_ok=True)
    (g / "config.yaml").write_text("model: pinned-model\n")
    service.run_once()
    assert set(chat_models(llm)) == {"pinned-model"} and llm.probed == []


def test_the_reviewer_reviews_with_the_chosen_model(build, gl, tmp_path):
    open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, worker, forge, cfg, llm = reviewer(build, CLEAN, **ON)
    gateway(llm)
    rules(cfg, {"steps": {"reviewer.review": {"require": ["large"], "min_context": 0}}})
    (o,) = service.run_once()
    assert o.status == "approved" and set(chat_models(llm)) == {"big"}


def test_decision_checks_use_the_chosen_decision_model(build, gl, tmp_path):
    from .test_decisions import answers
    open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, worker, forge, cfg, llm = reviewer(build, CLEAN, decisions__enabled=True, decisions__model="fixed",
                                                decisions__review_check={"enabled": False}, **ON)
    gateway(llm, ids=("big", "big-decisions"))
    llm.decide = answers(safe_to_approve=0.95)
    rules(cfg, {"models": {"*-decisions": {"tags": ["decisions"]}},
                "steps": {"decisions": {"require": ["decisions"]}}})
    (o,) = service.run_once()
    assert [r["model"] for r in llm.decision_requests] == ["big-decisions"]
    assert "decisions:big-decisions" in o.review["approval_check"]
    assert "big-decisions" not in llm.probed                   # decision models aren't tool-probed


# ============================================================================ commands
def test_models_command_lists_the_catalog_and_choices(build, capsys):
    *_, cfg, llm = build([], runner__max_context_tokens=60000)       # works even with selection off
    gateway(llm)
    rules(cfg, {"models": {"coding-agent": {"exclude": True}}, "steps": {"default": {"prefer": ["large"]}}})
    assert cmd_models(cfg, argparse.Namespace(no_probe=True, all_steps=False)) == 0
    out = capsys.readouterr().out
    assert "big" in out and "context 120,000; tools; tags large, local  [models, model_group/info, model/info]" in out
    assert "Selection off (model_selection.enabled: false)" in out
    assert "developer.execute: big, preferred tags large" in out and "small (window 32,768 < 60,000)" in out
    assert "reviewer.review" not in out and llm.probed == []
    cmd_models(cfg, argparse.Namespace(no_probe=True, all_steps=True))
    assert "reviewer.review: big" in capsys.readouterr().out


def test_check_reports_the_selection(build, capsys):
    *_, cfg, llm = build(["ok"], **ON)
    gateway(llm)
    rules(cfg, {"steps": {"default": {"prefer": ["large"], "min_context": 0}}})
    cmd_check(cfg, argparse.Namespace(skip_llm=False, skip_tool_check=True))
    out = capsys.readouterr().out
    assert "Model selection: on (rules " in out and "  developer.execute: big" in out
    assert "developer.plan" not in out                         # planning is off and the rules don't name it


def test_follow_ups_use_the_followup_or_execute_rule(build, gitlab, tmp_path):
    from .test_followup import agent_mr, fix_and_finish
    mr = agent_mr(gitlab, tmp_path)
    mr["notes"].append(gitlab.note(gitlab.alice, "The build job is failing."))
    service, worker, forge, cfg, llm = build(fix_and_finish(), **ON)
    gateway(llm)
    rules(cfg, {"steps": {"developer.execute": {"prefer": ["small"], "min_context": 0}}})
    (o,) = service.run_once()
    assert o.status == "fixed", o.detail
    assert set(chat_models(llm)) == {"small"}


def test_follow_ups_plan_with_the_chosen_planning_model(build, gitlab, tmp_path):
    from .test_followup import agent_mr, fix_and_finish
    mr = agent_mr(gitlab, tmp_path)
    mr["notes"].append(gitlab.note(gitlab.alice, "The build job is failing."))
    service, worker, forge, cfg, llm = build(PLANNER + fix_and_finish(), **ON)
    gateway(llm)
    rules(cfg, {"steps": {"developer.followup": {"prefer": ["small"], "min_context": 0},
                          "developer.plan": {"prefer": ["large"], "min_context": 0}}})
    (o,) = service.run_once()
    assert o.status == "fixed", o.detail
    assert chat_models(llm)[:2] == ["big", "big"] and set(chat_models(llm)[2:]) == {"small"}


def test_the_manager_plans_with_the_chosen_model(build, gitlab, tmp_path):
    from .test_manager import ISSUE_A, STATUS, manager
    service, *_, cfg, llm = manager(build, [[("create_issue", ISSUE_A)], [("submit_status", STATUS)]], tmp_path, **ON)
    gateway(llm)
    rules(cfg, {"steps": {"manager.plan": {"models": ["big"]}}})
    (o,) = service.run_once()
    assert o.created == ["#1"] and set(chat_models(llm)) == {"big"}



def test_tools_false_in_the_rules_is_a_hard_no(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    rules(cfg, {"models": {"big": {"tools": False}}, "steps": {"default": {"prefer": ["large"], "min_context": 0}}})
    sel = selector(cfg).select("developer.execute")
    assert sel.model != "big" and dict(sel.rejected)["big"] == "no tool calling" and "big" not in llm.probed


def test_gateway_true_is_taken(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    assert selector(cfg).catalog()["big"].tools is True


def test_models_not_listed_for_this_key_are_never_picked(build, capsys):
    *_, cfg, llm = build([], **ON)
    gateway(llm, ids=("small",))                       # big is in the info endpoints only
    rules(cfg, {"steps": {"default": {"prefer": ["large"], "min_context": 0}}})
    sel = selector(cfg).select("developer.execute")
    assert sel.model == "small" and dict(sel.rejected)["big"] == "not in /v1/models for this key"
    assert "big" not in llm.probed
    cmd_models(cfg, argparse.Namespace(no_probe=True, all_steps=False))
    assert "tags large, local; not in /v1/models" in capsys.readouterr().out


def test_a_decision_mode_model_is_only_for_the_decisions_step(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm, ids=("big", "judge"), groups=GROUPS[:1] + [{"model_group": "judge", "mode": "decisions"}])
    rules(cfg, {"models": {"judge": {"tags": ["decisions", "large"]}},
                "steps": {"default": {"prefer": ["large"], "min_context": 0}, "decisions": {"require": ["decisions"]}}})
    s = selector(cfg)
    assert s.select("decisions").model == "judge"
    sel = s.select("developer.execute")
    assert sel.model == "big" and dict(sel.rejected)["judge"] == "a decisions model"


def test_probes_use_a_short_timeout_without_retries(build):
    *_, cfg, llm = build([], model_selection__probe_timeout_seconds=7, llm__max_retries=3, **ON)
    gateway(llm)
    rules(cfg, {"steps": {"default": {"prefer": ["large"], "min_context": 0}}})
    s = selector(cfg)
    assert s.probe_llm.client.timeout == 7 and s.probe_llm.client.max_retries == 0
    assert s.llm.client.timeout == cfg.llm.timeout_seconds and s.llm.client.max_retries == 3   # the work keeps its own
    used = []
    real = s.probe_llm.chat
    s.probe_llm.chat = lambda *a, **k: used.append(k.get("model")) or real(*a, **k)
    s.llm.chat = lambda *a, **k: (_ for _ in ()).throw(AssertionError("probe used the normal client"))
    assert s.select("developer.execute").model == "big" and used == ["big"]


def test_a_model_whose_server_is_down_fails_its_probe(build):
    *_, cfg, llm = build([], **ON)
    gateway(llm)
    llm.probe = lambda model: (500, {"error": "backend down"}) if model == "big" else [("report_check", {"code": "amber-7319"})]
    rules(cfg, {"steps": {"default": {"prefer": ["large", "small"], "min_context": 0}}})
    sel = selector(cfg).select("developer.execute")
    assert sel.model == "small" and dict(sel.rejected)["big"].startswith("probe failed: InternalServerError")
