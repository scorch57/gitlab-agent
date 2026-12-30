"""Context limits from the config or, per model, from the gateway (context.py)."""
from __future__ import annotations

import argparse
import logging

import pytest

from gitlab_agent.agent.loop import AgentRunner
from gitlab_agent.cli import cmd_models
from gitlab_agent.config import RunnerSection
from gitlab_agent.context import context_budget
from gitlab_agent.model_select import catalog_for

from .test_model_select import gateway, rules
from .test_planning import EXECUTE
from .test_stacking import BIG, ON as SPLIT_ON, split_says
from .test_units import _history

GATEWAY = {"runner__context_source": "gateway", "runner__max_context_tokens": 90000,
           "runner__max_context_chars": 200000}


def test_config_is_the_default_and_never_asks_the_gateway(build):
    *_, cfg, llm = build([], llm__model="big", runner__max_context_tokens=90000, runner__max_context_chars=200000)
    gateway(llm)
    b = context_budget(cfg)
    assert (b.tokens, b.chars, b.source) == (90000, 200000, "config") and not llm.catalog_gets


def test_gateway_gives_each_model_its_own_budget_with_selection_off(build):
    *_, cfg, llm = build([], llm__model="big", **GATEWAY)
    gateway(llm)
    assert not cfg.model_selection.enabled
    b = context_budget(cfg)
    assert (b.tokens, b.chars, b.source, b.window) == (96000, 240000, "gateway", 120000)    # above the local 90,000
    assert context_budget(cfg, "small").tokens == 26214                                     # and below it


def test_fraction_and_the_rules_file_change_the_budget(build):
    *_, cfg, llm = build([], runner__context_fraction=0.5, **GATEWAY)
    gateway(llm)
    rules(cfg, {"models": {"big": {"context_tokens": 40000}}})
    assert context_budget(cfg, "big").tokens == 20000
    assert context_budget(cfg, "small").tokens == 16384


def test_a_model_without_a_limit_falls_back_to_the_config(build, caplog):
    *_, cfg, llm = build([], **GATEWAY)
    gateway(llm)
    with caplog.at_level(logging.WARNING):
        b = context_budget(cfg, "coding-agent")
    assert (b.tokens, b.chars, b.source) == (90000, 200000, "fallback")
    assert "no context limit for coding-agent" in caplog.text


def test_an_outage_keeps_the_last_known_limit_and_a_failed_first_read_is_retried(build):
    *_, cfg, llm = build([], **GATEWAY)
    assert context_budget(cfg, "big").source == "fallback"         # info endpoints not answering yet
    gateway(llm)
    sel = catalog_for(cfg)
    sel._fetched -= 61
    assert context_budget(cfg, "big").tokens == 96000              # didn't wait for refresh_minutes
    llm.group_info = llm.model_info = None
    sel.catalog(refresh=True)
    assert context_budget(cfg, "big").tokens == 96000


def test_the_smallest_deployment_behind_a_name_counts(build):
    *_, cfg, llm = build([], **GATEWAY)
    gateway(llm, info=[{"model_name": "big", "model_info": {"max_input_tokens": n}} for n in (120000, 50000)])
    assert context_budget(cfg, "big").tokens == 40000


@pytest.mark.parametrize("source,limit", [("config", None), ("gateway", 5000)])
def test_a_run_compacts_to_the_budget_of_its_model(build, monkeypatch, gitlab, source, limit):
    gitlab.add_issue(1, 1, "Add greeting", "Please add hello.")
    seen = []
    real = AgentRunner._compact

    def spy(self, messages, last=0, budget=None):
        seen.append(budget)
        return real(self, messages, last, budget)
    monkeypatch.setattr(AgentRunner, "_compact", spy)
    service, *_, llm = build(EXECUTE, llm__model="tiny", runner__context_source=source)
    gateway(llm, ids=("tiny",), groups=[{"model_group": "tiny", "max_input_tokens": 6250, "mode": "chat"}])
    service.run_once()
    assert seen and {b.source for b in seen} == {source}
    if limit:
        assert {b.tokens for b in seen} == {limit}


def test_compact_uses_the_budget_over_the_section(build):
    *_, cfg, llm = build([], **GATEWAY)
    gateway(llm, groups=[{"model_group": "tiny", "max_input_tokens": 1500}])
    r = AgentRunner(None, RunnerSection(max_context_chars=10**6), "a")
    msgs = _history()
    r._compact(msgs, 0, context_budget(cfg, "tiny"))               # 1,200 tokens = 3,000 characters
    assert sum(r._chars(m) for m in msgs) <= 3200


def test_split_parts_are_sized_to_the_selected_model(build, gitlab):
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, cfg, llm = build(EXECUTE, model_selection__enabled=True, **GATEWAY, **SPLIT_ON)
    gateway(llm)
    rules(cfg, {"steps": {"developer.execute": {"models": ["small"], "min_context": 1}}})
    llm.decide = split_says(0.1)
    service.run_once()
    assert "about 26,214 tokens" in llm.decision_requests[0]["state"]


@pytest.mark.parametrize("over,want", [
    ({"runner__max_context_tokens": 90000}, "works within ~90,000 tokens (from the config); the gateway allows 120,000"),
    ({"runner__max_context_tokens": 130000}, "TOO LARGE"),
    (GATEWAY, "works within ~96,000 tokens (80% of the gateway's 120,000)"),
])
def test_models_command_compares_the_limits(build, capsys, over, want):
    *_, cfg, llm = build([], llm__model="big", **over)
    gateway(llm)
    cmd_models(cfg, argparse.Namespace(all_steps=False, no_probe=True))
    assert want in capsys.readouterr().out
