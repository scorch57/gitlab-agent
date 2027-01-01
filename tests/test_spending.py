"""Keeping to the gateway's dollar budget (spending.py)."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import pytest

from gitlab_agent.failures import SPEND, FailureLog, classify_result, classify_text
from gitlab_agent.llm import LLMClient
from gitlab_agent.model_select import ModelSelector
from gitlab_agent.spending import BudgetSpent, tracker_for

from .test_model_select import rules
from .test_review import gl  # noqa: F401  (a fixture)

REFUSED = (429, {"error": {"message": "Budget has been exceeded! Current cost: 5.01, Max budget: 5.0",
                           "type": "budget_exceeded", "code": "429"}})
PRICES = [{"model_name": "big", "model_info": {"input_cost_per_token": 1e-5, "output_cost_per_token": 1e-5}},
          {"model_name": "mid", "model_info": {"input_cost_per_token": 1e-6, "output_cost_per_token": 1e-6}},
          {"model_name": "tiny", "model_info": {"input_cost_per_token": 1e-9, "output_cost_per_token": 1e-9}},
          {"model_name": "coding-agent", "model_info": {"input_cost_per_token": 1e-3, "output_cost_per_token": 1e-3}}]


def headers(spend, limit=None):
    return {"x-litellm-key-spend": str(spend), **({"x-litellm-key-max-budget": str(limit)} if limit is not None else {})}


def history(tracker, kind="issue", cost=1.0, n=5):
    tracker.history[kind] = [{"prompt": 100_000, "completion": 0, "cost": cost}] * n


@pytest.fixture
def client(build):
    def make(script, **kw):
        service, _w, _f, cfg, llm = build(script, **kw)
        return service.llm, tracker_for(cfg), llm, cfg
    return make


# ============================================================================ what the gateway says
@pytest.mark.parametrize("streams", [True, False])
def test_spend_and_limit_come_from_the_reply(client, streams):
    chat, tracker, llm, cfg = client(["hello"], llm__stream=streams)
    llm.model_info, llm.extra_headers = PRICES, headers(2.0, 5)
    chat.chat([{"role": "user", "content": "hi"}])
    s = tracker.status
    assert s.limit == 5.0
    # a stream's headers are sent before the reply, so its own cost (120 tokens x $0.001) is added
    assert s.spend == pytest.approx(2.12 if streams else 2.0)


def test_a_key_without_a_budget_changes_nothing(client):
    chat, tracker, llm, _ = client(["hello"])
    llm.extra_headers = {**headers(205.5), "x-litellm-key-max-budget": "None"}
    chat.chat([{"role": "user", "content": "hi"}])
    history(tracker, cost=1000)
    assert tracker.status.limit is None and not tracker.status.spent
    assert tracker.too_large_now("issue", "x") is None and tracker.saving("issue") == ""
    tracker._checked = 0
    tracker.refresh(chat)
    assert len(llm.requests) == 1                 # and it isn't asked for with model calls


def test_key_info_gives_the_reset_date(client):
    chat, tracker, llm, _ = client([])
    when = datetime.now(timezone.utc) + timedelta(days=2)
    llm.key_info = {"spend": 4.0, "max_budget": 10.0, "budget_reset_at": when.isoformat()}
    status = tracker.refresh(chat)
    assert status.left == 6.0 and status.resets_at == pytest.approx(when.timestamp())
    assert when.strftime("%Y-%m-%d") in status.describe() and not llm.requests


def test_numbers_survive_a_restart(client, make_config):
    chat, tracker, llm, cfg = client(["a"])
    llm.extra_headers = headers(5, 5)
    with tracker.task("issue", "g/p#1"):
        chat.chat([{"role": "user", "content": "hi"}])
    again = type(tracker)(cfg)
    assert again.status.spent and again.items["g/p#1"]["prompt"] == 100


# ============================================================================ used up
def test_no_call_is_made_once_it_is_used_up_and_a_reset_is_noticed(client):
    chat, tracker, llm, _ = client(["a", "ok", "b"])
    llm.extra_headers = headers(5, 5)
    chat.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(BudgetSpent):
        chat.chat([{"role": "user", "content": "hi"}])
    assert len(llm.requests) == 1
    llm.extra_headers = headers(0.0, 5)           # the gateway began a new cycle
    assert tracker.refresh(chat).spent            # not asked again all the time
    tracker._checked = 0
    assert not tracker.refresh(chat).spent and llm.requests[-1]["max_tokens"] == 1
    assert chat.chat([{"role": "user", "content": "hi"}]).content == "b"


@pytest.mark.parametrize("streams", [True, False])
def test_a_refusal_counts_even_without_a_known_limit(client, streams):
    chat, tracker, llm, _ = client([REFUSED, REFUSED, "ok"], llm__stream=streams)      # e.g. the team's budget
    with pytest.raises(BudgetSpent):
        chat.chat([{"role": "user", "content": "hi"}])
    assert tracker.status.spent
    tracker._checked = 0
    assert tracker.refresh(chat).spent            # still refused
    tracker._checked = 0
    assert not tracker.refresh(chat).spent


def test_only_a_budget_refusal_is_taken_for_one():
    assert classify_text("Model gateway error: RateLimitError: Error code: 429 - too many requests")[0] == "temporary"
    assert classify_text(f"Model gateway error: RateLimitError: Error code: 429 - {REFUSED[1]}")[0] == SPEND
    assert classify_result("exhausted", "ran out of budget")[0] == "budget"


def test_issue_interrupted_by_the_budget_is_continued_by_itself(gitlab, build):
    gitlab.add_issue(1, 1, "Greet", "Add greet.txt")
    work = [("write_file", {"path": "greet.txt", "content": "hello\n"})]
    service, worker, forge, cfg, llm = build([work, REFUSED, "ok", *[[("finish", {"summary": "Done", "commit_message": "Add"})]] * 3])
    issue = forge.list_assigned_issues()[0]
    service.run_once()
    labels = forge.current_labels(issue.project_id, issue.iid, kind="issue")
    assert cfg.labels.failed in labels
    rec = FailureLog(cfg.agent.state_dir).get(issue.ref)
    assert rec.kind == SPEND
    assert any("budget ran out while I was working" in n.body for n in forge.load_notes(issue, 50))
    n = len(llm.requests)
    service.run_once()                            # no budget: nothing is started or asked
    assert len(llm.requests) == n
    tracker = tracker_for(cfg)
    tracker._checked = 0
    rec.at = time.time() - 3600
    FailureLog(cfg.agent.state_dir).put(issue.ref, rec)
    service.run_once()                            # the gateway answers again
    assert cfg.labels.review in forge.current_labels(issue.project_id, issue.iid, kind="issue")


# ============================================================================ too large
def test_issue_waits_if_it_would_cost_more_than_is_left(gitlab, build):
    gitlab.add_issue(1, 1, "Greet", "Add greet.txt")
    service, worker, forge, cfg, llm = build([])
    tracker = tracker_for(cfg)
    issue = forge.list_assigned_issues()[0]
    history(tracker, cost=1.0)
    tracker.status.limit, tracker.status.spend, tracker._checked = 5.0, 4.5, time.time()
    source = service.source.issues
    assert source.find_work(set(), 1) == [] and source.find_work(set(), 1) == []
    said = [n.body for n in forge.load_notes(issue, 50) if "too large for what's left" in n.body]
    assert len(said) == 1 and "$1.00" in said[0] and "$0.50 of $5.00" in said[0]
    tracker.status.spend = 0.0
    assert source.find_work(set(), 1)
    history(tracker, cost=50.0)                   # dearer than any cycle: a full budget still lets it start
    assert source.find_work(set(), 1)


def test_estimate_needs_history_and_uses_the_models_price(client):
    _, tracker, llm, _ = client([])
    llm.model_info = PRICES
    history(tracker, n=4)
    assert tracker.estimate("issue") is None
    history(tracker, cost=2.0, n=5)
    assert tracker.estimate("issue") == 2.0
    assert tracker.estimate("issue", "mid") == pytest.approx(0.1)      # 100k tokens at $1 per million
    tracker.items["x"] = {"prompt": 1, "completion": 0, "cost": 3.0}
    assert tracker.needs("issue", "x") == 3.0


def test_cost_of_all_attempts_counts_once_the_work_is_finished(client):
    chat, tracker, llm, _ = client(["a", "b"])
    for ok in (False, True):
        with tracker.task("issue", "g/p#1") as finished:
            chat.chat([{"role": "user", "content": "hi"}])
            finished(ok)
        assert ("g/p#1" in tracker.items) is not ok
    assert [r["prompt"] for r in tracker.history["issue"]] == [200]


def test_issue_that_used_a_whole_budget_is_split_without_asking(gitlab, build):
    gitlab.add_issue(1, 1, "Greet", "Add greet.txt")
    parts = {"parts": [{"title": "One", "description": "first"}, {"title": "Two", "description": "second"}]}
    service, worker, forge, cfg, llm = build([[("submit_parts", parts)]])
    from gitlab_agent.stacking import decide_split

    plan = decide_split(cfg, None, service.llm, forge.list_assigned_issues()[0], gate=cfg.decisions.split, forced=True)
    assert plan.split and [p.title for p in plan.parts] == ["One", "Two"]
    tracker = tracker_for(cfg)
    tracker.status.limit = 2.0
    tracker.items["x"] = {"cost": 2.5}
    assert tracker.too_large_ever("x") and not tracker.too_large_ever("y")


# ============================================================================ model choice
@pytest.mark.parametrize("spend,expected", [(0.0, "big"), (4.5, "mid")])
def test_cheaper_model_is_preferred_when_little_is_left(build, spend, expected):
    *_, cfg, llm = build([], model_selection__enabled=True)
    llm.model_ids, llm.model_info = ["big", "mid", "tiny"], PRICES
    rules(cfg, {"models": {"big": {"tags": ["large"]}, "mid": {"tags": ["ok"]}, "tiny": {"tags": ["toy"]}},
                "steps": {"default": {"prefer": ["large", "ok"]}}})
    tracker = tracker_for(cfg)
    tracker.status.limit, tracker.status.spend = 5.0, spend
    sel = ModelSelector(cfg, LLMClient(cfg.llm)).select("developer.execute", probe=False)
    assert sel.model == expected                  # never `tiny`: the rule doesn't name it
    assert ("cheaper models first" in sel.reason) is (spend > 0)


def test_cheaper_model_when_the_usual_one_would_not_fit(build):
    *_, cfg, llm = build([], model_selection__enabled=True)
    llm.model_ids, llm.model_info = ["big", "mid"], PRICES
    rules(cfg, {"steps": {"default": {"models": ["big", "mid"]}}})
    tracker = tracker_for(cfg)
    tracker.status.limit, tracker.status.spend = 1.5, 1.0        # a third is left, but `big` would take $1
    history(tracker)
    assert ModelSelector(cfg, LLMClient(cfg.llm)).select("developer.execute", probe=False).model == "mid"


# ============================================================================ free (local) models next to paid ones
def paid_and_local(build, **kw):
    service, _w, forge, cfg, llm = build(["hello", "again"], model_selection__enabled=True, model_selection__probe=False, **kw)
    llm.model_ids = ["paid", "local"]
    llm.model_info = [{"model_name": "paid", "model_info": {"input_cost_per_token": 1e-5, "output_cost_per_token": 1e-5}},
                      {"model_name": "local", "model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0}}]
    rules(cfg, {"steps": {"default": {"models": ["paid", "local"]}}})
    return service, cfg, llm, tracker_for(cfg)


def test_work_goes_on_with_a_free_model_once_the_budget_is_used_up(gitlab, build):
    gitlab.add_issue(1, 1, "Greet", "Add greet.txt")
    service, cfg, llm, tracker = paid_and_local(build)
    select = lambda: ModelSelector(cfg, service.llm).select("developer.execute").model       # noqa: E731
    tracker.status.limit, tracker.status.spend, tracker._checked = 5.0, 0.0, time.time()
    history(tracker)
    assert select() == "paid"
    tracker.status.spend = 5.0
    assert select() == "local" and service._has_budget()
    assert service.source.issues.find_work(set(), 1)               # nothing to wait for either
    assert service.llm.chat([{"role": "user", "content": "hi"}], model="local").content == "hello"
    with pytest.raises(BudgetSpent):
        service.llm.chat([{"role": "user", "content": "hi"}], model="paid")


def test_a_free_reply_does_not_mean_there_is_budget_again(build):
    service, cfg, llm, tracker = paid_and_local(build)
    tracker.refused("Budget has been exceeded")
    service.llm.chat([{"role": "user", "content": "hi"}], model="local")
    assert tracker.status.spent


def test_without_a_free_model_in_the_rule_nothing_starts(build):
    service, cfg, llm, tracker = paid_and_local(build)
    rules(cfg, {"steps": {"default": {"models": ["paid"]}}})
    tracker.status.limit, tracker.status.spend, tracker._checked = 5.0, 5.0, time.time()
    assert not service._has_budget()


# ============================================================================ when it resets
def test_reset_date_is_picked_up_once_the_key_may_read_it_even_while_working(client):
    chat, tracker, llm, _ = client(["a", "b"])
    llm.extra_headers = headers(1, 5)
    chat.chat([{"role": "user", "content": "hi"}])
    tracker.refresh(chat)                                          # the key may not read it yet
    asked = llm.catalog_gets.count("/key/info")
    when = time.time() + 3600
    llm.key_info = {"spend": 1.0, "max_budget": 5.0, "budget_reset_at": datetime.fromtimestamp(when, timezone.utc).isoformat()}
    assert tracker.refresh(chat).resets_at is None                 # not at every poll
    assert llm.catalog_gets.count("/key/info") == asked == 1
    tracker._info_at = time.time() - 31 * 60
    chat.chat([{"role": "user", "content": "hi"}])                 # a fresh reply doesn't put it off
    assert tracker.refresh(chat).resets_at == pytest.approx(when, abs=1)


def test_the_next_reset_is_asked_for_after_one(client):
    chat, tracker, llm, _ = client(["a"])
    nxt = time.time() + 86400
    tracker.status.limit, tracker.status.spend, tracker.status.resets_at = 5.0, 4.0, time.time() - 1
    tracker._checked = tracker._info_at = time.time()
    llm.extra_headers = headers(0.0, 5)
    chat.chat([{"role": "user", "content": "hi"}])                 # spend fell: a new cycle
    llm.key_info = {"spend": 0.0, "max_budget": 5.0, "budget_reset_at": datetime.fromtimestamp(nxt, timezone.utc).isoformat()}
    status = tracker.refresh(chat)
    assert status.resets_at == pytest.approx(nxt, abs=1) and status.left == 5.0
