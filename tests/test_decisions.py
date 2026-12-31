"""Decision checks: the reviewer's approval and fixed-finding checks, the client, the chat fallback."""

from __future__ import annotations

import json

from gitlab_agent.decisions import Decider, choice, parse_answers, predicate

from .test_review import CLEAN, GREET, REVIEWER, gl, open_mr, push_branch, reviewer  # noqa: F401  (gl is a fixture)
from .test_review_complete import FIXED, first_review_then_push, submit

# The checks of each role's own work are tested on their own (test_checks.py); here they stay out of the way.
OFF_CHECKS = {f"decisions__{k}": {"enabled": False} for k in ("review_check", "plan", "result", "new_issues")}
ON = {"decisions__enabled": True, "decisions__model": "decider", "decisions__post_advisory_scores": True, **OFF_CHECKS}
GATE = {"mode": "gate"}


def questions_of(req) -> list[dict]:
    """The questions of a /v1/systemone (keyed object) or /v1/decisions (list) request, each with its name."""
    q = req["questions"]
    return [{"name": k, **v} for k, v in q.items()] if isinstance(q, dict) else q


def text_of(req) -> str:
    return req.get("state", req.get("input"))


def answers(**values):
    """A decisions responder: yes/no name -> probability, choice name -> (choice, p)."""
    def respond(req):
        out = []
        for q in questions_of(req):
            v = values.get(q["name"], values.get("*"))
            if q["type"] in ("predicate", "noul"):
                out.append({"type": "predicate", "name": q["name"], "probability": v})
            else:
                value, p = v
                options = [c["value"] for c in q["choices"]] if "choices" in q else list(q["criteria"])
                probs = [{"value": o, "probability": p if o == value else (1 - p) / 2} for o in options]
                out.append({"type": "choice", "name": q["name"], "choice": value, "probabilities": probs,
                            "confidence": p})
        return {"answers": out}
    return respond


# ----------------------------------------------------------------------------- approval check
def test_confident_check_approves_and_says_so(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, worker, forge, cfg, llm = reviewer(build, CLEAN, **ON)
    llm.decide = answers(safe_to_approve=0.93)
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    assert mr["approved_by"] == [REVIEWER["id"]]
    req = llm.decision_requests[0]
    assert req["model"] == "decider" and req["_path"] == "/v1/systemone"
    q = req["questions"]["safe_to_approve"]
    assert q["type"] == "noul" and q["instructions"] == "Can this merge request be approved as it is?"
    assert q["criteria"]["true"].startswith("the change is correct") and q["criteria"]["false"].startswith("anything")
    assert "+def greet(name):" in req["state"]
    assert "Small, correct helper." not in req["state"]           # independent: it never sees the review
    assert "approval check: 93% (decisions:decider)" in mr["notes"][-1]["body"]
    log = [json.loads(l) for l in (tmp_path / "state" / "decisions.jsonl").read_text().splitlines()]
    assert log[0]["purpose"] == "review.approve" and log[0]["ref"] == "group/demo!1"


def test_unsure_check_holds_the_approval_for_a_human(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, review__request_reviewers_on_approve=["alice"],
                                review__mention_on_approve=["@alice"], decisions__approve=GATE, **ON)
    llm.decide = answers(safe_to_approve=0.41)
    (o,) = service.run_once()
    assert o.status == "held", o.detail
    assert mr["approved_by"] == []
    note = mr["notes"][-1]["body"]
    assert "needs a human to approve" in note and "rates it 41% safe to approve as is (needs 80%" in note
    assert "it rated the change 41% likely to be safe to approve as it is, and automatic approval needs 80%" in note
    assert "**What to do:** someone who can approve" in note and "Nothing is needed from the author" in note
    assert "@alice" in note and 7 in mr["reviewer_ids"]
    assert "agent-review::needs-human" in mr["labels"] and "agent-review::approved" not in mr["labels"]
    assert service.run_once() == []                       # recorded as reviewed: not asked again for this commit


def test_threshold_is_configurable(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, decisions__approve={**GATE, "threshold": 0.4}, **ON)
    llm.decide = answers(safe_to_approve=0.41)
    (o,) = service.run_once()
    assert o.status == "approved" and mr["approved_by"] == [REVIEWER["id"]]


def test_chat_model_stands_in_when_there_is_no_decision_model(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    emulated = [("answer_questions", {"safe_to_approve": {"answer": True, "confidence": 0.9}})]
    service, *_, llm = reviewer(build, CLEAN + [emulated], **ON)     # llm.decide unset: /v1/decisions is a 404
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    assert len(llm.decision_requests) == 1                          # tried first
    asked = llm.requests[-1]
    assert asked["tools"][0]["function"]["name"] == "answer_questions" and asked["temperature"] == 0
    assert "chat model's own confidence" in mr["notes"][-1]["body"]


def test_when_nothing_can_answer_the_setting_decides(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_ = reviewer(build, CLEAN, decisions__fallback="none", **ON)
    (o,) = service.run_once()
    assert o.status == "approved"                                   # default: approve as before

    mr2 = open_mr(gl, tmp_path, "feature/other", {"other.py": GREET}, title="Other")
    service, *_ = reviewer(build, CLEAN, decisions__fallback="none",
                           decisions__approve={**GATE, "when_unavailable": "hold"}, **ON)
    (o2,) = service.run_once()
    assert o2.status == "held" and mr2["approved_by"] == []
    assert "couldn't give a usable answer (nothing could answer it)" in mr2["notes"][-1]["body"]
    assert mr["iid"] != mr2["iid"]


def test_off_by_default(build, gl, tmp_path):
    open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN)
    llm.decide = answers(safe_to_approve=0.01)
    (o,) = service.run_once()
    assert o.status == "approved" and llm.decision_requests == []


def test_dry_run_reports_the_check_without_posting(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, worker, forge, cfg, llm = reviewer(build, CLEAN, decisions__approve=GATE, **ON)
    llm.decide = answers(safe_to_approve=0.2)
    o = worker.process(forge.get_merge_request(1, mr["iid"]), dry_run=True)
    assert o.status == "dry_run" and o.review["held"] is True and "20%" in o.review["approval_check"]
    assert mr["notes"] == [] and mr["approved_by"] == []


# ----------------------------------------------------------------------------- fixed-finding check
def test_fix_the_check_doubts_stays_open(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit("Fixed.", previous=[{"id": thread["id"], "status": "fixed",
                                                                    "note": "add() now adds."}])], **ON)
    llm.decide = answers(finding_0=("partly", 0.6), safe_to_approve=0.99)
    (o,) = service.run_once()
    assert o.status == "concerns" and mr["approved_by"] == []
    asked = llm.decision_requests[0]
    q = questions_of(asked)[0]
    assert q["name"] == "finding_0" and "add() subtracts" in q["instructions"]
    assert q["criteria"] == {"fixed": "the problem is gone", "partly": "some of it is still there",
                             "not_fixed": "the problem is still there"}
    assert "+    return a + b" in text_of(asked)                         # judged on the changes since the review
    reply = thread["notes"][-1]["body"]
    assert reply.startswith("🤔 Not confirmed fixed in") and "rates it 20% likely fixed" in reply
    assert not thread["notes"][0]["resolved"]
    assert "🤔 not confirmed fixed `calc.py:2`" in mr["notes"][-1]["body"]


def test_fix_the_check_confirms_is_resolved_and_approved(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit("Fixed.", previous=[{"id": thread["id"], "status": "fixed"}])], **ON)
    llm.decide = answers(finding_0=("fixed", 0.92), safe_to_approve=0.95)
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    assert thread["notes"][-1]["body"].startswith("✅ Fixed in")
    assert all(n["resolved"] for n in thread["notes"] if n["resolvable"])
    assert [questions_of(q)[0]["name"] for q in llm.decision_requests] == ["finding_0", "safe_to_approve"]


def test_resolved_check_can_be_turned_off(build, gl, tmp_path):
    mr, thread = first_review_then_push(build, gl, tmp_path, {"calc.py": FIXED})
    service, *_, llm = reviewer(build, [submit("Fixed.", previous=[{"id": thread["id"], "status": "fixed"}])],
                                decisions__resolved={"enabled": False}, **ON)
    llm.decide = answers(finding_0=("not_fixed", 0.99), safe_to_approve=0.95)
    (o,) = service.run_once()
    assert o.status == "approved"
    assert [questions_of(q)[0]["name"] for q in llm.decision_requests] == ["safe_to_approve"]


# ----------------------------------------------------------------------------- client
def test_parse_answers_handles_every_type():
    got = parse_answers({"answers": [
        {"type": "predicate", "name": "p", "probability": 0.7},
        {"type": "choice", "name": "c", "choice": True, "probabilities": [{"value": True, "probability": 0.8},
                                                                          {"value": False, "probability": 0.2}],
         "confidence": 0.6},
        {"type": "score", "name": "s", "score": 1.4, "probabilities": [{"value": 0, "label": "low", "probability": 0.2},
                                                                      {"value": 1, "label": "mid", "probability": 0.5}],
         "confidence": 0.5},
        {"type": "refusal", "name": "r"},
    ]})
    assert got["p"].p() == 0.7 and got["c"].choice == "True" and got["c"].p() == 0.8 and got["c"].p("False") == 0.2
    assert got["s"].score == 1.4 and got["s"].probabilities == {"low": 0.2, "mid": 0.5}
    assert got["r"].refused


def test_long_input_is_cut_and_the_decisions_endpoint_gets_the_openai_format(make_config, tmp_path):
    from .fakes import FakeLLM
    llm = FakeLLM([])
    try:
        cfg = make_config(llm.url, decisions__enabled=True, decisions__model="d", decisions__max_input_chars=1000,
                          decisions__endpoint="decisions")
        llm.decide = answers(a=0.5, b=("x", 0.9))
        from gitlab_agent.llm import LLMClient
        r = Decider(cfg, LLMClient(cfg.llm)).ask("A" * 5000, [predicate("a", "?"), choice("b", "?", [("x", "an x"),
                                                                                                    ("y", "")])],
                                                 purpose="t")
        req = llm.decision_requests[0]
        assert req["_path"] == "/v1/decisions"
        assert len(req["input"]) < 1100 and "[… cut …]" in req["input"]
        assert req["questions"][1] == {"type": "choice", "name": "b", "instructions": "?",
                                       "choices": [{"value": "x", "description": "an x"}, {"value": "y"}]}
        assert r.get("b").choice == "x" and not r.emulated
    finally:
        llm.close()


# ----------------------------------------------------------------------------- commands
def test_decisions_eval_scores_merged_and_closed_merge_requests(build, gl, tmp_path, capsys):
    import argparse

    from gitlab_agent.cli import cmd_decisions_eval

    good = open_mr(gl, tmp_path, "feature/good", {"greet.py": GREET}, title="Good")
    bad = open_mr(gl, tmp_path, "feature/bad", {"bad.py": "eval(input())\n"}, title="Bad")
    good["state"], bad["state"] = "merged", "closed"
    _, _, _, cfg, llm = reviewer(build, [], **ON)
    llm.decide = lambda req: {"answers": [{"type": "predicate", "name": "safe_to_approve",
                                           "probability": 0.2 if "eval(input())" in text_of(req) else 0.9}]}
    assert cmd_decisions_eval(cfg, argparse.Namespace(project="group/demo", limit=10)) == 0
    out = capsys.readouterr().out
    assert "2 scored (1 merged, 1 closed without merging)" in out
    assert "  0.80    | 1/1" in out and "| 0/1" in out
    csvs = list((tmp_path / "state").glob("decisions-eval-*.csv"))
    assert len(csvs) == 1 and "group/demo!" in csvs[0].read_text()
    assert gl.mrs[0]["notes"] == [] and gl.mrs[0]["approved_by"] == []        # read-only


def test_check_reports_the_decision_model(build, gl, capsys):
    import argparse

    from gitlab_agent.cli import cmd_check

    _, _, _, cfg, llm = reviewer(build, ["ok"], **ON)
    llm.decide = lambda req: {"answers": [{"type": "predicate", "name": "check", "probability": 0.97}]}
    assert cmd_check(cfg, argparse.Namespace(skip_llm=False, skip_tool_check=True)) == 0
    assert "Decisions (decider): decisions:decider: 97% yes" in capsys.readouterr().out


def test_parse_answers_accepts_the_system_one_shape():
    """As returned for a vLLM-served model (gemma-4-12b) through LiteLLM."""
    got = parse_answers({
        "model": "gemma-4-12b",
        "answers": {
            "should_split": {"type": "noul", "noul": 0.9968273166810936,
                             "probabilities": {"yes": 0.9968273166810936, "no": 0.00317268331890635},
                             "confidence": 0.9967412203968854},
            "finding_0": {"type": "choice", "choice": "fixed",
                          "probabilities": {"fixed": 0.7, "partly": 0.2, "not_fixed": 0.1}, "confidence": 0.6},
            "level": {"type": "score", "score": 2.2, "probabilities": {"low": 0.1, "mid": 0.5, "high": 0.4}},
        },
        "object": "structured_decision",
        "diagnostics": {"should_split": {"label_mass": 0.9999, "argmax_is_label": True}},
    })
    a = got["should_split"]
    assert a.type == "predicate" and round(a.p(), 4) == 0.9968 and a.describe() == "100% yes"
    assert got["finding_0"].choice == "fixed" and got["finding_0"].p("partly") == 0.2
    assert got["level"].score == 2.2 and got["level"].probabilities["mid"] == 0.5


def test_system_one_shaped_reply_drives_the_split_check(make_config):
    from gitlab_agent.llm import LLMClient

    from .fakes import FakeLLM
    llm = FakeLLM([])
    try:
        cfg = make_config(llm.url, decisions__enabled=True, decisions__model="decider")
        llm.decide = lambda req: {"answers": {"should_split": {"type": "noul", "noul": 0.97,
                                                               "probabilities": {"yes": 0.97, "no": 0.03}}}}
        r = Decider(cfg, LLMClient(cfg.llm)).ask("issue", [predicate("should_split", "?")], purpose="t")
        assert r.get("should_split").p() == 0.97 and not r.emulated
    finally:
        llm.close()


TYPO_REPLY = {   # gemma-4-12b via vLLM, asked whether "Fix the typo in the README heading" should be split
    "model": "gemma-4-12b",
    "answers": {"should_split": {"type": "noul", "noul": 0.8519528019683106,
                                 "probabilities": {"yes": 0.8519528019683106, "no": 0.1480471980316895},
                                 "confidence": 0.017313195284707834}},
    "object": "structured_decision",
    "diagnostics": {"should_split": {"label_mass": 0.020321777503059166, "argmax_is_label": False}},
}


def ask_once(make_config, reply, question="should_split", **overrides):
    from gitlab_agent.llm import LLMClient

    from .fakes import FakeLLM
    llm = FakeLLM([])
    try:
        cfg = make_config(llm.url, decisions__enabled=True, decisions__model="decider", **overrides)
        llm.decide = lambda req: reply
        return Decider(cfg, LLMClient(cfg.llm)).ask("Fix the typo in the README heading.",
                                                    [predicate(question, "?")], purpose="t")
    finally:
        llm.close()


def test_answer_built_from_a_sliver_of_probability_is_no_answer(make_config):
    r = ask_once(make_config, TYPO_REPLY)
    assert r.get("should_split") is None                 # not "85% yes"
    assert "top token wasn't yes/no" in r.why("should_split") and "only 2% of its probability" in r.why("should_split")
    assert r.answers["should_split"].describe().startswith("no usable answer")


def test_label_mass_is_recovered_from_confidence_without_diagnostics(make_config):
    reply = {"answers": {"should_split": {k: v for k, v in TYPO_REPLY["answers"]["should_split"].items()}}}
    r = ask_once(make_config, reply)
    assert r.get("should_split") is None and "only 2% of the model's probability" in r.why("should_split")
    good = {"answers": {"should_split": {"type": "noul", "noul": 0.9968, "probabilities": {"yes": 0.9968, "no": 0.0032},
                                         "confidence": 0.9967}},
            "diagnostics": {"should_split": {"label_mass": 0.9999, "argmax_is_label": True}}}
    assert ask_once(make_config, good).get("should_split").p() == 0.9968


def test_min_label_mass_is_configurable(make_config):
    reply = {**TYPO_REPLY, "diagnostics": {"should_split": {"label_mass": 0.4, "argmax_is_label": True}}}
    assert ask_once(make_config, reply).get("should_split") is None
    assert ask_once(make_config, reply, decisions__min_label_mass=0.3).get("should_split") is not None


def test_unusable_split_answer_means_one_merge_request(build, gitlab, tmp_path):
    from .test_stacking import BIG, finish, write
    gitlab.add_issue(1, 1, "Greeting toolkit", BIG)
    service, *_, llm = build([write("greet.py", "x = 1\n"), finish("All of it")], **ON)
    llm.decide = lambda req: {**TYPO_REPLY, "answers": {"should_split": {**TYPO_REPLY["answers"]["should_split"],
                                                                         "noul": 0.99}}}
    (o,) = service.run_once()
    assert o.status == "mr_opened" and len(gitlab.mrs) == 1
    saved = json.loads((tmp_path / "state" / "splits" / "group_demo_1.json").read_text())
    assert saved["split"] is False and "no usable answer" in saved["source"]


def test_unusable_approval_answer_follows_when_unavailable(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, decisions__approve={**GATE, "when_unavailable": "hold"}, **ON)
    llm.decide = lambda req: {"answers": [{"type": "predicate", "name": "safe_to_approve", "probability": 0.99}],
                              "diagnostics": {"safe_to_approve": {"label_mass": 0.05, "argmax_is_label": False}}}
    (o,) = service.run_once()
    assert o.status == "held" and mr["approved_by"] == []
    assert "couldn't give a usable answer (the model's top token wasn't yes/no" in mr["notes"][-1]["body"]


def test_yes_no_questions_carry_criteria_for_true_and_false():
    from gitlab_agent.review.worker import APPROVE_QUESTION
    from gitlab_agent.stacking import SPLIT_QUESTION
    for q in (APPROVE_QUESTION, SPLIT_QUESTION):
        s1 = q.to_systemone()
        assert s1["type"] == "noul" and set(s1["criteria"]) == {"true", "false"}
        assert "Answer yes if" not in s1["instructions"]                    # the question stays readable
        api = q.to_api()                                                   # /v1/decisions has no criteria field
        assert api["type"] == "predicate" and "criteria" not in api
        assert "\nAnswer yes if " in api["instructions"] and "\nAnswer no if " in api["instructions"]
    assert "a typo or wording fix" in SPLIT_QUESTION.criteria["false"]
    assert predicate("x", "Q?").to_systemone() == {"type": "noul", "instructions": "Q?"}   # criteria are optional


def test_systemone_request_shapes():
    from gitlab_agent.decisions import Question
    q = choice("c", "Which?", [("a", "first"), ("b", "")])
    assert q.to_systemone() == {"type": "choice", "instructions": "Which?", "criteria": {"a": "first", "b": "b"}}
    assert Question("score", "s", "How?", levels=["low", "high"]).to_systemone() == {
        "type": "score", "instructions": "How?", "criteria": ["low", "high"]}
    got = parse_answers({"answers": {"s": {"type": "score", "score": 0.95, "confidence": 0.86,
                                           "legend": {"0": "calm", "1": "annoyed"},
                                           "probabilities": {"0": 0.07, "1": 0.93}}}})
    assert got["s"].probabilities == {"calm": 0.07, "annoyed": 0.93} and got["s"].score == 0.95


def test_approval_wording_comes_from_the_config(build, gl, tmp_path):
    open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, decisions__approve={"instructions": "Ship it as is?",
                                                                  "criteria": {"false": "anything is off"}}, **ON)
    llm.decide = answers(safe_to_approve=0.95)
    service.run_once()
    q = llm.decision_requests[0]["questions"]["safe_to_approve"]
    assert q["instructions"] == "Ship it as is?" and q["criteria"]["false"] == "anything is off"
    assert q["criteria"]["true"].startswith("the change is correct")


def test_criteria_accept_bare_yaml_true_false_keys(tmp_path):
    import yaml
    from gitlab_agent.config import SplitGate
    raw = yaml.safe_load("criteria:\n  true: several parts\n  false: one change\n")
    assert set(raw["criteria"]) == {True, False}          # what YAML hands over
    gate = SplitGate(**raw)
    assert gate.criteria == {"true": "several parts", "false": "one change"}


def test_a_later_approval_replaces_the_needs_human_label(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN + CLEAN, decisions__approve=GATE, **ON)
    llm.decide = answers(safe_to_approve=0.41)
    (o,) = service.run_once()
    assert o.status == "held" and "agent-review::needs-human" in mr["labels"]
    push_branch(gl, "feature/greet", {"greet.py": GREET + "# tidy\n"}, tmp_path)   # a new commit
    gl.refresh_mr(mr)
    gl.set_pipeline(mr, "success")
    llm.decide = answers(safe_to_approve=0.95)
    (o2,) = service.run_once()
    assert o2.status == "approved", o2.detail
    assert "agent-review::approved" in mr["labels"] and "agent-review::needs-human" not in mr["labels"]


def test_an_unusable_answer_with_hold_explains_itself(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, decisions__approve={**GATE, "when_unavailable": "hold"},
                                decisions__fallback="none", **ON)
    llm.decide = lambda req: (500, {"error": "down"})
    (o,) = service.run_once()
    assert o.status == "held", o.detail
    note = mr["notes"][-1]["body"]
    assert "and it couldn't give a usable answer this time." in note and "agent-review::needs-human" in mr["labels"]


def test_advisory_by_default_a_low_score_still_approves_and_says_so(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, **ON)
    llm.decide = answers(safe_to_approve=0.41)
    (o,) = service.run_once()
    assert o.status == "approved", o.detail
    assert mr["approved_by"] == [REVIEWER["id"]] and "agent-review::approved" in mr["labels"]
    assert "agent-review::needs-human" not in mr["labels"]
    note = mr["notes"][-1]["body"]
    assert "no concerns, approved" in note and "**Second opinion (advisory):**" in note
    assert "rated the change 41% likely to be safe to approve as it is, below the 80% it would need" in note
    assert "doesn't block approval here" in note and "advisory only" in note
    assert o.review["held"] is False and o.review["advisory_doubt"] is True


def test_advisory_with_a_high_score_adds_only_the_small_print(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_, llm = reviewer(build, CLEAN, **ON)
    llm.decide = answers(safe_to_approve=0.93)
    (o,) = service.run_once()
    note = mr["notes"][-1]["body"]
    assert o.status == "approved" and "Second opinion" not in note and "approval check: 93%" in note


def test_advisory_ignores_hold_when_nothing_can_answer(build, gl, tmp_path):
    mr = open_mr(gl, tmp_path, "feature/greet", {"greet.py": GREET})
    service, *_ = reviewer(build, CLEAN, decisions__fallback="none",
                           decisions__approve={"when_unavailable": "hold"}, **ON)
    (o,) = service.run_once()
    assert o.status == "approved" and mr["approved_by"] == [REVIEWER["id"]]
    note = mr["notes"][-1]["body"]
    assert "and it couldn't give a usable answer this time." in note and "Second opinion (advisory)" in note


def test_advisory_mode_is_the_default():
    from gitlab_agent.config import ApproveGate
    assert ApproveGate().mode == "advisory"
