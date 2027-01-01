"""Checks of each role's own work, through the decision model (README "Checking each step").

Every check is one yes/no question about what a step produced, judged from the task and the work itself:

| Check | Role | Asked about |
|---|---|---|
| `decisions.review_check` | reviewer | the review's summary and comments against the diff: does it cover the changes? |
| `decisions.plan` | developer | the planning model's plan against the issue: will it resolve the issue? |
| `decisions.result` | developer | the diff against the issue (not the developer's own summary): does it do what's asked? |
| `decisions.new_issues` | manager | a new issue against the goal and the open issues: does it advance the goal, without duplicating? |

`mode: advisory` (default) only reports the score where people see it. `mode: gate` redoes the step once with
the doubt as feedback when it scores below the threshold, and if the second try still scores low, carries on but
flags it (`decisions.flag_label`). A check that can't give a usable answer never blocks anything.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from .decisions import Decider, Question, customized, predicate

log = logging.getLogger(__name__)

REVIEW_COVERS = predicate(
    "review_covers_changes",
    "Does this automated review actually cover the changes in this merge request?",
    true=("the review's summary and comments are about the changed files and what the changes actually do, it "
          "accounts for every significant part of the diff, and its conclusions follow from the diff"),
    false=("the review is generic, skips changed files or significant parts of the change, describes things that "
           "aren't in the diff, or reaches conclusions the diff doesn't support"))

PLAN_RESOLVES = predicate(
    "plan_resolves_issue",
    "Will carrying out this plan fully resolve the issue?",
    true=("the plan addresses every requirement in the issue with concrete steps in the right places, including "
          "tests where the issue or project calls for them"),
    false=("the plan misses requirements, works on the wrong thing, is too vague to follow, or would change things "
           "the issue doesn't ask for"))

CHANGES_RESOLVE = predicate(
    "changes_resolve_issue",
    "Do these changes do what the issue asks?",
    true=("the diff implements every requirement in the issue, correctly and completely, with tests where the issue "
          "or project calls for them"),
    false=("something the issue asks for is missing, wrong or only partly done, or the diff changes things the "
           "issue doesn't call for"))

ISSUE_ADVANCES = predicate(
    "issue_advances_goal",
    "Does this new issue move the goal forward, without duplicating work that is already open or done?",
    true=("the issue is clearly part of what the goal needs, is specific enough for a developer to do, and isn't "
          "already covered by an open or closed issue"),
    false=("the issue isn't needed for the goal, repeats or overlaps an existing issue, or is too vague to act on"))


def asks_for_nothing(decider: Decider, gate: Any, mr: Any, points: list[str], purpose: str) -> set[int]:
    """Indexes of the review points that name no fault: praise, notes, and "this is correct, but consider ...". Only a clear answer counts:
    dropping a real problem would be worse than keeping a pointless remark."""
    if not (gate.enabled and points and decider.enabled):
        return set()
    result = decider.ask(f"# Merge request {mr.ref}: {mr.title}\n\n{(mr.description or '')[:3000]}", [predicate(
        f"point_{i}",
        f"A code review raised this point: «{p[:1500]}». Does it name something that is actually wrong, missing or risky in the "
        "code as it is?",
        true="it says what goes wrong, is missing, insecure, untested or not as asked, and in which case, even if politely "
             "worded",
        false="it says the code is right or works, praises or describes it, only wonders whether something might be a problem "
              "or might be needed ('is correct, but consider whether ...') without naming a case where it goes wrong, or only "
              "prefers another way to write the same thing") for i, p in enumerate(points)], purpose=purpose, ref=mr.ref)
    out = set()
    for i in range(len(points)):
        a = result.get(f"point_{i}") if result else None
        if a is not None and a.probability is not None and not a.unusable and 1 - a.probability >= gate.threshold:
            out.add(i)
    return out


def quietly_changes_results(decider: Decider, gate: Any, ref: str, issue: Any, diff: str, people: str = "") -> bool:
    """Whether a change made for an automated reviewer's suggestion quietly gives users fewer or other results than the issue
    promises. Such a suggestion can sound sensible, and the criteria's examples often don't reach the case it changes."""
    if not (gate.enabled and decider.enabled and diff.strip()):
        return False
    text = f"# Issue: {issue.title}\n\n{(issue.description or '')[:8000]}\n\n"
    if people:
        text += f"# What people asked for since (this counts like the issue)\n\n{people[:3000]}\n\n"
    result = decider.ask(text + f"# The change\n\n```diff\n{diff[:8000]}\n```", [predicate(
        "fewer_results",
        "Look at every condition, limit or early exit this change adds. When one takes effect, does the user get fewer or other "
        "results than the issue promises, without an error message?",
        true="the change adds a `break`, `return`, clamp, default or skip that quietly changes the result",
        false="it adds no such thing, or the program then prints an error and exits non-zero")],
        purpose="followup.keeps_to_issue", ref=ref)
    a = result.get("fewer_results") if result else None
    return bool(a is not None and a.probability is not None and not a.unusable and a.probability >= gate.threshold)


LABELS = {"review_check": "review check", "plan": "plan check", "result": "result check", "new_issues": "goal check"}


@dataclass
class CheckResult:
    name: str                  # the config key: review_check, plan, result, new_issues
    what: str                  # plain words for the subject: "the review", "the plan", ...
    probability: float | None  # None: no usable answer
    threshold: float
    gate: bool                 # mode: gate
    source: str = ""
    why: str = ""              # why there was no usable answer
    retried: bool = False      # gate mode redid the step after a low score
    public: bool = True        # mentioned in GitLab; False: only in the log (decisions.post_advisory_scores)

    @property
    def usable(self) -> bool:
        return self.probability is not None

    @property
    def low(self) -> bool:
        return self.usable and self.probability < self.threshold   # type: ignore[operator]

    @property
    def retry(self) -> bool:
        """Gate mode, low, and not yet redone: redo the step with `feedback`."""
        return self.gate and self.low and not self.retried

    @property
    def flagged(self) -> bool:
        """Gate mode, and still low after the second try: carry on, but flag it for a human."""
        return self.gate and self.low and self.retried

    def score(self) -> str:
        """Technical one-liner for small print and logs."""
        label = LABELS.get(self.name, f"{self.name} check")
        if not self.usable:
            return f"{label}: no usable answer ({self.why})"
        return (f"{label}: {self.probability:.0%}"
                + (f", below {self.threshold:.0%}" if self.low else "")
                + (" after a second try" if self.retried else "")
                + (f" ({self.source})" if self.source else "")
                + ("" if self.gate else ", advisory"))

    def doubt(self, claim: str) -> str:
        """A plain sentence for people when the score is low, e.g. claim = "to do what the issue asks"."""
        p = f"{self.probability:.0%}" if self.usable else "?"
        text = f"a separate model rated {self.what} {p} likely {claim}, below the {self.threshold:.0%} "
        text += "it needs" if self.gate else "it would need if the check were enforced"
        if self.retried:
            text += ", even after a second try"
        return text

    def feedback(self, claim: str, advice: str) -> str:
        """What the step is told when gate mode sends it back once."""
        return (f"## A check of {self.what}\nA separate model was asked whether {self.what} is likely {claim}, and "
                f"rated it {self.probability:.0%} (it needs {self.threshold:.0%}). It gives a number, not reasons. "
                f"{advice}")


def run_check(decider: Decider, cfg: Any, name: str, what: str, question: Question, text: str, *,
              purpose: str, ref: str = "", retried: bool = False) -> CheckResult | None:
    """Ask the `decisions.<name>` check about `text`. None when the check is off."""
    gate = getattr(cfg.decisions, name)
    if not (cfg.decisions.enabled and gate.enabled):
        return None
    res = CheckResult(name, what, None, gate.threshold, gate.mode == "gate", retried=retried,
                      public=gate.mode == "gate" or cfg.decisions.post_advisory_scores)
    result = decider.ask(text, [customized(question, gate)], purpose=purpose, ref=ref)
    a = result.get(question.name) if result else None
    if a is None or a.probability is None:
        res.why = result.why(question.name) if result else "nothing could answer it"
        return res
    res.probability, res.source = a.probability, result.note()
    if not res.public:
        log.info("%s: %s", ref, res.score())
    return res
