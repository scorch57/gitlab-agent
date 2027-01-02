"""Typed checks with probabilities: "is this safe to approve?", "is this finding fixed?", "should this be split?".

The framework asks these at fixed checkpoints (they are never a tool the model can call). With
``decisions.model`` set, questions go to the gateway's ``POST /v1/systemone`` (System One format, the default;
yes/no questions carry ``criteria`` for true and false) or ``POST /v1/decisions`` (OpenAI Decisions format).
LiteLLM serves both for decision models, including a self-hosted vLLM. Each answer comes back with a
probability, which the checkpoint compares with its threshold.

Without a decision model, or when the call fails, ``decisions.fallback: chat`` asks the chat model for the same
typed answers plus a self-reported confidence. That keeps every checkpoint working, but the numbers are less
calibrated, so they're marked ``emulated`` in the log and in comments.

Every decision is appended to ``<state_dir>/decisions.jsonl`` so thresholds can be checked against what
humans later did (see ``gitlab-agent decisions-eval``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class Choice:
    value: str
    description: str = ""


@dataclass
class Question:
    type: str                       # "predicate" | "choice" | "score"
    name: str
    instructions: str
    choices: list[Choice] = field(default_factory=list)   # choice
    levels: list[str] = field(default_factory=list)       # score: labels from lowest to highest
    criteria: dict[str, str] = field(default_factory=dict)  # predicate: {"true": ..., "false": ...}

    def full_instructions(self) -> str:
        """The instructions with the yes/no criteria written in, for formats that have no criteria field."""
        text = self.instructions
        if self.criteria.get("true"):
            text += f"\nAnswer yes if {self.criteria['true']}."
        if self.criteria.get("false"):
            text += f"\nAnswer no if {self.criteria['false']}."
        return text

    def to_api(self) -> dict[str, Any]:
        """OpenAI Decisions format (POST /v1/decisions). It has no criteria field, so they're folded into the
        instructions, which is what LiteLLM does with System One criteria for OpenAI models too."""
        q: dict[str, Any] = {"type": self.type, "name": self.name, "instructions": self.full_instructions()}
        if self.type == "choice":
            q["choices"] = [{"value": c.value, **({"description": c.description} if c.description else {})}
                            for c in self.choices]
        elif self.type == "score":
            q["levels"] = [{"label": l} for l in self.levels]
        return q

    def to_systemone(self) -> dict[str, Any]:
        """System One format (POST /v1/systemone): yes/no is `noul` with `criteria: {true, false}`, a choice's
        criteria map each label to its description, and a score's criteria list the levels, lowest first."""
        q: dict[str, Any] = {"type": "noul" if self.type == "predicate" else self.type,
                             "instructions": self.instructions}
        if self.type == "predicate":
            if self.criteria:
                q["criteria"] = {k: v for k, v in self.criteria.items() if v}
        elif self.type == "choice":
            q["criteria"] = {c.value: c.description or c.value for c in self.choices}
        elif self.type == "score":
            q["criteria"] = list(self.levels)
        return q


def predicate(name: str, question: str, *, true: str = "", false: str = "") -> Question:
    """A yes/no question. `true` and `false` say what each answer means, so the model isn't left to guess where
    the line is. They're sent as System One `criteria` (or folded into the instructions for /v1/decisions)."""
    return Question("predicate", name, question, criteria={k: v for k, v in (("true", true), ("false", false)) if v})


def customized(q: Question, gate: Any) -> Question:
    """`q` with the wording from a config gate (`instructions`, `criteria.true` / `criteria.false`) applied."""
    instructions = getattr(gate, "instructions", None) or q.instructions
    criteria = {**q.criteria, **{k: v for k, v in (getattr(gate, "criteria", None) or {}).items() if v}}
    return Question(q.type, q.name, instructions, choices=list(q.choices), levels=list(q.levels), criteria=criteria)


def choice(name: str, instructions: str, options: list[tuple[str, str]]) -> Question:
    return Question("choice", name, instructions, choices=[Choice(v, d) for v, d in options])


@dataclass
class Answer:
    name: str
    type: str                                   # predicate | choice | score | refusal
    probability: float | None = None            # predicate: P(yes); choice: P(the chosen value)
    choice: str | None = None
    score: float | None = None                  # score: probability-weighted level index
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None
    label_mass: float | None = None             # share of the model's probability on valid answers (diagnostics)
    argmax_is_label: bool | None = None         # was the model's top token a valid answer? (diagnostics)
    unusable: str = ""                          # why the answer can't be trusted, if it can't

    @property
    def refused(self) -> bool:
        return self.type == "refusal"

    def p(self, value: str | None = None) -> float | None:
        """P(yes) for a predicate, or P(value) for a choice (default: the chosen value)."""
        if self.type == "predicate":
            return self.probability
        if self.type == "choice":
            return self.probabilities.get(value or self.choice or "", self.probability if value is None else None)
        return self.confidence

    def describe(self) -> str:
        if self.refused:
            return "declined to answer"
        if self.unusable:
            return f"no usable answer ({self.unusable})"
        if self.type == "predicate":
            return f"{(self.probability or 0) * 100:.0f}% yes"
        if self.type == "choice":
            return f"{self.choice} ({(self.p() or 0) * 100:.0f}%)"
        return f"level {self.score} ({(self.confidence or 0) * 100:.0f}% confident)"


@dataclass
class DecisionResult:
    answers: dict[str, Answer]
    source: str                 # "decisions:<model>" or "chat:<model>"
    emulated: bool              # True when the chat model stood in for a decision model
    usage: dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> Answer | None:
        """The answer, or None if there's none, it was declined, or it can't be trusted (see `why`)."""
        a = self.answers.get(name)
        return None if a is None or a.refused or a.unusable else a

    def why(self, name: str) -> str:
        a = self.answers.get(name)
        if a is None:
            return "no answer came back"
        if a.refused:
            return "the model declined to answer"
        return a.unusable

    def note(self) -> str:
        return "the chat model's own confidence, not a calibrated decision model" if self.emulated else self.source


def _probs(raw: Any, key: str) -> dict[str, float]:
    """Per-value probabilities, as a list of {value|label, probability} or as a {value: probability} map."""
    if isinstance(raw, dict):
        return {str(k): _f(v) or 0.0 for k, v in raw.items()}
    out: dict[str, float] = {}
    for p in raw or []:
        if isinstance(p, dict):
            label = p.get(key) if p.get(key) is not None else p.get("value")
            out[str(label)] = _f(p.get("probability")) or 0.0
    return out


def parse_answers(body: dict[str, Any]) -> dict[str, Answer]:
    """Answers in the OpenAI Decisions shape (a list of typed answers) or the System One shape (a map keyed by
    question name, yes/no answers typed ``noul``), whichever the gateway or provider returned."""
    raw = body.get("answers") or []
    items = list(raw.items()) if isinstance(raw, dict) else [(None, a) for a in raw]
    diagnostics = body.get("diagnostics") if isinstance(body.get("diagnostics"), dict) else {}
    out: dict[str, Answer] = {}
    for key, a in items:
        if not isinstance(a, dict):
            continue
        name = a.get("name") or key
        kind = a.get("type")
        if not name:
            continue
        if kind == "refusal" or a.get("refusal"):
            out[name] = Answer(name, "refusal")
        elif kind in ("predicate", "noul"):
            probs = _probs(a.get("probabilities"), "value")
            yes = next((probs[k] for k in ("yes", "true", "True") if k in probs), None)
            p = _f(a.get("probability"))
            p = _f(a.get("noul")) if p is None else p
            out[name] = Answer(name, "predicate", probability=yes if p is None else p, probabilities=probs,
                               confidence=_f(a.get("confidence")))
        elif kind == "choice":
            probs = _probs(a.get("probabilities"), "value")
            chosen = a.get("choice", a.get("value"))
            if chosen is None and probs:
                chosen = max(probs, key=probs.get)
            chosen = None if chosen is None else str(chosen)
            out[name] = Answer(name, kind, choice=chosen, probabilities=probs, confidence=_f(a.get("confidence")),
                               probability=probs.get(chosen or "", _f(a.get("confidence"))))
        elif kind == "score":
            probs = _probs(a.get("probabilities"), "label")
            legend = a.get("legend") if isinstance(a.get("legend"), dict) else {}
            if legend:                     # System One keys score probabilities by level index
                probs = {str(legend.get(k, k)): v for k, v in probs.items()}
            out[name] = Answer(name, kind, score=_num(a.get("score")), probabilities=probs,
                               confidence=_f(a.get("confidence")))
        else:
            out[name] = Answer(name, "refusal")
        d = diagnostics.get(name) or a.get("diagnostics") or {}
        if isinstance(d, dict) and name in out:
            out[name].label_mass = _f(d.get("label_mass"))
            if isinstance(d.get("argmax_is_label"), bool):
                out[name].argmax_is_label = d["argmax_is_label"]
    return out


def check_usable(answers: dict[str, Answer], min_label_mass: float) -> None:
    """Mark answers whose probabilities don't mean anything: the model mostly wanted to say something else."""
    for a in answers.values():
        if a.refused:
            continue
        mass = a.label_mass
        if mass is None and a.type == "predicate" and a.confidence is not None and a.probability is not None:
            # No diagnostics: System One's confidence is label mass x the top probability, so recover the mass.
            top = max(a.probability, 1 - a.probability)
            mass = a.confidence / top if top > 0 else None
        if a.argmax_is_label is False:
            a.unusable = (f"the model's top token wasn't yes/no or a listed option; only "
                          f"{(mass or 0) * 100:.0f}% of its probability went to valid answers")
        elif mass is not None and mass < min_label_mass:
            a.unusable = f"only {mass * 100:.0f}% of the model's probability went to valid answers"


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _f(v: Any) -> float | None:
    try:
        return None if v is None else max(0.0, min(1.0, float(v))) if not isinstance(v, bool) else float(v)
    except (TypeError, ValueError):
        return None


EMULATION_SYSTEM = """\
You answer typed questions about the input below, like a decision model: no explanations. For every question \
call `answer_questions` once with an answer and your honest confidence (0 to 1) that the answer is right. \
Be calibrated: 0.5 means a coin flip; only use 0.9 or more when the input clearly settles it."""


class Decider:
    def __init__(self, cfg: Any, llm: Any = None):
        self.cfg = cfg
        self.d = cfg.decisions
        self.llm = llm
        self._client: Any = None
        self._lock = threading.Lock()

    @property
    def model(self) -> str | None:
        """The decision model: decisions.model, or the one model selection picks for `decisions`."""
        from .model_select import selector_for
        sel = selector_for(self.cfg, self.llm) if getattr(self.cfg, "model_selection", None) else None
        return sel.decision_model() if sel else self.d.model

    @property
    def enabled(self) -> bool:
        return bool(self.d.enabled and (self.model or (self.d.fallback == "chat" and self.llm is not None)))

    # ------------------------------------------------------------------ public
    def ask(self, text: str, questions: list[Question], *, purpose: str, ref: str = "") -> DecisionResult | None:
        """Answer `questions` about `text`. None when decisions are off or nothing could answer."""
        if not self.d.enabled or not questions:
            return None
        model = self.model
        if not (model or (self.d.fallback == "chat" and self.llm is not None)):
            return None
        if len(text) > self.d.max_input_chars:
            keep = self.d.max_input_chars
            text = text[: keep * 3 // 4] + "\n\n[… cut …]\n\n" + text[-keep // 4:]
        result, error = None, ""
        if model:
            try:
                result = self._api(text, questions, model=model)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:500]
                log.warning("Decision model %s failed for %s (%s): %s", model, purpose, ref, error)
        if result is None and self.d.fallback == "chat" and self.llm is not None:
            try:
                result = self._chat(text, questions)
            except Exception as exc:
                error += f" | chat fallback: {type(exc).__name__}: {exc}"[:500]
                log.warning("Chat fallback for decision %s (%s) failed: %s", purpose, ref, exc)
        if result is not None and not result.emulated:
            check_usable(result.answers, self.d.min_label_mass)
            for a in result.answers.values():
                if a.unusable:
                    log.warning("Decision %s (%s) %s: %s; treating it as no answer", purpose, ref, a.name, a.unusable)
        self._log(purpose, ref, questions, result, error, len(text))
        return result

    def ping(self) -> str:
        """For `gitlab-agent check`: what answers decisions, and does it work?"""
        if not self.d.enabled:
            return "off"
        r = self.ask("The sky is blue.", [predicate("check", "Does the input say the sky is blue?",
                                                    true="the input states that the sky is blue",
                                                    false="the input doesn't say that, or says something else")],
                     purpose="ping")
        if r is None:
            return "FAILED (no decision model or fallback answered)"
        a = r.get("check")
        return f"{r.source}{' (emulated)' if r.emulated else ''}: {a.describe() if a else 'no answer'}"

    # ------------------------------------------------------------------ backends
    def _openai(self) -> Any:
        with self._lock:
            if self._client is None:
                from openai import OpenAI

                key = self.d.api_key or self.cfg.llm.api_key
                self._client = OpenAI(base_url=self.d.base_url or self.cfg.llm.base_url,
                                      api_key=key.get_secret_value(), timeout=self.d.timeout_seconds,
                                      max_retries=1, default_headers=self.cfg.llm.extra_headers or None)
            return self._client

    def request(self, text: str, questions: list[Question], *, model: str | None = None) -> tuple[str, dict[str, Any]]:
        """(path, body) for the configured endpoint."""
        use_model = model if model is not None else self.model
        if self.d.endpoint == "systemone":
            return "/systemone", {"model": use_model, "state": text,
                                  "questions": {q.name: q.to_systemone() for q in questions}}
        return "/decisions", {"model": use_model, "input": text, "questions": [q.to_api() for q in questions]}

    def _api(self, text: str, questions: list[Question], *, model: str | None = None) -> DecisionResult:
        use_model = model if model is not None else self.model
        path, body = self.request(text, questions, model=use_model)
        # The generic post (not a typed client method) works with every SDK version the image may have.
        data = self._openai().post(path, body=body, cast_to=object)
        if not isinstance(data, dict):
            raise RuntimeError(f"unexpected response: {str(data)[:300]}")
        answers = parse_answers(data)
        if not answers:
            raise RuntimeError(f"no answers in the response: {str(data)[:300]}")
        return DecisionResult(answers, f"decisions:{data.get('model') or use_model}", False,
                              usage=data.get("usage") or {})

    def _chat(self, text: str, questions: list[Question]) -> DecisionResult:
        import re
        props: dict[str, Any] = {}
        lines = []
        for q in questions:
            if q.type == "predicate":
                ans: dict[str, Any] = {"type": "boolean"}
                lines.append(f"- `{q.name}` (yes/no): {q.full_instructions()}")
            elif q.type == "choice":
                ans = {"type": "string", "enum": [c.value for c in q.choices]}
                opts = "; ".join(f"`{c.value}`" + (f" = {c.description}" if c.description else "") for c in q.choices)
                lines.append(f"- `{q.name}` (one of {opts}): {q.instructions}")
            else:
                ans = {"type": "string", "enum": list(q.levels)}
                lines.append(f"- `{q.name}` (one of {', '.join(q.levels)}, lowest first): {q.instructions}")
            props[q.name] = {"type": "object", "properties": {"answer": ans, "confidence": {"type": "number"}},
                             "required": ["answer", "confidence"]}
        tool = {"type": "function", "function": {
            "name": "answer_questions", "description": "Answer every question.",
            "parameters": {"type": "object", "properties": props, "required": [q.name for q in questions]}}}
        messages = [{"role": "system", "content": EMULATION_SYSTEM},
                    {"role": "user", "content": f"# Input\n\n{text}\n\n# Questions\n\n" + "\n".join(lines)}]
        turn = self.llm.chat(messages, [tool], model=self.d.chat_model, temperature=0)
        args = next((c.arguments for c in turn.tool_calls
                     if c.name == "answer_questions" and not getattr(c, "parse_error", None)
                     and isinstance(c.arguments, dict)), None)
        if args is None and turn.content:
            from .agent.loop import parse_text_tool_calls
            calls = parse_text_tool_calls(turn.content, {"answer_questions"})
            if calls and isinstance(calls[0].arguments, dict):
                args = calls[0].arguments
            else:
                cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*|\s*```$", "", turn.content.strip())
                try:
                    args = json.loads(cleaned)
                except ValueError:
                    args = None
        if not isinstance(args, dict):
            raise RuntimeError("the chat model didn't call answer_questions")
        answers: dict[str, Answer] = {}
        for q in questions:
            raw = args.get(q.name)
            if not isinstance(raw, dict) or "answer" not in raw:
                answers[q.name] = Answer(q.name, "refusal")
                continue
            conf = _f(raw.get("confidence"))
            conf = 0.5 if conf is None else conf
            value = raw["answer"]
            if q.type == "predicate":
                if isinstance(value, bool):
                    yes = value
                elif str(value).strip().lower() in ("true", "yes", "1"):
                    yes = True
                elif str(value).strip().lower() in ("false", "no", "0"):
                    yes = False
                else:
                    answers[q.name] = Answer(q.name, "refusal")
                    continue
                answers[q.name] = Answer(q.name, "predicate", probability=conf if yes else 1 - conf)
            elif q.type == "choice":
                values = [c.value for c in q.choices]
                if str(value) not in values:
                    answers[q.name] = Answer(q.name, "refusal")
                    continue
                rest = (1 - conf) / max(1, len(values) - 1)
                probs = {v: (conf if v == str(value) else rest) for v in values}
                answers[q.name] = Answer(q.name, "choice", choice=str(value), probabilities=probs,
                                         confidence=conf, probability=conf)
            else:
                if str(value) not in q.levels:
                    answers[q.name] = Answer(q.name, "refusal")
                    continue
                answers[q.name] = Answer(q.name, "score", score=float(q.levels.index(str(value))),
                                         probabilities={str(value): conf}, confidence=conf)
        return DecisionResult(answers, f"chat:{turn.model or self.d.chat_model or self.cfg.llm.model}", True,
                              usage=turn.usage)

    # ------------------------------------------------------------------ log
    def _log(self, purpose: str, ref: str, questions: list[Question], result: DecisionResult | None,
             error: str, chars: int) -> None:
        if not self.d.log:
            return
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": purpose, "ref": ref,
               "questions": [q.name for q in questions], "input_chars": chars, "error": error or None,
               "source": result.source if result else None, "emulated": result.emulated if result else None,
               "answers": {k: asdict(v) for k, v in result.answers.items()} if result else None}
        try:
            path = Path(self.cfg.agent.state_dir) / "decisions.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
        except OSError:
            log.warning("Could not write the decisions log", exc_info=True)
