"""Typed checks with probabilities: "is this safe to approve?", "is this finding fixed?", "should this be split?".

The framework asks these at fixed checkpoints (they are never a tool the model can call). With
``decisions.model`` set, questions go to the gateway's ``POST /v1/decisions`` endpoint (OpenAI Decisions
format; LiteLLM serves it for decision models, including a self-hosted vLLM). Each answer comes back with a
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

    def to_api(self) -> dict[str, Any]:
        q: dict[str, Any] = {"type": self.type, "name": self.name, "instructions": self.instructions}
        if self.type == "choice":
            q["choices"] = [{"value": c.value, **({"description": c.description} if c.description else {})}
                            for c in self.choices]
        elif self.type == "score":
            q["levels"] = [{"label": l} for l in self.levels]
        return q


def predicate(name: str, instructions: str) -> Question:
    return Question("predicate", name, instructions)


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
        a = self.answers.get(name)
        return None if a is None or a.refused else a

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
            out[name] = Answer(name, kind, score=_num(a.get("score")), probabilities=_probs(a.get("probabilities"), "label"),
                               confidence=_f(a.get("confidence")))
        else:
            out[name] = Answer(name, "refusal")
    return out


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
    def enabled(self) -> bool:
        return bool(self.d.enabled and (self.d.model or (self.d.fallback == "chat" and self.llm is not None)))

    # ------------------------------------------------------------------ public
    def ask(self, text: str, questions: list[Question], *, purpose: str, ref: str = "") -> DecisionResult | None:
        """Answer `questions` about `text`. None when decisions are off or nothing could answer."""
        if not self.enabled or not questions:
            return None
        if len(text) > self.d.max_input_chars:
            keep = self.d.max_input_chars
            text = text[: keep * 3 // 4] + "\n\n[… cut …]\n\n" + text[-keep // 4:]
        result, error = None, ""
        if self.d.model:
            try:
                result = self._api(text, questions)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:500]
                log.warning("Decision model %s failed for %s (%s): %s", self.d.model, purpose, ref, error)
        if result is None and self.d.fallback == "chat" and self.llm is not None:
            try:
                result = self._chat(text, questions)
            except Exception as exc:
                error += f" | chat fallback: {type(exc).__name__}: {exc}"[:500]
                log.warning("Chat fallback for decision %s (%s) failed: %s", purpose, ref, exc)
        self._log(purpose, ref, questions, result, error, len(text))
        return result

    def ping(self) -> str:
        """For `gitlab-agent check`: what answers decisions, and does it work?"""
        if not self.d.enabled:
            return "off"
        r = self.ask("The sky is blue.", [predicate("check", "Does the input say the sky is blue?")],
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

    def _api(self, text: str, questions: list[Question]) -> DecisionResult:
        body = {"model": self.d.model, "input": text, "questions": [q.to_api() for q in questions]}
        # The generic post (not client.decisions) works with every SDK version the image may have.
        data = self._openai().post("/decisions", body=body, cast_to=object)
        if not isinstance(data, dict):
            raise RuntimeError(f"unexpected response: {str(data)[:300]}")
        answers = parse_answers(data)
        if not answers:
            raise RuntimeError(f"no answers in the response: {str(data)[:300]}")
        return DecisionResult(answers, f"decisions:{data.get('model') or self.d.model}", False,
                              usage=data.get("usage") or {})

    def _chat(self, text: str, questions: list[Question]) -> DecisionResult:
        props: dict[str, Any] = {}
        lines = []
        for q in questions:
            if q.type == "predicate":
                ans: dict[str, Any] = {"type": "boolean"}
                lines.append(f"- `{q.name}` (yes/no): {q.instructions}")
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
        args = next((c.arguments for c in turn.tool_calls if c.name == "answer_questions"), None)
        if args is None and turn.content:
            try:
                args = json.loads(turn.content.strip().removeprefix("```json").removesuffix("```"))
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
                yes = value is True or str(value).lower() in ("true", "yes", "1")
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
