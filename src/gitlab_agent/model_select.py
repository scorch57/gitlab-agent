"""Choosing a model per step from what the gateway offers (opt-in: `model_selection.enabled`).

The agent asks the gateway which models it may use and what each can do, adds what a rules file says about them,
and picks one for each step of its work:

| Step | Who | Sets |
|---|---|---|
| `developer.execute` | developer, issues | the model that does the work (`tasking.model`) |
| `developer.plan` | developer, issues and follow-ups | the planning model (`tasking.planner_model`); only if planning is on or the rules name this step |
| `developer.followup` | developer, merge request follow-ups | `tasking.model` (rules fall back to `developer.execute`) |
| `reviewer.review` | reviewer | `tasking.model` |
| `manager.plan` | manager | `tasking.model` |
| `decisions` | every role with decision checks | the decision model; only if the rules name this step |

An explicit model in tasking (`model:` / `planner_model:` in a tasking config.yaml) always wins; a step the rules
don't cover, or with no usable candidate, keeps the configured model.

What the gateway is asked (each is optional; a gateway that doesn't answer one is simply not asked again until
the next refresh):

* `GET <base_url>/models`: the names this key may call (OpenAI API). A model the info endpoints list but this
  doesn't (another key's, or not active) is shown but never picked.
* `GET <root>/model_group/info`: LiteLLM's capabilities per model (max_input_tokens, supports_function_calling,
  mode). `<root>` is base_url without a trailing /v1. LiteLLM reports `supports_function_calling: false` for any
  model it has no data on, so only `true` is taken from it; the probe (or `tools:` in the rules) decides the rest.
* `GET <root>/model/info`: LiteLLM's per-deployment `model_info`, where `agent_tags` (a list or a comma-separated
  string) labels a model for these rules. Often admin-only; a refusal is fine.

The rules file (`model_selection.rules_file`, default `models.yaml` in the tasking folder):

```yaml
models:                       # facts the gateway doesn't give; names may use * and ?
  vllm-gemma-4-12b: {tags: [large, local], context_tokens: 100000, tools: true}
  gemma4:e4b: {tags: [small, local]}
  "*-decisions": {tags: [decisions]}
  coding-agent: {exclude: true}
steps:
  default: {prefer: [large]}                  # any step not named below
  developer.plan: {prefer: [reasoning, large]}
  reviewer.review: {require: [large], min_context: 90000}
  decisions: {require: [decisions]}
  manager.plan: {models: [vllm-gemma-4-12b, coding-agent]}   # an explicit order; the first usable one wins
```

Per step: `models` (explicit order), `require` (all these tags), `prefer` (earlier tags count more), `avoid` (none
of these tags), `min_context` (tokens; default: the role's runner.max_context_tokens), `tools` (needs tool calling;
default true, false for `decisions`), `probe` (try a tool call before use; default `model_selection.probe`).
"""
from __future__ import annotations

import fnmatch
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

STEPS = ("developer.execute", "developer.plan", "developer.followup", "reviewer.review", "manager.plan", "decisions")
ROLE_STEPS = {
    "developer": ("developer.plan", "developer.execute", "developer.followup", "decisions"),
    "reviewer": ("reviewer.review", "decisions"),
    "manager": ("manager.plan", "decisions"),
}
STEP_FALLBACK = {"developer.followup": "developer.execute"}
CHAT_MODES = ("chat", "completion", "responses")
DECISION_MODES = CHAT_MODES + ("decisions", "systemone")


@dataclass
class ModelInfo:
    name: str
    context: int | None = None          # max input tokens
    max_output: int | None = None
    tools: bool | None = None           # supports tool calling (None: unknown, the probe decides)
    mode: str | None = None             # chat, embedding, ...
    cost_in: float | None = None        # dollars per prompt token, if the gateway gives a price
    cost_out: float | None = None       # dollars per reply token
    tags: set[str] = field(default_factory=set)
    exclude: bool = False
    sources: list[str] = field(default_factory=list)

    @property
    def offered(self) -> bool:
        """Listed by /v1/models (callable with this key), or named only in the rules (an alias the list omits)."""
        return "models" in self.sources or self.sources == ["rules"]

    def describe(self) -> str:
        bits = [f"context {self.context:,}" if self.context else "context ?",
                "tools" if self.tools else "no tools" if self.tools is False else "tools ?"]
        if self.cost_in is not None and self.cost_out is not None:
            bits.append(f"${self.cost_in * 1e6:g}/${self.cost_out * 1e6:g} per million tokens")
        if self.mode and self.mode != "chat":
            bits.append(self.mode)
        if self.tags:
            bits.append("tags " + ", ".join(sorted(self.tags)))
        if self.exclude:
            bits.append("excluded")
        if not self.offered:
            bits.append("not in /v1/models")
        return "; ".join(bits)


@dataclass
class StepRule:
    models: list[str] = field(default_factory=list)
    require: list[str] = field(default_factory=list)
    prefer: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    min_context: int | None = None
    tools: bool | None = None
    probe: bool | None = None


@dataclass
class Selection:
    step: str
    model: str | None                   # None: keep the configured model
    reason: str
    rejected: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> str:
        head = f"{self.step}: {self.model or '(configured model)'}, {self.reason}"
        if self.rejected:
            head += "; passed over " + "; ".join(f"{n} ({why})" for n, why in self.rejected[:6])
            if len(self.rejected) > 6:
                head += f"; +{len(self.rejected) - 6} more"
        return head


def _as_list(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    if isinstance(v, (list, tuple, set)):
        return [str(x).strip() for x in v if str(x).strip()]
    s = str(v).strip()
    return [s] if s else []


def _int(v: Any) -> int | None:
    try:
        return int(v) if v not in (None, "", 0) else None
    except (TypeError, ValueError):
        return None


class Rules:
    def __init__(self, data: dict[str, Any] | None = None, source: str = ""):
        data = data or {}
        self.source = source
        self.models: dict[str, dict[str, Any]] = {str(k): (v or {}) for k, v in (data.get("models") or {}).items()}
        self.steps: dict[str, StepRule] = {}
        for name, raw in (data.get("steps") or {}).items():
            raw = raw or {}
            self.steps[str(name)] = StepRule(
                models=_as_list(raw.get("models")), require=_as_list(raw.get("require")),
                prefer=_as_list(raw.get("prefer")), avoid=_as_list(raw.get("avoid")),
                min_context=_int(raw.get("min_context")),
                tools=None if raw.get("tools") is None else bool(raw.get("tools")),
                probe=None if raw.get("probe") is None else bool(raw.get("probe")))
        unknown = set(self.steps) - set(STEPS) - {"default"}
        if unknown:
            log.warning("%s names steps that don't exist: %s (known: default, %s)", source or "model rules",
                        ", ".join(sorted(unknown)), ", ".join(STEPS))

    def rule_for(self, step: str) -> StepRule | None:
        """The step's own rule, then its fallback step's, then `default`."""
        for name in (step, STEP_FALLBACK.get(step), "default"):
            if name and name in self.steps:
                if name == "default" and step == "decisions":
                    return None          # decision models are special: only an explicit `decisions` rule picks one
                return self.steps[name]
        return None

    def facts_for(self, name: str) -> list[dict[str, Any]]:
        """Entries matching a model name: exact name last, so it wins over patterns."""
        hits = [v for k, v in self.models.items() if k != name and fnmatch.fnmatchcase(name, k)]
        return hits + ([self.models[name]] if name in self.models else [])


def load_rules(path: Path) -> Rules:
    if not path.is_file():
        return Rules(source=str(path))
    try:
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError("the file must be a mapping with `models:` and/or `steps:`")
        return Rules(data, str(path))
    except Exception as exc:
        log.warning("Ignoring model rules in %s: %s", path, exc)
        return Rules(source=str(path))


class Gateway:
    """The few read-only GETs the catalog needs, with the gateway's key."""

    def __init__(self, base_url: str, api_key: str, timeout: float = 15.0, extra_headers: dict[str, str] | None = None):
        self.base = base_url.rstrip("/")
        self.root = self.base[:-3] if self.base.endswith("/v1") else self.base
        self.key = api_key
        self.timeout = timeout
        self.extra_headers = dict(extra_headers or {})

    def get(self, url: str) -> Any:
        headers = {**self.extra_headers, "Authorization": f"Bearer {self.key}", "Accept": "application/json"}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:   # noqa: S310 (configured gateway URL)
            return json.loads(resp.read().decode() or "null")

    def first(self, *urls: str) -> tuple[Any, str]:
        """The first URL that answers; (None, why) if none did."""
        why = ""
        for url in urls:
            try:
                return self.get(url), ""
            except urllib.error.HTTPError as exc:
                why = f"{url}: HTTP {exc.code}"
            except Exception as exc:
                why = f"{url}: {type(exc).__name__}: {exc}"
        return None, why


def fetch_catalog(gw: Gateway, use_info: bool = True) -> tuple[dict[str, ModelInfo], list[str]]:
    """Ask the gateway what models there are and what they can do. Returns (catalog, notes about what failed)."""
    cat: dict[str, ModelInfo] = {}
    notes: list[str] = []

    def entry(name: str) -> ModelInfo:
        return cat.setdefault(name, ModelInfo(name))

    def _rows(data: Any) -> list[dict[str, Any]]:
        rows = data.get("data") if isinstance(data, dict) else None
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []

    data, why = gw.first(f"{gw.base}/models")
    if data is None:
        notes.append(f"model list: {why}")
    for m in _rows(data):
        if m.get("id"):
            entry(str(m["id"])).sources.append("models")
    if not use_info:
        return cat, notes

    data, why = gw.first(f"{gw.root}/model_group/info", f"{gw.base}/model_group/info")
    if data is None:
        notes.append(f"model_group/info: {why}")
    for g in _rows(data):
        name = g.get("model_group")
        if not name:
            continue
        e = entry(str(name))
        e.sources.append("model_group/info")
        e.context = _int(g.get("max_input_tokens")) or e.context
        e.max_output = _int(g.get("max_output_tokens")) or e.max_output
        if g.get("supports_function_calling"):
            e.tools = True                     # LiteLLM says false for any model it has no data on: not a "no"
        e.mode = g.get("mode") or e.mode
        e.tags |= set(_as_list(g.get("agent_tags")))

    data, why = gw.first(f"{gw.root}/model/info", f"{gw.base}/model/info")
    if data is None:
        notes.append(f"model/info: {why}")
    for d in _rows(data):
        name, info = d.get("model_name"), d.get("model_info") or {}
        if not name:
            continue
        e = entry(str(name))
        if "model/info" not in e.sources:
            e.sources.append("model/info")
        e.tags |= set(_as_list(info.get("agent_tags")))
        # One name can cover several deployments, and the group reports the largest; a request may reach any of them.
        e.context = min((c for c in (e.context, _int(info.get("max_input_tokens"))) if c), default=None)
        for attr, key in (("cost_in", "input_cost_per_token"), ("cost_out", "output_cost_per_token")):
            cost = info.get(key)                     # the dearest deployment counts; 0 is a price, None isn't
            if isinstance(cost, (int, float)):
                setattr(e, attr, max(float(cost), getattr(e, attr) or 0.0))
        if info.get("supports_function_calling"):
            e.tools = True
        e.mode = e.mode or info.get("mode")
    return cat, notes


def apply_rules(cat: dict[str, ModelInfo], rules: Rules) -> dict[str, ModelInfo]:
    """Add the rules file's facts. A model only the rules name is added too (the gateway may not list aliases)."""
    out = {k: replace(v, tags=set(v.tags), sources=list(v.sources)) for k, v in cat.items()}
    for name in rules.models:
        if not any(ch in name for ch in "*?[") and name not in out:
            out[name] = ModelInfo(name)
    for name, e in out.items():
        for f in rules.facts_for(name):
            e.tags |= set(_as_list(f.get("tags")))
            if _int(f.get("context_tokens")):
                e.context = _int(f.get("context_tokens"))
            if f.get("tools") is not None:
                e.tools = bool(f["tools"])
            if f.get("exclude") is not None:
                e.exclude = bool(f["exclude"])
            if "rules" not in e.sources:
                e.sources.append("rules")
    return out


class ModelSelector:
    """Picks a model per step. One per process and gateway (`selector_for`); thread-safe."""

    def __init__(self, cfg: Any, llm: Any = None, gateway: Gateway | None = None):
        self.cfg = cfg
        self.ms = cfg.model_selection
        self.llm = llm
        self.gateway = gateway or Gateway(
            cfg.llm.base_url, cfg.llm.api_key.get_secret_value(),
            extra_headers=getattr(cfg.llm, "extra_headers", None),
        )
        self._lock = threading.RLock()
        self._fetched = 0.0
        self._raw: dict[str, ModelInfo] = {}
        self.notes: list[str] = []
        self._windows: dict[str, int] = {}      # last known input limit per model (`window`)
        self._rules: Rules = Rules()
        self._rules_mtime: float | None = None
        self._probes: dict[str, tuple[float, bool, str]] = {}
        self._last: dict[str, str] = {}
        self._probe_llm: Any = None

    @property
    def probe_llm(self) -> Any:
        """The chat client with a short timeout and no retries, so a model whose server is down fails fast."""
        if self._probe_llm is None:
            client = getattr(self.llm, "client", None)
            if client is not None and hasattr(client, "with_options"):
                from .llm import LLMClient
                probe = LLMClient(self.llm.cfg, client.with_options(
                    timeout=self.ms.probe_timeout_seconds, max_retries=0))
                probe.spending = getattr(self.llm, "spending", None)
                self._probe_llm = probe
            else:
                self._probe_llm = self.llm
        elif getattr(self.llm, "spending", None) is not None and getattr(self._probe_llm, "spending", None) is None:
            self._probe_llm.spending = self.llm.spending
        return self._probe_llm

    @property
    def rules_path(self) -> Path:
        p = Path(self.ms.rules_file)
        return p if p.is_absolute() else Path(self.cfg.agent.tasking_dir) / p

    # ------------------------------------------------------------------ catalog
    def rules(self) -> Rules:
        with self._lock:
            path = self.rules_path
            try:
                mtime: float | None = path.stat().st_mtime if path.is_file() else None
            except OSError:
                mtime = None
            if mtime != self._rules_mtime:
                self._rules, self._rules_mtime = load_rules(path), mtime
            return self._rules

    def catalog(self, refresh: bool = False) -> dict[str, ModelInfo]:
        with self._lock:
            if refresh or not self._fetched or time.time() - self._fetched > self.ms.refresh_minutes * 60:
                self._raw, self.notes = fetch_catalog(self.gateway, self.ms.use_gateway_info)
                self._fetched = time.time()
                for n in self.notes:
                    log.info("Model catalog: %s", n)
            return apply_rules(self._raw, self.rules())

    def window(self, name: str) -> int | None:
        """`name`'s input limit in tokens, or None if neither the gateway nor the rules give one. Works with
        selection off. A gateway that is down for a moment doesn't lose a limit already read."""
        cat = self.catalog()
        if not any(m.context for m in self._raw.values()) and time.time() - self._fetched > 60:
            cat = self.catalog(refresh=True)         # the last read got nothing: don't wait for refresh_minutes
        found = cat[name].context if name in cat else None
        if found:
            self._windows[name] = found
        return found or self._windows.get(name)

    # ------------------------------------------------------------------ probes
    def probe(self, name: str) -> tuple[bool, str]:
        """Does `name` call a tool when asked? Cached for model_selection.refresh_minutes."""
        now = time.time()
        with self._lock:
            hit = self._probes.get(name)
            if hit and now - hit[0] < self.ms.refresh_minutes * 60:
                return hit[1], hit[2]
        if self.llm is None:
            return True, "not probed"
        from .spending import is_spent
        from .toolcheck import probe_tool_call
        p = probe_tool_call(self.probe_llm, name, self.cfg.runner.parse_text_tool_calls)
        ok = p.works
        why = "tool call works" if p.status == "ok" else ("tool calls only as text" if ok else
                                                           f"probe failed: {p.detail[:160]}")
        # Never poison the probe cache with a temporary budget-exhausted refusal.
        if ok or not is_spent(p.detail):
            with self._lock:
                self._probes[name] = (now, ok, why)
        return ok, why

    # ------------------------------------------------------------------ choosing
    def configured(self, step: str) -> str | None:
        if step == "developer.plan":
            return self.cfg.planning.model
        if step == "decisions":
            return self.cfg.decisions.model
        if step == "manager.plan":
            return getattr(self.cfg.manager, "model", None) or self.cfg.llm.model
        return self.cfg.llm.model

    def select(self, step: str, *, probe: bool | None = None, refresh: bool = False) -> Selection:
        if not self.ms.enabled:
            return Selection(step, None, "automatic model selection is off")
        rules = self.rules()
        rule = rules.rule_for(step)
        if rule is None:
            why = ("no `decisions` rule, so the configured decision model is used" if step == "decisions"
                   else f"no rule for {step} or default in {self.rules_path.name}")
            return Selection(step, None, why)
        try:
            cat = self.catalog(refresh)
        except Exception as exc:          # never let discovery break a run
            log.warning("Model catalog failed: %s", exc)
            return Selection(step, None, f"couldn't read the model catalog ({exc})")
        needs_tools = rule.tools if rule.tools is not None else step != "decisions"
        min_ctx = rule.min_context if rule.min_context is not None else (
            0 if step == "decisions" else (self.cfg.runner.max_context_tokens or 0))
        configured = self.configured(step)
        rejected: list[tuple[str, str]] = []
        candidates: list[ModelInfo] = []
        explicit = rule.models

        def explicit_rank(name: str) -> int:
            for i, pat in enumerate(explicit):
                if fnmatch.fnmatchcase(name, pat):
                    return i
            return -1

        for m in cat.values():
            if explicit and explicit_rank(m.name) < 0:
                continue
            why = ""
            if m.exclude:
                why = "excluded in the rules"
            elif not m.offered:
                why = "not in /v1/models for this key"
            elif m.mode and m.mode not in (DECISION_MODES if step == "decisions" else CHAT_MODES):
                why = f"a {m.mode} model"
            elif missing := [t for t in rule.require if t not in m.tags]:
                why = "lacks tag " + ", ".join(missing)
            elif hit := [t for t in rule.avoid if t in m.tags]:
                why = "has tag " + ", ".join(hit)
            elif needs_tools and m.tools is False:
                why = "no tool calling"
            elif min_ctx and m.context and m.context < min_ctx:
                why = f"window {m.context:,} < {min_ctx:,}"
            if why:
                rejected.append((m.name, why))
            else:
                candidates.append(m)

        def score(m: ModelInfo) -> tuple:
            pref = sum(len(rule.prefer) - i for i, t in enumerate(rule.prefer) if t in m.tags)
            return (explicit_rank(m.name) if explicit else 0, -pref, m.name != configured, -(m.context or 0), m.name)

        candidates.sort(key=score)
        saving = self._save_money(step, rule, candidates, bool(explicit))
        do_probe = (rule.probe if rule.probe is not None else self.ms.probe) if probe is None else probe
        for m in candidates:
            if needs_tools and do_probe:
                ok, why = self.probe(m.name)
                if not ok:
                    rejected.append((m.name, why))
                    continue
            reason = self._reason(m, rule, configured, explicit_rank(m.name) if explicit else -1)
            if saving:
                reason += f"; cheaper models first: {saving}"
            sel = Selection(step, m.name, reason, rejected)
            self._note(sel)
            return sel
        sel = Selection(step, None, "no model passed, so the configured model is used" if cat
                        else "the gateway listed no models, so the configured model is used", rejected)
        self._note(sel)
        return sel

    def _save_money(self, step: str, rule: StepRule, candidates: list[ModelInfo], explicit: bool) -> str:
        """Put the cheapest first when the gateway's budget is running low (spending.py). Only among the models the
        step's rule names (its list, or a required or preferred tag): a price alone doesn't make a model fit for the work."""
        from .spending import STEP_KIND, tracker_for

        tracker = tracker_for(self.cfg)
        if tracker is None or step not in STEP_KIND or not candidates:
            return ""
        why = tracker.saving(STEP_KIND[step], candidates[0].name)
        named = [m for m in candidates if (explicit or rule.require or any(t in m.tags for t in rule.prefer))
                 and m.cost_in is not None and m.cost_out is not None]
        if not why or len(named) < 2:
            return ""
        rows = tracker.history.get(STEP_KIND[step], [])           # the usual mix of prompt and reply tokens
        prompt = sum(r["prompt"] for r in rows) or 10
        reply = sum(r["completion"] for r in rows) or 1
        named.sort(key=lambda m: prompt * m.cost_in + reply * m.cost_out)
        candidates[:] = named + [m for m in candidates if m not in named]
        return why

    @staticmethod
    def _reason(m: ModelInfo, rule: StepRule, configured: str | None, rank: int) -> str:
        if rank >= 0:
            return f"#{rank + 1} in the step's model list"
        bits = []
        matched = [t for t in rule.prefer if t in m.tags]
        if matched:
            bits.append("preferred tags " + ", ".join(matched))
        if rule.require:
            bits.append("has " + ", ".join(rule.require))
        if m.name == configured:
            bits.append("the configured model")
        if m.context:
            bits.append(f"window {m.context:,}")
        return "; ".join(bits) or "first that fits"

    def _note(self, sel: Selection) -> None:
        """Log a step's choice when it changes."""
        key = sel.model or ""
        if self._last.get(sel.step) != key:
            self._last[sel.step] = key
            log.info("Model for %s", sel.summary())

    # ------------------------------------------------------------------ applying
    def apply(self, tasking: Any, step: str) -> Selection | None:
        """Fill tasking.model (or planner_model) for `step` unless tasking already sets it."""
        if not self.ms.enabled:
            return None
        attr = "planner_model" if step == "developer.plan" else "model"
        if getattr(tasking, attr, None):
            return Selection(step, getattr(tasking, attr), "set in tasking")
        if step == "developer.plan" and not self.cfg.planning.model and "developer.plan" not in self.rules().steps:
            return None                      # planning is off and the rules don't turn it on
        sel = self.select(step)
        if sel.model:
            setattr(tasking, attr, sel.model)
        return sel

    def decision_model(self) -> str | None:
        if not self.ms.enabled or "decisions" not in self.rules().steps:
            return self.cfg.decisions.model
        return self.select("decisions").model or self.cfg.decisions.model


_selectors: dict[tuple, ModelSelector] = {}
_selectors_lock = threading.Lock()


def selector_for(cfg: Any, llm: Any = None) -> ModelSelector | None:
    """The process's selector for this config's gateway, or None when selection is off."""
    if not getattr(cfg, "model_selection", None) or not cfg.model_selection.enabled:
        return None
    return catalog_for(cfg, llm)


def catalog_for(cfg: Any, llm: Any = None) -> ModelSelector:
    """The process's selector whether or not selection is on, for what the gateway says about its models."""
    key = (cfg.llm.base_url, str(cfg.agent.tasking_dir), cfg.model_selection.rules_file, id(cfg))
    with _selectors_lock:
        sel = _selectors.get(key)
        if sel is None:
            if llm is None:
                from .llm import LLMClient
                llm = LLMClient(cfg.llm)
            sel = _selectors[key] = ModelSelector(cfg, llm)
        return sel


def apply_selection(cfg: Any, tasking: Any, *steps: str) -> list[Selection]:
    """Workers call this right after resolve_tasking. No-op unless model_selection.enabled."""
    sel = selector_for(cfg)
    if sel is None:
        return []
    out = []
    for step in steps:
        try:
            s = sel.apply(tasking, step)
        except Exception as exc:
            log.warning("Model selection for %s failed, keeping the configured model: %s", step, exc)
            continue
        if s:
            out.append(s)
    return out
