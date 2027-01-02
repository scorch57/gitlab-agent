"""The dollar budget the model gateway gives this agent's key (`spending`).

Where the numbers come from (LiteLLM):

* Every reply's headers: `x-litellm-key-spend`, and `x-litellm-key-max-budget` once the key has a budget.
* `GET <root>/key/info`: the same, and when the budget resets. Only if the key may call that route.
* A refused call ("Budget has been exceeded"). That also covers a team's or user's budget, which the headers don't show.

What a task is likely to cost comes from what finished tasks of its kind used, not from the issue's text: on real
history neither length nor the number of criteria said much about the cost. Until there is a limit, nothing changes.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

log = logging.getLogger(__name__)

SPENT = "the model gateway's budget for this agent is used up"
_REFUSED_RX = re.compile(r"budget_exceeded|budget has been exceeded|ExceededBudget", re.I)
MIN_HISTORY = 5          # finished tasks of a kind before their cost says anything
KEEP_HISTORY = 60
KEEP_ITEMS = 300
FULL_CYCLE = 0.9         # a fresh budget always lets one task start, however much such tasks usually cost


class BudgetSpent(RuntimeError):
    """No model call was made, or the gateway refused it, because the budget is used up."""


def is_spent(text: Any) -> bool:
    """Does this error (or its text) say the budget is used up?"""
    return SPENT in str(text or "") or bool(_REFUSED_RX.search(str(text or "")))


@dataclass
class Status:
    limit: float | None = None          # dollars per budget cycle; None: the gateway gives no limit
    spend: float | None = None          # dollars spent in this cycle
    resets_at: float | None = None      # epoch seconds, if the gateway says
    refused: bool = False               # the gateway refused a call, whatever the numbers say

    @property
    def left(self) -> float | None:
        return None if self.limit is None else max(0.0, self.limit - (self.spend or 0.0))

    @property
    def spent(self) -> bool:
        return self.refused or self.left == 0.0

    def resets(self) -> str:
        if not self.resets_at:
            return "when the gateway's budget resets"
        return time.strftime("on %Y-%m-%d at %H:%M UTC", time.gmtime(self.resets_at))

    def describe(self) -> str:
        if self.limit is None:
            base = "no limit" if not self.refused else "a limit the gateway doesn't tell was reached"
            return base + (f"; ${self.spend:.2f} spent so far" if self.spend is not None else "")
        return f"${self.left:.2f} of ${self.limit:.2f} left" + (f", resets {self.resets()}" if self.resets_at else "")


def _number(v: Any) -> float | None:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return None
    return n if math.isfinite(n) and n >= 0 else None


def _when(v: Any) -> float | None:
    try:
        d = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


class SpendTracker:
    """One per process (`tracker_for`); thread-safe. Kept in `<state_dir>/spending.json`."""

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.path = Path(cfg.agent.state_dir) / "spending.json"
        self._lock = threading.RLock()
        self._task = threading.local()
        self._checked = 0.0               # when the gateway was last asked (or answered)
        self._info_at = 0.0               # when /key/info was last asked; replies don't tell when the budget resets
        self._info_said = False
        self._said = ""
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            data = {}
        self.status = Status(**{k: v for k, v in (data.get("status") or {}).items() if k in Status.__dataclass_fields__})
        self.history: dict[str, list[dict[str, Any]]] = data.get("history") or {}
        self.items: dict[str, dict[str, Any]] = data.get("items") or {}      # unfinished work -> used so far

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps({"status": self.status.__dict__, "history": self.history, "items": self.items}))
            os.replace(tmp, self.path)
        except OSError as exc:
            log.warning("Could not save %s: %s", self.path, exc)

    # ------------------------------------------------------------------ what the gateway says
    def reply(self, headers: Any, usage: dict[str, int], model: str, *, streamed: bool) -> None:
        """A model call worked: take the key's numbers from its headers and count it for the running task."""
        cost = self.price(model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)) or 0.0
        is_free = self.free(model)
        with self._lock:
            self._checked = time.time()
            if not is_free:              # a free model answers whatever the budget
                self.status.refused = False
            spend = _number(headers.get("x-litellm-key-spend")) if headers else None
            if spend is not None:
                # A stream's headers are sent before the reply, so they don't include what it cost.
                self._update(spend + (cost if streamed else 0.0), _number(headers.get("x-litellm-key-max-budget")))
            task = getattr(self._task, "used", None)
            if task is not None:
                task["prompt"] += usage.get("prompt_tokens", 0)
                task["completion"] += usage.get("completion_tokens", 0)
                task["cost"] += cost

    def _update(self, spend: float | None, limit: float | None, resets_at: float | None = None) -> None:
        s = self.status
        new_cycle = spend is not None and s.spend is not None and spend < s.spend * 0.9
        if new_cycle:      # a new cycle began
            s.resets_at, self._info_at = None, 0.0                                   # ask when the next one ends
            s.refused = False
        s.spend, s.limit, s.resets_at = spend, limit, resets_at or s.resets_at
        if s.resets_at and s.resets_at < time.time():
            s.resets_at = None
        if new_cycle:
            log.info("Budget reset: %s", s.describe())
        said = "" if limit is None else f"{limit:.2f}"
        if said != self._said:
            self._said = said
            log.info("Model budget: %s", s.describe())

    def refused(self, message: str) -> None:
        """The gateway refused a call because a budget is used up."""
        with self._lock:
            self._checked = time.time()
            self.status.refused = True
            self._save()
        log.warning("The gateway refused a model call, budget used up: %s", str(message)[:300])

    def free(self, model: str | None) -> bool:
        """Does the gateway price this model at 0? LiteLLM then doesn't hold it to any budget. No price isn't 0."""
        return self.price(model, 1, 1) == 0

    def can_work(self, llm: Any, role: str) -> bool:
        """Is there budget left, or would this role's work be done by a free model anyway?"""
        with self._lock:
            if not self.status.spent:
                return True
        from .model_select import catalog_for, selector_for

        step = {"reviewer": "reviewer.review", "manager": "manager.plan"}.get(role, "developer.execute")
        selector = selector_for(self.cfg, llm)
        model = selector.select(step, probe=False).model if selector else None
        return self.free(model or catalog_for(self.cfg, llm).configured(step))

    def check(self, model: str | None = None) -> None:
        """Raise before a model call that the gateway would refuse anyway."""
        with self._lock:
            spent = self.status.spent
            desc = self.status.describe()
        if spent and not self.free(model):
            raise BudgetSpent(f"{SPENT}: {desc}")

    def refresh(self, llm: Any) -> Status:
        """Ask the gateway again if what we know is old, so a reset or a raised limit is noticed while nothing runs. When
        the budget resets is asked just as often while there is work, and also if the key couldn't read it before."""
        now = time.time()
        every = self.cfg.spending.recheck_minutes * 60
        with self._lock:
            s = self.status
            over = bool(s.resets_at and now >= s.resets_at)           # a new cycle has begun
            due = now - self._checked >= every or (over and s.resets_at is not None and s.resets_at > self._checked)
            ask_info = due or over or now - self._info_at >= every
            if ask_info:
                self._info_at = now
        known = self.read_key_info() if ask_info else False
        if not due:
            return self.status
        is_default_free = self.free(None)
        with self._lock:
            self._checked = now
            if self.status.refused and is_default_free:          # a free model can't tell; let the next paid call find out
                self.status.refused = False
            should_probe = self.status.refused or (not known and self.status.limit is not None)
        # Without that route only a model call tells: one token, and only if there is a limit to watch.
        if should_probe:
            try:
                llm.probe_budget()
            except BudgetSpent:
                pass
            except Exception as exc:
                log.info("Could not check the model budget: %s: %s", type(exc).__name__, exc)
        with self._lock:
            self._save()
            return self.status

    def read_key_info(self) -> bool:
        from .model_select import Gateway

        gw = Gateway(self.cfg.llm.base_url, self.cfg.llm.api_key.get_secret_value(),
                     extra_headers=getattr(self.cfg.llm, "extra_headers", None))
        data, why = gw.first(f"{gw.root}/key/info")
        info = data.get("info") if isinstance(data, dict) else None
        if not isinstance(info, dict) or "spend" not in info:
            if re.search(r"HTTP 4\d\d", why) and not self._info_said:
                self._info_said = True
                log.info("This key can't read its own budget (/key/info), so the reset date isn't known")
            return False
        with self._lock:
            self._update(_number(info.get("spend")), _number(info.get("max_budget")), _when(info.get("budget_reset_at")))
            self._info_said = False
            self._save()
        return True

    # ------------------------------------------------------------------ what work costs
    def price(self, model: str | None, prompt: float, completion: float) -> float | None:
        """Dollars for that many tokens on `model`; None if the gateway gives it no price."""
        from .model_select import catalog_for

        try:
            m = catalog_for(self.cfg).catalog().get(model or self.cfg.llm.model)
        except Exception:
            return None
        if m is None or m.cost_in is None or m.cost_out is None:
            return None
        return prompt * m.cost_in + completion * m.cost_out

    @contextmanager
    def task(self, kind: str, ref: str) -> Iterator[Callable[[bool], None]]:
        """Count what the model calls of this thread use. Call the yielded function with True once the work is finished."""
        used: dict[str, Any] = {"prompt": 0, "completion": 0, "cost": 0.0}
        finished = [False]
        self._task.used = used
        try:
            yield lambda ok: finished.__setitem__(0, ok)
        finally:
            self._task.used = None
            with self._lock:
                total = self.items.pop(ref, None) or {"prompt": 0, "completion": 0, "cost": 0.0}
                total = {k: total.get(k, 0) + used[k] for k in used}
                has_usage = bool(total["prompt"] or total["completion"])
                if finished[0]:
                    if has_usage:
                        self.history[kind] = [*self.history.get(kind, []), total][-KEEP_HISTORY:]
                elif has_usage:
                    self.items[ref] = total
                    for old in list(self.items)[:-KEEP_ITEMS]:
                        del self.items[old]
                self._save()
            if used["prompt"] or used["completion"]:
                log.info("%s used about $%.2f of model time; budget: %s", ref, used["cost"], self.status.describe())

    def estimate(self, kind: str, model: str | None = None) -> float | None:
        """What 4 of 5 finished tasks of this kind cost at most, at `model`'s price. None without enough history."""
        with self._lock:
            rows = list(self.history.get(kind, []))
        if len(rows) < MIN_HISTORY:
            return None
        costs = []
        for r in rows:
            at_price = self.price(model, r["prompt"], r["completion"]) if model else None
            costs.append(r["cost"] if at_price is None else at_price)
        return sorted(costs)[max(0, math.ceil(0.8 * len(costs)) - 1)]

    def needs(self, kind: str, ref: str, model: str | None = None) -> float | None:
        """The same for one item, which needs at least what its unfinished attempts already used."""
        if model and self.free(model):
            return 0.0
        with self._lock:
            item_cost = (self.items.get(ref) or {}).get("cost")
        known = [n for n in (self.estimate(kind, model), item_cost) if n]
        return max(known) if known else None

    def too_large_now(self, kind: str, ref: str, model: str | None = None) -> float | None:
        """The estimate, if it is more than what's left in this cycle; otherwise None."""
        s = self.status
        need = self.needs(kind, ref, model)
        if s.limit is None or need is None:
            return None
        return need if min(need, s.limit * FULL_CYCLE) > (s.left or 0.0) else None

    def too_large_ever(self, ref: str) -> bool:
        """Has this item already used a whole cycle's budget without getting finished?"""
        with self._lock:
            return bool(self.status.limit) and (self.items.get(ref) or {}).get("cost", 0.0) >= self.status.limit

    def saving(self, kind: str, model: str | None = None) -> str:
        """Why a cheaper model should be preferred now ('' if it shouldn't)."""
        s = self.status
        if s.spent:
            return "the budget is used up"
        if not s.limit or s.left is None:
            return ""
        if s.left < s.limit * self.cfg.spending.economy_below:
            return f"only ${s.left:.2f} of ${s.limit:.2f} left"
        need = self.estimate(kind, model)
        if need is not None and need > s.left:
            return f"${s.left:.2f} left, and this can cost ${need:.2f} on {model}"
        return ""


STEP_KIND = {"developer.execute": "issue", "developer.plan": "issue", "developer.followup": "followup",
             "reviewer.review": "review", "manager.plan": "manager"}

_trackers: dict[int, tuple[Any, SpendTracker]] = {}
_trackers_lock = threading.Lock()


def tracker_for(cfg: Any) -> SpendTracker | None:
    """The process's tracker for this config, or None when `spending.enabled` is off."""
    if not getattr(cfg, "spending", None) or not cfg.spending.enabled:
        return None
    with _trackers_lock:
        hit = _trackers.get(id(cfg))
        if hit is None or hit[0] is not cfg:
            hit = _trackers[id(cfg)] = (cfg, SpendTracker(cfg))
        return hit[1]


def metered(tracker: SpendTracker | None, kind_of: Callable[[Any], str], handler: Callable[[Any], Any],
            unfinished: set[str]) -> Callable[[Any], Any]:
    """`handler`, with what each item costs recorded."""
    if tracker is None:
        return handler

    def run(item: Any) -> Any:
        with tracker.task(kind_of(item), item.ref) as finished:
            outcome = handler(item)
            finished(getattr(outcome, "status", None) not in unfinished)
            return outcome
    return run
