"""How much of a model's window a run may fill (`runner.context_source`).

* `config` (default): `runner.max_context_tokens` and `runner.max_context_chars`, the same for every model.
* `gateway`: each model's own input limit as the gateway reports it (LiteLLM's `max_input_tokens`; `context_tokens`
  in models.yaml overrides it), times `runner.context_fraction`. The local values are then used only for a model
  the gateway gives no limit for, so switching back to `config` is how a deployment is held to a smaller size.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

# Compaction counts characters before a prompt is sent and tokens after. Code runs at 2.5-3 characters a token;
# the low end keeps the first check from letting through a prompt that is over the budget.
CHARS_PER_TOKEN = 2.5


@dataclass(frozen=True)
class ContextBudget:
    tokens: int                  # compact once a prompt was larger than this (0: no token limit)
    chars: int                   # compact history above this
    source: str                  # "config" | "gateway" | "fallback" (gateway wanted, but it gave no limit)
    window: int | None = None    # the model's input limit the budget was worked out from

    @property
    def size(self) -> int:
        """The budget in tokens, estimated from the characters when there's no token limit."""
        return self.tokens or self.chars // 3


def from_window(cfg: Any, window: int) -> ContextBudget:
    tokens = int(window * cfg.runner.context_fraction)
    return ContextBudget(tokens, int(tokens * CHARS_PER_TOKEN), "gateway", window)


def context_budget(cfg: Any, model: str | None = None) -> ContextBudget:
    """The budget for a run on `model` (default: llm.model). Never raises: a gateway problem means the local values."""
    r = cfg.runner
    if r.context_source != "gateway":
        return ContextBudget(r.max_context_tokens, r.max_context_chars, "config")
    from .model_select import catalog_for

    name = model or cfg.llm.model
    try:
        window = catalog_for(cfg).window(name)
    except Exception as exc:
        log.warning("Couldn't read the context limit of %s from the gateway: %s", name, exc)
        window = None
    if window:
        return from_window(cfg, window)
    log.warning("The gateway gives no context limit for %s; using runner.max_context_tokens/max_context_chars. Set "
                "max_input_tokens in its model_info, or context_tokens in models.yaml", name)
    return ContextBudget(r.max_context_tokens, r.max_context_chars, "fallback")
