"""Recognise a reply that got stuck repeating itself.

Small models asked to type something they don't really know (a long prime, a table) often fall into a loop and
repeat the same few lines until the output limit. That needs different advice from a reply that was just too long,
so replies that hit the limit are checked here.
"""
from __future__ import annotations

from collections import Counter

_TAIL = 12_000


def find_repetition(text: str, min_chars: int = 400, min_repeats: int = 4, near: bool = True) -> str | None:
    """The text a reply was repeating when it ended, or None. Meant for replies that hit the output limit: finished
    text may repeat for good reasons."""
    tail = (text or "")[-_TAIL:]
    size = len(tail)
    for period in range(1, size // min_repeats + 1):    # exact: the end is one unit over and over
        span = max(min_repeats * period, min_chars)
        if span > size:
            break
        if tail[-1] == tail[-1 - period] and tail[-span:-period] == tail[-span + period:]:
            return tail[-period:]
    if not near:
        return None
    lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]   # near: a few lines in changing order
    if len(lines) >= 40:
        counts = Counter(lines)
        if len(counts) <= 0.3 * len(lines):
            return counts.most_common(1)[0][0]
    return None


def stuck_while_writing(text: str, arguments: bool = False) -> str | None:
    """The same for a reply that is still being written, so it can be stopped. Stricter, because the reply might still
    get out of it by itself, and strictest for tool arguments: a file may really contain a long run of equal values."""
    return find_repetition(text, *((6000, 12) if arguments else (1500, 5)), near=False)
