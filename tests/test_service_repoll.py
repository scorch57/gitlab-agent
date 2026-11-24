"""The loop checks for more work as soon as a task finishes, instead of waiting for the next interval."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from gitlab_agent.service import AgentService
from gitlab_agent.state import StateStore


@dataclass
class Item:
    ref: str


@dataclass
class Result:
    status: str


class Queue:
    """A work source handing out one queued item per poll."""

    def __init__(self, refs: list[str]):
        self.refs = list(refs)
        self.polls: list[float] = []

    def recover(self) -> None:
        pass

    def find_work(self, active: set[str], limit: int) -> list[Item]:
        self.polls.append(time.monotonic())
        return [Item(self.refs.pop(0))] if self.refs and limit else []


def run(make_config, tmp_path, refs, status="mr_opened", seconds=3.5, **overrides):
    cfg = make_config("http://llm.invalid", poll__interval_seconds=60, poll__repoll_min_gap_seconds=1, **overrides)
    source = Queue(refs)
    started: list[tuple[str, float]] = []

    def handler(item: Item) -> Result:
        started.append((item.ref, time.monotonic()))
        time.sleep(0.2)
        if status == "crash":
            raise RuntimeError("boom")
        return Result(status)

    service = AgentService(cfg, source, handler, StateStore(tmp_path / "state"))
    service._install_signal_handlers = lambda: None
    t = threading.Thread(target=service.run_forever, daemon=True)
    t.start()
    time.sleep(seconds)
    service.stop_event.set()
    t.join(10)
    return [r for r, _ in started], source


def test_finished_task_triggers_the_next_check(make_config, tmp_path):
    started, source = run(make_config, tmp_path, ["!1", "!2", "!3"])
    assert started == ["!1", "!2", "!3"]                  # all three within seconds, not 60s apart
    gaps = [b - a for a, b in zip(source.polls, source.polls[1:])]
    assert all(g >= 0.95 for g in gaps[:3])               # never more often than the minimum gap


def test_no_early_check_after_a_failure_or_crash(make_config, tmp_path):
    for status in ("failed", "retry", "crash"):
        started, _ = run(make_config, tmp_path / status, ["!1", "!2"], status=status, seconds=2.5)
        assert started == ["!1"], status                   # the next one waits for the regular interval


def test_early_check_can_be_turned_off(make_config, tmp_path):
    started, _ = run(make_config, tmp_path, ["!1", "!2"], seconds=2.5, poll__repoll_on_completion=False)
    assert started == ["!1"]


def test_idle_queue_falls_back_to_the_interval(make_config, tmp_path):
    _, source = run(make_config, tmp_path, ["!1"], seconds=3.5)
    assert len(source.polls) == 2                          # the start, one early check after !1, then quiet
