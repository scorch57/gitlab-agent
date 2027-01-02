"""The polling loop: every ``poll.interval_seconds`` ask the role's work source for ready items
and hand them to the role's handler, up to ``poll.max_concurrent_tasks`` at a time.

With ``poll.repoll_on_completion`` a task that finishes successfully triggers another check right away
(at most every ``poll.repoll_min_gap_seconds``), so queued work doesn't wait for the next interval."""

from __future__ import annotations

import logging
import signal
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from typing import Any, Callable, Protocol

from .config import Config
from .state import StateStore

log = logging.getLogger(__name__)

# Outcomes after which the loop doesn't check again early: the same failure would likely repeat at once.
NO_REPOLL_STATUSES = {"failed", "retry", "error", "stopped", "waiting"}


class WorkSource(Protocol):
    def recover(self) -> None: ...

    def find_work(self, active: set[str], limit: int) -> list[Any]:
        """Return up to ``limit`` items that are ready to be worked (each has a ``.ref``)."""
        ...


class AgentService:
    def __init__(self, config: Config, source: WorkSource, handler: Callable[[Any], Any], state: StateStore,
                 llm: Any = None):
        self.cfg = config
        self.source = source
        self.llm = llm                        # its `spending` tracker (if any) says whether there is budget to work
        self._no_budget = False
        self.handler = handler
        self.state = state
        self.stop_event = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=config.poll.max_concurrent_tasks, thread_name_prefix="task")
        self._active: dict[str, Future[Any]] = {}
        self._cycles = 0
        self._last_error: str | None = None
        self._wake = threading.Event()        # set whenever a task finishes
        self._repoll = False                  # a task finished successfully since the last poll

    def _on_done(self, fut: Future[Any]) -> None:
        try:
            status = getattr(fut.result(), "status", None)
            ok = status not in NO_REPOLL_STATUSES
        except BaseException:                 # crashed or cancelled
            ok = False
        if ok:
            self._repoll = True
        self._wake.set()

    def _reap(self) -> None:
        for ref, fut in list(self._active.items()):
            if fut.done():
                del self._active[ref]
                exc = fut.exception()
                if exc:
                    log.error("Task %s crashed: %s", ref, exc)

    def _heartbeat(self) -> None:
        self.state.heartbeat(cycle=self._cycles, role=self.cfg.agent.role, active=sorted(self._active),
                             last_error=self._last_error, interval=self.cfg.poll.interval_seconds)

    def _has_budget(self) -> bool:
        """Is there any of the gateway's budget left to work with? Logged when that changes."""
        tracker = getattr(self.llm, "spending", None)
        if tracker is None:
            return True
        try:
            status = tracker.refresh(self.llm)
            able = tracker.can_work(self.llm, self.cfg.agent.role)
        except Exception:
            log.exception("Could not check the model budget")
            return True
        if able == self._no_budget:
            self._no_budget = not able
            if not able:
                log.warning("The model budget is used up (%s): starting nothing until there is budget again",
                            status.describe())
            else:
                log.info("There is model budget again: %s", status.describe())
        return able

    def poll_once(self) -> list[Future[Any]]:
        self._reap()
        self._cycles += 1
        submitted: list[Future[Any]] = []
        capacity = self.cfg.poll.max_concurrent_tasks - len(self._active)
        items: list[Any] = []
        able = self._has_budget()             # also while busy, so a reset is noticed when it happens
        if capacity > 0 and able:
            try:
                items = self.source.find_work(set(self._active), capacity)
                self._last_error = None
            except Exception as exc:
                log.exception("Failed to look for work")
                self._last_error = f"{type(exc).__name__}: {exc}"
        for item in items[:capacity]:
            if item.ref in self._active:
                continue
            fut = self._executor.submit(self.handler, item)
            self._active[item.ref] = fut
            fut.add_done_callback(self._on_done)
            submitted.append(fut)
        log.info("Poll #%d: %d started, %d running", self._cycles, len(submitted), len(self._active))
        self._heartbeat()
        return submitted

    def run_once(self) -> list[Any]:
        self.source.recover()
        futures = self.poll_once()
        wait(futures)
        return [f.result() for f in futures]

    def run_forever(self) -> None:
        self._signal: int | None = None
        self._install_signal_handlers()
        self.source.recover()
        log.info("Agent loop started: role %s, polling every %ss, up to %d concurrent task(s)",
                 self.cfg.agent.role, self.cfg.poll.interval_seconds, self.cfg.poll.max_concurrent_tasks)
        P = self.cfg.poll
        while not self.stop_event.is_set():
            self._repoll = False
            started = time.monotonic()
            self.poll_once()
            deadline = started + P.interval_seconds
            # Wait for the next interval, keeping the heartbeat fresh so health checks see a live loop; check
            # early when a task has finished successfully and there's room for another.
            while not self.stop_event.is_set():
                now = time.monotonic()
                if now >= deadline:
                    break
                self._reap()
                early = (P.repoll_on_completion and self._repoll
                         and len(self._active) < P.max_concurrent_tasks)
                if early and now - started >= P.repoll_min_gap_seconds:
                    log.info("A task finished; checking for more work now")
                    break
                timeout = min(5.0, deadline - now)
                if early:
                    timeout = min(timeout, max(0.05, started + P.repoll_min_gap_seconds - now))
                self._wake.wait(timeout)
                self._wake.clear()
                self._heartbeat()
        if self._signal is not None:
            log.info("Received signal %s; finishing current work and stopping", self._signal)
        self.shutdown()

    def shutdown(self) -> None:
        if self._active:
            log.info("Waiting up to %ss for %d running task(s) to finish", self.cfg.poll.shutdown_grace_seconds,
                     len(self._active))
            wait(list(self._active.values()), timeout=self.cfg.poll.shutdown_grace_seconds)
        self._executor.shutdown(wait=False, cancel_futures=True)
        log.info("Agent loop stopped")

    def _install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: object) -> None:
            self._signal = signum
            self.stop_event.set()
            self._wake.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, handler)
            except ValueError:  # not in main thread (tests)
                pass
