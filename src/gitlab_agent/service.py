"""The polling loop: every ``poll.interval_seconds`` ask the role's work source for ready items
and hand them to the role's handler, up to ``poll.max_concurrent_tasks`` at a time."""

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


class WorkSource(Protocol):
    def recover(self) -> None: ...

    def find_work(self, active: set[str], limit: int) -> list[Any]:
        """Return up to ``limit`` items that are ready to be worked (each has a ``.ref``)."""
        ...


class AgentService:
    def __init__(self, config: Config, source: WorkSource, handler: Callable[[Any], Any], state: StateStore):
        self.cfg = config
        self.source = source
        self.handler = handler
        self.state = state
        self.stop_event = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=config.poll.max_concurrent_tasks, thread_name_prefix="task")
        self._active: dict[str, Future[Any]] = {}
        self._cycles = 0
        self._last_error: str | None = None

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

    def poll_once(self) -> list[Future[Any]]:
        self._reap()
        self._cycles += 1
        submitted: list[Future[Any]] = []
        capacity = self.cfg.poll.max_concurrent_tasks - len(self._active)
        items: list[Any] = []
        if capacity > 0:
            try:
                items = self.source.find_work(set(self._active), capacity)
                self._last_error = None
            except Exception as exc:
                log.exception("Failed to look for work")
                self._last_error = f"{type(exc).__name__}: {exc}"
        for item in items[:capacity]:
            fut = self._executor.submit(self.handler, item)
            self._active[item.ref] = fut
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
        self._install_signal_handlers()
        self.source.recover()
        log.info("Agent loop started: role %s, polling every %ss, up to %d concurrent task(s)",
                 self.cfg.agent.role, self.cfg.poll.interval_seconds, self.cfg.poll.max_concurrent_tasks)
        while not self.stop_event.is_set():
            started = time.monotonic()
            self.poll_once()
            remaining = self.cfg.poll.interval_seconds - (time.monotonic() - started)
            # Keep the heartbeat fresh while waiting so health checks reflect a live loop.
            while remaining > 0 and not self.stop_event.is_set():
                step = min(remaining, 5)
                self.stop_event.wait(step)
                remaining -= step
                self._reap()
                self._heartbeat()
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
            log.info("Received signal %s; finishing current work and stopping", signum)
            self.stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, handler)
            except ValueError:  # not in main thread (tests)
                pass
