"""Project manager role: knows each managed project's goal and creates the issues needed to reach it."""

from .goals import Goal, load_goals
from .source import ManagerSource
from .worker import ManagerOutcome, ManagerWorker

__all__ = ["Goal", "ManagerOutcome", "ManagerSource", "ManagerWorker", "load_goals"]
