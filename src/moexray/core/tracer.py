"""Trace writer interface."""

from abc import ABC, abstractmethod
from pathlib import Path

from .types import RoutingEvent, TraceMeta


class TraceWriter(ABC):
    @abstractmethod
    def write_meta(self, meta: TraceMeta) -> None: ...

    @abstractmethod
    def write_event(self, event: RoutingEvent) -> None: ...

    @abstractmethod
    def close(self) -> None: ...


class JSONLTraceWriter(TraceWriter):
    def __init__(self, path: Path) -> None: ...

    def write_meta(self, meta: TraceMeta) -> None: ...

    def write_event(self, event: RoutingEvent) -> None: ...

    def close(self) -> None: ...
