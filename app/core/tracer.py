"""性能追踪器。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class TraceSpan:
    """追踪片段。"""
    name: str
    start: float = field(default_factory=time.time)
    end: float = 0.0
    children: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def finish(self):
        self.end = time.time()

    @property
    def duration(self) -> float:
        return (self.end or time.time()) - self.start


class Tracer:
    """性能追踪器。"""

    def __init__(self, name: str):
        self._name = name
        self._root = TraceSpan(name=name)
        self._stack: list[TraceSpan] = [self._root]

    def start_span(self, name: str, **metadata) -> TraceSpan:
        span = TraceSpan(name=name, metadata=metadata)
        self._stack[-1].children.append(span)
        self._stack.append(span)
        return span

    def end_span(self):
        if len(self._stack) > 1:
            span = self._stack.pop()
            span.finish()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self._root.finish()
        self._print_trace(self._root, 0)

    def _print_trace(self, span: TraceSpan, indent: int):
        prefix = "  " * indent
        duration_ms = span.duration * 1000

        if indent == 0:
            logger.info("[TRACE] %s | total: %.1fms", span.name, duration_ms)
        else:
            parent_duration = self._root.duration * 1000
            pct = (duration_ms / parent_duration * 100) if parent_duration > 0 else 0
            marker = "[!]" if duration_ms > 500 else "   "
            logger.info("%s%s|-- %s: %.1fms (%.0f%%)", marker, prefix, span.name, duration_ms, pct)

        for child in span.children:
            self._print_trace(child, indent + 1)
