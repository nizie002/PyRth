"""Lightweight, optional performance monitoring utilities."""

from __future__ import annotations

import time
from types import TracebackType
from typing import Callable, Literal, List, ParamSpec, Tuple, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class _NoOpSection:
    def __enter__(self) -> _NoOpSection:
        return self

    def __exit__(self, *exc_info: object) -> Literal[False]:
        return False


class _Section:
    def __init__(self, name: str, spans: List[Tuple[str, float]]):
        self._name = name
        self._spans = spans
        self._start = time.perf_counter()

    def __enter__(self) -> _Section:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        duration = time.perf_counter() - self._start
        self._spans.append((self._name, duration))
        return False


class PerformanceMonitor:
    """Collect coarse timing data with negligible overhead when disabled."""

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self._spans: List[Tuple[str, float]] = []
        self._noop = _NoOpSection()

    def section(self, name: str) -> _Section | _NoOpSection:
        """Return a context manager to time a code section."""
        if not self.enabled:
            return self._noop
        return _Section(name, self._spans)

    def wrap(self, name: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
        """Decorator helper to time a function call."""

        def decorator(func: Callable[P, R]) -> Callable[P, R]:
            if not self.enabled:
                return func

            def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
                with self.section(name):
                    return func(*args, **kwargs)

            return wrapped

        return decorator

    def spans(self) -> List[Tuple[str, float]]:
        """Return recorded (name, duration) pairs."""
        return list(self._spans)
