"""Frame timings for the live counters and the bounded preview test."""

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameTiming:
    number: int
    captured: float
    stages_ms: tuple[float, float, float] | None


class FrameRate:
    """Rolling rate of completed frames. Misses advance time without adding a result."""

    def __init__(self, size=120):
        self.history = deque(maxlen=size)
        self.total = 0

    def observe(self, timestamp, valid=True, *, number=None):
        self.total = self.total + int(valid) if number is None else number
        self.history.append((timestamp, self.total))
        start, first = self.history[0]
        return (self.total - first) / (timestamp - start) if timestamp > start else 0.0
