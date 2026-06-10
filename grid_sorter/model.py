from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

GRID_SIZE = 12
ALLOWED_SHAPES: tuple[tuple[int, int], ...] = (
    (2, 4),
    (2, 3),
    (1, 4),
    (1, 3),
    (2, 2),
    (2, 1),
    (1, 2),
    (1, 1),
)


@dataclass(frozen=True)
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    name: str = ""

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def label(self) -> str:
        suffix = f" - {self.name}" if self.name else ""
        return f"Monitor {self.index}: left={self.left}, top={self.top}, {self.width}x{self.height}{suffix}"


@dataclass
class DetectedItem:
    id: int
    x: int
    y: int
    width: int
    height: int
    confidence: float
    target_x: Optional[int] = None
    target_y: Optional[int] = None

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def low_confidence(self) -> bool:
        return self.confidence < 0.62


@dataclass
class Move:
    item_id: int
    from_x: int
    from_y: int
    to_x: int
    to_y: int
    width: int
    height: int
    status: str = "pending"
