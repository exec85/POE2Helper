from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .capture import capture_region
from .model import MonitorInfo


TEMPLATE_PATH = Path(__file__).with_name("assets") / "buff_q_template.png"


@dataclass(frozen=True)
class BuffMatchResult:
    found: bool
    score: float
    location: tuple[int, int] | None
    region: tuple[int, int, int, int]
    image: np.ndarray


def default_buff_region(monitor: MonitorInfo) -> tuple[int, int, int, int]:
    width = min(760, max(360, int(monitor.width * 0.38)))
    height = min(150, max(100, int(monitor.height * 0.11)))
    return monitor.left, monitor.top, width, height


def load_buff_template() -> np.ndarray:
    template = cv2.imread(str(TEMPLATE_PATH), cv2.IMREAD_COLOR)
    if template is None or template.size == 0:
        raise RuntimeError(f"Buff template not found: {TEMPLATE_PATH}")
    return template


def find_buff_icon(monitor: MonitorInfo, threshold: float) -> BuffMatchResult:
    left, top, width, height = default_buff_region(monitor)
    image = capture_region(left, top, width, height)
    template = load_buff_template()

    if image.shape[0] < template.shape[0] or image.shape[1] < template.shape[1]:
        return BuffMatchResult(False, 0.0, None, (left, top, width, height), image)

    haystack = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    needle = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    result = cv2.matchTemplate(haystack, needle, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    score = float(max_val)
    found = score >= threshold
    return BuffMatchResult(found, score, max_loc if found else None, (left, top, width, height), image)


def draw_buff_match(result: BuffMatchResult) -> np.ndarray:
    out = result.image.copy()
    if result.location is None:
        return out
    template = load_buff_template()
    x, y = result.location
    cv2.rectangle(out, (x, y), (x + template.shape[1], y + template.shape[0]), (0, 255, 255), 2)
    cv2.putText(out, f"{result.score:.2f}", (x, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out
