from __future__ import annotations

import time
from typing import Callable, Optional

import mss
import numpy as np


class CaptureError(RuntimeError):
    pass


def capture_region(left: int, top: int, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        raise CaptureError("Capture region has invalid size.")
    monitor = {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}
    try:
        with mss.mss() as sct:
            raw = sct.grab(monitor)
            return np.array(raw)[:, :, :3].copy()
    except Exception as exc:
        raise CaptureError(f"Screenshot capture failed: {exc}") from exc


def capture_under_overlay(
    left: int,
    top: int,
    width: int,
    height: int,
    hide_overlay: Optional[Callable[[], None]] = None,
    show_overlay: Optional[Callable[[], None]] = None,
    settle_ms: int = 150,
) -> np.ndarray:
    try:
        if hide_overlay:
            hide_overlay()
            time.sleep(max(0, settle_ms) / 1000.0)
        return capture_region(left, top, width, height)
    finally:
        if show_overlay:
            show_overlay()
            time.sleep(0.05)
