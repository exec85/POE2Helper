from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def ensure_debug_dir() -> Path:
    path = Path("debug")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_image(name: str, image: np.ndarray) -> None:
    path = ensure_debug_dir() / name
    cv2.imwrite(str(path), image)


def draw_detected_items(image: np.ndarray, items: list, cell_size: int) -> np.ndarray:
    out = image.copy()
    for item in items:
        x1 = int(item.x * cell_size)
        y1 = int(item.y * cell_size)
        x2 = int((item.x + item.width) * cell_size)
        y2 = int((item.y + item.height) * cell_size)
        color = (0, 255, 255) if item.low_confidence else (255, 160, 0)
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        cv2.putText(out, str(item.id), (x1 + 4, y1 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out
