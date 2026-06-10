from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .model import ALLOWED_SHAPES, GRID_SIZE, DetectedItem

MAX_INNER_EDGE_FOR_MERGE_BY_SHAPE = {
    (1, 2): 0.040,
    (1, 3): 0.050,
    (1, 4): 0.055,
    (2, 1): 0.032,
    (2, 2): 0.090,
    (2, 3): 0.075,
    (2, 4): 0.075,
}
MAX_INNER_TO_OUTER_RATIO_BY_SHAPE = {
    (1, 2): 0.70,
    (1, 3): 0.85,
    (1, 4): 0.90,
    (2, 1): 0.55,
    (2, 2): 1.35,
    (2, 3): 1.10,
    (2, 4): 1.10,
}
MIN_SEAM_FOREGROUND_BY_SHAPE = {
    (1, 2): 0.12,
    (1, 3): 0.11,
    (1, 4): 0.10,
    (2, 2): 0.14,
    (2, 3): 0.12,
    (2, 4): 0.12,
}

BACKGROUND_SHAPES: tuple[tuple[int, int], ...] = (
    (2, 4),
    (2, 3),
    (1, 4),
    (1, 3),
    (2, 2),
    (2, 1),
    (1, 2),
    (1, 1),
)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY) if image.shape[2] == 4 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR) if image.shape[2] == 4 else image[:, :, :3]


def detect_occupancy(image: np.ndarray, cell_size: int, threshold: float = 18.0) -> np.ndarray:
    gray = _to_gray(image)
    occupancy = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            cell = gray[y * cell_size : (y + 1) * cell_size, x * cell_size : (x + 1) * cell_size]
            if cell.size == 0:
                continue
            margin = max(2, cell_size // 8)
            inner = cell[margin:-margin, margin:-margin] if cell.shape[0] > 2 * margin and cell.shape[1] > 2 * margin else cell
            contrast = float(inner.std())
            dynamic = float(np.percentile(inner, 90) - np.percentile(inner, 10))
            occupancy[y, x] = max(contrast, dynamic * 0.55) >= threshold
    return occupancy


def _cell_background_features(image: np.ndarray, cell_size: int) -> tuple[np.ndarray, np.ndarray]:
    bgr = _to_bgr(image)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    features = np.zeros((GRID_SIZE, GRID_SIZE, 5), dtype=float)
    item_bg = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    inset = max(5, cell_size // 11)
    patch = max(9, cell_size // 6)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            px = x * cell_size
            py = y * cell_size
            patches = [
                (px + inset, py + inset, px + inset + patch, py + inset + patch),
                (px + cell_size - inset - patch, py + inset, px + cell_size - inset, py + inset + patch),
                (px + inset, py + cell_size - inset - patch, px + inset + patch, py + cell_size - inset),
                (px + cell_size - inset - patch, py + cell_size - inset - patch, px + cell_size - inset, py + cell_size - inset),
                (px + cell_size // 2 - patch // 2, py + inset, px + cell_size // 2 + patch // 2, py + inset + patch),
                (px + cell_size // 2 - patch // 2, py + cell_size - inset - patch, px + cell_size // 2 + patch // 2, py + cell_size - inset),
            ]
            samples: list[np.ndarray] = []
            for x1, y1, x2, y2 in patches:
                roi = hsv[y1:y2, x1:x2]
                if roi.size:
                    samples.append(roi.reshape(-1, 3))
            if not samples:
                continue
            data = np.concatenate(samples, axis=0).astype(np.float32)
            hue = float(np.median(data[:, 0]))
            sat = float(np.median(data[:, 1]))
            val = float(np.median(data[:, 2]))
            sat_p85 = float(np.percentile(data[:, 1], 85))
            val_p85 = float(np.percentile(data[:, 2], 85))
            features[y, x] = (hue, sat, val, sat_p85, val_p85)
            item_bg[y, x] = sat_p85 >= 32 and val_p85 >= 30
    return features, item_bg


def _hue_distance(a: float, b: float) -> float:
    diff = abs(a - b)
    return min(diff, 180.0 - diff)


def _backgrounds_similar(a: np.ndarray, b: np.ndarray) -> bool:
    hue_a, sat_a, val_a, sat85_a, val85_a = [float(v) for v in a]
    hue_b, sat_b, val_b, sat85_b, val85_b = [float(v) for v in b]
    if sat85_a < 28 or sat85_b < 28:
        return False
    return _hue_distance(hue_a, hue_b) <= 18 and abs(sat_a - sat_b) <= 55 and abs(val_a - val_b) <= 55


def _rect_bg_score(features: np.ndarray, item_bg: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    cells = [(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)]
    bg_count = sum(1 for cx, cy in cells if item_bg[cy, cx])
    if bg_count < w * h:
        return -1.0
    pairs = 0
    similar = 0
    for cy in range(y, y + h):
        for cx in range(x, x + w - 1):
            pairs += 1
            similar += 1 if _backgrounds_similar(features[cy, cx], features[cy, cx + 1]) else 0
    for cy in range(y, y + h - 1):
        for cx in range(x, x + w):
            pairs += 1
            similar += 1 if _backgrounds_similar(features[cy, cx], features[cy + 1, cx]) else 0
    continuity = 1.0 if pairs == 0 else similar / float(pairs)
    area_bonus = min(0.28, (w * h - 1) * 0.045)
    return continuity + area_bonus


def detect_objects_by_background(
    image: np.ndarray,
    occupancy: np.ndarray,
    cell_size: int,
    prefer_2x2: bool = True,
) -> list[DetectedItem]:
    features, item_bg = _cell_background_features(image, cell_size)
    candidates_mask = occupancy | item_bg
    assigned = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    items: list[DetectedItem] = []
    shapes = sorted(BACKGROUND_SHAPES, key=lambda shape: (shape[0] * shape[1], shape[1], shape[0]), reverse=True)
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if assigned[y, x] or not candidates_mask[y, x]:
                continue
            best: tuple[float, int, int, int, int] | None = None
            for w, h in shapes:
                for yy in range(y - h + 1, y + 1):
                    for xx in range(x - w + 1, x + 1):
                        if xx < 0 or yy < 0 or xx + w > GRID_SIZE or yy + h > GRID_SIZE:
                            continue
                        rect_assigned = assigned[yy : yy + h, xx : xx + w]
                        rect_candidates = candidates_mask[yy : yy + h, xx : xx + w]
                        if rect_assigned.any() or not bool(rect_candidates.all()):
                            continue
                        score = _rect_bg_score(features, item_bg, xx, yy, w, h)
                        if w * h > 1 and score < (0.50 if prefer_2x2 else 0.62):
                            continue
                        if w * h == 1:
                            score = max(score, 0.58)
                        value = score + (w * h) * 0.11
                        if best is None or value > best[0]:
                            best = (value, xx, yy, w, h)
            if best is None:
                item_x, item_y, width, height, confidence = x, y, 1, 1, 0.52
            else:
                value, item_x, item_y, width, height = best
                confidence = min(0.96, max(0.58, value))
            item_id = len(items) + 1
            items.append(DetectedItem(item_id, item_x, item_y, width, height, confidence))
            assigned[item_y : item_y + height, item_x : item_x + width] = True
    return items


def compute_edges(image: np.ndarray, low_threshold: int = 60, high_threshold: int = 160, auto: bool = True) -> np.ndarray:
    gray = cv2.GaussianBlur(_to_gray(image), (5, 5), 0)
    if auto:
        median = float(np.median(gray))
        low_threshold = int(max(0, 0.66 * median))
        high_threshold = int(min(255, 1.33 * median))
        if high_threshold <= low_threshold:
            high_threshold = min(255, low_threshold + 60)
    return cv2.Canny(gray, low_threshold, high_threshold)


def _edge_density(edges: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    h, w = edges.shape[:2]
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = edges[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi)) / float(roi.size)


def measure_inner_edge_score(edges: np.ndarray, x: int, y: int, w: int, h: int, cell_size: int) -> float:
    scores: list[float] = []
    band = max(2, cell_size // 12)
    px = x * cell_size
    py = y * cell_size
    for ix in range(1, w):
        gx = px + ix * cell_size
        scores.append(_edge_density(edges, gx - band, py + band, gx + band + 1, py + h * cell_size - band))
    for iy in range(1, h):
        gy = py + iy * cell_size
        scores.append(_edge_density(edges, px + band, gy - band, px + w * cell_size - band, gy + band + 1))
    return float(np.mean(scores)) if scores else 0.0


def measure_outer_edge_score(edges: np.ndarray, x: int, y: int, w: int, h: int, cell_size: int) -> float:
    band = max(2, cell_size // 10)
    x1 = x * cell_size
    y1 = y * cell_size
    x2 = (x + w) * cell_size
    y2 = (y + h) * cell_size
    parts = [
        _edge_density(edges, x1, y1, x2, y1 + band),
        _edge_density(edges, x1, y2 - band, x2, y2),
        _edge_density(edges, x1, y1, x1 + band, y2),
        _edge_density(edges, x2 - band, y1, x2, y2),
    ]
    return float(np.mean(parts))


def score_candidate(edges: np.ndarray, x: int, y: int, w: int, h: int, cell_size: int) -> float:
    outer = measure_outer_edge_score(edges, x, y, w, h, cell_size)
    inner = measure_inner_edge_score(edges, x, y, w, h, cell_size)
    shape_bonus = min(0.18, (w * h - 1) * 0.035)
    score = 0.58 + outer * 2.3 - inner * 1.8 + shape_bonus
    return float(max(0.05, min(0.98, score)))


def _foreground_ratio(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    h, w = gray.shape[:2]
    x1 = max(0, min(w, x1))
    x2 = max(0, min(w, x2))
    y1 = max(0, min(h, y1))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    bright = roi > 42
    textured = cv2.Laplacian(roi, cv2.CV_32F).var() > 80.0
    return float(np.count_nonzero(bright)) / float(roi.size) if textured else float(np.count_nonzero(bright)) / float(roi.size) * 0.55


def _seam_foreground_score(image: np.ndarray, x: int, y: int, w: int, h: int, cell_size: int) -> float:
    if w * h <= 1:
        return 1.0
    gray = _to_gray(image)
    scores: list[float] = []
    band = max(4, cell_size // 10)
    inset = max(8, cell_size // 5)
    px = x * cell_size
    py = y * cell_size
    for ix in range(1, w):
        gx = px + ix * cell_size
        scores.append(_foreground_ratio(gray, gx - band, py + inset, gx + band + 1, py + h * cell_size - inset))
    for iy in range(1, h):
        gy = py + iy * cell_size
        scores.append(_foreground_ratio(gray, px + inset, gy - band, px + w * cell_size - inset, gy + band + 1))
    return float(np.mean(scores)) if scores else 1.0


def _merge_allowed_by_edges(
    image: np.ndarray,
    edges: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    cell_size: int,
    prefer_2x2: bool = True,
) -> bool:
    if w * h <= 1:
        return True
    inner = measure_inner_edge_score(edges, x, y, w, h, cell_size)
    outer = measure_outer_edge_score(edges, x, y, w, h, cell_size)
    max_inner = MAX_INNER_EDGE_FOR_MERGE_BY_SHAPE.get((w, h), 0.055)
    max_ratio = MAX_INNER_TO_OUTER_RATIO_BY_SHAPE.get((w, h), 0.85)
    seam_score = _seam_foreground_score(image, x, y, w, h, cell_size)
    min_seam = MIN_SEAM_FOREGROUND_BY_SHAPE.get((w, h), 1.0)
    if prefer_2x2 and (w, h) == (2, 2) and seam_score >= 0.055:
        return True
    if seam_score >= min_seam and (w, h) != (2, 1):
        return True
    return inner <= max_inner or inner <= outer * max_ratio


def _components(occupancy: np.ndarray) -> list[list[tuple[int, int]]]:
    seen = np.zeros_like(occupancy, dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            if not occupancy[y, x] or seen[y, x]:
                continue
            comp: list[tuple[int, int]] = []
            q: deque[tuple[int, int]] = deque([(x, y)])
            seen[y, x] = True
            while q:
                cx, cy = q.popleft()
                comp.append((cx, cy))
                for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                    if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and occupancy[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((nx, ny))
            comps.append(comp)
    return comps


def _rect_filled(cells: set[tuple[int, int]], x: int, y: int, w: int, h: int) -> bool:
    return all((cx, cy) in cells for cy in range(y, y + h) for cx in range(x, x + w))


def _single_row_cells_are_separate(edges: np.ndarray, x: int, y: int, cell_size: int) -> bool:
    band = max(2, cell_size // 12)
    inset = max(8, cell_size // 5)
    gx = (x + 1) * cell_size
    gy = y * cell_size
    seam = _edge_density(edges, gx - band, gy + inset, gx + band + 1, gy + cell_size - inset)
    return seam >= 0.025


def _split_mixed_2x3(
    image: np.ndarray,
    edges: np.ndarray,
    x: int,
    y: int,
    cell_size: int,
    next_id: int,
    prefer_2x2: bool,
) -> list[DetectedItem] | None:
    bottom_2x2 = _merge_allowed_by_edges(image, edges, x, y + 1, 2, 2, cell_size, prefer_2x2)
    top_row_separate = _single_row_cells_are_separate(edges, x, y, cell_size)
    if bottom_2x2 and top_row_separate:
        return [
            DetectedItem(next_id, x, y, 1, 1, 0.78),
            DetectedItem(next_id + 1, x + 1, y, 1, 1, 0.78),
            DetectedItem(next_id + 2, x, y + 1, 2, 2, score_candidate(edges, x, y + 1, 2, 2, cell_size)),
        ]

    top_2x2 = _merge_allowed_by_edges(image, edges, x, y, 2, 2, cell_size, prefer_2x2)
    bottom_row_separate = _single_row_cells_are_separate(edges, x, y + 2, cell_size)
    if top_2x2 and bottom_row_separate:
        return [
            DetectedItem(next_id, x, y, 2, 2, score_candidate(edges, x, y, 2, 2, cell_size)),
            DetectedItem(next_id + 1, x, y + 2, 1, 1, 0.78),
            DetectedItem(next_id + 2, x + 1, y + 2, 1, 1, 0.78),
        ]

    return None


def _fit_component(
    image: np.ndarray,
    cells_list: list[tuple[int, int]],
    edges: np.ndarray,
    cell_size: int,
    next_id: int,
    prefer_2x2: bool = True,
) -> list[DetectedItem]:
    cells = set(cells_list)
    min_x = min(x for x, _ in cells)
    max_x = max(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    max_y = max(y for _, y in cells)
    bw = max_x - min_x + 1
    bh = max_y - min_y + 1

    if bw == 2 and bh == 3 and len(cells) == 6 and _rect_filled(cells, min_x, min_y, bw, bh):
        split_items = _split_mixed_2x3(image, edges, min_x, min_y, cell_size, next_id, prefer_2x2)
        if split_items is not None:
            return split_items

    if (
        (bw, bh) in ALLOWED_SHAPES
        and len(cells) == bw * bh
        and _rect_filled(cells, min_x, min_y, bw, bh)
        and _merge_allowed_by_edges(image, edges, min_x, min_y, bw, bh, cell_size, prefer_2x2)
    ):
        conf = score_candidate(edges, min_x, min_y, bw, bh, cell_size)
        exact_rect_min_conf = 0.30 if prefer_2x2 and (bw, bh) == (2, 2) else 0.40 if (bw, bh) == (2, 2) else 0.48
        if conf >= exact_rect_min_conf or bw * bh == 1:
            return [DetectedItem(next_id, min_x, min_y, bw, bh, conf)]

    items: list[DetectedItem] = []
    remaining = set(cells)
    shapes = sorted(ALLOWED_SHAPES, key=lambda s: (s[0] * s[1], s[1], s[0]), reverse=True)
    item_id = next_id
    while remaining:
        best: tuple[float, int, int, int, int] | None = None
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                if (x, y) not in remaining:
                    continue
                for w, h in shapes:
                    if x + w > GRID_SIZE or y + h > GRID_SIZE:
                        continue
                    shape_cells = {(cx, cy) for cy in range(y, y + h) for cx in range(x, x + w)}
                    if not shape_cells.issubset(remaining):
                        continue
                    if not _merge_allowed_by_edges(image, edges, x, y, w, h, cell_size, prefer_2x2):
                        continue
                    conf = score_candidate(edges, x, y, w, h, cell_size)
                    value = (w * h) + conf
                    if best is None or value > best[0]:
                        best = (value, x, y, w, h)
        if best is None:
            x, y = sorted(remaining, key=lambda p: (p[1], p[0]))[0]
            items.append(DetectedItem(item_id, x, y, 1, 1, 0.45))
            remaining.remove((x, y))
            item_id += 1
            continue
        _, x, y, w, h = best
        conf = score_candidate(edges, x, y, w, h, cell_size)
        min_conf = 0.30 if prefer_2x2 and (w, h) == (2, 2) else 0.42 if (w, h) == (2, 2) else 0.52
        if w * h > 1 and conf < min_conf:
            x, y = sorted(remaining, key=lambda p: (p[1], p[0]))[0]
            w, h, conf = 1, 1, 0.50
        items.append(DetectedItem(item_id, x, y, w, h, conf))
        for cy in range(y, y + h):
            for cx in range(x, x + w):
                remaining.discard((cx, cy))
        item_id += 1
    return items


def detect_objects(
    image: np.ndarray,
    occupancy: np.ndarray,
    cell_size: int,
    low_threshold: int = 60,
    high_threshold: int = 160,
    auto_canny: bool = True,
    prefer_2x2: bool = True,
) -> list[DetectedItem]:
    edges = compute_edges(image, low_threshold, high_threshold, auto_canny)
    items: list[DetectedItem] = []
    next_id = 1
    for comp in _components(occupancy):
        fitted = _fit_component(image, comp, edges, cell_size, next_id, prefer_2x2)
        items.extend(fitted)
        next_id += len(fitted)
    return items
