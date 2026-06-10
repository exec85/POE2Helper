from __future__ import annotations

import numpy as np

from .model import GRID_SIZE, DetectedItem, Move

Rect = tuple[int, int, int, int]


def _rect(move_or_item) -> Rect:
    return (move_or_item.from_x, move_or_item.from_y, move_or_item.width, move_or_item.height)


def _item_rect(item: DetectedItem) -> Rect:
    return (item.x, item.y, item.width, item.height)


def _overlaps(a: Rect, b: Rect) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _target_rect(move: Move) -> Rect:
    return (move.to_x, move.to_y, move.width, move.height)


def _rect_free(rect: Rect, positions: dict[int, Rect], ignore_item_id: int | None = None) -> bool:
    return all(item_id == ignore_item_id or not _overlaps(rect, other) for item_id, other in positions.items())


def _find_buffer_position(width: int, height: int, positions: dict[int, Rect], final_targets: list[Rect]) -> tuple[int, int] | None:
    for y in range(GRID_SIZE - height, -1, -1):
        for x in range(GRID_SIZE - width, -1, -1):
            rect = (x, y, width, height)
            if not _rect_free(rect, positions):
                continue
            if any(_overlaps(rect, target) for target in final_targets):
                continue
            return x, y
    for y in range(GRID_SIZE - height, -1, -1):
        for x in range(GRID_SIZE - width, -1, -1):
            rect = (x, y, width, height)
            if _rect_free(rect, positions):
                return x, y
    return None


def _order_moves_for_execution(items: list[DetectedItem], moves: list[Move]) -> list[Move]:
    positions: dict[int, Rect] = {item.id: _item_rect(item) for item in items}
    remaining: dict[int, Move] = {move.item_id: Move(move.item_id, move.from_x, move.from_y, move.to_x, move.to_y, move.width, move.height) for move in moves}
    final_targets = [_target_rect(move) for move in moves]
    ordered: list[Move] = []
    safety = 0

    while remaining and safety < 500:
        safety += 1
        executable_id: int | None = None
        for item_id, move in remaining.items():
            target = _target_rect(move)
            blockers = [
                blocker_id
                for blocker_id, rect in positions.items()
                if blocker_id != item_id and _overlaps(target, rect)
            ]
            if not blockers:
                executable_id = item_id
                break

        if executable_id is not None:
            move = remaining.pop(executable_id)
            current = positions[move.item_id]
            move.from_x, move.from_y = current[0], current[1]
            ordered.append(move)
            positions[move.item_id] = _target_rect(move)
            continue

        first_move = next(iter(remaining.values()))
        blockers = [
            item_id
            for item_id, rect in positions.items()
            if item_id != first_move.item_id and _overlaps(rect, _target_rect(first_move))
        ]
        blocker_id = next((item_id for item_id in blockers if item_id in remaining), blockers[0] if blockers else first_move.item_id)
        bx, by, bw, bh = positions[blocker_id]
        buffer_pos = _find_buffer_position(bw, bh, positions, final_targets)
        if buffer_pos is None:
            ordered.extend(remaining.values())
            break

        buffer_move = Move(blocker_id, bx, by, buffer_pos[0], buffer_pos[1], bw, bh)
        ordered.append(buffer_move)
        positions[blocker_id] = (buffer_pos[0], buffer_pos[1], bw, bh)
        if blocker_id in remaining:
            remaining[blocker_id].from_x = buffer_pos[0]
            remaining[blocker_id].from_y = buffer_pos[1]

    return ordered


def plan_compact_sort(items: list[DetectedItem]) -> tuple[list[DetectedItem], list[Move]]:
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    ordered = sorted(items, key=lambda item: (item.area, item.height, item.width), reverse=True)
    planned: list[DetectedItem] = []
    moves: list[Move] = []

    for item in ordered:
        placed = False
        for y in range(GRID_SIZE - item.height + 1):
            if placed:
                break
            for x in range(GRID_SIZE - item.width + 1):
                if not grid[y : y + item.height, x : x + item.width].any():
                    item.target_x = x
                    item.target_y = y
                    grid[y : y + item.height, x : x + item.width] = True
                    planned.append(item)
                    placed = True
                    if item.x != x or item.y != y:
                        moves.append(Move(item.id, item.x, item.y, x, y, item.width, item.height))
                    break
        if not placed:
            item.target_x = item.x
            item.target_y = item.y
            planned.append(item)
    planned.sort(key=lambda item: item.id)
    moves = _order_moves_for_execution(planned, moves)
    return planned, moves


def target_is_free_or_same(occupancy: np.ndarray, move: Move) -> bool:
    target = occupancy[move.to_y : move.to_y + move.height, move.to_x : move.to_x + move.width].copy()
    source_overlaps = (
        move.to_x < move.from_x + move.width
        and move.to_x + move.width > move.from_x
        and move.to_y < move.from_y + move.height
        and move.to_y + move.height > move.from_y
    )
    if source_overlaps:
        for y in range(move.from_y, move.from_y + move.height):
            for x in range(move.from_x, move.from_x + move.width):
                ty = y - move.to_y
                tx = x - move.to_x
                if 0 <= ty < target.shape[0] and 0 <= tx < target.shape[1]:
                    target[ty, tx] = False
    return not target.any()
