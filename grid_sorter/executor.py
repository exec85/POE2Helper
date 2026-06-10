from __future__ import annotations

import threading
import time

import pyautogui

from .model import Move

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.005

PICKUP_HOLD_SECONDS = 0.075
DROP_HOLD_SECONDS = 0.085
POST_DROP_PAUSE_SECONDS = 0.12
MOVE_STEP_SECONDS = 0.025
RETRY_SPEED_MULTIPLIER = 2.8


class DragExecutor:
    def __init__(self) -> None:
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def reset(self) -> None:
        self._stop_event.clear()

    @property
    def stopped(self) -> bool:
        return self._stop_event.is_set()

    def cell_center(self, overlay_x: int, overlay_y: int, grid_x: int, grid_y: int, width: int, height: int, cell_size: int) -> tuple[int, int]:
        global_x = overlay_x + (grid_x + width / 2.0) * cell_size
        global_y = overlay_y + (grid_y + height / 2.0) * cell_size
        return int(round(global_x)), int(round(global_y))

    def _check_stopped(self) -> None:
        if self.stopped:
            raise RuntimeError("Drag execution stopped.")

    def execute_drag_points(
        self,
        start: tuple[int, int],
        target: tuple[int, int],
        duration: float = 0.12,
        speed_multiplier: float = 1.0,
    ) -> None:
        self._check_stopped()
        speed_multiplier = max(0.25, float(speed_multiplier))
        pickup_hold = PICKUP_HOLD_SECONDS * speed_multiplier
        drop_hold = DROP_HOLD_SECONDS * speed_multiplier
        post_drop_pause = POST_DROP_PAUSE_SECONDS * speed_multiplier
        move_step = MOVE_STEP_SECONDS * speed_multiplier
        drag_duration = duration * speed_multiplier
        sx, sy = start
        tx, ty = target
        mid_x = int(round((sx + tx) / 2))
        mid_y = int(round((sy + ty) / 2))

        pyautogui.moveTo(sx, sy, duration=move_step)
        self._check_stopped()
        time.sleep(0.015 * speed_multiplier)

        pyautogui.mouseDown(button="left")
        try:
            time.sleep(pickup_hold)
            self._check_stopped()
            pyautogui.moveTo(mid_x, mid_y, duration=max(move_step, drag_duration * 0.45))
            self._check_stopped()
            pyautogui.moveTo(tx, ty, duration=max(move_step, drag_duration * 0.55))
            time.sleep(drop_hold)
            self._check_stopped()
        finally:
            pyautogui.mouseUp(button="left")

        time.sleep(post_drop_pause)

    def execute_drag(
        self,
        move: Move,
        overlay_x: int,
        overlay_y: int,
        cell_size: int,
        duration: float = 0.12,
        speed_multiplier: float = 1.0,
    ) -> None:
        sx, sy = self.cell_center(overlay_x, overlay_y, move.from_x, move.from_y, move.width, move.height, cell_size)
        tx, ty = self.cell_center(overlay_x, overlay_y, move.to_x, move.to_y, move.width, move.height, cell_size)
        self.execute_drag_points((sx, sy), (tx, ty), duration=duration, speed_multiplier=speed_multiplier)
