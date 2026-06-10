from __future__ import annotations

import sys
import time
from typing import Optional

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .buff_tracker import default_buff_region, draw_buff_match, find_buff_icon
from .capture import CaptureError, capture_region, capture_under_overlay
from .debug import draw_detected_items, save_image
from .executor import RETRY_SPEED_MULTIPLIER, DragExecutor
from .model import ALLOWED_SHAPES, GRID_SIZE, DetectedItem, MonitorInfo, Move
from .monitor import list_monitors, make_click_through, set_dpi_awareness
from .planner import plan_compact_sort
from .vision import compute_edges, detect_objects_by_background, detect_occupancy

DEFAULT_MONITOR_INDEX = 2
DEFAULT_CELL_SIZE = 70
DEFAULT_OVERLAY_OFFSET_X = 23
DEFAULT_OVERLAY_OFFSET_Y = 170
DEFAULT_HOVER_SETTLE_MS = 180
DEFAULT_DRAG_SPEED_PERCENT = 140


class OverlayWindow(QtWidgets.QWidget):
    moved = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__(None)
        self.cell_size = DEFAULT_CELL_SIZE
        self.occupancy = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.items: list[DetectedItem] = []
        self.locked = False
        self._drag_offset: Optional[QtCore.QPoint] = None
        self.setWindowTitle("POE2Helper Overlay")
        self.setWindowFlags(
            QtCore.Qt.WindowType.FramelessWindowHint
            | QtCore.Qt.WindowType.WindowStaysOnTopHint
            | QtCore.Qt.WindowType.Tool
        )
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(self.grid_px, self.grid_px)

    @property
    def grid_px(self) -> int:
        return GRID_SIZE * self.cell_size

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        self._apply_click_through()

    def set_cell_size(self, value: int) -> None:
        self.cell_size = int(value)
        self.resize(self.grid_px, self.grid_px)
        self.update()

    def set_locked(self, locked: bool) -> None:
        self.locked = bool(locked)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, self.locked)
        self._apply_click_through()

    def _apply_click_through(self) -> None:
        try:
            make_click_through(int(self.winId()), self.locked)
        except Exception:
            pass

    def set_detection(self, occupancy: np.ndarray, items: list[DetectedItem]) -> None:
        self.occupancy = occupancy.copy()
        self.items = list(items)
        self.update()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self.locked and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if not self.locked and self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self.moved.emit()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        self._drag_offset = None
        self.moved.emit()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(self.rect(), QtGui.QColor(0, 0, 0, 24))
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                rect = QtCore.QRect(x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size)
                color = QtGui.QColor(235, 55, 55, 190) if self.occupancy[y, x] else QtGui.QColor(55, 220, 95, 170)
                painter.setPen(QtGui.QPen(color, 1))
                painter.drawRect(rect.adjusted(1, 1, -1, -1))
        for item in self.items:
            color = QtGui.QColor(255, 210, 0, 230) if item.low_confidence else QtGui.QColor(70, 145, 255, 230)
            painter.setPen(QtGui.QPen(color, 2))
            rect = QtCore.QRect(item.x * self.cell_size, item.y * self.cell_size, item.width * self.cell_size, item.height * self.cell_size)
            painter.drawRect(rect.adjusted(2, 2, -2, -2))
            painter.fillRect(rect.adjusted(3, 3, -3, -3), QtGui.QColor(color.red(), color.green(), color.blue(), 24))
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 235), 1))
            painter.drawText(rect.adjusted(6, 6, -6, -6), QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop, f"{item.id} {item.width}x{item.height}")


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("POE2Helper")
        self.overlay = OverlayWindow()
        self.overlay.moved.connect(self.update_overlay_label)
        self.monitors: list[MonitorInfo] = []
        self.items: list[DetectedItem] = []
        self.moves: list[Move] = []
        self.occupancy = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        self.overlay_x = DEFAULT_OVERLAY_OFFSET_X
        self.overlay_y = DEFAULT_OVERLAY_OFFSET_Y
        self.executor = DragExecutor()
        self.execute_timer = QtCore.QTimer(self)
        self.execute_timer.timeout.connect(self._execute_all_step)
        self.buff_timer = QtCore.QTimer(self)
        self.buff_timer.timeout.connect(self._buff_timer_step)
        self._last_hover_tooltip_contaminated = False
        self._build_ui()
        self.refresh_monitors()
        self.overlay.show()

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        monitor_row = QtWidgets.QHBoxLayout()
        self.monitor_combo = QtWidgets.QComboBox()
        self.monitor_combo.currentIndexChanged.connect(self.update_monitor_details)
        self.monitor_details = QtWidgets.QLabel("No monitor detected")
        self.move_overlay_btn = QtWidgets.QPushButton("Move overlay to selected monitor")
        self.move_overlay_btn.clicked.connect(lambda: self.move_overlay_to_monitor())
        monitor_row.addWidget(self.monitor_combo, 2)
        monitor_row.addWidget(self.move_overlay_btn, 1)
        root.addLayout(monitor_row)
        root.addWidget(self.monitor_details)

        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)
        sorter_tab = QtWidgets.QWidget()
        sorter_root = QtWidgets.QVBoxLayout(sorter_tab)
        self.tabs.addTab(sorter_tab, "Grid Sorter")

        form = QtWidgets.QFormLayout()
        self.overlay_pos = QtWidgets.QLabel("")
        self.cell_slider = self._slider(32, 96, DEFAULT_CELL_SIZE, self.on_cell_size)
        self.occ_slider = self._slider(1, 80, 18, lambda _: None)
        self.hover_settle_slider = self._slider(60, 350, DEFAULT_HOVER_SETTLE_MS, lambda _: None)
        self.drag_speed_slider = self._slider(80, 320, DEFAULT_DRAG_SPEED_PERCENT, lambda _: None)
        self.canny_low = self._spin(1, 255, 60)
        self.canny_high = self._spin(1, 255, 160)
        self.auto_canny = QtWidgets.QCheckBox("Auto-Canny")
        self.auto_canny.setChecked(True)
        self.auto_canny.toggled.connect(self._update_canny_enabled)
        self.avoid_tooltips_check = QtWidgets.QCheckBox("Move mouse away before scan")
        self.avoid_tooltips_check.setChecked(True)
        self.show_grid_check = QtWidgets.QCheckBox("Show grid overlay")
        self.show_grid_check.setChecked(True)
        self.show_grid_check.toggled.connect(self.set_overlay_visible)
        self.prefer_2x2_check = QtWidgets.QCheckBox("Prefer 2x2 item merge")
        self.prefer_2x2_check.setChecked(True)
        self.hover_shape_check = QtWidgets.QCheckBox("Use green hover footprint detection")
        self.hover_shape_check.setChecked(True)
        self.debug_check = QtWidgets.QCheckBox("Save debug images")
        self.lock_check = QtWidgets.QCheckBox("Lock overlay")
        self.lock_check.toggled.connect(self.overlay.set_locked)
        form.addRow("Overlay position", self.overlay_pos)
        form.addRow("Cell Size", self.cell_slider)
        form.addRow("Occupancy Threshold", self.occ_slider)
        form.addRow("Hover Wait ms", self.hover_settle_slider)
        form.addRow("Drag Speed/Stability", self.drag_speed_slider)
        form.addRow("Canny Low", self.canny_low)
        form.addRow("Canny High", self.canny_high)
        form.addRow("", self.auto_canny)
        form.addRow("", self.avoid_tooltips_check)
        form.addRow("", self.show_grid_check)
        form.addRow("", self.prefer_2x2_check)
        form.addRow("", self.hover_shape_check)
        form.addRow("", self.debug_check)
        form.addRow("", self.lock_check)
        sorter_root.addLayout(form)
        self._set_control_tooltips()
        self._update_canny_enabled()

        button_row = QtWidgets.QHBoxLayout()
        self.scan_btn = QtWidgets.QPushButton("Scan screenshot")
        self.plan_btn = QtWidgets.QPushButton("Plan compact sort")
        self.one_btn = QtWidgets.QPushButton("Execute one drag")
        self.all_btn = QtWidgets.QPushButton("Execute all drags")
        self.stop_btn = QtWidgets.QPushButton("Stop")
        self.stop_btn.setStyleSheet("QPushButton { background: #b00020; color: white; font-weight: bold; padding: 8px; }")
        self.scan_btn.clicked.connect(self.scan)
        self.plan_btn.clicked.connect(self.plan)
        self.one_btn.clicked.connect(self.execute_one)
        self.all_btn.clicked.connect(self.execute_all)
        self.stop_btn.clicked.connect(self.stop_execution)
        for btn in (self.scan_btn, self.plan_btn, self.one_btn, self.all_btn, self.stop_btn):
            button_row.addWidget(btn)
        sorter_root.addLayout(button_row)

        self.status = QtWidgets.QLabel("Ready")
        sorter_root.addWidget(self.status)

        tables = QtWidgets.QHBoxLayout()
        self.items_table = QtWidgets.QTableWidget(0, 5)
        self.items_table.setHorizontalHeaderLabels(["ID", "Size", "Position", "Target", "Confidence"])
        self.moves_table = QtWidgets.QTableWidget(0, 4)
        self.moves_table.setHorizontalHeaderLabels(["Item", "From", "To", "Status"])
        for table in (self.items_table, self.moves_table):
            table.horizontalHeader().setStretchLastSection(True)
            table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        tables.addWidget(self.items_table, 1)
        tables.addWidget(self.moves_table, 1)
        sorter_root.addLayout(tables)
        self._build_buff_tab()
        self.resize(980, 720)

    def _build_buff_tab(self) -> None:
        tab = QtWidgets.QWidget()
        root = QtWidgets.QVBoxLayout(tab)
        form = QtWidgets.QFormLayout()
        self.buff_status = QtWidgets.QLabel("Buff tracker stopped.")
        self.buff_region_label = QtWidgets.QLabel("")
        self.buff_key_edit = QtWidgets.QLineEdit("q")
        self.buff_key_edit.setMaxLength(1)
        self.buff_threshold_slider = self._slider(50, 95, 78, lambda _: self._update_buff_labels())
        self.buff_interval_slider = self._slider(150, 1500, 350, self._on_buff_interval_changed)
        self.buff_press_cooldown_slider = self._slider(150, 2000, 550, lambda _: None)
        self.buff_auto_press_check = QtWidgets.QCheckBox("Auto press key when buff is missing")
        self.buff_auto_press_check.setChecked(True)
        self.buff_debug_check = QtWidgets.QCheckBox("Save buff debug image")

        form.addRow("Status", self.buff_status)
        form.addRow("Tracking Zone", self.buff_region_label)
        form.addRow("Buff Key", self.buff_key_edit)
        form.addRow("Match Threshold", self.buff_threshold_slider)
        form.addRow("Scan Interval ms", self.buff_interval_slider)
        form.addRow("Key Cooldown ms", self.buff_press_cooldown_slider)
        form.addRow("", self.buff_auto_press_check)
        form.addRow("", self.buff_debug_check)
        root.addLayout(form)

        buttons = QtWidgets.QHBoxLayout()
        self.buff_scan_btn = QtWidgets.QPushButton("Scan buff once")
        self.buff_start_btn = QtWidgets.QPushButton("Start buff tracker")
        self.buff_stop_btn = QtWidgets.QPushButton("Stop buff tracker")
        self.buff_scan_btn.clicked.connect(self.scan_buff_once)
        self.buff_start_btn.clicked.connect(self.start_buff_tracker)
        self.buff_stop_btn.clicked.connect(self.stop_buff_tracker)
        buttons.addWidget(self.buff_scan_btn)
        buttons.addWidget(self.buff_start_btn)
        buttons.addWidget(self.buff_stop_btn)
        root.addLayout(buttons)
        root.addStretch(1)
        self.tabs.addTab(tab, "Buff Tracker")
        self._last_buff_key_press = 0.0
        self._update_buff_labels()

    def _slider(self, low: int, high: int, value: int, slot) -> QtWidgets.QSlider:
        slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)
        slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        slider.valueChanged.connect(slot)
        return slider

    def _spin(self, low: int, high: int, value: int) -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(low, high)
        spin.setValue(value)
        return spin

    def _set_control_tooltips(self) -> None:
        self.occ_slider.setToolTip("Controls red/green cell occupancy. Raise it if empty cells are marked red; lower it if real items are missed.")
        self.auto_canny.setToolTip("Recommended: enabled. Automatically chooses edge thresholds for object shape detection.")
        canny_text = "Only used when Auto-Canny is disabled. Lower values find more edges; higher values ignore weak edges."
        self.canny_low.setToolTip(canny_text)
        self.canny_high.setToolTip(canny_text)
        self.avoid_tooltips_check.setToolTip("Moves the mouse outside the overlay before scanning so hover tooltips disappear.")
        self.show_grid_check.setToolTip("Shows or completely hides the overlay window. Scanning still uses the last overlay position.")
        self.prefer_2x2_check.setToolTip("Merges exact 2x2 occupied blocks more aggressively when item artwork continues across the internal slot seams.")
        self.hover_shape_check.setToolTip("Recommended. Detects the green POE2 hover footprint to determine the real item size.")
        self.hover_settle_slider.setToolTip("Wait time after moving the cursor onto a cell before capturing the hover highlight. Increase if item footprints are incomplete.")
        self.drag_speed_slider.setToolTip("Drag timing multiplier. Higher is slower and more stable; lower is faster.")

    def _update_canny_enabled(self) -> None:
        manual = not self.auto_canny.isChecked()
        self.canny_low.setEnabled(manual)
        self.canny_high.setEnabled(manual)

    def _buff_threshold(self) -> float:
        return self.buff_threshold_slider.value() / 100.0

    def _update_buff_labels(self) -> None:
        mon = self.selected_monitor()
        if mon is None:
            self.buff_region_label.setText("No monitor selected")
            return
        left, top, width, height = default_buff_region(mon)
        self.buff_region_label.setText(f"x={left}, y={top}, w={width}, h={height}, threshold={self._buff_threshold():.2f}")

    def _on_buff_interval_changed(self, _: int) -> None:
        if self.buff_timer.isActive():
            self.buff_timer.setInterval(self.buff_interval_slider.value())

    def scan_buff_once(self) -> bool:
        mon = self.selected_monitor()
        if mon is None:
            self.buff_status.setText("No monitor selected.")
            return False
        try:
            result = find_buff_icon(mon, self._buff_threshold())
            if self.buff_debug_check.isChecked():
                save_image("buff_zone.png", draw_buff_match(result))
            state = "active" if result.found else "missing"
            self.buff_status.setText(f"Buff {state}. Match score {result.score:.2f}.")
            return result.found
        except Exception as exc:
            self.buff_status.setText(f"Buff scan failed: {exc}")
            return False

    def start_buff_tracker(self) -> None:
        if self.selected_monitor() is None:
            self.buff_status.setText("No monitor selected.")
            return
        self._last_buff_key_press = 0.0
        self.buff_timer.start(self.buff_interval_slider.value())
        self.buff_status.setText("Buff tracker running.")
        self._buff_timer_step()

    def stop_buff_tracker(self) -> None:
        self.buff_timer.stop()
        self.buff_status.setText("Buff tracker stopped.")

    def _buff_timer_step(self) -> None:
        found = self.scan_buff_once()
        if found or not self.buff_auto_press_check.isChecked():
            return
        now = time.monotonic()
        cooldown = self.buff_press_cooldown_slider.value() / 1000.0
        if now - self._last_buff_key_press < cooldown:
            return
        key = self.buff_key_edit.text().strip().lower() or "q"
        try:
            import pyautogui

            pyautogui.press(key)
            self._last_buff_key_press = now
            self.buff_status.setText(f"Buff missing. Pressed {key.upper()}.")
        except Exception as exc:
            self.buff_status.setText(f"Buff key press failed: {exc}")

    def refresh_monitors(self) -> None:
        self.monitors = list_monitors()
        self.monitor_combo.clear()
        for mon in self.monitors:
            self.monitor_combo.addItem(mon.label(), mon.index)
        if not self.monitors:
            self.status.setText("No monitor detected.")
        else:
            default_row = next((i for i, mon in enumerate(self.monitors) if mon.index == DEFAULT_MONITOR_INDEX), 0)
            self.monitor_combo.setCurrentIndex(default_row)
            self.move_overlay_to_monitor(DEFAULT_OVERLAY_OFFSET_X, DEFAULT_OVERLAY_OFFSET_Y)
        self.update_monitor_details()
        if hasattr(self, "buff_region_label"):
            self._update_buff_labels()

    def selected_monitor(self) -> Optional[MonitorInfo]:
        idx = self.monitor_combo.currentIndex()
        if idx < 0 or idx >= len(self.monitors):
            return None
        return self.monitors[idx]

    def update_monitor_details(self) -> None:
        mon = self.selected_monitor()
        self.monitor_details.setText(mon.label() if mon else "No monitor detected")
        self.update_overlay_label()
        if hasattr(self, "buff_region_label"):
            self._update_buff_labels()

    def update_overlay_label(self) -> None:
        self._remember_overlay_geometry()
        visible = "visible" if self.overlay.isVisible() else "hidden"
        self.overlay_pos.setText(f"x={self.overlay_x}, y={self.overlay_y}, size={self.overlay.grid_px}x{self.overlay.grid_px}, {visible}")

    def _remember_overlay_geometry(self) -> None:
        if self.overlay.isVisible():
            self.overlay_x = self.overlay.x()
            self.overlay_y = self.overlay.y()

    def set_overlay_visible(self, visible: bool) -> None:
        if visible:
            self.overlay.move(self.overlay_x, self.overlay_y)
            self.overlay.show()
        else:
            self._remember_overlay_geometry()
            self.overlay.hide()
        self.update_overlay_label()

    def move_overlay_to_monitor(self, offset_x: int = 80, offset_y: int = 80) -> None:
        mon = self.selected_monitor()
        if not mon:
            self.status.setText("Cannot move overlay: no monitor selected.")
            return
        self.overlay_x = mon.left + offset_x
        self.overlay_y = mon.top + offset_y
        self.overlay.move(self.overlay_x, self.overlay_y)
        if self.show_grid_check.isChecked():
            self.overlay.show()
        self.update_overlay_label()

    def on_cell_size(self, value: int) -> None:
        self.overlay.set_cell_size(value)
        self.update_overlay_label()

    def _mouse_away_point(self) -> tuple[int, int]:
        mon = self.selected_monitor()
        if mon is None:
            return self.overlay_x + self.overlay.grid_px + 40, self.overlay_y + 40

        overlay_left = self.overlay_x
        overlay_top = self.overlay_y
        overlay_right = overlay_left + self.overlay.grid_px
        overlay_bottom = overlay_top + self.overlay.grid_px

        safe_margin = 24
        gap = 48
        y = max(mon.top + safe_margin, min(mon.bottom - safe_margin, overlay_top + self.overlay.grid_px // 2))

        if overlay_right + gap < mon.right - safe_margin:
            return overlay_right + gap, y
        if overlay_left - gap > mon.left + safe_margin:
            return overlay_left - gap, y
        if overlay_bottom + gap < mon.bottom - safe_margin:
            x = max(mon.left + safe_margin, min(mon.right - safe_margin, overlay_left + self.overlay.grid_px // 2))
            return x, overlay_bottom + gap

        return mon.left + safe_margin, mon.top + safe_margin

    def _capture(self, restore_mouse: bool = True) -> np.ndarray:
        old_mouse_pos = None
        was_visible = self.overlay.isVisible()
        try:
            self._remember_overlay_geometry()
            if self.avoid_tooltips_check.isChecked():
                import pyautogui

                old_mouse_pos = pyautogui.position()
                safe_x, safe_y = self._mouse_away_point()
                pyautogui.moveTo(safe_x, safe_y, duration=0.01)
                time.sleep(0.16)

            return capture_under_overlay(
                self.overlay_x,
                self.overlay_y,
                self.overlay.grid_px,
                self.overlay.grid_px,
                hide_overlay=self.overlay.hide,
                show_overlay=self.overlay.show if was_visible else None,
                settle_ms=90,
            )
        finally:
            if restore_mouse and old_mouse_pos is not None:
                try:
                    import pyautogui

                    pyautogui.moveTo(old_mouse_pos.x, old_mouse_pos.y, duration=0.01)
                except Exception:
                    pass

    def _capture_current_grid_no_mouse_move(self) -> np.ndarray:
        return capture_region(self.overlay_x, self.overlay_y, self.overlay.grid_px, self.overlay.grid_px)

    def _cell_center_global(self, x: int, y: int) -> tuple[int, int]:
        return (
            int(round(self.overlay_x + (x + 0.5) * self.overlay.cell_size)),
            int(round(self.overlay_y + (y + 0.5) * self.overlay.cell_size)),
        )

    def _cell_change_scores(self, base_image: np.ndarray, hover_image: np.ndarray) -> np.ndarray:
        scores = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
        cs = self.overlay.cell_size
        inset = max(5, cs // 12)
        patch = max(10, cs // 5)
        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                cell_x = x * cs
                cell_y = y * cs
                patch_rects = [
                    (cell_x + inset, cell_y + inset, cell_x + inset + patch, cell_y + inset + patch),
                    (cell_x + cs - inset - patch, cell_y + inset, cell_x + cs - inset, cell_y + inset + patch),
                    (cell_x + inset, cell_y + cs - inset - patch, cell_x + inset + patch, cell_y + cs - inset),
                    (cell_x + cs - inset - patch, cell_y + cs - inset - patch, cell_x + cs - inset, cell_y + cs - inset),
                    (cell_x + cs // 2 - patch // 2, cell_y + inset, cell_x + cs // 2 + patch // 2, cell_y + inset + patch),
                    (cell_x + cs // 2 - patch // 2, cell_y + cs - inset - patch, cell_x + cs // 2 + patch // 2, cell_y + cs - inset),
                ]
                patch_scores: list[float] = []
                for x1, y1, x2, y2 in patch_rects:
                    if x2 <= x1 or y2 <= y1:
                        continue
                    base_patch = base_image[y1:y2, x1:x2].astype(np.int16)
                    hover_patch = hover_image[y1:y2, x1:x2].astype(np.int16)
                    if base_patch.size == 0 or hover_patch.size == 0:
                        continue
                    patch_scores.append(float(np.mean(np.abs(hover_patch - base_patch))))
                if patch_scores:
                    scores[y, x] = float(np.percentile(patch_scores, 75))
        return scores

    def _green_hover_scores(self, base_image: np.ndarray, hover_image: np.ndarray) -> np.ndarray:
        import cv2

        def to_hsv(image: np.ndarray) -> np.ndarray:
            if image.ndim == 2:
                bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            elif image.shape[2] == 4:
                bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            else:
                bgr = image[:, :, :3]
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        base_hsv = to_hsv(base_image)
        hover_hsv = to_hsv(hover_image)
        scores = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
        cs = self.overlay.cell_size
        inset = max(4, cs // 14)
        patch = max(12, cs // 4)

        def green_ratio(hsv: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
            roi = hsv[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0
            hue = roi[:, :, 0]
            sat = roi[:, :, 1]
            val = roi[:, :, 2]
            # POE2 hover footprint is a dark saturated green. Tooltips are mostly black/gold/blue text,
            # and normal item art is filtered out by comparing hover against the base frame.
            mask = (hue >= 38) & (hue <= 86) & (sat >= 35) & (val >= 18) & (val <= 145)
            return float(np.count_nonzero(mask)) / float(mask.size)

        for y in range(GRID_SIZE):
            for x in range(GRID_SIZE):
                cell_x = x * cs
                cell_y = y * cs
                patch_rects = [
                    (cell_x + inset, cell_y + inset, cell_x + inset + patch, cell_y + inset + patch),
                    (cell_x + cs - inset - patch, cell_y + inset, cell_x + cs - inset, cell_y + inset + patch),
                    (cell_x + inset, cell_y + cs - inset - patch, cell_x + inset + patch, cell_y + cs - inset),
                    (cell_x + cs - inset - patch, cell_y + cs - inset - patch, cell_x + cs - inset, cell_y + cs - inset),
                    (cell_x + cs // 2 - patch // 2, cell_y + inset, cell_x + cs // 2 + patch // 2, cell_y + inset + patch),
                    (cell_x + cs // 2 - patch // 2, cell_y + cs - inset - patch, cell_x + cs // 2 + patch // 2, cell_y + cs - inset),
                ]
                patch_scores: list[float] = []
                for x1, y1, x2, y2 in patch_rects:
                    if x2 <= x1 or y2 <= y1:
                        continue
                    hover_green = green_ratio(hover_hsv, x1, y1, x2, y2)
                    base_green = green_ratio(base_hsv, x1, y1, x2, y2)
                    patch_scores.append(max(0.0, hover_green - base_green * 0.75))
                if patch_scores:
                    scores[y, x] = float(np.percentile(patch_scores, 75))
        return scores

    def _component_from_highlight(self, highlighted: np.ndarray, seed_x: int, seed_y: int) -> set[tuple[int, int]]:
        if not highlighted[seed_y, seed_x]:
            return {(seed_x, seed_y)}
        seen = {(seed_x, seed_y)}
        stack = [(seed_x, seed_y)]
        while stack:
            x, y = stack.pop()
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and highlighted[ny, nx] and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    stack.append((nx, ny))
        return seen

    def _hover_tooltip_suspected(self, highlighted: np.ndarray, comp: set[tuple[int, int]]) -> bool:
        changed_cells = int(np.count_nonzero(highlighted))
        comp_cells = len(comp)
        if changed_cells <= 0:
            return False
        # A real POE2 item footprint is local and maxes out at 2x4 in this tool.
        # Tooltips affect a broad rectangle of unrelated cells, often far away from the hovered item.
        return changed_cells > 14 or comp_cells > 9 or changed_cells >= comp_cells + 8

    def _fallback_item_for_cell(
        self,
        fallback_items: list[DetectedItem],
        assigned: np.ndarray,
        cell_x: int,
        cell_y: int,
    ) -> Optional[DetectedItem]:
        for item in fallback_items:
            if not (item.x <= cell_x < item.x + item.width and item.y <= cell_y < item.y + item.height):
                continue
            if assigned[item.y : item.y + item.height, item.x : item.x + item.width].any():
                continue
            return item
        return None

    def _merge_with_existing_hover_item(
        self,
        items: list[DetectedItem],
        assigned: np.ndarray,
        item_x: int,
        item_y: int,
        width: int,
        height: int,
        confidence: float,
    ) -> bool:
        rect_cells = {
            (x, y)
            for y in range(item_y, item_y + height)
            for x in range(item_x, item_x + width)
        }
        for idx, existing in enumerate(items):
            existing_cells = {
                (x, y)
                for y in range(existing.y, existing.y + existing.height)
                for x in range(existing.x, existing.x + existing.width)
            }
            if not rect_cells.intersection(existing_cells):
                continue
            min_x = min(item_x, existing.x)
            min_y = min(item_y, existing.y)
            max_x = max(item_x + width, existing.x + existing.width)
            max_y = max(item_y + height, existing.y + existing.height)
            merged_w = max_x - min_x
            merged_h = max_y - min_y
            if (merged_w, merged_h) not in ALLOWED_SHAPES:
                return False
            merged_cells = {
                (x, y)
                for y in range(min_y, min_y + merged_h)
                for x in range(min_x, min_x + merged_w)
            }
            other_assigned = assigned.copy()
            other_assigned[existing.y : existing.y + existing.height, existing.x : existing.x + existing.width] = False
            if any(other_assigned[y, x] for x, y in merged_cells):
                return False
            items[idx] = DetectedItem(
                existing.id,
                min_x,
                min_y,
                merged_w,
                merged_h,
                max(existing.confidence, confidence),
                existing.target_x,
                existing.target_y,
            )
            assigned[min_y : min_y + merged_h, min_x : min_x + merged_w] = True
            self.occupancy[min_y : min_y + merged_h, min_x : min_x + merged_w] = True
            return True
        return False

    def _hover_rect_is_reliable(
        self,
        scores: np.ndarray,
        x: int,
        y: int,
        width: int,
        height: int,
        seed_score: float,
        threshold: float,
    ) -> bool:
        rect_scores = [float(scores[ry, rx]) for ry in range(y, y + height) for rx in range(x, x + width)]
        min_score = min(rect_scores)
        max_score = max(rect_scores)
        avg_score = float(np.mean(rect_scores))
        median_score = float(np.median(rect_scores))
        if width == 2 and height == 1:
            required = max(7.5, seed_score * 0.72, threshold * 1.10)
            return min_score >= required and min_score / max(max_score, 0.01) >= 0.72
        if width == 1 and height > 1:
            required = max(6.5, seed_score * 0.55, threshold * 0.90)
            return min_score >= required and min_score / max(max_score, 0.01) >= 0.55
        if width == 2 and height >= 2:
            changed_count = sum(1 for score in rect_scores if score >= threshold * 0.55)
            coverage = changed_count / float(width * height)
            required_coverage = 0.58 if height == 3 else 0.75 if height == 4 else 0.55
            return coverage >= required_coverage and median_score >= threshold * 0.45 and avg_score >= threshold * 0.65
        if width * height > 1:
            return min_score >= threshold * 0.65
        return True

    def _hover_shape_for_cell(self, base_image: np.ndarray, occupancy: np.ndarray, cell_x: int, cell_y: int) -> tuple[int, int, int, int, float]:
        import pyautogui

        self._last_hover_tooltip_contaminated = False
        gx, gy = self._cell_center_global(cell_x, cell_y)
        pyautogui.moveTo(gx, gy, duration=0.01)
        time.sleep(self.hover_settle_slider.value() / 1000.0)
        QtWidgets.QApplication.processEvents()
        hover_image = self._capture_current_grid_no_mouse_move()
        scores = self._green_hover_scores(base_image, hover_image)
        occupied_scores = scores[occupancy]
        seed_score = float(scores[cell_y, cell_x])
        if occupied_scores.size:
            threshold = max(0.075, min(0.22, max(seed_score * 0.45, float(np.percentile(occupied_scores, 80)) * 0.45)))
        else:
            threshold = max(0.075, seed_score * 0.45)

        highlighted = scores >= threshold
        highlighted[cell_y, cell_x] = True
        comp = self._component_from_highlight(highlighted, cell_x, cell_y)
        self._last_hover_tooltip_contaminated = False
        min_x = min(x for x, _ in comp)
        max_x = max(x for x, _ in comp)
        min_y = min(y for _, y in comp)
        max_y = max(y for _, y in comp)
        width = max_x - min_x + 1
        height = max_y - min_y + 1

        if (
            not self._last_hover_tooltip_contaminated
            and
            (width, height) in ALLOWED_SHAPES
            and (
                all((x, y) in comp for y in range(min_y, max_y + 1) for x in range(min_x, max_x + 1))
                or (width == 2 and height >= 2 and len(comp) / float(width * height) >= 0.50)
            )
        ):
            confidence = min(0.98, max(0.66, float(np.mean(scores[min_y : min_y + height, min_x : min_x + width])) * 2.2))
            return min_x, min_y, width, height, confidence

        best = (cell_x, cell_y, 1, 1, 0.54)
        best_value = -1.0
        for shape_w, shape_h in sorted(ALLOWED_SHAPES, key=lambda shape: shape[0] * shape[1], reverse=True):
            for y in range(cell_y - shape_h + 1, cell_y + 1):
                for x in range(cell_x - shape_w + 1, cell_x + 1):
                    if x < 0 or y < 0 or x + shape_w > GRID_SIZE or y + shape_h > GRID_SIZE:
                        continue
                    rect_cells = [(rx, ry) for ry in range(y, y + shape_h) for rx in range(x, x + shape_w)]
                    rect_scores = [scores[ry, rx] for rx, ry in rect_cells]
                    highlighted_count = sum(1 for score in rect_scores if float(score) >= threshold * 0.70)
                    required_cells = shape_w * shape_h if shape_w * shape_h <= 2 else max(2, int(np.ceil(shape_w * shape_h * 0.72)))
                    if highlighted_count < required_cells:
                        continue
                    avg_score = float(np.mean(rect_scores))
                    min_score = float(np.min(rect_scores))
                    if shape_w * shape_h > 1 and avg_score < threshold * 0.70:
                        continue
                    if shape_w * shape_h <= 2 and min_score < threshold * 0.55:
                        continue
                    coverage = highlighted_count / float(shape_w * shape_h)
                    value = coverage * 2.0 + avg_score * 3.0 + shape_w * shape_h * 0.12
                    if value > best_value:
                        best_value = value
                        best = (x, y, shape_w, shape_h, min(0.96, max(0.60, avg_score * 2.4)))
        return best

    def _detect_objects_by_hover(
        self,
        base_image: np.ndarray,
        occupancy: np.ndarray,
        fallback_items: list[DetectedItem],
    ) -> list[DetectedItem]:
        import pyautogui

        was_visible = self.overlay.isVisible()
        old_mouse_pos = pyautogui.position()
        self._remember_overlay_geometry()
        self.overlay.hide()
        QtWidgets.QApplication.processEvents()
        items: list[DetectedItem] = []
        assigned = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        try:
            for y in range(GRID_SIZE):
                for x in range(GRID_SIZE):
                    if not (occupancy[y, x] or self.occupancy[y, x]) or assigned[y, x]:
                        continue
                    item_x, item_y, width, height, confidence = self._hover_shape_for_cell(base_image, occupancy, x, y)
                    if self._last_hover_tooltip_contaminated:
                        fallback_item = self._fallback_item_for_cell(fallback_items, assigned, x, y)
                        if fallback_item is not None:
                            item_x = fallback_item.x
                            item_y = fallback_item.y
                            width = fallback_item.width
                            height = fallback_item.height
                            confidence = min(0.60, fallback_item.confidence)
                    if assigned[item_y : item_y + height, item_x : item_x + width].any():
                        if self._merge_with_existing_hover_item(items, assigned, item_x, item_y, width, height, confidence):
                            continue
                        if assigned[y, x]:
                            continue
                        item_x, item_y, width, height, confidence = x, y, 1, 1, 0.50
                    item_id = len(items) + 1
                    items.append(DetectedItem(item_id, item_x, item_y, width, height, confidence))
                    assigned[item_y : item_y + height, item_x : item_x + width] = True
                    self.occupancy[item_y : item_y + height, item_x : item_x + width] = True
            safe_x, safe_y = self._mouse_away_point()
            pyautogui.moveTo(safe_x, safe_y, duration=0.01)
        finally:
            if was_visible:
                self.overlay.show()
            try:
                pyautogui.moveTo(old_mouse_pos.x, old_mouse_pos.y, duration=0.01)
            except Exception:
                pass
        return items

    def scan(self) -> None:
        try:
            image = self._capture()
            threshold = float(self.occ_slider.value())
            self.occupancy = detect_occupancy(image, self.overlay.cell_size, threshold)
            if self.hover_shape_check.isChecked():
                self.status.setText("Green hover footprint scan running...")
                QtWidgets.QApplication.processEvents()
                fallback_items = detect_objects_by_background(
                    image,
                    self.occupancy,
                    self.overlay.cell_size,
                    self.prefer_2x2_check.isChecked(),
                )
                self.items = self._detect_objects_by_hover(image, self.occupancy, fallback_items)
            else:
                self.status.setText("Item background scan running...")
                QtWidgets.QApplication.processEvents()
                self.items = detect_objects_by_background(
                    image,
                    self.occupancy,
                    self.overlay.cell_size,
                    self.prefer_2x2_check.isChecked(),
                )
            self.moves = []
            self.overlay.set_detection(self.occupancy, self.items)
            if self.debug_check.isChecked():
                edges = compute_edges(image, self.canny_low.value(), self.canny_high.value(), self.auto_canny.isChecked())
                save_image("grid_capture.png", image)
                save_image("edges.png", edges)
                save_image("detected_items.png", draw_detected_items(image, self.items, self.overlay.cell_size))
            self.populate_tables()
            self.status.setText(f"Scan complete: {len(self.items)} objects detected." if self.items else "Scan complete: no objects detected.")
        except CaptureError as exc:
            self.status.setText(str(exc))
        except Exception as exc:
            self.status.setText(f"Scan failed: {exc}")

    def plan(self) -> None:
        if not self.items:
            self.status.setText("No objects available. Run Scan screenshot first.")
            return
        self.items, self.moves = plan_compact_sort(self.items)
        self.overlay.set_detection(self.occupancy, self.items)
        self.populate_tables()
        self.status.setText(f"Planned {len(self.moves)} moves.")

    def populate_tables(self) -> None:
        self.items_table.setRowCount(len(self.items))
        for row, item in enumerate(self.items):
            target = "-" if item.target_x is None or item.target_y is None else f"{item.target_x},{item.target_y}"
            values = [str(item.id), f"{item.width}x{item.height}", f"{item.x},{item.y}", target, f"{item.confidence:.2f}"]
            for col, value in enumerate(values):
                self.items_table.setItem(row, col, QtWidgets.QTableWidgetItem(value))
        self.moves_table.setRowCount(len(self.moves))
        for row, move in enumerate(self.moves):
            values = [str(move.item_id), f"{move.from_x},{move.from_y}", f"{move.to_x},{move.to_y}", move.status]
            for col, value in enumerate(values):
                self.moves_table.setItem(row, col, QtWidgets.QTableWidgetItem(value))

    def _next_executable_move(self) -> Optional[Move]:
        return next((move for move in self.moves if move.status == "pending"), None)

    def _rebuild_occupancy_from_items(self) -> None:
        occupancy = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
        for item in self.items:
            occupancy[item.y : item.y + item.height, item.x : item.x + item.width] = True
        self.occupancy = occupancy
        self.overlay.set_detection(self.occupancy, self.items)

    def _apply_completed_move(self, move: Move) -> None:
        for item in self.items:
            if item.id == move.item_id:
                item.x = move.to_x
                item.y = move.to_y
                break
        for pending_move in self.moves:
            if pending_move.status == "pending" and pending_move.item_id == move.item_id:
                pending_move.from_x = move.to_x
                pending_move.from_y = move.to_y
        self._rebuild_occupancy_from_items()

    def _live_occupancy(self) -> np.ndarray:
        image = self._capture(restore_mouse=False)
        return detect_occupancy(image, self.overlay.cell_size, float(self.occ_slider.value()))

    def _find_pickup_point(self, image: np.ndarray, move: Move) -> tuple[tuple[int, int], tuple[int, int]]:
        cs = self.overlay.cell_size
        x1 = move.from_x * cs
        y1 = move.from_y * cs
        x2 = (move.from_x + move.width) * cs
        y2 = (move.from_y + move.height) * cs
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            center = self.executor.cell_center(self.overlay_x, self.overlay_y, move.from_x, move.from_y, move.width, move.height, cs)
            return center, (int(round(move.width * cs / 2.0)), int(round(move.height * cs / 2.0)))

        h, w = crop.shape[:2]
        margin = max(6, cs // 10)
        best_score = -1.0
        best_xy = (w // 2, h // 2)
        step = max(4, cs // 12)
        patch = max(8, cs // 7)

        for py in range(margin, max(margin + 1, h - margin), step):
            for px in range(margin, max(margin + 1, w - margin), step):
                rx1 = max(0, px - patch // 2)
                ry1 = max(0, py - patch // 2)
                rx2 = min(w, px + patch // 2)
                ry2 = min(h, py + patch // 2)
                roi = crop[ry1:ry2, rx1:rx2].astype(np.float32)
                if roi.size == 0:
                    continue
                channel_range = float(np.mean(np.max(roi, axis=2) - np.min(roi, axis=2)))
                brightness = float(np.mean(roi))
                texture = float(np.std(roi))
                score = channel_range * 1.8 + texture * 1.2 + brightness * 0.25
                if score > best_score:
                    best_score = score
                    best_xy = (px, py)

        return (self.overlay_x + x1 + best_xy[0], self.overlay_y + y1 + best_xy[1]), best_xy

    def _known_item_at(self, x: int, y: int, width: int, height: int, exclude_item_id: int) -> bool:
        for item in self.items:
            if item.id == exclude_item_id:
                continue
            if x < item.x + item.width and x + width > item.x and y < item.y + item.height and y + height > item.y:
                return True
        return False

    def _target_free_by_known_items(self, move: Move) -> bool:
        return not self._known_item_at(move.to_x, move.to_y, move.width, move.height, move.item_id)

    def _relocate_move_source(self, move: Move, actual_occupancy: np.ndarray) -> bool:
        candidates: list[tuple[int, int, int]] = []
        source_threshold = self._source_ratio_threshold(move)
        for y in range(GRID_SIZE - move.height + 1):
            for x in range(GRID_SIZE - move.width + 1):
                if self._known_item_at(x, y, move.width, move.height, move.item_id):
                    continue
                region = actual_occupancy[y : y + move.height, x : x + move.width]
                if region.shape != (move.height, move.width) or float(region.mean()) < source_threshold:
                    continue
                distance = abs(x - move.from_x) + abs(y - move.from_y)
                candidates.append((distance, x, y))

        if not candidates:
            return False

        _, new_x, new_y = min(candidates)
        move.from_x = new_x
        move.from_y = new_y
        for item in self.items:
            if item.id == move.item_id:
                item.x = new_x
                item.y = new_y
                break
        return True

    def _source_ratio_threshold(self, move: Move) -> float:
        if move.width == 1 and move.height == 1:
            return 0.20
        if move.width * move.height == 2:
            return 0.30
        if move.width == 1 and move.height >= 3:
            return 0.35
        if move.width * move.height >= 6:
            return 0.45
        if move.width * move.height >= 4:
            return 0.50
        return 0.55

    def _validate_move_before_drag(self, move: Move) -> tuple[bool, str]:
        actual_occupancy = self._live_occupancy()
        self.occupancy = actual_occupancy
        self.overlay.set_detection(self.occupancy, self.items)

        source = actual_occupancy[move.from_y : move.from_y + move.height, move.from_x : move.from_x + move.width]
        source_threshold = self._source_ratio_threshold(move)
        if source.shape != (move.height, move.width) or float(source.mean()) < source_threshold:
            old_x, old_y = move.from_x, move.from_y
            if not self._relocate_move_source(move, actual_occupancy):
                return False, f"source for item {move.item_id} is not occupied as expected at {old_x},{old_y}"
            self.populate_tables()
            source = actual_occupancy[move.from_y : move.from_y + move.height, move.from_x : move.from_x + move.width]
            if source.shape != (move.height, move.width) or float(source.mean()) < source_threshold:
                return False, f"relocated source for item {move.item_id} is not reliable at {move.from_x},{move.from_y}"

        return True, ""

    def _execute_drag_with_pickup(self, move: Move, speed_multiplier: float = 1.0) -> None:
        cs = self.overlay.cell_size
        start = self.executor.cell_center(self.overlay_x, self.overlay_y, move.from_x, move.from_y, move.width, move.height, cs)
        target = self.executor.cell_center(self.overlay_x, self.overlay_y, move.to_x, move.to_y, move.width, move.height, cs)
        ui_multiplier = self.drag_speed_slider.value() / 100.0
        self.executor.execute_drag_points(start, target, speed_multiplier=speed_multiplier * ui_multiplier)

    def _arrival_ratio_threshold(self, move: Move) -> float:
        if move.width == 1 and move.height == 1:
            return 0.20
        if move.width * move.height == 2:
            return 0.32
        if move.width == 1 and move.height >= 3:
            return 0.45
        if move.width * move.height >= 6:
            return 0.58
        if move.width * move.height >= 4:
            return 0.65
        return 0.75

    def _verify_drag_result(self, move: Move) -> tuple[bool, str]:
        actual_occupancy = self._live_occupancy()

        target = actual_occupancy[move.to_y : move.to_y + move.height, move.to_x : move.to_x + move.width]
        arrival_ratio = float(target.mean()) if target.size else 0.0
        if target.shape != (move.height, move.width) or arrival_ratio < self._arrival_ratio_threshold(move):
            source_check = actual_occupancy[move.from_y : move.from_y + move.height, move.from_x : move.from_x + move.width]
            source_ratio = float(source_check.mean()) if source_check.size else 0.0
            if move.width * move.height <= 2 and source_ratio < self._source_ratio_threshold(move) * 0.5:
                return True, ""
            self.occupancy = actual_occupancy
            self.overlay.set_detection(self.occupancy, self.items)
            return False, f"item {move.item_id} did not arrive at target {move.to_x},{move.to_y} (arrival ratio {arrival_ratio:.2f})"

        source = actual_occupancy[move.from_y : move.from_y + move.height, move.from_x : move.from_x + move.width].copy()
        for y in range(move.to_y, move.to_y + move.height):
            for x in range(move.to_x, move.to_x + move.width):
                sy = y - move.from_y
                sx = x - move.from_x
                if 0 <= sy < source.shape[0] and 0 <= sx < source.shape[1]:
                    source[sy, sx] = False
        if source.size and float(source.mean()) > 0.20:
            self.occupancy = actual_occupancy
            self.overlay.set_detection(self.occupancy, self.items)
            return False, f"source cells for item {move.item_id} still look occupied"

        return True, ""

    def execute_one(self) -> None:
        if not self.moves:
            self.status.setText("No pending move. Run Plan compact sort first.")
            return
        pending = [m for m in self.moves if m.status == "pending"]
        if not pending:
            self.status.setText("No pending move left.")
            return
        move = self._next_executable_move()
        if move is None:
            self.status.setText("No pending move left.")
            return
        try:
            self.executor.reset()
            live_ok, live_reason = self._validate_move_before_drag(move)
            if not live_ok:
                move.status = "blocked"
                self.populate_tables()
                self.status.setText(f"Move blocked before drag: {live_reason}. Re-scan and plan again.")
                return
            self._remember_overlay_geometry()
            was_visible = self.overlay.isVisible()
            self.overlay.hide()
            QtWidgets.QApplication.processEvents()
            self.status.setText(f"Dragging item {move.item_id}: {move.from_x},{move.from_y} -> {move.to_x},{move.to_y}")
            QtWidgets.QApplication.processEvents()
            self._execute_drag_with_pickup(move)
            if was_visible:
                self.overlay.show()
            verified, reason = self._verify_drag_result(move)
            if not verified:
                retry_ok, retry_reason = self._validate_move_before_drag(move)
                if retry_ok:
                    self.status.setText(f"Fast drag missed item {move.item_id}; retrying slower...")
                    QtWidgets.QApplication.processEvents()
                    self._remember_overlay_geometry()
                    was_visible = self.overlay.isVisible()
                    self.overlay.hide()
                    QtWidgets.QApplication.processEvents()
                    self._execute_drag_with_pickup(move, speed_multiplier=RETRY_SPEED_MULTIPLIER)
                    if was_visible:
                        self.overlay.show()
                    verified, reason = self._verify_drag_result(move)
                else:
                    reason = retry_reason
                if not verified:
                    move.status = "failed"
                    self.populate_tables()
                    self.status.setText(f"Drag verification failed after retry: {reason}. Execution stopped.")
                    return
            move.status = "done"
            self._apply_completed_move(move)
            self.populate_tables()
            remaining = sum(1 for planned_move in self.moves if planned_move.status == "pending")
            self.status.setText(f"Move complete for item {move.item_id}. {remaining} moves remaining.")
        except Exception as exc:
            if self.show_grid_check.isChecked():
                self.overlay.show()
            move.status = "failed"
            self.populate_tables()
            self.status.setText(f"Drag aborted or failed: {exc}")

    def execute_all(self) -> None:
        if not self.moves:
            self.status.setText("No moves to execute.")
            return
        self.executor.reset()
        self.execute_timer.start(60)
        self.status.setText("Executing all drags...")

    def _execute_all_step(self) -> None:
        if self.executor.stopped:
            self.execute_timer.stop()
            self.status.setText("Execution stopped.")
            return
        pending = [m for m in self.moves if m.status == "pending"]
        if not pending:
            self.execute_timer.stop()
            self.status.setText("Execution finished: all planned drags were verified.")
            return
        self.execute_one()
        if any(m.status in {"blocked", "failed"} for m in self.moves):
            self.execute_timer.stop()

    def stop_execution(self) -> None:
        self.executor.stop()
        self.execute_timer.stop()
        self.status.setText("Stop requested.")


def main() -> int:
    set_dpi_awareness()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("POE2Helper")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
