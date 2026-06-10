from __future__ import annotations

import ctypes
from ctypes import wintypes

from .model import MonitorInfo


def set_dpi_awareness() -> None:
    """Make this process use physical pixels on Windows high-DPI setups."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def list_monitors() -> list[MonitorInfo]:
    monitors: list[MonitorInfo] = []

    try:
        import win32api

        for idx, handle in enumerate(win32api.EnumDisplayMonitors(), start=1):
            monitor_handle = handle[0]
            info = win32api.GetMonitorInfo(monitor_handle)
            left, top, right, bottom = info["Monitor"]
            monitors.append(
                MonitorInfo(
                    index=idx,
                    left=int(left),
                    top=int(top),
                    width=int(right - left),
                    height=int(bottom - top),
                    name=str(info.get("Device", "")),
                )
            )
        if monitors:
            return monitors
    except Exception:
        pass

    try:
        import mss

        with mss.mss() as sct:
            for idx, mon in enumerate(sct.monitors[1:], start=1):
                monitors.append(
                    MonitorInfo(
                        index=idx,
                        left=int(mon["left"]),
                        top=int(mon["top"]),
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                    )
                )
    except Exception:
        pass

    return monitors


def make_click_through(hwnd: int, enabled: bool) -> None:
    """Toggle WS_EX_TRANSPARENT while keeping the overlay layered/topmost."""
    if not hwnd:
        return
    user32 = ctypes.windll.user32
    gwl_exstyle = -20
    ws_ex_layered = 0x00080000
    ws_ex_transparent = 0x00000020
    ws_ex_toolwindow = 0x00000080

    style = user32.GetWindowLongW(wintypes.HWND(hwnd), gwl_exstyle)
    if enabled:
        style |= ws_ex_layered | ws_ex_transparent | ws_ex_toolwindow
    else:
        style |= ws_ex_layered | ws_ex_toolwindow
        style &= ~ws_ex_transparent
    user32.SetWindowLongW(wintypes.HWND(hwnd), gwl_exstyle, style)
