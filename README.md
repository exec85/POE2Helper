# POE2Helper

POE2Helper is a Windows desktop grid automation helper. It shows a movable 12x12 always-on-top overlay, scans the screen region underneath it, detects occupied grid cells and item rectangles, plans a compact layout, and can execute drag-and-drop moves with global Windows coordinates.

## Requirements

- Windows 10 or Windows 11
- Python 3.11 or 3.12. `start.bat` prefers `py -3.12`, then `py -3.11`, then a compatible `python`.
- A normal desktop session. Screenshot and drag automation generally do not work reliably in locked or elevated windows unless the app is started with matching privileges.

## Windows Setup

Open this folder in Explorer and run:

```bat
start.bat
```

`start.bat` creates `.venv`, upgrades pip tooling, installs `requirements.txt`, and starts the app. If Python 3.11 or 3.12 is missing, it downloads Python 3.12.10 from python.org and installs it for the current Windows user before creating the virtual environment.

For later starts, run:

```bat
run.bat
```

For a completely console-free start after the first setup, double-click:

```text
POE2Helper.vbs
```

## Usage

1. Choose the target monitor in the monitor dropdown.
2. Click `Move overlay to selected monitor`.
3. Adjust `Cell Size` until the 12x12 overlay matches the target application's grid.
4. Leave the overlay unlocked while positioning it. Enable `Lock overlay` when the grid is aligned.
5. Use `Show grid overlay` to toggle the visual grid lines on or off. Scanning still uses the same overlay position.
6. Keep `Move mouse away before scan` enabled when the target application shows hover tooltips over items.
7. Keep `Use hover shape detection` enabled for POE2. It uses the game's hover footprint to split adjacent items that touch each other.
8. Click `Scan screenshot`.
9. Review occupied cells and detected objects on the overlay and in the object table.
10. Click `Plan compact sort`.
11. Use `Execute one drag` for controlled testing, then `Execute all drags` when the setup is reliable.
12. Use `Stop` or move the mouse to a screen corner to abort.

## Multi-Monitor Notes

Windows uses global screen coordinates. A secondary monitor to the right of the primary monitor may start at `left=1920`; a monitor to the left may have negative `left` coordinates. POE2Helper shows monitor number, `left`, `top`, `width`, and `height`, and all capture and drag positions use those global coordinates.

The app sets Windows per-monitor DPI awareness at startup so the overlay, screenshots, and drag coordinates use physical pixels on 125%, 150%, and mixed-DPI displays.

## Debug Images

Enable `Save debug images` before scanning to write:

- `debug/grid_capture.png`
- `debug/edges.png`
- `debug/detected_items.png`

The overlay is hidden briefly before each screenshot, then restored, so it is not captured in the debug image.

If the target application displays item tooltips on hover, leave `Move mouse away before scan` enabled. The app moves the cursor outside the overlay briefly before capturing, waits for hover UI to disappear, takes the screenshot, and restores the cursor position.

`Use hover shape detection` is recommended for POE2. Pure screenshot grouping can fail when adjacent items touch directly, especially in dense top rows.

`Hover Wait ms` controls how long the scanner waits after moving the cursor onto an item before taking the hover screenshot. Use higher values such as 220-300 ms if highlights appear delayed or incomplete.

## Requirements Troubleshooting

- Use Python 3.11 or 3.12. Very new Python versions may not have wheels for every desktop package. `start.bat` intentionally does not use Python 3.14 for the app environment.
- If PySide6 install fails, upgrade pip manually in the venv:

```bat
.venv\Scripts\python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

- `opencv-python` is used instead of `opencv-contrib-python` to keep installation smaller and more reliable.
- If automation does not affect an elevated target application, start POE2Helper as administrator too.

## PyAutoGUI Failsafe

PyAutoGUI failsafe stays enabled. Move the mouse pointer to any screen corner to abort drag automation. The large `Stop` button also requests cancellation before the next drag step.

## Important Files

- `grid_sorter/app.py`: PySide6 UI and overlay window
- `grid_sorter/monitor.py`: monitor enumeration, DPI awareness, overlay click-through
- `grid_sorter/capture.py`: MSS screenshot capture
- `grid_sorter/vision.py`: occupancy detection, Canny edges, object fitting
- `grid_sorter/planner.py`: compact first-fit decreasing layout planning
- `grid_sorter/executor.py`: PyAutoGUI drag execution
- `requirements.txt`: stable Windows dependency set
- `start.bat`: first install and run
- `run.bat`: run after setup
