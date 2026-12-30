# WeMacro autofocus

Automated focusing for a macro rig: Canon EOS 80D, WeMacro lens tube, Mitutoyo M Plan Apo 10x, WeMacro motorized rail. The Mac reads the camera's live image over Wi-Fi, sets the exposure, scores sharpness, and drives the rail over Bluetooth to best focus.

## Use
1. Switch the camera on; it usually rejoins Wi-Fi by itself. If not: Wi-Fi function > Remote control (EOS Utility) > Connect > OK. Close the WeMacro app on the phone.
2. `scripts/focus.sh`

The mirror clicks and the camera's display goes dark while it runs, about a minute. Live view is then switched off. Images and the sweep go to `outputs/autofocus_*`, logs to `logs/`.

| Command | Does |
|---|---|
| `scripts/focus.sh` | connect if needed, set exposure, focus |
| `scripts/focus.sh --check` | report the camera connection only |
| `scripts/focus.sh --stop` | end the camera program |

First time only, or after clearing the camera's Wi-Fi settings: start `uv run --no-project python scripts/pair_camera.py`, then start pairing on the camera and press OK there.

## Current state (2026-12-30)
Works on the real rig: one full run with a single clear peak. The start was already in focus, so a run from a defocused start is still to do. Repeatability, true travel per step and direction toward the sample are not measured yet.

## Limits
- Travel is limited to 900 um either side of the start, counted in motor pulses. There is no position sensor.
- Exposure changes stay on the camera after a run.
- It never takes a picture.

## Parts
| File | Role |
|---|---|
| `scripts/camera_link.py` | holds the camera connection; local control page on port 47655 |
| `scripts/rail.py` | rail moves with travel limit |
| `scripts/focus_metric.py` | frame averaging and sharpness score |
| `scripts/autofocus.py` | exposure, sweeps, peak fit |
| `scripts/ble_probe.py` | lists the rail's Bluetooth services, moves nothing |
| `tests/` | simulated camera and rail |

Tests: `uv run --no-project --with pytest --with numpy --with pillow --with bleak pytest -q tests`

Goals, feedback, learnings: [DevLog-000](DevLog/DevLog-000-goals-and-progress.md).
