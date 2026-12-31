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

## Pictures, XY stage, tile run
**Not yet run on the real camera or stage; simulated devices only.** Do the first-time steps in [DevLog-005](DevLog/DevLog-005-shutter-and-tile-run.md) in order.

| Command | Does |
|---|---|
| `curl -s http://127.0.0.1:47655/shutter` | shows whether a picture would be allowed; sends nothing |
| `curl -s -X POST "http://127.0.0.1:47655/shots?allow=1"` | sets how many pictures may be taken; starts at 0 |
| `curl -s -X POST http://127.0.0.1:47655/shoot` | takes one picture, kept on the card; add `?download=1` to copy it to `outputs/camera_link_*` |
| `$X scripts/stage.py list`, `status`, `home`, `goto X Y` | XY stage, mm from the homing switch |
| `$X scripts/tile_run.py --area 5 5 --start 12 12 --dry-run` | prints tiles, picture count, time estimate and unmeasured values; moves nothing |
| the same without `--dry-run` | runs it |
| `$X scripts/tile_run.py --resume outputs/tile_run_...` | continues, skipping finished tiles |

Here `$X` stands for `uv run --no-project --with bleak --with numpy --with pillow --with pyyaml --with ticlib --with pyusb python`.

A tile run writes `progress.jsonl` (card file names per tile) and `TileConfiguration.txt`. Stack each tile without scale correction, save as `tile_r00_c00.tif` and so on next to that file, then in Fiji: Plugins > Stitching > Grid/Collection stitching, Positions from file, Defined by TileConfiguration.

## Current state (2026-12-30)
Works on the real rig: one full run with a single clear peak. The start was already in focus, so a run from a defocused start is still to do. Repeatability, true travel per step and direction toward the sample are not measured yet.

## Limits
- Travel is limited to 900 um either side of the start, counted in motor pulses. There is no position sensor.
- Exposure changes stay on the camera after a run.
- Focusing never takes a picture. Pictures are refused while live view is on, and in bulb, movie, timer or continuous modes.

## Parts
| File | Role |
|---|---|
| `scripts/camera_link.py` | holds the camera connection; local control page on port 47655 |
| `scripts/shutter.py` | remote shutter, used by `camera_link.py` |
| `scripts/stage.py` | XY stage: homing, limits, backlash, holding current |
| `scripts/tile_run.py` | tile plan, focus stacks, progress log, stitching positions |
| `scripts/one_board.py` | one board for all four motors in place of the four Pololu Tics, bench commands `list`, `status`, `watch`, `turn`; chosen with `controller` in `config/stage.yaml`. Not run on real hardware yet, see DevLog-011 |
| `scripts/cad_one_board.py` | box for one controller board, sizes in `config/one_board_box.yaml`; run it after `cad_motor_stand.py` and before `export_web.py`, with `plate <printer .3mf>` for the print plate. `scripts/check_one_board.py` checks fit, assembly order and collisions. Nothing printed yet, see DevLog-012 |
| `config/stage.yaml` | stage, optics and timing constants, each with its basis |
| `scripts/rail.py` | rail moves with travel limit |
| `scripts/focus_metric.py` | frame averaging and sharpness score |
| `scripts/autofocus.py` | exposure, sweeps, peak fit |
| `scripts/ble_probe.py` | lists the rail's Bluetooth services, moves nothing |
| `scripts/cad_wedges.py` | three loose tilt wedges (55, 45, 30 degrees) for an opened OSFP or QSFP on the manual slider, print files in `cad/wedges/`, see DevLog-015 |
| `scripts/board_images.py` | pictures and part positions of the controller board for the assembly page, into `web/board/`; `uv run scripts/board_images.py`, then `cd web && node build.mjs` |
| `outputs/xy-stage-assembly.html` | assembly page: manual and motorized stand, tilt wedges, print plates, purchase list |
| `tests/` | simulated camera, shutter, rail and stage |

Tests: `uv run --no-project --with pytest --with numpy --with pillow --with bleak --with pyyaml pytest -q tests`

Goals, feedback, learnings: [DevLog-000](DevLog/DevLog-000-goals-and-progress.md).

## XY stage and module stand (designed, not built)
Motorized XY stage for tiling, 23 x 23 mm by motor (Keenso SEMY100-AC, 100 x 100 mm table, turned by two motors through printed gears), and a tilting, turning stand for opened QSFP and OSFP modules. The stand comes in two complete versions: manual (angle stops, set by hand) and motorized (tilt 0 to 55 degrees, turn without limit). Assembly page with both: `outputs/xy-stage-assembly.html`. Parts, print plates and checks: [DevLog-004](DevLog/DevLog-004-printed-parts.md) (manual, XY drive), [DevLog-006](DevLog/DevLog-006-motorized-tilt-turn.md) (motorized), [DevLog-008](DevLog/DevLog-008-stage-100mm.md) (change to the 100 mm stage). Measure the stage's micrometer before printing the motor clamps and knob gears; order the screws once the lengths are final. Existing rig: [his_rig.md](references/his_rig.md).

## Motorized tilt and turn, many-view capture
**Simulated devices only.** Setup and limits: [DevLog-006](DevLog/DevLog-006-motorized-tilt-turn.md).

| Command | Does |
|---|---|
| `$X scripts/stand.py list`, `status`, `home`, `goto TILT TURN` | tilt and turn in degrees; refuses poses where the module could touch the lens |
| `$X scripts/splat_run.py --magnification 2 --slide 0 --carrier osfp --focus stack` | prints poses, picture count and time; moves nothing |
| the same with `--run` | captures, logs the pose of every picture, exports poses for COLMAP |

## Remote control over Wi-Fi
**Not yet run on a real Raspberry Pi.** A Raspberry Pi at the rig runs the motors, camera and rail; `scripts/rig.py` on the Mac sends commands, shows progress and copies the pictures. Setup, security and pairing: [DevLog-007](DevLog/DevLog-007-wireless-control.md). STOP in software is not an emergency stop: use the hand switch in the 24 V motor supply.
