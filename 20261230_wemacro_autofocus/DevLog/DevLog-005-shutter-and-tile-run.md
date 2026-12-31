# DevLog-005: remote shutter, XY stage control, tile run

Date: 2026-12-30. Status: works on simulated devices. Nothing here has been sent to the real camera, rail or a stage. Authors: Claude, at Wentao Jiang's request.

## TODO
- [x] Shutter command in the camera program
- [x] Stage control for two Tic T500
- [x] Tile and stack run: plan, dry run, resume, Fiji position file
- [x] Simulated shutter and stage, tests, one complete simulated run
- [ ] First picture on the real 80D (steps below)
- [ ] Buy and set up the stage (DevLog-001), then its first steps below
- [ ] Measure: magnification, stage direction against the image, gear ratio, backlash, settling, time per picture
- [ ] Decide on silent shutter mode, which needs live view on

## Facts
Camera, from libgphoto2 master 72df7934 (2026-12-30) [1]. It is third-party code; Canon's own documents are not public.

| Item | Value | Where |
|---|---|---|
| Press | 0x9128 (which, focus). which: 1 half, 2 full, 3 both in one go. focus: 0 with autofocus, 1 without | comment above `_put_Canon_EOS_RemoteRelease`, config.c |
| Release | 0x9129 (which), same numbers | config.c |
| "Press Full MF" then "Release" | 0x9128 (3, 1), 0x9129 (3) | config.c |
| Normal capture path | different: half press (1), wait for focus up to 0.5 s, full press (2), release 2, release 1 | `camera_trigger_canon_eos_capture`, library.c |
| If the press fails | it releases the button before giving up | library.c |
| Save destination 0xD11C | 4 = computer; card = the first other value the camera lists. Set only when different, else the camera may answer busy | `camera_canon_eos_update_capture_target`, config.c |
| New file event | 0xC181: handle, storage, format, size at 0x1C, name at 0x28. Also 0xC1A7 with name at 0x2C. Format 0x3001 = folder | ptp-pack.c |
| Capture in progress | event 0xC18B, value 1 | ptp-pack.c, library.c |
| Free shots | 0xD11B | ptp.h |
| Bulb codes | 0x04, 0x0C; 30 s = 0x10 | config.c |
| Read a file | 0x101B (handle, offset, size), in 1 MB parts; larger parts upset some models | library.c |

Tic T500, from Pololu's guide 0J71 [2] and ticlib 0.3.0 [3].

| Item | Value | Section |
|---|---|---|
| Finest step | 1/8 | 6 |
| Current | table of codes: 2 = 174 mA, 5 = 634 mA | 6 |
| Homing | go home (0): reverse to the switch, back off until it releases, position = 0. Never ends if no switch is set up | 5.6 |
| Homing speed | stored setting, default 100 pulses/s. That is 0.016 mm/s here, about 27 min for full travel; the program refuses speeds that need over 5 min | 6 |
| Command timeout | 1 s by default; the motor then stops | 5.4, 6 |
| Position uncertain flag | set by power-up, de-energize, halt; cleared by homing | 5.4, 5.6, 8 |
| Fail-safe switch | normally closed contact, pin with pull-up and active high | 4.14 |

Fiji position file, from the plugin source `Stitching_Grid.java` [4]: `dim = 2`, then one line per image, `name; ; (x, y)`, in pixels, `#` for comments. The plugin documentation page [5] does not spell the format out, so the source was used.

## Decisions
Shutter
- One press with autofocus off, one release, no repeat. The one-go press was asked for and is a documented use; the split press is the alternative if the 80D refuses it.
- Success only on the camera's new-file event, within exposure + 15 s. A RAW file that arrives late with the previous picture's number is not counted as a new picture.
- Pictures stay on the card. Download is optional (`?download=1`) and never overwrites.
- The allowance starts at 0 on every start and is set by hand or by the tile run. This caps pictures without restarting the program, which would drop the connection.
- Refused: live view on, bulb, over 10 s, modes other than P/Tv/Av/M, timer or continuous drive, no space, unknown settings. A request not started within 5 s is dropped, so it cannot fire after a reconnect.
- If the connection drops during a picture, the answer says it is unknown whether one was taken.

Stage
- ticlib, not ticcmd: no extra install and both controllers stay open. The program only reads the Tic's stored settings and refuses to start if they are wrong.
- Every move arrives upward on both axes. Soft limits 1 to 22 mm from the switch: the drive design trips the switch about 1 mm before the end of the 25 mm travel, adjustable by 1.5 mm. Widen after measuring. Gear ratio (2.0) and screw pitch come from `config/params.yaml`. 634 mA while moving, 174 mA at rest.
- Any fault stops both axes and marks the position lost: home again. If the Mac program dies, the Tic stops by itself after 1 s.
- Position is kept between commands as long as power stays on and nobody turns a knob.

Tile run
- Tiles row by row, alternating direction. Focus fixed, or a plane through 3 or more points given in um from the rail's position at the start of the run.
- Finished tiles are skipped on resume; an unfinished tile starts over. After an error the rail returns to its start. If its position was lost, resume is refused until confirmed.
- It asks again only when the camera said it was busy and took nothing, up to 3 times. Everything else stops the run.
- 2000 pictures at most per plan.

## Not verified
- Every camera code above on the 80D, including whether it reports drive mode, free shots and destination values in the form read here.
- Whether ticlib finds its USB library on this Mac. libusb is installed; no device was opened.
- Every entry marked "assumption" in `config/stage.yaml`. The dry run lists them.
- Vibration: with live view off the mirror moves for every picture. At 10x and 1/8 s this may blur. Silent live view shooting may avoid it, but needs live view on, which is refused for now.
- Homing repeatability: re-homing in the middle of a run shifts later tiles by that amount.

## Test results, 2026-12-30
- 54 tests pass in 44 s. The 13 camera tests from before also pass in their old version against the changed program.
- Shutter: normal, folder event, busy, refused, no event, failed release, dropped connection, late RAW, unsafe settings, no allowance, expired request, download.
- Stage: homing, arrival from one side with simulated backlash, soft limits, driver fault, stall, unplugged, wrong setup, 1 s timeout.
- Complete run: 9 tiles x 7 pictures on a tilted synthetic scene, through the real camera program and web page. Positions within 0.05 pixel of the grid; the middle picture is sharpest in each tile; reassembled tiles match the scene within 1 gray level of 255.
- Dry run, 20 % overlap, 11 pictures per tile: 5 x 5 mm = 15 tiles, 165 pictures, about 12 min; 10 x 10 mm = 54 tiles, 594 pictures, about 43 min. Both rest on an assumed 3 s per picture.

## First time on the real camera
Stop at the first step that does not do what it says, and read the newest `logs/camera_link_*.log`. Do not repeat a failed step.

1. Camera on, dial at M, single shooting, shutter 1/8 s, card inserted. Lens or subject does not matter. Phone app closed.
2. If the camera program is already running it is the old version: `scripts/focus.sh --stop`. This drops the connection; last time the camera accepted a new one without its menu.
3. `scripts/focus.sh --check`. Expect "connected, live view off". Nothing moves, no mirror.
4. `curl -s http://127.0.0.1:47655/shutter`. Sends nothing. Expect `ready, exposure 0.125 s` and destination values. If it says "would refuse", fix that setting on the camera and look again.
5. `curl -s -X POST http://127.0.0.1:47655/shoot`. The allowance is 0, so it must be refused and the camera must stay silent.
6. `curl -s -X POST "http://127.0.0.1:47655/shots?allow=1"`, then `curl -s -X POST http://127.0.0.1:47655/shoot`. The mirror clicks once. Expect `"ok": true` and a file name. Check on the camera that exactly one new picture is there.
7. `curl -s http://127.0.0.1:47655/status`. Expect still connected, `pictures_taken` 1.
8. Allow 5 and take 5, one at a time. Note the `seconds` values and put the typical one in `config/stage.yaml` as `shot_s`.
9. `scripts/focus.sh` once, to confirm focusing still works after pictures. Rail moves, mirror clicks.
10. Optional: one picture with `?download=1`.

If step 6 says no new file: look at the card first. If a picture is there, the event is read wrongly and the log helps; do not press again. If "release failed", switch the camera off and on.

## First time on the stage
1. In Pololu's Tic Control Center, per controller, motor unplugged: control mode Serial/I2C/USB, TX as limit switch reverse (outer switch) and RX as limit switch forward (inner switch), both active high with normally closed contacts, wiring in DevLog-004, homing speeds 32,000,000 (0.5 mm/s at 6400 steps per mm: gear ratio 2, 0.5 mm per turn), command timeout left at 1000 ms.
2. `stage.py list`; put both serial numbers in `config/stage.yaml`.
3. Press each switch by hand and check the Control Center shows the matching limit: outer = reverse, inner = forward. The stage program refuses to start unless both are set up. Connect the motor and check that reverse motion goes toward the switch.
4. Sample and lens out of the way: `stage.py home`, then `goto 2 2`, `goto 3 2`. Compare with the micrometer scale; if the scale is off, correct `drive.gear_ratio` or `drive.pitch_mm_per_turn` in `config/params.yaml`.
5. With live view, move 0.5 mm in X, then Y, and note the direction in the image: `stage_from_image`. Photograph a scale for `magnification`.
6. Focus at the start corner, then a dry run, then a run of one row with `--below 3 --above 3`.

For a focus plane: go to each corner and run `scripts/focus.sh`. Each result counts from where the previous one ended, so add them up. Return the rail to the first corner's focus before the run; that point is 0.

## Sources
1. https://github.com/gphoto/libgphoto2/tree/master/camlibs/ptp2 (ptp.h, config.c, library.c, ptp-pack.c)
2. https://www.pololu.com/docs/0J71 (sections 4.14, 5.4, 5.6, 6, 7, 8)
3. https://github.com/jphalip/ticlib
4. https://github.com/fiji/Stitching/blob/master/src/main/java/plugin/Stitching_Grid.java
5. https://imagej.net/imagej-wiki-static/Grid/Collection_Stitching_Plugin
