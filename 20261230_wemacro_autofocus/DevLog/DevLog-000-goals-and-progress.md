# DevLog-000: goals and progress

Date: 2026-12-30. Status: autofocus works on the real rig (one run); repeatability not measured. Authors: Claude, at Wentao Jiang's request.

## Goal
Automate focusing, which is slow and annoying by hand on this rig: Canon EOS 80D + WeMacro lens tube + Mitutoyo M Plan Apo 10x on a WeMacro stage and shutter controller.

Requested:
- Control the stage and shutter controller (`HC-08`) from the Mac over Bluetooth.
- Get a real-time feed of the sensor image on the Mac, wirelessly.
- Use both to focus automatically.

## TODO
Phase 1, rail link
- [x] Mac has working Bluetooth
- [x] Find and connect to HC-08, list its services
- [x] Confirm the command format with the beep command (no motion)
- [x] First moves on the real rail (part of the first autofocus run)
- [ ] Note which direction is toward the sample
- [ ] Measure real travel per pulse and backlash

Phase 2, camera feed
- [x] 80D and Mac on the same network and paired; camera set to Remote control (EOS Utility)
- [x] Install gphoto2 (2.5.32, Homebrew)
- [x] Try live view over Wi-Fi (own program, not gphoto2)
- [x] Record frame size and rate: 960 x 640, about 16 fps, 62 ms median gap, 95 ms longest
- [ ] Measure delay from scene to Mac
- [x] Fix brightness: automatic exposure (was 1/200 s ISO 800, now 1/8 s ISO 3200)
- [ ] If Wi-Fi fails or is unstable: Raspberry Pi at the camera, USB in, network out

Phase 3, autofocus
- [x] Sharpness score on live frames; check it peaks at focus on a real sample
- [x] Hard travel limit, 900 um either side of the start (counted pulses)
- [ ] Test the rail stop command during a move
- [x] Coarse sweep, fine sweep, peak fit, return from the same side
- [ ] Measure repeatability, and run from a clearly defocused start
- [ ] Shorter run: lighter sweep, more light
- [ ] Object-oriented version (camera, rail, microscope, with simulated twins): proposed, his decision pending

## Facts
| Item | Value | Source |
|---|---|---|
| Objective | NA 0.28, working distance 34 mm, depth of focus 3.5 um | Mitutoyo catalog p446, in `../20261228_objective_cover/references/` |
| Rail Bluetooth | name `HC-08`; services 180A, FFF0, FFE0; serial characteristic FFE1 (write without response, read, notify) | measured 2026-12-30 |
| Rail signal | -74 dBm at the Mac | measured 2026-12-30 |
| Camera Wi-Fi | 802.11b/g/n, 2.4 GHz; own access point or existing network | Canon 80D wireless manual [1] |
| Camera remote live view | possible from a computer with EOS Utility; Canon warns it is slower than cable | [1] p107-109 |
| gphoto2 | lists the 80D with live preview (USB entry); has a generic Wi-Fi (PTP/IP) mode | libgphoto2 source [2] |

## Rail message format, from a third-party source
Confirmed on this rail: framing, slow mode, both move commands, and the `F5`/`F6` done replies. Not confirmed: beep (sent, no reply expected or seen), stop during a move, distance per pulse.

WeMacroMac [3] (GPL-3.0) drives WeMacro rails through HC-08, writing to FFE1.
- 12-byte frame: `A5 5A`, command, mode, three zero bytes, pulse count (3 bytes, high byte first), CRC-16 (polynomial A001, start FFFF, low byte first).
- Command `12` with zero payload is the beep.
- Replies start with `5A A5`, then an event byte. Its author marks full reply framing as unverified.
- 6400 pulses per mm, about 0.16 um per pulse.
- Default backlash compensation 220, apparently um.
- Position is counted pulses, not a sensor, and that app has no software travel limits.

## Stage control
| Item | Value | Basis |
|---|---|---|
| Link | Bluetooth LE, device `HC-08`, write and notify on FFE1, no pairing | used 2026-12-30 |
| Slow mode | command `80`, mode 0, pulse count 64, then wait 0.3 s; sent once per connection | used |
| Fast mode | command `80`, mode FF | source only, not used |
| Move | `40` = positive, `41` = negative, with pulse count; relative to where it is | used, 42 moves |
| Done reply | `5A A5 F5` after a positive move, `5A A5 F6` after a negative one | all 42 moves |
| Speed, slow mode | 0.20 mm/s, if 6400 pulses per mm is right | timing of the six moves over 100 um |
| Stop | `20` | sent only when a run is aborted; not tested during a move |
| Beep | `12` | sent, no reply |
| Shutter | `04` | never sent |
| Backlash | about 26 um | one run, inferred from focus |

- `scripts/rail.py`: `Rail(limit_um)` connects, `slow()`, then `move_to(pulses)`. Zero is wherever the rail is when it connects, so the travel limit restarts with every connection and does not add up across runs.
- The rail has no position sensor and does not report position. If a done reply is missing, the code waits by time instead.
- Only one device can hold the HC-08: close the phone app.
- Always finish with a positive move of at least 240 um when position matters. That covers the app's default backlash of 220.
- Which way is toward the sample is still unknown.

## Decisions
- Camera link: built-in Wi-Fi with our own small client (`camera_link.py`). gphoto2 2.5.32 failed over Wi-Fi. Fallbacks if needed: Raspberry Pi over USB, or USB to the Mac.
- Coarse sweep 20 um steps over +/-200 um, fine sweep 3 um steps over +/-24 um, then a peak fit.
- Approach focus from one direction only, because of backlash.
- If WeMacroMac code is copied rather than the format reimplemented, GPL-3.0 applies.

## Open
- Why the camera went silent at 12:53 after the focus run (switched off, or stuck).
- Whether zoomed live view is available this way. It would help, since the full-frame preview is downsampled.

## Progress
- 2026-12-30: two Bluetooth scans did not find HC-08 while the phone was connected to it.
- 2026-12-30: phone disconnected; HC-08 found, connected, services listed, disconnected cleanly. No commands sent.
- 2026-12-30: compared camera link options; project folder created.
- 2026-12-30: first pairing try with gphoto2 timed out waiting for the camera, then quick retries were refused and the camera showed Err 11.
- 2026-12-30: `scripts/pair_camera.py` paired the 80D: accepted after 13 s, open session, remote mode and event mode all returned OK. The camera left Wi-Fi after the session closed, so it must be reconnected from its menu before the next run.
- 2026-12-30: gphoto2 2.5.32 failed on all four runs with an unspecified error, even reading basic camera info; cause unknown. It opened a new connection each time. Not used for now.
- 2026-12-30: connection drops were most likely caused by my scripts: `pair_camera.py` closes the session 3 s after pairing, and the repeated gphoto2 runs. Each drop cost him a manual reconnect with the Wi-Fi password.
- 2026-12-30: wrote `scripts/camera_link.py`: one held connection, no retries, never closes the session. 6 tests pass against a simulated camera (`tests/`). Not yet run on the 80D.
- 2026-12-30 12:34: first run of `camera_link.py` on the 80D: connection accepted, then every command including open session rejected with 0x2005 (operation not supported). Same commands and computer ID worked during pairing. Cause open; suspect the camera is not in remote control mode after the reconnect. Program left running, holding the connection.
- 2026-12-30: `camera_link.py` now stops sending after a rejected session, 20 s of silence or a malformed reply, and stays connected. Tested on the simulated camera only.
- 2026-12-30: he did not reconnect the camera after pairing, so the 0x2005 state most likely comes from `pair_camera.py` turning remote mode off and closing the session. Next: he disconnects and reconnects from the camera menu; `camera_link.py` without an address waits for that and connects once.
- 2026-12-30 12:38: a fresh Connect from the camera menu cleared the 0x2005 state; live view ran 6 s until he removed the battery (mirror noise and dark display looked like a dead battery; not warned clearly).
- 2026-12-30 12:46: live view streaming steadily; frames saved in `outputs/`. Chip visible but very dark. `camera_link.py` now saves frames and waits for the camera to return after a loss.
- 2026-12-30 12:51: after an unclean stop the camera was still on Wi-Fi and accepted a new connection from the Mac without a menu reconnect.
- 2026-12-30 12:52: first autofocus on the real rig, `scripts/autofocus.py`: clear single peak at +25.6 um from the start, about 65 s from connecting the rail to done; final sharpness 95 % of the sweep's best. The rail answers `5A A5 F5` or `F6` after each move. Travel limit 900 um either side of the start. Live view is off by default and has a time limit.

- 2026-12-30 12:53: camera went silent; the program stayed on the dead connection. Fixed: 20 s of silence counts as lost, then it waits for the camera and connects again. Also added `scripts/focus.sh` (one command) and made `pair_camera.py` leave the session open. `focus.sh --check` connected to the real camera; recovery from a power-off is tested on the simulated camera only. Removed the two obsolete test scripts (gphoto2 stream, first stage test).
- 2026-12-30: made into the global skill `wemacro-autofocus`.

## Feedback from him this session
- Live view only when asked for or needed; never leave it draining the battery.
- Do not make him reconnect the camera or type the Wi-Fi password again and again. Each reconnect is manual work on a small screen.
- Be careful instead of rushing: the drops came from our scripts, not his setup.
- Basic controls (exposure, live view off) belong in the first version of a camera tool; he should not have to ask for common sense.
- Save the first frame at once, so there is something to look at.
- Fail gracefully when the device is switched off, and recover by itself.
- When asked what is wrong, list what the script does and which step failed.

## Learnings
Camera
- Never send "remote mode off" plus "close session" to the 80D: it then accepts connections but rejects every command (0x2005) until reconnected from its menu. Just dropping the connection was fine: the Mac could connect again without touching the camera.
- If the camera is on Wi-Fi (answers ping), the Mac can connect by itself. After being switched off and on it rejoined by itself on the last two restarts (his observation, 2026-12-30). Use Connect on its menu only if it does not; no password if the connection was saved.
- The camera's screen can say connected while the Mac cannot reach it. Check ping and discovery first, then the camera's SSID and address.
- Live view makes the mirror click and the camera's display go dark. Say so before switching it on; he took it for a dead battery and removed it.
- Deleting the saved connection or clearing Wi-Fi settings costs a password entry: last resort only.
- gphoto2 opens a new connection per call, wrote no debug log here, and failed on every call.

Software
- Hold the connection in one small program with a local control page; keep focusing logic outside, so it can change without dropping the camera.
- Rehearse on a simulated camera that also misbehaves (busy, reject, silence, drop) before touching the real one. It cost about a minute and caught no-retry and recovery errors.
- Status text must say what is being waited for. "Waiting to disconnect" was shown while waiting for the camera to appear.
- Do not claim a state without checking it: twice the program had already lost the camera when it was reported as connected or recovering.

Focusing
- Always approach from the same side. The image before the sweep was already as sharp as the final one (0.051 and 0.050), yet best focus came out at +25.6 um after an approach from below. So that offset is most likely backlash, about 26 um from one run, not a real focus error.
- The sweep itself is the proof: sharpness fell more than 10 times within 25 um on either side.
- Expose first. At 1 of 255 there is nothing to score.

## Rules for the camera
- One program, one connection. After a failure, stop and read the log.
- Test changes on the simulated camera first. Warn before live view and before anything that ends the connection.

## Sources
1. https://gdlp01.c-wss.com/gds/9/0300022459/01/eos80d-wf-im-en.pdf
2. https://github.com/gphoto/libgphoto2/blob/master/camlibs/ptp2/library.c
3. https://github.com/m1ll3t/WeMacroMac
