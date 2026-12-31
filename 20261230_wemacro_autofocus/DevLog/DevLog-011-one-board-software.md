# DevLog-011: software for one board with four motors

2026-12-30. Firmware and Mac side for the SKR Pico or our own board (DevLog-009, DevLog-010), beside the four Pololu Tics, which stay the default and unchanged.
**Nothing here has run on a real board. The hardware layer `firmware/main.c` was first compiled 2026-12-31 (DevLog-016).** The logic behind it was tested on the Mac.

## TODO
- [x] Firmware logic, line protocol, Python driver, choice in `config/stage.yaml`
- [x] Tests on the real logic with simulated motors, switches and driver chips
- [x] ARM compiler and Pico SDK installed, firmware built (2026-12-31, DevLog-016)
- [ ] Load it on a board
- [ ] Bench procedure below, then the open points at the end

## What exists
| File | Content |
|---|---|
| `firmware/axis.c` | one motor: ramps, position, switches, homing, silence stop, error and uncertain flags. No hardware calls |
| `firmware/motors.c` | the four axes, setup and supervision of the TMC2209 chips. No hardware calls |
| `firmware/protocol.c`, `.h` | text lines over USB; all commands are listed in the header |
| `firmware/board.h` | pins, addresses, switches, current limits; and what differs between the two boards |
| `firmware/main.c`, `CMakeLists.txt` | pins, 40 kHz step interrupt, driver line, USB, watchdog. Built 2026-12-31, never run on a board |
| `firmware/sim/sim_board.c`, `tests/board_sim.py` | the simulated board |
| `scripts/one_board.py` | answers like ticlib, so `stage.py` and `stand.py` keep their logic; also the bench commands |
| `tests/test_one_board.py` | 112 tests |

Choice: `config/stage.yaml`, `controller`, `kind: pololu` or `one_board`. The same section holds board type, serial number, motor directions and homing speeds, which a Tic keeps in its own memory.
`rig_server.py` needed no change: it starts the other programs and opens no controller itself.

## How it behaves
| Case | Behavior |
|---|---|
| Power-up, restart, watchdog (0.5 s) | motors off, position uncertain |
| Enabling | only after all settings were written, the write counter agreed, and general and step settings read back right. Current was set and "exit safe start" sent |
| Pressed switch | stops at once toward it, position uncertain; the other way stays free. Read 40,000 times a second, 4 equal readings count (0.1 ms) |
| Homing | as the Tic guide 5.6, then once more from the release point: the switch must press again within `home_release` and let go at the same place, to 1/16 of that (stage 0.19 mm, tilt 0.4, turn 3.8 degrees). Zero is the second release. Anything else fails homing: broken wire, loose wire |
| Homing the wrong way | X and Y stop when the other switch becomes pressed; started on it, they must leave it within `home_release`. Tilt and turn have no second switch: **no axis homes before its direction is written into `controller`, `direction`**, after the check by hand in bench part 5 |
| New session after a killed program | `stage.py` and `stand.py` brake, wait until the counts stand still (5 s at most), then set the holding current. Same for the Tics |
| Silence for 1 s, per axis | brakes along the ramp, holds, count stays valid, no new move before "exit safe start" |
| 24 V lost | SKR Pico: seen when a driver stops answering or reports a restart. One of the four is asked every 8 ms, and the first sign switches all four off, so at most about 11 ms at the full default current after a short gap (with 24 V staying off it takes 41 to 49 ms, without motor supply) (1.29 A RMS on that board, calculated). Own board: measured, under 18 V. All motors off, all positions uncertain |
| 24 V back, also after a short gap | settings are loaded again by themselves; the motor stays off until a program energizes it; home again. The error text keeps the cause until then |
| Overheated or shorted driver | that axis off and uncertain, "motor driver error" |
| Damaged line | not carried out. The Python side gets no answer, raises, and the program stops both axes |
| Currents | the Tic's peak values in the config are converted to RMS: 634 mA = setting 14, 343 = 7, 174 = 3 on the SKR Pico; 26, 14, 6 on our own board, as in DevLog-009 and 010. The VREF pin is switched off as current source (I_scale_analog cleared). Limits in the firmware since 2026-12-31: 450 mA RMS, turn 250 (before: 640, 390) |
| Turn | the home notch blocks backward motion only. Count reaches 2^31, over 268,000 turns |

Choices: the drivers run in SpreadCycle, not StealthChop, because StealthChop needs a tuning run at standstill and in motion before its current is right. It may be audible at rest; one bit in `motors.c`. Top speed 10,000 steps/s; the config uses 3,200. A position command while uncertain is accepted, as by the Tic; `stage.py` and `stand.py` refuse it themselves.

## Which board is it
One program file for both boards. They differ in the sense resistors: 0.11 ohm on the SKR Pico, 0.22 on ours. Settings meant for 0.22 would give 1.85 times the current on an SKR Pico.
GPIO 22 is read once at the start, with the chip's pull-up and then with its pull-down:

| Reads | Taken as | Why |
|---|---|---|
| high both times | own board, 0.22 ohm, 24 V measured on GPIO 29 | 10 kohm to 3.3 V there |
| follows the pull | SKR Pico, 0.11 ohm | the maker's schematic takes the pin only to the middle of the jumper block P21, so it is open without a jumper |
| anything else | unclear: 0.11 ohm, the lower current. The program says so | a jumper on P21 toward the proximity input gives 10 kohm to GND, or high when that input is active |

**A high reading on an SKR Pico is possible**: jumper on P21 toward the proximity input, solder bridge JP2 closed and 24 V on (read from the schematic, not tried). So P21 stays empty, and `controller`, `board` in `config/stage.yaml` must name the board: if the mark says otherwise, `one_board.py` stops and the firmware itself refuses to switch a motor on. Only a wrong mark and a wrong name together would get through (about 0.83 A RMS instead of 0.45).

## Tests, 2026-12-30
`uv run --no-project --with pytest --with numpy --with pyyaml pytest -q tests/test_one_board.py`: 85 pass in 6 s. Needs clang. Full suite: see the last line of the notes.
- `stage.py` and `stand.py` on the real logic: homing, moves, a new session keeping its place, home check finding four lost full steps, both sharing the board.
- In the middle of a move: cable pulled, 24 V off, 24 V blink, silent driver, overheated driver, restart, hanging main loop, lost answer. Each ends standing short of the target; a new session homes and works.
- Switch pressed at start, broken wire at either end, both pressed, disturbance during homing; silence, also during homing; damaged, cut, overlong and random lines; count over 50 turns and next to 2^31; currents; drivers that do not take a setting.
- Board mix-up: all 12 pairings of real resistors, mark and name in the settings, with the coil current worked out from the registers.
- To see whether the tests notice, 22 safety rules were broken one at a time. Five went unnoticed at first; tests were added, now all 22 are caught.
- `main.c` was type checked against the header files of Pico SDK 2.1.1 with clang and stand-ins for the C library. That is not a build.

## Corrections from the second reading
1. With 24 V off, the main loop spent about 30 ms per character asking all silent drivers, so the Mac would have seen "no answer" instead of "supply voltage low". Now it asks one driver and reads whole lines. The simulation does not model this time; a test counts the requests.
2. A short disturbance on a switch wire during homing would have set a false zero, as on the Tic. On the tilt, with only one switch, that could end at the lens. Now checked after the 20 ms wait.
3. A driver that refused its settings after a power gap was reported as "supply voltage low"; now "motor driver error".
4. The reset bit alone could be lost with a damaged answer; the general settings are now compared at every check too.

## Build (first tried 2026-12-31; commands that work: DevLog-016)
Looked on this Mac 2026-12-30: no `arm-none-eabi-gcc`, no Pico SDK, also not in the Arduino folder (AVR and ESP32 only). CMake 3.19.8 is there. To install: the ARM compiler `brew install --cask gcc-arm-embedded`, and the SDK with its USB library:
```
git clone --branch 2.1.1 --depth 1 https://github.com/raspberrypi/pico-sdk ~/pico-sdk
git -C ~/pico-sdk submodule update --init --depth 1 lib/tinyusb
export PICO_SDK_PATH=~/pico-sdk
cmake -S firmware -B firmware/build -DPICO_BOARD=pico     # same file for both boards
cmake --build firmware/build
```
Result `firmware/build/motors.uf2`. The SDK fetches and builds its helper picotool on the first run. Loading: Boot jumper on, press Reset, copy the file to the drive that appears, jumper off, Reset. `PICO_BOARD=pico` assumes a flash chip that starts like the one of the Raspberry Pi Pico: check.

## First board on the bench
Stop at the first step that does not do what it says. `B` = `uv run --no-project --with pyserial --with pyyaml python scripts/one_board.py`. Never plug or unplug a motor with 24 V on. On the SKR Pico pin 3 of the switch plugs is 5 V: never touch it. Our own board first goes through DevLog-010 section 9, steps 1 to 4.

**1. No motor, no 24 V**
1. SKR Pico: "USB Power" jumper on, all four DIAG jumpers off, nothing on P21. Load the firmware.
2. `B list`: one line with a serial number. Put it into `config/stage.yaml`, `controller`, `serial`, and the kind of board into `board`.
3. `B status`: no message about the board mark. If it names the other board or says unclear, measure GPIO 22 and go no further. Every axis uncertain, supply voltage low, motor off, command timeout, safe start.
4. Write the wrong board into `board`: `B status` must refuse. Put it right again.
5. `B watch`, and join each of the six switch inputs to its GND with a wire, one at a time: exactly one limit goes away each time, on the right axis. Ends with Ctrl-C.

**2. No motor, 24 V through a 3 A fuse, supply limited to 0.3 A, polarity checked with a meter**
1. `B watch`: "supply voltage low" goes away within a second on all four. If it stays on one axis: address or driver.
2. Enable pins: a meter shows 3.3 V at all four, still off.
3. Switch the 24 V off and on, slowly and as fast as you can: off must show supply voltage low each time.

**3. One bare motor at X, supply limited to 1 A**
1. 24 V off, wait until a meter shows it is gone, then plug in. Check the coil order with a meter first: two pins of one coil show a few ohm.
2. X outer and inner switch inputs joined to GND.
3. `B turn x 1600`: one turn in about 4.5 s at 400 steps/s, 123 mA RMS. The mark on the shaft comes back to its place. If it only buzzes: coil order.
4. `B turn x -1600`: one turn back.
5. `B turn x 16000 --speed 3200 --ma 448`: ten turns in about 5.5 s. Longer would mean the step interrupt is too slow. Measure the coil current with a current probe if there is one, expected 0.45 A RMS.
6. Leave it holding for 30 minutes, measure driver and motor temperature.

**4. Switch wires, dropout and silence, motors still bare**
1. During `B turn x 16000`, open the inner switch wire: stops at once, "forward switch", uncertain. `B turn x 1600` again: does not move. `B turn x -1600`: moves. The same with the outer wire and the other direction.
2. During `B turn x 160000 --speed 3200 --ma 448`: `kill -9` the program from a second window. The motor brakes within 1.5 s. `B status`: command timeout, safe start, position not lost if it was homed before.
3. The same, pull the USB cable: stops the same way, and still holds.
4. The same, 24 V off for a moment: stops, stays off after the power is back, "supply voltage low, motor off, safe start", uncertain.
5. The same, press Reset on the board: motor off, uncertain.
6. Repeat 3.3 to 3.5 with the motor at Y, Z1 and E (turn motor: `--ma 245`).

**5. Direction, by hand, for each axis**
Motor in its place, gears engaged, no module on the table, lens raised out of reach. 24 V off.
1. Set the axis to the middle by hand. Turn it by hand **away** from its home switch: stage toward the inner switch, tilt upward, turn counterclockwise seen from above (increasing angle, `turn_axis` in `config/stand_drive.yaml`). Watch the motor shaft and draw an arrow on the motor for the way it turns.
2. 24 V on, hand on the switch. `B turn AXIS 400` (AXIS = x, y, tilt, turn): a quarter turn of the motor. It must follow the arrow.
3. Follows the arrow: write `normal` for that axis into `config/stage.yaml`, `controller`, `direction`. Against it: `reversed`, switch the 24 V off and on, repeat step 2; now it must follow.
4. While it is null, `one_board.py` refuses to home that axis. After any change of a motor plug, gear or board, set it back to null and repeat.
5. X and Y: press each switch by hand with `B watch` running: outer = reverse, inner = forward.

**6. Homing on the real switches, no module on the table, lens raised**
1. Set `kind: one_board`, then `stage.py home`, ten times. Compare the micrometer reading at the end each time. Then `stand.py home --lens-clear`, ten times.
2. Open the outer switch wire for a blink in the middle of homing: it must fail or go on to the real switch, never report a position where it was.
3. Pull the outer switch wire and home: must fail after 3 mm, 12 turns of the motor.

Only then mount the module.

## Open
- **A short sag of the 24 V on the SKR Pico** that stops the motors but does not restart the drivers leaves no trace: their low voltage flag is not kept (datasheet, GSTAT). It is only noticed if it lasts until the next question, 8 ms for one driver. Lost steps then go unseen until the next homing; the home check at the end of a stand run finds them, the stage has no such check. Our own board measures the 24 V and switches off under 18 V. Try it on the bench with an adjustable supply.
- **Time of the step interrupt** is not measured. It has 25 us, 3125 cycles at 125 MHz. The one long division was moved out of it. Bench step 3.5 shows it: too slow means ten turns take longer than 5.5 s. A scope on a STEP pin is better.
- A wire that opens twice at nearly the same place while homing can still pass for the switch. The home check finds it afterwards.
- **The Tics home in their own firmware**: they have neither the second look at the switch nor the stop at the far switch, and `direction` does not apply to them. Use the same check by hand there (bench part 5, with Pololu's program).

## Notes
- 2026-12-30, after an independent review, which found four faults; all were reproduced first, and their tests fail on the version before: false zero from a loose wire (tilt homed at a real 42.8 degrees), homing the wrong way past the inner switch, holding current on a motor still braking after a killed program, 97 ms at default current after a 24 V gap. The simulated board now also counts the time on the driver line and the play of the switches.
- 2026-12-30: `home_away` for X and Y from 0.1 to 0.2 mm/s, so that two rounds fit the time limit of `stage.py`.
- 2026-12-30: written and tested as above. Source of the Tic's behavior: Pololu guide 0J71 sections 5.4 and 5.6; of the driver chip: TMC2209 datasheet rev. 1.09 sections 4, 5, 9.
- 2026-12-30: after DevLog-010 was finished: one program for both boards, board mark on GPIO 22, 0.22 ohm, 24 V sense on GPIO 29. The light on GPIO 17 is not used; on an SKR Pico that pin switches a fan output.
- 2026-12-30: messages in `stage.py`, `stand.py` and `splat_run.py` that say "set it in the Tic" mean `controller` in `config/stage.yaml` with this board.
- 2026-12-30: full suite in the project folder with the finished stand settings: 177 tests pass in 116 s.
- 2026-12-30: full suite after the review fixes: 208 tests pass in 130 s, 85 of them for the board.
