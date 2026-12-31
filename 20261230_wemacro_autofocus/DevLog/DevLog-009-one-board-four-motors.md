# DevLog-009: one controller board for four motors

2026-12-30. Research and decision paper. No code, CAD or config was changed, nothing was ordered or tested on hardware.
Wentao, 2026-12-30: "motorized. And we could potentially just have one board for all four motors", then "We should have both version (pololu boards and custom boards)".
So two versions: four Pololu Tic T500 (stays as it is) and one own board made at JLCPCB. The BIGTREETECH SKR Pico V1.0 is the bench stand-in and fallback for the own board. Same RP2040 pin map, so one firmware for both.

Marks: [n] = source at the end, opened 2026-12-30. "calculated" = from those values. "not verified" = nobody has shown it yet.

## 1. For the own board: pin map, switch inputs, firmware (read this first)

### Pin map, SKR Pico V1.0
From the maker's schematic and pin drawing [1][2]; step, direction, enable and the four stop pins agree with grblHAL's board map [5], and those plus the UART with the maker's Klipper file [3]. Keep these GPIO numbers on the own board.

| Our axis | Driver on the board | STEP | DIR | EN (low = on) | UART address (MS1, MS2) |
|---|---|---|---|---|---|
| stage X | X | 11 | 10 | 12 | 0 (low, low) |
| stage Y | Y | 6 | 5 | 7 | 2 (low, high) |
| tilt | Z | 19 | 28 | 2 | 1 (high, low) |
| turn | E0 | 14 | 13 | 15 | 3 (high, high) |

One UART for all four drivers: GPIO 8 TX through 100 ohm + 1 kohm, GPIO 9 RX through 100 ohm, joined at PDN_UART of all four, 20 kohm to GND at each. EN has 20 kohm to 3.3 V at each driver, so motors are off while the RP2040 boots. STEP, DIR, EN go through 100 ohm. CLK 20 kohm to GND. SPREAD, STDBY, VREF, INDEX open. DIAG goes only to a jumper that joins it to the stop input: leave these four jumpers off, or DIAG drives the switch line.

### Switch inputs
| Switch | GPIO | SKR connector | On the SKR board | Contact |
|---|---|---|---|---|
| X outer (home) | 4 | X-STOP pin 1, GND pin 2 | 10 kohm to 3.3 V, 100 nF, 100 ohm, buffer 74LVC2G34 | COM to GND, NC to signal |
| Y outer (home) | 3 | Y-STOP | same | NC |
| tilt home | 25 | Z-STOP | same | NC |
| turn home | 16 | E0-STOP | same | **NO**: pressed all round, released in the notch |
| X inner | 26 | THB (pin 1 is GND) | 4.7 kohm to 3.3 V, 2 x 2.37 kohm in series, 100 nF, clamp diodes, no buffer | NC |
| Y inner | 27 | TH0 (pin 1 is GND) | same | NC |

- All six read high = at the limit, low = free. A broken wire reads as at the limit, as today with the Tic.
- GPIO 26 and 27 are drawn for thermistors but are ordinary GPIO; as a digital input the closed switch gives 0 V and the open one 3.3 V (calculated from the schematic, not verified on a board). Read as digital, internal pulls off.
- Pin 3 of the stop connectors is **5 V**. Never wire a switch to it.
- Spare: GPIO 22 (probe, only through a jumper block, no pull-up), GPIO 29 (servo, bare pin), GPIO 0 and 1 (UART header), 17, 18, 20, 21, 23 (transistor outputs for fans and heaters), 24 (color LED).
- No doubling of switches on one input is needed.
- **The switch itself:** Omron gives a minimum load of 5 V DC, 160 mA for the SS-5 models and 5 V DC, 1 mA for SS-01 [8]. 10 kohm at 3.3 V is 0.33 mA, 4.7 kohm is 0.70 mA. SS-5GL is therefore outside its rated use in **both** versions, the Tic's logic inputs included; silver contacts can read open after some time. With NC wiring that fails toward "at the limit", at the turn switch too. Fix: buy SS-01GL (same case and lever family, gold contacts), and on the own board use 2.2 kohm to 3.3 V (1.5 mA, calculated).

### Add on the own board, without moving any pin above
- 24 V sense: divider from the 24 V after the fuse to GPIO 29 (ADC), for example 100 kohm over 10 kohm (built with 10 over 1 kohm since 2026-12-31, DevLog-016) (24 V gives 2.18 V, 35 V gives 3.18 V). The SKR Pico has no such input; there the firmware can only ask the drivers. The firmware needs a board setting for this.
- Fuse about 3 A in place of the 20 A of the SKR, and real reverse protection (section 2).
- Leave out fans, heaters, laser, color LED.

### Firmware: a small one of our own, in C with the Pico SDK
Each of the four axes answers like one Tic. Then `stage.py` and `stand.py` keep their logic, checks and tests, and only the object behind an axis changes. grblHAL is the runner-up; reasons in section 3. The same file runs on both boards because the pins are the same.

## 2. The SKR Pico

**Verdict: four motors and six switches, yes**, each switch on its own input, going by the maker's drawings. Not tried on a board.

| Item | Value | Source |
|---|---|---|
| Board | 85 x 56 mm, four holes 58 x 49 apart, 3.5 from the edges: the same outline and hole pattern as the Raspberry Pi 4 in `config/pi.yaml` | [2] SIZE, [3] |
| Room with its connectors | x -3.8 to 86.0, y -3.8 to 59.9; 10.1 above the top face, 3.8 below it (pins). Plugs and wire bends come on top. The heat sink is not in this model: measure it | maker's STEP file, measured 2026-12-30 [4] |
| Long edge, y = 56 | plugs E, X, Y, Z1, Z2. Z1 and Z2 are the same driver | [2] |
| Other long edge | THB, TH0, X-STOP, Y-STOP, Z-STOP. E0-STOP stands upright inside the board | [2] |
| Short edge x = 85 | USB-C near the motor side, 24 V screw terminals at the other corner | [2] |
| Current | sense resistors 0.11 ohm. With the fine range (vsense = 1) 0.031 A steps up to 0.98 A RMS; coarse range 0.055 A steps up to 1.77 A | [1], formula [7] section 9, calculated |
| Cooling | the maker asks for a fan above 0.8 A. We stay at or below 0.64 A, so none, but the box needs vents | [3] |
| Motor supply | 12 or 24 V, socketed 20 A fuse. Driver range up to 29 V, never above 33 V | [1][7] |
| Capacitors | 100 uF, 35 V at each driver and a 28 V clamp diode on the 24 V: our four extra capacitors are not needed | [1] |
| Reverse polarity | only a diode across the 24 V, behind the 20 A fuse. Our 2.5 A supply will hardly blow that fuse, so the diode carries the fault. Put a 3 A fuse in the + wire and check polarity with a meter first | [1], judgment |
| USB without 24 V | the board runs from USB only if the "USB Power" jumper is set. A diode keeps the 24 V side from feeding the Mac or the Pi | [1][3] |

**Current: do not copy the numbers.** The Tic limits the *peak*; it never sends more than 71 percent through both coils at once [9]. The TMC2209 is set in RMS.

| Tic setting | Same in RMS | TMC2209 setting (vsense = 1) | Most the motor allows |
|---|---|---|---|
| 634 mA, stage and tilt | 0.448 A | 14 = 0.459 A | 20 = 0.643 A of 0.67 |
| 343 mA, turn | 0.243 A | 7 = 0.245 A | 12 = 0.398 A of 0.4 |
| 174 mA, hold | 0.123 A | 3 = 0.122 A | |

Start with the "same" values. There is about 40 percent more torque in reserve for the stage and tilt, 60 for the turn (calculated from the current). The datasheet prefers settings of 16 and up for even microsteps, so small settings cost some evenness; on the own board 0.22 ohm would suit these motors better (0.53 A RMS at full setting in the fine range, 0.96 A in the coarse one).

**Hand switch in the 24 V line**
- Off: motors lose torque. The drivers lose all settings, because their logic runs from the 24 V.
- Back on without new settings they would run at full scale, about 1.3 A RMS (calculated), and at step sizes given by the address pins: X 1/8, Y 1/64, tilt 1/32, turn 1/16 [7]. The step count would then be wrong without any sign.
- So the firmware asks each driver every 100 ms. No answer = "supply voltage low": enable off, position uncertain. Afterwards the "reset" bit in GSTAT stays set until cleared, so even a short dropout is seen. Then: write all settings, check the write counter IFCNT, enable. The position stays uncertain until homing.
- Position: the rotor settles into the nearest step that fits the driver's restart position and may be moved by gravity or by hand meanwhile. The count cannot be trusted. Always home. Same rule as today.
- That a driver without 24 V stays silent on the UART follows from its supply, not from a sentence in the datasheet: bench test.
- Set the "USB Power" jumper. Otherwise the USB port disappears together with the 24 V. BIGTREETECH advises removing it when 24 V is present [3]; the diode in the schematic makes leaving it safe (our reading, check on the bench).

**Motor plug order.** Corrected 2026-12-31 (DevLog-016): the drawings print, from the left, 2B 1B 1A 2A, which means B2 B1 A1 A2. The letter is the coil: pins 1+2 are coil A, 3+4 coil B. Check with the first motor before making four cables.

## 3. Firmware

What the code uses today is a Tic per axis. Sources: grblHAL [5][6], Klipper [10], Marlin [11], all read in the version of 2026-12-30.

| Needed | Tic | grblHAL | Klipper | Marlin | Own, in C |
|---|---|---|---|---|---|
| SKR Pico | - | board file for it, 4 axes with the E driver as fourth | maker's config | board file, but E is an extruder and has to be remapped | pin table above |
| Host | Mac, Pi | Mac, Pi, plain serial | needs its own program on Linux; Mac not documented | Mac, Pi | Mac, Pi, plain serial |
| Stops if the host goes silent | 1 s | **no**. Only a 5 minute sleep, and not while moving | yes in effect: 3 s for outputs, else motion ends when the queue is empty (not verified for steppers) | no such option found | yes, per axis |
| Blocks motion into a pressed switch, lets it leave | yes, per direction | **no**: any limit stops everything with an alarm; the direction is not looked at | **no**: a switch only counts during a homing move | only as printer endstops | yes |
| Both ends on X and Y | yes | core can, this board file has one input per axis: must be added | second switch not watched | possible, not tried | yes |
| Turn notch once per turn | code ignores the reverse limit | hard limits can be off for rotary axes, tilt must then be declared linear | fine | must be off | yes |
| Endless turn | 32-bit count | yes, without a travel limit. Works in 32-bit decimals: 0.004 deg error after 100 turns, 0.03 after 1000 (calculated) | same concern, not checked | not checked | 32-bit count, over 200,000 turns |
| Count while homing, for the check at the end of a run | yes | **no**: set to 0 when homing starts | no direct equivalent | no | yes |
| Position uncertain, per axis | yes | homed flag per axis, not cleared by a driver reset | shuts down | homed flag | yes |
| Moving and holding current | code switches it | yes, percent of current | yes | yes | yes |
| Notices drivers that lost their settings | does not apply | not found in its driver code | yes, checks each second, then shuts down | option exists, off by default | yes |
| Position with full steps resolution | exact count | 3 decimals: 1 um in mm, coarser than a step (0.16 um). Way around: count in steps | text | text | exact count |
| Axes moving independently | yes | one queue | mostly | one queue | yes |

**Choice: own firmware.** grblHAL would need changes in exactly the safety functions (silence stop, direction-aware switches, second switches, driver reset), written into a large code base, plus a new `stage.py` and `stand.py` around G-code. The own one needs no path planning: the fastest axis makes 3200 steps per second at 1/8 step (stage 0.5 mm/s), tilt 248, turn 333. Estimated size 600 to 900 lines. C rather than MicroPython, whose memory cleanup can pause the step timing.
What we lose: years of other people's testing. What limits the damage: slow axes, motors that stall before anything breaks (DevLog-006), hand switch in the 24 V, tests of the motion logic on the Mac.

**What it must do**
1. Four independent axes, each with the Tic's calls: target position, speed and ramps, halt, energize, exit safe start, go home, current, step size, position, flags, errors.
2. Switches read in the step interrupt before every step. A pressed switch stops steps toward it at once and marks the position uncertain; steps away are allowed. Turn: the notch blocks reverse motion only.
3. Homing as the Tic does it: to the switch, stop, 20 ms, back off slowly, zero at the release point, count readable until then. The slow speeds move from the Tic's memory into the config.
4. No "still here" from the program for 1 s: that axis brakes to a stop and keeps holding, as the Tic does by default. Hardware watchdog of the RP2040 for its own crashes; after a restart everything is off and uncertain.
5. After power-up: motors off, position uncertain, no motion before "exit safe start".
6. Text lines over USB with a checksum and a number, one status line for all four axes. USB serial number = the chip's own number. Refuse to run if board type and firmware do not match.

## 4. Fewer inputs, other boards

**Two switches in series on one input** (both NC): works and stays fail-safe, saves an input. Lost: which end was hit, so motion can no longer be blocked in one direction only, and the program must guess the way out from the last direction, which is gone after a restart. Not needed here.

| Board | Drivers, inputs | Price and stock seen 2026-12-30 | Fits |
|---|---|---|---|
| SKR Pico V1.0 | 4 x TMC2209, 6 as above | $39.85 (was 55.68), 10 in stock, free shipping from $59: https://us.biqu.equipment/products/btt-skr-pico-v1-0. **Search result only**; the maker's main shop refused our page request, so not retried. Date of the snippet unknown | yes |
| SKR Mini E3 V3.0 | 4 x TMC2209; X, Y, Z, E0 stops, power detect, two thermistor inputs [12] | $35.95, in stock, Houston: zyltech.com. Search result only, page refused | yes, but an STM32 chip: other firmware than the own board |
| Manta M5P | 5 sockets, drivers extra; four inputs named MIN1 to 4 | $61.81 without tax and shipping, 5 in stock (page, 3djake.com) | no: larger (137.5 x 95), dearer, drivers extra |
| Octopus V1.1 | 8 sockets, drivers extra | no US price seen | too large |
| Elecrow 4x FluidNC | 4 x TMC2209, 6 inputs, USB-C | $49.00, **out of stock** (page) | on paper yes; out of stock |

Newegg lists the SKR Pico at $65.48 and $107.67 from Hong Kong (search result).

## 5. Recommendation

Keep the four-Pololu version as it is. For the single-board version buy **one SKR Pico now** and write the firmware on it while the own board is designed and made. If the own board works, the SKR is the spare; if not, it is the controller.

**Parts list, one SKR Pico in place of four Tics**

| | Out | In |
|---|---|---|
| Boards | 4 x 34.95 = $139.80 | $39.85 (search result) |
| USB cables | 4 x 4.50 = $18.00 | one USB A to C data cable, not priced |
| Capacitors | 4, only a Canadian price known | none |
| Plugs | none | kit of 2.5 mm pitch plugs, $24.95, 73 in stock (page, https://www.adafruit.com/product/4423). Not needed if you have JST XH parts; crimping pliers extra |
| Fuse | none | 3 A fuse with holder in the + wire, not priced |
| Printed | second controller box, 8 M2 x 6 screws, 3 long M3 x 35 | one box for this board, its screws (hole size of the board to be measured) |

Saves **$117.95 before, $93.00 after the plug kit**, minus one USB cable, one fuse and shipping. For the own board these figures do not apply: its price comes with its design.
Independent of the board: six SS-01GL in place of SS-5GL. Price not settled: $2.29 in a search result, seller unknown.

**Boxes.** The board has the Pi's outline and holes, so the Pi tray's posts fit it. It does not fit the present box (inside 100 x 38 x 24). It needs about 90 x 64 for board and sockets, and about 15 mm more on both long sides for plugs and wires (estimate). The Pi tray already reaches over that width above the box, so the new box can sit under the whole tray; clearance to the stage, feet and turning module has to be checked again, and the list of refused poses rebuilt. Raspberry Pi: one USB port used instead of four.

**Resolution at 1/8 step, as now** (nothing to change in the config; the drivers smooth to 1/256 by themselves):

| Axis | Steps | One step |
|---|---|---|
| Stage, 0.5 mm per turn, gear 2:1 | 6400 per mm | 0.156 um |
| Tilt, 11.142857:1 | 49.52 per deg | 0.0202 deg |
| Turn, 5:1 | 22.22 per deg | 0.045 deg |

Finer steps down to 1/256 are possible later, but gears and micrometer limit the accuracy, not the step.

**Wiring, SKR Pico.** Plugs on the board are 2.54 mm pitch by the drawing and look like JST XH; XH is 2.5 mm, which fits up to 5 pins. The maker's papers do not name the series, nor what is in the box: check on arrival.

| From | On the board | Mating plug | Buy or in the box |
|---|---|---|---|
| Motor stage X, Y | X, Y: 4 pins | XHP-4 with crimp contacts | plug kit; motors come with bare leads (assumed) |
| Motor tilt | Z1: 4 pins (Z2 stays empty) | XHP-4 | same |
| Motor turn | E: 4 pins | XHP-4 | same |
| Switches X outer, Y outer, tilt home | X-, Y-, Z-STOP: 3 pins, pin 3 empty (5 V) | XHP-3 | plug kit |
| Switch turn home | E0-STOP: 3 pins, upright | XHP-3 | plug kit |
| Switches X inner, Y inner | THB, TH0: 2 pins, pin 1 GND | XHP-2 | plug kit |
| At each switch | solder lugs | soldered, heat shrink | |
| 24 V: supply, 2.1 mm jack, 3 A fuse, hand switch | POWER screw terminals, + is next to the board corner | bare wire with ferrule | jack and switch are on the list, fuse is new |
| Mac or Raspberry Pi | USB-C | USB A to C, data | buy |
| Jumpers | USB Power on, all four DIAG off, Boot off | | the Boot jumper is needed once for loading |

## 6. Work plan

Interfaces stay: `Stage` and `Stand` with the same methods, so `tile_run.py`, `splat_run.py` and `rig_server.py` do not change. A setting in `config/stage.yaml` chooses: `controller: pololu` (default) or `single_board`.

| Part | Files | Content | Waits for |
|---|---|---|---|
| A Protocol | new `firmware/PROTOCOL.md` | the text lines, flags with the Tic's bit values, errors | nothing; first, short |
| B Firmware | new `firmware/` (axis logic without hardware calls, pins, driver UART, USB, build file) | section 3. Axis logic also compiles on the Mac for tests. Needs the ARM compiler, not installed on this Mac (`gcc-arm-embedded` in Homebrew) | A |
| C Mac side | new `scripts/motor_board.py`; `stage.py`: `connect()`, `main()` list; `stand.py`: `connect()`, `main()` list; `config/stage.yaml`, `config/stand_drive.yaml`: controller, board number, homing speeds | one object per axis with the calls the code already makes on a Tic, including `settings`. Both connects share one serial port (`splat_run.py` opens stage and stand together). Translates the Tic's current codes to RMS | A |
| D Simulated board | `tests/simulators.py`, new `tests/test_motor_board.py`, parameters in `test_stage.py`, `test_stand.py` | the Mac build of B behind a fake serial port; same tests for both controllers, plus: silence, lost drivers, damaged line, wrong board | A, then B |
| E CAD | `cad_drive.py`, `cad_build.py`, `cad_motor_stand.py`, `config/params.yaml`, `check_assembly.py`, `check_motor_stand.py`, `plate_3mf.py` | one box as a variant beside the two; from the maker's STEP file. Hold until the outline of the own board is fixed: the SKR outline and holes for it would make one box serve both | own board outline |
| F Page and list | `config/purchase.json`, `cad_bom.py`, `export_web.py`, `web/src/story.js`, `model.js`, `roles.js` | choice Pololu / single board, wiring table, parts | E |
| G Raspberry Pi | `config/pi.yaml`, DevLog-007 | add `pyserial`, permission for the serial port in place of the Pololu rule | C |

`microsteps` stays 8 and `start()` checks stay: `motor_board.py` answers them from the config. A, then B, C and D side by side.

**Only the real board can show**
1. Reading of GPIO 26 and 27 as switches, and the contact quality of the switches.
2. Drivers silent without 24 V, and the reset flag after a short dropout.
3. The USB Power jumper together with 24 V; behavior when USB is pulled during a move.
4. Motor plug order, direction, currents measured, driver temperature in the closed box.
5. Torque at the same RMS current as the Tic; resonance; smoothness at small current settings.
6. Homing repeatability on both kinds of switch, the notch included.

**First bench test: bare board, one NEMA 11, one switch, nothing mounted**
1. No 24 V, no motor. Set USB Power, load the firmware (Boot jumper, Reset, copy the file). It must report all axes off and uncertain, supply low.
2. Bridge each of the six inputs to GND with a wire: exactly one flag changes each time. Never touch the 5 V pin.
3. 24 V on through the 3 A fuse, polarity checked with a meter, still no motor. All four drivers answer; supply low clears. Switch off and on: the reset must be noticed each time.
4. 24 V off, wait until a meter shows it is gone (the red LED does not tell, it also runs from USB), then plug in the motor at X. Holding current, then slow, then 3200 steps per second. Mark on the shaft: 1600 steps are one turn.
5. Switch by hand during motion: stops toward it, moves away. Home ten times, compare the counts.
6. Kill the Mac program in motion: stop within 1 s. Pull USB, then cut the 24 V: position uncertain both times.
7. Run 30 minutes at moving current, measure driver and motor temperature.
8. Same motor at Y, Z1, E. Only then the stage.

## Not verified
- No page of a US shop for the SKR Pico could be opened; price and stock are from search results.
- Whether plugs, jumpers and a USB cable are in the box; exact plug series; height with heat sink.
- Klipper and Marlin columns are from their documents and board files, not from use.
- Omron's minimum load is a reference value for a failure rate, not proof that an SS-5GL will fail.

## Sources, opened 2026-12-30
1. Schematic: https://github.com/bigtreetech/SKR-Pico/blob/master/Hardware/BTT%20SKR%20Pico%20V1.0-SCH.pdf
2. Pin and size drawings, same folder: `BTT SKR Pico V1.0-PIN.pdf`, `BTT SKR Pico V1.0-SIZE.pdf`
3. Manual `BTT SKR Pico V1.0 Instruction Manual.pdf` and `Klipper/README.md`, `Klipper/SKR Pico klipper.cfg`, same repository
4. CAD file: https://github.com/bigtreetech/SKR-Pico/blob/master/3D/BTT%20SKR%20Pico%20V1.0.step
5. grblHAL for RP2040, commit 1eb4abd2: https://github.com/grblHAL/RP2040, `boards/btt_skr_pico_10_map.h`, `driver.c`, `tmc_uart.c`
6. grblHAL core 840da3c5: https://github.com/grblHAL/core, `machine_limits.c`, `motion_control.c`, `settings.c`, `config.h`; motor plugin 9229617c: https://github.com/grblHAL/Plugins_motor
7. TMC2209 datasheet rev. 1.09, copy at https://github.com/janelia-arduino/TMC2209/tree/main/datasheet (the maker's own site did not answer): sections 3.4, 3.6, 5.1, 9, 17, 19, 20
8. Omron SS data sheet: https://omronfs.omron.com/en_US/ecb/products/pdf/en-ss.pdf, contact table and "Using Micro Loads"
9. Pololu Tic guide: https://www.pololu.com/docs/0J71/all
10. Klipper 57330fa0: https://github.com/Klipper3d/klipper, FAQ, Config_Reference, G-Codes, `manual_stepper.py`, `tmc.py`
11. Marlin bugfix-2.1.x 9d8e12d8: https://github.com/MarlinFirmware/Marlin, `pins_BTT_SKR_Pico.h`, `Configuration.h`
12. SKR Mini E3 V3.0 pin drawing: https://github.com/bigtreetech/BIGTREETECH-SKR-mini-E3
