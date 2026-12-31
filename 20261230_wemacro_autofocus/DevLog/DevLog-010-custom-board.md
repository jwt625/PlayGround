# DevLog-010: our own controller board for four motors

2026-12-30. Design of one board, made and assembled by JLCPCB, as an alternative to four Pololu Tic T500 (DevLog-004, DevLog-006). The BIGTREETECH SKR Pico V1.0 is the bench stand-in (DevLog-009). Nothing ordered, uploaded or built.

## 1. For the box: outline, holes, connector sides (fixed 2026-12-30)
Same outline, holes and sides as the SKR Pico V1.0, so one printed box serves both boards.
Frame: seen from the top, x along the 85 side, y along the 56 side, motor plugs at y = 56, USB at x = 85. mm.

| Item | Value | Basis |
|---|---|---|
| Outline | 85 x 56, corner radius 3 | SKR size drawing; radius chosen |
| Holes | 4 x 2.7, for M2.5, at (3.5, 3.5) (61.5, 3.5) (3.5, 52.5) (61.5, 52.5); keep 6 dia free | hole positions and diameter read from the maker's STEP file |
| Thickness | 1.6 | chosen |
| Motor plugs, edge y = 56 | JST XH 4-pin lying, centers x = 12.8 turn, 25.9 stage X, 39.0 stage Y, 52.1 tilt | SKR drawing, +/-0.1 |
| Switch plugs, edge y = 0 | JST XH lying, centers x = 11.2 X inner, 19.8 Y inner (2-pin); 29.7 X outer, 41.0 Y outer, 52.5 tilt (3-pin); 70.0 turn (3-pin) | SKR drawing; **turn differs**: on the SKR it stands upright inside the board at about (54, 12.5) |
| USB-C, edge x = 85 | center y = 48.7 | SKR drawing |
| 24 V screw terminal, edge x = 85 | wires enter from +x, center y = 6.0; + is the lower one, y = 3.5 | SKR drawing 5.6; moved 0.4 to fit |
| Plugs reach over the edge | 4.1 at y = 0 and y = 56 (own board), 3.8 to 4.1 (SKR). Mating plug and wire bend come on top, not measured | KiCad footprint, SKR drawing |
| Height above the top face | own board 11.5 at the 5 V converter near (72, 28.6); SKR 10.1 without its heat sink. The height of the 24 V terminal (KF301) could not be read from a drawing: check that it is under 11.5 | converter data sheet 10.4 plus 1 chosen; DevLog-009 |
| Below the board | leave 5 (solder pins up to 3.8 on the SKR) | DevLog-009 |

For one box:
- Slot in the wall at y = 0 from x = 6 to 76, in the wall at y = 56 from x = 5 to 60, open at the top so the SKR's upright turn plug can also leave there.
- Vents above the drivers, y = 34 to 46. Allow 12 above the board, more if the SKR gets a heat sink (measure it).
- The present box is 100 x 38 inside, so it must become deeper: at least 58 plus the plugs. The middle lid post is in the way of a board there.

## 2. State
**Superseded 2026-12-31: the layout is done (DevLog-013), reviewed and corrected (DevLog-016). The table shows 2026-12-30.**

| | |
|---|---|
| Done | circuit with every pin decided, parts list with prices, KiCad netlist, placement plan, checks |
| **Not done** | **the layout: no tracks, copper areas or production files. The board cannot be ordered yet** |
| Why | KiCad is not installed here and installing it needs Wentao's yes. Without its design rule check a layout could not be verified |
| Next | install KiCad, import `electronics/out/board.net`, place after `placement_plan.csv`, route on 4 layers, both KiCad checks, review list in section 8 |

Files: `electronics/board.py` holds everything (circuit, parts, placement, checks); `uv run electronics/board.py` rewrites `electronics/out/`: `board.net`, `bom_jlcpcb.csv`, `pin_table.csv` (every chip pin, its net and partners), `placement_plan.csv`, `placement_plan.svg`. `parts_list.csv` (prices and stock seen 2026-12-30) is not rewritten.

## 3. Blocks
```
24 V supply - hand switch - terminal - fuse - diode - +24 V motor rail - 4 x TMC2209 - 4 motor plugs
                                         |              |  clamp, 4 x 100 uF
                                 24 V sense, LED        5 V converter - diode -+
                                 (GPIO 29)                       USB-C - diode -+- 3.3 V - RP2040, flash, crystal
                                                                                        |- driver logic pins
6 switch plugs - 2.2 kohm to 3.3 V, clamp, 1 kohm + 100 nF - RP2040 ------ one serial line, STEP, DIR, EN - TMC2209
```

| Power | What happens |
|---|---|
| USB only | RP2040 runs and reports 24 V missing. Drivers have no motor supply. The USB diode feeds 5 V, the converter's diode keeps it out of the 24 V side |
| 24 V only | Board runs, motors stay off until a program speaks to it. No current into the Mac or the Pi |
| Hand switch opened in motion | The sense point sits before the diode, so it falls at once while the capacitors still hold the drivers. Firmware switches EN off, position uncertain, all driver settings written again later |
| 24 V comes back unnoticed | VREF is on GND, so a driver with its default settings gives almost no current (I_scale_analog is 1 by default). Open, as on the SKR Pico, it would be about 0.7 A RMS here (calculated) |
| Reset, boot, crash | 10 kohm to 3.3 V on every EN: motors off by default. At least 2.75 V against the RP2040's own 50 kohm pull-down, needed 2.31 V. The SKR's 20 kohm would give 2.36 V |
| 24 V wires reversed | Diode blocks. Two small diodes protect GPIO 29 and the LED |

## 4. Choices
| Choice | Why |
|---|---|
| TMC2209, UART | same driver as the bench board, so one firmware. 0.45 A RMS is a third of its 1.4 A guideline |
| RP2040 on the board, not a Pico module | The module would be the lower risk (flash, crystal, USB, 3.3 V already proven), but it does not bring out GPIO 25 (tilt switch) and GPIO 29 (24 V sense), has Micro-USB, and is taller. It would break the shared pin map and the shared box. The circuit follows Raspberry Pi's published minimal design, same flash and crystal |
| 5 V converter as a finished module, 8 to 36 V in | no switching layout of our own. Load under 0.2 A of its 1 A (estimate) |
| 0.22 ohm sense resistors | DevLog-009. See table below. **The firmware must know which board it is on**: settings made for 0.22 ohm would give 1.85 times the current on the SKR's 0.11 ohm |
| Board mark on GPIO 22 | 10 kohm to 3.3 V here. On the SKR this pin is open or pulled low, so with the internal pull-down on: high = own board. Not tried on an SKR |
| JST XH plugs | same cables as the SKR. They snap by friction and have no latch: tie the cables in the box |
| Switch plugs with 3 pins | signal, GND, **open**. The SKR has 5 V there |
| 2 A resettable fuse | rated 48 V. Trips at 4 A, so our 2.5 A supply will not trip it; the supply's own limit is the protection, the fuse is for a stronger supply |
| 24 V clamp SMBJ24A | takes small surges only: 38.9 V at 15 A, driver limit 33 V. The four 100 uF capacitors do the main work against the spike of the hand switch |
| 4 layers | ground plane under drivers and USB; heat |
| One light each for 24 V, 5 V, 3.3 V, firmware (GPIO 17); 8 test pads; debug pins; BOOT and RESET buttons | bring-up |

**Pin map**: as DevLog-009 section 1, all of it, plus GPIO 29 = 24 V sense (2.18 V at 24 V), 22 = board mark, 17 = light.

**For the firmware**
- Clear I_scale_analog in every driver before EN, or there is no torque.
- Current setting for 0.22 ohm, I = (CS + 1) / 32 x V / 0.24 / 1.414, V = 0.18 fine, 0.325 coarse (data sheet section 9):

| | A RMS | fine range | coarse range |
|---|---|---|---|
| Stage, tilt, as with the Tic | 0.448 | 26 | 14 |
| Turn, as with the Tic | 0.243 | 14 | 7 |
| Hold | 0.123 | 6 | 3 |
| Highest possible | | 0.53 A | 0.96 A |

## 5. Power and heat (calculated, not measured)
Coil resistance 9.2 and 30 ohm from the motor drawings. Driver loss 1.43 W per A2, from the data sheet's 1.4 W at 1.0 A and 2.8 W at 1.4 A, plus 0.18 W idle.

| | As with the Tic | Motors at their full rating |
|---|---|---|
| Motors, all four at once | 14.6 W | 34 W |
| 24 V current, supply 2.5 A | about 0.7 A | about 1.6 A |
| Loss per driver, stage or tilt | 0.47 W | 0.82 W |
| Driver chip above the board around it, 30 K/W | 14 K | 25 K |
| Board above the air, all sources, 2.2 and 3.8 W | about 23 K | about 40 K |

30 K/W is for a 70 x 133 mm test board; ours is smaller, which is why the board's own rise is listed on top (assumed 10 W per m2 K over both faces). A closed box adds more: vents. Limit 125 C. Copper: all four layers under each driver, at least 9 vias in the pad, solid ground planes to the board edge.

## 6. Cost
Prices from a public copy of the JLCPCB parts data, 2026-12-30. 35 kinds of parts (34 since 2026-12-31, one basic fewer): 19 basic, 3 preferred, 13 extended (8 surface, 5 through hole). All were in stock, the crystal lowest with 1136.

| Order of 5 boards, 2 of them assembled | USD | Basis |
|---|---|---|
| 5 bare boards, 4 layers, under 100 x 100 | 7 | "from $7" on a JLCPCB page without a date |
| Parts for 2 boards | 42.30 | seen; without spare parts JLCPCB may add |
| Setup and stencil | 9.71 | JLCPCB fee page |
| Loading of extended parts, 3.07 each | 25 to 40 | 8 or all 13 |
| Soldering, 886 surface and 74 through-hole joints, hand labor | 6.21 | fee page |
| **Goods** | **90 to 105** | |
| Shipping | 20 to 30 | **estimate, no price seen** |
| US duty, collected with the order | 32 to 37 | **estimate**: "about 35 %" is the low end on JLCPCB's page; it goes to 92.5 %, and new rates start 2026-12-31 |
| **Total** | **about 140 to 170** | two working boards; plugs, crimps, sales tax not included |

| Way to drive four motors | First set | Second set |
|---|---|---|
| Four Pololu Tic T500 | 139.80 | 139.80 |
| SKR Pico | 34 to 40 (DevLog-009, search results) | same |
| Own board | 140 to 170 | included; three bare boards left over |

So the own board does not save money for one rig, and the SKR Pico does the same job for about a quarter. A mistake in the first board costs the order again. What the own board adds: safe restart, 24 V sense, protection against reversed wires, better current range, no 5 V on the switch plugs.
Recommendation: build the firmware on an SKR Pico first, order the own board after that works.

## 7. Checks, 2026-12-30
| Check | Result |
|---|---|
| RP2040 pins against the tables of its data sheet, by program | 57 of 57 |
| TMC2209 pins against its table, revision 1.09 | 23 by program, 6 read by eye, 29 of 29 |
| Flash, 3.3 V regulator, protection array, 5 V converter | read by eye. The array and the converter from another maker's sheet of the same type |
| Pin numbers against the pads of the KiCad footprints | all agree, test pads not compared |
| Electrical rule check (SKiDL) | 0 errors, 0 warnings. Motor supply, 5 V and ground are declared as fed, because the tool cannot see through a plug or diode |
| Netlist file against the circuit | 469 connections, identical |
| Pin map, addresses, switch pins typed a second time and compared | agree |
| Placement: overlap, board edge, 2.9 mm around the screws | no finding |

**Second reading by a fresh reviewer.** No wrong pin found. Corrected after it:
1. 24 V terminal 14.1 high, over the height given to the box: lower type.
2. Reversed wires would have pulled GPIO 29 and the 24 V light negative: two diodes added.
3. Restart of a driver with default settings at about 0.69 A: VREF to GND.
4. Placement: charge pump capacitors and crystal turned, USB resistors, one 3.3 V capacitor and the converter's capacitors moved closer.

Left as is: the 100 uF capacitors sit about 12 mm from the supply pins, so the 24 V needs a solid area with several vias. Changes after the reading were checked by the program only.

## 8. Before anyone orders
1. Layout by someone who has KiCad, along the data sheet's layout pages: sense resistors, 5 V capacitor of the driver, ground pad.
2. Print the finished board 1:1 and lay the real plugs on it. Footprints not proven for the exact part: 24 V terminal (height, side of the wires), 5 V converter (pins, body), driver pad (footprint 3.75, chip 3.7), USB socket against the board edge.
3. Read the drawings of the exact makers behind C474881, C5369649, C7420376.
4. Turn of every chip, diode, LED and capacitor in JLCPCB's preview.
5. Motor plug order: from the SKR drawing, coil A on pins 1 and 2, coil B on 3 and 4 (corrected 2026-12-31, DevLog-016). Prove it on the SKR with one motor.
6. Switches: SS-01GL instead of SS-5GL (DevLog-009). This input gives 1.5 mA at 3.3 V; Omron asks 1 mA at 5 V, so the power is met, the voltage is not.
7. Prices, shipping and duty in the real quote.

## 9. First board, step by step
Stop at the first step that does not match.
1. Look at it under the microscope: chip turn, bridges, plug pins. Meter: no short from 24 V, 5 V, 3.3 V, 1.1 V to ground.
2. No motor, no USB. Lab supply 24 V, limit 0.1 A. Expect three lights, test pads 24 V (less the diode), about 4.7 V, 3.3 V, 1.1 V. Expected current under 0.08 A (estimate).
3. Off. Swap the two wires, limit 0.05 A: under 5 mA, no light. Swap back.
4. Only USB: 3.3 V light on, the other two off, no voltage at the 24 V terminal. Hold BOOT, press RESET: it shows up as a drive. Load the firmware.
5. USB and 24 V: 24 V sense right, board mark high, all four drivers answer. Bridge each switch input to GND: exactly one changes.
6. Open the 24 V: loss reported, EN high on all four. Close: the reset of the drivers is noticed.
7. All off, wait for the 24 V light to go out and measure the motor rail at its test pad. Plug in one motor, limit 0.5 A. Hold at 0.12 A, then 0.45 A RMS, measure the coil current.
8. The same at the other three plugs. Then 30 minutes with all four at moving current in the closed box, driver temperature under 85 C (chosen).
9. Only then the bench test of DevLog-009 and the stage.

## Not verified
- Nothing has been built. No simulation was made; ringing when the hand switch closes and the temperature in the box are open.
- That GPIO 26 and 27 read switches on the SKR Pico, and that its GPIO 22 reads low.
- Heights and footprints named in section 8; shipping price; duty on this order; date of the $7 board price.

## Sources, opened 2026-12-30
1. SKR Pico drawings, schematic, CAD file: https://github.com/bigtreetech/SKR-Pico. The repository has no license, so nothing was copied: only pin numbers, plug order and outline are matched.
2. TMC2209 data sheet 1.09: https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf, read from the copy at web.archive.org
3. RP2040 data sheet and "Hardware design with RP2040": https://datasheets.raspberrypi.com
4. Pico module: https://datasheets.raspberrypi.com/pico/pico-datasheet.pdf
5. 5 V converter, Mornsun K78xxM-1000R3: https://static.chipdip.ru/lib/386/DOC014386130.pdf
6. ME6211: https://static.chipdip.ru/lib/463/DOC043463792.pdf; SRV05-4: https://www.onsemi.com/pdf/datasheet/srv05-4-d.pdf; W25Q128JV: winbond.com, revision F
7. Omron SS: https://omronfs.omron.com/en_US/ecb/products/pdf/en-ss.pdf
8. Motors: https://www.stepperonline.co.uk/download/11HS20-0674S.pdf, .../14HS10-0404S.pdf
9. Parts, stock, price: https://jlcsearch.tscircuit.com; part pages linked in `parts_list.csv`, not opened one by one
10. Fees: https://jlcpcb.com/help/article/pcb-assembly-price; limits: https://jlcpcb.com/capabilities/pcb-assembly-capabilities; duty: https://jlcpcb.com/help/article/us-tariff-policy-faq
11. KiCad footprints: https://gitlab.com/kicad/libraries/kicad-footprints
