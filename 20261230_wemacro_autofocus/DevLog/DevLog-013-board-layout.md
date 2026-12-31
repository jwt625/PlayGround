# DevLog-013: layout of our own controller board

2026-12-31. Layout of the board from DevLog-010 (circuit unchanged), in KiCad 10.0.9. Nothing uploaded, ordered or built. **Corrected the same day after a review: motor plug order, capacitor ground, 5 V converter position, 24 V sense (DevLog-016).**

- [x] Read the layout pages of both chips and JLCPCB's limits
- [x] Place all parts, route the critical nets by script
- [x] Route the rest, 0 open connections
- [x] KiCad design rule check: 0 errors
- [x] Board against `electronics/out/board.net`: 469 connections, no difference
- [x] Every copper layer and both faces looked at as pictures
- [x] Gerber, drill, parts and placement files
- [x] Makers' drawings: 24 V terminal, 5 V converter, protection array, USB socket, motor driver
- [x] A second reader checks the layout (DevLog-016)
- [ ] 1:1 print with the real parts on it
- [ ] Turn of every part in JLCPCB's preview
- [ ] Bench test on the first board (DevLog-010 section 9)

## 1. Files
| File | What |
|---|---|
| `electronics/layout.py` | builds the board from the netlist and the placement plan; `--check` compares, `--fab` writes the production files. Run it with KiCad's own Python |
| `electronics/kicad/wemacro_controller.kicad_pcb`, `.kicad_pro`, `.kicad_dru`, `fp-lib-table` | board, settings, extra rules, footprint libraries |
| `electronics/kicad/autorouted.csv` | the tracks of the slow signals |
| `electronics/kicad/router.cpp` | the small program that found them |
| `electronics/out/fab/` | Gerber, drill, `jlcpcb_parts.csv`, `jlcpcb_placement.csv`, one zip with Gerber and drill |
| `electronics/out/board_top.png`, `board_bottom.png` | bare board, drawn by KiCad. With parts: `board_3d_top.png`, `board_3d_motor_side.png`, `board_3d_usb_side.png` and `board_3d.step`, made by `electronics/render_3d.py` |

There is no KiCad schematic. The circuit lives in `board.py`, so "update from schematic" does not work in KiCad.

New tracks after a change: `layout.py --job job.txt`, then `c++ -O2 -std=c++17 -o router router.cpp`, `./router job.txt electronics/kicad/autorouted.csv 80`, then `layout.py`.

## 2. Rules used
JLCPCB limits, https://jlcpcb.com/capabilities/pcb-capabilities, read 2026-12-30; layer stack from https://jlcpcb.com/impedance.

| | JLCPCB, 4 layers, 1 oz outside | Here |
|---|---|---|
| Track, gap | 0.09, 0.09 | 0.2, 0.15 (USB 0.25, 0.15) |
| Via hole, diameter | 0.15, 0.25; under 0.45 diameter costs more | 0.3 with 0.5 or 0.6; under the chips 0.2 with 0.5 |
| Copper to routed edge | 0.2 | 0.3 |
| Hole to hole | vias 0.2, pads 0.45 | 0.25 as the rule |
| Plated part hole to inner copper | 0.3 | 0.3 |
| Unplated hole to copper | 0.2 | 0.2; USB socket 0.185, see section 5 |
| Text height, line | 1.0, 0.15 | 1.0, 0.15 |

Order as 1.6 mm, stack JLC04161H-7628, 1 oz outside, 0.5 oz inside.

## 3. How it is laid out
| Layer | Use |
|---|---|
| 1, top | all parts, motor tracks, sense resistors, USB, flash, crystal, ground |
| 2 | ground, no tracks and no cuts |
| 3 | 24 V over the drivers and the converter, 3.3 V under the RP2040 and the switches, ground at the rest |
| 4, bottom | slow signals, ground |

| Request of the data sheet | Done |
|---|---|
| Sense resistors close, own ground each (TMC2209 page 52 and 81) | copper area from pin to resistor, 1 mm; two vias of its own per resistor |
| 5VOUT capacitor, ground straight to the chip, no extra via (page 81) | 2 mm from the pin, ground to pin 7 and the die pad, cut off from the ground area |
| Ground pad with vias into a solid plane (page 81) | 25 vias of 0.2 per driver, free ground area on the bottom |
| 24 V filter close to the driver (page 81) | 100 nF at both supply pins with 4 vias each. The 100 uF stays about 12 mm away |
| Decoupling at the RP2040 (Hardware design with RP2040, page 8) | one 100 nF at each supply group, 1 uF at both regulator pins; 1.1 V as a ring inside the pads |
| Flash short and direct (page 9) | 12 to 21 mm, top only, no via |
| Crystal short (page 10) | 4 to 7 mm, no other track beside it on the top |
| USB pair 90 ohm over ground (page 11) | about 92 ohm (calculated, common formula, not measured); 71.9 and 72.5 mm, no via |

Motor tracks 0.5 mm, all on top, 0.25 mm for up to 1.4 mm at the chip. 0.5 mm carries about 1.4 A for 10 K (IPC-2221 formula), needed 0.45 A RMS, highest possible 0.96 A.

## 4. Changes from the placement plan
Outline, holes and all plugs are where the box expects them (read back from the finished file).
- Flash turned by 180 degrees and moved 3 mm, so its tracks do not cross. BOOT and RESET 1.4 mm to the right for it.
- 3.3 V regulator with its capacitors from (63, 44) to (61, 37), out of the way of the 24 V area.
- Capacitors of the 5 V converter moved directly to its pins; the surge diode turned towards the 24 V diode.
- USB resistors, crystal parts and RP2040 capacitors moved closer to their pins.
- Sense resistors 0.4 mm further apart, room for the motor tracks. EN resistors to the left of each driver.
- Test pads for 24 V and 5 V now on the right side at their source: no 24 V track across the logic. Printed VIN = 24 V after the fuse, VM = motor rail.
- After the review: converter U1 0.6 mm and diode D6 0.4 mm toward the motor plugs.

## 5. Checks
| Check | Result |
|---|---|
| `kicad-cli pcb drc`, all severities, run in the project folder | **0 errors, 0 unconnected, 54 warnings** |
| Netlist | 469 of 469, parts, values and footprints equal |
| Outline 85 x 56, holes 2.7 at the four places | equal to DevLog-010 section 1 |
| Plug centers x | 12.8, 25.9, 39.0, 52.1 / 11.2, 19.8, 29.7, 41.0, 52.5, 70.0; USB y 48.7; terminal y 6.0, plus at 3.5 |
| Copper | 695 vias; 85 x 56 mm |

Accepted, with reason:
- 54 warnings "silkscreen over the board edge": the printed outlines of the ten plugs and the 24 V terminal reach past the edge because the parts do. The maker cuts them off.
- Two extra rules in the `.kicad_dru` file relax a check. Without them it reports errors:
  - motor plugs next to each other and next to the screws: the plugs are 13.1 apart and 12.4 wide (JST drawing), so KiCad's safety margins overlap, the bodies do not. The box fixes these places.
  - USB socket: 0.185 instead of 0.2 between its own ground pad and its own peg hole, as in KiCad's footprint for this part.
- KiCad's default setting leaves five checks off (missing courtyard, footprint type, footprint filter, track not centered on via, tuning profile).

Found by the check on the way and fixed: one motor track per driver through ground vias, a short in the USB tracks at the RP2040, copper under the screws.

## 6. Footprints against the makers' drawings
Data sheets from LCSC for the exact part numbers, opened 2026-12-31.

| Part | Drawing | Result |
|---|---|---|
| 24 V terminal KF301-5.0-2P, C474881 | pitch 5.0, hole 1.2 +0.1, body 7.6 deep, **10.0 high** | fits (hole 1.3); under the 11.5 of the converter. The side of the wires must be seen in the preview: the part also fits turned by 180 degrees |
| 5 V converter YLPTEC K7805M-1000R3, C5369649 | pins 2.54 apart, 1 in, 2 ground, 3 out; hole 1.0; body 11.6 x 8.0 x 10.4, pins 2.3 from the near side | fits. 1.0 to the capacitors in front, 0.4 with the largest bodies |
| SRV05-4, C7420376 (R+O) | 1, 3, 4, 6 signals, 2 ground, 5 supply; SOT-23-6 | agrees |
| USB socket HC-TYPE-C-16P-01A, C2894897 | pin names, pad rows, pegs | agrees within 0.15. Its front stands 0.7 past the board edge. The drawing assumes a 0.8 board; pegs are 0.9 long, so they do not come through 1.6 |
| TMC2209 die pad | 3.6 to 3.8 | pad 3.75, fits |
| JST XH plugs | pitch 2.5, body width 12.4 for 4 pins, board 1.6 | agrees; reach over the edge from the KiCad footprint |

## 7. Still to check before anyone orders
1. Everything open in DevLog-010 section 8: motor plug order on the bench, switches, prices.
2. Part turns. `jlcpcb_placement.csv` holds KiCad's angles; JLCPCB's zero angle differs for some parts. Look at every chip, diode, LED, large capacitor and plug in the preview. For plugs, terminal and converter the position is the middle of the pins, for all others KiCad's origin.
3. 1:1 print: terminal, converter, USB socket.
4. The vias in the die pads are open. Ask whether JLCPCB wants them filled (extra cost, not looked up).
5. Heat, USB signal and noise on the 24 V sense line (long track, its capacitor sits at the divider) are not simulated or measured.
6. Read by a second reviewer 2026-12-31, DevLog-016.

## Notes
- 2026-12-30: Freerouting 2.6.0 needs a newer Java than the installed 23. Version 2.1.0 ran without a window but stopped improving with about 41 connections open. It is not used; it also asked its server for a newer version once, no board data involved as far as its log shows.
- 2026-12-31: replaced by a small grid router (0.05 mm, two layers) that raises the cost of contested places until no two tracks meet: 75 vias, 960 mm, done in seconds. KiCad's check is the judge, not the router.
- 2026-12-31: first version had the EN tracks across the bottom copper of the drivers. Moving the EN resistors to the left freed it.
- 2026-12-31: no error found in the circuit. Wrong: the review found the motor plug order, the calculation the 24 V sense.

## Sources
TMC2209 data sheet 1.09, pages 52, 81, 82, 83 and following. "Hardware design with RP2040", printed pages 8 to 11. JLCPCB pages in section 2. LCSC data sheets by part number in section 6.
