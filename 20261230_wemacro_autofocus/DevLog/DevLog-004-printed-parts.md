# DevLog-004: printed parts for the motorized stage and the module stand

Date: 2026-12-30. Status: designed, checked in CAD, sliced. Nothing printed, no part measured on the real rig. Author: Claude, at Wentao Jiang's request.

## Notes for anyone using the files
- Units mm, Z up, Z = 0 is the base plate top, origin on the lens axis, +Y toward the operator.
- Turn rides on tilt: `turn` has parent `tilt`, `slide` has parent `turn`. Tilt axis is at Z 116, Y +15.3.
- `cad/motions.json` has `gears`, `homing` and `sequence` (64 checked steps: parts, direction, stage position).
- Stage screws: each pair of M4 screws is only reachable with the lower axis at one end. Y = -12.5 opens the two at +Y, Y = +12.5 the two at -Y.
- `cad/bought/stage_middle.stl` (vendor shape) is not reported watertight by trimesh. The clash checker accepts it as a closed solid.

- New ids 2026-12-30 after the review: `switch_in_x`, `switch_in_y`, `front_stop_qsfp`, `front_stop_osfp`, `board_stop`, each with `_screw_1`, `_screw_2`, `_nut_1`, `_nut_2`. No id was removed or renamed.

## Changes 2026-12-30, evening: captured nuts, Raspberry Pi, hand switch
Decided by Wentao: nuts instead of heat-set inserts at the carrier locks, Raspberry Pi at the rig. The version before is in `outputs/backup/manual_version_20261230_1810.zip`.

| Place | Before | Now |
|---|---|---|
| Carrier lock, turntable and sample plate | Heat-set insert; it overlapped the OSFP carrier by 1.6 mm3 | DIN 985 M3 lock nut, 4.0 high, dropped into a slot from above. Tightening pulls it into at least 2.9 (turntable) or 5.0 mm (sample plate) of plastic. Set screws M3 x 8 and M3 x 10 |
| Motor pinions | M3 set screw cut into the plastic | Plain M3 nut in a pocket open toward the motor, M3 x 6 set screw on the motor shaft flat. The plain body under the teeth holds it. Key reaches it at 20 of 36 motor angles |
| Lid posts | Little plastic around the insert, 4.0 hole | 1.9 mm around the insert, 4.2 hole, 7.2 deep for a 5.7 insert |
| Lid of the controller box | Plain lid | Raspberry Pi tray and cover, on the same three screws |
| 24 V supply | No switch | Toggle switch at the operator's end of the box, which is 35 mm longer |
| Print plates | 4 | 5; plate 5 is the Raspberry Pi tray and cover |

**Correction later the same evening: the turning knob gear hit the inner end switch.** Both axes, both versions, once per turn, stage travel -11.4 to +2.7 mm. Found on the assembly page. The gear hub has two clamp ears; they reach 13.95 mm from the shaft, their nut 14.2, but the head of the inner switch's second screw began at 11.8.

| | Before | Now |
|---|---|---|
| Inner switch, sideways from the shaft | 18.3 mm | 26.5 mm. The lever still meets the flat gear face; along the travel nothing moved, so the switching point is the same |
| Ears, gear screw and nut against switch, its screws and nuts | 7.70 mm3 (gear) and 5.43 mm3 (its screw) inside screw 2; 0.12 mm3 inside the switch body | No contact. Nearest part is the motor clamp at 1.07 mm, at every angle, full travel, switches at both ends of their slots |
| Pinion with its nut and set screw | not checked over the turn | 1.01 mm to the clamp, nut and set screw 0.95 mm to the gear teeth that run past them |
| Motor clamp opening | 119 | 119.5, so that the pinion has 1 mm |

Why the check missed it: `travel` samples 9 stage positions, and every overlap between a gear and a switch was accepted because the lever is pressed on purpose. Now only the lever may meet the gear face. The new check `turning` first turns every part into the space it sweeps, which holds for every angle, every 0.25 mm of travel; then the real shapes every 5 degrees of the knob (3625 positions), and the teeth every degree.

**Capacitors.** One 100 uF, 50 V electrolytic (Panasonic ECA-1HM101, 8 x 11.5 mm) at the motor power terminals of each driver, lying between two ribs in the box. Switching on through long wires can put a spike on the driver, limit 35 V [6]. Stripe to GND, leads as short as they go. New ids `cap_1`, `cap_2`.

**Never plug or unplug a motor with the 24 V on.** It can destroy the driver [7]. Switch off first and wait a moment: the capacitors must empty.

Print first, on scrap: the 4.2 mm insert hole (inserts and printers differ), the lock nut slot and the pinion with its nut. Heat the insert slowly and stop when it is level with the plastic.

Ids: removed `controller_lid`, `turntable_insert`, `sample_plate_insert_1/2`. New `turntable_lock_nut`, `sample_plate_lock_nut_1/2`, `pinion_x_nut`, `pinion_y_nut`, `pi_box`, `pi_board`, `pi_cover`, `pi_screw_1..4`, `pi_cover_nut_1..3`, `pi_cover_screw_1..3`, `power_switch`, `switch_cover`, `switch_cover_screw_1/2`. The files `cad/printed/controller_lid.*` and `cad/bought/setscrew_m3x5.stl` are old and not used.

**Raspberry Pi tray.** Card end open toward the operator, USB end toward the rear, window at the USB-C side, vents, three places for cable ties. The board stands on 6.5 mm posts. To open the box below, take out the four board screws first.

**24 V hand switch, NKK S1A (20 A at 30 V DC).** In the + wire between the 24 V supply and all motor drivers. It cuts motor power only; the Raspberry Pi keeps its own 5 V supply. USB still powers the driver logic, so the step count can look valid although the motors were off: always home again after using it. The software STOP does not replace it. Not checked: inrush current of the drivers when switching on.

## Independent review, 2026-12-30
A second agent checked the parts. Mesh, travel, tilt axis and screw counts were confirmed. Faults found and what changed:

| Fault | Change | Check |
|---|---|---|
| Modules could slide forward. "Stop at both ends" was wrong | Screwed front stop on the QSFP and OSFP carriers. It meets the lowest 2 mm of the front face, with a low middle for fibers and pull tab. Range from the hard stop: QSFP 62 to 71, OSFP 84 to 98 mm. A bridge over the rear lip, below the board, holds the rear down | 0.5 mm push along each axis, both ways: always runs into a rigid part, spring wall not counted |
| Bare board had one end stop and nothing holding it down | Adjustable rear stop for boards 46 to 78 long. Both jaws lean 0.16 mm over the board edge. They rise 0.6 above the board | Same push test, with a 20 x 62 board |
| M4 nuts under the adapter could fall out. Two of the four have no base plate below them | Nuts slide in from the middle window and drop 0.8 into a seat. Screws are now M4 x 12 | Loose nut cannot slide back; screw reaches 4.4 mm past its top; assembly paths clear |
| No protection at the inner end. The gear meets the motor plate 1.0 mm past it | Second SS-5GL per axis, pressed by the inner gear face at -11.5 | Fits, clear over full travel |
| Clamp wall opposite the jaw could split along its layers | Jaw now presses 2.9 instead of 9.3 mm above the root. New 7.5 thick gusset in front of the block | Estimate at 150 N, wall alone without gusset: bending stress falls from 28 to 9 MPa. Not tested |
| M5 x 25 ended level with the lock nut | M5 x 30, about 5 mm past the nut, deeper bore | Clear |
| M2.5 x 6 could bottom out | M2.5 x 5: 2 mm of thread in the motor, 1 mm left at the assumed 3 mm depth | Depth still to be measured |
| Pitch marked as an estimate | 0.5 mm is on the vendor page | `config/params.yaml` corrected |

The gear hub's screw lug was shortened to clear the inner switch.

## Switch wiring
The Tic T500 takes one switch per direction on TX and RX. Both pins are always pulled up [5]. Same wiring for each axis:

| Switch | COM | NC | Tic setting |
|---|---|---|---|
| Outer (homing, micrometer drawn back) | GND | TX | Limit switch reverse, active high |
| Inner (`switch_in`) | GND | RX | Limit switch forward, active high |

- Normally closed contact: a broken wire reads as "at the limit" and stops the motor.
- Leave NO unconnected. These pins are then not free for serial; use USB.
- Before connecting the motor, press each switch by hand and check the direction in Tic Control Center. If the motor runs the wrong way, use the invert setting; do not swap the switches.
- The switches only work once these pin settings are stored in each Tic. A switch stops one direction only.

## First check on the real stage: spring return
Neither the vendor's 3D file nor its page shows a return spring. The spindle can only push.
1. Before fitting the clamps, wind each micrometer out by hand. Does the plate follow, over the full 25 mm?
2. Repeat with about 0.5 kg on top and with the stage tipped slightly against the motion.
3. If it follows, continue. If not, do not motorize yet: homing would back the spindle away from a plate that stays behind.

Fallback, described only, not drawn: two equal extension springs per axis, one on each side of the micrometer, pulling the moving plate toward the micrometer block. One end hooks to the motor clamp, the other to an M4 screw or printed hook on the moving plate. They must stretch 25 mm and still pull at the shortest length. Force and hook places depend on the measured friction. The springs add to the motor load in the torque formula.

## Test pieces, print these first
Added 2026-12-30. `cad/test_pieces/test_plate_manual.3mf`: 5 pieces, 1 h 5 min, 18 g (sliced, not printed). Single files in `cad/test_pieces/manual/`. All are cut out of the real parts; only the plate with two pins is new and holds the gears at their real distance. Rebuild: `uv run python scripts/test_pieces.py ../20261228_objective_cover/cad/drop_in_cover_plate.3mf`. Same filament and settings as the real parts. The motorized version has its own plate, DevLog-006.

| Piece | Try | Pass | If not |
|---|---|---|---|
| Lid post four times, holes 4.0, 4.1, 4.2, 4.3 mm (1 to 4 grooves) | Heat-set insert into each. Needs 4 inserts, one more than the parts list | Goes in straight, level with the plastic, post not split or bulged. Then an M3 screw turned tight does not pull it out or spin it | Take the size that passes, change the 4.2 hole |
| Corner of the turntable | M3 lock nut dropped into the slot, M3 x 8 set screw from outside | Nut drops in by hand or with a light push, does not turn, screw pulls it against the plastic and the corner does not crack | Slot 0.1 wider or narrower |
| Short pinion | M3 nut in its pocket, M3 x 6 set screw, pushed on the real motor shaft | Slides on by hand without wobble; set screw tight on the flat, pinion cannot be turned on the shaft by hand | Bore or pocket 0.1 to 0.2 larger |
| Short gear and short pinion on the plate with two pins | Turn the gear once around by hand | Runs all the way without a tight spot. A little free play is felt; 0.13 mm is drawn between the teeth, the pins add up to 0.2 | Binds: raise the gear thinning in `config/params.yaml`. |

The grip of the motor clamp is not on the plate: a piece with the real wall, gusset and jaw is not small. Print one whole clamp with its jaw first and try it on the micrometer block.

## TODO
- [ ] Check spring return first (above)
- [x] Parts, plates, parts list, checks
- [ ] Measure the items under "Measure first", update `config/params.yaml`, rebuild
- [ ] Print the test pieces (above), then one clamp, one gear pair and one carrier
- [ ] Try clamp grip and backlash on the real stage

## Files
`config/params.yaml` holds every dimension with its basis. Rebuild in this order:

    uv run python scripts/cad_build.py
    uv run python scripts/cad_bom.py
    uv run python scripts/check_assembly.py parts travel stand limits mesh optics rig shifted order keys nuts hold turning
    uv run python scripts/plate_3mf.py ../20261228_objective_cover/cad/drop_in_cover_plate.3mf

## Design choices
| Part | Choice | Reason |
|---|---|---|
| Adapter plate | 12 thick, slotted 1/4-20 holes, M4 nuts held in side slots | Stage counterbores open upward, so its screws go down. The thickness clears the lower gear |
| Gears | Module 1, 40 teeth on the knob, 20 on the motor, 0.10 thinning per gear, 0.10 extra center distance | Printable teeth, about 1.1 um of free play at the stage |
| Pinion | 35 long, gear 8 wide | The knob moves 25 mm along its axis, the motor does not |
| Knob gear | Split hub with one M3 screw | No change to the micrometer |
| Motor clamp | Grips the vendor micrometer block, motor beside and slightly below. Same part on both axes | Keeps the stage lock knob free |
| End switches | Two Omron SS-5GL per axis on slotted holes, pressed by the gear faces | Slots give +/-1.5 mm |
| Module stand | Tilt between two cheeks, 4 mm stop pin at 0/35/45/55, two M4 lock screws. Turntable with eight ball stops and two rim clamps | Pin sets the angle, screws carry the load |
| Carriers | QSFP, OSFP, bare board, chip. Dovetail fits turntable and sample plate | One holder for both lenses |
| Module grip | Fixed wall and a 1.2 mm spring wall on the shell sides, rear posts, screwed front stop, bridge over the rear lip | Nothing on card edge, board top, fibers or wire bonds |

Rejected:
- Turntable under the tilt: with the camera looking straight down it only rotates the picture.
- Motor in line outside the knob: long overhang. Motor directly beside the block: hits the stage.
- Knob gear in two halves: more screws, worse tooth alignment at the joint.
- Trunnions on the sides of the tilt axis: in the way of the lens barrel.

## Torque
    T_knob = F p / (2 pi eta_screw)
    margin = 2 eta_gear T_motor(speed) / T_knob

F is the stage spring load plus friction, p the micrometer pitch (0.5 mm, vendor page). Motor holding torque is 0.12 N m [1]. Example with assumed values: half of holding torque, eta_gear 0.9, eta_screw 0.2 allows F of about 270 N. The spring load is unknown, so there is no confirmed margin.

## Check results
Log: `logs/check_assembly_20261230_1934.log` (not in git).

| Check | Result |
|---|---|
| 22 printed part files | Watertight, one body each, fit 180 x 180 x 180 |
| Thinnest wall (sampled, lowest 0.5 percent) | 0.8 board jaw, 0.9 rim clamp and QSFP carrier, about 0.95 gear tips and motor clamp. About two 0.4 lines |
| XY travel, 9 positions, both setups | No overlap |
| Everything that turns, all angles (`turning`) | See the correction above |
| Gear mesh, 5 positions per axis | No overlap, flank gap 0.13, full 8 mm width engaged |
| Rail, brackets, feet, lens, ring light | No overlap over travel. Smallest: motor clamp 0.5 above the base plate, box 2.4 from a foot screw whose position is known to +/-4 |
| 100 mm ring light at 10x | At least 38 mm above the parts |
| Assembly order, 64 steps | Every path clear |
| Hex key room, 50 mm straight key | Clear on all socket head, button and flat screws. Knob gear screw needs the knob turned (free at 6 of 12 angles). Set screws of the carrier locks and motor pinions: free, see `nuts` |
| Captured nuts and lid posts (`nuts`) | Every nut seats on plastic, thread fully engaged, no overlap with a carrier |
| Cable room, plugs of the Raspberry Pi, drivers and switch | Nearest 10.3 mm |
| Stand moved +/-6 in its slots | Clear |
| Slicing | No warnings, no supports |

Limits that remain:
- OSFP carrier at 55 degrees: do not use the last 10 to 22 mm of slide with the long end down. It meets the stage top, stand base or lower motor. The longer carrier for the front stop cost 9 mm. Free slide is -37 to +15 at turn 0, -37 to +18 at turn 45, -21 to +37 at turn 180. QSFP-DD is free at all sampled positions.
- MP-E barrel (62 mm assumed): with the long end pointing up at the lens (turn 0 or 180) at 55 degrees it touches the module, OSFP already at 3x, QSFP-DD at 3x to 5x depending on slide. OSFP also touches at 45 degrees, turn 180, slide +18, 5x.
- Turn 90 keeps at least 21 mm at every tilt and magnification. For the corner view at turn 45, the smallest gaps at 5x are 11 (OSFP) and 12.3 (QSFP-DD) at 45 degrees tilt, 5.2 and 5.6 at 55.
- Rim clamps: the module covers one of the two screws at turn 45, 90, 225 and 270. Loosen and tighten that one before turning, or slide the carrier out.
- End switches: the gear presses the lever, not the body. At each end of travel (+/-12.5) the body is only 0.10 away, and the switching point varies by +/-0.8 [2]. Set the switch in its slots by hand and never drive past the click. The same holds when winding the micrometer by hand: stop at the click.

## Print plates
0.2 mm layers, PLA, 4 walls, 25 percent infill, no supports. Times from the slicer.

| Plate | Time | Weight | What sets the time |
|---|---|---|---|
| 1 adapter | 2 h 16 min | 91 g | Solid plate area |
| 2 drive: clamps, jaws, gears, pinions, switch spacers | 4 h 19 min | 112 g | Two clamps, tall pinions |
| 3 stand | 3 h 26 min | 115 g | Base and tilting plate |
| 4 box with switch cover, sample plate, carriers | 2 h 33 min | 95 g | Many small parts |
| 5 Raspberry Pi tray and cover | 2 h 1 min | 61 g | Thin walls |
| Total | 14 h 34 min | 474 g | |

The largest unsupported area is the tilting plate, 1317 mm2 of 45-degree shoulders and slot roofs. The round recess in the motor clamp has a 22 mm roof that may sag slightly.

## Screws and hardware
Counts come from the assembly file. Full list with prices in `cad/bom.json`; fastener prices were not looked up.

| Item | Count |
|---|---|
| Socket head screw 1/4-20 x 5/8 in | 5 |
| Flat washer 1/4 in USS, 18.6 mm outside | 5 |
| Socket head screw M4 x 12 | 4 |
| Socket head screw M4 x 8 | 8 |
| Socket head screw M4 x 35 | 2 |
| Hex nut M4 | 6 |
| Washer M4 | 2 |
| Socket head screw M2.5 x 5 | 8 |
| Socket head screw M2.5 x 6 | 6 |
| Socket head screw M3 x 16 | 4 |
| Socket head screw M3 x 10 | 5 |
| Socket head screw M3 x 8 | 3 |
| Socket head screw M3 x 6 | 2 |
| Hex nut M3 | 15 |
| Lock nut M3, DIN 985, 4.0 high | 3 |
| Socket head screw M2 x 16 | 4 |
| Socket head screw M2 x 5 | 2 |
| Socket head screw M2 x 12 | 4 |
| Socket head screw M2 x 6 | 8 |
| Hex nut M2 | 14 |
| Set screw M3 x 6 | 2 |
| Set screw M3 x 8 | 1 |
| Set screw M3 x 10 | 2 |
| Heat-set insert M3 x 5.7, 4.6 mm outside, 4.2 mm hole | 3 |
| Button head screw M3 x 10 | 2 |
| Flat head socket screw M5 x 30 | 1 |
| Lock nut M5 | 1 |
| Dowel pin 4 x 40 | 1 |
| Steel ball 4 mm | 1 |
| Compression spring, 4 outside x about 10 free length, light | 1 |

Priced bought parts: $385.42 before tax and shipping. Not included: two capacitors (CAD 1.30 together, search result), end switches, two USB cables, fasteners, PLA, wire, AC cord, 2.1 mm jack. The motor price comes from a search result, not the shop page.

## Measure first
1. Micrometer knob diameter (13 from the vendor's 3D file).
2. Micrometer block size on the real stage, and whether it matches the vendor file.
3. Base plate: threaded hole positions, thread depth, thickness (8 is an estimate), foot screw position and head height near the box.
4. MP-E lens axis in Y, front barrel diameter.
5. Motor M2.5 thread depth (3 assumed) and shaft diameter.
6. Module shells: width, wall height above the board, body length, front step. Bare boards: width and parts on the underside.
7. Spring size for the turntable ball (4 x 10 is an estimate).
8. Raspberry Pi: board thickness, height of parts and card below the board (6.5 mm is left free).
9. Motor shaft flat: 2.0 mm to the center and 15 long from the tip are from the vendor drawing. The set screw must land on it.
10. Hand switch: bushing diameter and body size against the 12.5 hole.
11. Height of the M3 lock nuts bought (4.0 assumed, DIN 985).

## Not verified
Strength and stiffness, grip of the clamps on the smooth knob, spring wall force on the shell, vibration, real backlash (printed teeth will differ from CAD), motor torque.

## References
[1] StepperOnline, 11HS20-0674S product page, seen as a search result: https://omc-stepperonline.com/nema-11-bipolar-1-8deg-12ncm-17oz-in-0-67a-6-2v-28x28x51mm-4-wires.html. Mounting face taken from the same-size ISL MOT-11HS-51-067-4 drawing because the StepperOnline drawing could not be opened.
[2] Omron SS series data sheet, RS Components copy 0900766b80356235: SS-5GL, operating position 8.8 +/- 0.8, overtravel at least 1.2.
[3] Pololu Tic T500 dimension drawing 0J1747; product page https://www.pololu.com/product/3134.
[4] Optics Focus MAXY-90C-25 STEP file and page: https://optics-focus.com/product/xy-table/. Other prices: `references/xy_stages.md`.
[5] Pololu, Tic user's guide, limit switches and homing: https://www.pololu.com/docs/0J71/4.14 (read 2026-12-30).
[6] Pololu, voltage spikes: https://www.pololu.com/docs/0J16 (read 2026-12-30). At least 47 uF close to the board: https://www.pololu.com/product/2133.
[7] Pololu, Tic user's guide, section 4.2: https://www.pololu.com/docs/0J71/4.2 (read 2026-12-30).
