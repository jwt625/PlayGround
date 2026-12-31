# DevLog-006: motorized tilt and turn for the module stand

Started 2026-12-30. Goal: repeatable multi-view capture with known angles for 3D Gaussian splatting.

## Decisions from Wentao
- 2026-12-30: add motorized tilt and turn. "keep the manual version as well": the manual stand stays a complete, separate version. Its parts, manifests, plates and page steps are not replaced or changed.
- Nothing is printed, ordered or bought yet. No real camera shots without his go.

## Fixed geometry and requirements
- Turn rides on tilt, slide rides on turn. Tilt axis at Y +15.3, Z 116 unless a better place is shown.
- Tilt 0 to 55 degrees continuous at least. Turn 360 degrees if it clears, otherwise state the limit and what hits.
- Works by hand with the power off (manual override or quick release). Cables survive the full range.
- Homing, soft limits and backlash handling. Angles, XY and rail position logged for each picture (JSONL beside the images).

## Work split
| Part | Files owned |
|---|---|
| Mechanical design, checks, plates, parts list | new `scripts/cad_motor_stand.py`, `scripts/check_motor_stand.py`, `cad/motor_stand/`, `cad/manifest_motor_stand.json`, `cad/motions_motor_stand.json`, `cad/bom_motor_stand.json`, `config/motor_stand.yaml` |
| Control and capture | new `scripts/stand.py`, `scripts/splat_run.py`, `config/stand_drive.yaml`, `tests/test_stand.py`, `tests/test_splat_run.py` |
| Page | `web/`, `scripts/export_web.py`, `scripts/check_page.py` |

## TODO
- [ ] Drive choice with sources and numbers
- [ ] CAD, clearance checks over tilt x turn x slide x XY, known limits
- [ ] Parts list, plates, print time, added cost and weight
- [ ] Stand control and capture run, simulated devices
- [ ] Page: motorized version beside the manual one
- [ ] README and measure-first list
- [ ] Fresh audit
- [ ] Open question for Wentao: focus at each pose or fixed focus

## Progress
- 2026-12-30: plan written.
- 2026-12-30 17:03: drive scheme fixed: NEMA 11 with spur gears on both axes. Tilt 7.5:1 (120-tooth sector), turn 5:1 (80 teeth), turning forward without limit. Control numbers are in config/motor_stand.yaml.
- 2026-12-30 17:12: control and capture software written, simulated devices only: `scripts/stand.py`, `scripts/splat_run.py`, `config/stand_drive.yaml`, tests. Full test suite result is in the last line of this entry.
  - Frames are defined at the top of `scripts/stand.py`. All logged positions are commanded values or step counts, none is measured. The rail has a commanded value only.
  - The two motors have different ratings. `control.current_ma` (634) is over the turn motor's 400 mA; the code takes the lowest value given per motor, so 343 for turn. The common entry in `config/motor_stand.yaml` should be corrected.
  - The stand has one switch per axis, `stage.Axis.start` insists on two. `stand.RotaryAxis.start` repeats its body with one. Nothing detects running into the far tilt stop at 58 degrees except the soft limit at 55.
  - Forbidden poses: 12 rows in `config/stand_drive.yaml`, calculated from the manual stand's shapes. Must be redone with the motorized parts; a `forbidden` list in `config/motor_stand.yaml` is used in addition. Moves also avoid forbidden poses on the way, lowering the tilt first where needed. The stack may lower the lens only as far as the table's gap allows.
  - Default grid at 2x, slide 0: tilt 0 (one view), 15, 30, 45, 55, turn every 15: 97 poses. One picture each 97 (about 16 min), autofocus each 97 (111 min), stack f/4 with a 4 x 4 x 1 mm subject 3299 (244 min), with 2 x 2 x 0.5 mm 1775 (134 min). Rests on an assumed 3 s per picture.
  - After an error in the stand or stage the lens stays where it is, and resume asks for the reference focus again. After other errors the rail returns to its start.
  - COLMAP export checked against the format page and FAQ, and read by the local COLMAP 3.11.1 (97 images, no error).
  - Focus: recommendation is a stack at the computed height; not decided, asked.
  - `stage.yaml` `stage_from_image` and the CAD directions disagree in X: the first has the determinant of a mirrored view if stage X and Y grow as in `cad/motions.json`. One picture before and after an X move settles it.
  - Before a real run: fill `stage_on_axis_mm` and `rail_up`, both serial numbers; check `image_right`.
  - Tests at the end: 79 pass, of these 25 new.
- 2026-12-30 17:40: motorized stand designed and checked in CAD. Nothing printed, bought or measured. Log: `logs/check_motor_stand_20261230_1735.log`. Rebuild: `uv run python scripts/cad_motor_stand.py [settings 3mf]`; checks: `uv run python scripts/check_motor_stand.py <name>`. The 97 files of the manual version are unchanged (checksums compared).

  **Drive schemes compared** (gravity moment, calculated with a 100 g module: tilt at most 101 N mm at 55 degrees, turn at most 42 N mm)

  | Axis | Scheme | Motor side limit at the axis | Play | Step (1/8) | Power off | Decision |
  |---|---|---|---|---|---|---|
  | Tilt | Printed 120-tooth sector, 16-tooth pinion, NEMA 11 | 852 N mm at 634 mA | 0.38 deg, 0.33 mm at 50 mm | 0.030 deg | friction of two M4 screws holds; can be moved by hand | chosen |
  | Tilt | NEMA 11 with worm gearbox | not compared, vendor torque not read | 3 deg, 2.6 mm at 50 mm (search snippet) | depends on ratio | locks by itself, so no hand use | rejected: play and no hand use |
  | Tilt | Planetary gearbox 5.18:1 on the same sector | about 5 times more, by ratio only | up to 3 deg at the gearbox, 0.4 deg after the sector, on top of the sector's | 0.006 deg | friction | not needed, 60.7 mm long |
  | Tilt | Toothed belt | same motor and similar ratio | small if tensioned, no figure found | same class | friction | rejected: needs tensioner and pulls the axis sideways |
  | Turn | Printed 80-tooth table, 16-tooth pinion, NEMA 14 of 26 mm | 600 N mm at 343 mA | 0.41 deg, 0.36 mm at 50 mm | 0.045 deg | friction of the M5 screw holds; turns by hand | chosen |
  | Turn | Motor shaft directly under the table | 120 N mm at 343 mA | none | 0.225 deg | motor detent only, value not published | rejected: the web is there, 5 times coarser |
  | Turn | Worm or belt | as above | as above | as above | as above | rejected, as above |

  Play is calculated from the drawn teeth; printed teeth will differ. It is taken out by always finishing upward in angle (tilt) and forward (turn), and by friction larger than the gravity moment. NEMA 14 for the turn because the shortest NEMA 11 found is 33 mm long and would hit the upper micrometer block.

  **Friction to set:** tilt 150 N mm, turn 65 N mm, 1.5 times the largest gravity moment. Half the motor torque at 0.9 gear efficiency then leaves a factor 1.5 (tilt) and 2.6 (turn). Measure with a scale at 50 mm from the axis: 300 g for the tilt, 130 g for the turn, taken at a balanced position. The table can drag its M5 screw loose while turning forward: put thread lock on the lock nut once the friction is set.

  **Limits** (1 mm to stand and stage, 3 mm to the 62 mm lens barrel focused on the tilt axis)

  | Pose | OSFP slide | QSFP-DD slide | What hits |
  |---|---|---|---|
  | Tilt to 45, any turn | full, +/-37 | full, +/-30 | nothing on the stand |
  | Tilt 50 | full except +36 at turn 0 | full | stage |
  | Tilt 55, turn 0 | -37 to +15 | full | low end on base, stage, Y motor |
  | Tilt 55, turn 30 or 330 | -37 to +12 | -30 to +27 | base corner |
  | Tilt 55, turn 60 to 120, 240 to 300 | full | full | |
  | Tilt 55, turn 150 or 210 | -18 to +37 | full | base corner |
  | Tilt 55, turn 180 | -21 to +37 | full | base, stage |
  | Lens, slide 0 | 2x and 3x free to 55 at all turns | included in the same table | at 4x eight turn angles are refused at 55; at 5x three at 45, eight at 50 and ten at 55, of 24 |

  The complete table is `forbidden` in `config/motor_stand.yaml`. It replaces the manual stand's 12 rows; used together with them it refuses more than needed. Turn is unlimited forward. Tilt stops: soft 0 and 55, hard -3 and 58.

  **Far end of the tilt, no second switch:** at 634 mA the motor can put at most 852 N mm on the axis: 18 N on one M4 screw at the slot end, 0.7 MPa on the sector; 14 N on a tooth, about 8 MPa at its root, against an assumed 30 MPa for printed PLA. It stalls, nothing breaks. But the step count is then wrong and nothing reports it: home again after a run and compare. This holds only while the carrier does not touch first; that is what the forbidden table is for.

  **Light on the turntable, study only:** a block 24 wide and 6 deep, outer face 40 from the axis, clears the stand by 4.8 mm. Height it may reach above the board, all turns, 3 mm to the lens, tilt to 45 / 55: 2x 43 / 43, 3x 26 / 24, 4x 16 / 11, 5x 11 / 6 mm. At 5x that is grazing light, 9 to 17 degrees above the board, and the module's side walls will cast shadows. A wire would wind up under endless forward turning; a small battery light has no wire. A wired one needs a turn back after each ring, with the home notch blocking reverse motion once per turn, or a slip ring, for which the M5 screw leaves no room.

  **Cables:** turn motor and turn switch leads run as one bundle, 105 mm long between two ties; smallest bend radius 10.9 mm, at least 38 mm of slack, 4.2 mm to the nearest part over tilt and stage travel. Its shape is a drawn curve, not a simulation. No wire crosses the turning part.

  **Added:** 7 printed pieces, 5 h 38 min, 156 g (sliced). Bought: USD 84.84 (tilt motor 10.76, two Tic T500 69.90, two switches 4.18) plus the turn motor at GBP 7.21; two USB cables, 52 fasteners, wire, tax and shipping not priced. The tilt motor and switch prices are from search snippets, not opened pages. If only this version is built, the manual base, tilting plate, turntable and rim clamps are not needed (3 h 1 min, 100 g).

  **Load on the XY stage:** stand 632 g against 265 g, so 367 g more. Rated 9.5 kgf on the vendor page https://optics-focus.com/product/xy-table/; moment rating and friction under load are not published.

  **Measure first, new**
  1. Turn motor: thread depth of the M3 holes (not on the drawing, 3.0 mm used), shaft length and flat.
  2. Height of the upper micrometer block above the stage top. The turn motor swings close to it.
  3. One pinion with the sector and one with the table: free running, then the real play.
  4. Tilting plate on its two M4 screws: it may sit up to 0.2 mm low, which moves the tilt axis by the same amount. Measure the real axis height and enter it.
  5. Friction on both axes with the scale, then again after a day: PLA creeps under a clamped screw.
  6. Switching points of both home switches; enter as home_offset_deg. The release point of the turn switch uses an assumed differential of 0.8 mm.
  7. Weight of the real module; 100 g is assumed.
  8. Whether the 24 V 60 W supply of the XY drive carries four motors: not checked.
- 2026-12-30 17:48: control and capture follow-up, simulated devices only.
  - Forbidden poses now come only from the 28 rows in `config/motor_stand.yaml`; the manual stand's rows are removed from `config/stand_drive.yaml`. No list, no start. The sampling grid is in `stand_drive.yaml` `forbidden_samples`; a row end off that grid is an error, so a new list with another grid cannot be misread.
  - Between samples a pose is allowed only if every neighboring sample in tilt, turn, slide and magnification is allowed, at the target and at every degree on the way. Checked with the motorized CAD at 5741 random allowed poses (tilt 0 to 10 and 35 to 55, any turn and slide, 2x to 5x, two seeds): none under 3 mm to the lens or 1 mm to other parts. Refused: under 2x, over 5x, the board carrier, slides beyond +/-37 (OSFP) or +/-30 (QSFP).
  - `--carrier osfp|qsfp` is new and required in `stand.py goto` and `splat_run.py`.
  - Currents are read from `control.tilt.current_ma` and `control.turn.current_ma`. The rated current is read from the text beside them ("670 mA of the", "400 mA of the"); a `rated_ma` entry would be safer and is used if present.
  - Homing check at the end of a run: tilt then turn go to their switches again and the step count there is compared with the expected one. Over 0.5 deg, read uncertainty included: `angle_check` in `poses.jsonl` becomes suspect and the COLMAP export refuses. "not done" = the run stopped first, or the stand was homed or moved before a resume.
  - Tic homing speeds this needs: toward the switch at least the value stand.py names if it is too slow, away at most 833333 (tilt) and 555555 (turn).
  - Default grid at slide 0: 2x 97 poses, none forbidden; 5x 84 poses, 13 forbidden (tilt 45: 3, tilt 55: 10).
  - Tests: 91 pass, run in three parts (37 stand and splat run, 31 camera, 23 stage, tile run, autofocus).
- 2026-12-30, independent audit of the motorized stand: do not print yet. Turntable screw head stands about 0.47 mm proud and blocks the carrier; spring washers drawn are not a standard size; tilt friction cannot be set or kept with the clamped cheeks; motor torque overstated by 1.41 (tilt factor 1.1, not 1.5); blocked-pose list only valid with the base centered (collisions from 3 mm shift). Gears, step size, gravity moments and nominal clearance confirmed (6404 random poses). Sent back for correction.
- 2026-12-30, asked Wentao: replace carrier lock inserts with captured nuts, pinion set screws into a collar with a captured nut, thicker lid posts, 4.2 mm insert holes. Applies to both versions. Not started until he answers.
- 2026-12-30, Wentao decided: (1) nuts instead of heat-set inserts for the carrier lock screws ("carrier is not that critical, sure locked nut preferred"); with it, captured nuts for the pinion set screws, thicker lid posts, 4.2 mm insert holes, in both versions. (2) Raspberry Pi at the rig for wireless control, planned from the start instead of USB to the Mac. Manual version zipped to `outputs/backup/` before the change.
- 2026-12-30 18:21: `stand.py goto` with the lens in place and a real `splat_run` now also need a measured `base.offset_y` equal to `forbidden_base_offset_y` (new entry, to be written with the list). Remote control: DevLog-007.
- 2026-12-30 18:47, correction after the audit, both versions. Every finding was checked again and is right. Nothing printed, ordered or measured.

  | Finding | Before | Now |
  |---|---|---|
  | Turntable screw head | Flat head stood about 0.47 mm proud | Hex bolt M5 x 25 in a hex pocket, head 1.5 mm below the carrier, turns with the table. M3 flat heads on the sector: a sharp 6.72 x 1.86 cone fits, no overlap |
  | Spring washers | 8.0 x 1.0 M5, not a standard part | None left. One listed spring for both axes, 6.93 x 0.63 x 11.5 mm, 1.83 N/mm (Spec D11500) |
  | Tilt friction | Clamped cheeks | Pad, spring and set screw on the cheek. Set 130 N mm; 115 left after 0.3 mm of creep; gravity needs 102. 1 mm of screw is 52 N mm |
  | Turn friction | Under the carrier | Spring and collar below the plate, set with a 2 mm key without removing the carrier. Set 63 N mm; 59 after creep; gravity needs 42. 1 mm is 14 N mm |
  | Tilt motor | 7.5:1; 852 N mm claimed, 602 right; factor about 1.1 | 9.75:1 (156 teeth), 783 N mm at the axis, half of it at 0.9 is 352 against 232: factor 1.52. Step 0.023 deg, gear play 0.36 deg |
  | Turn motor | 600 claimed, 424 right | 424, half of it 191 against 105: factor 1.82 |
  | Base offset | List only right for a centered base | `base.offset_y` is an input, `forbidden_base_offset_y` is written with the list. The list for 0 keeps 1 mm from -1 to +6 mm; 2 poses under 1 mm at -2; contact from -3 (minus = away from the operator) |
  | Arc slot, axis height, thin wall | Slot tight, table 0.2 low, 0.95 mm wall | Slot opened, drawn where the parts really sit. The hand stop pin holes are gone, the friction pad runs there |
  | Rated current | In text only | `rated_ma` beside `current_ma` |
  | Carrier lock insert | Overlapped the OSFP carrier by 1.6 mm3, in the manual version too | Lock nut in a slot, both versions |
  | Turn switch screw 2 | Grazed the tilting plate | Way cut free; the order check now takes 0.25 mm steps near the seat |

  **Pinions:** set screw through a collar with a captured nut fits on both. Collar 8.6 radius, 7.9 long; room is 8.0 (tilt) and 11.0 (turn), 0.4 clear all round.

  **Checks:** new `sizes` (heads and washers from standards, not from the drawing), `seats`, `friction`, `collars`, `cables`, `base_shift`. Seats found one more fault, a friction boss missing from the base, corrected. Final logs: `logs/check_motor_stand_20261230_1842.log`, `logs/check_assembly_20261230_1842.log`. No open fault; the remaining contacts at tilt 55 and more with the slide far out are in the blocked list or beyond the range. 395 of 8640 sampled poses are blocked. All 122 tests pass.

  **Totals.** The card is the 256 GB one from `config/pi.yaml`.

  | | Manual version | Added by the motors |
  |---|---|---|
  | Printed pieces | 29 (was 27) | 10 (was 7) |
  | Fasteners | 125 (was 111) | 51 (was 52) |
  | Priced parts | $385.42 (was 282.82) | $110.83 + GBP 7.21 (was 84.84 + 7.21) |
  | Print | 14 h 32 min, 473 g (was 12 h 41 min, 419 g) | 5 h 30 min, 160 g (was 5 h 38 min, 156 g) |

  Motor version complete: $496.25 + GBP 7.21; 17 h, 533 g without the manual stand's own parts, 20 h 2 min, 633 g with them. Not priced: end switches of the XY drive, four USB cables, fasteners, PLA, wire, AC cord, tax, shipping.

  **Measure first, added:** base offset along Y (required before any run with the lens); friction on both axes with a scale, tilt 130 N mm = about 265 g at 50 mm, turn 63 N mm = about 130 g at 50 mm; again after a day.

  **Open:** friction coefficient (0.3 assumed), creep, friction radii (estimated); printed teeth at module 0.8; spring and switch prices come from search results; stiffness of the box stack with the Raspberry Pi; inrush current through the hand switch. Toward +Y a straight key reaches the inner base screw only up to about 2 mm of offset.
- 2026-12-30 19:06, assembly page `outputs/xy-stage-assembly.html` (3.16 MB), both versions, built on the design files of 18:45. Nothing here is printed or tested.
  - Switch Manual / Motorized, remembered, manual first. Manual 19 steps (wiring is now Controllers and Raspberry Pi), motorized 27. The parts list, slider ranges, gap readout and refused poses follow the version. New: hand switch for the 24 V with its cover and lead, nuts before their screws, USB cables to the Pi.
  - **Open design fault, both versions, both stage axes:** the clamp ears of the knob gear (corner radius 13.95) hit the head of `switch_in_*_screw_2` (11.8 below the shaft) once per turn, travel -11.4 to +2.7 mm. About 2 mm too high. The nut and screw of the gear hit it too; the switch body is grazed by about 0.1 mm. `check_assembly.py travel` samples 9 stage positions and missed it. Do not print the gears or clamps before this is corrected.
  - Fixed in the page: motor passed through its clamp, gear nut passed through the clamp plate (both older than this version).
  - `check_screws.py`: no failure in either version. `check_gears.py`: 6 of 6 pairs keep ratio and direction, no tooth overlap; its new hub check fails on the fault above. `check_page.py`: 44 of 44. A broken copy with reversed tilt, half a tooth of offset, 2 percent wrong ratio, one reversed and one over-pitched screw fails as it should.
  - Overlaps left as drawn: threads into plastic or tapped metal, levers of the switches drawn released, simplified modules in their carriers (up to 6.5 mm3), turn motor against the tilting plate 0.8 mm3 (not explained). Cable routes are only sketched and not checked for contact.
  - After the design fix: `uv run python scripts/export_web.py`, `node web/build.mjs`, then the three checks. `outputs/shots` is still from the earlier page.
- 2026-12-30, second audit: the six faults of the first are fixed. New: the tilting plate can lean about 0.7 deg in its side gap at some poses (55 of 300 at nominal pad force), power-off tilt margin 1.13 after creep, turntable bolt 0.5 mm from the pocket floor, turn collar 0.81 mm from the base, tilt pinion screw near the step of the shaft flat, spring data not confirmed, capacitor needed behind the 24 V switch. Sent back, to be fixed in one pass with the XY gear clamp.
- 2026-12-30, Wentao supplied the data sheet of 3M 5490 PTFE film tape for the plate gap (`references/vendor/`, not in git): film 50 um, 90 um with adhesive. No friction value on the sheet.
- 2026-12-30 19:50, correction after the second audit and the collision found on the page. Nothing printed, ordered or measured. Not independently checked yet.

  | Finding | Before | Now |
  |---|---|---|
  | Knob gear ears hit the inner stage switch (both versions) | 7.70 mm3 overlap | Clear at every angle, 1.07 mm; DevLog-004 has the details |
  | Tilting plate leans in its gap | Up to 0.4 mm of gap; the audit counted 55 of 300 poses at nominal force, 175 at a coefficient of 0.4 | 0 of 2880 poses lean with the PTFE tape, coefficients 0.04 to 0.2. Play 0.06 mm, so a lean could be 0.11 deg = 0.06 mm at most |
  | Tilt holds with the motor off, after 0.3 mm of creep | 1.13 times gravity | 1.43 to 1.57 times. Friction set 164 N mm, gravity 102 |
  | Turn holds with the motor off, after creep | not in doubt | 1.46 to 1.55 times. Friction set 68 N mm, gravity 42 |
  | Tilt motor factor (half torque, 0.9 gear) | 1.52 at the lower friction | 1.51; paid for with a 14-tooth pinion, 11.14:1, step 0.020 deg |
  | Turn motor factor | 1.82 | 1.73 |
  | Turntable bolt tip to pocket floor; hole in the turntable | 0.5 mm; 5.1 | 1.5 mm; 5.6 |
  | Turn friction collar to the base and cheeks | 0.81 mm | 1.01 mm at every angle, tilt -3 to 58 |
  | Collar held only by thin plastic | 1.5 mm of PLA takes the torque | Lock nut stands out: hold it with an 8 mm wrench, set it on the bench before the plate goes in. The notches for a 2 mm key are for small changes later |
  | Tilt pinion set screw near the step of the shaft flat | 6.9 mm from the motor face | 8.1 mm; the flat starts at 3.75 to 6.25. Same for the turn pinion |
  | Spring without a maker's sheet | Spec D11500 | Gutekunst D-143H-10 (tilt) and D-096 (turn), data pages of the maker |
  | Voltage spikes from the hand switch | nothing | 100 uF, 50 V at each driver; never plug or unplug a motor with the power on (DevLog-004) |
  | Lead of the turn switch | Ran through a corner of the tilting plate, and through the raised cheek at tilt 50 | New way through the plate, 0.56 mm at least to parts that move past it. Drawn path only |
  | Turn motor against the tilting plate, 0.8 mm3 on the page | not explained | No fault: the two faces lie flat on each other, about 800 mm2, so 0.001 mm of rounding gives this number. 0.0 with the full shapes at tilt 0, 17 and 55 |

  **PTFE tape: needed, on two of three places.** On the pad tip and on the cheek with the tilt switch it is needed; on the other cheek it only takes up play. Reason: the motor limits the friction to about 165 N mm. With PLA on PLA that leaves only 2 to 4 N of pad force after creep, too little to hold the plate upright.

  | Coefficient | Pad force after creep | Poses that lean, of 2880 |
  |---|---|---|
  | With tape, 0.04 / 0.1 / 0.2 | 37.8 / 14.6 / 6.9 N | 0 / 0 / 0 |
  | Without tape, 0.2 | 6.9 N | 0 |
  | Without tape, 0.3 | 4.3 N | 1884 |
  | Without tape, 0.4 | 3.0 N | 2791 |
  | Without tape, 0.5 | 2.2 N | 2880 |

  Without tape the lean is at most 0.43 deg = 0.22 mm at the tilt axis. The audit asked for no lean at 0.2 to 0.5: not possible at bare plastic with this motor, only with a slippery film. To buy: 3M 5490, about 0.2 m of 25 mm wide tape. Instead: any PTFE or UHMW-PE film tape of about 0.1 mm. Without a slippery film, a 0.09 mm plastic shim limits the lean to 0.11 deg = 0.06 mm, but does not prevent it.

  Fitting the tape: clean, press on, no heat, away from the slot ends and holes. The gap is 0.12 mm per side with 0.09 mm of tape in it, so plate and slot must be true to 0.03 mm. If it binds, leave the tape off the cheek with the friction unit; if it is loose, add a layer there.

  **Checks.** New: `lean`, `turning` (every angle, tilt -3 to 58), the friction limit of 1.4. Logs `logs/check_motor_stand_20261230_1934.log`, `logs/check_motor_stand_20261230_1934_b.log` (repeated after the switch lead was moved), `logs/check_assembly_20261230_1934.log`. The list of refused poses came out the same, and so did the allowed base offset, -1 to +6 mm. 122 tests pass.

  Closer than 1 mm on purpose: tilt plate to the body of its switch 0.61 mm at the stop at -3 degrees (1.29 where it switches), table to the body of the turn switch 0.30 mm (it keeps the lever pressed), stage gears to their switch bodies 0.10 mm at the very end of travel, base 0.50 mm above the middle plate of the stage.

  **Totals**

  | | Manual version | Added by the motors |
  |---|---|---|
  | Printed pieces | 29 | 10 |
  | Fasteners | 125 | 51 |
  | Priced parts | $385.42 + CAD 1.30 | $84.84 + GBP 7.21 + EUR 9.57 + CAD 1.30 |
  | Print | 14 h 34 min, 474 g | 5 h 32 min, 162 g |

  Motor version complete: $470.26 + GBP 7.21 + EUR 9.57 + CAD 2.60; 17 h 4 min, 536 g without the manual stand's own parts, 20 h 6 min, 636 g with them. Tape price N/A. Moving mass on the stage 642 g, 377 g more than the manual stand.

  **Measure first, added:** friction and creep of the tape on printed PLA (0.04 to 0.2 assumed, the sheet gives no value); whether the tape sticks to PLA; width of the slot between the cheeks and thickness of the plate; friction again with a scale at 50 mm from the axis: tilt 164 N mm = about 335 g, turn 68 N mm = about 140 g; the 14-tooth pinion running with the sector.

  **Not verified:** friction radii and creep are estimates; spring and capacitor prices without shipping, capacitor price from a search result.
- 2026-12-30 19:57, assembly page rebuilt on the design files of 19:44 (`outputs/xy-stage-assembly.html`, 3.18 MB), both versions. This replaces the page entry above. Nothing is printed or tested.
  - The gear hub clash is gone: `check_gears.py` finds no contact on either stage axis (1841 poses each). All six gear pairs keep ratio and direction without tooth overlap; tilt 11.14:1, turn 5:1.
  - New in the steps: capacitors at the controllers, PTFE tape on both cheeks and the pad, turntable fitted on the bench before the tilting plate goes in. Closer camera on the inner switch. Still 19 and 27 steps.
  - `check_screws.py` no failure in either version, `check_page.py` 44 of 44, the broken copy fails as it should.
  - Overlap scan through all steps, both versions: only threads and inserts, switch levers drawn released, simplified modules, detent ball (3 mm3), stage knob on its micrometer (4 mm3), and the turn motor face (0.79 mm3, rounding of two flat faces according to the CAD).
  - Not checked: contact of the cable routes, which are only sketched. New stills: `outputs/shots/manual`, `outputs/shots/motorized`; the loose files in `outputs/shots` are older.
- 2026-12-30 20:10, last changes after the third audit, motorized stand only. That audit confirmed the gear clamp fix, the friction and motor margins, the springs and random poses. This entry replaces what the 19:50 entry says about the tape and the side gap. Nothing printed, ordered or measured.

  | Point | Before | Now |
  |---|---|---|
  | Bare gap beside the tilting plate | 0.12 mm each side; 0.1 mm of printing error would make it bind | 0.22 mm each side |
  | PTFE tape | Both cheeks and pad tip | Cheek with the tilt switch and pad tip. The other cheek stays bare, so its motor screw hole is free. About 0.1 m of 25 mm wide tape |
  | Play with the tape | 0.06 mm | 0.35 mm; 0.15 to 0.55 with a printing error of 0.2 either way |
  | Poses that lean, tape, coefficients 0.04 to 0.2 | 0 of 2880 | 0 of 2880. The spring holds the plate, and it is set after assembly, so this is the same over the whole range of the gap |
  | Friction pad tip | Ended at radius 61.2, tooth roots start at 61.4 | Tip and tape 5 mm across instead of 6, end at 60.7. The pad stays where it is: 0.5 mm further in, one pose would lean at 0.2 |

  **Board shift.** The spring keeps the plate on the taped cheek, so the play does not move the board. If something pushes the plate over by hand against the spring, it can lean by up to 0.62 deg (0.33 mm sideways at the tilt axis) or move flat by 0.35 mm; with the gap printed 0.2 wider 0.98 deg, 0.51 mm and 0.55 mm. It returns when released only if the spring overcomes friction, so check the board position after touching the stand.

  **Tape: needed in both places.** Without it 0 / 1884 / 2791 / 2880 of 2880 poses lean at coefficients 0.2 / 0.3 / 0.4 / 0.5, by up to 0.78 deg = 0.41 mm (1.14 deg = 0.59 mm with the wider gap). Instead of 3M 5490: any PTFE or UHMW-PE film tape of about 0.1 mm. The plastic shim named earlier no longer helps, because the gap is wide on purpose.

  **Setting the switches.** Turn switch: friction set, table turned away from its notch, raise the switch until it clicks, about 0.2 mm more, tighten, then turn the table once around by hand. It must let go only in the notch, and the table must not touch the switch body (0.30 mm as drawn). XY switches: never wind the stage past the click by hand; at the very end of travel the gear is 0.10 mm from the switch body. Both are in the assembly steps.

  **Turn friction.** 68 N mm is the aim. If the scale does not reach it with the spring fully set, about 59 N mm (120 g at 50 mm) is enough: 1.4 times the largest gravity moment.

  **Test pieces, print first.** `cad/test_pieces/test_plate_motor.3mf`: 7 pieces, 1 h 36 min, 37 g (sliced, not printed), single files in `cad/test_pieces/motor/`. Cut out of the real parts; only the plate with pins is new. Also print the manual version's plate (DevLog-004).

  | Piece | Try | Pass | If not |
  |---|---|---|---|
  | Sector piece with the end of its arc slot, screwed to the matching piece of the tilting plate: two M3 x 12 flat screws, two M3 nuts | Heads and nuts seated, pieces tight together | Heads not above the plastic, no gap between the pieces | Countersink or nut pocket |
  | That pair between the two cheeks: tape on the cheek with the lock nut pocket, one M4 x 35 with washer and M4 lock nut, only snug | Swing it over the whole slot | Falls or swings freely, no scraping; a 0.15 mm feeler goes in on the bare side, a 0.55 mm one does not | Measure slot and pair, change `side_gap` |
  | 14-tooth pinion upside down on its pin, sector piece on the two pins of the arc | Roll it from end to end | No tight spot, no jump, teeth not chipped | Raise `center_extra_tilt` or `thin` |
  | Turn pinion upside down on its pin, turntable strip on the other | Rock the strip over its teeth | As above | Raise `center_extra` or `thin` |
  | Both pinions | M3 nut, M3 x 6 set screw, on the real motor shafts | Set screw lands on the flat, pinion does not turn on the shaft by hand | Bore or nut pocket |

  **Checks.** Log `logs/check_motor_stand_20261230_2004.log`. Added to `lean`: the gap at -0.2, 0 and +0.2 mm, at least 0.1 mm of play, and the room of the spring. The pieces were tried in CAD on their pins: gears mesh without overlap at 4 positions (XY), 4 (tilt) and 3 (turn).

  **Totals.** Unchanged except the test plates: 10 printed pieces, 51 fasteners, $84.84 + GBP 7.21 + EUR 9.57 + CAD 1.30, 5 h 32 min, 162 g added by the motors; manual version $385.42 + CAD 1.30, 14 h 34 min, 474 g. Test plates on top: 1 h 5 min, 18 g and 1 h 36 min, 37 g. 38 steps, 94 parts.

  **Measure first, added:** slot between the cheeks and thickness of plate plus sector (0.2 mm of error assumed). This replaces the 0.03 mm of the entry before.
- 2026-12-30 20:27, assembly page rebuilt on the design files of 20:04 (config 20:10), 3.17 MB. Tape on one cheek and the pad tip only; switch setting notes for the turn switch and the stage switches; one line about the test plates in the info of the steps that say it is a design. All checks as in the entry before: screws no failure in either version, gears 8 of 8, page 44 of 44, broken copy fails. Overlap scan repeated for both versions; new only the tilt motor on its seat, 0.35 mm3, two flat faces 0.001 mm deep (rounding). Stills in `outputs/shots/motorized` are new.
