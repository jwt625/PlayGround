# His rig: paper specs and what the photos show

Written 2026-12-30 from the sheets in his boxes (stand drawing, stand and tube lens parts lists, rail packing list) and five photos of the assembled rig with the camera removed. Model: `scripts/cad_rig.py`, values with range and basis: `config/rig.yaml`. Web and maker facts: `rig_and_lens.md`.

## 1. Set this before using the new stage
| Item | Value |
|---|---|
| Rail body | Slide it **14 mm down** in its two pillar clamps. The underside of the lower end plate goes from about 218 to **204 mm above the base plate**. Same position for both lenses |
| Pillar clamps | Stay where they are, centers about 361.5 and 281.5 mm above the base plate |
| Safety screw | If a 1/4 inch screw sits in the rail foot as a stop, move it to match. Support the rail by hand while the clamp knobs are loose |
| Mitutoyo 10x | As now: tube lens on the 200 mm plate, two carriage clamps |
| MP-E 65 | Remove both carriage clamps with the 200 mm plate. Screw the collar foot straight onto the carriage T plate, in the hole of the **upper** carriage clamp (about 343.7 mm above the base plate in the photos, 329.7 after the move) |
| Module stand | Sits 15.3 mm further toward the operator than the 10x sample, because the MP-E axis is there |

Carriage offset from its place on the rail in the photos (limits about -56 and +44):

| Lens | Subject height | Offset | Left before the nearer limit |
|---|---|---|---|
| MP-E 2x | 120 (tilt axis) | -43.5 | 12.5 |
| MP-E 5x | 120 | +31.5 | 12.5 |
| 10x | 67 (sample plate) | -13 | 43 |

- Overlap check in the model, stage at its four travel corners, tilts 0, 35, 45, 55, carriage 10 mm either side: MP-E 2x and 10x touch nothing.
- **MP-E 5x at 55 degrees:** the front rim touches the raised end of the OSFP module (about 4 mm3 overlap) at focus, more when 10 mm closer. At 0, 35 and 45 degrees it is clear. Not checked: every turntable angle and module slide position.
- Uncertain: distance from MP-E flange to collar foot screw (28 assumed, 20 to 40). It shifts the focus height one to one; take it up with the rail position.

## 2. Stand
Parts list: pillar, 3 nuts in the pillar, base, 6 M8 screws, 6 M8 washers, 3 thick washers, 3 corner connectors, 4-way slider, one 14 mm 1/4 inch screw, 1 quick clamp, three 50 mm 1/4 inch screws, 3/16 inch and 6 mm hex keys, 4 footpads, manual, a 1/4 inch screw for the rail base "to prevent unexpected falling", vertical to horizontal kit. Spare parts may be added.

Assembly order on the drawing:
1. Three M8 screws on the pillar, not too tight.
2. Three M8 screws on the base, tighten. Then tighten the ones on the pillar.
3. Four footpads; all in one plane.
4. Two long screws for the rail or the quick clamps. A ring support for the lens is advised.

Holes on the drawing: 8 threaded 1/4 inch holes for accessories; the 4-way slider is held by a 14 mm 1/4 inch screw through a slot.

Seen in the photos, position from the lens axis (X sideways, Y toward the operator):

| Feature | X | Y | Error |
|---|---|---|---|
| Threaded 1/4 inch, side rows | +/-75 | 29.5, -10.5, -50.5 | 1.5 |
| Threaded 1/4 inch, front pair | +/-46 | 60 | 1.5 |
| M8 for the brackets | +/-61.5; 0 | -161; -99.5 | 2 |
| Two long slots, 31 wide | +/-44 | 40.5 to -110 | 2 |
| Center slot, about 7 wide | 0 | 58.5 to -48.5 | 2; the middle is hidden, taken as one slot |
| Foot screws | +/-67 | 50; -185.7 | 2; 4 |

## 3. Rail, model PRO-100
| Item | Paper |
|---|---|
| Size | 250 x 80 x 81 mm, about 1.3 kg |
| Travel | about 100 mm |
| Minimum step | 1 um, whole numbers only |
| Backlash, horizontal | 220 um, to be set in the software |
| Speeds | two: fast in millimeter mode, slow in micron mode |
| Suggested load | 4 kg vertical, 5 kg horizontal |
| Power | 12 V 2 A; power bank cable takes 5 V 2 A, gives 9 V 1 A |
| Shutter output | 3.5 mm; cables 1C, 3C, 1N, 3N, S2 |
| Control box | silent shutter version |
| Software | Windows XP to 10 with .NET Framework 4.5, Android 4.3 or later with Bluetooth 4.0 |
| Firmware 14 | works with Helicon Remote, Windows and Mac |

Also in the box: shutter extension cable, stepper motor cable, USB cable, specimen holder, 2 nylon bolts, 1 quick release clamp.

Warnings on the sheet:
- **The rail cannot detect the distance between lens and subject.** Nothing stops it from driving the lens into the sample.
- Do not run the carriage to either end.
- Jammed at the motor end: power off first, then turn the silver coupling counter-clockwise by hand or tool.
- Switch the control box off before changing the control device.
- Compensate backlash when returning to the start at high accuracy.
- Grease on the screw is normal. Hands off while it moves. Do not open rail or box. One year warranty.

## 4. Tube lens
Parts list: camera mounts Sony NEX, Canon EF, Nikon AI; adapters M42 to M26 and M42 to RMS; 200 mm quick release plate; 2 quick release clamps without plate; 2 "46C" clamps; three 50 mm tubes; one 10 mm tube. Optics come in a separate box.

## 5. The rig as built
- Rail upright, motor on top, held by two quick release clamps on the pillar. Each clamp is held by a long 1/4 inch screw from the back, through the pillar, with a thick washer.
- On the carriage two more quick release clamps hold the 200 mm plate; two ring clamps on it hold the tubes.
- From top to bottom: EF mount, 10 mm tube, three 50 mm tubes, Raynox holder with knurled rings, M42 to M26 adapter, objective.
- White printed holder snapped on the objective, black ring light around it, held by three thumbscrews. About 25 mm of objective is bare above the holder. The nose sticks out about 10 mm below the ring light. Which printed version of the holder is fitted cannot be seen.
- Sample: an opened QSFP28 lying on the ribbed rubber of the 4-way slider, long side sideways. No clamp.
- Control box beside the stand, on the floor.
- Camera orientation is not known: it was off in the photos. The model has its base toward the pillar.

### Dimensions from the photos
Method: positions and focal lengths of the five photos and about 70 points were solved together, with the 270 x 170 plate and the objective as scale. Known lengths that were not used as input came out right: two 50 mm tubes 101, rail 250, 200 mm plate 198, tube 46.0. So about 1 percent; ranges below are wider to cover misread edges.

| Quantity, mm | Value | Range |
|---|---|---|
| Lens axis to pillar face | 141 | 138 to 144 |
| Lens axis to front edge of plate | 70.5 | 68 to 73 |
| Objective nose above plate | 128 | 125 to 131 |
| Focus above plate (nose minus 34) | 94 | 91 to 97; the board of the module on the slider is at 94 |
| Ring light underside above plate | 138 | 135 to 141 |
| Ring light outside diameter | 94 | 92 to 96 |
| Pillar section | 40 x 40 | 37 to 41 |
| Pillar clamps, centers above plate | 281.5, 361.5 | +/-2 |
| Carriage clamps, centers | 282.7, 343.7 | +/-1.5 |
| Tube ring clamps, centers | 237.5, 321 | +/-1.5 |
| Camera flange above plate | 386 | 384 to 388 |
| Free carriage travel | 49 up, 61 down to contact | +/-5 |
| 4-way slider: rail lengths | 160 | +/-2; the far end of the lower one is hidden |
| 4-way slider: top plate | 47 x 48 | +/-2 |
| 4-way slider: height of the rubber | 91 | 89 to 93 |

## 6. Differences from rig_and_lens.md
| Item | There | Here |
|---|---|---|
| Lens axis to front edge | about 50 | 70.5 |
| Pillar section | 2 inch, from an owner | about 40; a 50 mm screw reaching through also fits 40 only |
| Pillar face from the front edge | about 204 | 211.5 |
| Lens axis to pillar face | 154 for the MP-E | 141 for the 10x; about 156 for the MP-E, so the two axes differ by about 15 |
| Center holes of the plate | three front holes and two more | one long slot |
| Side holes | 40, 81, 120 from the front | same |
| Ring light | 89 in the objective cover project | 94 |
| Nose above plate | about 160 on a vendor photo | 128 on his rig |

## 7. Measure to confirm
1. Lens axis to front edge of the plate, and to the pillar face.
2. MP-E: flange to collar foot screw, foot to axis, foot thread.
3. Pillar width, plate thickness, center slot length under the slider.
4. Height of the 80D lens axis above its base.
