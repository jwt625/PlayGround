# DevLog-014: tilt axis 17 mm higher

2026-12-31. Wentao: "we can move the tilt's center of rotation to be further up/away". The stage lock knob stays on.
Worked in a copy. Nothing printed or measured. Sources come as a patch; this file is the only one added to the project.

- [x] Geometry, manual and motorized
- [x] Rail and carriage positions
- [x] New refused-pose list, page texts, all checks, pictures
- [ ] Apply the patch, rebuild cad, plates and page

## Geometry
| | Before | After |
|---|---|---|
| Tilt axis above stage top / base plate | 68 / 120 | 85 / 137 |
| Manual stand base, size | 94.4 x 92 x 43.4 | 94.4 x 92 x 60.4 |
| Motorized base, size | 112.4 x 101.4 x 42.3 | 112.4 x 101.4 x 59.3 |
| Ribs on the cheeks, height over the base | 10 | 27 |
| Lead bundle of the turn motor, length between its ties | 96 | 106 |
| Manual plates | 14 h 58, 489 g | 15 h 18, 499 g |
| Motorized stand plates | 5 h 32, 162 g | 5 h 54, 176 g |

- Tilt motor, pinion, sector, home switch, friction pad and tape keep their places relative to the axis. Tie points stay on the base. Tilting plates, turntables and carriers are unchanged. Screws and purchase totals unchanged ($381.00, $480.48, $390.22 with one board).
- Prints flat on the bed as before, no new overhangs.
- Stiffness, calculated: solid PLA at 2680 MPa, base held only around its screws, 2 mm elements. Movement at the tilt axis per newton sideways: manual 5.6 um (was 3.5), motorized 10.7 um (was 6.5). Comparison only: infill, layers and screw play are not in it.
- Closing the groove under the sector would give 7 to 11 percent of that back in the motorized base. Not done, small gain.

## Clearance
- OSFP and QSFP-DD have their full slide (37 and 30 either way) at every tilt and turn checked, stage at the middle and four corners. Smallest gap of an OSFP carrier at tilt 45 to 55, slide ends: 1.6 mm, to the stage lock knob (tilt 55, turn 0, slide +37).
- Refused poses: 439 of 8640 before, 263 after. All 263 are lens contacts. The list keeps 1 mm for base offsets of -6 to +6.
- The stage lock knob and micrometer come from photos (+/-1 to 2 mm), so the 1.6 mm has to be checked on the real stage.

## Camera
- The rail stays where the photos show it (shift 0, was 14 down). No reclamping, neither once nor between the lenses. Both pillar clamps keep their full length on the rail foot (218 to 417.5; clamps at 281.5 and 361.5).
- Carriage from the photographed position, allowed -56 to +44: 10x on the sample plate (67) -27; MP-E 2x -40.5; MP-E 5x +34.5. Spare 15.5 at 2x, 9.5 at 5x.
- Rail 3 mm higher would give 12.5 at both. Needed if the collar foot of the MP-E sits more than 37 mm below the lens flange (28 assumed, range 20 to 40, not measured).

## Checks, all passed
Assembly, motorized stand, one board, rig, gears, screws in all three versions, page (all parts), purchase, measure, 235 tests. Pictures of both versions at tilt 0, 45, 55 with slide +37 looked at.
The page check for a refused pose now uses a lens contact (turn 180), because the old example is allowed.

## Build after the patch
Order as in DevLog-008: cad_rig, cad_build, cad_motor_stand F, test_pieces F, plate_3mf F, plate_3mf slice F, cad_bom, cad_motor_stand F, cad_one_board, cad_one_board plate F, export_web, web/build.mjs. F = the settings plate of the objective cover project.
