# DevLog-001: motorized XY for stitching multiple fields of view

Date: 2026-12-30. Status: he approved the self-built drive (2026-12-30); designed in DevLog-004, software in DevLog-005; nothing bought. Authors: Claude, at Wentao Jiang's request.

## Request
Automate stitching of multiple fields of view with the 80D + Mitutoyo 10x + WeMacro rig. Recommend X and Y stages, about $500 total. Come back with a proposal.

What he has (WeMacro order of 2026-12-18): rail with outdoor power cable $339; vertical stand 2.0 with vertical and horizontal kit $169; Raynox DCR-150 tube lens (Pro) with three camera mounts $239.

## TODO
- [x] Requirements from the optics (field, overlap, flatness, step, load)
- [x] Stage and controller options with prices (`references/xy_stages.md`)
- [x] Rail and stand facts (`references/rig_and_lens.md`)
- [x] Proposal
- [x] His decision: build it
- [x] Motor brackets and gears from the vendor STEP file (DevLog-004)
- [ ] Ask the vendor whether the table is spring-loaded against the micrometers
- [x] Stage control and tile run on simulated devices (DevLog-005)
- [ ] First run on real hardware

## Requirements (calculated)
- Field 2.14 x 1.43 mm (80D, 10.4x with a 208 mm tube lens). At 20 % overlap: 5 x 5 mm chip = 15 tiles, 10 x 10 mm = 54.
- Software aligns the overlaps, so 10 to 20 um repeatability is enough. Focus depth is 3.5 um, so each tile gets its own short stack.
- 25 mm travel covers the chips and optical engines in the shot list (DevLog-002).

## Proposal
Manual 90 x 90 mm crossed-roller XY, 25 mm travel (Optics Focus MAXY-90C-25), driven by two NEMA 11 motors through printed gears.

| Part | USD | Price basis |
|---|---|---|
| Stage MAXY-90C-25 | 172.00 | vendor page, opened 2026-12-30: https://optics-focus.com/product/xy-table/ |
| 2 NEMA 11 motors | 21.52 | search snippet |
| 2 Pololu Tic T500 USB controllers | 69.90 | vendor page |
| 24 V supply | 19.40 | vendor page |
| Total | 282.82 | before shipping, tax, limit switches, cables, screws |

Why: 0.94 kg, 20 um parallelism claimed, drawing and STEP on the vendor page. The stand puts the lens axis about 50 mm from the plate's front edge (photo estimate), so a 90 mm stage sits on the plate; a 6 in stage would hang over.
Risk: the micrometer thimble moves along its axis as it turns, so a fixed coupling will not work; needs a gear with a long pinion. Backlash, settling and heat not known until tested.
Correction to the research file: the $172 link there (p-759) is dead (404); that figure is for the center-drive MAXY-90C-25 above.

Ready-made alternatives on the same site start at $696 (30 x 30 mm) and $792 (50 x 50 mm), without controllers.

## Tile run
Move, settle, focus stack with the rail, next tile; stack each tile without scale correction, then stitch in Fiji from known tile positions. Full-resolution pictures need the camera's remote shutter, not written or tested yet. Until now the code never takes a picture.
