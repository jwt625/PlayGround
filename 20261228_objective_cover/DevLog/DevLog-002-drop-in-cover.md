# DevLog-002: lens cover that goes on with the ring light in place

Date: 2026-12-30. Status: CAD, coarse solve and page done; first print held too weakly; the 2x stiffer cover works well (2026-12-30). Authors: Claude, at Wentao Jiang's request.

## Request
Combine the ring light holder with a lens cover, so the light stays on when the lens is covered. Suggested: an extra slot on the holder that the cover slides in and up; cover a hybrid of the two first versions. Show it in a new scroll animation. Also: README to cover the ring light holder and this round.

## Decisions
- Holder: same snap and screw holes, plus three blind slots in the front face of the rigid sleeve at 60, 180, 300 degrees; the set screws are at 0, 120, 240.
- Cover: low front edge and half-round cradle for the sideways entry (side-click version), three spring legs that latch by bending inward (slide-on version).
- Legs latch in the slots, not on the objective. Ribs outside the legs: squeezing them is the release.
- Legs at r 24.4 to 26 mm: far enough apart for the barrel to pass between two of them, inside the light's 60 mm bore.
- Up travel 7.5 mm = 6.5 mm of latch plus 1 mm to clear the holder's face. A plain closed cap with the same legs could not enter until the leg tips are below the nose, about 20 mm of travel.
- The step from leg to tongue is the stop; the cradle ends 0.3 mm short of the holder.
- New files only: `cad/ringlight_adapter_slots.*`, `cad/cover_drop_in.*`. The first holder stays as printed.

## Results (coarse, friction 0.3, range 0.2 to 0.45)
| | |
|---|---|
| Radial load, all legs, sliding in | 4.5 N |
| Push on, peak | about 4 N (3 to 5) |
| Lets go without squeezing, upper bound: 4.5 N on the 45 degree face | 8 N (7 to 12) |
| Squeeze to clear the slot by 0.1 mm | 4.5 N per leg |
| Strain in the legs, latching / squeezed | 0.18 % / 0.24 % |
| Strain at the bump corners, contact only | about 0.6 % |
| Finger next to a slot, load on the grip ring | 23.7 N, 24.1 N without slots |

The averaged pull curve in `scripts/export_web.py` peaks at 3 N because contact points leave the groove edge one by one; the text uses the upper bound instead.

## Checks
- Solids valid, STL watertight, one body each. Cover has no overhang past 45 degrees; the holder only at the tops of its three screw holes, as before.
- Path: no overlap with the objective; 0.46 mm closest. Only the latch bumps overlap the holder, while they climb.
- Page: wheel, arrows, rail, orbit, info, play, no console errors, no network. The two older pages were rebuilt with the shared code, compared, and their shipped files left as they were.

## Audit (2026-12-30, fresh-context subagent)
- Found: resting against the cradle the cover sits up to 0.5 mm off center, which moved two legs 0.43 mm sideways in slots with 0.3 mm of room, with no lead-in. Fixed: tongue sides taper to 5.8 mm at the tip, slots have 0.5 mm per side and 0.4 mm chamfers at the mouth, legs widened to 27 degrees to keep the stop. `scripts/dropin.py` now also tests off-center and turned entry.
- After the fix: 0.5 mm toward the cradle touches only at the spring bumps. Turned by 2 degrees the tips enter and first touch a side 4.2 mm before the seat; seated, the slots allow about 1 degree.
- Text: the release force now states its range. Leader lines on pale parts got an outline.
- Passed: clearances, wall thickness, overhangs, hand checks of the forces, page stills.

## Page, second version (2026-12-30)
At his request the page now also has the ring light steps of `outputs/ringlight-adapter.html`: light on, set screws, snap on, grip section, lit, and both coming off, with the slotted holder. 15 steps; the ring light text is imported from `web/src/ringstory.js`. The cover leaves before the light comes down, so it no longer crosses the cable.

## Stiffer covers (2026-12-30)
Feedback on the first print: floor and legs too thin, "almost no holding force in practice"; the ring light holder felt at least 10x tighter. Asked for two thicker versions (settled on 2x and 4x), a stronger 90 degree corner, and some preload by printing the legs slightly outward.

- Holder unchanged, so the printed one is reused. Slot room limits the leg to about 2.1 mm inside the slot.
- Sweep (latch load against the first cover's 4.48 N): floor 1.6 to 2.4 mm alone gives 1.46x; legs 2.0 with floor 2.4, 2.2x; 3 mm rounded corner and lean add the rest.
- Built: 2x = legs 1.7, floor 2.0, lean 0.12 (9.14 N, 2.04x). 4x = legs 2.2, 2.0 in the slot, floor 2.4, lean 0.15 (17.7 N, 3.95x).
- Largest stress across layers, squeezed: 6.5 and 8.4 MPa, against 35 MPa strength.
- Solve against practice: solved ratio holder to first cover is 4 (33 N to 8 N), felt ratio 10 or more. Possible cause, not measured: fit about 0.34 mm looser than drawn. The holder bends 0.92 mm, the cover 0.45 mm, so the cover loses three quarters and the holder a third. With that loss the new covers would hold about 3x and 7x the first one, still under the holder.
- If the solve were right instead, 4x would pull off at about the holder's own 33 N: squeeze to release.
- Printed at 100 % infill, as the solve assumes solid plastic. Plate: 119 layers, 19.7 g, 42 min. No support.
- Page: the push-up step (one plot, both force curves) and the section step show 2x and 4x side by side; other steps show the 2x; the print step shows both with their STL links.

## Limits
- The entry side is open for 6.5 mm above the cup's front edge, beside the barrel: not a dust seal.
- The light is drawn level with the holder. If it hangs lower, the cover has to enter lower by the same amount (about 22 mm to spare above the sample).
- Slot gap 0.25 mm, latch 0.45 mm and preload 0.15 mm are starting values.

## Print (2026-12-30)
A1 mini, same settings as the first holder (0.20 mm, 2 walls, 15 % infill, PLA Basic, textured plate). Holder with slots and cover on one plate, `cad/drop_in_cover_plate.3mf`: 140 layers, 28.6 g, 1 h 1 min; started 00:39. No support material in the slice.

## TODO
- [x] CAD, path check, solve, page, README
- [x] Fresh-context audit
- [x] Print both parts (finished 2026-12-30 01:40)
- [x] First cover tried: almost no holding force
- [x] Print the 2x and 4x covers (finished 2026-12-30 08:55)
- [x] 2x tried: "2x is great". 4x result not recorded
