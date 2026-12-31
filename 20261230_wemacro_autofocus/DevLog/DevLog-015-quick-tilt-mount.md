# DevLog-015: quick manual tilt mount on the 4-way slider

2026-12-31. Asked for at once, to start focus stacking with the MP-E 65 the same day.

## Plan of record (Wentao, 2026-12-31)
1. Manual tilt mount on the manual XY slider he has. This DevLog.
2. Fully motorized with bought motor controller boards.
3. Fully motorized with our own controller board.

## Current design: three loose wedges
His correction, 2026-12-31: the screw mount was over-complicated; one size (OSFP, QSFP must sit inside), near isometric, no screws, two or three swappable angles, very low infill.
- `scripts/cad_wedges.py` builds, checks and slices three one-piece wedges into `cad/wedges/`: 55 (54.7, true isometric), 45 and 30 degrees. The module is turned 45 degrees in the tilted seat and lies in a corner by its weight.
- Flat bottom, no pocket (his words, 2026-12-31: "I'll just put it on and rotate manually and arbitrarily"): a disc 64 mm wide that rests on the rubber. Turning it changes the picture only, not the viewing angle.
- Disc 2.0 mm thick, the same as the floor of the 2x objective cover, with a 3 mm chamfer where the upright meets it (both his request).
- As low as possible (his request, the camera moves down instead): the module's low end is 1 mm above the disc. The board surface is then 35 / 31 / 24 mm (OSFP, 55 / 45 / 30 degrees) above where the module's board is now.
- 2 walls, 8 percent infill, no support. 54 / 51 / 42 min and 20 / 20 / 18 g for 55 / 45 / 30 degrees; all three on one plate 111 min, 58 g. First version with the pocket: 82 min, 37 g each. Ready files: `cad/wedges/*.gcode.3mf`.
- Weight lies at most 16 mm from the middle of the plate (OSFP, 30 degrees; module weight of 90 g is a guess), plate edge at about 23.
- Any turn: module at least 7.8 mm above the slider's metal, at least 40 mm from the carriage at 2x and 5x, 60 mm from the rail (checked every 15 degrees).
- Calculated: no overlap with either module or the slider. Lens gap with OSFP at 2x / 4x / 5x: 55 degrees 18.7 / 3.0 / 0.6 mm, 45 degrees 24.9 / 8.4 / 5.8, 30 degrees 35.5 / 17.8 / 15.0. QSFP at least 15.5 mm.
- Print of all three started 2026-12-31 00:50 on the A1 mini (his go), 111 min.
- Not verified: not tried on the slider yet; the 62 mm barrel comes from a photo.
- Page: button "Tilt wedges" in `outputs/xy-stage-assembly.html` (or `#tilt-mount`), data from `cad/wedges/view.json`. Picture: `outputs/shots/tilt_wedges.png`.

## Superseded: screw mount (do not print `cad/quick_tilt/`)
`scripts/cad_quick_tilt.py` builds, checks and slices it. Three prints: base, QSFP carrier, OSFP carrier. Carriers are those of the module stand plus two ears.
- The base sits on the rubber of the slider's top plate (47 x 48, from photos) and the pocket takes plates of 46 to 53 mm, held by four screws. He says about 50 x 50.
- Board surface on the tilt axis, 136 above the stand's base plate. Rear of the module points down, against the hard stop.
- Angle holes at 0, 15, 30, 45, 55 degrees; any angle between by tightening the two pivot screws.
- Screws: 3 x M3 x 12 (two pivots, one angle pin), 4 x M3 x 16 (slider plate), 6 M3 nuts.
- Print: 184 min, 106 g, support only in the pocket of the base.

## Checked by calculation
- No contact with base or slider from 0 to 55 degrees, both modules.
- Lens gap, 62 mm barrel, lens over the axis: QSFP at least 9 mm at 1x to 5x. OSFP: 2x 16 mm and 3x 4 mm at 55 degrees; 4x 1.6 mm at 45, touches at 50; 5x 2.9 mm at 40, touches at 45.

## Not verified
- Nothing printed. Slider plate size and heights come from photos.
- MP-E foot to flange is not published, so the rail may have to be moved in its quick clamps.

