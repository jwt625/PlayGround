# Etch masks

**Nothing here has been fabricated.** These are layouts of simulated designs; no plate, mask or process has been tried.

| File | Version | Plates | Pixels | Rectangles | MB | Relief face |
|---|---|---|---|---|---|---|
| horse.oas | 7b34062274ade58b | 2 | 1024 x 1024, 4 um | 1997655 | 2.74 | plate 1: exit, plate 2: entry |
| clock.oas | 279db83a43b8f1fc | 3 | 1024 x 1024, 4 um | 2838055 | 4.07 | plate 1: exit, plate 2: entry, plate 3: entry |
| snow.oas | b8db84fcf3b102ca | 2 | 1024 x 1024, 4 um | 1996248 | 2.74 | plate 1: exit, plate 2: entry |

Version is the "version" field of the published `reel.json` the masks were made from.

The Earth reel is not here: it needs a 4-wave, 256-level relief, which four binary masks cannot make.

## Etch table
Fused silica, n = 1.46071 at 532 nm (Malitson 1965). One wave of relief = 1154.7 nm.

| Mask | Layer | Fraction of a wave | Depth (nm) |
|---|---|---|---|
| 1 | 1/0 | 1/2 | 577.4 |
| 2 | 2/0 | 1/4 | 288.7 |
| 3 | 3/0 | 1/8 | 144.3 |
| 4 | 4/0 | 1/16 | 72.2 |

All four together: 1082.6 nm.

- Drawn = etched. Glass left standing: level = 15 - (8 x mask 1 + 4 x mask 2 + 2 x mask 3 + mask 4), and the PNG value is
  16 x level. More glass means more delay.
- Layer 10/0 is the clear aperture: the opening in an opaque stop, not an etch. The simulations assume it on every plate.
- Mask 1 also carries the label, the angle ring and the frames for registration; masks 2 to 4 drop a square into theirs
  at each corner (left to right on the right side, mirrored on the left: mask 4, 3, 2).

## Which way round
- The plate PNGs, and the wall picture, are drawn as seen looking along the light, from the laser to the wall:
  x to the right, y up. PNG row 0 is the lowest y, so a PNG opened in a viewer appears upside down.
- Plate 1 is fixed and has its relief on the exit face. Plate 2 has it on the entry face, so the two reliefs face each
  other across 50 um of air. In the clock, light then crosses 500 um of glass (the substrate of plate 2) and 50 um of air
  and meets plate 3, relief on its entry face. This is what the gaps in the simulation say.
- Every layout is drawn as seen looking at the relief from outside the glass. For entry faces that is the PNG
  orientation. For plate 1 you look against the light, so its layout is mirrored left to right. The label is not mirrored:
  if it reads correctly, you are looking at the relief.
- A mask shop may need a further mirror for chrome-down exposure. That is its usual convention and is not applied here.

## Angle
The triangle marks zero, at +y. All plates at zero: triangles aligned. Positive angles are counter-clockwise looking along
the light (as on the entry-face layouts). Long marks on a turning plate are the frame angles: 24 degrees apart
for the horse, 12 for the snow crystal, 30 for the clock's hour plate, 6 for its minute plate. Short marks fill in every 6 degrees.

## Check
`scripts/export_masks.py` reads each file back, expands and rasterises the rectangles, undoes the mirror and compares with
the published PNG. It stops with an error on any differing pixel, off-grid edge or overlap. The files listed passed.
OASIS is used instead of GDSII because it stores repeated rectangles once; GDSII spends 64 bytes on
each rectangle, about 437 MB for these files.
