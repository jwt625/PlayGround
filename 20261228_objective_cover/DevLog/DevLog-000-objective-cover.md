# DevLog-000: snap covers for the Mitutoyo M Plan Apo 10x

Date: 2026-12-28. Status: page and CAD done, first print running. Authors: Claude, at Wentao Jiang's request.

## Request
Printable cover with a flexure that grabs the hand-grip edges; objective model; cover model; scroll-animated HTML page with basic physics and deformation, using the fractal memory page (advanced-packaging-atlas DevLog-022) as the pattern.

Answers: fit both noses (his has the chamfered nose and yellow band); cover goes on the exposed front end while the objective is mounted; PLA; two versions, one that clicks on from the side and slides up, one that slides on. Later: no serious FEM, order of magnitude is enough, use it to iterate a few generations.

## Decisions
- Hook behind the rear edge of the grip ring (0.9 mm radial, 45 degrees), 23 mm from the mounting shoulder.
- One cup fits both noses: cone seat inside r 15 mm takes the chamfer, the flat ledge outside it takes the older flat shoulder. Floor clears the lens by 2.0 and 0.7 mm.
- Lip is still bent 0.2 mm when seated, so the 45 degree catch takes up print tolerance.
- Side arms start as a 45 degree edge from the cup, so nothing needs support.

## Design generations (`outputs/generations.jsonl`)
1. Side-click lips at 56 to 100 degrees: seated 1 mm off centre and needed about 31 N. Rejected.
2. Lips forward, more wrap: centred, 7.6 N on, 12 N off.
3. Slide-on fingers lengthened and slots widened: push from about 17 N to 5 to 7 N.
4. Narrower spine, 120 degree wrap, lips at 92 to 110 degrees: about 6 N on, 10 N off, lowest stress across layers. Built.

## Bugs found
- The bevel on the arm tips cut through the cup rim and floor (small square holes). Seen in a render, fixed before slicing; STL watertight, Euler number 2, no overhang beyond 45 degrees.

## Limits
- Forces are coarse linear-elastic, frictionless contact with friction added afterwards (0.2 to 0.45 assumed). Grip-ring grooves are left out of the contact. The slide-on force while the lip climbs the ring edge is averaged over about 0.7 mm; single poses reach 8 N.
- Ring position is scaled off drawings; the older model's is about 0.3 mm uncertain.

## Print (2026-12-28)
A1 mini, settings unchanged from the lens cap project of that afternoon (0.20 mm, 2 walls, 15 % infill, PLA Basic, textured plate). 218 layers, 18.2 g, 46 min; started 20:23. Supports are enabled in that project but the slicer generated none.

## TODO
- [x] Dimensions, CAD, solve, page, interaction check
- [x] Fit check on the real objective (2026-12-28): "the prints are working great"; clearances unchanged

## Audit (2026-12-28, fresh-context subagent)
- CAD: seated and along both paths only the flexing lips and arms touch the objective, for both noses. No print defect.
- Page, fixed: gap section now edge-on so the 2.0 and 0.7 mm gaps are visible; stage is down before the slide-on cover appears; lips flex when the objective lifts out; force plot ticks; plot dot; 9.7 g.
- Part numbers: Mitutoyo's older brochure lists the rubber-ring shape as 378-803-2, the French catalog p446 draws it under 378-803-3. The page labels by nose shape.
- Known and left: on phones the force panel covers a corner of the cup.
