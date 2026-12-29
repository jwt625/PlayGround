# DevLog-001: snap adapter for an AmScope LED ring light

Date: 2026-12-28. Status: CAD, coarse solve and page done; first print started 22:13. Authors: Claude, at Wentao Jiang's request.

## Request
Adapter that goes on like the slide-on cover, with more force because it carries the ring light, and countersunk holes for the light's three set screws. Light: 3.5 in outside, 6 cm bore, 1 in to 3 cm tall ("try match it"). Second page showing the screws setting into the adapter, and light plus adapter going on and off the objective together.

## Decisions
- Height 28 mm, the middle of the range given. Outside 57 mm, 1.5 mm clear of a 60 mm bore (listings: 61 to 62.5).
- Two walls: six 1.2 mm fingers inside, a 6.5 mm rigid sleeve outside. Set screws load only the sleeve, so the snap stays free.
- Holds the grip ring by both edges: 45 degree lip behind, matching cone in front. The nose stays uncovered.
- Holes: 8 mm 90 degree countersink into a blind 3.6 mm hole. M3 tips drop in, M4 tips stop on the cone. The light has no axial stop, so its unknown screw height only shifts it relative to the adapter.
- For the chamfered-nose objective only; the older one has a longer grip ring (15.6 against 15.1 mm).

## Force iterations (coarse, friction 0.3)
| Finger, slot, slot end | Load on ring | Pull off, wedge estimate |
|---|---|---|
| 2.0, 3, 43.5 mm | 98 N | about 180 N |
| 1.5, 3, 43.5 | 60 | 111 |
| 1.2, 4, 45 | 29 | 54 |
| 1.2, 5, 45, built | 24 | 45 |
| 1.2, 7, 45 | 17 | 31 |

Built: along the solved path, on 23 N (18 to 33), off 33 N (26 to 46), strain 0.6 %. Light plus adapter weigh about 2.9 N (250 g light from listings, 42 g adapter).

## Checks
- STL watertight, one body. Past 45 degrees only at the tops of the three screw holes and the 0.8 mm bed-edge chamfer tessellation.
- Solved fingers never enter the objective over the whole travel. Light level with the adapter needs 28 mm below the nose; the stage (34 mm) can stay.

## Print (2026-12-28)
A1 mini, same settings as the covers (0.20 mm, 2 walls, 15 % infill, PLA Basic). 140 layers, 20.3 g, 46 min; no supports generated. Plate: `cad/ringlight_adapter_plate.3mf`.

## TODO
- [ ] Measure the light: bore, screw tip diameter, screw height, total height; adjust `ringlight` and `adapter` in `config/params.yaml`
- [ ] Fit check on the light and the objective
