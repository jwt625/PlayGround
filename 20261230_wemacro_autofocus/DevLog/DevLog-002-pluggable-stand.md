# DevLog-002: printed stand for QSFP and OSFP modules, near-isometric focus stacks

Date: 2026-12-30. Status: designed and checked in CAD (DevLog-004), not printed. The proposal below is superseded where it differs: the turntable is on top of the tilting plate, and the lens axis is 70.5 mm from the plate front. Authors: Claude, at Wentao Jiang's request.

## Request
3D-printed sample holder and stand for various QSFP and OSFP pluggables, to focus stack with the Canon MP-E 65mm f/2.8 1-5x Macro at a near-isometric angle. Same project folder. Come back with a proposal.

## TODO
- [x] Module dimensions (`references/pluggable_dimensions.md`)
- [x] Rail, stand and lens facts (`references/rig_and_lens.md`)
- [x] View geometry: field, depth, frames, clearance
- [x] Proposal
- [x] His decision: build it
- [ ] Hand measurements
- [x] CAD, clearance check (DevLog-004)
- [ ] First print

## Target, clarified by him 2026-12-30
Whole-module frames are not needed. Goal: cover the most interesting optoelectronic components, to retake and rewrite the teardown post https://outside5sigma.com/teardown/100G-200G-400G-800G/ with better gear and pictures.

Shot list drawn from the 2025 photos in that post:
| Module | Subjects |
|---|---|
| Intel 100G CWDM4 | InP coupons on the PIC, driver on the modulator section, echelle grating mux, receiver chip with fiber block and TIA |
| Innolight 200G QSFP56 FR4 | four laser carriers with lenses, thin film filter mux block, isolator or circulator, receiver with TIA |
| Cisco Finisar 400G DR4 | lasers with lens and isolators, modulator chip, wire bonds, fiber ribbon |
| Innolight 400G OSFP DR4+ | lidded transmitter with four lenses, receiver lens array and TIA |
| Innolight 800G OSFP PSM8 | large optical engine under the amber lid, two side receivers with fibers, wire-bonded die |

Consequences:
- Subjects sit inside an open shell, so the shell's side wall matters. At true isometric (35.3 degrees above the board, turned 45 degrees) a wall hides a strip of board about as wide as the wall is high above it.
- MP-E frames: 2x = 11.2 x 7.5 mm, 3x = 7.4 x 5.0 mm, 5x = 4.5 x 3.0 mm.
- Flat chips (PIC, TIA, receiver) go under the 10x, square on, with the XY stage. Three-dimensional parts go under the MP-E, tilted.

## Proposal
Tilting cradle on a turntable, on the XY stage. Camera stays vertical; the stand has no documented tilt between vertical and horizontal.
- Tilt stops at 0, 35, 45, 55 degrees; full rotation with stops every 45. True isometric is 54.7 degrees tilt.
- The module slides lengthwise so the chosen part sits on the tilt axis and stays centered and near focus when tilted.
- Inserts: 18.35 mm (QSFP28, QSFP56, QSFP-DD), 22.58 mm (OSFP), soft jaws for a bare board. Shell held from below and on the outer side walls behind the latch pocket; an end stop carries the tilt load.
- Tilt axis about 60 mm above the stage top: the long end of an OSFP drops up to 53 mm at 55 degrees (calculated).
- Matte black, fits the A1 mini.

Gap between the MP-E barrel and the module, mm (calculated; barrel 62 mm across is a photo estimate; module turned 45 degrees, part at mid length, the worst place):
| | 2x | 3x | 4x | 5x |
|---|---|---|---|---|
| QSFP-DD, tilt 45 / 55 | 35 / 32 | 23 / 20 | 16 / 13 | 13 / 10 |
| OSFP, tilt 45 / 55 | 29 / 22 | 17 / 10 | 10 / 3 | 7 / 0 |
With the part 25 mm from the front and the long end pointing down, OSFP at 55 degrees keeps 15 mm at 5x. Tilting straight across the short side keeps 27 mm.

Frames per stack (estimate, board plane only): 2x f/2.8 about 300, 2x f/4 about 150, 5x f/2.8 about 170.

## To measure by hand
1. Shell wall top above the board next to the optics, each module
2. MP-E barrel diameter at the front
3. Base plate to MP-E front, at both ends of the rail
