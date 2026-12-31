# DevLog-012: box for one controller board, and the choice on the page

2026-12-30. The motorized version comes in two controller variants: four Pololu boards in two boxes (default, unchanged) and one board for all four motors in one box (new). The box takes the BIGTREETECH SKR Pico V1.0 and our own board (DevLog-010).
**Nothing is printed, bought or measured. All checks are on drawings.** The software for the board is in DevLog-011.

## TODO
- [x] Box and cover, print plate, checks for both boards
- [x] Page: choice "Controllers: Four Pololu boards / One board", steps, cables, plates, purchase list, checks
- [ ] Merge the page patch into the project (this file was added first)
- [ ] With an SKR Pico in hand: measure the heat sink, the 24 V terminal and the socket widths
- [ ] Our own board: layout, then compare its real connector positions with `config/one_board_box.yaml`

## Files
| File | Content |
|---|---|
| `config/one_board_box.yaml` | all sizes, each with its basis |
| `scripts/cad_one_board.py` | box, cover, both boards, plugs, fuse holder; `plate <printer .3mf>` writes and slices the print plate |
| `scripts/check_one_board.py` | parts `parts fit order tools rig`, and `travel:<osfp or qsfp>:<tilts>` for collisions |
| `cad/one_board/`, `cad/manifest_one_board.json`, `cad/bom_one_board.json` | written by the first script |

Order: `cad_motor_stand.py`, `cad_one_board.py plate <F>`, `export_web.py`, `node web/build.mjs`.

## The box
- 140.8 x 115.1 x 32.2 mm with its ear and noses. Same threaded hole of the base plate as the present box. The Raspberry Pi tray and its cover are reused unchanged and sit at the same height as in the manual version, rim at 26.4.
- Board on 5 mm posts, 17.4 free above it. Motor plugs face the stage (12.3 lane, two open slots), switch plugs face the outer wall (15 lane), their leads enter through a slot at the operator's end.
- The turn switch plug sits at the edge on our board and stands inside the board on the SKR Pico. Both have room.
- USB-C through a window in the end wall. 24 V enters at the front, then fuse, hand switch, board. The fuse (5 x 20 mm) is changed from outside.
- Air: floor slots under the drivers, slots in the outer wall, out through the slots of the tray. No thermal calculation was made.
- The tray's third lid screw would stand in the board. Two noses on the outer wall hold that edge instead: set the tray down 3 mm toward the stage, push it under, then two screws.

## Checks (2026-12-30)
| Check | Result |
|---|---|
| Fit, both boards | no overlaps; board to tray 7.3 (SKR without heat sink), 5.9 (own); plugs to box 2.0; solder pins 1.2 above the floor |
| Assembly order, screwdriver room | ok for both boards |
| Against the rig | nearest 2.4, a foot screw |
| Stage, drives and base, 5 stage positions | nearest 5.7, a washer of the adapter plate |
| Modules, all turns and slides at tilt 0 to 55, also poses the software refuses | nearest 18.9 (OSFP, tilt 55), 39.8 (QSFP, tilt 55) |
| Page | all parts of `check_page.py` with the new part `one`; `check_purchase.py`, `check_screws.py`, `check_gears.py`, `check_measure.py` pass. Steps, parts and purchase rows of the other two versions are the same as before |

The sweep samples 5 stage positions and 1080 poses per tilt; it is not a continuous proof.

## Print and purchase
- New plate 8: 2 h 15 min, 75 g. Left out with one board: cover on plate 1, controller box on plate 4, second box on plate 6 (times and weights sliced again without them).
- List total $390.22 with one board, $480.48 with four Pololu boards, before shipping and tax. Three lines have no dollar price and are not in the first total, among them the fuse holder (GBP 2.47, British shop) and the fuse.
- SKR Pico $39.85 from a search result; the shop page could not be opened. Our own board: about $140 to $170 for five with two assembled (estimate, DevLog-010).

## Unproven
- Height of the SKR's heat sink and of its 24 V terminal, socket widths (estimate 4.9 beyond the pins), room to bend the wires (estimate 5).
- Fit of the noses over the tray (0.15 play, chosen).

## Learned
- Ranking the pie colors over all three versions changed the pies of the four-board list. The ranking now uses the two older versions only; the one-board list gives freed colors to its own lines.
