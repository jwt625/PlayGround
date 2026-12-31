# DevLog-003: XY drive, module stand, assembly animation

Date: 2026-12-30. Status: ready for his review; nothing ordered or printed. Authors: Claude, at Wentao Jiang's request.

## Request
1. Build the assembly; show the assembling process as a scrolling animation, and the final assembly for review, including any 3D-printed parts needed.
2. Remote shutter may be used.
3. Read the photos he supplied of the paper specs and of his rig, and distill them into the project docs.

## Decisions
- Stage MAXY-90C-25, exact geometry from the vendor STEP (`references/vendor/`, not committed): 90 x 90 x 40 mm, 25 mm travel, knobs 13 mm across ending 86.5 mm outside the stage. It replaces the 4-way slider on his base plate.
- Drive: split gear clamped on each knob, long pinion on a NEMA 11 motor beside it, so the knob can move 25 mm along its axis while turning. Same printed motor clamp on both axes, gripping the vendor's micrometer block; the upper motor rides with the middle plate.
- One homing switch per axis, tripped by the gear at the retracted end.
- Adapter plate on the base plate's 1/4-20 threaded holes, slotted because the hole map is only good to about 2 mm.
- Module stand: tilting cradle with the turntable on top of it (the camera looks straight down, so a turntable below the tilt would only rotate the picture), stops at 0, 35, 45, 55 degrees, width inserts 18.35 and 22.58 mm, soft jaws for boards.

## Shared frame and files
- mm. Z up, Z = 0 at the top of the base plate. Origin on the lens axis. +Y points away from the pillar (toward the operator), pillar at -Y; right-handed, so +X is on the left of an operator who stands in front and faces the pillar..
- `config/params.yaml`: printed parts, drive, stage. `config/rig.yaml`: stand, rail, optics, camera, each value with its basis (paper spec, drawing, photo estimate).
- `cad/manifest_printed.json`, `cad/manifest_rig.json`: list of `{id, name, file (STL path), kind: printed|bought|existing, color, metal, rough, pos [x,y,z], rot [3x3 row-major], group, qty}`. STL in the part's own frame, pos and rot place it in the assembly. Motions: `cad/motions.json`.

## TODO
- [x] Rig model and distilled docs
- [x] Printed parts, interference and motion checks, STEP, STL, print plates
- [x] Remote shutter, stage control, tile run on simulated devices
- [x] Scroll page: assembly steps, tile scan, module stand, final assembly
- [x] Fresh-context audit, fixes (DevLog-004, Independent review)
- [ ] His review of the page
- [ ] Ask the vendor about the return spring, then order the stage
- [ ] Measure the real stage and base plate, update `config/params.yaml`, rebuild
- [ ] First print: one clamp, one gear pair, one carrier

## Result, 2026-12-30
- Page: `outputs/xy-stage-assembly.html`, 18 steps, last step is a review mode with both lens setups. Rebuild after a CAD change: `uv run python scripts/export_web.py`, `node web/build.mjs`, `uv run python scripts/check_page.py`.
- Rig facts and settings: `references/his_rig.md`. Parts, checks, wiring: DevLog-004. Shutter and tile run: DevLog-005.
- The changes made after the independent review were checked by the builder's scripts and by eye on the page, not by a second independent review.
- Cable routes on the page are sketches.

## 2026-12-30: screw motion corrected
- Wentao: "a lot of your screw turning animations are wrong." Cause: every screw spun about its exploded-view direction instead of its own axis, slid in along that same slanted line, and always made 5 turns whatever its thread. The hand wheel and end-plate screws of the old slider, and the thumbscrews, spun while they were only being carried.
- Now `export_web.py` gives each fastener its axis, thread pitch (ISO coarse, 1/4-20) and engaged length, measured from the nut, insert or threaded hole its shank meets. The page moves it straight down its hole, then turns it one pitch per turn, clockwise from the head going in, the reverse coming out. Carried parts do not turn.
- Order corrected: pinion on, then its set screw. Box washer, then its screw. At the lens swap: set screws, carrier, plate screws, plate, then the lens assembly in one piece, clamp screw, clamps.
- Camera moved so the slider screw (from below) and the rear stage screws can be seen.
- New `scripts/check_screws.py` reads the placed meshes through the whole story: axis, sideways slip, pitch, threaded part present and in line, free path above the head. The old animation fails it in most steps with screws.
- Hidden from the default view: clamp screw behind the carriage, turntable set screw behind the module.

## Print plates at the end of the page, 2026-12-30
- Asked by Wentao: show each build plate one by one after the assembly, then all of them together. Source: `web/src/plates.js`; layouts are read from the `.3mf` files by `plates()` in `scripts/export_web.py`, which stops if a file no longer matches its part.
- Manual: test plate, plates 1 to 5, overview (26 steps in all). Motorized: two test plates, plates 1 to 7, overview (37). Page plates 6 and 7 are `cad/motor_stand/plates/plate_1_motor_base.3mf` and `plate_2_motor_top.3mf`.
- Motorized, plate 3: only the OSFP carrier and a front stop are needed; the rest is drawn gray. There is no separate print file for these two pieces.
- Review is no longer the last step, so the plain wheel scrolls on; zoom there is pinch or Ctrl + wheel.
- Left/right orbit was reversed, fixed.
- Heat-set inserts instead of nuts everywhere: considered, dropped by Wentao (too much redesign). Nuts stay.
- Checks: page 49 of 49, screws and gears pass in both versions.

## Purchase list and open points on the page, 2026-12-30
- Asked by Wentao: the purchase list goes into the page; everything he has to review goes there. Two last steps after the print plates, `web/src/buy.js`, data in `config/purchase.json` (shops, links, prices, open points). `scripts/check_purchase.py` compares the counts with the design for both versions: no gaps.
- Totals before shipping and tax: manual $425.43 (without the Raspberry Pi $354.48), motorized $520.63 ($449.68). Not counted, listed as optional because Wentao has them at home: USB-C supply, microSD card, PLA, 22 AWG wire, heat-set inserts (7 needed; size not measured, hole 4.2 drawn for 4.6 outside), M3 screws x 6, x 8, x 16 (30 each, head type assumed socket) and M3 nuts (120) ($110.85 manual, $111.11 motorized). Capacitors (CAD 0.65 each) and the turn spring (no price shown) are not in it. These totals replace the older ones in DevLog-004 and 006, which left out switches, screws, wire and cords.
- Raspberry Pi now from Amazon at $70.95 (Wentao's listing, reseller STOCKYFY). Two pies over the table, by part and by shop, follow the version; optional lines are left out.
- Amazon stages: Keenso SEMY100-AC ($113.85 against $166.84) does not fit as drawn: table 100 mm, height 40, base holes 90 apart, no top M4 at 80. MPositioning T90XY-25C, same outer size as the drawn stage, is $328 on Amazon (seen by Wentao): rejected. The Keenso is an open point; the drawn stage stays on the list.
- Gutekunst does not sell to private buyers. Substitutes tried in a scratch copy of the CAD: tilt Lee Spring LC 035D 09 M (3.047 N/mm, free 22.23, solid 8.2, drawn length would be 17.15), turn Century 2555CS (1.93 N/mm, free 12.7, solid 5.59, drawn length would be 8.0). No printed part changes. Turn collar gap 1.01 mm at 8.0, 0.45 mm at 9.9 (coefficient 0.5). At a coefficient of 0.2 the turn spring would be 5.7 long, 0.1 above solid: then set 59 N mm. `config/motor_stand.yaml` and the CAD still show the Gutekunst springs.
- Tape: CS Hyde UHMW-PE, 0.127 mm, instead of 3M 5490.
- 24 V supply: at most 2 x I2 x R per motor = 7.4 W (NEMA 11, 9.2 ohm, 634 mA) and 7.1 W (NEMA 14, 30 ohm, 343 mA), 29 W for four, before driver losses; supply 60 W.
- Raspberry Pi 4: out of stock at the US shops checked.
- 2026-12-30: open points cut from 18 to 5 on Wentao's request ("too noisy"; low-risk and made-up items out, similar ones together). Rule for this list: only what needs his decision or a measurement, one line per action; no guessed risks, no items he has at home, work in progress in one line. Dropped: stage following its micrometer (nonsense), Raspberry Pi timing, tools, search result prices, spring substitutes (in the notes of those lines), battery light.
