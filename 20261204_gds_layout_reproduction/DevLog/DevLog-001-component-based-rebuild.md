# DevLog-001: Component-based rebuild

Started 2026-12-04. Follows DevLog-000.

## Why
User direction (2026-12-04): "identify and use actual components instead of bruteforce near perfect match". The DevLog-000 build traced pixels into polygons (kept as `scripts/layout/`, `outputs/layout_traced.gds`, `outputs/compare_traced/`). The rebuild uses real gdsfactory component cells with physical parameters, placed at measured positions and connected with gdsfactory routing. Closeness to the micrograph is still checked with the render/compare harness, but the geometry comes from components, not traced pixels.

## Component inventory (as built)
| Block | Micrograph evidence | gdsfactory cell |
|---|---|---|
| Delay spiral x3 | double Archimedean, ~10 rings, S-bend centre, both ends exit at the top | custom `spiral_double_asym` (stock `spiral_double` construction; unequal arm loops per spiral so both ends exit at the top) |
| MZI stage x3 | 1x2 split, straight arms 37 px apart, combiner, metal contacts only at the lower-arm ends | custom `mzi_sbend` (Y-branches + `bend_s` offsets + `straight_heater_metal` on the lower arm); stock `mzi` needs >= ~51 px arm separation at R 10 um |
| 2x1 merge before each MZI | drop from above and spiral lead from below join | custom `y_branch`, reversed |
| Top-bus phase shifters x4 | ~207 px heaters, metal only at the ends; bus = four separate parallel waveguides | `straight_heater_metal` |
| Vertical-drop heaters x4 | metal contacts at both ends of each drop | `straight_heater_metal`, rotated |
| Combiner at bus end | four tracks converge into a trapezoid + bar | `combiner_fpr_bar` (`free_propagation_region` 4->1 + short wide section; bar function unidentified) |
| Output splitter (iv) | Y with smooth arms | custom `y_branch` |
| Grating couplers x6 | focusing; taper 20 px into 20 x 22 px grating, 152.4 px pitch | `grating_coupler_elliptical` (taper 16.6 um default, fan 31 deg, 24 periods) |
| Loopbacks | U-loop to the top edge, C-loop between the bottom two GCs | `gf.routing.route_single` |
| Spiral leads | C lead from arm A into the merge, diagonal from the previous stage into arm B | `_c_lead` (`gf.path` arcs + straights, radius 22 px measured), `route_dubins` |
| Metal fan-in | 14 left-edge + 8 bottom-edge traces | `route_bundle_electrical` + `route_single` (wire corners) from edge ports to heater vias |

## Assumptions
- Scale 0.833 um/px from the 127 um fiber-array pitch assumption (config/components.yaml).
- Waveguide: gdsfactory generic PDK default `strip` cross-section (default width and radius), per user 2026-12-04. Render dilates WG by 2 px to emulate blur (render only).
- Spirals drawn circular; the ~8% vertical stretch measured in the micrograph is treated as image distortion.

## How to run
- Build: `../20251129_gdsfactory/.venv/bin/python scripts/build_pic.py` -> `outputs/layout.gds` (top `pic_top`); `--ports` prints all ports in px.
- Full-frame compare: `../20251129_gdsfactory/.venv/bin/python scripts/render_compare.py outputs/layout.gds --config config/components.yaml --outdir outputs/compare`
- Region figure: `../20251129_gdsfactory/.venv/bin/python scripts/make_roi_figure.py --crop x0 y0 x1 y1 --zoom Z --out outputs/roi_NAME.png` (crop in micrograph px; wide crops stack vertically; `--wg-dilate-out-px 0.5` keeps grating teeth resolved at zoom >= 4).

## TODO
- [x] Harness: `--config`, render classes, render-only dilation (verified: traced build reproduces metal IoU 0.7468)
- [x] Agent A: devices + optical netlist
- [x] Agent B: metal routing
- [x] Audit (fresh context)
- [x] Audit findings reviewed; user decided 2026-12-04 not to fix (see Open audit findings)
- [ ] README

## User feedback this session (2026-12-04)
1. "identify and use actual components instead of bruteforce near perfect match": pixel tracing was the wrong method; the deliverable is a component netlist with physical parameters, judged visually against the micrograph.
2. "Do not blow up the scope. Just assume the wg width to be standard and default from gdsfactory": the source-paper search was not asked for and should not have been run. Use gdsfactory defaults for anything the image cannot resolve.
3. "the spiral output is intersecting waveguides. Swap the two ports of it.": topology errors at port assignment level are caught by the user, so check waveguide crossings numerically before reporting.
4. "improve the routing near the spiral output so that it matches the ref image better": the exit lead shape (C bend, diagonal angle) is part of the expected fidelity, not only connectivity.
5. "the GCs are focusing": component identity matters more than outline fit; a rectangular GC that fits the dark square was still wrong.
6. "why does it not look like focusing grating?": the render hid the identifying feature; shared figures must show the component's real geometry.
7. Wanted three shareable region comparison PNGs (micrograph | layout), each a different type of region.
8. Audit findings: no fixes wanted for now.

## Learnings
- Identify components first, then measure only their parameters and anchors. Tracing gives a high IoU but no usable netlist; the user rejected it.
- Do not research sources the user did not ask for. When a dimension is unresolvable, take the gdsfactory default and tag it `[assumed]`.
- Check component identity against the micrograph's tell-tale features (focusing fan vs rectangular grating, Y-branch vs MMI) before tuning dimensions.
- Port assignment on multi-port cells (spiral arms) decides whether leads cross. Run the WG polygon-overlap check (pairwise boolean AND between WG polygons) after every topology change, and validate the checker on a known-bad build.
- Stock-cell limits that forced custom cells here: `spiral_double` forces equal arm loops (ends 180 deg apart); `mzi` with 90-deg bends cannot reach 37 px arm separation at R 10 um; the generic PDK has no Y-branch cell (`mmi1x2_with_sbend` exists as a stock alternative, found by the audit).
- Render pitfalls: a slab layer drawn above the teeth hides a grating; upscaling a native-resolution render cannot show sub-pixel features. Render region figures directly from the GDS at the target zoom and keep render-only blur emulation out of fine features.
- Parallel subagents work when each owns exactly one file and shares a frozen harness; hand-offs need explicit seam coordinates (spiral lead ends vs coupler junctions).
- A fresh-context audit is still worth running after visual sign-off: it found the 5.75 um S-bend radius (below the 10 um default) and two metal loop-back artifacts that the renders did not show.

## Open audit findings (not fixed, per user 2026-12-04)
1. MZI arm S-bends: min radius 5.75 um < 10 um strip default (`cells.py` `mzi_sbend`, `sbend_dx_um: 16`).
2. Metal contact branches for ps1_r and mzi3_bot_r are `route_single` loop-backs that leave extra metal blocks.
3. Arm-B diagonals 15-22 px below the micrograph line; gc3 input lead up to 11 px off.
4. Combiner bar to Y-splitter: the micrograph may show a ~13 px gap; layout joins them.
5. Metal waypoints and per-net widths copied from the traced version (borderline tracing); simpler alternative: one width per group, bundle router sets pitch.
6. Minor: four traces barely overlap their vias; 1 nm notches at angled spiral joins; 41 width-ignored warnings in metal routing.

## Progress
- 2026-12-04: traced build moved to `outputs/layout_traced.gds`; harness refactored; config/components.yaml written; research and Agent A launched.
- 2026-12-04: source paper NOT found (~30 searches; candidates checked and rejected: Staffoli et al. Photonics Research 11(5) 878 (2023) and Staffoli PhD thesis (Trento); arXiv 2207.14424, 2502.08245, 2504.15044, 2503.19911; others listed in the research report). Unverified leads: Lin et al. Results in Physics 65 107982 (2024) (403), Liao et al. Opt. Express 23(9) 12161 (2015) (anti-bot). Inference only: building blocks resemble a SiEPIC / Applied Nanotools SOI MPW chip (500 nm strip WG, Y-branches, TE GCs at 127 um pitch, TiW heaters + Au routing). Forwarded to Agent A as a hint; dimensions stay image-measured.
- 2026-12-04: Agent A done. `scripts/pic/{cells,chip}.py`, `scripts/build_pic.py` -> `outputs/layout.gds` (top `pic_top`). Default `strip` (0.5 um, R 10 um) everywhere. Cells: custom `spiral_double_asym` (spiral_double construction, unequal arm loops 5.0/4.55 so both ends exit at the top), custom `mzi_sbend` (gf `mzi` min arm separation ~51 px at R 10 um vs 37 px measured), custom `y_branch` (stem taper + bend_s arms; generic PDK has none), `straight_heater_metal` x4 bus + x4 vertical drops + 1 per MZI lower arm, `combiner_fpr_bar` (free_propagation_region 4->1 + bar), `grating_coupler_rectangular` x6. Topology: bus = four separate parallel waveguides (one per drop), each drop has a heater, merge Y before each MZI (drop -> upper port, spiral arm B -> lower). 22 heater via ports exposed. Agent B (metal routing) launched.
- 2026-12-04: Agent B done. `scripts/pic/metal.py`: 22 nets from chip-edge ports (14 left, 8 bottom) to heater vias via `route_bundle_electrical` (groups left_l, bottom, bottom_right) and `route_single` with waypoints, M3 `metal_routing` xs, measured widths. 0 overlapping net pairs. Metal IoU 0.699 (traced 0.747); gap mostly from bowed lower-left bands that straight bundles cannot follow. Ambiguities: L02 and L07 both land on ps2_l; ps1_r modelled as sharing the ps2_l contact (join hidden under a waveguide). Final render in `outputs/compare/`. Fresh-context audit launched.
- 2026-12-04: user correction: the paper search was out of scope. No research; waveguide = gdsfactory default strip. Agent A told to drop the SiEPIC-inference comments.
- 2026-12-04: user correction: spiral output leads intersected waveguides. Swapped the two spiral ports in `scripts/pic/chip.py` (arm B `o2` -> previous stage / drop vh1; arm A `o1` -> merge). WG polygon-overlap check: 3 crossings before (px ~(249,471), (654,470), (1052,470)), 0 after. Metal unchanged (IoU 0.699).
- 2026-12-04: user: improve routing near the spiral outputs. Arm A -> merge lead is now a C (`_c_lead` in chip.py: right-hand arc to north, vertical straight, 90 deg arc to east, straight into the merge port; radius 22 px measured from the micrograph's C, spiral 1 bulge y 431-475, leftmost x ~245). Per-spiral arm loops so arm A ends at the ring top just west of its merge port (x 270 / 675 / 1070) and arm B ~12 deg further CCW, which makes the diagonals shallower (~30 deg, as in the image). WG overlap check: 0. Remaining: circular spirals sit ~10 px lower at the top than the vertically stretched micrograph rings, so the C has a short vertical straight.
- 2026-12-04: shareable region figure `outputs/roi_output_couplers.png` (combiner, Y-splitter, six grating couplers, loopbacks; micrograph | layout), generated by `scripts/make_roi_figure.py --crop 1270 40 1570 880 --zoom 1.6`.
- 2026-12-04: user: GCs are focusing. Switched to `grating_coupler_elliptical` (taper 20 px = 16.6 um default, fan angle 31 deg so the fan ends 22 px tall, 24 periods = 20 px grating). Render fix: grating slab (2/0) is its own render class drawn under the WG-layer teeth (it had covered them); region figures now render the GDS directly at the zoomed resolution so teeth (0.69 um period, < 1 micrograph px) are resolved.
- 2026-12-04: three shareable region figures (micrograph | layout), `scripts/make_roi_figure.py`: `outputs/roi_output_couplers.png` (combiner, Y-splitter, focusing GCs; crop 1330 40 1520 400, zoom 4), `outputs/roi_spiral_mzi.png` (spiral 1 + MZI 1; crop 120 380 600 770, zoom 3), `outputs/roi_heater_bus.png` (top phase shifters + drops; crop 120 85 960 215, zoom 2.5, stacked).
- 2026-12-04: fresh-context audit (read-only) results. Passed: no raw polygons in scripts/pic, default strip everywhere, all optical ports mated except the intended top-edge exit, no WG overlaps, 22 metal nets land on one contact each, no metal shorts, every heater has two distinct nets, klayout reads cleanly. Open findings (not yet fixed, pending user): (1) MZI arm S-bends min radius 5.75 um < 10 um default; (2) two metal contact branches (ps1_r, mzi3_bot_r) are route_single loop-backs leaving extra metal blobs; (3) arm-B diagonals 15-22 px below the image line; (4) gc3 input lead up to 11 px off; (5) combiner bar to Y-splitter: image may show a ~13 px gap, layout joins them; (6) metal waypoints and per-net widths copied from the traced version (borderline tracing); (8) `mmi1x2_with_sbend` exists as a stock alternative to the custom y_branch; (9) four traces barely overlap their vias; (10) 1 nm notches at angled spiral joins; (13) 41 width-ignored warnings in metal routing.
- 2026-12-04: user: no fixes for the audit findings. DevLogs updated with session feedback and learnings.
