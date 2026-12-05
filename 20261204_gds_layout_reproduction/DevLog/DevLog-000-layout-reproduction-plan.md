# DevLog-000: Reproduce a micrograph layout in gdsfactory

Started 2026-12-04. Superseded by DevLog-001 (component-based rebuild): the pixel-traced build here is kept only as a reference (`scripts/layout/`, `outputs/layout_traced.gds`, `outputs/compare_traced/`).

## Goal
Reproduce the chip layout in `references/target_micrograph.png` (1678 x 948 px optical micrograph) as a gdsfactory GDS, as close to the image as possible. Ignore the dashed annotation boxes and the (i)-(v) labels.

## What is in the image
- Light grey metal: wide routing traces fanning in from the left and bottom edges, electrodes along the waveguide sections, vertical traces into the MZI region.
- Dark lines: waveguides (top bus with long phase-shifter sections, three lower couplers/MZI-like sections, crossings between stages, long vertical return waveguide at x ~ 1530 px).
- Three dense double (Archimedean) spirals with an S-bend at the center, partly under metal.
- Y-splitter near (1380, 145) px; five tapers ending in dark pads on the right edge; two U-loops between pads.

## Assumptions
- No scale bar: 1 px = 1 um (`config/layout.yaml: scale.um_per_px`); one knob rescales everything.
- Feature widths follow the apparent widths in the micrograph (optical blur widens thin waveguides), not a guessed fabrication width.
- Layers: WG 1/0, METAL 2/0, PAD 3/0 (pad = the dark brown squares at the taper ends; their function is not identifiable from the image).

## Method
- All geometry is measured in image pixels; `scripts/layout/common.py` maps px -> um (GDS origin = image bottom-left).
- `scripts/render_compare.py` renders the GDS in micrograph colors at the image pixel grid and writes compare / overlay / blend images plus a metal IoU (white annotation pixels ignored). Each agent iterates: edit -> build -> render -> look -> fix.
- Parts, each owned by one subagent, built in parallel:
  - `layout/metal.py` - all light-grey metal.
  - `layout/waveguides.py` - all waveguides and photonic devices except the spiral bodies, plus right-side tapers, pads, loops.
  - `layout/spirals.py` - the three spirals and their leads up to where they join the coupler sections.
- `scripts/build.py` assembles the parts into `outputs/layout.gds`.
- Iteration snapshots go to the session scratchpad; only the final GDS and final comparison images go in `outputs/`.

## Environment
- Reuses `../20251129_gdsfactory/.venv` (gdsfactory 9.23.0, gdstk, klayout, numpy, PIL). No new venv.
- Build: `../20251129_gdsfactory/.venv/bin/python scripts/build.py`
- Compare: `../20251129_gdsfactory/.venv/bin/python scripts/render_compare.py outputs/layout.gds --outdir outputs/compare`

## TODO
- [x] Folder, reference image, config, px->um helpers, build script, render/compare harness (smoke-tested 2026-12-04)
- [x] Metal part (subagent)
- [x] Waveguide part (subagent)
- [x] Spiral part (subagent)
- [x] Integration pass: seams between parts, full render
- [x] Fresh-context audit: started on the traced build, stopped when the user redirected to components (2026-12-04); a full audit ran on the DevLog-001 build instead
- [x] Final outputs: moved to DevLog-001 (README still open)

## Progress
- 2026-12-04: harness built; three part agents launched in parallel.
- 2026-12-04: metal part done (metal IoU 0.747 full frame, 0.872 outside spirals; metal under spirals reads as light-grey stripes in the micrograph, which caps IoU there). Phase-shifter sections have no metal between their waveguide lines (gray <= 135 there).
- 2026-12-04: waveguide part done (5 px WG width, 3 MZI stages, Y-splitter, 6 tapers/pads, U-loop, C-loop). Splitter/combiner shapes under metal are inferred (cosine S-bends). Diagonal inter-stage leads owned by waveguides.py; spiral agent told to disable its duplicates and join at rims (258,481), (658,477), (1052,474) and coupler junctions y 432/430/429.
- 2026-12-04: render order changed to WG under METAL with metal alpha 0.8, matching how buried waveguides appear in the micrograph.
- 2026-12-04: spiral part done. Same double-spiral type x3, ~10 visible rings, ring spacing 6.6-6.8 px (13.2-13.6 px per arm turn), WG width 4 px, S-bend centre with end lobes; spiral 1 ~10% larger (r_in 66.8 vs ~55.5 px). All three are ~8% taller than wide in the image (per-spiral `ay` factor in spirals.py); likely image distortion, kept in px space. Seams with waveguides.py at rims (258,481), (658,477), (1052,474) and couplers (266,432), (668,430), (1064,429).
- 2026-12-04: integrated build -> outputs/layout.gds, outputs/compare/*. Fresh-context audit running.
- 2026-12-04: user redirected: "identify and use actual components instead of bruteforce near perfect match". Traced build frozen as reference; work continues in DevLog-001. Learning: pixel tracing hit metal IoU 0.747 but produced no component netlist, which is what the user wanted.
