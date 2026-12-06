# DevLog-000: Infinera 1.6T PIC layout reproduction in gdsfactory

| Field | Value |
|---|---|
| Started | 2026-12-05 |
| Status | Planning -> Wave 1 |
| Scope | Rebuild the full Infinera 1.6 Tb/s DP-64QAM PIC from its die micrograph as a hierarchical gdsfactory layout: unit cells -> subsystems -> chip, with optical and electrical connectivity |
| Predecessor | `../20261204_gds_layout_reproduction` (DevLog-000/001: component-based rebuild of a small SOI micrograph) |
| Authors | Claude (orchestrator) + subagents, at Wentao Jiang's request |

## Sources
- Target image: siliconpr0n `infinera_1p6tbpspic_evilmonkeyz_mx_am10x.jpg` (20000 x 19091 stored, EXIF orientation 8; display orientation 19091 x 20000). siliconpr0n returned a Cloudflare 403 to a direct fetch on 2026-12-05, so the copy is the user's manual download from 2026-10-20 (same pixel size). Copied to `references/` (gitignored).
- Tiles: `references/tiles/{tx}_{ty}.png`, 2048 px, display orientation, built by `scripts/harness/make_tiles.py`; crop any ROI with `scripts/harness/crop.py` (never load the full image in an agent).
- Topology and approximate positions: the blog's interactive map registry, `references/pic_map_data.js` (copy of `jwt625.github.io/infinera-pic-map/data.js`, 489 components, 329 optical connections, same display-orientation px frame). Its schematic generator `references/pic_map_schematic.js`. Blog post: outside5sigma.com/tutorial/infinera-DP-64QAM/ (RFD-009 in the blog repo documents the map).

## What is on the chip (from the post + map registry)
- TX half (left): 2 tunable DBR lasers (InP gain coupon + comb electrode, north/south DBR heater sections, intra-cavity phase section). Each laser feeds a TE (north end) and a TM (south end, long loop) nested IQ modulator; TE/TM blocks are near mirror images about the laser axis.
- IQ modulator chain: 1x2 MMI (with dummy port + curled terminator) -> 2x 1x2 -> 4 arms up to fast traveling-wave segments under the RF pads at the top (U bundle) -> per-arm amplitude tuner (xxA) and thermal phase tuner (xxP) -> I/Q Y-combiners -> taps to monitor PDs (TEIM/TEQM ...) -> IQ combiner -> CPD tap -> SOA -> SSC facet port (bottom edge).
- RX half (right): 4 coherent receivers (two-section MMI 90-degree hybrid with 3 dummy ports, 2 balanced PD pairs), 2 LO DBR lasers with phase sections, Y splitters to hybrids and monitor PDs, WLL port with Y junction and two InP sections.
- Die level: wirebond and probe pads, jump pads, central relay pad arrays, dummy fill dot arrays with exclusion zones, isolation trenches, test structures, fiducials, die id (126, TR6A_301), labels.

## User decisions (2026-12-05)
1. Scale: no scale bar; estimate um/px from pad size/pitch and typical photonic waveguide dimensions. One config knob, tagged [estimate] with a range.
2. Layers: everything except wirebonds: optical waveguides and devices, electrodes and pads, metal routing, dummy fill and trenches, marks, text, test structures.
3. Reuse: one parametric cell per subsystem type, instanced (mirrored where needed) per copy; measured differences between copies become per-instance parameters.

## Carried-over rules (predecessor DevLog-001 learnings)
- Identify components first, build from gdsfactory cells + routing with measured parameters and anchors. No pixel-traced polygons. Custom cells only where no stock cell fits, built from gdsfactory primitives.
- Dimensions the image cannot resolve: gdsfactory defaults (e.g. `strip` width/radius), tagged [assumed]. No source-paper searches unless asked.
- Check component identity against tell-tale features (MMI vs Y, curled terminators, focusing/straight tapers) before tuning dimensions.
- WG polygon-overlap check after every topology change; validate the checker on a known-bad case.
- Region figures render the GDS directly at the target zoom (micrograph | layout).
- Each agent owns its own files; seams between agents are explicit port names / coordinates.
- Fresh-context audit at the end (likely twice).

## Architecture
- `config/`: assumptions only (scale, layer map, measured parameters with [measured]/[assumed]/[estimate] tags, per-instance anchors). No logic.
- `scripts/harness/`: tiles, crop, render/compare, ROI figures, checks (shared, frozen once Wave 1 lands).
- `scripts/pic/cells/`: unit cells by family (one module per agent).
- `scripts/pic/subsystems/`: parametric subsystems (TX IQ modulator, TX laser, TX unit, RX receiver, LO laser block, WLL, die frame).
- `scripts/pic/chip.py` + `scripts/build_pic.py`: top-level placement, optical routing, metal routing modules.
- Coordinates: all measurements in full-res display-orientation image px (same frame as the map registry); px -> um via `um_per_px`, GDS origin = image bottom-left, y flipped.
- Instance names reuse the map registry ids where one exists, so the GDS can be cross-referenced to the blog map.

## Waves
- Wave 1 (parallel): (a) harness: layer map, render/compare, ROI figure, WG overlap + metal short checks, build skeleton, conventions; (b) scale + global dimensions; (c) component catalog: distinct unit-cell types, instance lists with bboxes, copy similarity, work-package split.
- Wave 2: unit-cell families (lasers/active, modulator sections, passives, detectors, pads/marks/text/fill/trench/test), each with per-cell micrograph comparisons.
- Wave 3: subsystems (TX IQ modulator, TX laser + unit, RX receiver, LO + WLL, die frame).
- Wave 4: chip integration + optical routing; metal routing by region.
- Wave 5: fresh-context audits, fixes, region figures, README.
- Concurrency: at most 10 subagents at once; agents crop ROIs from tiles (no full-image loads), one heavy process each.

## Environment
- Reuse `../20251129_gdsfactory/.venv` (gdsfactory 9.23.0, gdstk, klayout, numpy, PIL), as the predecessor did. No new venv.

## TODO
- [x] Folder, references, tiles + crop helper, .gitignore (2026-12-05)
- [x] Clarifications answered (2026-12-05)
- [x] Wave 1: harness / scale / catalog (2026-12-05)
- [ ] Wave 2: unit cells (5 agents launched 2026-12-05)
- [ ] Wave 3: subsystems
- [ ] Wave 4: chip integration, optical + metal routing
- [ ] Wave 5: audits, region figures, README

## Progress
- 2026-12-05: read predecessor DevLogs, blog post, RFD-009 and the map registry. Built tiles (101 x 2048 px PNG, 600 MB, gitignored) and `crop.py`. Quick inspection: waveguides render as wide dark trench bands at 10x; MMIs and hybrids show tapered port fingers; curled terminators on dummy ports; facet ports are tilted double-line SSCs.
- 2026-12-05 09:40: Wave 1 harness done. `config/layers.yaml` (generic WG/SLAB/DEEP_ETCH/HEATER/VIAC/M1/VIA1/M2/VIA2/M3/PADOPEN/TEXT/FLOORPLAN-as-DIE + custom IIIV 80/0, PD_ABS 81/0, ISO_TRENCH 82/0, DUMMY_FILL 83/0, FILL_EXCL 84/0, SSC 86/0, NET_LABEL 90/0; metal connectivity for checks), `config/render.yaml` (colors sampled from the micrograph at listed px, render-only WG trench/halo growth measured from the TE1 output-waveguide cross profile). `scripts/harness/{geom,render,roi_figure,checks}.py`, `CONVENTIONS.md`, `scripts/build_pic.py`, `scripts/pic/` skeleton. Render = klayout hierarchical region + exact-area `Region.rasterize`: full die at 1/8 (2160 x 2160) 0.3 s die only, 1.3 s with 160k fill dots, 3.3 s with 200 routes + render growth. Checker self-test (`checks.py --selftest`): crossing routes 1 overlap / parallel 0, M3 crossing M3 short / M3 over M2 none, dangling MMI port reported, radius-5 route flagged: all PASS. Frame verified: registry pad rects drawn via geom land on the micrograph pads at 1/8 and 1/2; `gf.components.mmi1x2` at tx1_te_mmi1 (rotation 90) shows input south, outputs north. Demo images in `.scratch/harness/`. um_per_px now read from `config/scale.yaml` (0.29).
- 2026-12-05: Wave 1 done. Scale 0.29 um/px [estimate], likely 0.26-0.32, die 5.0 x 5.0 mm (DevLog-000-01; strongest lines: Au wire 83-93 px as 25.4 um, ball/pad sizes and pitches). Catalog: 33 unit-cell types in 5 families, copy relations (TM = mirror of TE about the laser axis; TX2 = TX1 + (4468, -2) px; RX units translate/mirror about x 14656; LO lasers share the TX laser optical core) (DevLog-000-02). Harness: layers/render config, render/compare/roi_figure/checks, checker self-test 6/6.
- 2026-12-05: orchestrator decisions on catalog open questions: TX first splitter = tapered 2x2 MMI [assumed identity]; tap split ratio not resolvable, geometry as measured, ratio recorded unknown; added N/P doping layers (generic 20/0, 21/0) and a DOPING render class (color [assumed] until W2-B samples it). `geom.DIE_BBOX_PX` switched to the measured die edges (938, 1772, 18223, 19051). Shared cross-section stub `scripts/pic/cells/xsections.py: trench_wg` (strip default core, R 110 um from the smallest measured bend), owned by W2-A.
- 2026-12-05: Wave 2 launched (5 agents): W2-A passives (+ cross-section), W2-B modulator + thermal, W2-C active (III-V, PDs), W2-D pads, W2-E die features (marks, text API, trench rings, test structures, dummy fill generator).
- 2026-12-05: from here on, proposal, package status and progress are tracked in DevLog-001-hierarchical-build-tracker.md (user request).
