# DevLog-004: Detail inspection and bug fixes (deep etch at Y junctions and others)

| Field | Value |
|---|---|
| Started | 2026-12-06 |
| Status | Complete 2026-12-06: fixes, audit and audit fixes done; CHECKS PASS; committed and pushed 2026-12-06 |
| Scope | Inspect the layout against the micrograph block by block and fix confirmed bugs; trigger: missing deep etch (DEEP_ETCH 3/6) at several Y junctions reported by Wentao |
| Inputs | `outputs/layout.gds`, micrograph tiles (`references/tiles/`), configs and cells as of commit ec30365c |
| Authors | Claude (orchestrator) + read-only inspection subagents, at Wentao Jiang's request |

## Plan
1. Map every WG stretch not covered by DEEP_ETCH (flattened WG minus DEEP_ETCH) and every place where the expected
   band (WG grown by half the band width) is not drawn; locate all 45 splitter / combiner / tap / MMI / hybrid
   instances and compare each against the micrograph at 1-3x.
2. Fix the confirmed trench bugs; rebuild; strict checker and self-test; regenerate region figures.
3. Five read-only inspection agents (TX modulators; lasers and LO blocks; RX receivers; die-level routes, facets and
   wavelength locker; die frame, metal and fill) report coordinate-tagged discrepancies; verify each against the
   micrograph before fixing.
4. Fix pass, rebuild, checks, figures; fresh-context audit of the diff.

## TODO
- [x] Uncovered-WG map and junction crops
- [x] Fix tap-branch trench and cell band width; rebuild; checker PASS, self-test 43/43
- [x] Regenerate region figures
- [x] Collect and verify inspection findings
- [x] Fix pass (4 fix agents + WLL refit), canonical rebuild, checks, figures, LVS manifest, lyp check
- [x] Fresh-context audit and its fixes
- [x] README status
- [x] Commit and push

## Findings and fixes

### F1. Tap Y branches had no deep etch (12 instances)
- `y_junction('tap')` drew the branch as a bare core (config `y_junction.tap.branch_trench: false`, from the W2-A
  decision "keep-out only, no dark band"); the downstream branch route (trench_wg) then started its band with a
  square cap 100-250 px after the split. Affected: tap_i, tap_q, tap_c of all four modulators (TX1/TX2 x TE/TM).
- Micrograph (1.6x, TX2 TE: tap_i x 6040-6260 y 7600-8000; tap_q x 6880-7100 y 7800-8200; tap_c x 6450-6670
  y 9250-9650): the dark band leaves the split along the branch and separates from the through band in a V, like
  every other junction.
- Fix: `branch_trench: true` (the cell already supported it: `add_trench` over stem, through arm and branch).

### F2. Cell-drawn trench bands were one core width wider than route bands
- `xsections.add_trench` grew the WG region by w/2 per side, so cell bands were w + core (51.7 px) while
  `trench_wg` sections are w (50.0 px): a 0.86 px step on each side at every cell / route boundary (Y junctions,
  MMI, hybrid, curls). Measured on DEEP_ETCH cuts: tap_c 51.72 in cell vs 50.00 on the route; comb 51.62 / 52.43.
- Fix: grow by (w - core) / 2. After: 50.00 px in cells and routes at the same cuts. The measured narrow bands
  (hooks 36 px, RX dummies 14 px, LO curl 18 px) are full widths too, so the same rule applies.

### Inspection findings (2026-12-06), triage
Verified by the orchestrator at 1-3x before assignment are marked (v). Fixes are by per-block fix agents with
disjoint file ownership, building to private outputs; results under "Fix results".
- TX modulators: (v) IM and CPD monitor-PD hooks curl the wrong way (QM right); PADOPEN window over the U-bundle
  ground pad ~120 px too far west and ~100 px too low; west return bundle of the TW U misfit (config already notes
  Q2 / Q1 measured 6057-6064 / 6105-6112 vs drawn 6080 / 6140); 1 px unetched sliver between the I and Q up-arm bands;
  square band step below the MMI; J dummy ~30 px high. Report only: unknown in-line feature on all 8 up-arms near
  y 2802-2923 (horizontal bar plus wedge), identity N/A.
- Lasers / LO: bottom-channel side walls missing; DBR-N south lead shape; LO lead bars 16 vs ~40 px; LO gold fields
  43 px short at the bottom; LO2 MPD lower-frame notch 25 px west; DEEP_ETCH over a bare core at the laser north
  ends (medium); PHASE / MIRA labels 22-35 px north; TX trench-frame east wall 50 px long; TX gap lead stub too wide.
- RX receivers: (v) hybrid trench too tight (micrograph dark bands ~20-50 px off the secondary section, layout hugs
  it); (v) V-pair contact feet on the outer stripes pointing outward, micrograph inner stripes pointing inward;
  missing round feature above each PD pair's centre bar; dummy curls 9-16 px undersized (medium).
- Routes / facets / WLL: (v) WLL Y combiner V apex ~90 px too far south (micrograph inner trench edges meet at
  ~(17713, 12515), layout ~(17723, 12605)); (v) RX TM1 signal and LO1 guides 46.8 px apart, bands merge into one
  97 px slab where the micrograph shows two bands and a ridge (TE2 pair correct, 54.3 px); (v) 12 px bare core
  without DEEP_ETCH at both LO MPD terminations; SSC two-wall start ~25 px early (ambiguous contrast, not acted on).

## Fix results (2026-12-06)
Every new value is measured on the micrograph; config comments carry the window, method and the old value.
- WLL combiner (`wll_path.yaml combiner`): grid fit of junction y / arm R / arm angle / corner radii to the measured arm
  separations plus the apex row: junction 12780 -> 12665, arm R 595 -> 381 (bend floor), angle 19 -> 25 deg, corners
  560 / 2000 -> 800 / 450; rms 28.3 -> 10.6 px; V apex ~12605 -> ~12523 (micrograph ~12515).
- TX modulators: IM / CPD hooks flipped and resized (per-PD `hook_straight_px`, `hook_trench_px` 25; gold-field cut
  follows the trench for these hooks, new `im_hook` keep-out); U-bundle pad window re-measured (west edge 6352, bottom
  3414, chamfers); west return bundle refit (radii 497 / 438 / 375 / 315 px, new `ret_Q2` bend exception, Q1 reason
  updated); MMI input run drawn as one measured band polygon (`input_band_px`), no step; J dummy run 590 -> 615 with
  `feed_ext_px` keeping o1; phase common lead 14 -> 27 px. Not changed: the 1 px ridge between up-arm bands is real
  (ridges between every arm pair); measured up-arm spacing 52.5 px vs `adiabatic_split.arm_sep_px` 55 [open].
- Lasers / LO: bottom channel walls (ISO_TRENCH, FILL_EXCL inside); DBR-N south lead reshaped (20 deg diagonal);
  lead widths 28-42 px with narrow 16 px stubs (`stub_width_px`); fields to y 14704; LO2 MPD notch +17 px; DEEP_ETCH
  strip closes the MPD termination gap; `core.north_bare_px 128` (bare core under the pale rectangle at all four
  laser north ends); PHASE / MIRA labels moved; TX trench-frame east wall cut at 9195; TX gap lead stub 16 px.
- RX receivers: measured hybrid trench envelope (`trench_envelope`, straight sides, tapered ends onto the fingers and
  guides, FILL_EXCL box); V-pair feet per stripe (`foot_dir`); ring dot above each PD pair centre bar (identity
  [assumed], DUMMY_FILL); dummy curls refit (rms 1.0-1.9 px); TM1 / TE2 signal inputs moved to measured x 14232 /
  15087.5 by an S-bend, so each guide keeps its own band.
- Die frame / fill: ISO_TRENCH rings around the mid 4-pad stack and the relay pad; ground-pad ring per-side offsets
  (east, top); fill voids west of the stack and at the ground-pad east edge; left-edge mark frames re-measured. Not
  drawn [open]: the diagonal band leaving the stack ring's lower-left corner and running south along x 9908-9926.
- Deep-etch rescan after all fixes: no WG without band near any junction except documented bare cores (InP coupons,
  MPD bodies, RX PD leads, TW lanes) and the measured west edge of the MMI input band (dummy core edge).
- Not acted on: SSC two-wall start ~25 px early (ambiguous contrast); unknown in-line feature on the 8 up-arms.

## Audit (fresh context, 2026-12-06)
No sign or mirroring bugs; per-layer XOR old vs new: every change of >= 1 um2 lies in a target area; TX1 vs TX2 XOR
identical on WG / DEEP_ETCH / PADOPEN / M2 / ISO_TRENCH; TE vs mirrored TM XOR unchanged or smaller. Findings and
action:
1. Band under the TX splitter J dummy narrowed to the feed band at o1 (y 4915), leaving the lower J and its bulb
   bare (micrograph band ~105 px wide past the J). Fixed: `input_band_px` rows at y 4920 / 4980 (west 7717-7720,
   east 7789, TX1 TE unshadowed), `input_band_end_px` 880 (taper ends before the feed routes bend, ~y 5015; the
   polygon may run past o1), and the J curl now gets its own narrow band (long_curl trench width 14 px; dark ring
   around the bulb at x 7687-7714). Checked at 2x on TX1 TE and TX2 TE.
2. WLL refit added 4 fill dots in a bare channel. Fixed: void box [17540, 12440, 17690, 13060] (first micrograph dots
   at y ~13085); 23 dots removed. South of it the layout has more dot columns than the micrograph (README known fill
   mismatch, not changed).
3. WLL `arm_radius_px` (on the bend floor) and `left_corner_r_px` (insensitive) re-tagged [estimate].
4. Tag `[cell bookkeeping]` on `feed_ext_px` replaced by [assumed]; `long_curl.trench` comment now says it is a
   default only. Left: `die_frame.yaml ring_yield_top_bars` removes nothing now (kept, commented by the die agent).
5. Five isolated fill dots far from any change flip at the keep-out clearance limit (fill_pass edge sampling);
   pre-existing mechanism, not changed.
6. LO MPD termination trench polygon assumed a north-running guide; now follows the o2 port orientation (XOR vs the
   previous build: identical geometry).
7. Pre-existing [open]: the TX trench-frame east wall now ends at y 9195 in the horizontal ring at 9169-9199, which
   is not drawn.

## Open items after this pass
- Up-arm Y splitter spacing: measured 52.5 px vs `y_junction.adiabatic_split.arm_sep_px` 55.
- Unknown in-line feature on all 8 TX up-arms near y 2802-2923 (horizontal bar plus wedge), identity N/A.
- Diagonal trench band from the mid-stack ring's lower-left corner south along x 9908-9926 (not drawn).
- Left mark frame 1 inner bars (micrograph y 10755 / 10790 / 10833, drawn 10785 / 10822).
- SSC two-wall start possibly ~25 px early at all facet ports (ambiguous contrast).
- TX trench-frame horizontal ring at y 9169-9199 (audit item 7).
- WLL combiner: residual 10-13 px from the tangent-arc merge model (micrograph arms meet at a sharper angle).

## Hugging Face update for the gdsjam example (2026-12-06)
- gdsjam `main` ships the `infinera-pic` example (`src/lib/examples/examples.ts`) loading
  `infinera_pic_layout_20261205.{gds,lvs.json,lyp}` from dataset `jwt625/gdsii`. At Wentao's request the GDS and the
  LVS manifest were overwritten under the same names, so the deployed example picks up the fixes without a gdsjam
  release (the manifest's `design.gdsFile` still names `infinera_pic_layout_20261205.gds`). The `.lyp` is unchanged
  (sha256 `865d9795...` = the HF copy), not re-uploaded.
- Dataset commit `fa12a255e0224c6199c434de70a76436ed5a6986`. Resolve URLs re-downloaded: GDS HTTP 200, 2,153,242 B,
  sha256 `9c64c75ca85ae40b0e26996542d86ffe757ce7c01bf031da78eb79a45ba6eab0`; manifest HTTP 200, 578,377 B, sha256
  `2c94516927ad43e20331134f9cb0c5ed3e52e63bde142d00a47ee26de7513075` (both = local outputs);
  `access-control-allow-origin: *` for Origin gdsjam.com. Previous GDS sha256 `3a6f54f5...` (dataset history).
- gdsjam side: the committed golden fixture `tests/fixtures/devlog-008/infinera_golden_paths.ts.json` pins the GDS
  sha256 and bboxes (opt-in tests, not in CI); regenerated from the new GDS with
  `scripts/devlog-008/geometry-golden-paths.mjs`; example `fileSizeMB` 2.04 -> 2.15. The shared local test cache
  `artifacts/devlog-008/cache/infinera_pic_layout.gds` now holds the new GDS; the old one is kept beside it as
  `infinera_pic_layout.prev_20261205_3a6f54f5.gds`.

## Progress log
- 2026-12-06 Uncovered-WG map: 114 bare stretches, all but the tap branches are documented bare cores (InP
  coupons, TW lanes, heaters, PD leads, MMI dummy curl). Junction crops of all Y / MMI / hybrid types reviewed.
- 2026-12-06 F1 + F2 fixed; build deterministic, 11.9 s; `checks.py` CHECKS PASS (all 0); self-test 43/43;
  `make_rois.py` regenerated (7 of 11 figures change).
- 2026-12-06 Five read-only inspectors reported; orchestrator verified the key findings at 1-3x; WLL refit by the
  orchestrator; four fix agents (TX, lasers / LO, RX, die frame) with disjoint files and private builds.
- 2026-12-06 Canonical build: deterministic (two builds byte-identical), 35344 fill dots (was 35502), CHECKS PASS
  (all 0), self-test 43/43; region figures regenerated (10 of 11 change); LVS manifest regenerated (errors 0,
  layoutOnly 420 of 420 resolve, golden 60); lyp check: 26 entries parse and resolve.
- 2026-12-06 Fresh-context audit; fixes for items 1-4 and 6. Final canonical build deterministic (two builds
  byte-identical, md5 4f9569e2), 35321 fill dots, CHECKS PASS (all 0), self-test 43/43, `make_rois.py` and die
  compare figures regenerated, LVS manifest errors 0, lyp check pass, `test_gds_tree.py` pass. Nothing uploaded.
