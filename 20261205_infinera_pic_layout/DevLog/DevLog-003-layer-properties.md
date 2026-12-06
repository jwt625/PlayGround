# DevLog-003: KLayout layer properties file (.lyp) for gdsjam

| Field | Value |
|---|---|
| Started | 2026-12-05 |
| Status | Complete 2026-12-05: `.lyp` generated, KLayout round trip and render checked, Hugging Face upload verified, local commit |
| Scope | Generate `outputs/infinera_pic.lyp` (KLayout layer properties XML) with display names, default visibility, colors and KLayout standard dither patterns for every layer present in `outputs/layout.gds`; validate in KLayout's Python module; upload to Hugging Face as `infinera_pic_layout_20261205.lyp` |
| Upstream | gdsjam DevLog-008-00 (master plan), contract C5 (layer style and fill patterns); workstream W11 |
| Inputs | `outputs/layout.gds` (read only), `config/layers.yaml` (layer numbers, meanings), `config/render.yaml` (colors), `config/lyp.yaml` (choices) |
| Authors | Claude (W11 subagent) at Wentao Jiang's request |

## Plan
1. Inventory the layers actually present in `outputs/layout.gds` (klayout.db), with shape counts and merged areas, to decide visibility and pattern density.
2. Verify KLayout's standard `I<n>` dither patterns from the installed klayout 0.30.5 module (`LayoutView.get_stipple(i)`), the names from KLayout's `layDitherPattern.cc` (tag v0.30.5), and the on-screen orientation of the hatches by a probe render.
3. `config/lyp.yaml`: choices only (display name, group, pattern, visibility, line width, colors for layers without a render class), each with a one-line reason.
4. `scripts/export_lyp.py`: read the inputs, emit one entry per present layer in KLayout's XML structure (groups as `<group-members>`), colors from `render.yaml` by layer; report config layers absent from the GDS; a GDS layer missing from the config is an error.
5. `--check`: load the file into `klayout.lay.LayoutView` with the GDS, confirm every entry parses, every source resolves to a layout layer, and names, visibility, patterns, colors and widths round-trip; render the full die PNG into `.scratch/W11/`.
6. Look at the render; iterate until stacked layers stay readable.
7. Upload to HF dataset `jwt625/gdsii`, verify by size and sha256 on the resolve URL.
8. Local commit in PlayGround (no push).

## TODO
- [x] Layer inventory of `outputs/layout.gds`
- [x] Verify `I<n>` pattern table (bitmaps, names, orientation)
- [x] `config/lyp.yaml`
- [x] `scripts/export_lyp.py` (export + `--check` + render)
- [x] Visual check of the render, iterate (one iteration: contrast lift)
- [x] HF upload + verification
- [x] Commit

## Files
| Path | Role |
|---|---|
| `config/lyp.yaml` | Names, groups, patterns, visibility, widths, background and contrast floor, hidden-layer reasons |
| `scripts/export_lyp.py` | Exporter; `--check` loads the result in KLayout and verifies the round trip; `--png` renders the die |
| `outputs/infinera_pic.lyp` | Generated file (9,512 B), deterministic (byte-identical across runs) |

```
PY=../20251129_gdsfactory/.venv/bin/python
$PY scripts/export_lyp.py --check --png .scratch/W11/die_lyp.png
```

## Layer inventory (outputs/layout.gds, verified 2026-12-05 with klayout.db 0.30.5)
- 26 layers hold shapes. Config layers absent from the GDS (skipped, not written): SLAB150 2/0, PADDING 67/0, DEVREC 68/0.
- Every GDS layer is in `config/layers.yaml`.

## KLayout standard dither patterns (verified 2026-12-05)
Sources: bitmaps from the installed klayout 0.30.5 (`LayoutView.get_stipple(i)`, I0..I46; I47+ return the solid fallback); names from KLayout `src/laybasic/laybasic/layDitherPattern.cc` at tag v0.30.5 (the display string of each entry). Orientation from a probe render with `LayoutView.save_image`: the first row of the bitmap string is the top screen row, so "left-hatched" (I4) runs top-left to bottom-right (`\`) and "right-hatched" (I8) runs bottom-left to top-right (`/`).

| Index | Name | Index | Name |
|---|---|---|---|
| I0 | solid | I24 | 22.5 degree up |
| I1 | hollow | I25 | 67.5 degree down |
| I2 | dotted | I26 | 67.5 degree up |
| I3 | coarsely dotted | I27 | 22.5 degree cross hatched |
| I4 | left-hatched (`\`, 4 px period) | I28 | zig zag |
| I5 | lightly left-hatched (8 px) | I29 | sine |
| I6 | strongly left-hatched dense | I30 | heavy unordered |
| I7 | strongly left-hatched sparse | I31 | light unordered |
| I8 | right-hatched (`/`, 4 px) | I32 | vertical dense |
| I9 | lightly right-hatched (8 px) | I33 | vertical |
| I10 | strongly right-hatched dense | I34 | vertical thick |
| I11 | strongly right-hatched sparse | I35 | vertical sparse |
| I12 | cross-hatched | I36 | vertical sparse, thick |
| I13 | lightly cross-hatched | I37 | horizontal dense |
| I14 | checkerboard 2px | I38 | horizontal |
| I15 | strongly cross-hatched sparse | I39 | horizontal thick |
| I16 | heavy checkerboard | I40 | horizontal sparse |
| I17 | hollow bubbles | I41 | horizontal sparse, thick |
| I18 | solid bubbles | I42 | grid dense |
| I19 | pyramids | I43 | grid |
| I20 | turned pyramids | I44 | grid thick |
| I21 | plus | I45 | grid sparse |
| I22 | minus | I46 | grid sparse, thick |
| I23 | 22.5 degree down | | |

License note (orchestrator update 2026-12-05, gdsjam is now GPL-3.0-only): `layDitherPattern.cc` carries "GNU General Public License ... either version 2 of the License, or (at your option) any later version", so its bitmaps can be used under GPL-3.0 and gdsjam may reproduce them exactly. This file only references indices.

## Result: layer table (outputs/infinera_pic.lyp)
Fill color = frame color. `src` = render.yaml class color before the contrast lift (blank = unchanged).

| Group | L/D | Name | Visible | Pattern | Color | src | Shapes |
|---|---|---|---|---|---|---|---|
| Optical | 1/0 | WG - waveguide core | yes | I0 solid | #6d6554 | #4b453a | 571 |
| Optical | 3/6 | DEEP_ETCH - deep-etch trench beside waveguides | yes | I5 lightly left-hatched | #5a5db1 | #1b1c39 | 1,829 |
| Optical | 3/0 | SLAB90 - partial-etch slab (modulator lanes) | yes | I9 lightly right-hatched | #a04d3e | #43201a | 32 |
| Optical | 86/0 | SSC - spot-size converter and facet band | yes | I40 horizontal sparse | #486e62 | | 37 |
| Active and doping | 80/0 | IIIV - InP coupon (laser gain, SOA, LO gain, wavelength locker) | yes | I25 67.5 degree down | #6a767a | | 75 |
| Active and doping | 81/0 | PD_ABS - photodetector absorber mesa | yes | I14 checkerboard 2px | #996e66 | | 30 |
| Active and doping | 20/0 | N - n doping (modulator and tuner sections) | yes | I2 dotted | #be6012 | | 38 |
| Active and doping | 21/0 | P - p doping (modulator and tuner sections) | yes | I3 coarsely dotted | #be6012 | | 38 |
| Metal and via | 47/0 | HEATER - resistive heater | yes | I43 grid | #55687a | | 87 |
| Metal and via | 40/0 | VIAC - contact, device to M1 | yes | I12 cross-hatched | #d0dda8 | | 452 |
| Metal and via | 41/0 | M1 - first metal (device electrodes) | yes | I8 right-hatched | #967846 | | 802 |
| Metal and via | 44/0 | VIA1 - via, heater or M1 to M2 | yes | I13 lightly cross-hatched | #d0dda8 | | 83,543 |
| Metal and via | 45/0 | M2 - second metal (interconnect traces) | yes | I4 left-hatched | #f3ad77 | | 400 |
| Metal and via | 43/0 | VIA2 - via, M2 to M3 | yes | I27 22.5 degree cross hatched | #d0dda8 | | 83,694 |
| Metal and via | 49/0 | M3 - top gold metal (pads, RF lines, gold fields) | yes | I23 22.5 degree down | #b58734 | | 732 |
| Metal and via | 46/0 | PADOPEN - pad passivation opening | yes | I1 hollow | #ffefa6 | | 308 |
| Die and markers | 64/0 | DIE - die outline | yes (width 2) | I1 hollow | #817f59 | | 1 |
| Die and markers | 82/0 | ISO_TRENCH - isolation trench rings | yes | I33 vertical | #76633f | #74623e | 391 |
| Die and markers | 66/0 | TEXT - labels and die id | yes | I0 solid | #855e28 | #563d1a | 447 |
| Die and markers | 89/0 | TEST_STRIP - resistor test strip (identity assumed) | yes | I37 horizontal dense | #a2cca5 | | 1 |
| Die and markers | 83/0 | DUMMY_FILL - dummy fill dots | no | I0 solid | #5b648c | #363b53 | 35,507 |
| Die and markers | 84/0 | FILL_EXCL - fill keep-out | no | I1 hollow | #c8c8c8 | [assumed] | 480 |
| Die and markers | 85/0 | WINDOW - die margin and bare-field windows (identity assumed) | no | I45 grid sparse | #b4a4a8 | | 18 |
| Die and markers | 87/0 | MARK_BAND - band behind right-edge mark columns (identity assumed) | no | I35 vertical sparse | #3f63b0 | #38599e | 2 |
| Die and markers | 88/0 | TEST_WINDOW - test-structure windows (identity assumed) | no | I36 vertical sparse, thick | #616a73 | | 5 |
| Die and markers | 90/0 | NET_LABEL - net name texts | no | I1 hollow | #ffffff | [assumed] | 289 texts |

## Decisions (2026-12-05)
- Hidden by default (one line each):
  - DUMMY_FILL 83/0: 35,507 fill dots over the open field (1.43 mm2 merged); clutter at die view, no device function.
  - FILL_EXCL 84/0: keep-out zones that drive the fill generator (5.79 mm2, overlaps every waveguide and device); drawing aid.
  - WINDOW 85/0: die margin ring (`die_frame.py`: die minus field) plus fiducial and die-id windows, drawn only to match micrograph color (1.32 mm2, identity assumed); appearance aid over the die edge and marks.
  - MARK_BAND 87/0: 2 polygons drawn only to match the blue band behind the right-edge mark columns (identity assumed); appearance aid under the marks.
  - TEST_WINDOW 88/0: 5 boxes drawn only to match the grey-blue test-structure windows (identity assumed); appearance aid under the test structures.
  - NET_LABEL 90/0: 289 net-name texts for the connectivity checker; text clutter over the metal.
- Kept visible: DIE (hollow frame, width 2, no fill clutter), TEXT (solid, die id and block labels), TEST_STRIP (a drawn resistor test structure, 1 box), ISO_TRENCH (drawn trench rings), SSC (facet band and tapers, sparse pattern), PADOPEN (hollow frames inside pads).
- Patterns: WG core solid; DEEP_ETCH `\` 8 px and SLAB90 `/` 8 px (opposite directions); M1 `/` 4 px, M2 `\` 4 px, M3 22.5 degree (largest metal, 6.68 mm2), HEATER grid (matches the square-hatched strips seen on the die); vias cross-hatched at three variants (I12, I13, I27); doping dotted (N I2, P I3); IIIV 67.5 degree, an angle no other layer uses; PD_ABS 2 px checkerboard; large-area SSC and the hidden WINDOW / MARK_BAND / TEST_WINDOW sparse.
- Colors: render.yaml colors were sampled against the bright micrograph field. On gdsjam's canvas (#1a1a1a, `src/lib/gl/glBackend.ts`) the first render showed WG cores and DEEP_ETCH bands nearly invisible (WCAG contrast 1.83 and 1.05). Rule added (`config/lyp.yaml` `min_contrast: 3.0` [assumed], WCAG 2 non-text minimum): a color below it has its HLS lightness raised until it reaches 3.0, hue and saturation kept. Lifted: WG, DEEP_ETCH, SLAB90, ISO_TRENCH, TEXT, DUMMY_FILL, MARK_BAND.
- Display names: `<layer key> - <meaning>` from `config/layers.yaml` descriptions; identity marked "(identity assumed)" where layers.yaml says `[assumed]`. WG is named "waveguide core", not "rib": the project uses the gdsfactory strip cross-section by default plus a deep-etch trench section; nothing in config says rib.
- Groups: four group nodes (Optical; Active and doping; Metal and via; Die and markers). Group nodes carry `<source>*/*@*</source>` exactly as `LayoutView.save_layer_props` writes groups; members are `<group-members>` elements (KLayout's structure).
- Fields written per layer: frame-color, fill-color, dither-pattern, valid, visible, transparent (false), width, name, source (`L/D@1`). KLayout-only fields (brightness, line-style, marked, xfill, animation) are omitted; KLayout loads the file with defaults for them.

## Validation (2026-12-05)
- KLayout 0.30.5 `LayoutView.load_layout` + `load_layer_props`: 26 layer entries in 4 groups parsed, 26/26 sources resolve to a layout layer, 6 hidden. Name, visible, valid, dither pattern, fill and frame color and width round-trip for every entry; layer set equals the GDS layer set.
- Render with these properties, background #1a1a1a: `.scratch/W11/die_lyp.png` (2400 x 2400, full die) and zoomed crops `.scratch/W11/crop_{tw_lanes,laser_gain,rx_pd,heater,wg_trench,facet_corner}.png` (gitignored). Checked by eye: at die view waveguide routes, metals, pads, vias and labels separate; in crops the TW lanes (slab `/`, doping dots, M1 / M2 hatches, VIAC), the laser (IIIV 67.5 degree, via arrays, M3), the RX PD (PD_ABS checkerboard, ISO_TRENCH vertical, PADOPEN frames), the heater grid with DEEP_ETCH openings and the facet corner (SSC horizontal, TEXT solid) are all distinct.
- Output deterministic: re-running gives the same sha256.

## Hugging Face upload (2026-12-05)
- `hf upload jwt625/gdsii outputs/infinera_pic.lyp infinera_pic_layout_20261205.lyp --repo-type dataset` (resolve URL checked first: 404, so no earlier copy). Dataset commit `6e39124e0ed2df815e2db85ac9894f0c75f20d25`.
- URL: https://huggingface.co/datasets/jwt625/gdsii/resolve/main/infinera_pic_layout_20261205.lyp
- One GET: HTTP 200, 9,512 B, sha256 `865d9795437006b1e4ba2444b0e2cef52b131bc4d02fb81088768bd47e813994`, byte-identical to `outputs/infinera_pic.lyp`.

## Ambiguities in the configs
- SLAB150 2/0 and SLAB90 3/0 share one description ("partial-etch slab (rib cross-sections), if a cell needs one"). Only SLAB90 is drawn (32 boxes, modulator traveling-wave lanes, `cells/modulator.py`); SLAB150 is absent.
- N and P share the render class DOPING (one color) and polarity is not resolvable (layers.yaml); they differ only by pattern (I2 vs I3).
- VIAC, VIA1 and VIA2 share one color (VIA2 [assumed] same as VIA); they differ only by pattern.
- FILL_EXCL and NET_LABEL have no render class ("not rendered"); their colors here are [assumed].
- WINDOW, MARK_BAND, TEST_WINDOW and TEST_STRIP identities are [assumed] in layers.yaml; names say so.
- layers.yaml calls N/P "silicon modulator/attenuator sections"; the display names say "modulator and tuner sections" without asserting the material.

## Progress
- 2026-12-05 19:10 Plan written. Inventory and pattern verification done.
- 2026-12-05 21:20 Config, exporter, check; first render: WG and DEEP_ETCH unreadable on #1a1a1a.
- 2026-12-05 21:31 Contrast lift added; renders readable at die view and in six crops. Ruff clean.
- 2026-12-05 21:35 HF upload verified (commit `6e39124`). Local commit.

## Handoff
- gdsjam (W10): example metadata `lypUrl` = the HF resolve URL above. Group nodes have source `*/*@*` and no colors; members are direct `<group-members>` children. All patterns are standard `I<n>` (no custom `C<n>`). `transparent` is false everywhere; `width` is 1, DIE 2.
- Regenerate after layout or config changes with the command above; re-upload under a new dated name rather than overwriting, unless the example should change silently.
