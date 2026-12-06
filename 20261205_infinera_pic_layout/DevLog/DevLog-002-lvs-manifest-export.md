# DevLog-002: LVS manifest export for gdsjam (interactive layout vs schematic)

| Field | Value |
|---|---|
| Started | 2026-12-05 |
| Status | Complete 2026-12-05: manifest, check, report, golden paths, Hugging Face upload verified, local commit |
| Scope | Export a sidecar manifest `outputs/lvs/infinera_pic.lvs.json` (schema `gdsjam.lvs/1`) that maps the map-registry components, subsystems, connections and schematic to instance paths in `outputs/layout.gds`; golden path list for the gdsjam reader; Hugging Face upload |
| Upstream | gdsjam DevLog-008-00 (master plan), contracts C1 (instance path) and C4 (manifest schema); workstream W5 |
| Inputs | `outputs/layout.gds` (read only), `references/pic_map_data.js` (registry), `references/pic_map_schematic.js` (schematic generator), `config/scale.yaml` via `scripts/harness/geom.py` |
| Authors | Claude (W5 subagent) at Wentao Jiang's request |

## Plan
1. Raw GDS record reader (`scripts/lvs/gds_tree.py`): cells, SREF/AREF records in file order with ordinal, child, STRANS/MAG/ANGLE/XY, COLROW, PROPATTR/PROPVALUE; own-geometry bbox per cell (BOUNDARY/BOX/PATH, TEXT excluded); TEXT records kept for nets. File order is preserved by construction (single pass over records).
2. C1 paths: segment = instance name if present and unique among siblings, else `@ordinal` or `name@ordinal`; AREF elements `[col,row]`. Enumerate every occurrence from `infinera_pic` with composed affine and world bbox (DBU).
3. Mapping cascade per registry component (case-insensitive): exact leaf name -> joined path -> alias table `config/lvs_aliases.yaml` -> geometry (registry shape px -> um via `geom.py`, IoU against occurrence world bboxes, deepest instance with good IoU) -> none.
4. Hierarchy: die > subsystems > components > parts (registry `parent`), plus `kind` nodes for GDS grouping where the registry is flat (TX unit) without inventing components.
5. Categories, all 329 connections, provenance and credit.
6. Schematic: run `pic_map_schematic.js` under node with a minimal DOM shim, serialize draw/hit/highlight to SVG fragments; groups = per-subsystem schematic bboxes.
7. layoutOnly (routing, metal, fill, labels, frame) at a sensible depth; nets from NET_LABEL (90/0) texts.
8. `--check`: paths resolve, unique ids, connection endpoints, C4 shape, match counts, file size; `outputs/lvs/report.md`.
9. `outputs/lvs/golden_paths.json`: 60 diverse paths with cell name, level and world bbox (DBU).
10. HF upload to dataset `jwt625/gdsii` after validation; verify by size and hash.
11. Local commit in PlayGround (no push).

## TODO
- [x] Raw reader + C1 path enumeration; verify file order and PROPATTR key
- [x] Alias table (hand review of registry vs GDS names)
- [x] Mapping cascade + geometry fallback
- [x] Hierarchy, categories, connections, provenance
- [x] Schematic export under node
- [x] layoutOnly, nets
- [x] `--check` + report.md
- [x] Golden paths
- [x] HF upload + verification
- [x] Commit

## Files
| Path | Role |
|---|---|
| `scripts/export_lvs_manifest.py` | Exporter + `--check` validator + report writer |
| `scripts/lvs/gds_tree.py` | Raw GDSII record reader, C1 segments, transforms, hierarchical bboxes, path resolver |
| `scripts/lvs/schematic_export.js` | Node runner for `references/pic_map_schematic.js` with a DOM shim; prints items as SVG fragments |
| `config/lvs_aliases.yaml` | Alias table (assumptions only): explicit ids, block prefix tables, `extend` |
| `outputs/lvs/infinera_pic.lvs.json` | Manifest (C4 with the 2026-12-05 amendments), 577,692 bytes |
| `scripts/lvs/test_gds_tree.py` | C1 formatter/parser unit checks (escaping, duplicates, unnamed, AREF elements; synthetic GDS via gdstk in a temp dir); also run by `--check` |
| `outputs/lvs/golden_paths.json` | 60 golden paths (C1) with cell, level, world bbox in DBU |
| `outputs/lvs/report.md` | Validation, match statistics, unmatched list, geometry matches, low-IoU review list |

Run: `../20251129_gdsfactory/.venv/bin/python scripts/export_lvs_manifest.py` (export + check, about 2.5 s) or `... --check`. Needs `node` on PATH (v23.7.0 used).

## Findings (verified 2026-12-05)
- GDS: 577 structures = 576 design cells + `$$$CONTEXT_INFO$$$` (kfactory context cell; it holds SREFs to most cells with META properties on PROPATTR 0..143; it is a second top-level structure and must be ignored by readers; top cell = `infinera_pic`). Units: 0.001 user unit per DBU, 1e-9 m per DBU (1 DBU = 1 nm). Records: 3030 SREF, 5497 AREF, 1993 BOUNDARY, 220 TEXT, no PATH / BOX / NODE. STRANS: no absolute-magnification or absolute-angle flags; 58 references with the reflection bit; MAG 1.0 everywhere it is written.
- Instance names: PROPATTR **0** on SREF records, PROPVALUE = the gdsfactory/kfactory instance name (KLayout reads it back as `inst.property(0)`). 795 named SREFs in design cells; no AREF carries a name; no duplicate names among siblings in design cells (so no `name@ordinal` segment occurs in this layout).
- Ordinal = 0-based index among the SREF+AREF records of the parent structure in file record order. The raw reader is the source of truth; KLayout 0.30.5 `each_inst()` order was checked equal to file order for all 576 design cells, and KLayout cell bboxes match the raw-reader hierarchical bboxes within 1 DBU for all 576 cells.
- AREF axes: GDS COLROW = (columns, rows); XY = origin, origin + columns x column vector, origin + rows x row vector. KLayout's `CellInstArray` swaps the naming (`b`/`nb` = GDS column vector/count, `a`/`na` = GDS row vector/count). C1 `[col,row]` follows GDS. Some fill arrays have 1 column and the row vector along x.
- Rotations: 90/180/270 plus non-orthogonal 263.02 deg (9 facet ports in `die_frame`), 83.02, 137.1155 deg (`curl3` in each receiver) and 245 deg (`tap_q` in each modulator); world bboxes there are non-integer DBU.
- Occurrences from `infinera_pic`: 9398 (levels 0..5, AREFs counted once), of which 1640 end in a named instance (matches the master-plan recon). 289 NET_LABEL (90/0) text occurrences.
- Independent cross-check (KLayout API, scratch script, not committed): all 60 golden paths give the same cell and the same world bbox within 2 DBU; the 289 NET_LABEL positions equal the manifest label positions.

## Mapping results
| Match | Components |
|---|---|
| exact (leaf name 56, joined path 41) | 97 |
| alias | 339 |
| geometry | 50 |
| none | 3 |
| total | 489 |

- 543 component paths, all resolve. 406 layoutOnly paths (routing 164, label 101, frame 100, other 40 after the dummy/in_sig fixes, fill 1). 257 nets from 289 labels.
- none (schematic-only): `tx2_laser_topbox` (small box on the TX2 north feed, not modelled, DevLog-001 open seams), `tx2_te_xarr`, `tx2_tm_xarr` (4-waveguide transition block, function N/A in the registry, not modelled).
- geometry (50): TW lanes `tw/@0..@3` (16, IoU 0.42-0.77), RX pad pairs `pads/@k` per shape (8, IoU 0.74), laser pads (TX1 5, TX2 2, LO 5 incl. MPD pads as AREF elements `mpd_pads/@0/@0[0,0]` / `[1,0]`), test mesas (8; array b is numbered in reverse in the layout: registry b1 = layout mesa4), RX jumper pads (2).

## Decisions and judgment calls (2026-12-05)
1. **TM label swap.** The layout TM modulators are the TE cell placed mirrored, so their instance names are TE-frame names. The registry names TM arms from the die text, which sits on the mirrored lane with the swapped label. Table: registry TM I1 <-> layout Q2, I2 <-> Q1, I <-> Q, im <-> qm (amp, ph, ret, up, hc, combiners, taps, monitor PDs, hooks, pads). Evidence: for 88 of 92 TM alias entries whose layout name differs from the registry name, the swapped instance overlaps the registry box better than the same-name instance (typically 0.4-0.9 vs 0.0). Exceptions: `tx1_tm_spl_i/spl_q` and `tx1_tm_wg_mmi_i/_q`, whose registry boxes were copied from TE without the swap (conf I, "geometry mirrored from TE1"); they follow the swap so the registry connections stay consistent (spl_i -> wg_I1_up), IoU 0.00-0.11. TX2 TM registry splitter boxes already follow the swap. The layout's own TM die-text labels agree with the registry (in `/tx1/mod_tm`, `text_Q2A` sits by `amp_I1` and `text_I1A` by `amp_Q2`); only the instance names are TE-frame names.
2. **Receiver PDs.** The PD absorber mesas are polygons of `rx_pd_balanced_pair`, not instances. Each PD is addressed by its own input taper and top contact (`taper_wg` + `top_contact_a` = side a, `taper_wg_2` + `top_contact_b` = side b). Side per PD from bbox overlap; TE2/TM2 are mirrored blocks and swap sides.
3. **TW lanes** are unnamed `straight` children of `tw` (`tw/@0..@3`); the electrode metal is polygons of the `tw` cell. Lane order per registry arm from geometry (TE: I1 @0, I2 @1, Q2 @2, Q1 @3; TM swapped consistently).
4. **One-to-many**: laser cavity = 7 pieces (`dbr_n/@0`, `link_n`, `gain/core`, `link_ph`, `phase/@0`, `link_s`, `dbr_s/@0`); LO top output = `top_feed, top_strip, top_sbend, top_section, feed_top`; RX signal guide = facet route + `in_sig`; RX dummy terminations = `dummyN` (joined path) + `curlN` (alias `extend`); TX relay source pads = `misc_pad_tx_relay_src_top` + `_bot`.
5. **Many-to-one**: `misc_pad_rx_jumper_1/2` and `rxlo_l*_mpd_pad_l/_r` describe the same pads (DevLog-001 open seams); both kept, jumper -> whole `mpd_pads`, pad_l/pad_r -> AREF elements.
6. **Geometry fallback rules**: IoU of axis-aligned bboxes; accept >= 0.25; unrelated candidate within 0.05 = ambiguous (-> none); unnamed child replaced by its parent when the parent's IoU is within 0.02 (pad wrapper vs inner pad); multi-shape components matched as a whole when union IoU >= 0.6, else per shape. AREF elements are candidates for arrays up to 64 elements (excludes nothing in practice; fill arrays are small but never win).
7. **Hierarchy root** id = `infinera_pic` (kind die), because the registry already has a subsystem with id `die` (die-level features). GDS grouping added: `tx_unit_1`, `tx_unit_2` (kind subsystem) as parents of laser/TE/TM; no RX grouping (the GDS has none).
8. **Schematic** fragments are drawn with `currentColor` (consumer sets `color` per category); items without components keep fixed generator colors and have empty `hit`/`highlight` (as in the blog viewer). Groups: 13 subsystems with schematic items + 2 TX units; `test` and `die` have no schematic items, so no group.
9. **Nets**: name = holding-cell C1 path (no leading slash) + `/` + label text, with the `@M2` layer suffix stripped; top-level labels keep the bare text. This approximates `checks.py` qualification (which writes unnamed instances as `<cell>#<k>`, not `@ordinal`). Net joins and auto terminal names from `checks.py` are not applied. Label `xy` in um (design units), 4 decimals.
10. **layoutOnly depth**: unmapped children of every ancestor of a mapped path (so siblings of mapped items, at whatever depth they occur), plus unmapped elements of an AREF that holds mapped elements. Containers' own polygons (TW electrodes, PD absorbers, gold fields drawn in subsystem cells) are not addressable by path and are not listed.

11. **Hierarchy `layout` blocks** (2026-12-05, accepted by the gdsjam orchestrator as an additive optional C4 field; schema id stays `gdsjam.lvs/1`): `layout {paths, match: "alias", note}` on 16 nodes, listed in `config/lvs_aliases.yaml` `hierarchy:`: `infinera_pic` -> `/`, `tx_unit_1/2` -> `/tx1`, `/tx2`, `tx{1,2}_laser` -> `/tx{1,2}/laser`, `tx{1,2}_te/_tm` -> `/tx{1,2}/mod_te`, `/mod_tm`, `rx_te1/tm1/te2/tm2` -> `/rxsig_*`, `rx_lo1/2` -> `/lo1`, `/lo2`, `rx_wll` -> `/wll`. Omitted: `die` and `test` (both inside `/die_frame`, which also holds the TX/RX facet ports, so neither owns it alone). The note counts mapped member paths inside the block (e.g. `tx1_te` 61 of 64; the outside ones are the facet route, the feed and the die-frame port). `--check` validates the field (shape, last key, match enum, paths resolve).

12. **C4/C1 amendments 2026-12-05** (master plan commit `b609680`, sections C1 and C4 "Amendments 2026-12-05"):
    - Hierarchy: optional `color` and `desc` on the 15 registry subsystem nodes, copied from `PIC_DATA.subsystems` (all 15 have both). Root `infinera_pic` and `tx_unit_1/2` have none (the registry has no such entries). Key order: base keys, `color`, `desc`, `layout`.
    - Schematic: optional `items[].kind` from the schematic.js builder that made the item (`scripts/lvs/schematic_export.js` `itemKind`): `wire()` -> wire (176); `device()` -> device (181), except kind `group` (BPD pair frames, border-only hit) -> frame (8); `text()` -> label (85); `line()` (TX/RX divider) -> frame (1). Totals: device 181, wire 176, label 85, frame 9 (451). `--check` also asserts that wire items reference only waveguide components.
    - C1 escaping: `%`, `/`, `[`, `]`, `@` inside names are percent-encoded (`%25 %2F %5B %5D %40`) when formatting and decoded when parsing (`gds_tree.escape_name / unescape_name / format_segment / parse_segment`); sibling uniqueness is decided on raw names; `resolve` parses segments with `parse_segment` and matches the canonical form. Unit checks pass. Infinera paths unchanged: component, layoutOnly, net and hierarchy paths and the golden file are identical to the previous commit (no such characters in this GDS).
    - Conventions verified by `--check`: `schematic.viewBox` = [x, y, w, h] = [-70, -55, 1740, 1055] (w, h > 0); group bboxes [x0, y0, x1, y1] inside the viewBox; root path `/`.

## Open seams / gaps for the UI
- Contract notes for the orchestrator: (a) readers must skip `$$$CONTEXT_INFO$$$`; (b) KLayout `a`/`b` naming of array vectors is the reverse of GDS col/row; (c) hierarchy-node `layout` block: proposed and accepted (decision 11, implemented); (d) C4 has no per-item `wire` flag (the blog viewer layers wires below devices; item order already encodes it: wires first).
- Show `match` and `note` per component; 11 name/alias matches have bbox IoU below 0.05 (listed in `outputs/lvs/report.md`), mostly small combiner boxes offset by 100-250 px and the four TX1 TM swap exceptions.
- 3 components are schematic-only (none); 161 registry components have no schematic item (the schematic draws 328 of 489).
- RX pads `pads/@0..@2`, `@7..@9`, TX1 amplitude-tuner pads `pad_i1a..q1a`, `pad_x1`, `hook_cpd` (TX1 TE) and others are layout-only (no registry entry).
- Hugging Face dataset card (`README.md`) contains only `license: mit` front matter and lists no files, so nothing was inserted; the user may want to add an attribution entry for the Infinera files (credit line and "derived reconstruction, educational use"), since the card's MIT license tag does not express that note.

## Hugging Face upload (2026-12-05)
- Dataset `jwt625/gdsii`, commit `76d26801616e168b758ce69e8a35b4bfb57ae222` ("Add Infinera 1.6T DP-64QAM PIC gdsfactory reconstruction (GDS) and its gdsjam LVS manifest"). The first `hf upload` call raised a client read timeout after the commit had landed; a second call found no changes and made no commit.
- https://huggingface.co/datasets/jwt625/gdsii/resolve/main/infinera_pic_layout_20261205.gds : HTTP 200, 2,136,354 bytes, sha256 `3a6f54f5170fae569e4b2d7113c157d9528477e1241601f14581815fb963b670` (= `outputs/layout.gds`)
- https://huggingface.co/datasets/jwt625/gdsii/resolve/main/infinera_pic_layout_20261205.lvs.json : HTTP 200, 566,238 bytes, sha256 `2dbac4e6a64b30131e1a80bc8dceb7005b25ff36a93e5149c5c9dd158db78c55` (= `outputs/lvs/infinera_pic.lvs.json`)
- 2026-12-05 manifest update (hierarchy `layout` blocks): commit `0ffd53b78e3f6a611489fd39987a341be9f64f8e` ("Update Infinera PIC LVS manifest: optional layout blocks on hierarchy nodes"); the client again timed out after the commit landed. Resolve URL of the manifest: HTTP 200, 568,289 bytes, sha256 `1a6c1ba37c5834873e1ded9f0dcbdfb2c5bbb4a2ebbee23e2bb7c0ad62a482b8` (= local file). GDS unchanged (HEAD: x-linked-size 2,136,354, x-linked-etag = the sha256 above).
- 2026-12-05 manifest update (amendments: subsystem color/desc, item kinds): commit `34eb30f027c6ff9dcba2c68bb50ca9b6efd6f987`. Resolve URL of the manifest: HTTP 200, 577,692 bytes, sha256 `bc9f33d444ba507a06574642ca6fb3ddf53a9db212cd71372aa3e0c26cfe59ec` (= local file). GDS unchanged.
- If the layout or the manifest changes, re-run the exporter and re-upload both files under new dated names (the manifest's `design.gdsFile` names the published GDS).

## Progress
- 2026-12-05: plan written. Recon of GDS records, PROPATTR key, rotations (see Findings).
- 2026-12-05: raw reader + C1 enumeration; KLayout order and bbox cross-check pass. Geometry candidate survey for all unmatched registry ids; alias table written by hand (blocks + explicit ids); TM swap found and verified per entry.
- 2026-12-05: exporter, schematic runner, nets, layoutOnly, golden paths, `--check` and report. Validation: 0 errors. Golden paths and nets cross-checked with KLayout.
- 2026-12-05: HF upload and verification (above). Local commit in PlayGround `3696d20` (not pushed).
- 2026-12-05: orchestrator accepted the hierarchy `layout` extension; implemented (decision 11), check 0 errors, report updated, manifest re-uploaded and verified, local commit `ec21ca2` (not pushed).
- 2026-12-05: contract amendments (decision 12): subsystem color/desc, schematic item kinds, C1 escaping with unit checks; check 0 errors; manifest re-uploaded and verified; local commit (not pushed).

## Handoff
- gdsjam W1: diff `outputs/lvs/golden_paths.json` (60 paths, `semantics` block states the bbox rule; compare with a 1-2 DBU tolerance because of non-orthogonal rotations). Paths include `@ordinal` segments, AREF wholes, AREF elements, a path through an AREF element, mirrored and rotated references.
- gdsjam W6: load `infinera_pic_layout_20261205.lvs.json` from the HF resolve URL next to the GDS; root hierarchy id is `infinera_pic`; colors via `currentColor`; nets `xy` in um.
- Re-run after any layout change; the alias table raises on a path that no longer resolves, and the report lists unused alias entries.
