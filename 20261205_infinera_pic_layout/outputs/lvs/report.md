# LVS manifest report: infinera_pic

Generated 2026-12-06 by `scripts/export_lvs_manifest.py`. Schema `gdsjam.lvs/1` (gdsjam DevLog-008-00 contract C4); paths per contract C1.

## Validation

| Check | Result |
|---|---|
| Manifest file size | 578377 bytes (564.8 KiB) |
| Schema shape (C4 keys, enums, ISO date, colors) | pass |
| Component paths resolve in the GDS | 543 resolved |
| Component ids unique | pass (489 ids) |
| Hierarchy nodes with optional `layout` block (paths resolve) | 16 |
| Hierarchy ids unique, parents exist | pass (507 nodes) |
| Connection endpoints exist | pass (329 connections) |
| Schematic items (comps exist, no script/on*/href/url) | 451 items, 328 components drawn |
| Schematic item kinds (optional) | device 181, frame 9, label 85, wire 176 |
| Subsystem nodes with registry color / desc (optional) | 15 / 15 |
| layoutOnly paths resolve | 420 of 420 |
| Net labels (NET_LABEL 90/0 text occurrences) | 289 labels in 257 nets |
| Golden paths re-resolved (cell, level, bbox) | 60 |
| C1 formatter/parser unit checks (`scripts/lvs/test_gds_tree.py`) | test_escape_roundtrip pass; test_format_parse pass; test_synthetic_gds pass |
| Conventions | viewBox [x, y, w, h]; group bboxes [x0, y0, x1, y1] inside the viewBox; root path `/` |
| Errors | 0 |

## Match statistics

| Match | Components |
|---|---|
| exact | 97 |
| alias | 339 |
| geometry | 50 |
| none | 3 |
| total | 489 |

| Subsystem | exact | alias | geometry | none |
|---|---|---|---|---|
| tx1_laser | 0 | 5 | 5 | 0 |
| tx1_te | 1 | 59 | 4 | 0 |
| tx1_tm | 1 | 60 | 4 | 0 |
| tx2_laser | 1 | 10 | 2 | 1 |
| tx2_te | 1 | 63 | 4 | 1 |
| tx2_tm | 1 | 63 | 4 | 1 |
| rx_te1 | 11 | 7 | 2 | 0 |
| rx_tm1 | 11 | 7 | 2 | 0 |
| rx_te2 | 11 | 7 | 2 | 0 |
| rx_tm2 | 11 | 7 | 2 | 0 |
| rx_lo1 | 0 | 19 | 5 | 0 |
| rx_lo2 | 0 | 20 | 4 | 0 |
| rx_wll | 1 | 11 | 0 | 0 |
| test | 23 | 0 | 8 | 0 |
| die | 24 | 1 | 2 | 0 |

| Category | exact | alias | geometry | none |
|---|---|---|---|---|
| amp_tune | 0 | 16 | 0 | 0 |
| combiner | 0 | 13 | 0 | 0 |
| dbr | 0 | 8 | 0 | 0 |
| gain | 0 | 4 | 0 | 0 |
| hybrid | 4 | 8 | 0 | 0 |
| laser_phase | 1 | 3 | 0 | 0 |
| mark | 16 | 0 | 0 | 0 |
| mod_fast | 0 | 0 | 16 | 0 |
| mpd | 0 | 14 | 0 | 0 |
| pad | 8 | 68 | 26 | 0 |
| phase_tune | 0 | 16 | 0 | 0 |
| port | 9 | 0 | 0 | 0 |
| rx_pd | 8 | 16 | 0 | 0 |
| soa | 0 | 6 | 0 | 0 |
| splitter | 0 | 28 | 0 | 0 |
| term | 12 | 15 | 0 | 0 |
| test | 21 | 0 | 8 | 0 |
| trench | 2 | 0 | 0 | 0 |
| wg | 16 | 124 | 0 | 3 |

## Unmatched registry components (schematic-only)

| Id | Category | Reason |
|---|---|---|
| tx2_laser_topbox | wg | alias table entry (not modelled: small box on the TX2 north feed (DevLog-001 open seams)) |
| tx2_te_xarr | wg | alias table entry (not modelled: 4-waveguide transition block, function N/A in the registry) |
| tx2_tm_xarr | wg | alias table entry (not modelled: 4-waveguide transition block, function N/A in the registry) |

## Geometry matches

| Id | Paths | Note |
|---|---|---|
| tx1_pad_gain_w | /tx1/laser/pad_gain_ret | geometry: IoU 0.95 |
| tx1_pad_gain_e | /tx1/laser/pad_gain_comb | geometry: IoU 0.67 |
| tx1_pad_dbr_n | /tx1/laser/pad_mira<br>/tx1/laser/field_label_field<br>/tx1/laser/pad_mirag | geometry per shape: IoU 0.44, 0.48, 0.44 |
| tx1_pad_phase | /tx1/laser/pad_phg | geometry per shape: IoU 0.43; 2 of 3 shapes unmatched |
| tx1_pad_dbr_s | /tx1/laser/pad_mirb | geometry: IoU 0.47 |
| tx1_te_mod_I1 | /tx1/mod_te/tw/@0 | geometry: IoU 0.59 |
| tx1_te_mod_I2 | /tx1/mod_te/tw/@1 | geometry: IoU 0.70 |
| tx1_te_mod_Q2 | /tx1/mod_te/tw/@2 | geometry: IoU 0.69 |
| tx1_te_mod_Q1 | /tx1/mod_te/tw/@3 | geometry: IoU 0.42 |
| tx1_tm_mod_Q2 | /tx1/mod_tm/tw/@0 | geometry: IoU 0.59 |
| tx1_tm_mod_Q1 | /tx1/mod_tm/tw/@1 | geometry: IoU 0.70 |
| tx1_tm_mod_I1 | /tx1/mod_tm/tw/@2 | geometry: IoU 0.69 |
| tx1_tm_mod_I2 | /tx1/mod_tm/tw/@3 | geometry: IoU 0.42 |
| tx2_pad_gain_l | /tx2/laser/pad_gain_ret | geometry: IoU 0.94 |
| tx2_pad_gain_r | /tx2/laser/pad_gain_comb | geometry: IoU 0.88 |
| tx2_te_mod_i1 | /tx2/mod_te/tw/@0 | geometry: IoU 0.65 |
| tx2_te_mod_i2 | /tx2/mod_te/tw/@1 | geometry: IoU 0.74 |
| tx2_te_mod_q2 | /tx2/mod_te/tw/@2 | geometry: IoU 0.61 |
| tx2_te_mod_q1 | /tx2/mod_te/tw/@3 | geometry: IoU 0.64 |
| tx2_tm_mod_q2 | /tx2/mod_tm/tw/@0 | geometry: IoU 0.66 |
| tx2_tm_mod_q1 | /tx2/mod_tm/tw/@1 | geometry: IoU 0.77 |
| tx2_tm_mod_i1 | /tx2/mod_tm/tw/@2 | geometry: IoU 0.70 |
| tx2_tm_mod_i2 | /tx2/mod_tm/tw/@3 | geometry: IoU 0.65 |
| rxsig_te1_pads_o | /rxsig_te1/pads/@3<br>/rxsig_te1/pads/@4 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_te1_pads_v | /rxsig_te1/pads/@5<br>/rxsig_te1/pads/@6 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_tm1_pads_o | /rxsig_tm1/pads/@3<br>/rxsig_tm1/pads/@4 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_tm1_pads_v | /rxsig_tm1/pads/@5<br>/rxsig_tm1/pads/@6 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_te2_pads_o | /rxsig_te2/pads/@4<br>/rxsig_te2/pads/@3 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_te2_pads_v | /rxsig_te2/pads/@6<br>/rxsig_te2/pads/@5 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_tm2_pads_o | /rxsig_tm2/pads/@4<br>/rxsig_tm2/pads/@3 | geometry per shape: IoU 0.74, 0.74 |
| rxsig_tm2_pads_v | /rxsig_tm2/pads/@6<br>/rxsig_tm2/pads/@5 | geometry per shape: IoU 0.74, 0.74 |
| rxlo_l1_pad_gain_l | /lo1/laser/pad_gain_comb | geometry: IoU 0.89 |
| rxlo_l1_pad_gain_r | /lo1/laser/pad_gain_ret | geometry: IoU 0.95 |
| rxlo_l1_pad_ph_r | /lo1/laser/pad_phg | geometry: IoU 0.82 |
| rxlo_l1_mpd_pad_l | /lo1/mpd_pads/@0/@0[0,0] | geometry: IoU 0.90 |
| rxlo_l1_mpd_pad_r | /lo1/mpd_pads/@0/@0[1,0] | geometry: IoU 0.88 |
| rxlo_l2_pad_gain_l | /lo2/laser/pad_gain_ret | geometry: IoU 1.00 |
| rxlo_l2_pad_gain_r | /lo2/laser/pad_gain_comb | geometry: IoU 1.00 |
| rxlo_l2_mpd_pad_l | /lo2/mpd_pads/@0/@0[0,0] | geometry: IoU 0.90 |
| rxlo_l2_mpd_pad_r | /lo2/mpd_pads/@0/@0[1,0] | geometry: IoU 0.89 |
| misc_test_mesa_a1 | /die_frame/misc_test_mesa_array_a/mesa1 | geometry: IoU 0.96 |
| misc_test_mesa_a2 | /die_frame/misc_test_mesa_array_a/mesa2 | geometry: IoU 0.82 |
| misc_test_mesa_a3 | /die_frame/misc_test_mesa_array_a/mesa3 | geometry: IoU 0.88 |
| misc_test_mesa_a4 | /die_frame/misc_test_mesa_array_a/mesa4 | geometry: IoU 0.91 |
| misc_test_mesa_b1 | /die_frame/misc_test_mesa_array_b/mesa4 | geometry: IoU 0.79 |
| misc_test_mesa_b2 | /die_frame/misc_test_mesa_array_b/mesa3 | geometry: IoU 0.79 |
| misc_test_mesa_b3 | /die_frame/misc_test_mesa_array_b/mesa2 | geometry: IoU 0.67 |
| misc_test_mesa_b4 | /die_frame/misc_test_mesa_array_b/mesa1 | geometry: IoU 0.86 |
| misc_pad_rx_jumper_1 | /lo1/mpd_pads | geometry: IoU 0.96 |
| misc_pad_rx_jumper_2 | /lo2/mpd_pads | geometry: IoU 0.97 |

## Name/alias matches with bbox IoU below 0.05 (review list)

Registry boxes are approximate (conf I = inferred). Low IoU here means the registry box and the layout instance bbox differ in size or position; the mapping itself is by name or alias.

| Id | conf | Paths | IoU |
|---|---|---|---|
| tx1_te_comb_q | I | /tx1/mod_te/comb_q | 0.018 |
| tx1_tm_spl_i | I | /tx1/mod_tm/spl_q | 0.047 |
| tx1_tm_wg_mmi_i | I | /tx1/mod_tm/mmi_q | 0.000 |
| tx1_tm_wg_mmi_q | I | /tx1/mod_tm/mmi_i | 0.000 |
| tx1_tm_comb_i | I | /tx1/mod_tm/comb_q | 0.018 |
| tx1_te_term_im | I | /tx1/mod_te/hook_im | 0.025 |
| tx2_te_amp_q2 | L | /tx2/mod_te/amp_Q2 | 0.047 |
| tx2_te_comb_i | I | /tx2/mod_te/comb_i | 0.008 |
| tx2_te_comb_q | I | /tx2/mod_te/comb_q | 0.017 |
| tx2_tm_comb_i | I | /tx2/mod_tm/comb_q | 0.017 |
| tx2_tm_comb_q | I | /tx2/mod_tm/comb_i | 0.007 |

## Alias table entries not used

- none

## Hierarchy layout blocks (optional C4 extension)

| Node | Kind | Paths | Note |
|---|---|---|---|
| infinera_pic | die | / | layout block from the alias table; 543 of 543 mapped member paths inside |
| tx_unit_1 | subsystem | /tx1 | layout block from the alias table; 143 of 147 mapped member paths inside |
| tx_unit_2 | subsystem | /tx2 | layout block from the alias table; 145 of 149 mapped member paths inside |
| tx1_laser | subsystem | /tx1/laser | layout block from the alias table; 18 of 18 mapped member paths inside |
| tx1_te | subsystem | /tx1/mod_te | layout block from the alias table; 61 of 64 mapped member paths inside |
| tx1_tm | subsystem | /tx1/mod_tm | layout block from the alias table; 62 of 65 mapped member paths inside |
| tx2_laser | subsystem | /tx2/laser | layout block from the alias table; 11 of 13 mapped member paths inside |
| tx2_te | subsystem | /tx2/mod_te | layout block from the alias table; 66 of 68 mapped member paths inside |
| tx2_tm | subsystem | /tx2/mod_tm | layout block from the alias table; 66 of 68 mapped member paths inside |
| rx_te1 | subsystem | /rxsig_te1 | layout block from the alias table; 28 of 30 mapped member paths inside |
| rx_tm1 | subsystem | /rxsig_tm1 | layout block from the alias table; 28 of 30 mapped member paths inside |
| rx_te2 | subsystem | /rxsig_te2 | layout block from the alias table; 28 of 30 mapped member paths inside |
| rx_tm2 | subsystem | /rxsig_tm2 | layout block from the alias table; 28 of 30 mapped member paths inside |
| rx_lo1 | subsystem | /lo1 | layout block from the alias table; 26 of 28 mapped member paths inside |
| rx_lo2 | subsystem | /lo2 | layout block from the alias table; 26 of 28 mapped member paths inside |
| rx_wll | subsystem | /wll | layout block from the alias table; 11 of 12 mapped member paths inside |

## Layout-only paths

420 paths (unmapped children of every ancestor of a mapped path): fill 1, frame 102, label 101, other 48, routing 168.

## Schematic

451 items from `references/pic_map_schematic.js` run under node (`scripts/lvs/schematic_export.js`); fragments drawn with `currentColor`. Groups: tx_unit_1, tx_unit_2, tx1_laser, tx1_te, tx1_tm, tx2_laser, tx2_te, tx2_tm, rx_te1, rx_tm1, rx_te2, rx_tm2, rx_lo1, rx_lo2, rx_wll.

