# DevLog-000-02: Component and subsystem catalog (Wave 1c)

| Field | Value |
|---|---|
| Date | 2026-12-05 |
| Status | Done (Wave 1c) |
| Owner | catalog agent, under the DevLog-000 orchestrator |
| Machine-readable | `config/catalog.yaml` (unit_cells, non_registry, subsystems, work_packages) |
| Crops | `.scratch/catalog/*.png` (gitignored) |
| Frame | full-res display-orientation px (19091 x 20000), same as `references/pic_map_data.js`; x right, y down |

Tags: [measured] = from crops or correlation in this pass; [registry] = registry bbox/desc, not re-measured; [estimate] = judgement with range; [assumed] = not resolvable; [open] = needs a decision.

## Method
- Parsed the registry (489 components, 143 of them WG routes, 329 connections). Every non-WG component is assigned to exactly one unit-cell type (checked: 0 unassigned).
- Native (1x) and reduced crops of one or more copies of each device class, read by eye.
- Copy relations: phase correlation of gradient-magnitude images at 0.5x, in strips (RF row, tuners, monitor region, lasers, bottom). Mirror tests flip one half and correlate against the window mirrored about a trial axis. Quality q = peak / 50th-highest peak (q > 5 is a clean lock).
- Facet port centres: dark-band detection on rows y = 18950 and 18990 across the whole bottom edge.
- Dummy fill: dot segmentation and nearest-neighbour statistics at three sites.

## Unit-cell types (33 types, 5 families)

| Type | Family | Count | Base cell | Reference instance | Notes |
|---|---|---|---|---|---|
| mmi2x2_tapered_split | passives | 4 | custom (from mmi2x2 / mmi_tapered) | tx2_te_split1 | TX first splitter: 2 inputs ~20 px apart, V body ~350 px, U flare + teardrop, dummy input -> long curl |
| y_junction | passives | 37 | custom (bend_s arms + taper stem) | tx2_te_split2_q / tx2_te_comb_iq / tx2_te_tap_i | variants: adiabatic_split 8, merge 14, tap 15 |
| curl_terminator | passives | 27 (+3 not in registry) | terminator_spiral or custom | tx2_te_term_qm (hook), rxsig_te1_dummy3 (long curl) | hook after MPDs; long curl on TX MMI dummy and RX hybrid dummies |
| ssc_facet_port | passives | 9 | taper / edge_coupler_silicon, custom double-line tip | tx1_te_port | pitch 1503.6 px, tilt ~6 deg |
| hybrid_90_two_section | passives | 4 | custom (2 stacked gf mmi bodies); mmi_90degree_hybrid is not a match | rxsig_te1_hyb | main ~110 x 1510, secondary ~65 x 700 [registry] |
| tw_mzm_4lane | modulator | 4 (16 lanes) | custom (4x straight_pn + segmented electrode) | tx2_te_tw | lane pitch ~55, segment taps ~40 px |
| amp_tuner | modulator | 16 | straight_pin + pad_rectangular | tx2_te_amp_i1 | ~500 px doped section + tab to adjacent pad |
| heater_contact_array | modulator | 28 | straight_heater_metal + 2 via columns | tx2_te_ph_i1 / tx2_dbr_top / rxlo_l1_phase | variants: iq_phase 16 (~1670), dbr 8 (~3100-3350), laser_phase 4 (~780) |
| gain_section_comb | active | 4 | custom (coupon + comb fingers + bus) | tx2_gain | finger pitch ~112 px; comb east except LO1 |
| inp_coupon_section | active | 7 | custom (coupon + taper boxes + strip electrode) | tx2_te_soa | variants: soa 4, sh 2 (WLL), test 1 |
| mpd_waveguide | active | 14 | custom (ge_detector_straight_si_contacts analogue) | tx2_te_pd_im | 12 TX + 2 LO, each ends in a hook |
| rx_pd_balanced_pair | active | 8 pairs (16 PDs) | custom | rxsig_te1_bpd_o | PD ~80 x 180, pair sep ~150, bias node between |
| pad_row_gssgssg | pads | 4 | pad / pad_rectangular (pad_gsg as start) | tx2_te_pad_rf | G S S G(2 bonds) S S G; round S pads with ring |
| pad_row_rx_rf | pads | 8 | same primitives | rxsig_te1_pads_o | per RX unit G S S G S S G + DC rail y~3160 |
| pad_rect | pads | 67 | pad_rectangular (+ frame) | tx2_te_pad_i1a | all device / probe / bond pads, sizes as params |
| jump_pad | pads | 14 | pad_array / pad_rectangular | misc_pad_jump_array | relay and hop pads only |
| ground_plane_pad | pads | 1 | rectangle with notch | misc_pad_top_center | |
| fiducial_disk_frame, small_disk, corner_edge_marks, cross_mark_ic1, cross_mark_res1, layer_mark_column, die_text_id, die_outline | die_features | 3, 2, 4, 1, 1, 2, 2, 1 | circle, rectangle, cross / align_wafer, text | first id of each | corner marks symmetric about x~9608 |
| iso_trench_ring | die_features | 2 (registry) | custom ring | misc_trench_jump_array_ring | more rings inventoried below |
| test_tlm_ladder, test_resistor_strip, test_mesa_array, test_mesa, test_via_chain_uct, test_window, test_implant_resistor | die_features | 2, 1, 2, 8, 1, 12, 2 | pad_array, via_chain, rectangle/ellipse, custom | first id of each | |

### Merge and split decisions (from what the crops show)
- **TX first splitter vs Y-junctions: different.** The TX first-level splitter has two inputs (feed + dummy to a curl), a V-shaped body and a U-flare with a teardrop at the output notch. LO top split, WLL combiner and TX IQ combiner are plain symmetric Y-junctions: one stem, sharp V notch, no dummy port.
- **TX1 and TX2 first splitters: same device.** The registry calls the TX1 copies "MMI-like" and the TX2 copies a "lobed taper/Y". The crops look identical, and correlation locks TX1 -> TX2 at dx = 4468.
- **One y_junction with three presets:** adiabatic_split (2nd-level), merge (I/Q, IQ, LO top, WLL), tap (monitor taps, LO bottom splits). The image does not show the tap ratio, so it is [assumed].
- **One heater_contact_array:** the IQ thermal phase tuners, the DBR mirror heaters and the laser phase sections all use the same construction. Each is a strip with two columns of ~45 px square contacts, columns ~100 px apart, rows every ~63-67 px. Only the length differs.
- **Amplitude tuners are not SOA-like.** They have no III-V coupon and no taper boxes. Their orange core line matches the TW lanes, which points to a short doped-Si (PIN) attenuator. That fits the post's "absorptive" reading.
- **One inp_coupon_section covers the SOAs, the WLL SH sections and the test coupon device.** All three are coupons with taper boxes at both ends and a strip electrode. Only the length differs.
- **One DBR laser core for TX and LO.** The DBR N, phase and DBR S strips of TX laser 1 line up with LO2 at offset (+12715, -1610). LO1 is the mirror of LO2. The pad frame (tx vs lo) is the only difference.

## Subsystems and copy relations

| Subsystem | Copies | Relation (px) | Evidence | Per-instance parameters |
|---|---|---|---|---|
| tx_iq_modulator | TE1, TM1, TE2, TM2 | TM1 = mirror(TE1) about x = 3444 +-3; TE2 = TE1 + (4468, -2); TM2 = mirror about x = 7915 +-3 | mirror q 3-20 over 6 strips per unit; translation q 7-35 | TM pad stack: TMIM pad ~+450, PICG ~+560, SOA pad ~+400 px in y vs mirrored TE; arm names W->E TE I1 I2 Q2 Q1, TM I2 I1 Q1 Q2 (mirror with I<->Q swapped); labels unmirrored |
| dbr_laser | TX1, TX2, LO2, LO1 | TX2 = TX1 + (4468, -2); LO2 core = TX1 + (12715, -1610); LO1 = mirror(LO2) about x = 14656 | strip correlation on DBR/phase sections | pad frame tx vs lo; comb side (east except LO1) |
| tx_unit | TX1, TX2 | TX2 = TX1 + (4468, -2), holds y 1950-17500 including the TM feed loop | 5 strips, q 7-35 | facet routes and die-level pads excluded |
| rx_receiver | TE1, TM1, TE2, TM2 | TM1 = TE1 + (1507, 0); TM2 = mirror(TE1), TE2 = mirror(TM1) about x = 14656 | translation q 36; mirror q 9-17 | signal + LO entry routes at chip level; labels |
| rx_lo_block | LO1, LO2 | mirror about x = 14656, except the top-end routing | mirror q 8.7 (laser), 10.9 (bottom split / MPD) | LO1 top split at (13150, 2580) on the top edge; LO2 top branch on the right edge (17580-17730, 6650-6980) |
| wll_path | 1 | - | - | - |
| die_frame (+ test, middle column) | 1 | corner marks symmetric about x ~ 9608 | facet-row detection | - |

Facet port centres at y = 18950 [measured]: TE1 2477, TM1 3981, TE2 5485, TM2 6988.5, TE3 9994.5, TM3 11498, TE4 13001, TM4 14505, WLL 16008.5. The pitch is 1503.6 px with one empty slot at ~8491. The span is centred at 9243, not at the die centre (~9608). Because the TX unit offset (4468) is not a multiple of the port pitch, each TX facet route is its own per-instance route.

## Items not in the registry (details in `non_registry`)
- **Text:** 50 labels with measured positions: TX/RX block labels, the 8 TE1/TM1 amplitude labels, 9 vertical port labels, 126, TR6A_301 and all facet-row test labels. Another 102 labels are attached to registry components by their bbox, for Wave 2/3 to measure exactly. Labels are placed after mirroring, so text always reads normally.
- **Dummy fill:** square grid, pitch 44-45 px, dots ~20 +-4 px, axis-aligned. Four regions are listed with exclusion rules (WG keep-out bands, metal, MMI/hybrid/PD clearings, test windows). Irregular curved voids in the facet row and the TX field match no visible feature. They are tagged [unresolved] and will not be traced.
- **Trenches:** rings around round RF pads, frames around rect pads, outlines around each RX channel, and the inferred TX polarisation divider [open]. WG trench bands belong to the WG cross-section.
- **Facet bands:** a teal SSC zone at y ~18150-18850 and a light edge band at ~18880-19040.
- **Metal routing classes:** rf_tx (4 x 2 diff pairs), rf_rx (16 straps), rx_pd_bias_rail (4), dc_amp_tuner (16 tabs), dc_phase_tuner (16 x 2 leads), dc_mpd (14), dc_soa (+SH/SHG), dc_laser (4 lasers), jump_relay, ground_fields.
- **Registry gaps found:** tx2_te_term_mmi1 and tx2_tm_term_mmi1 are visible but missing. tx1_te_term_cpd is inferred because a wire shadow hides it. TX1 has no separate amplitude-pad entries (TX2 has *_pad_*a).

## Work packages (max 10 concurrent)

| Wave | Package | Owns | Seams |
|---|---|---|---|
| 2 | W2-A passives | `scripts/pic/cells/passives.py`, `config/cells_passives.yaml` | WG cross-section name `trench_wg` fixed up front; port names per catalog |
| 2 | W2-B modulator + thermal | `cells/modulator.py`, `config/cells_modulator.yaml` | e1/e2 electrical ports; lane pitch param |
| 2 | W2-C active | `cells/active.py`, `config/cells_active.yaml` | MPD o2 -> hook from W2-A; comb side param |
| 2 | W2-D pads | `cells/pads.py`, `config/cells_pads.yaml` | pad e_* ports on M3 + NET_LABEL |
| 2 | W2-E die features | `cells/die_features.py`, `config/cells_die_features.yaml` | `text()` and `fill(region, keepouts)` APIs |
| 3 | W3-A tx_iq_modulator | `subsystems/tx_iq_modulator.py`, `config/tx_iq_modulator.yaml` | o_in, o_out, DC pad ports; origin = laser axis |
| 3 | W3-B dbr_laser + tx_unit | `subsystems/dbr_laser.py`, `subsystems/tx_unit.py`, configs | dbr_laser(variant) signature for W3-D |
| 3 | W3-C rx_receiver | `subsystems/rx_receiver.py`, config | o_sig, o_lo; origin = hybrid centre |
| 3 | W3-D rx_lo_block + wll_path | `subsystems/rx_lo_block.py`, `subsystems/wll_path.py`, configs | starts after the W3-B signature |
| 3 | W3-E die_frame | `subsystems/die_frame.py`, `config/die_frame.yaml` | facet x grid for W4 |
| 4 | W4-A chip + optical routing | `scripts/pic/chip.py`, `scripts/build_pic.py`, `config/chip.yaml`, `scripts/pic/routing/optical.py` | publishes instance port coordinates |
| 4 | W4-B metal TX1 (x < 5700) | `routing/metal_tx1.py`, config | boundary x = 5700 |
| 4 | W4-C metal TX2 (5700-9900) | `routing/metal_tx2.py`, config | boundaries 5700 / 9900 |
| 4 | W4-D metal middle + RX (x > 9900) | `routing/metal_mid_rx.py`, config | boundary 9900 |
| 4 | W4-E fill + trenches + text pass | `routing/fill_pass.py`, `config/fill.yaml` | runs last, read-only on others |

Peak concurrency: 5 agents in Wave 2, 5 in Wave 3, and then 1 + 4 in Wave 4.

## Open questions
1. Device class of the TX first splitter: a tapered 2x2 MMI or a 2x2 adiabatic coupler? The teardrop at its output notch is also unexplained. Proposal: build a tapered 2x2 MMI tagged [assumed].
2. Tap split ratio: Y-branch geometry suggests 50/50, which is unusual for monitor taps. Proposal: [assumed] 50/50 geometry, or an asymmetric arm width.
3. The orange doped-core lines (TW lanes, amplitude tuners) have no layer in `config/layers.yaml`. A DOPING / PN layer is probably needed (harness owner).
4. The teal SSC zone at the facet: drawn layer (SSC window) or a cladding colour change?
5. The RX PD input "box with orange H edges" at y ~3020-3250: a WG transition box or a crossing under the bias rail?
6. The TX polarisation divider trench is not visible at 10x. Draw it or skip it?
7. The right-edge WLL branch crossing near (17730, 7230) is unresolved (registry caveat).

## TODO
- [x] Parse the registry and assign every non-WG component to a type (2026-12-05)
- [x] Native crops of each class; merge/split decisions (2026-12-05)
- [x] Copy relations by correlation (TX mirror/translation, RX mirror/translation, TX laser vs LO) (2026-12-05)
- [x] Facet port grid, dummy fill pitch, text label positions (2026-12-05)
- [x] `config/catalog.yaml` + this DevLog (2026-12-05)
- [ ] Orchestrator: confirm open questions 1-3 before Wave 2

## Progress
- 2026-12-05: Read DevLog-000, the post and RFD-009, then parsed the registry. Took ~70 crops in `.scratch/catalog/`. Measured copy relations, the facet grid and the fill pitch. Wrote `config/catalog.yaml`, which was generated once by a scratch script and should be edited directly from now on.
