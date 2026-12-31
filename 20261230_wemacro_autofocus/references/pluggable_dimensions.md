# Pluggable module dimensions for the opened-module photo holder

Read 2026-12-30. All dimensions in mm. Subject: optoelectronic parts inside opened modules (lid off), either still in the bottom shell or with the board lifted out.

Tags: no tag = read from the cited drawing. **(REF)** = reference dimension, no tolerance. **[derived]** = arithmetic from cited numbers. **[scaled]** = measured off a drawing or photo, about +-5% or worse. **[observed]** = seen in the teardown photos, no number. **N/A** = not found.

## 1. Sources

| Key | Document | Where |
|---|---|---|
| S1 | SFF-8661 Rev 2.5, 2018-06-22, QSFP+ 4X module (also the QSFP28/QSFP56 outline) | https://members.snia.org/document/dl/25959 |
| S2 | SFF-8436 Rev 4.9, 2018-08-31, QSFP+ (older, same outline; card edge drawing) | https://members.snia.org/document/dl/25896 |
| S3 | SFF-TA-1027 Rev 1.0.78, August 2025, **draft**, QSFP2 (QSFP112/QSFP224) | https://members.snia.org/document/dl/36947 |
| S4 | QSFP-DD MSA Hardware Rev 7.1, 2024-06-25 (QSFP-DD, DD800, DD1600) | http://www.qsfp-dd.com/wp-content/uploads/2024/07/QSFP-DD-Hardware-Rev7.1.pdf |
| S5 | OSFP Module Specification Rev 5.22, 2025-08-09 (OSFP, RHS, 1600) | https://www.osfpmsa.org/assets/pdf/OSFP_Module_Specification_Rev5_22.pdf |
| V1 | NVIDIA MMS1W50-HM 200G QSFP56 FR4 product specification, p10 drawing | https://docs.nvidia.com/mms1w50-hm-200gb-s-qsfp56-fr4-transceiver-product-specifications.pdf |
| V2 | FS 800GBASE-DR8 OSFP datasheet, p10 drawing | https://img-en.fs.com/file/datasheet/800gbase-dr8-osfp-datasheet.pdf |
| V3 | Cisco OSFP 800G data sheet, Table 6 (distributor copy; cisco.com refused the automated download) | https://cdn.blueally.com/cloudwifiworks/datasheets/osfp-800g-transceiver-modules-ds.pdf |
| V4 | Juniper hardware pages, "Typical Weight & Dimensions" | https://apps.juniper.net/hct/model/QDD-400G-DR4/hwspecs and .../OSFP-8X100G-FR1/hwspecs |
| V5 | Cisco QSFP-DD800 data sheet, **search excerpt only, page not opened** | https://www.cisco.com/c/en/us/products/collateral/interfaces-modules/transceiver-modules/qsfp-dd800-transceiver-modules-ds.html |
| V6 | Approved Networks 100G QSFP28 datasheet | https://approvednetworks.com/content/data%20sheets/transceivers/passport/100G-QSFP28-Passport-datasheet.pdf |
| P | Teardown post and photos | https://outside5sigma.com/teardown/100G-200G-400G-800G/ |

No drawing was found for the exact modules in the post (Intel 100G CWDM4, Innolight 200G FR4, Cisco/Finisar 400G DR4, Innolight 400G DR4+, Innolight 800G PSM8). V1 and V2 are the nearest equivalents from other vendors. The MSAs control the outside and the card edge only: **they do not control the lid parting line, the wall thickness, or the board outline inside the shell.**

## 2. Module outside

Datum D (QSFP family) and B (OSFP) = the hard stop near the rear. Lengths are taken from it.

| | QSFP+/28/56 | QSFP112 | QSFP-DD / DD800 | OSFP | OSFP-RHS (flat top) |
|---|---|---|---|---|---|
| Source | S1 Fig 5-1 p13; S2 Fig 8 p27 | S3 Fig 5-10 p34 | S4 Fig 42 p67; Fig 63 p91 | S5 Fig 3-2 p21, 3-3 p22 | S5 Fig 12-3 p109, 12-4 p110 |
| Body width | 18.35 +-0.10 | 18.35 +-0.10 | 18.35 +-0.1 | 22.58 +-0.10 | 22.58 +-0.10 |
| Body height | 8.50 +-0.10 | 8.50 +-0.10 | 8.5 +-0.1 | 13.00 +0.10/-0.20 | 9.50 +0.10/-0.20 |
| Body, hard stop to enlarged front | 48.2 min | 48.2 min | 48.2 min | 69.8 min | 75.50 min |
| Body including rear lid overhang | 52.4 (REF) | 52.4 (REF) | 58.26 (REF) | see overall | see overall |
| Enlarged front length | 20 max | 20 max; Type 2 35 max | 20 max; Type 2 35 max | see overall | see overall |
| Enlarged front width | 19 max | 19 max | 19 max | 22.93 max | 22.93 max |
| Front above body top | 3.4 max | 3.4 max; Type 2B 5.1 | 3.4 max (Type 1/2) | 0; Type 3 3.60 max | envelope 13.10 from bottom; Type 3 16.70 |
| **Front below body bottom** | **1.6 max** | **1.6 max** | **1.6 max** | **1.60 max** | **1.60 max** |
| Overall without tab | about 72.4 [derived] | 72.4 / 87.4 [derived] | 78.3 / 93.3 [derived] | 100.40 max; Type 2/3 116.40 max | 100.40 max; Type 2/3 116.40 max |
| Length with tab, from the hard stop | N/A in S1 | N/A | 118 (REF) S4 p133 | 139.1 (REF) S5 p175 | 144.8 (REF) S5 p175 |
| Bottom corner radius | 0.15-0.60 | 0.15-0.60 | N/A | 0.15-0.50 (Fig 3-7 p23) | 0.15-0.50 (Fig 12-5 p111) |

Real parts: QSFP56 FR4 (V1) 71.75 body, 123.30 with tab, 18.35 / 18.70 wide, 13.05 high at the front, 1.52 step below the body. QSFP28 (V6) 72, 122 with tab. OSFP DR8 (V2) 107 without tab, 139 from hard stop with tab, 22.38 wide, 12.95 high, 1.55 step below the body.

The step under the front is the detail that matters: a module laid on a flat plate rocks. The holder floor needs a relief at least 2 deep under the front section.

Label (low priority): QSFP bottom or front; QSFP-DD800 no label on the in-cage bottom; OSFP bottom, 15 x 20 or 27 x 18 at the front, or a 28 x 16 recess inside the cage (S5 Fig 3-4 to 3-6 p23). A clamp pad on the OSFP bottom may land on the label.

### Mass (complete module, lid on)

| Module | Mass | Source |
|---|---|---|
| Cisco OSFP 800G | 100 g max | V3 |
| Cisco QSFP-DD800 | 100 g max | V5, excerpt only |
| Juniper QDD-400G-DR4; OSFP-8X100G-FR1 | 0.2 kg, "typical" | V4. Conflicts with Cisco and looks rounded up; treat as upper bound |
| QSFP28 / QSFP56 | N/A | |
| Opened module or bare board | N/A, weigh | less than the closed module |

## 3. What is left to clamp with the lid off

Seen in the teardown photos (P):

- **QSFP28 and QSFP56**: the lid carries the rear overhang with the two square pad-inspection holes, which S1 Fig 5-1 places on the top. So the half that keeps the board is the **bottom shell**.
- With the lid gone, **the gold card edge overhangs the shell with no cover above it**. It is the most exposed part.
- The pull tab with its two long latch arms, and small return springs, come off with the lid. The latch channels are then empty slots.
- **QSFP-DD (Cisco/Finisar)**: board sits deep, with tall thin walls on both sides. Worst case for a tilted view.
- **OSFP (both Innolight)**: walls are thick, with lid screw holes, and end only slightly above the board. Taken as the bottom shell because the processor's thermal grease faces the removed heat sink half (inference).
- The walls step inward ahead of the latch pocket to make room for the latch arm. The board looks full width only **behind** the pocket.

| Feature | QSFP+/28/56/112 and QSFP-DD | OSFP | OSFP-RHS |
|---|---|---|---|
| Latch pocket, distance from hard stop | 29.6 +-0.10 | 44.59 +-0.08 (Fig 3-26 p34) | 50.29 +-0.08 (Fig 12-14 p115) |
| Latch arm channel height | 5.5 min, centred on the 8.5 body | 1.05 max to 7.90 min above bottom | same |
| Pocket height | 2.00 min arm tab; pocket 2.8 max (S3, S4) | 2.95 to 6.10 above bottom | same |
| Pocket depth from side face | 0.50 min | 0.90 +0.30/-0.10, given for OSFP1600 only (Fig 4-7 p40); 400G/800G N/A here | N/A |
| Width over the two latch arms | 18.45 max | 22.78 max | N/A |
| EMI contact band, from hard stop | 35.8 to 48.2 | 56.4 to 69.8 | 64.10 to 75.50 |
| Plain side wall behind the pocket | hard stop to about 27 [derived] | hard stop to about 42 [derived] | hard stop to about 48 [derived] |
| Bottom lip past the hard stop | 2.00 +-0.15, only 13.68 wide | 9.62 +-0.10, 16.25 wide | 3.92 +-0.10, 16.25 wide |
| Bottom lip thickness | 0.60 +-0.05 | 1.00 max | 1.00 max |

QSFP rows: S1 Fig 5-1, 5-2 p13-14; S3 Fig 5-10 p34; S4 Fig 42, 44 p67, 69. OSFP rear: S5 Fig 3-8 to 3-11 p24-25; RHS Fig 12-8, 12-9 p112.

The side walls of a QSFP shell start 3.6 min ahead of the hard stop, not at it. Start side pads about 5 ahead of the hard stop.

## 4. Board height in the shell and wall blocking

| | QSFP family | OSFP |
|---|---|---|
| Board underside above module bottom | 2.25 +-0.10 (S1 Fig 5-2; S4 Fig 44) | 3.40 (REF) (S5 Fig 3-16 p28) |
| Board top above module bottom | 3.25 [derived] | 4.40 (REF) (Fig 3-9 p24, 3-16 p28) |
| Lid outside top | 8.50 | 13.00 |
| Lid inside ceiling | N/A in spec | 8.40 in the example (3.40 + 5.00) [derived] |
| Shell wall top above bottom | N/A in spec; cannot exceed 8.5 | about 7.9 [scaled, Fig 3-8]; 8.1 step drawn in V2 |
| **Wall above board top** | **0 to 5.25, limit set by the lid** [derived] | **about 3.5 to 3.7** [derived from scaled] |

The parting line may be stepped: V1 shows it low at the rear and higher near the latch. The OSFP photos look lower than 3.5. Measure.

### Blocked strip next to the near wall [derived]

Camera axis tilted 55 deg from the board normal. A wall standing h above the feature hides features closer than `h x tan(55) = 1.43 h` when looking straight across the wall. If the view is also turned 45 deg along the module, the distance across the board is 0.71 of that. The whole lens cone needs more room: half-angle about 5.1 deg at 1x and 8.6 deg at 5x, f/2.8 (thin lens, pupil ratio 1; stopping down shrinks it).

| h | 55 deg, straight across, axis ray | same, turned 45 deg | straight across, full cone at 5x f/2.8 |
|---|---|---|---|
| 1 | 1.4 | 1.0 | 2.0 |
| 2 | 2.9 | 2.0 | 4.0 |
| 3 | 4.3 | 3.0 | 6.0 |
| 3.5 (OSFP, drawn) | 5.0 | 3.5 | 7.1 |
| 5.25 (QSFP family, limit) | 7.5 | 5.3 | 10.6 |

- Half the board is 8.2 (QSFP) or 9.7 (OSFP). At the QSFP limit the axis ray just reaches the centreline, but the full 5x cone is clipped there.
- Parts raised above the board need less: use h = wall top minus feature height.
- Three ways out: look along the module instead of across it (there is no side wall in that direction, though the front housing or processor may block); turn the module so the target is on the far side; lift the board out.
- The holder's own pads must stay **below the shell wall top**. A pad that stands higher adds directly to h.

## 5. Bare board, lifted out

| | QSFP+/28/56 | QSFP112 | QSFP-DD / DD800 | OSFP / OSFP800 |
|---|---|---|---|---|
| Source | S2 Fig 10 p29; S1 Fig 5-2 | S3 Fig 5-12 p38 | S4 Fig 45 p72; Fig 66 p95 | S5 Fig 3-21 p31; 3-24 p32; 3-25 p33 |
| Card edge width | 16.40 +-0.10 | 16.42 +-0.08 | 16.42 +-0.08 | 18.77 +-0.07 |
| Neck behind it | none | none | none | 16.25 +-0.20 (p31; p32 says +-0.25); optional on OSFP800 |
| Board width behind that | wider shoulder drawn, no dimension | N/A | N/A | 19.49 (REF) |
| Thickness at the card edge | 1.00 +-0.10 over pads | 1.0 (REF) | 1.0 (REF) over pads | 1.00 +-0.10 |
| Thickness elsewhere | N/A | N/A | N/A | N/A |
| Zone with no components, from the card end | about 6.1 min [derived: 3.60 + 1.10 + 1.45] | N/A | 12.05 [derived: 1.40 + 6.55 + 4.10]; DD800 12.25 | 4.8 min strict; 9.8 min "avoid" [derived: 1.40 + 3.40 / 8.40] |
| Outermost pad centre to side edge | 0.8 to 1.2 [derived] | 0.8 to 1.2 [derived] | 0.8 to 1.2 [derived] | N/A |
| **Component-free strip on the long edges** | **N/A** | **N/A** | **N/A** | **N/A** |
| Board length | about 52 (Intel) [scaled from photo] | N/A | N/A | N/A |

- No spec reserves a clear strip along the long edges, and the photos show small parts and the 400G DR4 wire bonds close to them. Do not design a deep edge groove. Assume 0.5 of overlap until each board is measured.
- The only spec-backed clear area is the card edge, and it is clear of components, not of contacts: gold pads fill both faces. Support it by its **side edges and end chamfer**, or on a soft insulating rest under the bare strip between pads and components. No hard clamp across the pads.
- The board alone is not the whole assembly. In the photos QSFP28/56 has LC barrels at the front; the 400G DR4 has a fiber ribbon to its front connector; the OSFPs have loose single fibers to theirs. The front connector must come out with the board and get its own support, or the fibers carry the load.
- Some optics sit on metal plates or in board cutouts, with thermal pads against the shell. Lifting may need screws out and heat, and may break bonds. Leaving the board in the shell is the safer default.

## 6. Contact rules, lid off

| Surface | Use |
|---|---|
| Bottom shell, outside bottom face | Yes, main support. Relief under the front (step up to 1.6); avoid labels and, on some OSFPs, bottom channels |
| Outside side walls behind the latch pocket, below the wall top | Yes, main clamp. Light force: the QSFP-DD walls are thin and now unsupported by the lid |
| Latch pockets, once the arms are off | Yes, for a small locating nub; not the main clamp. Best repeatable lengthwise reference |
| Hard stop faces | Yes, as a lengthwise stop; stay clear of the card edge |
| Front housing, underside and sides | Yes as a rest, if the pull tab is removed |
| Shell wall top, lid screw holes | Screw holes are usable for a tie-down [observed]; keep any screw head out of the view |
| EMI fingers or copper tape | No |
| Card edge pads | No |
| Bottom lip under the card edge | No, 0.60 thick on QSFP |
| Wire bonds, lenses, isolators, bare chips, yellow transparent covers, fibers, fiber blocks, board top | Never. No soft pads, no hold-down strap across the top |

Isometric view: the camera sees the top, one end and one long side. What is left is the bottom, the far side wall, the far end, and the lower part of the near side wall. For component shots the near side only has to stay lower than the shell wall.

Static electricity: the parts are exposed. Ordinary PLA/PETG is insulating; a grounded contact to the metal shell is prudent (engineering judgement, no source).

## 7. Common holder [derived]

Two width inserts, one base:

| Insert | Covers | Nominal width | Pad height limit above module bottom | Length behind latch pocket |
|---|---|---|---|---|
| A | QSFP+/28/56/112, QSFP-DD, DD800 | 18.35 +-0.10 (front 19.0) | below the measured wall top; 3 is at or under the board top | about 5 to 27 ahead of the hard stop |
| B | OSFP, OSFP800, RHS | 22.58 +-0.10 (front 22.93) | below the measured wall top; 4 is under the board top | about 2 to 42 ahead of the hard stop |
| C | bare boards | 16.4 to 19.5 | jaws below the board top | card end rest plus soft side jaws |

Envelope for the base: width 18.35 to 22.93; height 8.5 to 13.0, or 18.2 over the largest OSFP Type 3 front (1.60 + 13.0 + 3.60); length 72 to 116.4 without pull tab; load 100 g sourced maximum, design for 200 g. Adjustable jaw travel to cover shells and boards in one: 16 to 23.

With the module tilted 55 deg, gravity along the slope is 0.82 of the weight: 0.8 N at 100 g, 1.6 N at 200 g. A lower end stop should carry that, not side friction.

## 8. Measure by hand

1. Shell wall top above the board top, both sides, at each optical part, and wall thickness. This decides whether each module can be shot in the shell.
2. Parting line steps along the length.
3. Bare board outline: length, full width behind the latch pocket, width ahead of it, thickness away from the card edge.
4. Clear strip along both long edges, top and underside.
5. Tallest part on top and on the underside.
6. Fiber length and how the front connector is fixed; whether optics are glued to the shell.
7. Front step below the body, label position, pull tab removable or not.
8. Mass opened, and bare board mass.
9. Lid screw thread and hole positions.

## 9. Check of the 2026-10-02 extract

File: `20261002_interconnect_film/references/interconnect/dimension_extracts_2026-10-02.md`. OSFP 5.22 and QSFP-DD 5.1 files re-downloaded, SHA-256 identical. Numbers used here match, with three corrections and one addition:

- QSFP-DD "overall length with handle 118 ref" is from the **hard stop** to the handle end, not overall. The rear overhang adds 10.06, so about 128 overall [derived].
- OSFP "pad-region width 18.77" is the **card edge width**; 16.25 is the **neck**, and 19.49 the board behind it.
- OSFP "internal cavity height 9.20" is measured from the module's **outside bottom**. The ceiling above the outside bottom is 8.40 in that example, giving 4.0 above the board top.
- Addition: the 44.59 latch distance is for OSFP and OSFP800; OSFP1600 uses 44.57 +-0.08 (Fig 4-7 p40).

## 10. Not pursued

OSFP-XD, SFP, cable ends and 1600G variants were dropped on request. QSFP-DD1600 mechanics are published in S4 chapter 8; OSFP1600 in S5 chapter 4. Neither was transcribed. The QSFP112 MSA itself was not used; the SFF draft covers it.
