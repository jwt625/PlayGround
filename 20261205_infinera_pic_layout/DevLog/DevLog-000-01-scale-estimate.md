# DevLog-000-01: Image scale (um/px) estimate

| Field | Value |
|---|---|
| Date | 2026-12-05 |
| Parent | DevLog-000 (Wave 1b: scale + global dimensions) |
| Output | `config/scale.yaml` (central value, ranges, evidence lines, global dimensions) |
| Evidence crops/plot | `.scratch/scale/` (`evidence_ranges.png`, pad/ball/wire/WG/MMI/fill crops, `m.py` profile helpers) |

## Result
- **um_per_px = 0.29** [estimate]. Likely range 0.26-0.32; wide range 0.22-0.38 only if the bond wire is not 25.4 um.
- Die: 17285 x 17279 px -> **5.0 x 5.0 mm** (4.5-5.5 mm over the likely range). Residual image rotation ~0.05 deg.
- Optical resolution: 10-90% edge rise 5 px (~1.45 um). Features under ~6 px (~1.7 um) cannot be measured; widths under ~15 px (~4 um) carry +-3 px blur bias.

## Method
Measure in full-res display px (half-depth crossings on band-averaged profiles, 2D autocorrelation for periodic fill, least-squares circle fits for bends, cross-check by eye on gridded crops). Each line gets an assumed physical value with its basis; the implied um/px intervals are intersected. Only lines with a physical standard behind them (bond wire, ball, wirebond pad rules, diffraction limit) set the value; photonic dimensions are consistency checks, because the platform (InP vs Si vs SiN passive) is not fixed by the image.

## Evidence lines

| Line | px [measured] | Physical [assumed], basis | Implied um/px |
|---|---|---|---|
| Au bond wire diameter | 83-93 (RF wire 82-84; 18 relay wires median 93) | 25.4 um (1 mil), most common Au ball-bond wire for RF/opto chip-on-board | 0.273-0.306 (0.289) |
| Ball-bond diameter | 170-200 | 50-64 um = 2-2.5x a 25 um wire | 0.25-0.38 (0.31) |
| RF round pad opening | 195 | 50-80 um fine-pitch RF pad | 0.26-0.41 (0.31) |
| RF round pad pitch | 255 +-6 | 70-100 um | 0.275-0.39 (0.30) |
| Relay array pad (12-pad column) | 572 x 207, pitch 285.5 +-0.3 | short side 50-80 um, pitch 75-100 um | 0.24-0.39 / 0.26-0.35 |
| Edge spread (bound) | 10-90% rise 5 px | >= 1.16-1.37 um, diffraction-limited 10x NA 0.30-0.25 at 0.55 um | >= 0.23 |
| Side DC pads | 212 wide, pitch 322 | 60-100 um, pitch 90-150 um | >= 0.28 (weak) |
| Probe ladder | 498 x 163, pitch 338; 2 scrubs ~340 apart | probe pitch 100-150 um | >= 0.29 (weak) |
| Die size | 17282 | 4-8 mm coherent PIC die | 0.23-0.46 (weak) |
| RX hybrid main MMI width | 87 | 15-30 um hybrid MMI | 0.17-0.35 (weak) |
| WG dark band | 75 | 10-30 um core + trenches | 0.13-0.40 (weak) |
| Min bend radius | 381 | 50-200 um (InP deep ridge / SiN / Si rib) | 0.13-0.53 (weak) |
| Fill pitch | 45.1 | 5-20 um | 0.11-0.44 (weak) |
| Round-number grid (speculative) | port pitch 1503.3 +-1.4, relay pitch 285.5 | port 420 um, relay 80 um (10 um multiples; ratio 5.25 vs 5.266 measured) | 0.280 |

Combination: wire line (0.273-0.306) intersected with the pad-rule lower bounds (0.26-0.28) and the edge-spread bound (>= 0.23); ball and pad centrals sit at 0.29-0.31, the wire central at 0.289. Central 0.29 (2 significant figures). The round-number grid would give 0.280 (inside the range) but is not used. Its other solutions (0.21, 0.35, 0.42) fall outside the wire line.

## Consistency at 0.29 um/px
- Ball 49-58 um on a 57 um RF pad opening at 74 um pitch, 25 um wire: standard fine-pitch RF ball bonding.
- Relay pads 166 x 60 um at 83 um pitch (two bonds each): sensible.
- Probe pads 144 x 47 um at 98 um pitch, needle scrubs ~99 um apart: matches a 100 um probe pitch.
- Die 5.0 mm square: plausible for a dual-polarization TX + RX coherent PIC.
- Hybrid main MMI 25 x 431 um and second section 11.6 x 202 um, bend radii 110-141 um, WG band 22 um: all plausible for InP deep ridge, SiN or Si-rib passives. They are too wide or too long for 220 nm Si-wire design rules (6-12 um hybrid width, 5-10 um radii), but designers can choose large radii, so this does not exclude a platform.
- MMI self-imaging check (L vs W^2 n_eff / lambda) does not match a standard 4x4 or 2x4 hybrid length for any of the 3 platforms. The visible plateau is probably not the optical MMI width, or the design is non-standard. Inconclusive, so not used.

## Key global dimensions

| Feature | px [measured] | um [estimate] |
|---|---|---|
| RF round pad opening / pitch | 195 / 255 | 56.5 / 74 |
| RF end pad opening | 200 x 335 | 58 x 97 |
| Relay pad opening / pitch | 572 x 207 / 285.5 | 166 x 60 / 82.8 |
| Side DC pad opening / pitch | 212 x 255 (pad1 212 x 400) / 322 | 61 x 74 (61 x 116) / 93 |
| Probe pad opening / pitch | 498 x 163 / 338 | 144 x 47 / 98 |
| Ball bond / wire | 170-200 / 83-93 | 49-58 / 24-27 |
| Facet port pitch (8 ports, 1 empty slot) | 1503.3 | 436 |
| WG dark band / outer fringe envelope | 75 / 116 | 21.8 / 33.6 |
| WG pitch in U bundle | 54 | 15.7 |
| RX hybrid main W x L | 87 x 1485 | 25 x 431 |
| RX hybrid second section W x L | 40 x 695 | 11.6 x 202 |
| Hybrid port finger pitch | 15.8 | 4.6 |
| TX 1x2 trench envelope max / input | 120 / 60 | 35 / 17 (body edges unresolved) |
| Bend radius min / RX U-turn | 381 / 487 | 110 / 141 |
| Contact array pitch / window | 67 / 40 (inner 20) | 19.4 / 11.6 (5.8) |
| Fill square / pitch | ~20 / 45.1 | 5.8 / 13.1 |
| Fiducial disk / corner disk diameter | 380 / 156 | 110 / 45 |
| Die | 17285 x 17279 | 5013 x 5011 |

## Notes for other agents
- Measurements below ~6 px use gdsfactory defaults [assumed]: single-mode WG width, rib slab, MMI access-taper tips, gaps under 2 um, vias, heater lines under 4 um, curled-terminator radius.
- The TX 1x2 MMI region (TX1 x 3150-3750, y 3700-4350) is defocused and lies in wire shadows. MMI body edges cannot be measured there; use the RX hybrids for MMI proportions.
- Bend centers: TE1 U bundle innermost arc center (1962, 2802) px, R 381; RX TE1 U-turn center (12127, 6687), R 487.
- Facet port x at y 18600: 2522, 4026, 5529, 7032, 10040, 11544, 13045, 14550 px (tilted toward the facet; at y 18850: 2493, 3998, 5501, 7007, 10048, 11545, 13024, 14523).

## Progress
- 2026-12-05: measured pads, balls, wires, edge spread, fill, contacts, WG bands, hybrid, bends, ports, die edges; wrote `config/scale.yaml` (verified `geom.um_per_px()` returns 0.29) and this report.
