# DevLog-008: Comparison with published plate stacks

| | |
|---|---|
| Date | 2026-12-24 |
| Status | done, 22:20. Simulation only on this project's side |
| Code | `scripts/compare_feng.py`, `compare_fan.py`, `compare_core.py`, `compare_load.py`; all runs in `compare_all.sh` |
| Data | `outputs/compare/*.jsonl`, `published.json`, `load.png` |

## Result
- **Not better.** Against load, the published simulations and this project's capacity study lie on nearly the same curve (`load.png`). Feng et al. are slightly above it where the picture sizes can be compared.
- **Feng et al. have measured 144 pictures. This project has measured nothing.** That is the largest difference.
- **What this project adds:** open code, and scores on a finer plate grid than the one-sample grid Feng et al. state for their holograms. In our rebuilds a one-sample design lost 0.4 to 1.3 dB (Feng geometry) or fell from correlation 0.99 to 0.76 (Fan geometry, with two assumed settings) when real square pixels were simulated.
- **This project's designer can be improved.** The papers' loss beat `core.design` in both tests, and a wide gap between the plates beat a narrow one at equal light (below).

## Published settings
Sources: Fan = Nat. Commun. 15, 9416, open XML and supplement. Feng = Nat. Commun. 17, 1605, open XML, supplement and Supplementary Data 1. Ma = arXiv 2511.12440 full text. "Curve" = read by eye from the printed plot, about 0.2 dB or 0.005.

| | Fan et al. 2024 | Feng et al. 2026 | Ma et al. 2026 (preprint) |
|---|---|---|---|
| Layers, pixels | 2 discs, radius 256 (Numerical simulations) | 3 squares, 400 x 400 (Results) | 2 discs, 500 x 500 (section 3.2) |
| Pitch | 1.25 um (Design of PB metasurfaces). The star in Fig. S1b sits near 0.85 um | 9 um (Results) | 0.4 um |
| Wavelength | N/A for the two-layer results (390, 532, 650 nm for the three-colour design, Fig. S5) | 532 nm (Methods) | 635 nm (single-colour video) |
| Layer spacing | 1000 um | 13/13, 14/14, 15/15 cm (Data 1) | 230 um |
| Last layer to picture | N/A | 34, 32, 30 cm (Data 1) | 230 um |
| Picture | 200 x 200 samples | 200 x 200 px, 1.8 mm | 500 x 500 px |
| Resolvable spots across the picture (computed here) | 301 if 532 nm and 1000 um; otherwise N/A | 36 to 41 | 274 |
| Pictures | 36 and 40 frames (Fig. 3d); 1 to 100 (Fig. 3c) | 144 measured; 36 to 576 simulated (Fig. 5b) | 24 angles x 2 polarizations; 288 with colour |
| Picture type | film frames; two-digit handwriting (Fig. S1c) | two capital letters | film frames |
| Metric | Pearson correlation of outputs and labels (Eq. 11) | PSNR after dividing each picture by its own maximum, on intensity (Eqs. 7, 10); Pearson (Eq. 9) | PSNR, SSIM; definitions in a supplement not read |
| Plate grid in simulation | N/A. Bilinear interpolation of the turned layer | One sample per pixel, zero-padded 4 times, for holograms; two per pixel for foci and vortex beams (Methods) | N/A |
| Simulated quality | 0.856 at 30 pictures (Fig. S1c); 0.80 at 100 (curve, Fig. 3c); SSIM 0.8 for "over hundreds" (abstract) | 144: 23.2 dB, 0.99. 576: 16.5 dB, 0.892 (text) | 23.4 and 26.5 dB, SSIM 0.71 and 0.73; 288: 24.8 dB, 0.72 |
| Measured quality | shown, no number found in the text | 18.6 dB, 0.91 (text) | none found |
| Light in the picture | N/A | about 4.5 percent (Supp. Note 2: 4.33) | 1.93 percent (288 pictures) |

Fan et al., PSNR for pictures: N/A. The 12.3 dB they print is for 70 vortex modes in three layers (Fig. S9).

## Load
Load = pictures x picture spots / plate pixels. A spot is wavelength x distance / plate width, the unit this project uses. Counting picture pixels instead gives very different numbers, because Feng's 200 px picture holds only 36 to 41 spots across.

| Point | Load, spots | Load, picture pixels | Quality |
|---|---|---|---|
| Feng, 144 pictures | 0.44 | 12 | 23.2 dB, 0.99 |
| Feng, 576 pictures | 2.2 | 48 | 16.5 dB, 0.892 |
| Fan, 30 pictures | 6.6 (two assumptions) | 2.9 | 0.856 |
| Fan, 36 and 40 frames | 7.9, 8.8 (two assumptions) | 3.5, 3.9 | about 0.855 (curve) |
| Fan, 100 pictures | 22 (two assumptions) | 9.7 | 0.80 (curve) |
| Ma, 48 single-colour pictures | 9.2 | 31 | 23.4 and 26.5 dB |
| This project, letters, 3 plates of 128 px, 8 pictures | 0.48 | | 21.1 dB, 0.972 |
| This project, letters, 3 plates of 256 px, 128 pictures | 1.9 | | 15.4 dB, 0.891 |
| This project, letters, 2 plates of 256 px, 128 pictures | 2.9 | | 14.8 dB, 0.873 |
| This project, clock, 720 pictures | 2.0 | | 23.5 dB, 0.985 |

- The clock beats the letter curve because its pictures share most of their content. It is not evidence of a better method. Ma et al. have three shape parameters per element and film frames, so their load is not comparable either.
- Correlation has a high floor: one still average picture scores 0.70 on our letters and 0.68 on our 30 numbers. Those of the published picture sets are unknown.
- Fan's points sit on the curve with load counted in picture pixels. With spots (and the two assumptions) they would lie far to the right of it.
- Feng's "44 more pictures per 100 px of width" at 23 dB (Fig. 5e, curve): distances grow with the width, so the spots per picture stay fixed. Load at 23 dB then falls from 1.2 to 0.44 between 200 and 600 px. If the picture grows instead (Fig. 5c), load rises slightly, 0.62 to 0.82. So in their data larger plates pay off more in picture size than in picture count. The cause is not established here. The spacings behind each point are not printed; all six were assumed.

## Rebuilding Feng et al.
Their geometry, all 144 (or 576) plate states, one sample per pixel, their loss, 4.5 percent light. Ours: the letter shapes and fewer passes over the pictures (42 to 167, against 1500). 48 pictures scored. PSNR is their definition.

| Design | Pictures | Their grid (1 sample per pixel) | 4 samples per pixel | Published |
|---|---|---|---|---|
| 400 px, one-sample design | 144 | 21.8 dB, 0.973 | 20.5 dB, 0.963 | 23.2 dB, 0.99 |
| 200 px, same load, one-sample design | 144 | 20.3 dB, 0.957 | 19.8 dB, 0.945 | |
| 200 px, same plates refined at 2 samples per pixel | 144 | 19.7 dB, 0.954 | 19.9 dB, 0.949 | |
| 200 px, same load, one-sample design | 576 | 17.1 dB, 0.875 | 16.7 dB, 0.851 | 16.5 dB, 0.892 |

- The published values are reproduced to within 1.4 dB with about a tenth of the passes. Nothing here casts doubt on them.
- **Picture grid:** adequate. Four times denser sampling gave the same picture to 0.4 percent.
- **Plate grid:** costs 1.3 dB at 400 px and 0.4 to 0.5 dB at 200 px in our rebuild. Their measurement is 4 to 5 dB below their simulation. How much of that is the plate grid cannot be determined from the paper.
- **Metric:** dividing each picture by its own maximum reads 0.2 to 1.7 dB lower than fitting one brightness per picture. This project's PSNR uses one brightness for all pictures, 0.8 dB above theirs on the 400 px plates.
- 16 levels cost at most 0.15 dB.

## Rebuilding Fan et al.
Half size (256 px, 100 px pictures, gap and distance halved), so the load is theirs. Assumed because the texts read do not say: 532 nm, picture plane as far away as the gap, one sample per pixel, picture samples at the plate pitch. Digits in a handwriting font.

| Design | Pictures | One sample per pixel | Same plates and model, picture 4x denser | 4 samples per plate pixel | same, averaged over a picture pixel | Published |
|---|---|---|---|---|---|---|
| One-sample design | 30 | 0.991 | 0.808 | 0.756 | 0.875 | 0.856 |
| One-sample design | 100 | 0.926 | 0.744 | 0.687 | 0.802 | 0.80 |
| Designed at 2 samples per pixel | 30 | 0.903 | 0.903 | 0.963 | 0.972 | |
| Designed at 2 samples per pixel | 100 | 0.825 | 0.830 | 0.889 | 0.901 | |

- Under these assumptions the picture grid is too coarse: speckle hides between the samples. This is most of the drop, 0.991 to 0.808.
- Our one-sample score is well above the published one, so our assumed model is probably not theirs. **Whether their 0.856 would change on a finer grid cannot be determined.** The agreement of 0.875 with 0.856 may be chance.
- The remedy is cheap: designing at two samples per pixel gives 0.96 on the fine grid.

## This project's designer at the same loads
256 px discs, scored at 4 samples per plate pixel. PSNR with each picture divided by its own maximum.

| Pictures | Design | Light | 2 samples per spot | 5 samples per spot |
|---|---|---|---|---|
| 144 letter pairs, 3 plates, load 0.45 | `core.design` | 3.2 % | 19.3 dB, 0.958 | 17.5 dB, 0.931 |
| | `core.design`, 5 samples per spot, more steps | 2.9 % | 18.9 dB, 0.958 | 17.2 dB, 0.934 |
| | papers' loss | 0.9 % | 21.8 dB, 0.977 | 19.0 dB, 0.951 |
| | Feng geometry, 200 px, from above | 4.4 % | | 19.9 dB, 0.949 |
| 30 numbers, 2 plates, load 2.9 | `core.design` | 3.4 % | 16.7 dB, 0.861 | 16.3 dB, 0.850 |
| | papers' loss | 6.0 % | 18.2 dB, 0.902 | 17.6 dB, 0.892 |

- At Feng's load, on a comparable grid (about 5 samples per spot) and with less light, `core.design` is about 2.4 dB below the rebuilt Feng geometry.
- The papers' loss (relative intensity error, one free brightness per picture) wins on their metrics. For the numbers it also gives more light. For the letters it gives a third of the light, so that gain is partly bought with light. It does not hold the brightness equal between pictures, which a film needs.

**Gap between the plates.** Fan geometry, 30 numbers, designed at 2 and scored at 4 samples per pixel. Spread = width over which one pixel's light reaches the next plate.

| Spread | Light | Correlation | PSNR, own brightness |
|---|---|---|---|
| 1.7 px (this project's reels: also 1.7) | 9.3 % | 0.911 | 21.1 dB |
| 17 px | 8.9 % | 0.915 | 21.3 dB |
| 170 px | 9.6 % | 0.950 | 23.1 dB |
| 170 px | 4.7 % | 0.963 | 24.3 dB |

A wide gap gains 2 dB at equal light. For 4 um pixels, 170 px of spread means a gap of about 5 mm instead of 50 um. Its alignment tolerance was not tested. One picture set and one start only.

## Limits
- One random start per design, short optimizations, half-size plates for most rows. Differences below about 0.5 dB or 0.01 mean little.
- Letter and digit shapes differ from the published ones.
- The far-field designs and the finite-distance rebuilds differ by a lens, which a plate can absorb.

## Run notes
- nature.com returned no PDF to an automated request and was not asked again. Texts, figures and supplements came from arXiv, Europe PMC and the PMC open-data bucket.
- The brief asked for runs of about a minute. The 400 px design took 196 s and one 200 px design 152 s on the loaded GPU; two jobs overlapped for under a minute. After that everything ran from one queue.

Correction 22:43: with the picture averaged over a pixel the gain from the wider gap shrinks to 0.958 against 0.964 (single runs).
