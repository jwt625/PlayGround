# DevLog-004: Review B, eight experiments

| | |
|---|---|
| Written | 2026-12-24 22:57 PST |
| Reviewer | independent, built none of them |
| Status | done; all tests of the eight pass after the edits |

Walk-throughs were done in a headless browser with the real buttons and sliders at 1280 wide, with a script placing the lines from the pixels of the picture. No person tried them. Every page was looked at in full at 1280 and 390 wide.

## Shared parts, not edited
1. The section "What happened" is visible before the measurement, so any result told there is leaked. Suggestion: show `story` only once the result is open. In four of the eight the numbers or the outcome were moved out of the story as a stopgap.
2. The visitor's value and its error are rounded separately: 1.07 with error 0.015 was shown as "1.1 ± 0.015". Suggestion: round both to the same decimal place. Worked around in two files with `digits: 3`.
3. Values computed here from old tables are labelled with the original authors' names; only the "i" says they were computed. Suggestion: an optional label for the published row.
4. The scratch folder is shared between agents, and scripts with common names overwrote each other. Use a subfolder per agent.

## fizeau-1849
| Finding | Action |
|---|---|
| The third darkness is at 60.27 turns/s but the slider ended at 45, so step 4 could not be done | Slider now ends at 65 |
| The wheel was drawn face-on with the light running in its plane, across the teeth. Light cannot pass a gap that way | Wheel drawn at a slant, axle along the light; caption and index picture updated |
| The story gave 12.6 and 12.06 turns/s before the measurement | Moved to the notes behind the result |
| Checked: darkness at 12.05, 36.16, 60.27 turns/s; 70 948 leagues = 315 324 km/s | None needed |

Walk-through with the speed set near each darkness: 299 900 ± 2 400 km/s. A coarse search read too early gave 319 300 ± 9 700: the counter lags the star by about a second.
Open: the comparison with the original page in Comptes rendus was not repeated; the dossier was used. Verdict: **list**

## fizeau-water-1851
| Finding | Action |
|---|---|
| The share with dispersion computes to 0.455, the note said "about 0.45" | Now 0.46 |
| The story gave the size of the shift | Now "a fraction of their spacing" |
| At 390 wide the label "Mirror" ran into the lens | Lens moved |
| Checked: shift 0.2096 at 7.059 m/s, exact and first-order forms agree; 19 readings, mean 0.23016, 0.4597, 0.2022, axis factors confirmed in the translation | None needed |

Walk-through: 0.52, and 0.46 after setting the axis factor to 1.15. Open: the first value a visitor sees is the uncorrected one; step 4 explains it. Verdict: **list**

## rubens-planck-1900
| Finding | Action |
|---|---|
| "Three formulas were on the table, and only one survived" is wrong (the dossier names a further one that also fitted) and gives away the result | Reworded |
| The heat was drawn through the solid lower half of the diaphragm | Opening and shutter moved onto the path; index picture updated |
| Checked: joint fit of the 16 readings gives 13 060 ± 850, shown as 13 000 ± 800; table columns reproduced within 2 mm | None needed |

Walk-through, rock salt: 14 900 ± 280; misses 45.8 (Wien), 3.1 (Rayleigh), 0.3 mm (Planck). Open: the paper itself was not fetched again. With rock salt the Rayleigh and Planck curves nearly coincide; the table of misses separates them. Verdict: **list**

## sagnac-1913
| Finding | Action |
|---|---|
| Published slope 0.0329 does not follow from the four runs it cites; a line through zero gives 0.0337 | Corrected |
| "His beams crossed" is in neither note | Removed; now says he had four mirrors besides the splitter |
| "Changed sign with the direction" is not what the table says; the sign follows the tilt of the splitter | Corrected |
| Checked: 16 pi S / (wavelength x c) = 0.0333; mirror and splitter angles; dark centre at the camera port; four runs against the translation | None needed |

Walk-through, three speeds: 0.0315 ± 0.0005. Open: with only three readings the scatter can understate the error, as here. Verdict: **list**

## ives-stilwell-1938
| Finding | Action |
|---|---|
| Error 0.01; the stated fit gives 0.013 | Corrected |
| "Eight plates": the table has eight pairs of lines on seven plates (172 occurs twice) | Corrected |
| Result shown as 1.1 | Three digits |
| Checked: speeds, both line positions, parabola; table against the arXiv reprint | None needed |

Walk-through, four exposures: 0.986 ± 0.013. Half a pixel of misplacement gives 1.07, so by hand 10 percent is realistic, and worse at 390 wide. Open: original paper not read, as the page says. Verdict: **list**

## franken-1961
| Finding | Action |
|---|---|
| No error found. Checked: quartz index 1.5408 and 1.5661, coherence length 6.85 µm, order of colours on the plate, prism deviates the ultraviolet more; the removed spot against Wikipedia | None |

Walk-through: 347.1 ± 0.1 nm, power 1.95; glass gives no mark. Open: letter read only in excerpts, as the page says. Verdict: **list**

## ligo-2015
| Finding | Action |
|---|---|
| "Remove instrument lines" left the suspension-wire lines at 499 to 517 Hz in, although the tip names them. With the upper cut-off at 300 Hz they made false zero crossings and masses of 12 to 21 or none | One more notch; 300 Hz now gives 42, as 250 Hz does |
| The story gave the delay the visitor has to find | Moved to the note |
| The error is only the scatter; the formula's own error is larger | Said so under "What this version leaves out" |
| Checked: 77 Hz/s at 35 Hz, 30.6 from 36 and 29 with redshift 0.09, 09:50:37 UTC for the first sample; abstract; about 37 in the second paper | None needed |

Walk-through: delay 7.4 ms (published 6.9 +0.5/-0.4), chirp mass 42.4 ± 3.5 up to 8.42 s, 40.1 ± 2.4 with every mark the button offers. This is above both 30 and 37; it comes from the real data and the simple formula and was not adjusted. Open: "Mark the next one" goes on to 8.43 s, past the 8.42 s of step 3. Verdict: **list**

## taylor-feeble-light-1909
| Finding | Action |
|---|---|
| The story told the result before the measurement | Sentence removed; it stands in the published row |
| Result shown with too few digits | Three digits |
| Checked: five plates, 2000 hours, the mile, both energy figures and the quotation on the page images; one glass passes 1/29.1; 0.00057 quanta in the beam | None needed |

Walk-through, two plates of each kind: 1.03 ± 0.05. Open: the model holds no mechanism that could blur the fringes, so the ratio is 1 by construction apart from grain noise. Verdict: **list**
