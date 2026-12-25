# DevLog-007: Review E

| | |
|---|---|
| Date | 2026-12-24, 22:53 to 23:03 PST |
| Reviewer | an agent that built none of these |
| Scope | descartes-rainbow-1637, ptolemy-refraction, herschel-infrared-1800, hertz-1888, raman-1928, frequency-comb-1999, event-horizon-2019. strickland-mourou-1985 was withdrawn from this review because it was not finished |
| Method | Equations derived again and values computed; key claims compared with the source; each measurement done once in the page at 1280 wide by a script that sets the real sliders and buttons; full-page screenshots at 1280 (after the measurement) and 390 (on load only) |
| Tests | all seven files pass after the changes (51 tests) |

One serious fault: the frequency comb accepted wrong answers. It is fixed. No sign or unit error elsewhere, and no reading is pushed towards the known answer. No page is wider than the screen. No console errors on these pages.

| Experiment | My result in the page | Published | Modern | Verdict |
|---|---|---|---|---|
| descartes-rainbow-1637 | 42.2 +/- 0.06 degrees | 42 | 42.4 | list |
| ptolemy-refraction | 1.332 +/- 0.002 | 1.31 (fit to his table) | 1.333 | list |
| herschel-infrared-1800 | 0.19 +/- 0.04 inch | probably not less than half an inch | 0.22 (calculated for the assumed prism) | list |
| hertz-1888 | 8.30 +/- 0.18 m | 9.6 | 8.39 | list |
| raman-1928 | 992 +/- 2 per cm | no number in the source | 992 | list |
| frequency-comb-1999 | 966.462 +/- 0.040 MHz | 966.522 +/- 0.041 | 966.445 | list |
| event-horizon-2019 | 42.6 +/- 2.0 uas | 42 +/- 3 | none | list |
| strickland-mourou-1985 | not measured | - | - | not reviewed |

For all of these the script was given settings that I had computed or knew, apart from the crossings in hertz, which were taken from the plotted readings. Agreement shows that the page works, not how well an eye does.

## descartes-rainbow-1637
| Finding | Action |
|---|---|
| The modern value was 42.3 for an index of 1.331; that index gives 42.37 | Fixed: 42.4 |
| Turning points 41.51 and 51.91 for 250/187, 50.37 for the second bow in red | Computed by brute force, agree |
| 187 to 250, 41 degrees 30 minutes, Maurolycus | Agree with the French text |
| Light path: first bow in at the top and out below, second in below and out above | Correct |
| Leiden is where the book was printed; where he used the flask is not in the dossier | Open |
| The error is the scatter of a few settings only and can come out below the 0.2 degrees by which the brightest red lies inside the edge | Open |

## ptolemy-refraction
| Finding | Action |
|---|---|
| "Between 30 and 70 degrees" within a degree of the sine law: it holds from 10 to 70 | Fixed |
| "so something was measured" is an inference | Reworded |
| The story printed the first steps of his table, which the visitor is asked to discover | Numbers removed |
| Bronze disc: the translation read says copper | Fixed in story and label |
| Fit to his table 1.313; 2.4 degrees too high at 80 | Computed, agree |
| Disc, markers, rod, first rows of the water table | Agree with pp. 274-275 of the translation. The half degrees are damaged in the scanned text; the page says so |

## herschel-infrared-1800
| Finding | Action |
|---|---|
| The quoted words were changed to "0.5 inch" | Fixed: "half an inch", as printed |
| The story printed the rises in red, green and violet | Moved to the note of the published value |
| Peak of the calculated heat 0.215 inch for the half-inch ball; the parabola through quarter-inch steps gives 0.20 | Agree with the page |
| 9 degrees at a quarter inch, 8 3/4 at half an inch, conclusion | Agree with the paper |
| Prism: light turned towards the base, violet most | Correct |
| The Sun is drawn 12 degrees high, which is low for the hours he worked | Open, a drawing choice |

## hertz-1888
| Finding | Action |
|---|---|
| The waves are given the speed of light and his calculated period, so the speed in the table must come out right. The page did not say so | Said under what this version leaves out |
| Both sides equal exactly at each quarter wave, whatever the strength of the reflected wave | Derived again, correct |
| Stronger side near the wall is the side of the sheet; 1.72, 4.12 and 0.68 m; 4.8 m called the half wavelength; room and sheet | Agree with pp. 124-132 of the translation |
| Seventeen presses are needed to cross the room | Open, acceptable |

## raman-1928
| Finding | Action |
|---|---|
| After the main line was found, measuring a second line replaced the result (3062 in place of 992) | Fixed: the first line that agrees from both exciting lines stays the result until Clear |
| "Each strong line of the arc had the same set of companions" and "the bare arc was always photographed" are not in the source | Reworded |
| A prism cannot throw light to both sides as drawn | Said under what this version leaves out |
| "no number in the source read" is unclear to a visitor | Now "no number in the Nobel lecture" |
| Three arc lines are included but only two fall on the plate | Said |
| Telescope of 7 inches, complementary filters, cobalt glass, Krishnan and the violet side | Agree with the lecture |

The visitor compares only with a modern value. The papers of 1928 may print one: open.

## frequency-comb-1999
| Finding | Action |
|---|---|
| With pulse rates 0.1 or 0.2 MHz apart, as the steps allowed, up to six whole numbers passed the test that rows agree within 0.6 MHz. A wrong one is off by 76 MHz or more and was accepted as the result | Fixed: rows must agree within 0.3 MHz and the rates must span at least 0.6 MHz; the page says "pulse rates too close" otherwise. Step 3 changed. Test added |
| Checked in the page: 76.0, 76.1, 76.2 is now refused; with 75.6 and 76.5 added only one number of the 181 on the slider passes, the right one | Done |
| The change of pulse spacing is drawn far larger than it is | Said under what this version leaves out |
| Signs of the beats, fourth harmonic, gap 18.3888 million MHz | Derived again, correct |
| 670 231 933 044 (81) and 670 231 932 889.9 (4.8) kHz | Agree with the 2006 paper |

## event-horizon-2019
| Finding | Action |
|---|---|
| Visibility of the lopsided ring | Compared with a direct sum over the picture, agrees to 0.0001 |
| Rebuilt image: mean diameter of the ridge 41.5 without noise and 42.1 with it | Agrees with the source put in |
| Mass, distance in light years, four separate teams, baselines | Agree with Paper I |
| The source is given the published diameter, so the result must come out near 42 | Already said on the page |
| No change made to this experiment | |

## strickland-mourou-1985: notes from reading only
Nothing was changed or measured. For whoever finishes it:
- As the steps stood, the first shot is squeezed with the gratings far from the right distance. By the formulas the pulse is then about 43 ps long and the glass breaks near 2.2 mJ, much the same energy that is called safe in step 2. Finding the grating distance first, at low energy, would make the difference plain (it then breaks near 0.08 mJ).
- The remark on radar is marked as not checked in the dossier.
- The Nobel lecture confirms 1.4 km, 4 nm, 300 ps, 1.5 ps, 2 ps, 2 mJ, 1 GW and 10 Hz.
