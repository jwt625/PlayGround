# DevLog-005: Review of eight experiments

| | |
|---|---|
| Started | 2026-12-24 22:47 PST |
| Written | 2026-12-24 22:57 PST |
| Reviewer | independent agent, built none of these |
| Tests after the changes | all eight files pass, 58 tests |

Method: own calculation of the main equations; json against dossier; steps carried out by script through the page's own sliders and buttons at 1280 wide, with readings taken from the picture where the visitor has to judge by eye; full screenshots at 1280 and 390 wide. No sideways overflow at 390 wide and no console errors in any of the eight. The published value was behind the "Show it now" button on loading in all eight. No finger or mouse drag was tested.

## Summary
| Experiment | Value from the page | Published | Verdict |
|---|---|---|---|
| fresnel-arago-spot-1819 | ring 640 nm; opening 636 nm | 638 nm | list |
| bradley-1728 | 494 +/- 6 s | 493 +/- 10 s | list |
| foucault-1862 | 299 100 +/- 430 km/s | 298 000 +/- 500 km/s | list |
| aspect-1982 | 2.720 +/- 0.025; carried direction 1.996 +/- 0.026 | 2.697 +/- 0.015 | list |
| eddington-eclipse-1919 | 1.44 +/- 0.10 arcsec in one run | 1.98 arcsec | list |
| michelson-betelgeuse-1920 | 0.0471 +/- 0.0023 arcsec | 0.047 arcsec, about 10 percent | list |
| michelson-morley-1887 | fit -0.026 +/- 0.013 fringe; 0.050 allowed | less than 0.02 fringe | list |
| kirchhoff-bunsen-1860 | 454.8 +/- 0.5 nm | two blue lines, no wavelength; modern 455.53 nm | list |

## fresnel-arago-spot-1819
| Finding | Changed | Open |
|---|---|---|
| Brightness behind disc and opening agrees with a separate radial integral to 0.0001 at eight points | | |
| The wire stayed at the ring when the opening was chosen, so the brightness reading was off centre; following it gave 554 nm | Wire returns to the middle when the object in the beam is changed | |
| Centre looks black from 0.98 to 1.00 m, so the opening alone gives 630 to 638 nm | | Honest limit of the method, no change needed |
| The ring rule reads 1.3 percent low at 1 m and 3.3 percent low at 2 m; the page says about 1 and 3 | | |

## bradley-1728
| Finding | Changed | Open |
|---|---|---|
| Parallax curve had the wrong sign: this star would stand farthest south in December and north in June. Bradley says the December motion was contrary to parallax | Sign, tip and test corrected | |
| Aberration: size, season, east and west, and lean of the telescope are right | | |
| Caption said left and right, wrong on a phone | Reworded | |
| 8 min 13 s, 5 to 10 s, 10 210 and half an arcsecond checked in the letter | | |

## foucault-1862
| Finding | Changed | Open |
|---|---|---|
| Shift of 0.7 mm needs 1.0310 m for light in air; formula, teeth and light path are right | | |
| Caption said left and right, wrong on a phone | Reworded | |
| Result is tied to the first wire setting; one micrometre is 430 km/s, included in the error | | The scan of the 1878 book was not opened in this review |

## aspect-1982
| Finding | Changed | Open |
|---|---|---|
| The carried-direction model gives exactly 2, so about half of all runs land above 2 by chance, while the step said to try to pass 2 | Step 4 now says so | The model has perfect cubes; with the real ones it would give about 1.91 |
| "Experiments since 2015" had no source | Hensen and others, Nature 526, 682 (2015) added; abstract checked | |
| 2.697 +/- 0.015 checked in the paper | | |

## eddington-eclipse-1919
| Finding | Changed | Open |
|---|---|---|
| The visible story gave 0.93, 1.90 and 1.55 before the measurement | Numbers moved to the note of the published value | |
| Printed displacements reproduced within 0.01 arcsec. 400 simulated sets of 7 plates: mean 1.749, scatter 0.126, stated error 0.121 | | The 1.44 run is 2.5 standard deviations low; the simulated average shows no bias |
| Noting a result with the scale at zero replaces "You" with that value and keeps the error of the full fit | | Step 4 does not ask to note it |
| 1.98, 1.61, 0.93, 1.90 and 1.55 checked in Crispino and Kennefick | | The 1920 paper itself was not opened, only its record |

## michelson-betelgeuse-1920
| Finding | Changed | Open |
|---|---|---|
| The star is given the published diameter, so agreement is built in. The page says so | | Owner may prefer another choice |
| "First star other than the Sun to be measured in this way" reads as if the Sun had been | Reworded | |
| Diameter of 2011 was quoted second hand | Ohnaka and others added; abstract gives 42.05 +/- 0.05 mas | The 1921 paper was not opened |
| Contrast 0.376, 0.175, 0.001 at 81, 100, 121 inches; mirrors send the light the right way | | |

## michelson-morley-1887
| Finding | Changed | Open |
|---|---|---|
| Arrow of the Earth's motion lay at 45 degrees to both arms at the first mark, where the shift would be zero, but the expected curve has its maximum there | Arrow turned to lie along one arm; index picture made again | |
| The fit looks only for a wind along that arrow | Said under what is left out | A wind at 45 degrees to it would be missed |
| Expected shift 0.395 fringe. Twentieth part, fortieth part, one sixth, one fourth checked on p. 341 | | |
| Six turns usually allow 0.03 to 0.04 fringe (0.050 in the run here), weaker than the published limit; the page did not say why | Reason added under what is left out: six turns against their thirty-six | No place is given |
| Places of the lamp and the telescope are assumed, and the page did not say so | Added under what is left out | |

## kirchhoff-bunsen-1860
| Finding | Changed | Open |
|---|---|---|
| Switching on the faintest lamp made the sodium line about eight times weaker at once | Flame now fades smoothly as the lamp grows; dark above about 12 percent, as before; assumption stated | |
| "From above" did not hold for the flame | Caption corrected | |
| Order of colours, bending and scale are right; the new pair is clear of strontium at the medium slit | | Translation of 1860 not opened in this review |

## Shared files, not edited
- web/js/experiment.js shows "What happened" before the measurement. In several experiments it tells the outcome: here Aspect (46 standard deviations beyond 2), Betelgeuse (121 inches), Michelson and Morley, Bradley and Arago. Suggestion: show it together with the published value.
- web/x/index.json has to be built again, because notes in the json files changed.
