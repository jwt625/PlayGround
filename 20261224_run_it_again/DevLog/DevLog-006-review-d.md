# DevLog-006: Review D

| | |
|---|---|
| Date | 2026-12-24, to 23:03 PST |
| Reviewer | an agent that built none of these |
| Scope | newton-prism-1672, gabor-hologram-1948, fraunhofer-1814, millikan-photoelectric-1916, compton-1923, malus-1809, zeeman-1896, abbe-1873 |
| Method | Equations derived again and values computed; key claims compared with the source; each measurement done in the page at 1280 wide by a script that sets the real sliders and buttons; full-page screenshots at 1280 (during and after) and 390 (on load only) |
| Tests | all eight files pass after the changes (67 tests, one of them new) |

One sign error in the physics (newton-prism) and one fault that spoiled readings (millikan), both fixed. No page is wider than the screen and there were no console errors.

| Experiment | My result in the page | Published | Modern | Verdict |
|---|---|---|---|---|
| newton-prism-1672 | 0.018 | 0.02 | none | list |
| gabor-hologram-1948 | 6.83 +/- 0.024 mm | no number, an image | 6.8 (where the speck was put) | list |
| fraunhofer-1814 | 0.0 seconds of arc | the same place | 0 | list |
| millikan-photoelectric-1916 | 6.625 +/- 0.032 | 6.57 +/- 0.033 | 6.626 | list |
| compton-1923 | 0.0244 +/- 0.0005 angstrom | 0.022 | 0.02426 | list |
| malus-1809 | 1.97 +/- 0.010 | 2 | 2 | list |
| zeeman-1896 | 1.50 +/- 0.06 x 10^7 emu/g | of the order of 10^7 | 1.7588 | list |
| abbe-1873 | 0.51 wavelengths | half a wavelength | 0.5 | list |

What these numbers show: for gabor, fraunhofer, millikan, compton and malus the script set the marks at places computed from the model (millikan and malus with a small scatter added). They show that the page works, not how well an eye does. For zeeman and abbe the script took the edges and the contrast from the drawn picture.

## newton-prism-1672
| Finding | Action |
|---|---|
| Sign error: a ray tilted towards the bent side meets the first prism at a smaller angle, the code made it larger. The image of the Sun came out 1.07 to 1.38 times as wide as high; it should be 0.93 to 0.62 | Fixed, with a test against the formula for a prism |
| The first prism in the drawing turned the opposite way to the calculation | Fixed |
| A source line gave the ratios that contain the answer | Reworded |
| 22 feet, 13 1/4 inches, 1/4 inch hole, 63 degrees 12 minutes, two boards, 12 feet, first prism turned by hand, 20 to 31 | Agree with the letter |

## gabor-hologram-1948
| Finding | Action |
|---|---|
| Ring rule, focus behind and in front, and the scaling to 10 and 90 mm | Correct |
| 1947, Rugby, Ivor Williams, 3 micrometre pinhole, 0.1 mm coherence, few minutes | Agree with the Nobel lecture |
| The faint rings of the lettering cross those of the speck; rings 2 to 5 are the clear ones | Open, acceptable |

## fraunhofer-1814
| Finding | Action |
|---|---|
| The story said the lamp line falls on D, which is the result | Reworded |
| Deflections, index values, the D pair 18 seconds of arc apart, sense of the prism | Correct |
| "Almost countless", lamp line made of two fine lines, 24 feet | Agree with the translation |

## millikan-photoelectric-1916
| Finding | Action |
|---|---|
| Voltage and lamp line were read at the end of the 30 s. Moving the voltage or choosing another line meanwhile stored the reading in the wrong place; this happened in my first run | Fixed: they are taken when the reading starts |
| The slider for the foot of the curve ended 0.15 V above the last reading. On an old surface that can be too short | Now 0.25 V |
| 400 simulated visits with a least-squares fit, never shaving again: 6.566, scatter 0.016. The low value comes from the ageing surface, as the page says | Correct, not pushed towards 6.57 on purpose, but the page's error does not cover this shift |
| Year 1905 for Einstein's equation | Confirmed: Millikan's text and the entry of the 1905 paper in Annalen der Physik |
| Link to the SI brochure | Opens the brochure page |
| 6.57, 0.5 per cent, "machine shop in vacuo", "bold, not to say ... reckless" | Agree with the paper |
| The paper of Herrmann and others (2009) is not cited on this page but on michelson-morley-1887 | Title, volume 80, 105011 and year confirmed; nothing to change |

## compton-1923
| Finding | Action |
|---|---|
| Did the arm or the tube move? The May paper gives no apparatus. Figure 1 and pages 410 and 411 of the November paper show the slits and crystal in one line through the wall of a lead box, with the graphite 2 cm from the target inside the box. A moved tube would fit that better than a turning arm, but these pages do not say how the angle was changed | Caption and first note now say the arm is our choice; dossier completed |
| Slit width was called unknown. The November paper gives 0.1 mm wide, 18 cm apart, 2 cm long | Note corrected; the model lets through about twice that range of angles |
| Shifts, crystal angles, chamber at twice the angle, line widths | Correct |
| 0.708, 0.730, 0.022 and 0.024 angstrom | Agree with the May paper |
| Pages 412 and 413 of the November paper | Not seen |

## malus-1809
| Finding | Action |
|---|---|
| Reflection formula, 56.3 degrees, geometry of both plates and of the strokes for the vibration | Correct |
| 54 degrees 35 minutes and the square of the cosine | Agree with the 1810 text |
| Near a turn of 80 to 90 degrees the word "Eye" lies over the plate | Open, minor |
| The first notice of 1809 was not found | Said on the page |

## zeeman-1896
| Finding | Action |
|---|---|
| The story gave the sign of the charge | Moved to the note of the published value |
| emu was not explained | Explained in a note |
| Splitting pattern, sense of the circular light for a negative charge, places on the circle | Correct |
| The result comes out about 15 per cent low because the outer parts of the lines are weak. The stated error covers only the scatter of the readings | Page says that the simple formula and the judging of the edge limit the result; open, acceptable |
| 1 in 40, first approximation, footnote on the sign | Agree with the Leiden text |

## abbe-1873
| Finding | Action |
|---|---|
| The column "In wavelengths" gave 1.00 for lines of 2.74 micrometres, which are 5 wavelengths apart. The value is converted to the widest possible lens; only a hint said so | Column renamed "Widest lens, wavelengths", step 4 says what it is |
| The best possible reading, 0.51, was given away under the instrument | Moved to a hidden note |
| Limits for straight and tilted light, effect of the diaphragms | Correct |
| Whole and half wavelength of blue light, doubled lines beside a grating of half the spacing | Agree with the 1904 reprint |

## Shared files
| Finding | Action |
|---|---|
| The thumbnail of newton-prism was made before the prism drawing changed | Make it again |
| The list of experiments in web/x/index.json is a copy of the texts | Build it again |

## Not checked
- Measuring on a phone; at 390 only the page as loaded was looked at.
- Porter 1906, Brewster 1815 and Gabor's note in Nature 1948.
- The last wording change on the slits of the compton page was not looked at in a browser.
