# DevLog-008: Review F

| | |
|---|---|
| Date | 2026-12-24, 22:57 to 23:12 PST |
| Reviewer | an agent that built none of these |
| Scope | bragg-1913, zernike-phase-contrast-1934, ashkin-tweezers-1986, cherenkov-1934, hau-slow-light-1999, fabry-perot-1899, attosecond-2001 |
| Method | Main relations derived again; facts compared with the dossiers; each measurement done in the page at 1280 x 900 by a script that sets the real sliders and buttons and finds peaks, edges and patches from the drawn pictures; full-page screenshots at 390 x 844 |
| Tests | all seven files pass after the changes (53 tests) |

No sign or unit error in the physics. No page is wider than the screen; no console errors.

| Experiment | My result in the page | Published | Modern | Verdict |
|---|---|---|---|---|
| bragg-1913 | 0.5858 +/- 0.0009 angstrom | 0.576 | 0.5869 | list |
| zernike-phase-contrast-1934 | 1.96 +/- 0.07 times | 2 | 2 (rule) | list |
| ashkin-tweezers-1986 | 27 +/- 2 nm | 25 | depends on power | list |
| cherenkov-1934 | 0.846 +/- 0.004 c | 0.847 (not measured, see below) | none | list |
| hau-slow-light-1999 | 16.9 +/- 0.3 m/s | 17 | none | list |
| fabry-perot-1899 | 990 +/- 1 fringes | 1000 | 987 | list |
| attosecond-2001 | 232 as (one reading) | 250 | 241 (five equal waves) | list |

How far the answer is built in:
- Free of it: fabry-perot (today's wavelengths), bragg (modern line energies, the Braggs' spacing), zernike (image computed from the delay).
- Built in, and the page says so: cherenkov (electron speed), hau (density at 50 nK set by the 17 m/s), attosecond (assumed phases and strengths). In ashkin the assumed power and focus decide the size.

## bragg-1913
| Finding | Action |
|---|---|
| Bragg law, corner spacing 2/sqrt 3, weak odd orders, left and right averaging | Derived again, correct |
| 5.9, 11.85, 18.15 degrees, 0.576, 2.81, order strengths, density | Agree with the dossier |
| The 1913 paper was listed as "only the record was seen"; the dossier says it was read | Fixed |
| Measured with 2.81, the result is 0.35 percent below the modern value because the crystal has 2.82 | Said on the page |
| The error is the scatter of the orders and leaves out that spacing difference | Open, acceptable |

## zernike-phase-contrast-1934
| Finding | Action |
|---|---|
| Sign of the shift, groove runs ahead, thicker is darker, factor 1/sqrt(pass) | Derived again, correct |
| A paraphrase from the dossier stood in quotation marks as Zernike's words | Fixed: marks removed, called a stated rule |
| The ring started outside the picture | Fixed |
| The arrow of the sum ran into the label and was cut off | Fixed: arrows drawn smaller |
| The lecture could not be opened here (access refused); history checked against the dossier only | Open |

## ashkin-tweezers-1986
| Finding | Action |
|---|---|
| Well depth, push, stiffness, drag, rest point beyond the focus, loss at small aperture | Derived again, correct |
| 27 nm held for 10 s, 25 nm lost after 1.7 s, 23 nm after 0.6 s | As the thermal model predicts |
| Agreement with 25 nm is no test, since power, aperture and waist are assumed | Said on the page |
| The limit of 10 s for "held" is a choice of this page | Open, said in the steps and notebook |

## cherenkov-1934
| Finding | Action |
|---|---|
| 0.847 is not a measurement. It is the effective speed used in the 1958 Nobel lecture for electrons from radium; the angles were measured | Said in the note |
| 0.847 is also the speed built into the model | Said under what is left out |
| The visitor measures angles, which came after 1934. A secondary source, opened, says observed in 1936, published 1937, 72 hours of exposure | Year shown as "1934 to 1937", story and source added |
| The published radium angles, put through the page's own fit, give 0.844 +/- 0.002 | Consistent with 0.847 |
| Label of the source ran into the mirror | Fixed |
| The 1937 paper itself was not opened | Open, said on the page |

A first run gave 0.867, because my script took one of the page's marker lines for light. Not a fault of the page.

## hau-slow-light-1999
| Finding | Action |
|---|---|
| Speed law, broadening in the narrow window, dephasing, 749 m, 1.76e7 | Derived again, correct |
| The speed of light in empty space stood as the accepted value | Removed; there is no accepted value |
| The model is set by the 32.5 and 17 m/s of the paper | Consequence now said in the note: agreement is no test |
| Changing the coupling beam during a pulse changed the picture of a pulse already on its way | Fixed |
| Phone: legend sits above the curves, in the plot's margin | Not confused with the pulse, no change |

## fabry-perot-1899
| Finding | Action |
|---|---|
| Transmission, blur by a wedge, coincidences every 0.2908 mm, 987 fringes | Derived again, correct |
| Seven sliders: the steps did not say which screw goes with which movement of the eye, or that the water bag is not needed | Steps 2 and 3 reworded |
| The stand of the flame ran through its label; the caption said left and right on a phone, where the parts are stacked | Fixed |
| The error is the scatter about the line. My 990 +/- 1 is 3 errors from 987: a steady bias in judging the coincidence is not included | Open |

## attosecond-2001
| Finding | Action |
|---|---|
| Energies, beat of 1.334 fs, chain of phases, unknown zero of the delay only shifts the bursts | Derived again, correct |
| True width for the assumed phases is 247.5 as; with all phases equal 246.5. The width hardly depends on careful fitting, only on the fit not being wild | Open: assumed phases are said on the page |
| Full first names of two authors were not in a source | Fixed: initials, as in the institute's record |
| Read by my script at slightly above and below half height: 262 and 232 | Error of the script's edge reading, not of the page |

## Not checked
- Index pictures were not made again. The one of cherenkov-1934 may show the old label.
- The index must be built again: year text, removed modern value and changed notes.
- The 390 wide pages were looked at, not worked through.
