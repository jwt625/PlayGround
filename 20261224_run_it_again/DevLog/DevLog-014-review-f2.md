# DevLog-014: Review F, second set

| | |
|---|---|
| Date | 2026-12-24, 23:14 to 23:20 PST |
| Reviewer | an agent that built none of these |
| Scope | kerr-1875, talbot-1836, fraunhofer-grating-1821; sted-2000 held out by the coordinator |
| Method | As in DevLog-008: relations derived again, facts compared with the dossiers, full measurement in the page at 1280 x 900 through the real controls by a script that reads the drawn pictures, full-page look at 390 x 844 |
| Tests | the three files pass after the changes (21 tests) |

No page is wider than the screen; no console errors.

| Experiment | My result in the page | Published | Modern | Verdict |
|---|---|---|---|---|
| kerr-1875 | power 2.00 +/- 0.05 | no number in 1875 | 2 (square law, 1879 to 1880) | list |
| talbot-1836 | 2.003 +/- 0.009 p^2/lambda | no number | 2 (later theory) | list |
| fraunhofer-grating-1821 | 589.2 +/- 0.3 nm | 588.8 | 589.3 | list |
| sted-2000 | not measured by me | 97 nm | - | do not list |

## kerr-1875
| Finding | Action |
|---|---|
| Signs: glass and olive oil as if squeezed along the lines of force, carbon disulphide as if stretched | Agree with the dossier and with the page: the strip has to be stretched for glass (52 and 63 steps in two runs) and squeezed for carbon disulphide (85) |
| Dark at 0 and 90 degrees, light at 45; sin^2 law; light directions in the drawing | Derived again, correct |
| The square law belongs to 1879 to 1880 | Result row now reads "No number in 1875" with the rest in its note; the row for the number is named "Square law, 1879 to 1880" |
| The square is built into the model | Said on the page |
| Beams is the only source for the later papers | Said in the note |

## talbot-1836
| Finding | Action |
|---|---|
| Phases of the orders, half-spacing shift, correction for the near point, blur by its width | Derived again, correct |
| The number is not Talbot's | Said in the note; row named "Later theory, not Talbot's" |
| Twenty feet is one of his two distances | Said to be chosen here |
| Crossed gratings and the plate with holes were missing without a word | Said under what is left out |
| Wyman, Sloan and Shirley (2013) was cited from memory | Opened the paper: title, three authors, volume 2, number 2, 2013 and the numbers used in the code agree. It has no entry in the first Crossref results; the journal's own link stands |
| The ratio is not put in: it comes from the summed waves | - |

## fraunhofer-grating-1821
| Finding | Action |
|---|---|
| Grating law, spacings 0.05284 and 0.15925 mm, slit distance, product 588.8 nm | Derived again, correct |
| Second spectrum 1 degree 16' 39" in my run, 1 degree 16' 38" in his | Agrees |
| The lines stand at modern wavelengths, but the page did not say what follows | Now said: readings lead to the modern length and not exactly to his |
| A first run gave 590.5 +/- 6.5 because my script took the end of the spectrum for line D with the coarse wires | Error of the script |

## sted-2000
Held out by the coordinator: the page gives about twice the published width, since the paper gives only an upper limit for the dye. I read the code and facts but did not run the page.

## Open
- The index must be built again after the changed labels and notes.
- The 390 wide pages were looked at, not worked through.
