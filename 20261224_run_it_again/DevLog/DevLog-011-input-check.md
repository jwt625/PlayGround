# DevLog-011: Real input on every page

| | |
|---|---|
| Date | 2026-12-24, 23:05 to 23:40 PST |
| Script | `scripts/input_check.mjs <first> <count>` or `<slug,slug>`, through `scripts/slot.sh` |
| Browser | headless Chromium only, software drawing; no Safari, no Firefox, no real phone |

## What is tested
For each page, 1280 x 900 with mouse and 390 x 844 with touch:
- mouse: press, drag down, drag sideways, release on each draggable canvas, before and after all buttons were pressed; moving on after release must change nothing
- touch: sideways drags, page swipes that begin on a canvas or on a slider, drags of marks up and down
- keyboard: Tab through all controls, focus ring, names, arrow keys on every slider; text alternative of every canvas
- every button once, clearing buttons with and without notes, about 0.5 to 0.7 s of random clicks or taps
- reduced motion: every button again
- errors in the console, NaN, undefined or Infinity on the page or in a drawing, sideways overflow, longest frame

## Faults fixed
| Where | Fault | Fix |
|---|---|---|
| all draggable canvases, `ui.js` | On a phone, scrolling the page with a finger on a drawing changed the setting under it; in the Abbe drawing and the LIGO trace the same press adds or removes a mark | A touch counts only when it goes sideways, keeps moving without the page taking over, or is a tap |
| all sliders, `ui.js` | Scrolling the page with a finger that starts on a slider changed its value | The value goes back when the page takes over; the instrument is not told |
| hong-ou-mandel, fresnel-arago-spot, cherenkov, nichols-hull, ashkin, fabry-perot, faraday, descartes, ptolemy, aspect | Marks that move up and down or round could not be dragged that way by touch, the page scrolled instead | New option `grab(p)` of `ui.canvas`: true where a finger drags in every direction |
| bradley | The whole drawing, 560 px high on a phone, blocked scrolling | Only the round view does now |
| eddington | Own touch handler | Replaced by `grab` |
| pound-rebka | Stopping at once after Count wrote NaN and Infinity into the notebook | Nothing is noted before the first count |
| kirchhoff-bunsen | Drag in the enlarged spectrum moved by the number of mouse events, not by the distance | The spectrum follows the pointer |
| sagnac, ives-stilwell, cherenkov, strickland-mourou, hau, taylor | Dragging one mark past another, or into the next field, let go of it and moved the other | The mark taken at the start stays in hand |
| rubens-planck | The spot could read -0.0 mm | 0.0 mm |
| all canvases, `ui.js` | Releasing a button that was pressed elsewhere, or a second finger, counted as a drag | Only the pointer that started the drag counts |
| all pages, `ui.js` | Info buttons were all named "More", and that word was read as part of the slider's name | "About" and the name of the control; sliders carry their own label |
| all pages, `ui.js` | Powers of ten printed as 10^7 | Raised digits in `num()` and on plot axes |

Second round:

| Where | Fault | Fix |
|---|---|---|
| hubble | Every move of the orange pair drew some tens of thousands of grain points again; the check took 38 s | Grain worked out once per plate and size; the same check took 9 s |
| huygens-spar, brewster, lunar-ranging | Crystal, arm and laser spot could not be dragged up, down or round by touch | `grab(p)` |
| plots, `ui.js` | The last number of the x axis touched the edge | Numbers are kept inside the canvas |
| ligo, fizeau-water, sagnac | "^" in text | Words or raised digits |

## Results
- All 66 pages (leavitt-1912 and kao-hockham-1966 came last) were run through the input check at least once, not all again after the last changes to `ui.js`. Smoke pass at 23:39 with the final `ui.js`: all 66 pages, the index and the results page opened at 1280 px without page or console errors.
- No sideways overflow at either width, every control reached by Tab with a visible focus ring and a name, every slider moved by the arrow keys.
- Touch on fizeau-water-1851 and millikan-photoelectric-1916: the pages alone answered every one of 192 and 288 touch events, the slowest in 91 ms. The script had kept two more pages drawing beside the phone page. With those blanked, both pages went through the touch part. So the stop most likely came from the test browser under load, not from the pages.
- millikan-photoelectric-1916 is still reported as "dragging changes nothing": the curve can be dragged only after three readings. With four readings a touch drag moved it.
- hertz-1888: the page moves its own sliders during a run (seen in its code). The script now waits to see whether the value settles, and the report is gone.
- optical-molasses-1985 was reported under reduced motion only because the shot takes longer than the wait here; a separate run got its shot after 2.5 s.

## Open
- Tab order at 1280 px: the source links on the left come before the controls in the panel.
- Longest tasks up to about 1 s (optical-molasses-1985) and 0.7 to 0.8 s (fraunhofer-grating-1821, eddington-eclipse-1919, hubble-1929) with software drawing on a busy computer; own frame code 54 ms at most (abbe-1873). Not measured on a real graphics card.
- hertz, hanbury-brown-twiss, bragg, sagnac, taylor, foucault: marks move sideways only, so an up or down swipe scrolls the page there. Intended.
- Not tried in Safari, Firefox or on a real phone.
