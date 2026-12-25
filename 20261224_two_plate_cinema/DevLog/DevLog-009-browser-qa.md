# DevLog-009: Browser QA

| | |
|---|---|
| Date | 2026-12-24, 21:51 to 22:24 PST |
| Scope | `web/`: bench, how it works, clockwork, studio, two keys, study |
| Served | `uv run python -m http.server 48637`, always under the sub-path `/sub/glass-cinema/` |
| Browsers | Chromium headless (Metal), Firefox 157, WebKit 27.2 |
| Sizes | 1440x900, 1024x768, 390x844 touch, 844x390 touch; 720x450 at 2x stands for 200 percent zoom |
| Scripts | `tmp/qa/*.mjs` (not committed) |

## Problems found
| Severity | Page | Problem | State |
|---|---|---|---|
| serious | how, study | Phone header: "Study" off screen and page scrolls sideways; links cut off at the top | fixed, retested |
| serious | keys | Fine-tune turned away from the exact mark (YES: 0.00 to 0.46 degrees) because it scored spread / mean; spread alone peaks at the mark | fixed, retested with 1, 3 and 8 words |
| medium | bench | Fast clicks on previous / next lost steps during the plate movement | fixed, retested |
| medium | keys | "Next mark" stuck after Fine-tune landed just below a mark | fixed, retested |
| medium | keys | Old pair still offered for download after the message was edited | fixed, retested |
| medium | studio | Rounded native sliders and checkboxes, unlike the other pages | fixed, retested |
| medium | study | Chart values never show on touch screens | fixed, retested |
| medium | study | Capacity chart has a single number on its horizontal axis | fixed, retested |
| low | studio | File errors appear far below the button on phones | fixed, retested at 390x844 |
| low | bench | Text left in the angle box, picture size reading fixed while the wavelength changes, zoom slider active by keyboard outside Wall, empty play button before loading, "-45 deg longitude", inset title wrapping at 844x390 | fixed, retested |
| low | study | Legend entry without data, missing Snow row, Earth absent from the wavelength test without a reason, mixed spelling | fixed by the coordinator; Snow row present |
| serious | all | Sixth link (Clockwork) broke the phone headers | fixed, retested at 360, 390, 540, 1280 |
| low | studio | Select boxes lost their arrow (caused by a patch from this QA) | fixed, retested |
| low | clockwork | "It needs WebGL2" is also shown when the model files are missing | open |

## Accepted as is
- How it works, step 4: it alternates the plates until touched, so a first tap can land just after the plates swapped and do the opposite of what was meant.
- At 360 px the header of how, studio, keys and study takes two rows of links; bench and clockwork fit in one.
- How it works at 844x390: help boxes can reach below the screen; they scroll with the page.
- No offline copy: a reload without a network fails. A reel that cannot be fetched keeps the old film running and says so.
- Slow network (80 kB/s, 300 ms): "Loading plates" stays up for about 27 s, no broken state.

## Passed
- Clock in five time zones: Tokyo and Kolkata over 11:59 to 12:00, New York (summer) and London over 12:59 to 1:00, UTC over 12:30 to 12:31.
- 20 fast and 20 slow reel switches: heap 8.8 to 9.2 MB, GPU geometries and textures constant.
- Every bench control, Reset, views, camera, panel hide and width kept after reload, resize while playing, hidden tab, reduced motion.
- 36 page changes plus back and forward: no lost graphics context.
- Keyboard: every control reachable, named and with a visible focus ring on bench, how, keys, studio.
- Help boxes inside the screen on all pages and sizes (except the case above).
- Keys: download, reopen, one key twice, wrong picture, wrong file, keys of two pairs, empty drawing.
- Studio: draw, stop, save, reopen and GIF export in Chromium; import of GIF, pictures and MP4 plus compute in Chromium, Firefox and WebKit.
- Missing data files and missing WebGL2: readable message on the pages tried (clockwork names the wrong cause for missing data, see above).
- Clockwork: play, one step, to the hour, scrub, take apart, cut, cover, part names, local time over 12:00 and 1:00 in two time zones, reduced motion, 12 page changes; Firefox and WebKit load it without errors.
- Memory flat over 9 studio runs and 9 key pairs.
- No request outside the local origin, all links relative, same six links in the same order on every page.

## Not tested
- Clockwork: complete keyboard walk (only Space), 200 percent zoom, slow network, missing WebGL2 (message read in the code only).
- Study: complete keyboard walk. Studio: 200 percent zoom.
- Real phones; touch was emulated in Chromium only. Firefox and WebKit ran at desktop size only.
