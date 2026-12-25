# DevLog-001: How to build one experiment

| | |
|---|---|
| Date | 2026-12-24 |
| Status | in force |

Read DevLog-000 (hard limits) first. Worked example: `fizeau-1849`.

## What makes a good one
- The visitor operates the instrument and has to make the decisive judgement: find the dark position, align, choose when to read, take enough data. The number comes from their readings, with their error.
- The simulation computes the reading from physics, with the real apparatus values from the dossier. Never fake a result by nudging the reading towards the known answer. Noise and imperfections are the ones the dossier names.
- What the original observer saw is what the visitor sees: a star of light in an eyepiece, fringes, a galvanometer spot, clicks. The apparatus is drawn to be understood: clear geometry, labelled parts, light paths, moving parts that move. Say so when it is not to scale.
- A visitor who knows no physics can finish in one to three minutes by following the steps. A physicist finds nothing wrong.
- Every experiment should look different, because the instruments do. Give it one beautiful, accurate main view, 2D canvas (a small hand-written WebGL shader is allowed when it earns it).

## Files, all named by slug; touch no others
| File | Content |
|---|---|
| `web/x/<slug>.physics.js` | Pure functions and constants. No DOM. Imported by both of the next two |
| `web/x/<slug>.js` | `export default function (ui, meta) {...}` builds the instrument |
| `web/x/<slug>.json` | Facts, see below |
| `tests/<slug>.test.mjs` | `node:test`; the dossier's numeric checks, limits, and one end-to-end test: simulated readings as a careful visitor would take them give the answer within the stated error. Must run in under 5 s |
| `web/x/<slug>.png` | 640 x 400 screenshot of the main view in its most telling state, for the index, under 200 kB. No text overlay |

## The json
```json
{"slug": "fizeau-1849", "year": 1849, "who": "Hippolyte Fizeau", "place": "Suresnes and Montmartre", "title": "A toothed wheel times light",
 "question": "One or two plain sentences.", "quantity": "Speed of light", "unit": "km/s", "digits": 4,
 "steps": ["Two to four short instructions."],
 "published": {"value": 0, "err": 0, "note": "How it was stated, with source."},
 "modern": {"value": 299792.458, "label": "Defined value", "digits": 6},
 "story": ["One or two short paragraphs: what happened, what was believed before, what it changed. Only sourced facts."],
 "simplified": ["What the model leaves out or assumes."],
 "sources": [{"text": "Author, Title, Journal volume, page (year)", "url": "https://...", "for": "what it supports"}]}
```
`published` and `modern` may have `"text"` instead of `value` when the result is not a number. Omit `err` when none was published. If a detail is only in a secondary source, say so in `for`.

## The ui object (web/js/ui.js; read it, it is short)
`ui.canvas({ratio, minHeight, label, caption, draw(g, w, h), drag(p)})` with `.redraw()`, `ui.plot({x, y, xlim, ylim, xlog, ylog, series, click})`, `ui.slider({label, min, max, step, value, unit, digits, format, tip, log, onInput})` with `.value` and `.set()`, `ui.buttons({Label: fn}, {main})`, `ui.choice({options, value, onChange})`, `ui.toggle`, `ui.readout(label, tip)`, `ui.table(cols)` with `.add()`, `ui.heading`, `ui.text`, `ui.loop((dt, t) => {})`, `ui.calm` (reduced motion), `ui.random(seed)` with `.normal()` and `.poisson(mean)`, `ui.info(text)`, `ui.num`, `ui.answer(value, err)` in the json's unit; `wavelengthRGB(nm)` is exported.
- Order in the panel: controls, readings, notebook. Call `ui.answer` only from recorded readings, never on load. The page hides the published value until then, so do not print it in the instrument, steps, question or title.
- Redraw only on change, or inside `ui.loop` when something moves. Keep a frame under 8 ms.

## Style
- Dark, neutral, sharp corners, dense. Canvas background #050505 or #0d0d0d, lines #6a6a6a to #cfcfcf, text #a3a3a3 at 13 px. Colour only for light and data (`ui.COLORS`). No emoji, no glow for decoration, no coloured edge bars.
- Few words on screen. Details go in `tip`. Plain words, real part names, no invented terms, no internal codes. British spelling. No praise, no drama, no exclamation marks.
- Works at 390 px width (labels must not collide: check) and at 1280 px, with touch and with the keyboard (sliders and buttons do this; anything dragged also needs a slider or buttons).

## Check before reporting
1. `node --test tests/<slug>.test.mjs`
2. Screenshots at 1280 x 900 and 390 x 844 in at least two states, looked at in full size; no console errors. Do the whole measurement in the page once with the real controls, by the steps as written, and note the value you got.
3. Read your own text once more as a stranger. Check each fact against the dossier.

Preview server: `http://localhost:48650/experiment.html?x=<slug>` (already running; do not stop it). Headless browser: playwright paths in the environment file your brief names. Use a new browser profile per run, one browser at a time, `nice -n 12`. Do not wait on the network idle state.

Never write outside the files listed. If shared code needs a change, say exactly which one in your report.

## Changes to shared parts
- 2026-12-24 22:33: `ui.choice` also takes `[[key, label], ...]`, needed when keys are numbers (an object would sort them). Plot legends wrap on narrow screens.
- `scripts/thumb.mjs <slug> [javascript] [seconds]` makes the index picture from the first canvas.
- 22:53 optional `"yearText"` in the json is shown instead of `year` (used for sorting). Optional `"base"` is added to value and accepted value before they are compared in percent on the results page.
- `results.html` compares published and own results for all experiments; published values stay hidden there until measured.
