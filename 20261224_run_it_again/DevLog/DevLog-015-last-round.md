# DevLog-015: Last round, eight more experiments

| | |
|---|---|
| Started | 2026-12-24 23:20 PST |
| Status | finished: nine built and listed, then a short wave of three, one listed |

Changed schedule: hand over by 23:33, swapped reviews done by 23:43, freeze 23:44, commit by 23:52. The rule "listed only after review by someone who did not build it" stays.

## Brief for each builder
One experiment, from sources to instrument.

1. Read `DevLog-000-limits-and-plan.md` (hard limits), `DevLog-001-builder-spec.md` (contract), "Errors worth remembering" in `DevLog-002-results.md`, `web/js/ui.js`, and `web/x/franken-1961.{js,json,physics.js}` with its test as an example.
2. About three minutes on sources: open the original paper or a reliable account, one site request at a time, stop where a site refuses, nothing personal in any request. Write `sources/<slug>.md` in the form of the others: what was read directly, what is secondary, what is assumed. Nothing from memory without a source.
3. Build `web/x/<slug>.js`, `.physics.js`, `.json`, `.png` (scripts/thumb.mjs, under 200 kB) and `tests/<slug>.test.mjs`. The visitor's own marks or readings carry the result. Use printed data of the paper where it exists and say so. Real noise. Correct optics and signs. Say what is assumed, and where an input fixes the outcome. Title, question, steps and labels do not give the result away. Keep it small: two or three pictures, three or four steps, few controls.
4. Follow the steps in the page literally with the real controls at 1280x900, look at 390x844, view the pictures at full size, no console errors.
5. Hand over by 23:33 (`date`). If it is not good by then, say so; it is left out.

Browser runs only through `sh scripts/slot.sh ...`, one at a time, each under a minute; environment an environment that sets PW (Playwright module) and CH (headless Chromium); the site runs at http://localhost:48650 (do not stop it). Temporary files only in `tmp/<slug>/`. Do not edit shared files or other experiments. No new dependencies, no git changes, no subagents, no desktop windows, no personal names or paths in files. Write nothing outside this folder.

## Swapped reviews
Each builder then reviews the experiment of another one: derive the main relation again, check every fact against the source notes, do the measurement in the page, look at both widths, fix small faults, verdict "list" or "do not list". Entries go into `DevLog-016-swapped-reviews.md`.
