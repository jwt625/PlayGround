# DevLog-007: Fresh-context audit

| | |
|---|---|
| Read and checked | 2026-12-24 21:32 to 21:37 PST |
| Status | first pass done; findings open |
| Method | Read the code; recomputed on the CPU; two small headless tests of copied event and canvas code; Crossref and Commons APIs. The WebGL app itself was not run (no GPU jobs allowed) |

File state audited: clock data 21:19 (first pass, steady gearing), horse data 21:16, app.js 21:24, study.js 21:28. Earth, snow, `capacity.jsonl`, `clock_drive_*.json` and `web/data/study.json` did not exist yet.

## Confirmed, by severity

1. **The published site would have no data.** The parent repository's `.gitignore` ignores `*.json`, `*.gif`, `*.oas`, `*.mp4`, `*.pdf`, and (case-insensitive matching on) `*.png` and `*.jpg`. `git check-ignore -v` matches every `reel.json`, every `plate*.png`, `study.json`, `outputs/**/*.json`, the masks and both source pictures. A plain `git add` publishes an app that says "No reel is available". Fix: negated patterns in the project `.gitignore` (`!web/data/**`, `!outputs/study/*.json`, `!outputs/verify/*.json`, needed references), then test from a fresh clone.
2. **Served clock contradicts the text.** `web/data/clock/reel.json` has hour angles 0, 0.0087, 0.0175 rad (steady 12 to 1 gearing); README, the app popover (app.js:264) and study.html describe a jumping hour. Known to be in progress; must be re-exported, then masks, verify, tolerance and paper numbers redone from it.
3. **Stale results can be published as if they belonged to the present plates.** Nothing ties a tolerance or verify file to the plates it used. Present case: `tolerance_horse.json` (20:57, starts at 0.9899) predates the horse (21:16, 0.9937). The clock verify started 21:20 is running on the superseded clock and will write `outputs/verify/clock.json`. Fix: store a hash of the plate files and angles in each output; `build_study.py` and `paper/numbers.py` refuse mismatches.
4. **Capacity study is confounded by training effort** (study_capacity.py:57). Steps are capped at 1200 with 32 pictures per step, so each picture is seen 300 times up to 128 pictures, then 150 (256), 75 (512), 37.5 (1024). The fall at high counts mixes storage limit and under-training. Fix: equal views per picture, or convergence runs, or state it.
5. **"Unrelated test pictures" is not true at high counts** (study_capacity.py:30, study.html). Two characters drawn from 32 with replacement: 121 distinct of 128, 226 of 256, 395 of 512, 627 of 1024 (seed 0, counted). The effect on the score was not measured. Fix: draw without replacement.
6. **Correlation has a high floor that is not stated.** For the capacity pictures, the average of all pictures correlates 0.70 with each one, and two different pictures 0.48. The chart starts at 0.6 (study.js), so points below that are drawn outside the plot, and 0.8 looks better than it is. Horse frames correlate 0.62 with each other, clock minutes 0.60. Fix: draw the 0.70 baseline, start the axis at 0.
7. **Tolerance is understated for three plates** (core.py `play`, study_tolerance.py:46). Both moving clock plates get the same error, so they stay aligned with each other. Recomputed on the present clock, 3 minutes, 2 samples per pixel, nominal 0.961: 2 um common shift 0.929, opposed shifts 0.881; 1 mrad common 0.941, opposed 0.920. Fix: independent errors per plate.
8. **Keyboard users cannot operate the checkboxes** (app.js:256). Space is captured everywhere for play and pause. Test with the same handlers: checkbox stays unchecked, focused button gets no click, playback toggles twice. Checkboxes have no other key. Fix: ignore Space when the target is a button or checkbox.
9. **Magnifier goes black** (app.js:497). `clip()` is called on every move without `save`/`restore`, so clip regions accumulate. Test with the same drawing code: at the plate centre 100 percent lit, after visiting both edges 13 percent lit at the centre. Fix: `save()` before, `restore()` after.
10. **A failed reel cannot be retried** (app.js:623, 627). `S.name` is set before loading and `S.reel` keeps the old film, so a second click on the same button returns at once. The old film goes on under the new name. The start check asks only for `reel.json`, so a missing plate file leads here. Fix: set `S.name` after success or reset it in `catch`.
11. **Study page is blank without `study.json`** (study.js:1: top-level `await`, no error handling). `build_study.py:14` also stops if `capacity.jsonl` is missing. Fix: message on failure; tolerate missing parts.
12. **Earth licence.** README and reels.py say public domain via Wikimedia Commons. The Commons page for `Land_ocean_ice_2048.jpg` carries GFDL and CC BY-SA 3.0; its NASA template is a catalogue tag. Fix: take the picture from NASA Visible Earth (id 57730), cite NASA's own usage terms, credit "NASA Goddard Space Flight Center, image by Reto Stockli, enhancements by Robert Simmon".
13. **Paper claims without support** (paper/main.tex).
    - "Every number below is scored at four samples per pixel with the relief rounded": tolerance uses 3 samples (study_tolerance.py:34); capacity and drive studies use unrounded relief.
    - "Fall close to one curve", "governed mainly by one ratio", and the drive result: no output file existed. The same for 0.853 and 0.944 in DevLog-002.
    - 18.0 to 23.4 dB "at equal light", and 26.1 against 22.4 dB: found only in the DevLogs, not in `outputs/` or `logs/`; the DevLog does not say equal light.
14. **"Worst picture" is worst of 48** for the clock (export_web.py:46). The paper says so; the study page does not. Fix: use the all-frames result of verify, or label it.
15. **study.html:33 is wrong for etch depth and wavelength.** "Applied to every plate after the first" holds for shift and rotation; etch error is applied to all plates including the first (study_tolerance.py:45). Six pictures are used; the page does not say so.
16. **"Second opinion" is less independent than stated.** verify.py:164 imports the target pictures from `reels.py`, against its own docstring and "starting only from the published plate files". Its 4 samples per pixel are finer than the design grid but equal to the published metrics. Fix the wording.
17. **Files are replaced in place** (export_web.py:44 to 66, make_reel.py:54). Plates are written one by one, then `reel.json`; a reader in between mixes old and new. Fix: write to a temporary folder and rename, `reel.json` last.
18. **Unsupported browsers see "Loading plates" for ever.** Import maps are needed; without them `app.js` never starts and nothing replaces the message. Fix: static message plus a `nomodule` or timeout fallback.
19. Minor
    - Earth scores let each colour have its own brightness (metrics called per colour) while the viewer uses one: on the pilot the gains differ from the common one by +4, +11 and -16 percent, 21.54 against 21.35 dB.
    - The reading "share of the light leaving the last plate" is really the share that passed the first aperture (horse: 0.4 percent apart).
    - README still has `RESULTS_PLACEHOLDER`; the source links and the capacity command cover one size only.
    - Help texts are not tied to their buttons for screen readers; the canvases have no names; tabs lack arrow keys; reduced motion does not stop the animated steps.
    - Old `ImageBitmap`s are never closed when the reel changes. In the bench view two render sizes alternate, so the wall texture is freed and made again twice per picture.
    - Target text needs a macOS system font, so the clock and capacity study do not run elsewhere.

## Suspected, not confirmed
- Phones with half-float only: the wall texture stores normalised intensity, and white is 1.24e-5 for the horse. In 16-bit floats that is below the smallest normal number (6.1e-5): about 208 steps to white, or black where such numbers are flushed to zero. Not run on a device. Fix: scale by 1/white before storing.
- "Match" for typed words is measured on the solver's own 2-sample grid and the solver has no random grid offset, the same condition that flattered the first horse by several dB. Fix: score on a finer grid.
- After choosing "Your own" from the clock, "Now" stays visible and does nothing useful.
- On iOS a help text may stay open, since buttons do not take focus on tap.

## Checked, no fault found
- Propagation and Fourier signs, silica formula, phase scaling and wall scaling with wavelength, light normalisation: core.py, engine.js and verify.py agree by reading. Load definition counts only pixels inside the aperture.
- Horse: independent check 0.9944 against 0.9937 published; 15 of 15 identified; single plates at most 0.056.
- Typed words reach the page only through `textContent` and canvas text. study.js puts `study.json` numbers into `innerHTML`; that file is our own.
- Crossref: Peng, Wei, Fan, Ma T., Feng and Reiter match. Commons marks both Muybridge files public domain. three.js r169 with MIT text present.

## Publication
- No absolute paths, user names, addresses, tokens or emoji in files git would add now. `tmp/app/env.sh` holds a path to another project and server logs hold absolute paths: keep `tmp/` and `logs/` out.
- Not to commit: `.venv`, `tmp/`, `logs/`, caches, `*.npz` (26 MB in outputs), `paper/main.bbl`, `paper/main.blg`, the unused Sallie Gardner GIF. The caches are ignored only by the parent repository; add them here in case the folder moves.
- DevLog-000 and 002 quote private instructions, token budget and machine details; decide whether to publish them.
