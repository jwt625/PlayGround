# DevLog-011: Second audit

| | |
|---|---|
| Date | 2026-12-24, 21:58 to 22:40 PST |
| Scope | Fresh-context, read-only. Newer pages, key test, numbers, clean-copy rebuild, wording |
| Status | page, README, script and paper findings applied 22:36 to 22:43 (see DevLog-002); picture rows of the paper still need local targets |

Other files were being edited during the audit. Line numbers are those of 22:33.

## A. Fix before publishing

### A1. Data behind the claims is not in the repository
The parent repository ignores `*.jsonl`, `*.jpg`, `*.gds`, `*.zip` by type, and the project `.gitignore` does not take them back. `git ls-files -o -i --exclude-standard .` lists:
- `outputs/study/capacity.jsonl`, nine files in `outputs/theory/`, `outputs/compare/{core,fan,feng}.jsonl`, `outputs/diy/tradeoff.jsonl`, `paper/data/{drive,staircase,capacity_theory}.jsonl`
- `outputs/diy/print/two_film_sheet.gds`, `hardware/out/{assembled,exploded,inside}.jpg`, `hardware/out/clock_drive_step.zip`

The paper says its values come from result files in the project folder; DevLog-003, 005, 006 and 008 name these files. In a clean copy `scripts/build_study.py` ran without complaint and wrote an empty capacity list, which erases the chart.

Patch, after `!*.csv` in `.gitignore` (adds about 5 MB):
```
!*.jsonl
!*.jpg
!*.gds
!hardware/out/clock_drive_step.zip
```
Patch, `scripts/build_study.py:24`: stop when the file is missing.
```
if not f.exists(): raise SystemExit("outputs/study/capacity.jsonl missing")
cap = [json.loads(x) for x in f.read_text().splitlines()]
```
Not fixed by this: the picture rows of the paper (`paper/figures.py:214`) and `scripts/export_web.py:73` read `tmp/ref/<reel>/ref.npz`, which is not published. A clone keeps the old figures silently. State it in the README, or rebuild the targets with `scripts/reels.py`.

### A2. `web/data/study.json` is behind the data
Built 22:17 with 31 capacity rows; `capacity.jsonl` had 64 at 22:33 and was still growing. Run `scripts/build_study.py`, `paper/collect_values.py`, `paper/figures.py` and `paper/build.sh` after the last capacity run.

### A3. The study page gives a reason for the jumping hour that the data contradict
`web/study.html:28` says the loss comes from 12:59 and 1:00 needing different digits at almost the same angle. `outputs/study/clock_drive_geared.json`: 0.853 over the day, 0.851 next to hour changes. The loss is the same everywhere. The paper now says so; the page does not.

Patch: "An hour plate that stands still and jumps 30 degrees on the hour stores the same 720 pictures better than one with steady 12 to 1 gearing. The gain is the same at all minutes, not only around the hour. A likely reason: a jumping plate shows one face for a whole hour and can carry the hour digit once. Test plates of 512 x 512 pixels, same effort, one run each."

`README.md:44` "The hour plate has to jump ... the same plates reach 0.853" is wrong twice: 0.853 still works, and the plates were designed separately. Patch: "A jumping hour plate works better: 0.944, against 0.853 for plates designed for steady 12 to 1 gearing (512 x 512 pixel test, one run each)." The same explanation stands in DevLog-002 (21:24); add a correction there.

### A4. "No second picture can appear" is false
`web/how.html:38`. One plate can hold several pictures at different directions around the axis, and turning brings each into a fixed window. Test: one phase plate of 256 pixels designed for eight letters gave correlations of 0.89 to 0.99 for all eight (scored on the design's own points).

Patch: "Turn it, and the whole pattern turns with it. Nothing in it changes."

### A5. "At half a degree ... the picture sinks into grain" is false for the horse
`web/how.html:54`. Computed with the check code:

| Angle error (degrees) | 0.05 | 0.1 | 0.11 | 0.2 | 0.3 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|---|---|
| Brightness left | 0.97 | 0.88 | 0.85 | 0.68 | 0.52 | 0.32 | 0.12 | 0.04 |
| Correlation | 0.99 | 0.97 | 0.96 | 0.86 | 0.75 | 0.58 | 0.31 | 0.13 |

Patch: "At half a degree almost every pixel faces a new partner and a third of the picture's brightness is left; by two degrees it is gone."

### A6. Designer page: files from others can exhaust memory
`web/js/studio.js`. Nothing leaves the page and no script can be injected, but the tab can die.
- Zip: `through` (line 731) has no limit; the size is compared only after unpacking (778). A 292 kB zip with a false size field unpacked 300 MB first. Patch: give `through` a third argument `limit` and the reader loop already in `keys.js:189`; at line 777 call `through(raw, stream, full)`.
- GIF (own reader, used where the browser has none): line 264 allocates width x height of a frame before any check. A 40-byte file asks for 1.3 GB. Up to 400 full frames are kept. Patch before line 264's allocation: `if (w * h > 4e7 || min < 2 || min > 8) throw new Error('This GIF is damaged or too large.');` and in the loop, next to the 400 limit at 301: `if (frames.length * W * H > 4e8) break;`
- PNG inside a zip: line 806 decodes before the size is known. Read width and height from bytes 16 to 23 and refuse anything above 2048.

## B. Wording and evidence

### B1. Gap comparison in the paper changes its metric
`paper/main.tex:240`: a wider gap raises the correlation from 0.91 to 0.95 at equal light. The rebuild of the same pair in Sec. III is scored with the picture averaged over a pixel. On that score the same two designs in `outputs/compare/fan.jsonl` give 0.958 and 0.964, so most of the gain disappears. Both are single runs.

Patch: after "at equal light" insert " when the picture is scored without averaging; with the averaging used in Sec.~\ref{sec:staircase} the values are 0.958 and 0.964". Same note in DevLog-008.

### B2. The intensity loss is reported for the favourable case only
Same paragraph. For the letters the loss raises the correlation from 0.958 to 0.977 but keeps 0.9% of the light instead of 3.2% (`outputs/compare/core.jsonl`). DevLog-008 says this, the paper does not. Patch: add "For letters in three plates it also scores higher, \num{0.977} against \num{0.958}, but with less than a third of the light."

### B3. Capacity range leaves out the largest plates
`paper/collect_values.py:128` keeps only stacks that reach a load above 3.5, and the text (`main.tex:215`) says the range covers "the kinds of stack that reach these loads". Two plates of 512 pixels reach a load of 1 and lie lower:

| Load | 128 px | 256 px | 512 px |
|---|---|---|---|
| 0.36 | 0.957, 0.959 | 0.965, 0.967 | 0.925 |
| 0.72 | 0.929, 0.930 | 0.924, 0.928 | 0.868 |
| 1.43 | 0.827, 0.843 | 0.850, 0.848 | 0.781 |

Interpolated at a load of 1 the 512 pixel stack gives about 0.83, below the printed 0.87 to 0.89. Patch: inside the loop, use every stack with `min(s) < at < max(s)` instead of `long`. "0.90 to 0.98" up to a load of 0.4 is a range of means over repeats; the lowest single design is 0.871 (128 px, three plates, two pictures). Say "mean over repeats".

### B4. Key test: what the statistics support
- 4 of 4 with chance 1/6 has probability 0.0008. The 95% interval of the success rate is 40 to 100%. "Picked the true message in 4 of 4 trials" is fine as a count.
- The margins are the stronger evidence: true message above the mean of the others by 0.014 to 0.026 for both optimised variants and both plates, 16 of 16.
- One-time pad: 2 of 16 (interval 2 to 38%) and 1 of 16 (0.2 to 30%), together 3 of 32 with 5.3 expected. Mean margin 0.0002 +- 0.0004. This is consistent with guessing but does not prove it; the proof is the pad itself.
- The random-first-plate variant: Key B leaks (4 of 4 positive margins); 0 of 4 for Key A says nothing alone.
- The word guess from reused pixels hit 20 of 256 in the published files (10.7 expected, p about 0.007). Repeated on real pads, 100 trials: 29 and 32 hits for the two keys, 33.3 expected each. Chance.
- `attack.json` holds no winner counts. At its three decimals trial 1 is a tie, so 2 of 16 cannot be fully recomputed from it. Store the counts.

Patch, `web/study.html:44`: replace "the same attack then does no better than guessing" by "one plate then holds nothing to find, which can be proven; the same attack was right in 3 of 32 trials, where guessing gives about 5".

### B5. "No plate shows a picture by itself"
`web/study.html:16`. The Earth's fixed plate alone correlates 0.53 with the average Earth picture and 0.83 to 0.95 after blurring; a globe outline is visible in `outputs/verify/earth.png`. Snow reaches 0.47 after blurring. Patch: "No plate shows the film by itself; the Earth's fixed plate alone gives a faint disc."
`README.md:43`: 0.07 comes from 12 of the 720 minutes. Patch: insert "in 12 sampled minutes".

### B6. Small wording
- `web/keys.html:67` tooltip "Every pixel of Key B ...": a few pixels near the rim have no partner (1.6% at 5 words, 1.8% at 7, none at 8) and are filled with random values. That is correct and safe; add "that has a partner".
- `web/keys.html:76` tooltip "three with other words": the decoys are drawn from the same list of 24 words. Patch: "three other random picks from the same word list".
- `web/js/keys.js:7`: points to `tmp/keys/`, which is not published. Patch: `outputs/keys/`.

## C. Numbers without a published source

| Number | Where | Found in |
|---|---|---|
| 18.0 to 23.4 dB; 23.4 dB at 8.4%, 32.7 dB at 2.9%; 26.1 and 22.4 dB | `paper/main.tex:51,53,59` | DevLogs only; the paper says so |
| 16.8, 21.0 dB; 28.5 dB; first clock 20.2 dB, 0.967, 0.939 | DevLog-000, DevLog-002 | nowhere else; superseded designs |
| Figure 6 of the explainer, 0.9905 to 0.8218 | `web/js/how.js:9` | `tmp/how/cap.json`, unpublished. Copy to `outputs/` |
| "at most 0.081" with clock plates missing | DevLog-002 | different measure from the 0.07 in README and paper; say which |

Traced and correct: README table (all four reels against `outputs/verify/`), shifts for a correlation of 0.9 (2.9, 3.5, 1.5, 4.2 um from `outputs/study/tolerance_*.json`), 0.853 and 0.944, 33 and 66 of 100 (`outputs/diy/review/mixture.json`), 720 of 720, paper tolerance table including the Earth etch depth of 4.2%, the rebuild values, the seat errors, 8,760 and 525,600 landings, the explainer's 1.15 um, 3.8 degrees, 0.11 degrees, 2.05 mm and 16.8 pictures, the key page's 0.97, 0.93, 0.36, 0.78. All verification and tolerance files carry the version of the published plates. The theory macros were traced to their script and file, not recomputed.

## D. Reproducibility
- Clean copy of the files git would include, 22:01: `uv sync`, `build_study.py` (but see A1) and `paper/build.sh` ran; every page, script and data file was served without error. The copy has been deleted.
- `scripts/keys/*.mjs` cannot run as published: they load `tmp/keys/blank.html`, need two environment variables and a server on port 48635, and write next to themselves instead of `outputs/keys/`. Patch: move the blank page to `scripts/keys/blank.html`, change `attack.mjs:9` and `padtest.mjs:7`, and document the rest at the top as `film/make.sh` does.
- `scripts/study_capacity.py` and `scripts/reels.py` need Helvetica from macOS. State it.
- Published size about 103 MB, 264 files. Largest: `glass_cinema.mp4` 24.9 MB, poster PDF 23.3, poster PNG 4.5, `masks/clock.oas` 4.1, `sheet_with_extras.gbr` 2.9, `clock_drive.glb` 2.8 twice (web and hardware), `horse.oas` 2.7, `snow.oas` 2.7, `diy/review/orientation.png` 2.6.
- Scan at 22:28 for user name, home paths, email, employers and private projects: no hits. No emoji.
- DevLog-000 and DevLog-002 contain working notes about agents, the machine and a second project folder. Decide whether they should be public.

## E. First audit (DevLog-007), checked in the code
Fixed: 2, 4, 5, 6, 7 (moving plates now off in opposite directions), 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, and 3 (`collect_values.py` and `figures.py` now both compare versions). Partly fixed: 1 (see A1). Open: 13 (early numbers, see C).

## F. Checked, no fault found
- One-time pad, 1024 pixels, 8 words: 823,590 pixel pairs, no pixel of Key A used twice, none outside the aperture, no arithmetic error. The same for 1, 2, 4 and 5 words and for 256 pixels. Values come from the cryptographic generator; the ordinary one only shuffles the assignment and never sees the message. A saved key contains nothing that depends on the message.
- File names reach the pages only as text. 300 randomly damaged GIFs, truncated and empty files: no unexpected error. The PNG reader of the key page limits size, checksum and unpacking.
- References to Georgi, Naor and Shamir, Shannon, Malitson, Bernet, Fan and Slocum agree with Crossref.
- No claim of being first was found. Clock drive page, poster and film (contact sheet; sound not heard) are labelled as simulation or design study and agree with the numbers.
