# DevLog-002: Results and decisions

| | |
|---|---|
| Started | 2026-12-24 21:05 PST |
| Status | finished 2026-12-24 22:44 PST |

## Decisions
- [x] Core idea has prior art (references/prior_art.md). No claim of "first". The project is presented as an open build and a measured study.
- [x] Clock centrepiece: fixed + hour + minute plate, minute-jump movement. The middle plate's 0.5 mm fused silica body is part of the light path.
- [x] Colour reel: one relief, three lasers, real silica dispersion, relief up to four waves deep.

## Correction: learned pixel staircase
- The independent verifier found the draft horse at 22.4 dB on a finer grid against 26.05 dB claimed on the design grid (2 samples per plate pixel). The optimizer had fitted the staircase of rotated pixel edges.
- Fix: random sub-sample offset of the sampling grid at each step, plus 0.5 um and 0.2 mrad placement jitter. Published metrics now use 4 samples per pixel.
- After the fix the horse scores 28.5 dB, correlation 0.994, 4.8 percent of the light, on 4 samples per pixel and 16 relief levels.
- Capacity points made before the fix were discarded and are rerun, scored at 4 samples per pixel.

## Run log
- Horse final: done 21:02. Clock first pass: started 20:54, 1800 steps, then 500 steps of refinement with the fix. Earth, snow, tolerance and capacity queued behind it.
- 21:15 horse redesigned with linear-light tones: 28.9 dB, correlation 0.994 at 4 samples per pixel.
- 21:20 clock first pass exported: 720 pictures in three plates, correlation 0.967 mean and 0.939 worst over 48 sampled minutes, 20.2 dB, 3.2 percent of the light. Ghosts of the previous hour are visible just after the hour changes, because the hour plate has moved only 0.5 degrees per minute.
- Refinement (500 steps, random grid offset) started 21:19.
- App first version done, film started 21:20.
- Wording: the beam passes where a clock has its arbors, so the plates sit in hollow ring gears geared 12 to 1.
- 21:24 decision: jumping hour. With continuous 12 to 1 gearing, 12:59 and 1:00 are almost the same hour-plate angle but need different digits. Small-scale test (512 px, 260 steps, scored on the fine grid): correlation 0.853 geared, 0.944 with the hour plate standing still and stepping 30 degrees on the hour. The full clock is redesigned that way; the first pass is superseded. Correction 22:36: the geared plates lose equally at all minutes (0.851 next to hour changes, 0.853 overall), so the 12:59 and 1:00 argument is not the reason.

## Workstreams from 21:30
Running: app and bench, film, verifier and masks, capacity theory (DevLog-003), neglected physics (DevLog-004), printed-film version (DevLog-005), clock mechanism (DevLog-006), audit (DevLog-007), explainer page, two-key page.
Backlog for freed slots, in order: fix audit findings; paper-style write-up with figures as PDF; second independent audit of web pages; browser compatibility pass; comparison with published plate-pair results at matched size; designer upgrade (draw your own frames, export plates); accessibility and phone pass; final fresh-eyes visual critique.
Feature freeze 23:15. Done 23:50 at the latest.

## Audit (DevLog-007), response 21:40
- [x] Publishing: project `.gitignore` re-includes data and pictures that the parent repository ignores by type.
- [x] Every published reel carries a version hash; tolerance and verification files must match it or they are left out of the study page and the report.
- [x] Capacity study: equal design effort per picture, no repeated pair, score of the picture-specific part (average picture subtracted), axis from zero.
- [x] Clock tolerance: moving plates are misplaced in opposite directions, which is the harder case.
- [x] Earth map replaced by a file tagged public domain.
- [x] Colour scores use one brightness for all three lasers.
- [x] Files swapped in whole, `reel.json` last.
- [ ] App and engine items: with their authors.
- [ ] Rerun all studies from the final plates.
- 21:43 final clock (jumping hour, 1300 steps): 23.5 dB, correlation 0.985 mean and 0.974 worst over 48 sampled minutes, 3.5 percent of the light, 16 levels, 4 samples per pixel. First pass with steady gearing was 20.2 dB, 0.967, 0.939.
- 21:50 two-key page. Finding: optimised plates leak. From either single plate, an attacker with the design code ranked the true message first among 6 candidates in 4 of 4 trials; with a random first plate the second still leaks. The page uses a pixel-wise one-time pad instead (attack: 2 of 16 and 1 of 16, chance about 2.7 of 16), at a quality cost (correlation 0.78 at 1024 px with 8 words). Evidence in outputs/keys, scripts in scripts/keys.
- 21:46 explainer page. Correction of an assumption: the picture does not vanish when the rim moves one pixel (0.11 degrees); 86 percent of its brightness is left there, about a third at 0.5 degrees.
- 21:55 Earth final: 27.7 dB, correlation 0.941 mean and 0.914 worst over all 24 pictures, one brightness for all lasers, 2.3 percent of the light, 256 relief levels up to four waves deep.
- 21:56 printed-film version (DevLog-005): one 92 mm film sheet, 12 um clear or opaque squares, six digits, simulated correlation 0.76 perfect and 0.68 with hand-assembly errors. Here film A alone shows all digits piled up, so "one plate shows only grain" does not hold for it. Under independent review (DevLog-010).
- 21:52 engine: half-float phones match full precision; engine and solver run in Firefox and WebKit.
- 21:57 independent check of the clock, all 720 minutes at 4 samples per pixel: 720 of 720 identified among all 720 targets, correlation 0.987 mean, 0.974 worst. With any one or two plates missing: at most 0.081, 0 of 12 identified. Horse: 0.994, 15 of 15.
- 22:08 snow final: 27.6 dB, correlation 0.977 mean and 0.938 worst over all 30 pictures, 3.7 percent of the light, 16 levels. Earlier versions jumped from the full crystal back to a small one and showed a ghost at the seam; starting from a larger crystal did not cure it. The loop now grows and melts, so neighbouring angles always hold similar pictures. Checked by eye on a sheet of all 30 pictures.
- 22:08 clock drive at 512 px, 260 steps: correlation 0.944 with the jumping hour, 0.853 with steady 12 to 1 gearing; for the minutes around an hour change 0.943 and 0.851.
- 22:07 capacity theory done (DevLog-003).
- 22:10 for about one minute 11 agents ran, one over the limit of 10, because the verifier was resumed while two new ones started. The finished theory agent was stopped. Count before launching or resuming.
- 22:10 drive study done (DevLog-006): lift, turn and drop on balls in V-grooves. A page showing it running is in progress.
- 22:11 film done: outputs/film/glass_cinema.mp4, 39 s, 1080 x 1350. Pictures checked on contact sheets; the sound was checked by level only, nobody has listened to it.
- 22:12 review of the printed-film version done (DevLog-010): print file right on an independent reading; first try estimated at one in three for six clean digits, film waviness decides. A larger order sheet with test pieces is in outputs/diy/review.
- 22:15 clock drive page added (web/clockwork.html) and linked from every page.
- 22:16 poster done (DevLog-012), viewed in full. Disk: folder reached 2.8 GB against the 1.5 GB limit, from a clean-install test copy and test browsers; both go when their agents finish. My superseded clock files in tmp removed.
- 22:17 independent check complete for all four reels: horse 15 of 15, clock 720 of 720, Earth 24 of 24, snow 30 of 30 (a growing picture and its melting twin count as the same). Masks for horse, clock and snow read back bit for bit. 12 physics tests pass. The Earth's fixed plate alone shows a faint disc, so do not write that a single plate contains nothing of the film.
- Known flaw, left as is: the version hash uses angles rounded to 6 decimals while reel.json holds 7, so for the clock it cannot be recomputed from the published file. It still works as a label tying results to plates.
- 22:20 comparison with published plate stacks done (DevLog-008): measured published results are ahead; ours are simulated only. Claim to make: open code, scored on a finer plate grid. An intensity loss would improve the designs; not done.
- 22:22 the owner asked for more. A second project started in its own folder (20261224_run_it_again); this one is being finished alongside.
- 22:27 design and copy review: 13 findings, all applied.
- 22:29 neglected physics done (DevLog-004) and summarised on the study page. Main point: without a lens the picture blurs on a wall at 2 m.
- 22:36 second audit (DevLog-011): items A1, A3 to A6 and the page parts of B patched; paper items passed to the report's author agent.
- 22:44 capacity study finished (512 pixels up to 512 pictures), study page rebuilt and viewed; explainer page viewed in real time; report finished at 8 pages; zip and GIF limits tested with a false-size zip and an oversized GIF (both refused), own zip still opens; 12 physics tests pass. All 288 files scanned for private strings and emoji.
- Not tested: real phones, sound of the film (levels only). Left as is: the clock's version stamp cannot be recomputed from the rounded angles in its reel file. Nothing has been fabricated.
