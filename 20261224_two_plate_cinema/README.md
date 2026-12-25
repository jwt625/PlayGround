# Glass Cinema

Films stored in two or three etched glass plates. Laser light passes through all of them; turning one plate against another steps the picture on the wall through a film. The centrepiece is a clock with no hands: one fixed plate, one that jumps 30 degrees on the hour and one that jumps 6 degrees every minute, like the discs of a jumping-hour watch. Together they project the time as digits, one picture for each of the 720 minutes. The plates sit in hollow ring gears, because the beam has to pass where a clock has its arbors.

[![Three etched plates and the time they project](outputs/film/glass_cinema_poster.png)](outputs/film/glass_cinema.mp4)

Film: [`outputs/film/glass_cinema.mp4`](outputs/film/glass_cinema.mp4), 39 s, recorded from the live diffraction engine.

Poster: [`outputs/poster/poster_720_minutes.pdf`](outputs/poster/poster_720_minutes.pdf), 24 x 36 in, all 720 simulated pictures and the three plates that hold them ([preview](outputs/poster/poster_720_minutes.png)).

Everything here is simulated. Nothing has been fabricated.

## Run

```
uv sync
uv run python -m http.server 48640 -d web
```

Open `http://localhost:48640`. The page computes the diffraction pattern live in the browser (WebGL2) from the plate files; it does not play back stored pictures.

| Page | What it does |
|---|---|
| Bench (`index.html`) | Live 3D bench: clock showing your local time, horse, Earth, snow crystal, or your own words |
| How it works (`how.html`) | Six interactive steps from one etched step to a full film |
| Clockwork (`clockwork.html`) | A drive for the clock, running in 3D: lifts, turns and drops each plate into ball seats (design study, not built) |
| Studio (`studio.html`) | Turn your own drawings, GIF or short video into two plates |
| Two keys (`keys.html`) | Split a message into two plates as a one-time pad; a toy, not encryption |
| Study (`study.html`) | Capacity, tolerance, independent check, limits, earlier work |

## Results

Simulated at 4 samples per plate pixel, with 16 relief levels (256 for the Earth). All plates are 1024 x 1024 pixels of 4 um, 4.1 mm across.

| Film | Plates | Pictures | Correlation with target, mean / worst | Light in the picture | Shift that leaves 0.9 |
|---|---|---|---|---|---|
| Clock, 532 nm | 3 | 720 | 0.987 / 0.974 | 3.5 % | about 2.9 um, both moving plates in opposite directions |
| Horse, 532 nm | 2 | 15 | 0.994 / 0.994 | 4.8 % | about 3.5 um |
| Earth, 638 / 532 / 450 nm | 2 | 24 | 0.938 / 0.888 | 2.3 % | about 1.5 um |
| Snow crystal, 532 nm | 2 | 30 | 0.988 / 0.960 | 3.7 % | about 4.2 um |

- Correlation and light are from a second, separately written simulation (`scripts/verify.py`, `outputs/verify/`). It checked every picture. All 720 clock minutes are recognised correctly among all 720 targets.
- With one or two clock plates missing, the best match with the target is 0.07 in 12 sampled minutes: only grain. The Earth is different: its fixed plate alone shows a faint disc, without continents.
- A jumping hour plate works better: 0.944, against 0.853 for plates designed for steady 12 to 1 gearing (512 x 512 pixel test, one run each).
- Optimised plates are not a secret: one plate plus the design code gives the message away. The Two keys page uses a one-time pad for that reason.
- A real one would need a lens before the wall, an evenly lit beam, plates running true to about 2 um and a moving screen against laser grain. A careful build is estimated at correlation 0.95 for the clock, a plain one at 0.83 (`DevLog/DevLog-004-neglected-physics.md`).
- A lift, turn and drop drive that could hold these tolerances is worked out in `DevLog/DevLog-006-clock-mechanism.md`. Its wear life is unknown.

## Build a simple one

`outputs/diy/build_sheet.pdf` describes a version with two printed films and a small red laser that shows six digits. It is designed for hand alignment (tenths of a millimetre). It has been simulated, not built: with guessed hand-assembly errors, all six digits came out right in 33 of 100 simulated tries and at least four in 66. The flatness of the film is the main unknown. The sheet to order, with test pieces, is `outputs/diy/review/sheet_with_extras.gbr`; the independent review is `DevLog/DevLog-010-film-version-review.md`. Unlike the glass plates, one of these films alone already shows a pile of all six digits.

## Rebuild

| Step | Command | Output |
|---|---|---|
| Design a reel (Apple GPU) | `uv run python scripts/make_reel.py clock` | `outputs/clock.npz` |
| Quantise and publish | `uv run python scripts/export_web.py clock` | `web/data/clock/` |
| Independent check | `uv run python scripts/verify.py clock` | `outputs/verify/` |
| Capacity study | `uv run python scripts/study_capacity.py 256 2` | `outputs/study/capacity.jsonl` |
| Tolerance study | `uv run python scripts/study_tolerance.py clock` | `outputs/study/` |
| Study page data | `uv run python scripts/build_study.py` | `web/data/study.json` |
| Lithography masks | `uv run python scripts/export_masks.py` | `outputs/masks/` |
| Poster | `uv run --with reportlab --with uharfbuzz python scripts/poster.py` | `outputs/poster/` |
| Film | `sh film/make.sh` | `outputs/film/` |
| Report | `sh paper/build.sh` | `paper/main.pdf` |
| Physics tests | `uv run pytest scripts/test_physics.py` | |

## Layout

- `scripts/core.py`: wave-optics model and designer. `scripts/reels.py`: target pictures.
- `web/`: static page, no build step. `web/js/engine.js` is the live diffraction engine, `web/js/solver.js` the in-browser designer.
- `DevLog/`: limits, plan, interfaces, results. `references/prior_art.md`: what was done before.

## Earlier work

Selecting pictures by turning one diffractive layer against another, and playing video that way, has been published before (Wei et al. 2022, Fan et al. 2024, Ma et al. 2026). See `references/prior_art.md`.

## Credits

- Horse: Eadweard Muybridge, Animal Locomotion, plate 626, 1887. Public domain, via Wikimedia Commons.
- Earth: NASA Blue Marble 2002, image by Reto Stockli, enhancements by Robert Simmon, NASA Goddard Space Flight Center. Public domain, via Wikimedia Commons (File:Blue Marble 2002.png).
- Snow crystal: cellular automaton after C. A. Reiter, Chaos, Solitons and Fractals 23, 1111 (2005), https://doi.org/10.1016/s0960-0779(04)00374-1.
- three.js, MIT licence, in `web/vendor/`.
