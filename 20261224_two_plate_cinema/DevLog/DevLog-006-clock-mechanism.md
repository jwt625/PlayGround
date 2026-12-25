# DevLog-006: Clock mechanism

| | |
|---|---|
| Started | 2026-12-24 21:32 PST |
| Status | design study complete. Nothing has been built or measured |
| Owner of | `hardware/` |

## Result
A lift, turn and drop drive. Each moving plate sits on three 1 mm ceramic balls in V-grooves, 12 grooves for the hour plate and 60 for the minute plate. To move, the plate is lifted off, turned by an ordinary gear on an ordinary bearing, and dropped into the next grooves. The bearing is out of the position chain once the plate is seated.

On paper it reaches the alignment the clock needs, even with ordinary 1 um grooves. The open risk is wear and dust at 525 600 seatings a year, for which no test data was found.

## What the optics allow
From `outputs/study/tolerance_clock.json` (clock plates version 279db83a43b8f1fc, both moving plates displaced in opposite directions) and `hardware/out/seat_effect.json` (16 minutes, 2 samples per pixel, processor only).

| Case | Correlation |
|---|---|
| No error | 0.985 |
| Both plates off sideways, opposite ways | 0.90 at 2.9 um each |
| Both plates turned, opposite ways | 0.90 at 1.9 mrad each |
| One plate off by 3 um | 0.957 hour, 0.959 minute |
| Random seat error 0.3 um rms per ball | mean 0.984, worst of 32 draws 0.973 |
| Random seat error 1 um rms per ball | mean 0.975, worst of 32 draws 0.946 |
| Random seat error 2 um rms per ball | mean 0.940, worst of 32 draws 0.845 |

Correlation is not legibility: a wrong minute still scores about 0.42 to 0.44 against the target because digits are shared. The brief's 2 um and 1 mrad came from the two-plate horse; the clock is more forgiving.

## Which bearing or detent reaches it
Limit: about 2.9 um sideways, 1.9 mrad. Access date for all sources 2026-12-24.

| Option | Published figure | Source | Verdict |
|---|---|---|---|
| Thin ball bearing, 30 x 37 x 4 mm | Inner ring runout 13, 8, 4 um in class P0, P6, P5; radial play 5 to 20 um (CN), 1 to 11 um (C2) | [1] | Fails as the locating element: play alone uses up the limit. Good enough to turn a lifted plate |
| Preloaded angular contact pair | N/A, no figure looked up for this size | N/A | Removes play, not ring runout. Runout that repeats could be mapped |
| Hirth coupling | Repeat accuracy under 1 um, indexing within 2 arc seconds, self-centring | [2] | Reaches it. Many teeth average errors, but wants high clamping force and is hard to keep clean |
| Three balls in V-grooves | 50 nm over a few dozen cycles, then approaching the groove surface finish; sigma 100 nm or less after up to 50 wear-in cycles | [3], [4] | Reaches it with the least force. Chosen |
| Steel ball on steel groove | Worsens to about 10 um after several hundred heavily loaded cycles, with fret marks | [3] | Ruled out: that is less than one day of minutes |
| Flexure | N/A | N/A | No full turn, so only useful for the lifting motion |
| Air bearing stage, 20 mm aperture | Error motion under 0.25 um radial, 0.1 um axial, 3.4 urad tilt | [5] | Reaches it, but 200 mm wide, needs clean air, and two would have to be nested |
| Piezo ring stage | Repeatability 210 urad, ball bearings, permitted push force 1 N; no runout published | [6] | Angle is fine. Sideways N/A, and its ball bearing is the weak point |

Why not simply use a bearing: angle is easy here, sideways position is not. 1 mrad at the edge of a 4.1 mm aperture is 2 um.

## Error budget
Geometry: three balls on a 24 mm circle. A random error e per ball gives about 1.16 e sideways (rms) and e / 20.8 mm in rotation. The minute plate hangs 6.5 mm below its seats, so seat tilt adds some: 1.31 e.

| Contribution, um rms sideways | Hour | Minute | Basis |
|---|---|---|---|
| Seats, 1 um grooves, no calibration | 1.16 | 1.31 | Calculated; 1 um is an assumed grinding result |
| Seats, 0.3 um left after calibration | 0.35 | 0.39 | Calculated; 0.3 um assumed, sources report 0.05 to 0.1 um repeatability |
| Alignment left after glueing and clamping | 1.0 | 1.0 | Assumption |
| Bridge plate 2 K warmer on one side | 0 | 0.86 | First-order estimate |
| **Total, ordinary grooves** | **1.5** | **1.9** | Root of summed squares |
| **Total, calibrated** | **1.1** | **1.4** | |

Rotation from 1 um seats is 0.05 mrad, about 40 times below the limit. The last two steps of the budget are guesses that only a build can replace. 1.9 um rms against a 2.9 um limit is not a wide margin: some minutes will be visibly weaker.

### Calibration trick
Seat errors that repeat can be designed into the plates, because each of the 720 pictures has its own known pair of poses. It requires:
1. Finished, worn-in mechanism first, plates last. The plates then fit only that mechanism.
2. Measuring sideways position and rotation at all 12 + 60 seats to about 0.3 um, for example with marked dummy plates under a microscope.
3. Seat repeatability well below the correction, and the same balls in the same grooves: the cell must keep its orientation, which the drive guarantees.
4. Fine placement of the real plates on their cells against the same marks.
5. A redesign with those 720 poses as input. This was not run here. It is not needed at 1 um; it is what would rescue 2 um grooves.

Wear, dirt and heat are not repeatable and cannot be designed in.

## Concept in numbers
| Item | Value |
|---|---|
| Plates | Silica, 0.5 mm thick, 10 mm diameter fixed and minute, 16 mm hour so its rim can be glued clear of its neighbours; gaps 0.05 mm |
| Seats | 12 and 60 radial V-grooves, 90 degrees, 0.45 mm deep, 440C steel; 1 mm silicon nitride balls |
| Hold-down | Three 2 x 1 mm magnets per cell above the steel ring, 0.91 N in total (calculated, remanence 1.3 T assumed, upper value). No spring touches a seated cell |
| Contact | 0.21 N per contact, 1.42 GPa peak, 8.5 um contact radius |
| Turning | Module 0.3, 132 to 22 teeth. 6 degrees is 2 full steps, 30 degrees is 10 full steps of a 20-step motor. No Geneva wheel: grooves locate, gears only deliver |
| Delivery error | 5.2 mrad from step accuracy + 3.3 mrad from backlash = 0.13 mm at the drive pins, clearance 0.25 mm |
| Lifting | One cam ring for both plates, internal gear 198 to 22 teeth, 40 degrees per motor turn. Minute plate rises 0.40 mm, then 0.70 mm while the hour plate rises 0.40 mm |
| Order | Up: minute first, hour second. Down: hour first, minute second. The plates never close below their 0.05 mm gap |
| Time | About 0.40 s per minute step, 0.85 s on the hour (chosen motor speeds, not measured). The picture is wrong during that time; blank the laser |
| Lift torque | 3.4 mNm peak at the motor against 6 mNm holding torque; pin friction 0.12 assumed. Running torque at speed not checked |
| Inertia | Minute gear and cell 7300 g mm2, hour 6800 g mm2; 0.13 mNm peak turning torque |
| Landing | 8.5 mm/s, 0.24 uJ |
| Wear cycles per year | Minute plate 525 600 seatings, every ball lands each time, each groove 26 280; hour plate 8760; cam 525 600 strokes |
| Heat, +10 K all over | Gaps change by 0.2 and 0.6 um, irrelevant. Seat and cell share one axis, so centres stay put |
| Dust | 1 um of debris on one groove flank shifts the plate about 0.5 um. Windows, cover, no grease near the seats; the cam and guide bushes are below the base plate or outside the gears |

Alignment: glue each moving plate to its cell while stepping it through its own seats under a microscope until it runs true. Then shift the fixed-plate hub and the bridge plate (0.2 to 0.3 mm of clearance at the screws) until all three axes agree, using the picture itself as the gauge.

## CAD and checks
Run from `hardware/` with `uv sync`:

| Command | Result |
|---|---|
| `uv run python scripts/check.py` | 106 parts, 9 positions, up to 389 near pairs each: no overlap above 0.0001 mm3. Two control positions with a ball between grooves are flagged. Every part is in contact with a chain of parts ending at the base |
| `uv run python scripts/assembly.py` | Every group slides in along the beam from 40 mm away in assembly order without touching. A wrong order is flagged |
| `uv run python scripts/budget.py` | `out/budget.json` |
| `uv run --project .. python scripts/seat_effect.py` | `out/seat_effect.json` |
| `uv run python scripts/export.py` | `clock_drive.glb` 2.8 MB, STEP, `motion.json`; GLB and motion table are also copied to `web/data/clockwork/` |
| `uv run python scripts/drawing.py` | `section.svg`, `section_posts.svg`, `section_centre.svg`, `seat_detail.svg` |
| `scripts/render_blender.py` in Blender | `exploded.jpg`, `assembled.jpg`, `inside.jpg` |

The raw STEP file is 24 MB and kept out of git; `clock_drive_step.zip` holds it. The GLB is grouped by motion (hour cell, hour carrier, cam and so on), so a page can animate it with `motion.json`.

### Page: `web/clockwork.html`
Own files: `web/clockwork.html`, `web/js/clockwork.js`, `web/css/clockwork.css`, `web/data/clockwork/`; uses `css/style.css` and `js/engine.js`. Added from three@0.169.0 (MIT): `web/vendor/three/loaders/GLTFLoader.js`, `web/vendor/three/utils/BufferGeometryUtils.js`.
- [x] Minute and hour steps, one-step slider, local time, laser off while a plate is in the air, live wall picture, take-apart slider, cut, part names, budget and verdict.
- [x] Group positions in the page agree with the CAD placement to better than 0.0001 mm in four states of a step (minute rising, minute turning, both turning, hour seated).
- [x] Chromium and WebKit, 1280 and 390 px, no errors, no outside requests, no sideways overflow at 390 px.
- [x] Firefox at 1280 px: page and wall picture shown, 3D picture correct when read back from the canvas. Its headless screenshot leaves the 3D canvas black, so the composited view was not seen; controls were not exercised there.
- [ ] Not tested on a real phone.

### Faults found and fixed
- Grooves were first cut beside the ring, so balls sank into solid steel. Found by the overlap check.
- Minute cam track was 60 degrees out of phase with its pins. Same check.
- Lift motor screw heads ran into the thrust washer. Same check.
- With 3 mm magnets and a sliding cam support the lift motor needed 8.1 mNm of its 6 mNm. Now 2 mm magnets and a ball thrust ring.
- The pinion could not pass the elevator ring during assembly. Both elevator rings now have a notch.
- Lift screw heads could have pulled through their clearance holes. Heads enlarged, screws moved outward.

### Not modelled
Home sensors for the two gears and the cam (required: after a power cut the clock must find its hour), wiring, electronics, laser, collimator, threads, fillets, glue. Screws are plain cylinders in holes of the same size. No stress, vibration or running-torque analysis. The drawing has no manufacturing tolerances.

## Bill of materials
Part numbers only where read on the maker's sheet or seller's page. Prices N/A except where a page showed one.

| Part | Qty | Part number | Source, price |
|---|---|---|---|
| Turning motor, 10 mm, 20 steps, 1.6 mNm, 1.2 mm shaft, M5.5 x 0.5 nose | 2 | FAULHABER AM1020 series; winding not chosen | [7], N/A |
| Lift motor, 15 mm, 24 steps, 6 mNm, 1.5 mm shaft, four M1.6 holes | 1 | FAULHABER AM1524 series; winding not chosen | [8], N/A |
| Bearing 30 x 37 x 4 mm, 440C | 2 | SMB Bearings S6706ZZ | [1], N/A |
| Silicon nitride ball, 1 mm, grade 5 | 6 | Product group SI3N4BALLSMETRIC/RVH, no size-specific number shown | [9], from 6.24 GBP + VAT per pack |
| Magnet 2 x 1 mm, NdFeB | 6 | N/A | N/A |
| Steel ball 1 mm, thrust ring | 24 | N/A | N/A |
| Window 12.7 mm, 2 mm thick, coated for 532 nm | 2 | N/A | N/A |
| Guide bush 3 x 5 x 5 mm | 6 | N/A | N/A |
| Compression spring, about 0.4 N | 6 | N/A | N/A |
| Screws M1.6, M2, M3 | 19 | Standard sizes | N/A |
| Groove rings, 440C, hardened, ground | 2 | Made to drawing | N/A |
| Cells and hub (titanium), gears, elevators, cam, plates, posts, legs, pins, shoulder screws, cover | set | Made to drawing | N/A |

## Verdict
- Would work in principle, and the position chain is sound: turning accuracy does not matter, bearing runout does not matter.
- Service life is unknown, and no lifetime is claimed: the best published coupling data found covers dozens to hundreds of cycles, not half a million.
- Hard parts, in order: seat wear and debris, glueing three plates to a common axis within about 1 um, grinding 60 equal grooves on a 24 mm circle.
- First thing to build: one minute seat, no optics, a million drops with a displacement gauge.

## Sources
1. SMB Bearings, S6706ZZ data sheet: https://www.smbbearings.com/firebrick/ckeditor/plugins/upload/Uploads/Documents/bearingpdfs/S6706ZZ-stainless-steel-thin-section-bearing-30x27x4mm.pdf
2. Voith, Hirth couplings brochure VT0648: https://d15nmabv5huvcn.cloudfront.net/asset/180128162393/document_puurl1uu2579b33orlve0j6h37/vt0648-english.pdf
3. A. Slocum, Kinematic couplings: a review of design principles and applications, Int. J. Machine Tools and Manufacture 50, 310 (2010), author's manuscript: http://hdl.handle.net/1721.1/69013
4. S. Zelenika and S. Flechsig, Kinematic couplings for synchrotron radiation instrumentation, MEDSI 2002: https://www3.aps.anl.gov/News/Conferences/2002/medsi02/papers/MED004.pdf
5. Aerotech, ABRS data sheet (ABRS-200MP): https://de.aerotech.com/wp-content/uploads/2020/10/ABRS-Data-Sheet-D20250225.pdf
6. PI, U-624 data sheet: https://a.storyblok.com/f/290156928914344/8be4af575d/u-624-datasheet-en.pdf
7. FAULHABER, AM1020 data sheet, edition 2020-02-18: https://confluence.slac.stanford.edu/download/attachments/337060432/AM1020.pdf?api=v2
8. FAULHABER, AM1524 data sheet: https://www.faulhaber.com/fileadmin/Import/Media/EN_AM1524_FPS.pdf
9. Henderson Bearings, silicon nitride balls: https://hendersonbearings.co.uk/silicon-nitride-si3n4-grade-5-metric-balls-faster-harder-rounder-1mm-10mm.html

## Log
- 21:32 started, sources read, geometry fixed around a common 30 x 37 x 4 mm bearing.
- 21:45 first overlap run, faults above fixed by 21:50. All 9 positions clear.
- 21:58 assembly check clear.
- 22:04 clock tolerance data and seat simulation in.
- 22:08 asked to run one process at a time at low priority; done from then on.
- 22:21 page `web/clockwork.html` done and tested.
