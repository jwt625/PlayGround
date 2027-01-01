# DevLog-017: first focus stacking session, MP-E 65 and tilted module

2026-12-31. Real camera and rail. Manual tilt, module in the wedge, lens near 1x (judged from the field, ring not read).

## TODO
- [x] Connect camera and rail, first remote pictures (4, IMG_0792 to 0795, RAW and JPEG on the card)
- [x] Exposure; range scan and sweep video inside the 900 um limit
- [x] Full-range live view sweep, -11 to +6 mm, his go; rail back at its start
- [x] First stack: 78 pictures, -10.7 to +4.7 mm, 0.2 mm steps, 09:58 to 10:16 with 15 link losses
- [x] Copies (RAW and JPEG) and merge

## Results
| Item | Value | Basis |
|---|---|---|
| Exposure | ISO 100, f/5.6, 1/80 s | brightest channel after white balance: 99.9th percentile at 77 %, 0.01 % clipped |
| Too bright | 1/20 s, same ISO and aperture | 22.6 % clipped |
| Picture | 1.7 to 1.9 s to the card; RAW copy over Wi-Fi about 16 s (first one) | measured |
| Rail direction | positive = toward the sample | image grows about 0.56 % per mm; not confirmed by eye |
| Focus across the picture | about -14.5 um per live view pixel left to right, +1.7 top to bottom | 28 tiles, scan -650 to +900 um |
| Travel for the whole frame | -10.5 to +4.6 mm from the start, 15.1 mm | measured 09:51 with a 17 mm sweep, 527 of 600 tiles; 98 % of them within -9.4 to +3.7 |

## Notes
- f/2.8 against f/5.6 at similar brightness: f/5.6 sharper in all but one measured patch, but the patches are not all in focus. f/4 and f/8 were not tested (he stopped the test pictures, wear and card space).
- Live view frames came at about 6 per second during the sweep, against 16 on the first day.
- The camera dropped the link after about 75 s idle and came back by itself within 25 s.
- A direct plane fit on a short scan comes out too flat; `range_scan.py` fits picture position against rail position instead.
- New: `scripts/range_scan.py`, `scripts/sweep_video.py`, aperture in `POST /set`. Tests on simulated devices pass.

- Link drops: Wi-Fi between router and camera. During a drop 5 of 6 pings unanswered while the router answered all and the camera screen said connected. A keep-awake signal every 15 s (`POST /awake`) did not prevent them. Not known: signal, crowded 2.4 GHz, or the camera itself. USB is the next thing to try.
- After a loss `camera_link.py` waits until the camera has left the network, which makes each pause longer. To shorten.
- About 4 extra pictures on the card, from shots during a drop.
- New: `scripts/stack_run.py` (stack, resume, copy), `scripts/stack_merge.py` (align and merge).

## Feedback from him
- Few pictures: shutter life, aging, finite card. Live view first.
- The first test picture was far too bright; check clipping before showing a frame.
- Hero frame before video.

## First stack, result
- All 78 RAW and JPEG copied (2.35 GB, about 1.9 MB/s). `outputs/hero/hero_stack_78_raw.jpg`, 6024 x 4020, from the RAWs; untoned 16 bit master `merged/stack_raw_78_frames_even.tif`. Tone step: `scripts/stack_tone.py`, strength 8.
- Alignment 0.6 px median, 1.9 px worst at the edge; no step at the rail restart.
- Lighting changed by up to 12 % between pictures; the merge evens it out.
- On R2 (public bucket, blog's wrangler command through its `cflog.sh`): `photos/2026/transceiver_board_focus_stack_78.jpg` and `.tif`.

## Second target: four lanes with EMLs and quartz lenses, zoom changed
- Exposure from live view only: ISO 100, f/4, 1/20 s. Live view 99.9th percentile stayed at or below 253 of 255 over the sweep.
- Live view sweep -9 to +3 mm (`outputs/sweep_video_2026-12-31_105608`). EMLs and lenses in focus between about -5.5 and +3.0 mm.
- Wi-Fi was unusable until the camera was restarted. `camera_link.py` now tries again after 5 s, five times, instead of waiting for the camera to leave the network. `sweep_video.py` returns the rail after an error.
- [x] Stack: 61 pictures at ISO 200, f/5.6, 1/20 s, see the table below

## All scenes of the day
Targets named by him. All at f/5.6; the rest from the logs and `progress.jsonl`.

| Scene | Pictures | Range from the start, step | Exposure | Folder in `outputs/` | Name on R2, `photos/2026/` |
|---|---|---|---|---|---|
| Intel 100G CWDM4 SiPh | 78 | -10.7 to +4.7 mm, 0.2 | ISO 100, 1/80 s | `stack_2026-12-31_095835` | `intel_100g_cwdm4_siph_focus_stack_2026-12-31` |
| 200G FR4 Tx, EMLs and lenses | 61 | -5.8 to +3.2 mm, 0.15 | ISO 200, 1/20 s | `stack_2026-12-31_110127` | `200g_fr4_tx_eml_focus_stack_2026-12-31` |
| 200G FR4 Rx | 75 + 7 retakes | 5.55 mm, 0.075 | ISO 200, 1/20 s | `stack_2026-12-31_115233`, `_120245`, `_rx_combined` | `200g_fr4_rx_focus_stack_2026-12-31` |
| 200G FR4 Tx EML close-up | 75 + 20, 91 used | -2.4 to +2.1 mm, 0.05 | ISO 100, 1/10 s | `stack_2026-12-31_124747`, `_125936`, `_eml_closeup_combined` | `200g_fr4_tx_eml_closeup_focus_stack_2026-12-31` |
| Innolight 400G DR4 | 51 | -3.4 to +6.6 mm, 0.2 | ISO 100, 1/40 s | `stack_2026-12-31_132117` | `innolight_400g_dr4_focus_stack_2026-12-31` |
| Innolight 400G DR4 EML close-up | 71 | -1.5 to +2.0 mm, 0.05 | ISO 100, 1/10 s | `stack_2026-12-31_141834` | `innolight_400g_dr4_eml_closeup_focus_stack_2026-12-31` (70 used) |
| Innolight 400G DR4 Rx close-up | 89 | -3.3 to +1.1 mm, 0.05 | ISO 100, 1/8 s | `stack_2026-12-31_145133` | `innolight_400g_dr4_rx_closeup_focus_stack_2026-12-31` |
| Innolight 800G OSFP PSM8 | 32 + 16 | -4.75 to +7.0 mm, 0.25 | ISO 100, 1/80 s | `stack_2026-12-31_174536`, `_175547`, `_psm8_combined` | `innolight_800g_osfp_psm8_focus_stack_2026-12-31` |
| Innolight 800G OSFP PSM8, second tilt | 50 | -4.8 to +9.9 mm, 0.3 | ISO 100, 1/25 s | `stack_2026-12-31_223747` | `innolight_800g_osfp_psm8_view2_focus_stack_2026-12-31` |

The first two are also on R2 without watermark, as `transceiver_board_focus_stack_78` and `transceiver_eml_quartz_lenses_focus_stack_61`.

## Learned
- **Rail slip:** after a 9.24 mm retreat the count was off by 1.55 mm (same frames matched 1.5 to 1.6 mm apart in two sweeps, no sideways shift). Missed steps or the far end stop, not known which. Since then retreats stay at 5.2 mm or less; those agreed within about 0.05 mm. Check a sweep against an earlier one, or a live frame against a sweep.
- **Exposure:** live view shows gold near white long before the RAW clips. With live view peaking at 250, one RAW reached only 36 % of the range. Set the sweep from live view, then check the first RAW of the stack before the rest.
- **Depth of focus:** the median width of the tile sharpness peaks in the live sweep scales the step. 297 um went with 0.15 mm, 152 with 0.075, 94 with 0.05, 386 with 0.2.
- **Bumps:** the Rx view jumped 13 % sideways during the stack. Every restart now compares a live frame with one from the start and stops if they differ.
- **Link:** several drops per stack, most within a minute or so of connecting, few during steady copying. The cause is still open; a timer or the TCP keepalive in `Link._open` is suspected, untested.
- EXIF orientation flips within a stack when the camera points down; `stack_merge.py --raw` ignores it when files disagree. The JPEG path does not.
- `stack_merge.py --window 4` keeps faint texture that the default 1.5 loses.
- R2 uploads fail with 401 when the hourly login expires during a TIF; a second try works.

## Feedback from him, later in the day
- Copying the previous scene always finishes first; never pause it for the next sweep or stack.
- Merges always go to a subagent.
- Watermark "outside five sigma" on a noncritical part of every picture, file name by product and date (`scripts/stack_watermark.py`).
- Close-ups are not worth it with this lens at f/5.6 ("as blurry as the overview + zoom in"). Overviews by default.
- After a sweep the stack starts at once, with the picture count stated. Clearance beyond +3 mm is asked per scene.

## Aperture test on the DR4 Rx close-up, 17:33
9 pictures (`outputs/aperture_test_2026-12-31_173303`): f/5.6 1/8 s, f/4 1/15 s, f/2.8 1/30 s at -50, 0 and +50 um.
- Fine contrast against f/5.6, median of the 60 sharpest tiles: f/4 1.15, f/2.8 1.06. Coarse contrast at f/2.8 falls to 0.79, with colour fringes. Shutter changed too, so part of it may be vibration.
- Same spot next to the overview: the close-up (3.2 times the magnification) shows a dot pattern the overview does not, little more. Picture: `outputs/hero/aperture_test_chip_overview_f56_f4_f28.png`.
- Use f/4 for a close-up with this lens; fine chip detail needs the Mitutoyo 10x.

## Battery
- Empty at 15:23 after about 5 h of Wi-Fi, 528 stack pictures and about 15 GB copied. Charged for at most 2 h: 50 % at 17:31, 25 % by 17:42, low by 18:14, off at 18:20.
- Level code in `/settings` (libgphoto2 table): 2 = 100 %, 4 = 75, 1 = 50, 5 = 25, 0 = low. Check it before every sweep and stack.

## PSM8 merge
- The plain merge left out-of-focus glow in dark areas. Limiting each spot to pictures near the tilted focus plane removed it. That code is not in `scripts/` yet; a copy is `outputs/session_scripts_2026-12-31/band2.py`.

## Where it stopped, 2026-12-31 about 21:30
Paused by Wentao. The 80D does not turn on since the battery tape test (DevLog-018). The camera program and the job that waited to sweep are stopped, so nothing moves when the camera comes back.

- Pictures that day: 588 logged (575 in stacks, 9 aperture test, 4 first shots). File numbers run from IMG_0792 to 1444, so 653 at most.
- [x] Rx close-up of the 400G DR4 and PSM8 second tilt: done the same evening, see below.
- [ ] Move the `band2.py` method into `scripts/stack_merge.py`.
- [ ] Find the cause of the link drops with the camera idle.
- Helper scripts of the day are in `outputs/session_scripts_2026-12-31/` (local only). They still contain paths to the temporary folder; change those before use.

## Evening, 22:30 to 23:45
The camera started again (how: not recorded here, see DevLog-018). Battery at 50 % throughout, 1 h 15 min.

- **PSM8 second tilt:** 50 pictures, 22:38 to 22:52. Merged with the limit to the tilted focus plane (`outputs/session_scripts_2026-12-31/psm8_view2/`), pink clipped highlights set to white. Top right corner soft: the stack would have had to start near -7 mm or lower. He is fine with it.
- **DR4 Rx close-up:** last 50 files copied, all 89 pictures used (IMG_1287 is not blurred). Sensor dust drew dotted trails through the stack; 39 spots measured and divided out of the RAWs (`session_scripts_2026-12-31/dr4_rx/`). The sensor needs cleaning.
- **Wasted sweep:** started before looking at the first live frame, which was black (light off). Look at the frame first.
- **View shift:** about 38 live view pixels down between the sweep and the stack, cause not known. Nothing moved after that.
- **Both directions** (Wentao: "your sweep and actual acquisition code should both always work for both directions, so the rail movement is never wasted"): `sweep_video.py` and `stack_run.py` start at the end nearest to the rail and stay at the other end. The position is kept in `logs/rail_position.json`, counted from the zero of the scene; `sweep_video.py --zero-here` sets it for a new scene. A move that was cut off makes the next run stop. First real use: the resumed part of this stack, +1.5 to +9.9 mm, also after a second interruption at +6.9 mm. Not yet used on the real rail: a sweep or stack from high to low.
- **Link drops:** 99 separate ones over the day, most 60 to 85 s apart. During drops the camera lost 80 % of pings, the router none. The regular spacing points to a timer, in the camera, the router or `camera_link.py`; not found yet. Next: USB, or a fixed 2.4 GHz channel.
- Copy speed 1.3 MB/s, 1.8 to 1.9 earlier in the day.

## Where the pictures are
All RAW and JPEG files of the stacks were moved to the NAS (1268 files, 19.0 GB, checksums verified 23:45), `photos/20261231_focus_stacks/`, same folder names, with `plan.json`, `progress.jsonl` and, for the combined stacks, `links.txt`. Checksums and state in `logs/to_nas_2026-12-31.jsonl`. To merge again, copy a folder back into `outputs/`. Merged pictures, watermarked pictures and sweeps stay on the Mac.

## Why the DR4 Rx close-up is soft
- The blur is in the single pictures, not from the merge: same fine contrast as the sharpest single frame of one chip area. The tone step cut coarse contrast there to 0.76 of the single frame.
- Diffraction: f/5.6 at about 3x (estimated) acts like about f/24, about 4 pixels. The blur looks wider, about 10 pixels by eye; vibration at 1/8 s is suspected, not tested.
- The viewfinder shows the view at f/2.8 and about 5x, a monitor at full size about 50x.

## Next day
- [ ] Vibration test on a close-up, 4 pictures at one position: f/4 at 1/15 s and 1/125 s, two each, ISO raised for the short ones
- [ ] DR4 Rx picture with more contrast and sharpening, for comparison; nothing online is replaced before he has seen it
- [ ] Sensor cleaning
- [ ] His decision: temp folder of the earlier rig session
