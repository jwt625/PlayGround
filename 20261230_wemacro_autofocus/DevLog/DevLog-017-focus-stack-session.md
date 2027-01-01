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

## 2027-01-01, scene 1: Cisco / Finisar 400G QSFP-DD DR4, alpha unit
Product named by Wentao: alpha unit with CW DFB lasers and silicon photonics; the production unit switched to EML. So do not call the lasers in this picture EMLs.

- Name for files: `cisco_finisar_400g_qsfp_dd_dr4_alpha_focus_stack_2027-01-01`
- Sweeps: `outputs/sweep_video_2027-01-01_100401` (-5 to +8 mm) and `_100648` (+7.8 to +15 mm), joined from the saved frames in `sweep_video_2027-01-01_full_range`. Clearance beyond +3 mm: "clearance plenty".
- Stack: 53 pictures, +14.4 to -6.4 mm, step 0.4 mm, ISO 100, f/5.6, shutter code 88 (1/15 s), folder `outputs/stack_2027-01-01_100810`, 10:08 to 10:24. Median width of the sharpness peaks in the live sweep: 804 um.
- First RAW, at +14.4 mm: green 99.9th percentile at 89 %, 0.0001 % clipped.
- First stack from high to low on the real rail. View within 3 live view pixels of the sweep at the end.
- 23 link drops during the pictures, all recovered; 59 file numbers used for 53 pictures (IMG_1500 to 1558).
- [x] JPEG merge, watermark, on R2 as JPG only. Case rim at top right soft, its focus lies below -6.4 mm; fine with Wentao.
- [ ] RAW merge and 16 bit TIF. 20 RAWs (IMG_1538 to 1558) are only on the SD card.

### Scene 2: same module, second angle
- Name: `cisco_finisar_400g_qsfp_dd_dr4_alpha_view2_focus_stack_2027-01-01`
- Sweep `outputs/sweep_video_2027-01-01_103542`, -5 to +14 mm in one move. Stack `outputs/stack_2027-01-01_103828`: 55 pictures, +13.6 to -8.0 mm, step 0.4 mm, ISO 100, f/5.6, 1/25 s, 10:38 to 10:52, 13 link drops.
- [x] JPEG merge, watermark, on R2 as JPG only. Case rim at upper right soft.
- [ ] RAW merge and 16 bit TIF. RAWs are only on the SD card: do not format it before they are copied and checked.

### Scene 3: Innolight 800G OSFP PSM8, view 3
- Name: `innolight_800g_osfp_psm8_view3_focus_stack_2027-01-01`
- Sweeps `outputs/sweep_video_2027-01-01_105704` (-5 to +3 mm), `_105905` (-12 to -4.8), `_111031` (+2.8 to +16). Steep view: sharp from about -11 to past +15 mm.
- Stack: 74 pictures, -11.6 to +17.6 mm, step 0.4 mm, ISO 100, f/5.6, 1/25 s, in two parts: `outputs/stack_2027-01-01_110027` (37, going up) and `_111206` (37, coming down); joined by links in `stack_2027-01-01_psm8_view3_combined`. 18 link drops.
- The view differs by about 13 px sideways between the two parts; alignment took it out, no trace in the picture.
- [x] JPEG merge, watermark, on R2 as JPG only. No focus plane limit needed. Case wall at far left soft.
- [ ] RAW merge and 16 bit TIF. RAWs (IMG_1620 to 1700) are only on the SD card.

### Learned
- **Step:** in scene 2 the depth of focus at full size is 0.87 mm (median, full width at half maximum; 0.70 for the sharpest 10 % of tiles). Halfway between two pictures 0.4 mm apart, 93 % of the fine contrast is left (89 % for those). 0.4 mm is enough for these overviews at f/5.6.
- **Clearance:** do not ask about it for pluggables with the macro lens (Wentao). Sweep the whole range in one go.
- **No extra sweeps:** the slope from a first sweep predicts the range. Shoot while moving on and check at the end, instead of another sweep without pictures.

### JPEG first (Wentao agreed, 2027-01-01)
- Over Wi-Fi only the JPEGs of a stack, about 1 min instead of 15; RAWs later with the SD card in a USB reader, sizes checked against `progress.jsonl`. This changes "copying the previous scene always finishes first" to its JPEGs.
- Both merges took under 3 min from the JPEGs (`--window 4`, full size, no tone step). Helper scripts: `outputs/session_scripts_2027-01-01/` (local only, with paths to a temporary folder).

### Mitutoyo 10x: CW DFB of the Innolight 800G
Folder `outputs/mitutoyo_dfb_2027-01-01_112942`. Two pictures asked for, 6 taken.

| Files | Setting | Result |
|---|---|---|
| IMG_1702 die, 1703 carrier | ISO 100, 0.8 s, normal shot | sharp, about 10 % of green clipped |
| IMG_1704 die, 1705 carrier | ISO 100, 1/20 s, normal shot | not clipped, smeared by shake, about 20 pixels |
| **IMG_1706 die, 1707 carrier** | ISO 100, 1/8 s, mirror up (live view on) | good: under 0.1 % clipped, small sideways blur left, below about 10 pixels |

- Focus, from his setup: die -28 um, carrier +78 um, so the die surface is about 105 um higher. Carrier pads peak at 76, its lettering at 87 um.
- Exposure: live view brightness was wrong by about 4 stops. Take it from a RAW.
- New: `POST /shoot?live=1` shoots out of running live view, mirror already up. Tests on the simulated camera pass; works on the 80D. Use it for every 10x and close-up picture.
- Not tried: 0.8 s with the mirror up, for the last bit of blur; it would clip with this light.
- On R2, watermarked: `innolight_800g_osfp_psm8_cw_dfb_die_mitutoyo_10x_2027-01-01.jpg` and `..._carrier_mitutoyo_10x_2027-01-01.jpg`. From now on every good Mitutoyo picture goes there (Wentao).

### Mitutoyo 10x: Rx TIA chip, two tiles stitched
- Folder `outputs/mitutoyo_tia_2027-01-01_121618`. Module: the Innolight 800G OSFP PSM8, confirmed by Wentao.
- ISO 100, 1/10 s, mirror up, same for both tiles: green 99.9th percentile 79 to 80 %, 0.05 % clipped. IMG_1709 top, IMG_1710 bottom. IMG_1708 is the 1/15 s exposure test.
- He moved the stage by hand between the tiles. Focus moved from +22 to +67 um; the chip is tilted by about 9 um left to right in tile 1 and 16 um in tile 2. Search at least 50 um either side after a move by hand.
- Overlap 30 %, scale 1.0003, rotation 0.08 degrees, residual 0.9 px median and 2.2 px at the 95th percentile. Result 3719 x 4471.
- `tile.py` in the folder does one tile: refocus, fixed exposure, shoot, copy. `stitch.py` joins two tiles, top and bottom.
- On R2: `innolight_800g_osfp_psm8_rx_tia_mitutoyo_10x_2027-01-01.jpg`.

### Mitutoyo 10x: whole PIC of the Innolight 800G, 21 tiles moved by hand
- Folder `outputs/mitutoyo_pic_2027-01-01_123210`. 12:32 to 13:25, 53 min for 21 tiles (3 columns, 7 rows, zigzag), stage moved by hand, 26 pictures used or kept, plus extra ones left on the card from shots where the link dropped (IMG_1723, 1729, probably 1737).
- ISO 100, 1/10 s, mirror up, the same for all tiles; no clipping above about 0.12 % per colour. Chip 4.8 x 7.4 mm at the calculated 0.537 um per pixel.
- Result: 10811 x 14922 px, cropped to 9648 x 14447 (139 MP). Neighbours overlap 7 to 46 %; misfit 0.7 to 2 px median at the matched points; 16 seams looked at in full size, no steps.
- **Is the hand-moved stage good enough for a focus map? No.** Best focus ran from +19 to +121 um. Within a row it stayed within about 8 to 18 um; from row to row it changed by -18, -22, +10, -44, +31 and about -20 um, with no pattern. Refocus every tile, +/-30 um around the last one, and go on searching past the edge.
- The left quarter of the frame focuses 5 to 10 um further out on nearly every tile, so this is probably the optics, not the chip. Focus on the other three quarters and let the neighbour on the left cover it. Two pictures only where the rest differs by 4 um or more (tiles 5, 6, 21).
- Live view keeps the mirror up, so he cannot use the viewfinder while moving: switch live view off right after every picture. The live dashed frame (`follow.py`) is only for when he asks.
- Shoot only after he says "moved": tile 5 was shot after the view looked steady, and it had moved 0.4 mm.
- The modulators repeat: a weak match can sit one period off (2.4 mm) and bend the whole mosaic. `mosaic.py` joins by the strongest matches first and drops those that disagree.
- No brightness correction between tiles: matching it in the overlaps tinted the gold wires green. Same exposure is enough.
- The link dropped during three shots (tiles 10, 15, 21). `again.sh` repeats only the picture at the focus already found.
- Copy only the JPEGs between tiles (35 s less per pair of pictures); RAWs afterwards with `raws.py`.
- On R2: `innolight_800g_osfp_psm8_pic_mitutoyo_10x_mosaic_2027-01-01.jpg` (45 MB, full size).
