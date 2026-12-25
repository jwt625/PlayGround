# DevLog-012: Poster

| | |
|---|---|
| Started | 2026-12-24 22:08 PST |
| Status | done |
| Files | `scripts/poster.py`, `outputs/poster/poster_720_minutes.pdf`, `outputs/poster/poster_720_minutes.png` |

## Regenerate
`uv run --with reportlab --with uharfbuzz python scripts/poster.py`
- Needs poppler (`pdftoppm`) for the preview, and Inter Regular and SemiBold: found through TeX Live, or `--font-dir DIR` with `Inter-Regular` and `Inter-SemiBold` as OTF or TTF.
- The first run computes the pictures (35.5 s on the Apple GPU) and caches them in `tmp/poster_frames_<reel version>.npz` (80 MB, not published, safe to delete). A new reel version makes a new cache.

## Composition
- [x] Four low-resolution sketches compared: portrait dial with a row of plates; 12 columns by 60 rows; landscape dial with a column of plates; 24 columns by 30 rows. The grids read like a timetable and leave the plates small or the sheet unbalanced. Chosen: portrait dial, because a picture's direction is the turn of the minute plate.
- 24 x 36 in, black, 3.175 mm bleed; trim, bleed and crop boxes set.
- Dial: the direction of a picture is the angle of the minute plate from `reel.json`, drawn clockwise from the top. The ring is the hour, 12 innermost, 11 outermost. Pictures on the left half are turned by 180 degrees to stay upright.
- Picture width grows evenly from 12.4 mm to 22.3 mm, ring by ring. Size carries no data.
- Plates: relief maps from the PNG files, 1024 x 1024 pixels, inside the clear aperture, lighter = higher relief, no contrast change.
- Green is used only for light, grey only for glass and text.

## Brightness
- One exposure for all 720 pictures: full brightness = 1.2 x `white` of `reel.json`; 0.96 percent of the samples (before averaging for print) are above it. Display gamma 2.2. No background subtraction: the faint rectangles are the simulated stray light in the picture window.
- Colour (30, 255, 60) sRGB, the same screen colour for 532 nm as in the web app. The true laser colour is outside sRGB, and paper will look duller than a screen.
- The top 10 and bottom 8 of the 96 rows of the picture window, which hold no digits, are cropped.

## Simulation and checks
- `scripts/core.py` model, plates and angles as exported, 4 samples per plate pixel, wall sampled at a quarter of lambda/D, averaged to half for print (589 pixels per inch in the inner ring, 327 in the outer).
- All 720 pictures correlate best with their own target among all 720 targets; correlation 0.986 mean, 0.975 worst.
- All numbers on the sheet are read or computed from `reel.json`.

## Rounds
1. Two-digit hours ran together; title too weak; digits a little dark. Gap between rings from 5 to 13 percent of the picture width, exposure from 1.4 to 1.2 x white, large title, three facts per column.
2. Uneven letter spacing. First blamed on the PDF library's shaping, replaced by own kerning; no change.
3. Real cause: side bearings written as zero in the OTF to TrueType conversion. Fixed; text edges now sit on the margin.

## Font
Inter 4.000, SIL Open Font License 1.1 (from the font's own licence record), which permits embedding. Both weights are embedded as subsets. The digits in the dial are light, not type; their target pictures were set in Helvetica.
