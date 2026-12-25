# DevLog-010: Film version, sceptical review

| | |
|---|---|
| Written | 2026-12-24 22:15 PST |
| Status | review done, extra test pieces drawn and read back. Nothing built or measured. |
| Files | `scripts/diy_review.py` (numpy, own Gerber parser and far field), `outputs/diy/review/` |

## Verdict
- Files and optics are right. The Gerber file, read with separate code, gives 1 to 6, upright, above the spot, when film B turns counterclockwise seen from the laser.
- Likely first try (judgement, not a measurement): something digit-like on the wall about 85 percent; most digits readable about 65 percent; all six clean about one in three. In a dark room, grainy, with 4 the ugliest digit.
- The unknown that decides it is film waviness over 3 mm. No published value found for this film.
- Order the sheet with the extra pieces, not the plain one: same minimum charge on the 2018 list.

**Check first**
1. Before cutting: blank film in the focused beam. Bright core of the spot at 3 m under 6 mm: go. Over about 13 mm: find another area or use oil.
2. Under a loupe: lone 12 um clear squares open, 12 um lines separate, background around the window black (polarity).
3. The one-film F: upright, unmirrored, above the spot. If F works and the digits do not, the fault is in stacking, not in film or laser.

## 1. Orientation (`check.json`, `orientation.png`)
| Assembly | What the wall shows above the spot | How to notice |
|---|---|---|
| As instructed | 1 2 3 4 5 6 | |
| B turned clockwise | 1 6 5 4 3 2, all clean | Arrow and digit disagree |
| B set upside down | Clean, three digits off (arrow at 4 shows 4) | Arrow; harmless |
| Whole stack upside down | Exactly the same, 1 to 6 upright | Cannot be noticed, does not matter |
| B face flipped | Garbled overlays; one of them passes for a 6, others resemble 3 | **Ring pattern still looks perfect.** Only the lettering on B tells |
| A face flipped | Garbled and mirrored | Lettering on A |
| Whole stack back to front | Clean but mirrored; turning sense reversed | Lettering, mirrored 2 and 5 |
| Both films plotted as negatives | Garbled; 4.2 times more light, central peak 20 times higher | Large clear disc round the window |

- 6 and 9: the copy below the spot at position 6 is a perfect 9. The set stops at 6, so the rule is enough: read only above the spot, a 9 is never right.
- With the stack back to front, the copy of 3 below the spot looks like a correct 3. Test orientation with 2 or 5, not with 3 or 1.
- Emulsion side does not matter as long as the lettering reads correctly from the laser: it only changes the gap, and gaps up to 3 mm change nothing (below). Mirrored plotting is also harmless: turn the film over.
- Geometry confirmed: frame centre 48.2 mm above the spot at 3 m, frame 40.6 x 55.9 mm.

**Build sheet, suggested changes**
- Step 2: replace "if the spot clearly smears" by the 6 mm and 13 mm numbers.
- Step 5: say that the ring pattern does not reveal a flipped film B; check the lettering.
- Step 6: "read above the spot only; the 9 below it is the copy of 6".
- Ask for "positive, right reading; drawn = opaque" and check the proof: background clear, central disc black.

## 2. Attacking the assumptions
Scores: correlation of the slightly blurred wall with the drawn digit (0.88 when perfect), and how many of the six are named correctly out of nine possible digits. The blur makes these values higher than those in DevLog-005.

| Attack | Result | Judgement |
|---|---|---|
| Elliptical diode beam, 9 x 28 degrees, 4 / 6 / 8 mm lens | 0.65 / 0.78 / 0.85, 6 of 6 | Survives. Strokes break up with short lenses; turning the laser 90 degrees changes which parts are missing |
| Astigmatism 6 um | 0.88 | No issue |
| Focus off by 0.33 / 1 dioptre | 0.85 / 0.66, 6 of 6 | Forgiving |
| Gap 0.3 / 1 / 3 / 7 mm | 0.88 / 0.88 / 0.88 / 0.84 | Films need not touch |
| Reflections between films, 0.5 to 10 fringes (6 percent per face pair) | 0.88 | Newton rings are cosmetic |
| Sideways 100 um | 0.84 | Fine by hand |
| Waviness, smooth, both films together, 0.1 / 0.2 / 0.3 waves rms | 0.85 / 0.75 / 0.67; 6 / 6 / 5 to 6 | Good up to 0.2 |
| 0.5 / 0.7 / 1.0 waves rms | 0.52 / 0.42 / 0.25; 4 to 6 / 3 to 6 / 1 to 3 | Fails between 0.5 and 1 |

- **Waviness.** Published value at 3 mm scale: N/A. Two indirect hints. T. G. Walker, Am. J. Phys. 67, 783 (1999) got recognisable pictures from laser-printed overhead transparencies 1 inch across, and saw speckle that he blames on the poor optical quality of the film: encouraging, since our window is 8 times smaller. A 1976 VLA optical-processor memo on film quality (VLAOP 761026; read only through a search extract, the site refused the download) says liquid gates are the standard cure for thickness errors and cannot cure birefringence in polyester.
- **Birefringence.** A uniform retarder does nothing visible here: each polarization makes the same digit in the same place. Only its variation across 3 mm counts. Measurements on overhead transparencies (arXiv physics/0702225) find areas of 10 to 30 mm uniform enough for wave plates. Minor risk.
- **Oil cure.** Polyester 1.65 against mineral oil about 1.47 leaves 28 percent of the thickness error. Sandwich: glass, oil, film A, oil, film B, oil, glass. B still slides. Oil also removes the reflections. Glass from a picture frame and baby oil are enough; try it on a scrap first, its effect on the emulsion is untested. No water or alcohol.
- **Choosing an area** helps for a blank sheet but not for a printed one: the window is where it is. That is why several copies on the sheet are worth more than one good one.
- **A smaller window** reduces waviness quickly but costs detail: a 1.5 mm beam already breaks strokes.
- **Opaque density, dot gain.** DevLog-005 covers density 1 and more and +-3 um; I agree that neither is critical. Lone 12 um squares sit exactly on the limit of the USD 55 grade. If the loupe shows them closed, digits survive (0.74 in DevLog-005) but dimmer.
- **Brightness.** 1.3 lux on the strokes at 3 m, 3 at 2 m, 12 at 1 m, if the full 1 mW enters the window; with the beams above 10 to 40 percent is lost before the film. Ordinary room light is of the order of 100 lux, so at 3 m the digits add about 1 percent: invisible. First test at 1 m in a dim room, refocused; the digit frame is then 19 mm tall and 9 times brighter.
- **Speckle.** Grain about 0.6 mm at 3 m, below what the eye separates from 3 m away. Coarse from close up. Step back.
- **Laser.** The product page gives 1 mrad divergence, 3 mm at 3 m. The strokes are about 6 mm wide there, so that is acceptable but not sharp. Beam profile and mode: N/A.

**Random first tries** (`mixture.json`, `mixture.png`; 100 draws; every spread is my guess: waviness median 0.3 waves with one sigma from 0.13 to 0.67, 80 um and 1.5 degrees rms, elliptical beam 0.25 mm rms off centre, 0.2 dioptre rms)

| | All six right | At least four | At most one |
|---|---|---|---|
| Films in air | 33 % | 66 % | 13 % |
| Same, with oil and glass | 62 % | 98 % | 1 % |

A strict nine-way matcher, so a person who knows the order will do better. The percentages move with the waviness guess; the gain from oil is the robust part.

## 3. Extra pieces on the same sheet
- `sheet_with_extras.gbr`: original sheet unchanged plus extras, 252 x 106 mm. With the vendor's half inch border 56 square inches, inside the 100 covered by the minimum charge.
- `extra_pieces.gbr`: extras only, same coordinates. Previews: `cell_preview.png`, `test_strip_preview.png`.
- Readback with my parser: 8 windows, 0 wrong um2; original part unchanged on a 20 um raster; gerbonara opens both files and finds the same extent.

| Piece | Centre, mm from sheet centre | Use |
|---|---|---|
| Pair at 18 um, window 4.6 mm | A 73, 23; B 119, 23 | Fallback if 12 um fails. Same design enlarged 1.5 times, picture two thirds as big, 1.5 times more placement tolerance. Reads 6 of 6 with a 3 mm beam (0.73) and with 1.6 x 5.1 mm (0.59 to 0.64); 5 of 6 with 1.1 x 3.4 mm |
| Bearing pair | A 176, 16; B 169, -37 | For a 61808 ball bearing, 40 x 52 x 7 mm. Cut B on the outer circle (42.5 mm), centre its 40 mm circle on the bore, tape to the inner ring. Centre the 52 mm circle of A on the outer ring, same side, card strips as spacers. Up to 3 mm of gap is free, 7 mm is tolerable |
| Test strip, 92 x 46 mm | lower left corner 50, -46 | below |

Test strip, all windows 3 mm, black surround:
- **F 12, F 24, F 48**: one-film pictures of an F with 12, 24 and 48 um squares, all in the same place, 11 mm above the spot at 3 m, 14 mm tall (`test_f_wall.png`). Checks laser, focus, polarity and mirroring without a second film. Contrast 34, 26, 21. F 48 good and F 12 bad: plotter resolution. All bad: film or laser. F 48 also shows repeats further out; that is normal.
- **OPEN**: clear round window. The spot through it is the smear that every stroke will get.
- **FRINGES**: clear 10 mm field with 1 mm ticks. Defocus the laser, reflect it off the film at a small angle onto a white card. Front and back reflections make fringes; one fringe is 0.2 um of thickness, or 0.2 waves in transmission. Straight, even fringes are a wedge and harmless. Aim for less than 3 fringes of bending within 3 mm. Needs a laser coherent over about 0.6 mm, likely but not certain; no fringes at all means no answer, not flat film.
- **24 to 200, 24H**: line gratings, half clear, vertical, 24H horizontal. First spots of the 24 um one lie 81 mm from the centre at 3 m. The second-order spot should be missing; second over first in brightness is 0.07 for 1 um growth per edge, 0.25 for 2 um, 0.5 for 3 um at 24 um pitch.
- **STAR**: 36 pairs. Lines are 12, 25 and 50 um wide at 0.14, 0.29 and 0.57 mm from the centre; the grey blob shows the real resolution, an oval blob shows different x and y resolution.
- **clear 12 / 18 / 24, dark 12 / 18, chequer 12**: lone squares every 60 um, for the loupe.

## 4. Vendor facts at the source, 2026-12-24
| Claim | Found |
|---|---|
| FineLine, 25,400 dpi, 12 um, USD 55 up to 100 square inches | Confirmed. The 2018-11-19 list is still the one linked |
| Not mentioned in DevLog-005 | A half inch border is added on all sides before charging: the plain sheet counts as 21 square inches. Dark pads under 10 um best effort only |
| Safer grade | 40,640 dpi, 8 um, USD 95. Worth it if 12 um squares matter; the 18 um pair is the free alternative |
| Formats | Plotter-ready Gerber free; GDSII, PNG and others USD 25 per file. Send only the Gerber file |
| Polarity, emulsion side, line width tolerance, flatness | Not on the FineLine pages: ask |
| JD Photo Data | Grades confirmed (12 um at 40k, 5 um at 50k dpi). USD 74.48 for 4 x 4 inch, 87.78 for 9 x 12 inch, which holds the sheet with extras. Their "positive (clearfield)" = drawn opaque, as needed. They send a proof |
| University of Illinois chrome mask | USD 165 academic, 325 industry, 1 um, GDSII or CIF: confirmed. Orders from December 16 are filled in January 2027. Writable area N/A |
| Picotronic LFD650-1-3 | EUR 16.72 plus VAT and shipping, 3 mm, Class 2, adjustable focus: confirmed. Divergence 1 mrad is stated |

## Corrections to DevLog-005
- "Suggested: ball bearing" with films touching is stricter than needed; 1 to 3 mm of gap costs nothing.
- "Read right" there chooses among six digits only. Among nine, errors start at 0.2 to 0.3 waves instead of beyond 0.5.
- The beam-shape gap listed as weak point 3 is now simulated: not a killer.
