# DevLog-005: Film version (two clear-or-opaque films, a pointer and a wall)

| | |
|---|---|
| Started | 2026-12-24 21:32 PST |
| Status | design, checks and print files done; corrected 2026-12-24 22:15 PST after the review in DevLog-010. Not built, not tested. |

- [x] Vendor and laser-safety research
- [x] Binary design with placement errors, trade-off table
- [x] Check on a finer grid with assembly and plotter errors
- [x] Print files with readback, build sheet
- [x] Independent review, build sheet corrected
- [ ] Order film, measure film waviness, build

## Recipe
- One 92 x 92 mm film sheet with two identical pairs. 12 um squares, 256 across: a 3.07 mm window, about the opening of the laser, so no beam expander and no lens. The laser's focus screw is set to focus on the wall.
- Six digits, film B turned by 60 degrees per digit. Both films are read from the laser side, no mirroring; film thickness between the layers does not matter.
- Files: `outputs/diy/print/` (Gerber, GDSII, 1-bit PNG at 25,400 dpi, readback.json), `outputs/diy/build_sheet.html` and `.pdf`.
- Scripts: `diy_design.py` (sweep, final), `diy_verify.py`, `diy_export.py`.

## Corrections after the review (DevLog-010)
- Order `outputs/diy/review/sheet_with_extras.gbr` (252 x 106 mm), not the plain sheet, after a fresh quote. FineLine adds a half inch border before charging: 56 square inches, the plain sheet 21; both under the 100 of the minimum charge. My reader finds the four original windows unchanged in it (0 wrong um2).
- The ring and spoke patterns look the same when film B is flipped. Only the lettering shows it. A flipped film gives garbled digits.
- Read above the spot only: the copy below position 6 is a clean 9.
- "Read right" below chooses among six digits. Among nine, errors start at 0.2 to 0.3 waves rms of film waviness, not beyond 0.5.
- Beam shape is now simulated there: elliptical beams keep 6 of 6 digits, with broken strokes for short lenses.
- Films need not touch: up to 3 mm of gap costs nothing, so a bearing is easier than first written.
- Blank-film check: checked against the review's data (waviness of both films together, 70 random cases). Core under 6 mm at 3 m: 15 cases, 14 with all six digits right, one with five. 6 to 13 mm: 19 cases, four to six right. Over 13 mm: 36 cases, none to six right; fine ripple can still work there, so 13 mm is on the safe side. "Core" = circle holding 80 percent of the light near the axis. The data is for two films, so the check needs two blank layers; one layer would look too good.
- Odds for a first try, simulated with guessed error sizes, 100 tries: all six right 33, at least four 66, at most one 13. With oil and glass: 62, 98, 1. Recounted from `outputs/diy/review/mixture.json`.
- First test at 1 m in a dim room: digit frame 14 x 19 mm, strokes 9 times brighter than at 3 m.

## How the optimizer solved it
- With large placement errors in the design loop, film B turns into a coarse stencil and film A into a patchwork of fine diffraction patterns. Turning B opens the patches that belong to one digit. That is why it tolerates 0.1 mm.
- Consequence: film A alone shows all digits on top of each other (correlation 0.34 to 0.60 with each). The claim of the phase-plate version, that a single plate hides the film, does not hold here.
- Designed for perfect placement instead, the same geometry reaches 0.89 but falls to 0.46 at 25 um.

## Method
- Straight-through threshold with a Gaussian window for the gradient. Each step draws new errors: 60 um rms sideways per axis, 0.8 degree rms turn, beam 2 to 4 mm wide cut off at 3 mm and 0.3 mm rms off centre, random sampling offset. 800 steps, best of three seeds by the misplaced score.
- The gap is left out while designing and included in the checks.
- Zero order: the digit window is centred 76 units (wavelength / window width) above the spot. Twin: the field behind two clear-or-opaque films is almost real, so the twin is always there, equally bright, turned by half a turn; the lower half of the wall is left to it.

## Results (4 samples per pixel; edge blur, dot growth and the combined case at 8)
Correlation is with the drawn digit, averaged over the six; "read right" = the closest of the six digits is the correct one.

| Condition | Correlation | Read right |
|---|---|---|
| Perfect assembly | 0.758 (worst 0.750) | 6 of 6 |
| Sideways 50 / 100 / 200 / 300 um | 0.750 / 0.721 / 0.619 / 0.502 | 100 / 100 / 96 / 71 % |
| Turn 1 / 5 / 8 degrees | 0.757 / 0.727 / 0.687 | 100 % |
| Edge growth -3 to +3 um | 0.686 to 0.755 | 100 % |
| All lone single squares lost | 0.740 | 100 % |
| Film waviness 0.1 / 0.25 / 0.5 / 1 wave rms | 0.718 / 0.633 / 0.473 / 0.179 | 100 / 100 / 100 / 33 % |
| Parallel beam, wall at 2 m, no focusing (0.5 dioptre) | 0.666 | 100 % |
| Beam 1 / 1.5 / 2 mm wide | 0.479 / 0.611 / 0.708 | 83 / 100 / 100 % |
| Combined: 60 um and 0.8 degree rms, 2.5 mm beam 0.3 mm off, blur 2 um, growth 1 um, density 4.5, 0.1 wave; 10 assemblies | 0.682 (worst single digit 0.609) | 100 % |

- Gap 0 to 1000 um, opaque density 1 to 4.5: see `outputs/diy/verify.json`; density 2 and above and any of these gaps change little.
- Light entering the window: 1.25 percent in the digit, 1.25 in the twin, 2.4 in the central spot, 0.84 in the digit in the combined case. For the full 1 mW entering the window, about 1 lux on the strokes at 3 m (eye sensitivity 0.107 at 650 nm, CIE 1924).
- Second code: numpy only, from the Gerber file read back, gives correlations of 0.744 to 0.771 and all six digits right. Gerber, GDSII and PNG readback: 0 wrong um2. gerbonara opens the Gerber file and finds the 92 x 92 mm extent.

## Trade-off
20 um pixels, 512 across, 250 steps, six digits, errors of 20 um and 0.2 degree rms unless stated. Placed = with those errors. Picture height at 2 m.

| Varied | Value | Height mm | Exact | Placed | Light % |
|---|---|---|---|---|---|
| pictures | 4 | 11.2 | 0.958 | 0.926 | 1.61 |
| pictures | 6 | 11.2 | 0.935 | 0.901 | 1.57 |
| pictures | 8 | 11.2 | 0.915 | 0.871 | 1.45 |
| pictures | 12 | 11.2 | 0.859 | 0.796 | 1.27 |
| pictures | 16 | 11.2 | 0.831 | 0.772 | 1.22 |
| errors | 0 um, 0 deg | 11.2 | 0.979 | 0.979 | 1.72 |
| errors | 5 um, 0.05 deg | 11.2 | 0.976 | 0.970 | 1.72 |
| errors | 10 um, 0.1 deg | 11.2 | 0.968 | 0.952 | 1.68 |
| errors | 30 um, 0.3 deg | 11.2 | 0.905 | 0.871 | 1.51 |
| errors | 50 um, 0.5 deg | 11.2 | 0.842 | 0.824 | 1.44 |
| errors | 100 um, 1 deg | 11.2 | 0.822 | 0.802 | 1.45 |
| pixel | 5 um, window 2.56 mm | 44.7 | 0.827 | 0.809 | 1.46 |
| pixel | 10 um, window 5.12 mm | 22.3 | 0.873 | 0.841 | 1.45 |
| pixel | 15 um, window 7.68 mm | 14.9 | 0.914 | 0.883 | 1.54 |
| pixel | 30 um, window 15.36 mm | 7.4 | 0.958 | 0.931 | 1.62 |
| pixel | 40 um, window 20.48 mm | 5.6 | 0.966 | 0.945 | 1.66 |
| picture size | 1.5 x | 16.8 | 0.884 | 0.852 | 1.45 |
| picture size | 2.0 x | 22.3 | 0.826 | 0.808 | 1.36 |
| light | target 1 % | 11.2 | 0.940 | 0.910 | 0.86 |
| light | target 3 % | 11.2 | 0.926 | 0.888 | 2.17 |
| light | target 4.5 % | 11.2 | 0.908 | 0.866 | 2.89 |

- The pixel sweep keeps 512 pixels, so the window grows with the pixel: bigger pixels give better but smaller pictures. The recipe takes the other end, bigger pictures and a window the bare laser can fill.
- Sideways and turn errors were always raised together.

## Can it be aligned by hand
- Yes for setting one digit: under 0.1 mm by eye with the ring pattern (dark ring moves 21 times the error), then nudge until the digit is complete.
- Probably not for spinning it smoothly. Suggested, untested: the bearing pair on the sheet with extras, for a 61808 ball bearing (40 x 52 x 7 mm).

## Vendor data, opened 2026-12-24
| Source | Data |
|---|---|
| FineLine Imaging, [services](https://www.fineline-imaging.com/plotting_services.shtml), price list PDF linked there, dated 2018-11-19 | Film 10,160 to 50,800 dpi, up to 32 x 28 inch, 0.007 inch polyester. Minimum charge and smallest feature: 10,160 dpi USD 30, 25 um; 20,320 dpi USD 45, 15 um; 25,400 dpi USD 55 (up to 100 sq in), 12 um; 32,512 dpi USD 75, 10 um; 50,800 dpi USD 135, 7 um. Gerber free, other formats USD 25. No chrome masks any more. Placement accuracy N/A |
| JD Photo Data, [film](https://jd-photodata.co.uk/film-photomask-resolutions), [film prices](https://jd-photodata.co.uk/photomasks/film-photomasks.html) | 16k dpi 40 um, 32k 25 um, 40k 12 um, 50k 5 um and up; up to 696 x 810 mm; 4 x 4 inch USD 74.48 |
| JD Photo Data, [chrome](https://jd-photodata.co.uk/chrome-photomask-resolutions), [chrome prices](https://jd-photodata.co.uk/photomasks/chrome-on-glass-photomasks.html) | Classes from 1, 2, 4, 8 um; 4 x 4 inch USD 332.50, 5 x 5 inch USD 373.73; address grid N/A |
| JD Photo Data, [polyester](https://jd-photodata.co.uk/polyester), [emulsion](https://jd-photodata.co.uk/emulsion-photomask-specifications) | 0.18 mm base, 0.0008 percent per percent humidity, 0.0018 percent per degree C (page prints the unit wrongly), density 4.5 to 5. Flatness and optical waviness N/A |
| University of Illinois, [mask facility](https://mrl.illinois.edu/facilities/research-cores/MRLPhotomaskFabricationFacility), 2026 | Chrome on soda lime, 1 um; 4 x 4 inch USD 165 academic, 325 industry; 5 x 5 inch 170 and 330; US shipping included; grid N/A |
| University of Illinois Chicago, [mask service](https://ncf.uic.edu/news-stories/photomask-priting-services) | Chrome or iron oxide, 2 um; 4 inch USD 320, 5 inch USD 400 external |
| Picotronic, [LFD650-1-3](https://www.picotronic.de/picopage/en/product/detail/id/1865) | 650 nm, 1 mW, Class 2, adjustable focus, 3 mm output aperture, EUR 16.72 plus VAT and shipping. Beam width and focus range N/A |

- 1 percent humidity or 1 degree C changes a 3 mm window by well under 0.1 um: irrelevant here.
- Plotter dot at 25,400 dpi is 1.000 um, so 12 um squares sit exactly on the grid. 12 um is also that grade's smallest feature: no margin.

## Laser safety
- Use Class 2 (under 1 mW), red, labelled. The [University of Minnesota fact sheet](https://hsrm.umn.edu/sites/hsrm.umn.edu/files/2024-05/FS%20Laser%20Pointers%20May%202024%20BA%20Final.pdf) strongly recommends Class 1 or 2 at 630 to 680 nm; [Boston University](https://bu.edu/researchsupport/compliance/radiation-safety/laser-safety-manual/appendix-bu-02-laser-pointer-guidance) advises nothing above Class 2 for meetings. The [FDA](https://www.fda.gov/radiation-emitting-products/laser-products-and-instruments/important-information-laser-pointer-manufacturers) limit for pointers is 5 mW (Class IIIa).
- [NIST, 2013](https://www.nist.gov/news-events/news/2013/03/nist-tests-underscore-potential-hazards-green-laser-pointers): of 122 pointers, nearly 90 percent of green and about 44 percent of red ones did not comply.
- The films only remove light, so the pattern never carries more than the laser's output. The central spot is still laser light: do not look back into it.

## Weak points
1. Waviness of polyester film is not published. Good up to about 0.2 waves rms over 3 mm, failing between 0.5 and 1. Check with two blank layers first; oil between glass, then chrome on glass, are the fallbacks (both untested).
2. The film price is from a 2018 list; ask for a quote.
3. Beam profile of the laser is not published. Elliptical beams are simulated in the review and are not fatal.
4. Edge blur, dot growth and waviness values are assumptions, not vendor data.
5. Digit 4 is the weakest once errors add up.
