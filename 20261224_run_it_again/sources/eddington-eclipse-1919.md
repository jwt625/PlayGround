# Dyson, Eddington and Davidson, 1919: starlight bent by the Sun

Tags: [R] reported in the 1920 paper; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
Is starlight passing the Sun bent, and by the Newtonian half amount (0.87 arcsec at the limb) or by Einstein's full amount (1.75 arcsec)?

## 2. Apparatus [R]
Total eclipse of 1919 May 29, Sun among the Hyades.
| Site | Instrument | Focal length | Plates |
|---|---|---|---|
| Sobral, Brazil (Crommelin, Davidson) | 13-inch astrographic lens stopped to 8 inches, 16-inch coelostat mirror | 3.43 m | 19 plates, exposures 5 and 10 s alternately |
| Sobral | 4-inch lens, 8-inch coelostat | 19 feet | 8 plates 10 x 8 inch, 28 s each; 7 usable, 7 stars each |
| Principe (Eddington, Cottingham) | Oxford astrographic lens stopped to 8 inches, coelostat | about 3.43 m | 16 plates K to Z, exposures 2 to 20 s, mostly cloud; two (W and X) gave the result |

Totality at Principe calculated 2h 13m 5s to 2h 18m 7s GMT. Sun's radius 15.8 arcmin (Sobral), 15.78 (Principe).

## 3. Procedure [R]
- Photograph the star field in eclipse; photograph the same field at night (Sobral: mid-July, same telescopes; Principe: Oxford plates from January and February plus check plates of another field).
- Measure star x, y on both, through an intermediate scale plate. Fit each coordinate difference to: zero, scale, rotation terms, plus alpha times the predicted 1/r displacement. Units: revolutions of the measuring micrometer; 0.100 revolution = 0.625 arcsec for the 4-inch plates.
- Solve by least squares for alpha.

Star table [R]: standard coordinates in units of 50 arcmin (x, y), photographic magnitude, Einstein displacement at Sobral in arcsec (x, y).
| No. | Star | Mag | x | y | dx | dy |
|---|---|---|---|---|---|---|
| 2 | Piazzi IV 82 | 5.8 | +1.079 | -0.328 | +0.85 | -0.09 |
| 3 | kappa2 Tauri | 5.5 | +0.348 | +0.360 | -0.12 | +0.87 |
| 4 | kappa1 Tauri | 4.5 | +0.334 | +0.472 | -0.10 | +0.73 |
| 5 | Piazzi IV 61 | 6.0 | -0.160 | -1.107 | -0.31 | -0.43 |
| 6 | upsilon Tauri | 4.5 | +0.587 | +1.099 | +0.04 | +0.40 |
| 10 | 72 Tauri | 5.5 | +0.860 | +1.321 | +0.09 | +0.32 |
| 11 | 66 Tauri | 5.5 | -1.261 | -0.160 | -0.32 | +0.02 |

These are the seven stars of the 4-inch plates. Coordinates are about a chosen field centre, not the Sun's centre. Star 1 (BD +21 641, mag 7.0, x +0.026, y -0.200, dx -1.31, dy +0.20) lies closest to the Sun and was lost in the corona at Sobral. Stars 7, 8, 9, 12, 13 are in Table I (p. 293).

## 4. Result
| Plates | Deflection at limb, arcsec |
|---|---|
| Sobral 4-inch | 1.98, probable error about 0.12 [R] (declinations 1.94, right ascensions 2.06) |
| Principe | 1.61, probable error about 0.30 [R] |
| Sobral astrographic | 0.93 [R], little weight given: images were out of focus and the scale had changed |
| Sobral astrographic, if the scale is assumed unchanged apart from refraction and aberration | 1.52 [R, p. 312] |
| 1979 re-measurement of the Sobral plates | 4-inch 1.90 +/- 0.11; astrographic 1.55 +/- 0.34 [S] |

Radial displacement by star, 4-inch plates, calculated / observed (arcsec) [R]: 11: 0.32/0.20; 10: 0.33/0.32; 6: 0.40/0.56; 5: 0.53/0.54; 4: 0.75/0.84; 2: 0.85/0.97; 3: 0.88/1.02.
Modern: general relativity gives 1.7512 at the limb [C]; Cassini radio tests agree with it at the 0.002 percent level [S].

## 5. Equations
- Deflection = 4GM/(c^2 b) = 1.751 arcsec x (R/b); Newtonian corpuscle: half. GM(Sun) = 1.327124e20 m^3/s^2, R = 6.957e8 m.
- Displacement is radial, outwards from the Sun's centre. Valid for b >= R, weak field.
- Plate model per coordinate: Dx = a x + b y + c + alpha Ex; Dy = d x + e y + f + alpha Ey. Seven stars, two coordinates: 14 numbers, unknowns 3 + 3 + common alpha.
- Plate distance = focal length x angle.

## 6. What goes wrong
- A change of plate scale looks like a deflection that grows outwards, while the true effect falls outwards: this is why few, badly spread stars cannot separate the two. Dominant error of the astrographic plates.
- Cloud (Principe), bright corona drowning star 1 (Sobral) [R].
- Coelostat mirror distorted by heating, uneven drive, astigmatism [R].
- Image position noise: assume 0.2 arcsec per star per plate [A]; the paper finds a probable error of about 0.21 to 0.22 arcsec for the Principe images [R].

## 7. For the visitor
1. Expose plates during totality, choosing exposure and waiting for gaps in cloud.
2. Lay the night plate over the eclipse plate; measure the stars' offsets.
3. Fit scale and rotation, then the 1/r part. Read the limb value.
4. Judge it against 0, 0.87 and 1.75. Then fit without the scale term on the out-of-focus set and see the answer slide.

## 8. Numeric checks [C]
- 4GM/(c^2 R) = 1.7512 arcsec; half = 0.8756.
- 0.625 arcsec at 50 arcmin with a solar radius of 15.8 arcmin: 0.625 x 50 / 15.8 = 1.978, the published 1.98.
- 1.75 arcsec on the plate: 49.1 micrometres at 19 feet; 29.1 micrometres at 3.43 m.

## 9. Myths to avoid
- Eddington did not simply discard contrary data: the 0.93 result is printed in the paper with the reasons for its low weight. The re-measurement supports the authors. Decisions on the Sobral plates were made at Greenwich, not by Eddington [S].
- The strongest evidence came from Sobral, not Principe.
- No star is seen at the limb; 1.75 is an extrapolation. The largest expected shift among the seven stars was 0.88 arcsec.
- 0.87 is a prediction from Newtonian gravity acting on light, not "no deflection".

## 10. Sources
- Primary, opened and read: F. W. Dyson, A. S. Eddington, C. Davidson, Phil. Trans. R. Soc. A 220, 291-333 (1920). https://zenodo.org/records/1432106 (instruments p. 295-300, Table 1 p. 293, 4-inch result p. 306, astrographic p. 309-312, Principe p. 312-329, conclusions p. 330-332).
- Secondary, opened: L. C. B. Crispino, D. J. Kennefick, "100 years of the first experimental test of General Relativity" (2019), https://arxiv.org/abs/1907.10687 (table with the 1979 values, which it credits to G. M. Harvey, The Observatory 99, 195, 1979). D. Kennefick, Physics Today 62 (3), 37 (2009), https://aip.brightspotcdn.com/PTO.v62.i3.37_1.online.pdf
- Cassini figure: Wikipedia "Tests of general relativity", citing Bertotti, Iess, Tortora, Nature 425, 374 (2003); that paper was not opened.
