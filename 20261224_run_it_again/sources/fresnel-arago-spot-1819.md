# Fresnel, Poisson, Arago 1819: the bright point in the shadow

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Is the centre of the shadow of a small round disc dark, or as bright as if the disc were not there?

## 2. Apparatus
- An opaque metal disc 2 mm in diameter [R, Fresnel's note], glued at its centre with a little soft wax to a plate of glass with parallel faces [R].
- The disc must be turned very carefully as a truncated cone with bevelled edges; the glass free of striae [R]. At about 1 cm diameter the least edge or glass defect already spoils the rings around the central white spot [R].
- Light: a luminous point. Fresnel's method elsewhere in the memoir: sunlight, a very short-focus lens, observation with a magnifier on a micrometer. Exact distances for Arago's disc: N/A.
- Fresnel's red glass passed light of wavelength 0.000638 mm, mean of his own measurements agreeing within one percent [R].
- Companion test, round opening: diameter 2.01 mm, 4000 mm from the light point [R].

## 3. Procedure and reading
- Disc: put the eye lens at the middle of the shadow and compare its brightness with open light. Yes or no reading.
- Opening: move the lens until the centre goes black; read the distance in mm.

## 4. Result
- Poisson, a member of the prize commission, had derived from Fresnel's integrals that the centre of the shadow must be as bright as with no screen, for nearly normal rays. The report: direct experiment "perfectly confirmed the calculation" [R].
- Independent of disc diameter, distance and colour, so white light gives a white point [R].
- Opening: predicted first black at 987 mm; there the centre was very deep black, "like an ink spot" [R]. In white light the tint was light blue, between blue and indigo [R].
- Fresnel's fringe table: 120 measurements; 115 of them differ from theory by no more than a small fraction of a millimetre (the fraction is unreadable in the scan used) [R]. Distances: source to body 0.1 to 6 m, body to screen 2 mm to 4 m [R].

## 5. Equations
- Disc radius R, source to disc a, disc to screen b, k = 2 pi / lambda.
- On axis (Fresnel approximation): I / I_open = 1. With obliquity in the exact scalar theory slightly less, about b^2 / (b^2 + R^2).
- Off axis deep in the shadow: I / I_open = J0(k R r / b)^2. First dark ring at r1 = 2.405 lambda b / (2 pi R).
- Whole pattern: numerical Fresnel integral with radial symmetry, U(r) proportional to integral from R to infinity of exp(i k s^2 (1/a + 1/b) / 2) J0(k r s / b) s ds. Use Babinet: open wave minus the finite integral from 0 to R.
- Round opening: I / I_open = 4 sin^2(pi N / 2), N = R^2 (a + b) / (lambda a b). Black at N = 2, 4, 6; four times open light at N = 1, 3, 5.
- Validity: R much larger than lambda, b much larger than R.

## 6. What goes wrong
- Source too wide: the spot smears. Source radius must stay below about 2.405 lambda a / (2 pi R) (0.98 mm at a = 4 m, R = 1 mm) [C].
- Rough edge: must be small against the neighbouring zone width w = lambda a b / (2 R (a + b)); 255 micrometres for R = 1 mm, a = 4 m, b = 1 m [C]; ten percent of w is a good limit [S].
- Glass plate striae, wax showing past the edge, dust.
- Impure red: black centres fade beyond the third or fourth order [R].

## 7. What the visitor does
1. Place the 2 mm disc, look at the middle of the shadow at several distances: always bright.
2. Change disc size and colour: the point stays, only its width changes. Measure the first dark ring radius and get lambda = 2 pi R r1 / (2.405 b).
3. Roughen the edge or widen the source until the point dies.
4. Swap the disc for the 2.01 mm opening at 4 m and find the distance where the centre goes black. Compare with 987 mm.

## 8. Numeric checks
- Opening: 1.005^2 x 4987 / (4000 x 987) / 2 = 6.379e-4 mm, his wavelength 0.000638 mm to the last digit.
- On-axis disc intensity from the numerical integral: 1.00 within 1 percent for R = 1 mm, b from 0.5 to 4 m.
- First dark ring for R = 1 mm, 638 nm, b = 1 m: 0.244 mm; b = 2 m: 0.488 mm.

## 9. Myths and mistakes
- The report says Poisson "had deduced the singular result". It does not say he offered it to ridicule the theory; the reductio story is later [S]. Verdet's introduction calls it a remarkable incident that probably made the vote unanimous.
- The report does not name who did the test; Fresnel's note says Arago verified it.
- Fresnel also computed the opening case himself, after Poisson's remark.
- Not a new sight: Delisle (1715) and Maraldi (1723) had reported light in the middle of ball shadows [S].
- The spot is not brighter than open light.

## 10. Sources
- Primary: F. Arago, "Rapport fait par M. Arago a l'Academie des Sciences...", Annales de chimie et de physique 11 (1819), the passage on p. 16 and note (e) after it. Read at https://archive.org/details/s3id13207790
- Primary: A. Fresnel, prize memoir on diffraction, Note I, in Oeuvres completes, vol. 1 (Paris 1866), pp. 365-369 (2 mm disc and wax on p. 369; opening test just after). Read at https://archive.org/details/bub_gb_8oHDalbWMIwC . Verdet's introduction in the same volume.
- Secondary: https://en.wikipedia.org/wiki/Arago_spot (Delisle, Maraldi, edge roughness).
