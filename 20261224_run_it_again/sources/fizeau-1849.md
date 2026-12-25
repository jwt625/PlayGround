# Fizeau 1849: toothed wheel

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
How fast does light travel over a measured distance on the ground, without astronomy?

## 2. Apparatus
- Two telescopes facing each other, each forming its image in the other's focus; objective aperture 6 cm [R].
- Station 1: belvedere of a house at Suresnes (lamp, wheel, observer). Station 2: height of Montmartre (mirror at the focus) [R].
- Separation: "approximately" 8633 m [R]. Round trip 17 266 m [C].
- Wheel: 720 teeth, alternately solid and empty in equal intervals, clockwork driven by weights, built by Froment; a counter gave the speed [R].
- Light: a lamp arranged to give a very bright source [R]. Limelight is [S].
- Clear glass plate at 45 degrees between focus and eyepiece sends the light in from the side and lets the observer look through it [R]. The paper says a transparent glass, not a half-silvered mirror.

## 3. Procedure and reading
- Look at the returned light: a point like a star.
- Raise the wheel speed until the star is totally eclipsed; read the counter (turns per second).
- Sequence reported: first eclipse at about 12.6 turns/s; bright again at double; second eclipse at triple; bright at quadruple; and so on [R].

## 4. Result
- Mean of 28 observations: 70 948 leagues of 25 to the degree (per second) [R]. No uncertainty given: N/A.
- Conversion: league = 40 000 km / 360 / 25 = 4.4444 km, so 315 324 km/s [C]. About 5.2 percent above the modern value.
- The rounded 12.6 turns/s with 8633 m gives 313 274 km/s [C]; the two printed numbers are not exactly consistent. 70 948 leagues corresponds to 12.68 turns/s [C].
- Modern: 299 792.458 km/s in vacuum, exact by definition.

## 5. Equations
- Transit time: t = 2 D / c = 57.59 microseconds for D = 8633 m [C].
- Wheel phase, in tooth-plus-gap periods, moved during transit: p = N f t.
- Eclipse k (k = 1, 2, ...): p = k - 1/2, so f_k = (2k - 1) c / (4 D N). Full brightness: p = k.
- So c = 4 D N f_1, or generally c = 4 D N f_k / (2k - 1).
- Time-averaged brightness for equal teeth and gaps and a point image: B(p) = |1 - 2 frac(p)|, times 1/2 for the outgoing chop. Triangular, zero at half integers.
- Finite image of width w (in units of one tooth): convolve the gap profile with the spot twice (out and back). The minimum is no longer sharp, and never quite zero if w is large.
- Air index about 1.00028 changes f_1 by 0.03 percent: invisible here.
- Validity: geometric optics at the wheel, constant speed during a reading, eye integrates (about 9000 chops per second at 12.6 turns/s [C]).

## 6. What goes wrong
- Judging the darkest point: brightness is flat to the eye near zero. This is the dominant error [S, Michelson 1879 as cited in Wikipedia].
- Light scattered off the teeth back to the eye fills in the eclipse. Add a constant background [A].
- Wheel speed drifts while the weights fall; counter averages over seconds.
- Haze and turbulence between the hills: flicker of the star.
- Teeth wider than gaps shift no minimum but broaden it into a dark interval; reading one edge only biases the answer.
- Distance only "approximate" in the paper.

## 7. What the visitor does
1. Turn the wheel up slowly and stop when the star is darkest. Note turns/s.
2. Keep going: find it bright near double, dark again near triple. Note the second eclipse.
3. Bracket each eclipse from both sides and take the middle.
4. Compute c = 4 x 8633 x 720 x f_1, or divide by 3 for the second eclipse. Compare with 315 324 (his) and 299 792 (modern).
- With correct physics the first eclipse sits at 12.06 turns/s, not 12.6. The visitor should be able to do better than the published value. Do not tune the simulation to land on 12.6.

## 8. Numeric checks
- f_1 = 299792458 / (4 x 8633 x 720) = 12.0578 turns/s (tolerance 0.0005).
- 4 x 8633 x 720 x 12.6 = 313 274 304 m/s exactly.
- 70 948 x 40000/(360 x 25) = 315 324.4 km/s (tolerance 0.1).

## 9. Myths and mistakes
- 313 000 km/s is a later recomputation from 12.6; the paper's own number is 70 948 leagues.
- The light does not pass "through the next gap" at the first eclipse: it hits the next tooth. The next gap is at double speed.
- The far mirror was not on a mountain "8 km from Paris"; both stations are named above.

## 10. Sources
- Primary: H. Fizeau, "Sur une experience relative a la vitesse de propagation de la lumiere", Comptes rendus 29 (1849) 90-92. Full text read at https://archive.org/details/comptesrendusheb29acad . Every [R] item comes from here. Gallica scan (linked, not opened): http://gallica.bnf.fr/ark:/12148/bpt6k2986m/f94
- Secondary: https://en.wikipedia.org/wiki/Fizeau%27s_measurement_of_the_speed_of_light_in_air (limelight, 313 274 304, visual-minimum difficulty; it cites Tobin 2003 and Frercks 2000, not opened).
- Modern c: https://physics.nist.gov/cgi-bin/cuu/Value?c
