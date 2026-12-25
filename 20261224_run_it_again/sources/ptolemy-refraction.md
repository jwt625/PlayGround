# Ptolemy, 2nd century: a table of refraction

Tags: [R] reported in the primary (through a Latin version of an Arabic version), [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
How much does a line of sight bend when it enters water or glass, for each angle?

## 2. Apparatus
- An upright bronze (copper) disc with a circle divided into quadrants of ninety equal parts; a small coloured marker at the centre [R].
- A basin with clear water up to the centre: half the disc under water [R].
- For glass: a half-cylinder of clear glass, smaller than the disc, flat face on the horizontal diameter, centre on the disc's centre [R].
- A second movable marker above, and a thin rod moved along the lower arc [R]. Sizes: N/A.

## 3. Procedure and reading
- Put the upper marker at 10, 20 ... 80 degrees from the vertical. With one eye line it up with the centre. Move the rod under water until it appears on the same line. Read its arc from the vertical [R].
- Three pairs: air to water, air to glass, water to glass (angles in the lighter medium set, angle in glass read) [R].

## 4. Result (degrees) [R]

| Set angle | air-water | air-glass | water-glass |
|---|---|---|---|
| 10 | 8 | 7 | 9 1/2 |
| 20 | 15 1/2 | 13 1/2 | 18 1/2 |
| 30 | 22 1/2 | 19 1/2 | 27 |
| 40 | 29 | 25 | 35 |
| 50 | 35 | 30 | 42 1/2 |
| 60 | 40 1/2 | 34 1/2 | 49 1/2 |
| 70 | 45 1/2 | 38 1/2 | 56 |
| 80 | 50 | 42 | 62 |

- He says "about". No uncertainty: N/A.
- Every column has constant second differences of exactly -1/2 degree [C]. The source editors give the matching formula r = a i - b i^2 with b = 0.0025 and a = 0.825, 0.725, 0.975 [S]. So the numbers were at least smoothed to a rule.
- Modern (n = 1.333), air-water: 7.5, 14.9, 22.0, 28.8, 35.1, 40.5, 44.8, 47.6 [C]. Best at 50 to 60, worst at 80 (2.4 degrees off).
- Air-glass for n = 1.5: 6.6, 13.2, 19.5, 25.4, 30.7, 35.3, 38.8, 41.0 [C]. The glass index is not known.

## 5. Equations
- True behaviour: sin i = n sin r; water-glass uses n = 1.5 / 1.333.
- His rule: r = a i - 0.0025 i^2 (degrees).
- Constant-ratio rule for comparison: r = i / n' (good only at small angles).
- Validity: flat still surface; eye above in air.

## 6. What goes wrong
- Water line not at the centre of the disc: every angle is biased.
- Reading to about half a degree (his printed step).
- At 80 degrees most light is reflected and the marker is dim and wide.
- Glass half-cylinder off centre: light bends at the round face too.
- Expectation: a tidy rule corrects the readings. Show the visitor both the raw reading and the rule.

## 7. What the visitor does
1. Fill the basin to the centre; set the upper marker at 10 degrees; move the rod until all three marks line up; read.
2. Repeat every 10 degrees to 80.
3. Put own readings beside his column; take first and second differences. His second differences are all the same; the visitor's are not.
4. Plot sin i against sin r: own data give a straight line of slope 1.33; his bends away at both ends.

## 8. Numeric checks
- r = 0.825 i - 0.0025 i^2 gives 8, 15.5, 22.5, 29, 35, 40.5, 45.5, 50 exactly.
- a = 0.725 gives the glass column exactly; a = 0.975 the water-glass column exactly.
- asin(sin 80 deg / 1.333) = 47.6 degrees; sin i / sin r from his water column runs 1.248, 1.280, 1.307, 1.326, 1.336, 1.333, 1.317, 1.286.

## 9. Myths and mistakes
- He did not have the sine law, and his tables are not raw data.
- "He faked it" is too strong: the mid-range values are right within half a degree, so he did measure something. How much was measured is not known from the text.
- In his theory the eye sends out visual rays; so "incidence" is on the eye's side.
- The text survives only in translation; authorship is accepted by the source book, with the usual cautions.

## 10. Sources
- Primary in translation: Ptolemy, Optics V, in M. R. Cohen and I. E. Drabkin, A Source Book in Greek Science (New York 1948), pp. 271-281; experiment and tables pp. 274-277. Read at https://archive.org/details/in.ernet.dli.2015.279430 . All [R] items and the editors' formula. Publication year from standard citations.
- The half-degree marks are damaged in the machine text; they were restored from the editors' formula, which reproduces every clean number. Compare with the page scan before final use.
- A. M. Smith's full translation (1996) was not accessible: N/A.
