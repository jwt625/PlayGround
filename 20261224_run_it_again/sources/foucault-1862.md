# Foucault 1862: rotating mirror

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
What is the speed of light, measured inside one room, and what does that make the distance to the Sun?

## 2. Apparatus
- Sunlight from a heliostat on a ruled target: vertical lines 1/10 mm apart, divided by Froment [R] (the fraction is damaged in the scan; 1/10 mm follows from "7/10 of a millimetre, or 7 whole parts of the image").
- Plane silvered-glass mirror, 14 mm across (scan reads 0,0?4 m; treat as probable), on the shaft of a small air turbine [R]. Air from a high-pressure bellows by Cavaille-Coll with a pressure regulator holding a 30 cm water column to a fraction of a millimetre [R].
- Five concave mirrors fold a path of 20 m; steps of 4 m, equal to their radius of curvature; the last sends the beam back on itself [R]. A lens near the turning mirror images the target on the first concave mirror [R].
- Inclined glass plate and a microscope with micrometer to see the returned image [R].
- Toothed disc driven by a clock, cutting the edge of the image: when its teeth look still, mirror turns per second = teeth passing per second [R].

## 3. Procedure and reading
- Mirror at rest: note the image position. Mirror at speed: the image moves in the sense of rotation.
- Speed: 400 turns per second daily, matched to the clock to 1 part in 10 000 for minutes [R].
- The micrometer proved the weak point, so he reversed the method: hold the shift at exactly 0.7 mm (seven ruled intervals) and move the target until it fits; then read the distance r, about 1 m, with a ruler [R].

## 4. Result
- 298 000 km per second of mean time [R]. "Corrections should not exceed 500 km/s" (he writes 500 000 metres) [R].
- Earlier accepted value quoted by him: 308 000 km/s [R].
- With aberration 20.45 arcseconds: solar parallax 8.86 instead of 8.57 arcseconds [R].
- Table published from his notes: 20 runs, 1862 May to September, from about 296 500 to 299 500 km/s; last ones with d = 0.7 mm, l = 20.24 m, r = 1.025 to 1.029 m [R; scan digits partly damaged].
- Modern: 299 792.458 km/s. He was 0.6 percent low: 1792 km/s, more than his stated 500 km/s limit [C].

## 5. Equations
- V = 8 pi n l r / d [R], n turns/s, l folded path from turning mirror to last mirror, r target to turning mirror, d shift.
- Derivation: trip time 2 l / V; mirror turns 2 pi n (2 l / V); beam turns twice that; shift d = r times beam angle.
- Trip time for 20.24 m: 135 ns; the mirror turns 70 arcseconds, the beam 140 [C].
- Disc stroboscope: apparent tooth drift = (mirror rate - tooth rate) teeth per second.
- Image brightness falls with rotation: light returns only while the mirror faces the first concave mirror.
- Validity: small angles; air index 1.0003 ignored.

## 6. What goes wrong
- Micrometer screw errors: he blames them for the early scatter [R].
- Turbine speed drift with air pressure: watch the teeth creep.
- Image blur: line width is comparable to 0.1 mm; the shift is only seven lines.
- Length of the folded path, air turbulence, mirror flexing at speed [A].

## 7. What the visitor does
1. Open the air until the disc teeth stand still at 400 turns/s.
2. See the ruled image sit displaced.
3. Slide the target until the shift is exactly seven lines (0.7 mm); read r.
4. Compute V = 8 pi x 400 x l x r / 0.0007. Compare with 298 000 and 299 792. Then use 20.45 arcseconds to get the distance to the Sun.

## 8. Numeric checks
- Shift at modern c with n = 400, l = 20.24, r = 1.0254: 0.6960 mm (tolerance 0.0005).
- 8 pi x 400 x 20.24 x 1.0254 / 0.0007 = 298 061 km/s.
- Parallax from 298 000 km/s and 20.45 arcseconds, circular orbit, Earth radius 6378.1 km: 8.865 arcseconds, matching his 8.86; from 308 000 km/s: 8.578, matching the older 8.57.

## 9. Myths and mistakes
- 1862 is the absolute measurement in air. The water-against-air comparison was 1850, a different experiment.
- The shift was not freely measured in the final runs; the distance was.
- 20 m is the one-way folded path, not the round trip.
- The aim was the Sun's distance as much as the speed of light: the first paper has both in its title.

## 10. Sources
- Primary: L. Foucault, "Determination experimentale de la vitesse de la lumiere; parallaxe du Soleil", Comptes rendus 55 (22 September 1862) 501, and the description of the apparatus, Comptes rendus 55 (24 November 1862) 792. Both read in Recueil des travaux scientifiques de Leon Foucault (Paris 1878), pp. 216-226, https://archive.org/details/recueildestrava00lissgoog . All [R] items; the table is an editor's addition there from his notes.
- Modern c: https://physics.nist.gov/cgi-bin/cuu/Value?c
