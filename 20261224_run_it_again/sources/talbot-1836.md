# Talbot 1836: a grating that repeats itself

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
What does the light just behind a fine grating look like, before it spreads into spectra?

## 2. Apparatus
- Dark chamber; an intense point of sunlight, sent horizontally by a mirror [R]; in the neighbouring experiment the point is made with a short-focus lens [R].
- A grating made by Fraunhofer: gold leaf on glass, several hundred parallel lines cut through; set with lines vertical, ten or twenty feet from the point [R]. Line spacing: N/A.
- A strongly magnifying lens, held behind the grating and looked through [R].
- Extras: a second grating crossed with the first; a copper plate with rows of small equal round holes [R].

## 3. Procedure and reading
- Look at the light that has passed the grating. Move the lens slowly away. Note the colours of the bands and the distance.

## 4. Result
- Regular bands of red and green, parallel to the lines. Further away: blue and yellow. Further: red and green again. "An indefinite number of times." Always two complementary colours [R].
- The bands stay sharp though the grating is far out of focus, even with the lens one or two feet from it, if the point of light is very small [R].
- Crossed gratings: like cloth woven of red and green threads [R].
- Holes: at one distance a small black spot in the centre of every circle [R].
- No distances of repetition given: N/A. No explanation offered.
- Later: Rayleigh gave the repeat distance in 1881 [S].

## 5. Equations
- Period p, wavelength lambda, plane wave: the pattern repeats at z_T = lambda / (1 - sqrt(1 - lambda^2 / p^2)), close to 2 p^2 / lambda.
- At z_T / 2 the same image shifted sideways by half a period; at z_T / 4 doubled spacing frequency.
- Fourier recipe: U(x, z) = sum of c_m exp(2 pi i m x / p) exp(-i pi m^2 lambda z / p^2); c_m = duty x sinc(m duty).
- Point source at distance a: replace z by z a / (z + a) and magnify by (z + a) / a.
- Colours: sum the intensity over the solar spectrum with colour matching. Different wavelengths repeat at different distances, hence complementary pairs.
- Source of width s: blur s z / a at the plane; washes out when it is near p / 2.
- Validity: p much larger than lambda; grating width much larger than z lambda / p, or the beams no longer overlap.

## 6. What goes wrong
- Point of light too large: the bands fade with distance. He names this as the condition [R].
- Few lines: edges eat into the pattern (walk-off).
- Lens tilt is harmless: only the pattern changes [R].
- Single-colour lamps give no colours, only sharp and blurred planes: easy to miss what he saw.

## 7. What the visitor does
1. Put a grating of known period in white light and draw the lens back: red-green, blue-yellow, red-green.
2. Change to one colour; find two successive planes where the lines are sharp and in the same place; read the distance.
3. lambda = 2 p^2 / distance.
4. Widen the source until the far images die.

## 8. Numeric checks
- p = 0.100 mm, 550 nm: z_T = 36.36 mm; 450 nm: 44.44 mm; 650 nm: 30.77 mm.
- p = 0.250 mm, 532 nm: 234.96 mm.
- Phase of order m at z_T: exp(-2 pi i m^2) = 1 for all m; at z_T / 2: (-1)^m, a half-period shift.

## 9. Myths and mistakes
- Talbot worked in white light and reported colours, not a monochrome "carpet".
- He did not give the formula or call the images copies of the grating.
- The black and white bands counted as 110 in two inches belong to a different experiment in the same paper (two prisms) [R].
- Grating period here must be labelled as assumed: he does not state it. For orientation, Fraunhofer's wire gratings were about 0.05 to 0.16 mm (see fraunhofer-grating-1821.md).

## 10. Sources
- Primary: H. F. Talbot, "Facts relating to Optical Science. No. IV", London and Edinburgh Philosophical Magazine 9 (1836) 401-407; experiments on diffraction pp. 403-405. Read at https://archive.org/details/londonedinburghp09lond . All [R] items.
- Secondary: https://en.wikipedia.org/wiki/Talbot_effect (Rayleigh 1881, formula, half-period shift). Rayleigh's paper not opened.
