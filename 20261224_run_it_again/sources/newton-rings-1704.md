# Newton 1704: rings between two glasses

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
How thick must a film of air be to show each colour?

## 2. Apparatus
- A double convex telescope glass resting on a flat glass, pressed by its own weight only, black spot in the middle [R, Obs. 6].
- Lens A: focus 83 2/5 inches; sphere diameter 182 inches by computation from sines 11 to 17; glass 1/6 inch thick at the centre [R].
- Lens B: focus 168 1/2 inches; sphere diameter given as 184 inches; glass 1/8 inch thick [R].
- First attempt: object glass on a sphere of about 102 feet diameter, distrusted for unknown flatness and pressure [R].
- Eye 8 or 9 inches from the glass, almost overhead; rays inclined about 4 degrees [R]. Compasses held on the upper surface [R].

## 3. Procedure and reading
- Measure ring diameters with compasses, in fractions of an inch.
- Squares of the bright-ring diameters go as 1, 3, 5, 7, 9, 11; of the dark rings as 2, 4, 6, 8, 10, 12 [R, Obs. 5].
- Lens A, fifth dark ring: diameter 1/5 inch on the upper surface, 16/79 inch at the film after correcting by 80 to 79 [R].
- Lens B, fifth dark ring: 121/600 inch, corrected to 1222/6000 [R].
- First attempt, sixth bright ring: 58/100 inch, on repetition 55/100 [R].

## 4. Result
- Air at the first dark ring: 1/88739 inch (lens A), 1/88850 inch (lens B); corrected to straight-down rays 1/88952 and 1/89063; rounded 1/89000 inch [R]. Uncertainty: N/A; the two lenses agree to about 0.1 percent.
- Bright rings at 1, 3, 5, 7 ... /178000 inch; dark at 2, 4, 6 ... /178000 inch [R].
- Modern reading: 1/89000 inch = 285.4 nm = half a wavelength, so 570.8 nm, yellow [C]. Newton ties this thickness to "the bright yellow" (Book II, Part IV, Obs. 8) [R].
- Water between the glasses: diameters about 7 to 8, thicknesses about 3 to 4 [R, Obs. 10]. Modern 1/1.333 = 0.750 [C].

## 5. Equations
- Film thickness at radius r: t = r^2 / (2R), with 2R the sphere diameter. Newton writes it exactly so: diameter to semi-diameter as semi-diameter to thickness.
- Reflected light, two weak beams: I = 4 I0 sin^2(2 pi n t cos(theta) / lambda), theta the angle inside the film. Dark centre from the half-wave difference on reflection.
- Dark ring m: r_m = sqrt(m lambda R / (n cos theta)). Bright ring m: replace m by m - 1/2.
- White light: integrate over the spectrum with colour matching; colours wash out after a few orders.
- Transmitted light: complementary, faint [R, Obs. 9].
- Validity: r much smaller than R; low reflectance; gap at contact near zero.

## 6. What goes wrong
- Pressing the glasses flattens them and widens every ring; he warns of it [R]. Model as t = r^2/(2R) - delta outside a contact spot [A].
- Dust holds the glasses apart: the centre is no longer black and all orders shift. Fit r^2 against m; the slope survives, the intercept does not.
- Looking obliquely enlarges the rings [R, Obs. 7 table: at 30 degrees in air 10 3/4 for 10, at 60 degrees 14 for 10].
- Reading through the top glass shrinks the ring (80 to 79) [R].

## 7. What the visitor does
1. Lower the lens until the centre is black without pressure.
2. Measure the diameter of dark rings 1 to 6 with compasses.
3. Plot diameter squared against ring number: a straight line.
4. Thickness step = slope / (4 x sphere diameter). Compare with 1/89000 inch; double it for the wavelength.

## 8. Numeric checks
- (8/79)^2 / 182 / 5 = 1/88739.2 inch (exact arithmetic of his lens A).
- 2 / 89000 inch = 570.79 nm.
- Fifth dark ring, sphere diameter 182 inch, 570.8 nm: diameter 5.137 mm at the film (0.2022 inch); 16/79 inch = 5.144 mm.

## 9. Myths and mistakes
- Newton did not read the rings as waves; he used "fits of easy reflexion and transmission". The wavelength is our reading.
- 1/89000 inch is the first dark ring; the first bright ring is at half that.
- 182 inches is the sphere's diameter, not its radius (R = 91 inches = 2.311 m).
- Lens B as printed is inconsistent: the rule used for lens A (diameter = 4 x focus x (17/11 - 1)) turns a focus of 168 1/2 inches into 368, not 184; half that focus, 84 1/4, gives 183.8 [C]. The printed focus is probably doubled. Use lens A, which checks (83.4 gives 181.96).

## 10. Sources
- Primary: I. Newton, Opticks (first edition 1704; text read is the fourth edition, 1730), Book II, Part I, Observations 4 to 10. https://www.gutenberg.org/ebooks/33504 (plain text https://www.gutenberg.org/cache/epub/33504/pg33504.txt). All [R] items. The 1704 printing was not compared.
