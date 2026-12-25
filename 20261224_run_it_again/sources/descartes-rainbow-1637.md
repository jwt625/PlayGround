# Descartes 1637: the rainbow in a flask

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Why is the rainbow always seen at the same angle, and why is there a second one outside it?

## 2. Apparatus
- A large, round, very clear glass flask filled with water, standing in for one raindrop [R]. Size: N/A.
- Sunlight; the eye; an angle measured between the line to the bright spot and the line from the Sun through the eye [R].
- Then paper: rays traced one by one through a circle of radius 10 000 parts [R].
- Refraction of water "as 187 to 250", a little more than three to four [R]: n = 1.3369 [C].

## 3. Procedure and reading
- Move the flask up and down with the eye fixed. At about 42 degrees one spot shines bright red; a little higher it vanishes at once; a little lower it splits into fainter yellow, blue and other colours [R].
- A second, weaker red spot shows at about 52 degrees; a little more gives other colours, a little less nothing [R].
- Covering or following the light shows two refractions with one reflection for the first, two refractions with two reflections for the second [R].
- Calculation: take equally spaced rays (HF = 1000, 2000 ... 10 000), then every 100 from 8000 to 9800; list the exit angles ONP (one reflection) and SQR (two) [R].

## 4. Result
- Selected rows, degrees and minutes [R]:

| HF | ONP | SQR |
|---|---|---|
| 1000 | 5 40 | 165 45 |
| 5000 | 27 52 | 108 12 |
| 8000 | 40 44 | 65 46 |
| 8500 | 41 30 | 60 32 |
| 8600 | 41 30 | 58 26 |
| 9000 | 40 57 | 54 25 |
| 9500 | 37 32 | 51 54 |
| 9800 | 31 31 | 54 12 |

- Largest ONP 41 deg 30 min; smallest SQR 51 deg 54 min. Allowing 17 min for the Sun's half-width: outer edge of the inner bow 41 deg 47 min, inner edge of the outer bow 51 deg 37 min [R].
- He rejects the 45 and 56 degrees of Maurolycus as observations made without the true reason [R].
- Modern: about 42.3 degrees for red (n = 1.331) and 40.6 for violet (n = 1.3435); second bow 50.4 to 53.6 [C].

## 5. Equations
- b = HF / 10 000 (offset over radius); sin i = b, sin r = b / n.
- First bow: angle = 4 r - 2 i. Second bow: angle = 180 deg + 2 i - 6 r.
- Extremes: b1 = sqrt((4 - n^2) / 3), b2 = sqrt((9 - n^2) / 8).
- Brightness: rays crowd at the extreme; density of rays per angle = b db / d(angle), infinite in ray theory; smooth it with the Sun's 32 min disc.
- No first-bow light above the maximum and no second-bow light below the minimum: the dark band between.
- Colour: n(lambda) for water, from 1.331 at 700 nm to about 1.339 at 400 nm (table in Wikipedia, optical properties of water, gives 1.339 at 400 nm).
- Fresnel factors for the reflections make the second bow fainter.
- Validity: drop much larger than the wavelength (above about 0.1 mm) [A]; smaller drops need wave theory (extra bows, see Young 1804).

## 6. What goes wrong
- Flask glass bends light a little and adds stray reflections.
- Sun low or high: the bow is centred opposite the Sun, not on the horizon; it disappears when the Sun is above about 42 degrees.
- Eye height drift of a few centimetres with the flask close: angle error of degrees.
- Colours by ray counting alone do not appear if one n is used: he uses the edge of shadow and rotating particles for colour [R in part].

## 7. What the visitor does
1. Raise the flask slowly; stop where the red spot is brightest; read the angle.
2. Go on higher and find the second spot near 52 degrees.
3. Send 10 equally spaced rays through the drop, then 19 between 8000 and 9800; plot exit angle against offset.
4. Read off the turning points and add or take 17 min for the Sun.

## 8. Numeric checks
- n = 250/187: maximum of 4r - 2i = 41.515 degrees at b = 0.8588; minimum for two reflections = 51.907 degrees at b = 0.9495. (His 41 30 and 51 54.)
- b = 0.8: 40.761 and 65.728 degrees; b = 0.9: 40.942 and 54.429 (his 40 44, 65 46, 40 57, 54 25).
- 41 30 + 17 = 41 47; 51 54 - 17 = 51 37.
- His rows 8500 to 8700 for two reflections do not all agree with the formula (for 8500 the formula gives 59.55 degrees, he prints 60 32; for 8600 58.41, he prints 58 26). Keep a tolerance of 1.1 degrees or skip row 8500.

## 9. Myths and mistakes
- He was not the first to use a water globe; earlier work by Theodoric of Freiberg and al-Farisi is usually cited [not checked].
- Descartes explains the angle, not the colours; that needed Newton.
- The rainbow angle is not where light "is reflected totally". There is no total internal reflection in a drop.
- 41 30 is the maximum for one index. The width of the bow comes from the spread of indices.

## 10. Sources
- Primary: R. Descartes, Les Meteores, Discours huitieme "De l'arc-en-ciel" (Leiden 1637), read in the Cousin edition (Oeuvres, vol. 5, 1824, pp. 265 ff.) at https://fr.wikisource.org/wiki/Les_M%C3%A9t%C3%A9ores_(%C3%A9d._Cousin) . All [R] items. The tables there are a transcription; the original printing was not compared.
- Water index: https://en.wikipedia.org/wiki/Optical_properties_of_water_and_ice ; bow angles for comparison: https://en.wikipedia.org/wiki/Rainbow
