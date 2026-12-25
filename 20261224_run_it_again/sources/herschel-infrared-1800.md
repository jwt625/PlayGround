# Herschel 1800: heat beyond the red

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation.

## 1. Question
Does the Sun's heat stop where the visible spectrum stops?

## 2. Apparatus
- Prism in a window, darkened with a thick dark green curtain; spectrum thrown on a table 52 inches from the prism [R]. Prism glass and angle: N/A.
- Small stand covered with white paper, ruled with five lines half an inch apart, the first 1/4 inch from the edge [R].
- Three mercury thermometers on small inclined planes, balls blackened with japan ink (first paper) [R]. No. 1 has a ball exactly half an inch across [R]; No. 2 is smaller and quicker: 5 minutes against 10 [R]. No. 3 and the unexposed one are the standards.
- Unit: degrees, scale not named in the pages read; Fahrenheit by the values (room at 43 to 50) [A].

## 3. Procedure and reading
- Keep the last visible red exactly on the first line by moving the stand as the Sun moves; put one thermometer on a chosen line, two others to the side out of the beam.
- Read all three every few minutes until steady (8 to 16 minutes). Rise = exposed minus start, checked against the standards.

## 4. Result
- Inside the colours (paper read 27 March) [R]: red 6 7/8 (mean of 6 3/4 and 7), green 3 1/4, violet 2 degrees in 10 minutes: 55 to 26 to 16.
- Beyond the red (paper read 24 April) [R], thermometer No. 1, centre of ball from the end of the red:

| Place | Rise, degrees | Minutes |
|---|---|---|
| full red | 7 | 10 |
| at the edge, half the ball in | 8 | 10 |
| 1/4 inch beyond | 9 above standard | 10 more |
| 1/2 inch beyond (first run) | 6 1/2 | 10 |
| 1/2 inch beyond (later, stronger Sun) | 8 3/4 | 16 |
| 1 inch beyond | 5 1/4 | 13 |
| 1 1/2 inch beyond | 3 1/8 | 10 |
| 1 inch beyond the violet | none | 12 |
| in the first violet | 1 | 15 |

- His conclusion: the maximum is among the invisible rays, "probably not less than half an inch" beyond the last visible ones [R]. Uncertainty: N/A.
- Modern: per unit of wavelength sunlight peaks in the green. The prism crowds long wavelengths together, so heat per inch of table peaks just past the red.

## 5. Equations
- Position on the table: x(lambda) = -L [dev(lambda) - dev(edge of red)], L = 52 inches, prism deviation from Snell's law at both faces.
- Glass: Sellmeier formula n^2 = 1 + sum B_i lambda^2 / (lambda^2 - C_i), for crown BK7: B = 1.03961212, 0.231792344, 1.01046945; C = 0.00600069867, 0.0200179144, 103.560653 square micrometres. Assumed glass, 60 degrees [A].
- Sun: black body 5772 K [A], optionally with water-vapour bands removed.
- Heat per inch: P(x) = B(lambda, T) / |dx/dlambda|. Average over the half-inch ball.
- Thermometer: T(t) = room + rise x (1 - exp(-t / tau)); tau about 3 to 4 minutes for No. 1, half that for No. 2 [A, from his 10 and 5 minutes].
- Validity: glass absorbs beyond about 2.5 micrometres; cut off there.

## 6. What goes wrong
- Sun climbs during the morning: runs an hour apart do not compare (he repeats the half-inch run for this reason) [R].
- The spectrum drifts; the stand must follow [R].
- Air movement in the room: shifts of about half a degree in the standards [R].
- A half-inch ball smears the peak; the small bulb responds faster but rose less [R].
- Reading too early.

## 7. What the visitor does
1. Put the blackened ball in violet, green, red; wait; note the rise over the standards.
2. Move it to the dark strip past the red, a quarter, a half, one, one and a half inches.
3. Plot rise against distance; find the maximum. It lies where nothing can be seen.
4. Try beyond the violet: nothing.

## 8. Numeric checks
- Ratios 6 7/8 : 3 1/4 : 2 = 55 : 26 : 16.
- With the model of section 5 and red edge at 700 nm: maximum per inch at 835 nm, 0.23 inch beyond the edge; averaged over a half-inch ball, 0.19 inch if every part of its width counts the same, 0.22 inch if the middle counts more, as for a round ball (used on the page). Relative ball readings at -0.25, 0, 0.25, 0.5, 1, 1.5 inch: 0.76, 0.93, 1.00, 0.85, 0.33, 0.12.
- His own 7, 8, 9, 8 3/4 for the first four: 0.78, 0.89, 1.00, 0.97. The far points (5 1/4, 3 1/8) are higher than the model: different glass, purity of the spectrum and Sun. Treat as a rough match only.
- x(1000 nm) = 0.44 inch, x(400 nm) = -1.43 inch in the same model.

## 9. Myths and mistakes
- It was not a stray control thermometer that happened to get warm. The April experiments set out to look beyond the red, following a hint in his own March paper about radiant heat.
- He did not call it infrared; he wrote of invisible rays and radiant heat.
- The peak past the red is a property of the prism, not of sunlight.
- In this paper he takes heat rays and light rays to be one kind of thing; later in 1800 he argued against that (skimmed, see sources).
- Beyond the violet he found nothing with a thermometer; that does not exclude ultraviolet.

## 10. Sources
- Primary: W. Herschel, "Investigation of the Powers of the Prismatic Colours to Heat and Illuminate Objects", Phil. Trans. 90 (1800) 255-283. https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-107056/ (heating part read).
- Primary: W. Herschel, "Experiments on the Refrangibility of the invisible Rays of the Sun", Phil. Trans. 90 (1800) 284-292, read 24 April 1800. https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-107057/ . Read in full.
- Later doubt: his long paper of the same year on solar and terrestrial heat, https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-107062/ (skimmed only: it argues that the heat stopped by coloured glasses cannot all belong to the visible rays).
- Glass constants: refractiveindex.info database, N-BK7 (Schott), https://github.com/polyanskiy/refractiveindex.info-database/blob/main/database/data/specs/schott/optical/N-BK7.yml
