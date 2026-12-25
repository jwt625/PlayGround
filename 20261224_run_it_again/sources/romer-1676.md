# Roemer 1676: eclipses of Io

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Is light instantaneous, or does it need time to cross the Earth's orbit?

## 2. Apparatus
- A telescope, a clock, and Io entering (immersion) or leaving (emersion) Jupiter's shadow. Telescope size and clock type: N/A in the primary.
- One revolution of Io: about 42 1/2 hours [R].
- In that time the Earth-Jupiter distance near quadrature changes by at least 210 Earth diameters [R]. Modern maximum: about 338 diameters, 4.31 million km [C].
- Data base: eight years of observations at the Academy and the Observatory [R].

## 3. Procedure and reading
- Read the clock at each emersion while the Earth recedes, and at each immersion while it approaches.
- Two successive eclipses show no sensible difference. Forty revolutions on the approaching side are sensibly shorter than forty on the other [R].
- Test case: emersion of 9 November 1676 at Paris, 5 h 35 min 45 s in the evening, 10 minutes later than expected from the August observations [R]. The delay had been announced to the Academy at the beginning of September [R].
- August emersions listed in Roemer's own notes: 7 August 09:44:50 and 14 August 11:45:55 in the evening [S].

## 4. Result
- 22 minutes for light to cross the full diameter of the Earth's orbit, 11 minutes from the Sun [R]. Uncertainty: N/A. Both the French (p. 235, page image) and the English print only "22", without a unit; minutes are understood (checked in review, 2026-12-24).
- Modern: 16.63 minutes for 2 au, 8.317 minutes for 1 au [C].
- Roemer gave no speed in ground units. 2 au in 22 minutes would be 226 663 km/s with the modern au [C].
- He did state that light needs less than one second for about 3000 leagues, roughly the Earth's diameter [R].

## 5. Equations
- Observed time of eclipse n: T_n = T_0 + n P + r(T_n)/c + small terms, with r the Earth-Jupiter distance.
- P is the synodic (shadow to shadow) period, not the sidereal one: 1/P = 1/P_sid - 1/P_Jup. With P_sid = 1.769138 d and P_Jup = 4332.59 d, P = 42.4767 h [C]. These two input periods are standard values not checked beyond 1.769 d / 42.459 h (Wikipedia, Io).
- Light time: tau = 499.005 s per au.
- Per-revolution shift at most 14.4 s for the real orbits of 1671-1678; over 40 revolutions at most 9.1 minutes modern, 12.0 minutes on Roemer's figure [C].
- Orbits: JPL approximate Keplerian elements, Table 2a plus 2b, valid 3000 BC to 3000 AD. Circular coplanar orbits (1 and 5.2 au) are enough for a teaching view, but not for the 1676 dates.
- Distances from those elements [C]: 1676-07-08 4.138 au (opposition); 08-07 4.255; 08-14 4.316; 08-23 4.411; 11-09 5.531; 11-16 5.621.
- Only immersions are seen before opposition and only emersions after it, for Io: Jupiter's disc hides the other end. Eclipses are not observable near conjunction.

## 6. What goes wrong
- Io fades over minutes, not instantly; the last or first visible speck depends on telescope and sky. Use 20 to 60 s scatter per reading [A].
- Jupiter's orbit is eccentric, so shadow direction does not advance evenly. Roemer names this himself, together with the eccentricity of Io and the unequal days [R].
- Unequal days are large: sundial minus mean time was -5.0 min on 7 August and +15.7 min on 9 November 1676 [C], a 20.7 min change, twice the effect sought.
- Clouds, daylight and Jupiter near the Sun remove most events.
- The other moons behaved less regularly, Cassini's objection [S].

## 7. What the visitor does
1. Time a few emersions after opposition and fit the period.
2. Extrapolate to November and predict the clock time.
3. Time the November emersion: it comes about ten minutes late.
4. Plot delay against Earth-Jupiter distance; the slope in minutes per au, doubled, is the time across the orbit. Compare with 22 (his) and 16.6 (modern).

## 8. Numeric checks
- Delay between 1676-08-07 21:45 and 1676-11-09 17:36: 1.274 au, 10.6 min at modern c, 14.0 min at 11 min/au (tolerance 0.05). From the JPL table.
- 2 x 499.0048 / 60 = 16.633 min.
- Interval between the two emersions 93.8270 d; 53 revolutions corrected for Jupiter's true motion (8.02 degrees) take 93.8037 d; excess 33.6 min; minus 20.7 min for the unequal days leaves 12.9 min, against 10.6 expected [C]. Shadow width changes and Paris longitude ignored, so treat this as a consistency check within about 3 min. It assumes the clock times are sundial times, which the primary does not say.

## 9. Myths and mistakes
- He did not publish a speed. Huygens converted it later [S].
- The 10 minutes is a delay relative to August, not the time across the orbit.
- The delayed eclipse was observed on 9 November; a 16 November prediction appears in later accounts, with no record of observation that day [S].
- Do not show a delay growing within one orbit of Io: he says nothing was sensible there.

## 10. Sources
- Primary (English): "A Demonstration concerning the Motion of Light, communicated from Paris, in the Journal des Scavans, and here made English", Phil. Trans. 12, no. 136 (1677) 893-894. Read at https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-101779/ . All [R] items.
- Primary (French): Journal des Scavans, 7 December 1676, 233-236. Page images at https://web.chemteam.info/Chem-History/Roemer-1677/Roemer-1677.html (page opened, images not transcribed).
- Secondary: https://en.wikipedia.org/wiki/R%C3%B8mer%27s_determination_of_the_speed_of_light (August times, Cassini, Huygens, 16 November).
- Orbital elements: https://ssd.jpl.nasa.gov/planets/approx_pos.html
