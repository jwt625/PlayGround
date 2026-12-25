# Lunar laser ranging, 1969: first echoes from the Apollo 11 reflector

Labels: [P] primary, read in full text; [S] secondary, opened; [X] seen only through a search index; [C] calculated; [A] assumed.

## 1. Question
Can single photons returned by a reflector on the Moon be found over the background of the sunlit surface, and how far do they put the reflector from the telescope?

## 2. Apparatus, Lick Observatory (first of two systems) [P1]
- Ruby laser at the coude focus of the 120-inch telescope, a shot every 30 s at most. Beam about 2 seconds of arc, spot on the Moon "approximately 2 miles in diameter".
- Photomultiplier behind a 10 second of arc stop and a 0.7 angstrom filter. A delay generator set for each shot from the ephemeris opened the electronics about 2.5 s after the shot.
- Twelve scalers one after another, 0.25 to 4 us each. A pulse within 0.1 us of the end of a channel also added a count to the next one.
- Pulse energy and length of this system: N/A in P1. The second Lick system: 10 J at 3 s intervals, 60 to 80 ns. McDonald: 7 J, 20 ns, one shot in 6 s, 6943.0 angstrom.

## 3. Published results
- Table 7-IV of P1: counts per channel for runs 10 to 21, copied into `web/x/lunar-ranging-1969.physics.js` from the page image. Runs 12 and 14 were invalid (gate errors); in run 19 the telescope pointed 16 km south and no return was seen.
- Run 18, 12:03 UT: 19 counts in channel 6 (1.5 to 2.0 us after the prediction), 22 shots.
- "approximately 100 above-background counts" in 120 good shots; the report turns this into 1.6 photoelectrons per shot with Poisson statistics. Nine runs with 162 shots came before acquisition.
- Two runs (17 and 21) fell in two channels at once: 0.1 us, "approximately 15 m".
- The drift through the night came from the telescope being about 524 m east of the place in the almanac.
- McDonald, 20 August 1969: 1271 +- 15 ns longer than predicted, +- 2.5 m one way (the scan reads "1271.15"; the later values are printed as 497 +- 15 and 797 +- 24).
- No absolute round-trip time or distance is printed for Lick: N/A.

## 4. Oddities
- Shots in the table with an expected return add up to 145, not 120; not explained. Counts above background from the table: 102 [C], in agreement with the text. The model's 0.80 counts per shot follows the text; the table's shots give 0.70.
- A web page of a standards institute gives 25 cm for the accuracy of the first night; P1 does not support this. Not used.

## 5. Equations
- Distance = c T / 2; 1 us of delay is 149.9 m one way.
- Extra round trip for a telescope d further east: -2 d sin(azimuth) cos(height) / c, azimuth from north through east. Positive (late) with the Moon in the west.
- Counts per channel: Poisson, background b (w + 0.1 us) per shot; echo 1 - exp(-1.6) per shot.

## 6. Set or assumed
- Delay in the model, 1.78 us at 12:03 [C]: middle of runs 17 (1.45) and 21 (2.45), each carried to 12:03 by the curve for 524 m. Runs 13, 16, 18 and 20 agree with this curve. Runs 10, 11 and 15 do not: the curve, continued to their times, lies 0.27, 0.43 and 0.19 us after the end of the channel where the return was expected. Figure 7-16 of P1 draws a steeper curve, from about -1 us at 10:00 to about 2.5 us at 13:00, against 2.6 us of growth calculated for 524 m; not explained [C, added in review].
- Range 365 669.94 km at 12:03, with azimuth and height of the Moon: JPL Horizons, site 662 to 23.4731 E, 0.6734 N on the Moon, height 0 [S]. The round trip is taken as twice this range.
- Background 0.32 counts per shot and us [C, all channels without an expected return].
- Gaussian spot, 3.2 km between 1/e^2 points; 0.03 us timing scatter; photoelectrons of one pulse make one count [A].

## 7. Sources
- P1: C. O. Alley and others, "Laser Ranging Retroreflector", Apollo 11 Preliminary Science Report, NASA SP-214 (1969), section 7: https://an.rsl.wustl.edu/apollo/data/a11/stationLM/lrr/docs/lrr_psr.pdf
- J. Faller and others, Science 166, 99 (1969) and C. O. Alley and others, Science 167, 458 (1970): not read; the open copies found are behind a browser check, and were left alone. Same teams as P1.
- Recollection of the Lick telescope operator, 2007 (from memory; 100 prisms, nights without echo, 1700 feet): https://www.ucolick.org/news/2009/apollo11.pdf
- JPL Horizons: https://ssd.jpl.nasa.gov/horizons/
- Wikipedia: List of retroreflectors on the Moon; Sabine, Moltke (crater) for places and sizes; Ritter from a search index [X].
