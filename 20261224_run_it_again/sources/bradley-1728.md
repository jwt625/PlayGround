# Bradley 1728: aberration of the fixed stars

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Do the fixed stars shift during the year, and why does the shift come three months out of step with parallax?

## 2. Apparatus
- Molyneux's instrument at Kew: a zenith telescope of 24 1/2 feet, able to move only 7 or 8 arcminutes, set up for one star, gamma Draconis; ready end of November 1725 [R].
- Bradley's own at Wansted, designed by Graham, fixed 19 August 1727: 12 1/2 feet, arc reaching 6 1/4 degrees on each side of the zenith, over 200 catalogue stars in reach [R].
- Setting trusted to half an arcsecond [R]. Star seen crossing a wire at the common focus of the glasses [R].

## 3. Procedure and reading
- Each night the star crosses the meridian near the zenith, read how far north or south it is, in arcseconds; correct for precession.
- First series, gamma Draconis [R]: first seen 3 December 1725; already more southerly on 17 and 20 December; 20 arcsec south at the beginning of March 1726; back to the December place in early June; about 20 arcsec north in September, 39 arcsec north of March; back in December.
- Wansted series, how far south of the 7 September 1727 position, arcsec, read from the scan of p. 656 [R], as date: observed / hypothesis:
  - 1727 Oct 20: 4.5 / 4.5; Nov 17: 11.5 / 12; Dec 6: 17.5 / 18.5; Dec 28: 25 / 26.
  - 1728 Jan 24: 34 / 34; Feb 10: 38 / 37; Mar 7: 39 / 39; Mar 24: 37 / 38; Apr 6: 36 / 36.5; May 6: 28.5 / 29.5; Jun 5: 18.5 / 20; Jun 15: 17.5 / 17; Jul 3: 11.5 / 11.5; Aug 2: 4 / 4; Sep 6: 0 / 0.

## 4. Result
- Full yearly range for a star at the pole of the ecliptic, from eight stars [R]: 40.4 (gamma Dra), 40.2 (35 Cam), 40.4 (eta UMa), 41 (tau Per), 40.2 (alpha Per), 40.8 (alpha Cas), 40.2 (beta Dra), about 40 (Capella). Adopted 40 1/2, error less than 1 arcsec.
- From gamma Dra alone: 20.2 arcsec, light 10 210 times faster than the Earth, Sun to Earth in 8 min 12 s; adopted 8 min 13 s, good to 5 or 10 s [R].
- Modern: constant of aberration 20.49 arcsec; 499.0 s = 8 min 19 s [C].

## 5. Equations
- Tilt of the telescope: tan(kappa) = v / c for a star at right angles to the motion; general: sin(shift) = (v/c) sin(angle between star and motion).
- Over a year a star traces an ellipse: half-width kappa parallel to the ecliptic, kappa sin(beta) across it, beta the ecliptic latitude.
- gamma Draconis passes nearly at the ecliptic-pole side, so its declination shift is close to -kappa sin(beta) cos(sun longitude phase): maximum south in March, maximum north in September.
- Curve for the Wansted table: y = 19.5 (1 - cos(2 pi (t - 7 Sep) / 365.25)) arcsec south.
- Light time for 1 au on a circular orbit: T = (year / 2 pi) tan(kappa).
- Parallax would be greatest three months away from these dates (December and June for this star).
- Validity: first order in v/c; the Earth's orbital eccentricity (1.7 percent) and nutation omitted.

## 6. What goes wrong
- Air tremor makes the star dance on the wire: scatter about 1 to 2 arcsec; of over 70 observations only one was off by more than 2 [R].
- Precession: this declination changes yearly and must be removed [R].
- Instrument warping: their first suspicion [R]. Test with a second star.
- Slow changes between years: his "small Varieties", unexplained in the letter [R].
- Cloud and daylight remove dates; faint stars vanish in summer [R].

## 7. What the visitor does
1. Observe the star on 8 to 12 dates through a year and read the scale.
2. Overlay the parallax curve: wrong season. Overlay the aberration curve: fits.
3. Read half the range, divide by sin(beta) = 0.966: kappa.
4. Compute c / v = 1 / tan(kappa) and the light time from the Sun.

## 8. Numeric checks
- 1 / tan(20.2 arcsec) = 10 211.1 (he prints 10 210).
- T = (365.256 x 86400 / 2 pi) tan(20.2 arcsec) = 491.9 s = 8 min 12 s; for 20.25: 493.1 s = 8 min 13 s.
- 39 / 40.4 = 0.9653, sine of the latitude of gamma Dra (74.92 degrees, from its modern coordinates) = 0.9656.
- The cosine curve reproduces his hypothesis column within 0.8 arcsec at every date (Nov 17: 12.8 against 12; Jan 24: 33.8 against 34; Jun 5: 20.1 against 20).

## 9. Myths and mistakes
- The boat-and-weathervane story is not in this letter.
- They were looking for parallax and did not find it.
- The telescope is not tilted by 20 arcsec visibly: the reading is a change over half a year.
- Discovery series at Kew was shared with Molyneux; the law came from Wansted.

## 10. Sources
- Primary: J. Bradley, letter to Halley, "An Account of a New Discovered Motion of the Fix'd Stars", Phil. Trans. 35, no. 406 (1728) 637-661. Read at https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-103725/ ; table checked on the page scan, https://archive.org/details/jstor-103725 (p. 656). All [R] items.
- Secondary: https://en.wikipedia.org/wiki/Aberration_(astronomy) (modern constant).
