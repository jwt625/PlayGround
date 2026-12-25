# Pound and Rebka, 1960: the weight of a photon

Labels: [P] = primary paper read; [C] = calculated here; [A] = assumption; [S] = secondary.

## 1. Question
Does a photon lose frequency climbing in the Earth's gravity, by g*h/c^2, over a height that fits in a building?

## 2. Apparatus [P]
- Gamma line: 14.4 keV of Fe-57, recoil-free (Moessbauer) emission and absorption.
- Source: 0.4 curie of 270-day Co-57, electroplated on one side of a 2 in diameter, 0.005 in thick Armco iron disk, heated to 900-1000 C for one hour in hydrogen; cobalt diffused in about 3e-5 cm.
- Absorber: seven units, each about 80 mg of iron enriched to 31.9 percent Fe-57, plated on a 3 in diameter, 0.040 in beryllium disk; absorbs about 1/3 of the recoil-free gammas. Behind each: 3 in x 1/4 in NaI(Tl) crystal on a Dumont 6363 photomultiplier.
- Path: 74 ft operating baseline in the enclosed tower of the Jefferson Physical Laboratory, Harvard. 16 in diameter Mylar bag with flowing helium (about 30 l/h) to cut air absorption.
- Source moved sinusoidally by a ferroelectric or moving-coil transducer, 10 to 50 Hz, plus a slow constant velocity from a clock-driven hydraulic cylinder for calibration.
- Monitor absorber 3 ft from the source, 1 in crystal.
- Thermocouple between source and absorber; averages known to 0.03 C.

## 3. Procedure [P]
Counts in the quarter cycle around maximum velocity go to one scaler, the opposite quarter to another. The difference measures the offset between emission and absorption lines. Known constant Doppler velocities (+ and -) calibrate sensitivity, about 1/3 of the time. Correct for temperature. Interchange source and detector, repeat. Subtract: up minus down is gravity; the average is an instrument offset. Unit: fractional frequency shift x 1e-15.

## 4. Published result
- First four days (Table I): source at bottom, weighted average -19.7 +/- 0.8; source at top -15.5 +/- 0.8; difference -4.2 +/- 1.1 (all x 1e-15) [P].
- All data, about 10 days: -(5.13 +/- 0.51)e-15, against a predicted -4.92e-15 for the two-way height difference of 148 ft [P].
- Ratio measured/predicted: +1.05 +/- 0.10 [P]. (5.13/4.92 = 1.043 [C]; the paper prints 1.05.)
- Later: Pound and Snider 1964-65 reached about 1 percent [S]. Galileo satellites 2018: deviation from general relativity, redshift alone, (4.5 +/- 3.1)e-5 (Herrmann et al., open copy, conclusions); (+0.19 +/- 2.48)e-5 is from P. Delva et al., Phys. Rev. Lett. 121, 231101 (2018), https://arxiv.org/abs/1812.03711 [abstract] (corrected in review, 2026-12-24).

## 5. Equations
- Shift, one way: dv/v = g h/c^2. Two-way difference: 2 g h/c^2. g = 9.80665 m/s^2 assumed standard; c = 299792458 m/s.
- Doppler: dv/v = v/c. Cancelling velocity v = g h/c.
- Absorption: Lorentzian transmission N(v) = N0 [1 - f/(1 + ((v - v0)/(G/2))^2)]. Use G = 0.194 mm/s as the ideal minimum FWHM (twice the natural width); a real line is broader [C, A]. f: choose, labelled assumed.
- Slope method: with modulation +/-vm, difference/sum is proportional to v0 near zero. Best near the steepest slope.
- Temperature: d(v)/v per kelvin = -(specific heat)/(2 c^2). Classical limit 3k/(2 M c^2) = 2.43e-15 per K; Debye 420 K [P value] at 300 K gives 2.21e-15 per K [C]. The hotter emitter is redder.

## 6. What goes wrong
- Temperature: "a difference of 1 C would produce a shift as large as that sought" [P]; 0.6 C equals the whole effect at the scale they criticise in a rival experiment [P].
- Source-absorber offset: about four times the up/down difference [P]. Absorber units ranged from about -8 to -28 (x 1e-15) in Table II.
- Counting statistics: the shift is less than 1e-2 of the line width, so millions of counts are required.
- Gain and discriminator drift; hence the two scalers and interleaved calibration.

## 7. Visitor
1. Calibrate: apply +v and -v (several times the gravity shift, um/s) and record the count asymmetry.
2. Count with the source at the bottom; read the thermocouple; correct.
3. Swap ends and repeat.
4. Subtract the two, divide by 2 g h/c^2: ratio to theory, compare with 1.05 +/- 0.10. A visitor who skips the swap gets a wrong answer several times too big.

## 8. Checks [C, Python]
- h = 74 ft = 22.555 m: g h/c^2 = 2.461e-15 one way, 4.922e-15 two way (paper: 4.92e-15).
- Cancelling velocity g h/c = 7.378e-7 m/s = 0.738 um/s.
- Table I: -19.7 - (-15.5) = -4.2.
- Natural linewidth: half-life 98.3 ns (assumed standard value, not opened here), 14.4125 keV: G/E = 3.22e-13, doubled 6.44e-13 = 0.193 mm/s. Gravity one way is 0.38 percent of that.

## 9. Myths and traps
- "2.5e-15" and "4.9e-15" are both right: one way and two way.
- The raw shift in either direction is dominated by non-gravitational offset. Only the difference counts.
- They did not measure the falling photon with a moving-to-resonance null; they used slope asymmetry with sinusoidal modulation.
- 1 percent accuracy belongs to Pound and Snider, not to 1960.
- It tests the equivalence principle; it does not distinguish general relativity's field equations.

## 10. Sources
- Primary: R. V. Pound, G. A. Rebka Jr., "Apparent weight of photons", Phys. Rev. Lett. 4, 337-341 (1960). doi:10.1103/PhysRevLett.4.337. Read at https://faculty.cst.temple.edu/~tuf43817/PHYS4702/F15/PoundRebka.pdf (sections 2 to 4, 6). The scan's text layer scrambles the rows of Table I; only its averages are used.
- S. Herrmann et al., Phys. Rev. Lett. 121, 231102 (2018), https://arxiv.org/abs/1812.09161 (modern limit).
- Secondary for Pound and Snider: search-result summaries of a Physics Today note; not opened. Exact later value: N/A here.
