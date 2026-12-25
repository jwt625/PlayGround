# Millikan, 1916: Planck's h from the photoelectric effect

Tags: [R] reported in the 1916 paper; [C] calculated here; [A] assumed for the simulation.

## 1. Question
Does the maximum energy of electrons thrown out of a metal by light rise in a straight line with frequency, and is the slope Planck's h divided by the electron charge?

## 2. Apparatus [R]
- Evacuated glass tube with a wheel carrying cast cylinders of sodium, potassium and lithium. A rotary knife, driven from outside by magnets, shaves a fresh surface inside the vacuum. Results given for sodium and lithium only (an accident ended the potassium).
- Pressure: down to about 10^-7 mm of mercury by molecular pump; but the best sodium curve was taken with as much as 0.01 mm of gas, because the contact potential was then steady.
- Source: Heraeus quartz mercury lamp, Hilger monochromator, slit width 0.01 inch (up to 0.04 inch for the weak lines 2535 and 2650).
- Mercury lines (angstrom): 5461, 4339.4, 4046.8, 3650.2, 3125.5, 2534.7 (2399 also listed).
- Electrons are caught in a gauze Faraday cylinder of oxidised copper. Dolezalek electrometer, 2500 mm per volt, read to about 0.2 mm; each point is the deflection gathered in 30 s of light.
- Contact potential measured in the same vacuum by the Kelvin method. Weston voltmeter certified to 0.1 percent.

## 3. Procedure [R]
For each line, set the retarding voltage, open the light for 30 s, read the deflection in mm. Plot deflection against voltage close to the foot, extrapolate to zero: that voltage is the stopping potential. Plot stopping potential against frequency; the slope is h/e.

Sodium, Table I [R]; volts (retarding unless signed) : deflection mm
- 5461: 2.257:28, 2.205:14, 2.152:7, 2.100:3
- 4339: 1.581:44, 1.629:20, 1.576:10, 1.524:4 (first voltage as printed; the even 0.052 V steps suggest a misprint for 1.681)
- 4047: 1.576:82, 1.524:55, 1.471:36, 1.419:24, 1.367:3 (last deflection as printed; the run of values suggests 13)
- 3650: 1.157:67.5, 1.105:36, 1.0525:19, 1.0002:11, .9478:4
- 3126: .5812:52, .5288:29, .4765:12, .4242:5, .3718:2.5
- 2535: -.0576:68, +.0576:38, +.1620:26, +.2670:16.5, +.3720:8

Signs: the paper says every curve except 2535 cuts the voltage axis on the negative side, because the contact potential (about 2.5 V) already opposes the electrons and the meter must help them. So plot the first five columns at minus the tabulated value; 2535 is tabulated with its own sign. With this convention the current falls as the plotted voltage rises, for every line.

## 4. Result
- Slope for sodium: 4.124e-15 V s from the best curve set; mean of nine fast two-line comparisons 4.131e-15; adopted 4.128e-15 [R].
- h = 6.569e-27 erg s (sodium), 6.584e-27 (lithium, perhaps 1 percent); final h = 6.57e-27 erg s "with a precision of about .5 per cent" [R], using his e = 4.774e-10 esu.
- Threshold for that sodium surface after adding the measured contact potential 2.51 V: 43.9e13 Hz, 6800 angstrom [R].
- Modern (exact by definition): h = 6.62607015e-34 J s, e = 1.602176634e-19 C, h/e = 4.135668e-15 V s. His h is 0.85 percent low; his slope only 0.19 percent low. Most of the gap is his value of e [C].

## 5. Equations
- Vmax = (h/e)(f - f0) for f > f0; no emission below f0, whatever the intensity.
- Applied voltage at which current stops: V_applied = (h/e)(f - f0) - K, K = contact potential between emitter and collector. Contact potential shifts the line, never the slope.
- Current near the foot [A]: I = S (Vs - V)^2 for V < Vs, 0 otherwise, plus a small stray-light foot; S proportional to intensity. The square law is a simulation choice that resembles the tabulated curvature; the paper does not claim it.
- Deflection = I x 30 s. Validity: ignores temperature smearing (about 0.025 eV at room temperature) and energy losses inside the metal.

## 6. What goes wrong [R unless marked]
- Contact potential between 0.4 and 3.0 V, changing quickly after shaving.
- Stray short-wave light gives a flat "foot" that moves the apparent intercept. Filters or good blackening cure it; he ignored deflections under 3 mm.
- Reflected light falling on the collector makes a reverse current; oxidised copper chosen because its threshold lies at about 2535 angstrom, so the sodium lines do not excite it.
- Photocurrents decay to a third or a quarter in half an hour in high vacuum.
- Short range of frequencies magnifies slope error. Intercept error at most about 0.02 V.

## 7. For the visitor
1. Shave the metal; choose a mercury line.
2. Step the retarding voltage, take 30 s deflections, find the voltage where the current vanishes. Repeat for five or six lines.
3. Change the lamp brightness: the current changes, the stopping voltage does not.
4. Fit the line. Slope x e = h. Compare with 6.57 and 6.626. Measure K by the Kelvin plate and shift the line to find the threshold.

## 8. Numeric checks [C]
- Frequencies c/lambda (10^13 Hz): 54.90, 69.09, 74.08, 82.13, 95.92, 118.28 for the six lines.
- Expected applied stopping voltages with slope 4.128e-15, f0 = 43.9e13, K = 2.51 V: -2.056, -1.470, -1.264, -0.932, -0.363, +0.560 V. They agree with where Table I runs to zero.
- 4.128e-15 V s x 4.774e-10 esu / 299.792 = 6.574e-27 erg s (paper prints 6.569). With the modern e: 6.614e-34 J s.
- Mean of the nine slopes 4.11, 4.14, 4.10, 4.12, 4.24, 3.98, 4.04, 4.24, 4.21 = 4.131.

## 9. Myths to avoid
- Millikan did not think he had proved light quanta. The 1916 text calls the hypothesis "bold, not to say ... reckless", and speaks of a form of quantum theory "now ... pretty generally abandoned", while stating that the equation fits every test.
- The stopping voltage read on the meter is not hf minus the emitter's work function; the contact potential must be handled.
- The best curve was not taken in the best vacuum.

## 10. Sources
- Primary, opened and read: R. A. Millikan, "A Direct Photoelectric Determination of Planck's 'h'", Physical Review 7, 355-388 (1916), doi 10.1103/PhysRev.7.355. Copy used: https://faculty.kfupm.edu.sa/phys/akmekki/Phys212-Millikanpaper.pdf (tube p. 361-362, errors p. 364-370, Table I p. 372, slope p. 374, Table II p. 375, lithium p. 376, summary p. 388).
- Repository record (search result only): https://resolver.caltech.edu/CaltechAUTHORS:20131203-155712735
- Modern constants: SI defining values.
