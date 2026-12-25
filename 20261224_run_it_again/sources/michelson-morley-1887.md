# Michelson and Morley, 1887: the ether drift

Tags: [R] reported in the 1887 paper; [C] calculated here; [A] assumed for the simulation; [S] secondary.

## 1. Question
If the Earth moves through a stationary ether, does light take a different time along the motion than across it?

## 2. Apparatus [R]
- Stone about 1.5 m square and 0.3 m thick, on an annular wooden float (1.5 m outside, 0.7 m inside diameter, 0.25 m thick), floating on mercury in a cast-iron trough 1.5 cm thick with about 1 cm clearance. A central pin keeps it concentric and carries no weight.
- Four mirrors at each corner (16 in all), speculum metal, optically plane, 5 cm diameter.
- Beam splitter and compensator plates: plane-parallel, equal thickness 1.25 cm, faces 5.0 x 7.5 cm.
- Repeated reflection makes the path about ten times that of the 1881 instrument: effective arm D about 11 m, or 2 x 10^7 wavelengths of yellow light. (1881: D = 2 x 10^6 wavelengths.)
- Source: Argand burner through a lens. Sodium light to find fringes, then white light for the readings. Telescope turns with the stone. Wooden cover against draughts and temperature change.
- One moving mirror: screw of 100 threads per inch; one turn alters the path by nearly 1000 wavelengths.

## 3. Procedure [R]
- Arms equalised with a wooden rod to tenths of a millimetre, fringes found in sodium light, then the screw turned slowly until coloured fringes appear in white light.
- Stone kept in slow continuous rotation, one turn in six minutes. Sixteen equidistant marks round the trough. At each mark the micrometer cross wire is set on the clearest fringe and the screw-head read. Six turns per run.
- Units: divisions of the screw head. Fringe width 40 to 60 divisions, mean about 50, so 1 division = 0.02 wavelength.
- Runs: noon on July 8, 9, 11 (turning against the clock); about 6 pm on July 8, 9, 12 (with the clock).

Mean readings in wavelengths at marks 16, 1, 2, ... 15, 16 [R; pm row recomputed from the printed mean divisions x 0.02]:
- Noon: .862 .832 .824 .788 .754 .762 .758 .756 .706 .692 .686 .688 .688 .678 .672 .628 .616
- 6 pm: 1.026 1.038 1.050 1.078 1.076 1.082 1.086 1.074 1.068 1.086 1.076 1.084 1.100 1.136 1.144 1.154 1.172

The steady drift over a turn (about 0.25 fringe at noon) is larger than any periodic part. They folded the two half turns together to keep only the part that repeats every 180 degrees.

## 4. Result
- Expected from orbital motion alone: 0.4 fringe. Observed: "certainly less than the twentieth part of this, and probably less than the fortieth part" [R]. So less than 0.02, probably less than 0.01 fringe.
- Relative velocity of Earth and ether "probably less than one sixth the earth's orbital velocity, and certainly less than one-fourth" [R].
- Modern: orthogonal rotating resonators limit the anisotropy to dc/c ~ 1 x 10^-17 (Herrmann et al. 2009); frequency change dv/v = (9.2 +/- 10.7) x 10^-19, 95 percent (Nagel et al. 2015).

## 5. Equations
- Round trip along the motion: 2D/c x 1/(1 - b^2); across: 2D/c x 1/sqrt(1 - b^2); b = v/c.
- Path difference to second order: D b^2 cos(2 theta), theta = angle between one arm and the drift.
- Fringe shift from its mean position: N(theta) = (D b^2 / lambda) cos(2 theta). Peak to peak on turning 90 degrees: 2 D b^2 / lambda.
- Special relativity (what nature does): N = 0 at every angle.
- Constants: c = 299792458 m/s; Earth orbital speed 29.78 km/s [A, standard mean]; lambda 550 nm reproduces D = 2 x 10^7 wavelengths. Valid for b << 1.
- White-light fringes [A]: sum over 400 to 700 nm; colours wash out within a few fringes of zero path difference.

## 6. What goes wrong
- Linear thermal drift (dominant in the data above), different sign from day to day.
- Strain when the stone is stopped: visible for at least half a minute [R]. Hence continuous rotation.
- Vibration: in the 1881 instrument fringes could be seen only at brief intervals even at two in the morning [R].
- Setting error of the cross wire: assume about 1 division, 0.02 fringe, per reading [A].
- Drift pushes the white-light fringe out of view.

## 7. For the visitor
1. Turn the mirror screw until coloured fringes appear.
2. Set the stone turning; at each of the 16 marks put the wire on the central fringe. Six turns.
3. Remove the straight-line drift, fold the half turns, fit a cos(2 theta) curve.
4. Amplitude A gives v = c sqrt(A lambda / D). Compare with 30 km/s. An "ether on" switch shows the curve that was expected.

## 8. Numeric checks [C]
- (29.78 km/s / c)^2 = 9.868e-9.
- D = 11 m, lambda = 550 nm, b^2 = 1e-8: peak to peak 2 D b^2 / lambda = 0.400 fringe. The 1881 case, 2 x 2e6 x 1e-8 = 0.040.
- Same with lambda = 589.3 nm and v = 29.78 km/s: 0.368 fringe.
- Second-harmonic amplitude of the two printed rows after removing the end-to-end line: 0.0116 fringe (noon), 0.0063 fringe (6 pm); expected amplitude was 0.2. Converted to a speed: 7.2 and 5.3 km/s. Method: subtract line through first and last mark-16 values, then discrete Fourier sum over 16 points, k = 2.

## 9. Myths to avoid
- Not a "zero" reading: a small, irregular residue was seen and an upper limit stated.
- The arm was not physically 11 m long; it was folded by the mirrors on a 1.5 m stone.
- The planned repeats at three-month intervals [R, stated intention] are not reported in this paper; do not claim they were done.
- The paper does not conclude that there is no ether. It says the motion must be small enough to refute Fresnel's explanation of aberration.
- The published curves are drawn against one-eighth of the theoretical displacement, not the full one.

## 10. Sources
- Primary, opened: A. A. Michelson and E. W. Morley, "On the Relative Motion of the Earth and the Luminiferous Ether", American Journal of Science 34 (203), 333-345 (1887). https://history.aip.org/exhibits/gap/PDF/michelson.pdf (apparatus p. 337-338, procedure p. 339, tables p. 340, conclusion p. 340-341).
- Modern, abstract opened: S. Herrmann et al., Phys. Rev. D 80, 105011 (2009), https://arxiv.org/abs/1002.1284; M. Nagel et al., Nature Communications (2015), doi 10.1038/ncomms9174, https://arxiv.org/abs/1412.6954.
- Orbital speed 29.78 km/s: standard value, not taken from the paper (the paper uses v/c = 10^-4).
