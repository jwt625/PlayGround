# Compton, 1923: X-rays that lose energy when scattered

Tags: [R] reported in the May 1923 paper; [C] calculated here; [A] assumed for the simulation.

## 1. Question
When X-rays scatter from a light element, does the wavelength stay the same, as wave theory requires, or grow by an amount fixed by the angle, as a particle collision requires?

## 2. Apparatus
- X-ray tube with molybdenum target; graphite scatterer; scattered beam taken at 90 degrees; slits; calcite crystal spectrometer [R, text of p. 494 and Fig. 4].
- Primary and scattered spectra taken with the same slits, crystal and tube voltage. Zero of angle fixed by finding first-order lines on both sides [R].
- Tube voltage, current, slit widths, distances: N/A in the May paper; some are in the second paper, next line. The May paper says a description of the experiment is still to be published. Do not invent them; label any chosen value as assumed.
- A second paper (Physical Review 22, 409, November 1923) reports molybdenum rays scattered by graphite at 45, 90 and 135 degrees. The abstract and a facsimile of pages 410 and 411 were seen [R]: graphite R in line with slits 1 and 2; target to graphite about 2 cm, tube and graphite inside a lead box; slits about 18 cm apart, 2 cm long, 0.01 cm wide; calcite; Bragg spectrometer with ionization chamber; tube at 1.5 kW.
- Moving part: Fig. 1 of that paper shows tube, graphite, slits and crystal for one angle only. The slits pass through the wall of the lead box, so the spectrometer hardly went round the graphite; moving the tube would fit, but the two pages do not say so. The turning arm on the page is our choice.

## 3. Procedure
Turn the crystal in small steps of glancing angle, read the intensity at each step, for the direct beam and then the scattered beam. Read off the glancing angle of the K-alpha peak; convert by Bragg's law. Angles in degrees, wavelengths in angstrom. Figure 4 covers small first-order angles, roughly 5 to 8 degrees for the K lines [C].

## 4. Result
- Theory [R]: shift = 0.0484 sin^2(theta/2) angstrom, i.e. (2h/mc) sin^2(theta/2).
- Molybdenum K-alpha [R]: primary 0.708, scattered at 90 degrees 0.730; shift 0.022 (experiment), 0.024 (theory).
- Gamma rays from radium C, wavelengths deduced from absorption in lead [R]: primary 0.022; at 45 degrees 0.030 (calc. 0.029); at 90 degrees 0.043 (calc. 0.047); at 135 degrees 0.068 (calc. 0.063).
- No uncertainty is stated for the 0.022. The November abstract reports each line split into an unmodified and a modified line.
- Modern: h/(m c) = 0.0242631 angstrom [C from CODATA constants].

## 5. Equations
- L' - L = (h/mc)(1 - cos theta); independent of L and of the target.
- Bragg: n L = 2 d sin(glancing angle); calcite d = 3.029 angstrom [A, standard value; the May paper as read does not state it].
- Photon energy keV = 12.39842 / L(angstrom). Recoil energy = E - E'. Recoil angle: cot(phi) = (1 + E/511 keV) tan(theta/2).
- Line shapes [A]: two peaks at the unmodified and modified wavelengths, width set by slits and electron motion. K-alpha doublet 0.70930 / 0.71359, K-beta 0.63229 angstrom [A, modern tables, not checked in a source for this file].
- Relative strength of the two peaks: treat as adjustable. The Klein-Nishina formula came later (1929); it may be used for intensity but was not available to Compton.

## 6. What goes wrong
- Finite slits: peaks must be narrower than 0.2 degree of glancing angle to be separated at 90 degrees (see checks).
- Few counts: the scattered beam is far weaker. The paper notes the primary spectrum is plotted "on a much smaller scale".
- Unmodified line from tightly bound electrons, stronger for heavy scatterers and small angles.
- Zero error of the spectrometer: cancel by measuring on both sides.
- Range of scattering angles accepted by the slits smears the shifted peak.

## 7. For the visitor
1. Scan the direct beam; find K-alpha.
2. Put in the graphite, set the arm (our choice, see section 2) at 90 degrees, scan again: two peaks.
3. Repeat at 45 and 135 degrees.
4. Plot shift against 1 - cos(theta). The slope is h/mc; compare with 0.0243. Swap the scatterer: the shift does not move.

## 8. Numeric checks [C]
- h/(m c) = 0.0242631 angstrom; shifts at 45, 90, 135, 180 degrees: 0.007106, 0.024263, 0.041420, 0.048526.
- For L = 0.708: scattered wavelength at 90 degrees 0.73226; photon 17.512 keV before, 16.932 keV after; recoil 0.580 keV at 44.0 degrees.
- Calcite glancing angle, d = 3.029: 0.708 at 6.712 degrees, 0.730 at 6.921 degrees; separation 0.21 degree.

## 9. Myths to avoid
- The wavelength shift is the same for every incident wavelength; the energy loss is not.
- Compton measured about 0.022, not 0.0243; the latter is the modern constant.
- The gamma-ray values were estimated from absorption, not measured with a crystal.
- The first paper shows one molybdenum curve, at 90 degrees. The well-known multi-angle set belongs to the later paper.
- Electron recoil tracks were not observed in this experiment.

## 10. Sources
- Primary, opened and read: A. H. Compton, "A Quantum Theory of the Scattering of X-rays by Light Elements", Physical Review 21, 483-502 (1923), doi 10.1103/PhysRev.21.483. Scan: https://history.aip.org/exhibits/gap/PDF/compton.pdf (abstract p. 483, molybdenum test p. 494-495, Table I p. 496).
- Abstract only, seen through a search listing: A. H. Compton, "The Spectrum of Scattered X-Rays", Physical Review 22, 409-413 (1923), doi 10.1103/PhysRev.22.409.
- Opened: A. H. Compton, Nobel Lecture, 1927, https://www.nobelprize.org/uploads/2018/06/compton-lecture.pdf (background; no numbers taken from it here).
