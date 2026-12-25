# Grangier, Roger and Aspect, 1986: one photon at a beam splitter

Labels: [P] read in the paper itself, text and page images; [S] secondary; [C] calculated; [F] read by eye from a printed figure; [A] assumed.

## 1. Question
Does light announced by the first photon of an atomic pair fire two detectors behind a beam splitter together? Any classical wave model demands at least the chance rate.

## 2. Apparatus
- Calcium two-photon cascade, the source of the earlier Bell tests, excited with two single-line lasers; excitation rate held within a few percent [P]. Wavelengths 551.3 and 422.7 nm: from the 1982 paper, see `aspect-1982.md`; not repeated here.
- First photon opens a gate w = 9 ns for both detectors; intermediate lifetime 4.7 ns [P]. The value 9 ns maximises (1 - alpha)/sigma [P].
- Interferometer: Mach-Zehnder around the same first splitter; both splitters are coatings on one 60 x 120 mm silica plate; mirror moved by a piezo drive; beam 40 mm wide with 25 mrad divergence [P].

## 3. Formulas [P, equations 7a to 8]
- N1 = e1 N; Nt = N1 et (f + Nw); Nr = N1 er (f + Nw); Nc = N1 et er (2 f N w + (N w)^2).
- alpha = Nc N1 / (Nt Nr) = (2 f N w + (N w)^2) / (f + N w)^2. Classical waves: alpha at least 1.
- f(w) = (1 - exp(-w / 4.7 ns)) times a factor slightly above 1 from the angular correlation; "very close to 1".

## 4. Published result [P]
- alpha = 0.18 +/- 0.06, one standard deviation; more than 13 standard deviations below 1. T = 5 hours, N1 about 8800 per second including 300 dark; singles 5 per second (dark 0.02). Classical expectation at least 50 coincidences, found 9.
- This is not the lowest rate in figure 2: one point lies at a lower rate, with a higher ratio and a larger error [F].
- Figure 2: 70 000 gates per second correspond to N w = 1.0.
- Pulsed diode at the same rates and probabilities: obeys the classical inequality; "verified experimentally in detail", no numbers. The paper calls the lamp a "pulsed photodiode".
- Fringe visibility 98.7 +/- 0.5 percent without the gate; above 98 percent with the gate for every alpha. 256 steps of 1/50 wavelength, 1 s each; 15 sweeps added.

## 5. Used in the page
- e1 = 70000 x 9 ns = 6.3e-4 [C]. Second-photon efficiency per side 5.2e-4, from 5 counts per second [C]. Two equal sides [A].
- f(9 ns) = 1, and the shape 1 - exp(-w / 4.7 ns) for other gates [A for the constant].
- Dark counts per gate grow with gate width; dark gates carry only photons of other atoms [A].
- Diode: Nc = Nt Nr / N1 on average, pulse shape 1 ns wide at 3 ns [A].
- Interferometer rate: 17 per second in both outputs together, from about 250 counts in 15 s at the peaks of figure 4 [F]. This is more than 2 x 5 per second given for the first experiment; the paper does not explain the difference.
- Contrast 98.7 percent is an input. Output with one reflection and one passage on each way is bright at zero path difference [C]; which output that was in 1986 is not stated.

## 6. Checks [C]
- Equation 8 at 8800 gates per second (8500 real): N w = 0.121, alpha = 0.205 with f = 1. With false starts and dark counts 0.217.
- Chance number in 5 hours: 5 x 5 / 8800 x 18000 = 51.
- 9 / 50 = 0.18; sqrt(9) / 50 = 0.06.

## 7. Sources
- Primary, read in full: P. Grangier, G. Roger, A. Aspect, Europhysics Letters 1 (4), 173-179 (1986). Copy: https://courses.physics.illinois.edu/phys513/sp2019/reading/week1/GrangierSinglePhoton1986.pdf
- Wavelengths: A. Aspect, P. Grangier, G. Roger, Phys. Rev. Lett. 49, 91 (1982), see `aspect-1982.md`.
- Feeble light in 1909: see `taylor-feeble-light-1909.md`.
