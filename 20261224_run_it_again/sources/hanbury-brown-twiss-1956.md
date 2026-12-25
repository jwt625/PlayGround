# Hanbury Brown and Twiss, 1956: correlated photons, in the lab and from Sirius

Two papers, two instruments. Labels: [P2] = Sirius paper, read in full; [T1] = Table 1 of the lab paper, read from an image; [S] = secondary; [C] = calculated; [A] = assumed.

## 1. Question
Do the intensity fluctuations of light at two detectors stay correlated after photodetection, and can that correlation, measured against detector spacing, give the angular size of a star?

## 2. Apparatus
Lab experiment (Nature 177, 27):
- Mercury arc, one line isolated by filters, 435.8 nm [S, Stony Brook], focused on a small rectangular aperture; half-silvered mirror; two photomultipliers, one movable sideways [S]; band 3 to 27 MHz; signals multiplied and integrated [S, OSTI retrospective].
- Separated position d = 2a = 1.8 cm [T1]. Reading a as cathode half-width (0.9 cm) is an inference. Aperture size and distance: N/A (paper text not obtained).

Sirius (Nature 178, 1046) [P2]:
- Two searchlight mirrors, 156 cm diameter, 65 cm focal length, focusing to an 8 mm spot; photocathode diaphragms 2.5 cm; photomultipliers type 6342, peak quantum efficiency about 16 percent.
- Amplifier band 5 to 45 MHz (overall about 38 MHz); compensating electrical delay; linear mixer; integrating motor with revolution counter.
- Jodrell Bank, 53 deg 14 min N; Sirius at 15.5 to 20 deg elevation. Baselines 2.5 m (projected, north-south) and 5.54, 7.27, 9.20 m (east-west).

## 3. Procedure
Read the correlation counter and the fluctuation counter; quote their ratio C(d), i.e. signal in units of its own rms uncertainty. Lab: cathodes superimposed, then separated. Sirius: observe at each baseline (345, 285, 280, 170 min), divide by the calculated zero-baseline value for that light and time to get the normalised correlation. Dummy runs with small lamps showed no correlation [P2].

## 4. Published result
Lab, correlation / rms, four runs [T1]:

| run | together, measured | together, theory | apart 1.8 cm, measured | theory |
|---|---|---|---|---|
| 1 | +7.4 | +8.4 | -0.4 | about 0 |
| 2 | +6.6 | +8.0 | +0.5 | about 0 |
| 3 | +7.6 | +8.4 | +1.7 | about 0 |
| 4 | +4.2 | +5.2 | -0.3 | about 0 |

Sirius [P2, Table 1]:

| baseline m | 2.5 | 5.54 | 7.27 | 9.20 |
|---|---|---|---|---|
| observed C(d) | +8.50 | +3.59 | +2.65 | +0.83 |
| theory for a point source C(0) | 10.15 | 5.63 | 5.06 | 4.40 |
| theory, 0.0063 arcsec disk, normalised | 0.92 | 0.73 | 0.57 | 0.38 |
| observed, normalised, probable error | 0.84 +/- 0.07 | 0.61 +/- 0.12 | 0.52 +/- 0.13 | 0.10 +/- 0.15 |

- Angular diameter 0.0068 +/- 0.0005 arcsec (probable error). Astrophysical estimate then: 0.0063 within 10 percent.
- Total observing time 18 h, over five months.
- Modern: uniform disk 5.936 +/- 0.016 mas, limb-darkened 6.039 +/- 0.019 mas (VLTI, K band, Kervella 2003). A 1958 re-analysis gave 7.1 +/- 0.55 mas [S].

## 5. Equations
- Thermal light, one polarisation: g2(tau, d) = 1 + |g1(tau)|^2 |gamma(d)|^2.
- Uniform disk: |gamma(d)|^2 = [2 J1(x)/x]^2, x = pi d theta/lambda (monochromatic). They integrated numerically over a wide band [P2], so a single wavelength does not reproduce row 3.
- Correlator output is proportional to N^2 |gamma|^2 (tau_c/T); signal/noise = A * alpha * n * |gamma|^2 * sqrt(B T0/2) with A area, alpha quantum efficiency, n photons per area, time and optical bandwidth, B electrical bandwidth, T0 time (standard form; not checked against their eqs. 1-2). S/N grows as sqrt(T0) and does not depend on optical bandwidth.
- Effective blue wavelength for the simulation: 430 nm [A].
- Simulation shortcut: C = C(0) |gamma|^2 + unit normal deviate. That is exactly how their C is scaled.

## 6. What goes wrong
Shot noise dwarfs the signal; haze (0.25 to 0.75 magnitude lost); night sky and moonlight; pickup between channels (fakes correlation); unequal cable delay; gain drift. Scintillation barely matters: Sirius "scintillating violently" yet 8.50 against 9.35 expected.

## 7. Visitor
1. Lamp: overlap the cathodes, integrate, watch correlation climb out of noise as sqrt(time). Slide one by 1.8 cm: gone.
2. Sirius: match the delay, then integrate at four baselines.
3. Normalise, drag a disk diameter to fit the four points.
4. Compare with 6.8 +/- 0.5 mas, then the modern 6.0.

## 8. Checks [C, Python]
- Observed C/C(0): 0.837, 0.638, 0.524, 0.189. The first three match row 4 within rounding of the inputs; the last (0.189 against the printed 0.10 +/- 0.15) does not. Use the printed table; do not derive one from the other.
- Weighted fit of printed row 4, monochromatic 430 nm: 6.72 mas with free zero level (0.93), 7.14 mas with zero level fixed at 1.
- |gamma|^2 at 430 nm for 2.5 / 5.54 / 7.27 / 9.20 m: 6.3 mas gives 0.925 / 0.674 / 0.497 / 0.311; 6.8 mas gives 0.913 / 0.629 / 0.439 / 0.250. First null for 6.3 mas: 17.2 m. (Their wide-band theory row is higher at long baselines: 0.38 at 9.20 m.)
- Lab, together: measured/theory summed = 25.8/30.0 = 0.86; apart: mean +0.38, consistent with 0 +/- 0.5.

## 9. Myths and traps
- Not detection of individual photon pairs: it was analogue noise correlation.
- Not explained only by quantum theory: classical wave noise predicts it. Laser light shows no such excess.
- Sirius errors are probable errors (50 percent), not standard deviations: multiply by 1.48.
- No fringes and no phase are recorded: only size, not image.
- Lab band and Sirius band differ (3-27 and 5-45 MHz).

## 10. Sources
- Primary: R. Hanbury Brown, R. Q. Twiss, Nature 178, 1046-1048 (1956), doi:10.1038/1781046a0, read at https://galileo-unbound.blog/wp-content/uploads/2021/01/hanburybrownn56.pdf
- Primary, table image only: Nature 177, 27-29 (1956), doi:10.1038/177027a0; image at https://laussy.org/wiki/Correlation_between_Photons_in_two_Coherent_Beams_of_Light (publisher page is paywalled).
- Kervella et al., A&A 408, 681 (2003), https://arxiv.org/abs/astro-ph/0306604
- Secondary: "The Twiss-Hanbury Brown Controversy", https://www.osti.gov/etdeweb/servlets/purl/593669 (3-27 MHz); https://www.stonybrook.edu/laser/_mattbelzer/HBT/Computational-HBT.pdf (435.8 nm); https://skullsinthestars.com/2024/12/01/hanbury-brown-and-twiss-and-their-impossible-interferometer-1956/ (layout). The 7.1 mas figure: search excerpt of https://arxiv.org/abs/1010.3790, not opened.
