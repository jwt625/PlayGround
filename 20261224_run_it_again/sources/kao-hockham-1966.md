# Kao and Hockham, 1966: how clear could glass be?

Labels: [P] = paper read; [N] = Kao's Nobel lecture; [C] calculated; [A] assumed.

## 1. Question
Is the loss of glass fibre a law of nature or a matter of dirt, and what loss would make a fibre useful for communication?

## 2. Apparatus [P]
- Theory plus two sets of experiments. Optical: helium-neon laser (6328 angstrom) and a gallium arsenide laser launched into cladded fibres, core of "signal-yellow" glass, core sizes 3 to 13 um, set in epoxy in capillary tubes with polished ends. Single mode at 6328 angstrom for cores under 4 um.
- Microwave scale models near 10 GHz: corrugated metal rods, for bending and radiation loss.
- Loss data of glasses, fused quartz and polymethyl methacrylate plotted against wavelength.
- Follow-up loss measurements [N]: home-made single-beam spectrophotometer, sensitivity 21.7 dB/km; commercial ones about 43 dB/km. Later a double-beam instrument.

## 3. Procedure
In 1966 the fibre loss itself was not measured to 20 dB/km: bulk loss was collected and argued down to its causes. For the visitor's instrument, use the later method: compare transmission of a long and a short sample of the same glass, so that surface reflections cancel. Unit: dB/km.

## 4. Published result [P]
- Best glass then: 0.05 percent per cm, about 200 dB/km. Plexiglas-type plastic about 600 dB/km at 0.7 um.
- Iron: 1 part per million of ferrous ion estimated to give less than 20 dB/km at band centre; ferrous band near 1 um, ferric near 0.4 um.
- Scattering of glass set at 1000 C: about 1 dB/km, following 1/wavelength^4.
- "The required loss figure of around 20 dB/km is much higher than the lower limit of loss figure imposed by fundamental mechanisms."
- Design: core about one wavelength across, overall about 100 wavelengths, core index about 1 percent above cladding, capacity above 1 Gc/s, tolerance about 10 percent.
- Afterwards [N]: Infrasil fused quartz 5 dB/km near 0.85 um; Corning 1970, 17 dB/km at 0.633 um; two years later 4 dB/km.
- Modern best silica fibre: 0.1419 dB/km (Sumitomo Electric press release, 2017-03-22, opened: https://global-sei.com/company/press/2017/03/prs029.html ).

## 5. Equations
- Loss: P(L) = P0 10^(-a L/10), a in dB/km. From fractional loss q per cm: a = -10 log10(1 - q) x 1e5.
- Two-length (cut-back) method: a = 10 log10(P_short/P_long)/(L_long - L_short).
- Bulk sample with two faces: T = (1 - R)^2 10^(-a L/10), R = ((n-1)/(n+1))^2 (about 4 percent).
- Budget: a(lambda) = A_uv + B/lambda^4 + sum over impurities c_i a_i(lambda) + infrared edge. Take B = 1 dB/km at the reference wavelength [value P; the paper gives order of magnitude, wavelength near 1 um A].
- Iron bands: Gaussian, centres 0.4 and 1 um [P], widths [A].
- Single mode: V = pi d sqrt(n1^2 - n2^2)/lambda < 2.405.

## 6. What goes wrong
Dirty or misaligned end faces dwarf the bulk loss ("surface effects could easily be ten times worse" [N]); source drift between the two readings; stray light in the cladding; bends; short samples (20 dB/km over 20 cm is only 0.1 percent).

## 7. Visitor
1. Measure a window-glass rod, short and long: hundreds to thousands of dB/km.
2. Remove iron step by step, watch the two iron bands sink.
3. Find what remains: the 1/wavelength^4 floor near 1 dB/km.
4. Cross the 20 dB/km line and compute how far 1 percent of the light travels.

## 8. Checks [C]
- 0.05 percent per cm: 217 dB/km (paper: about 200). 0.2 percent per cm: 869 dB/km by the same formula; the paper prints about 600, so do not derive one from the other.
- 20 dB/km: 1 percent of the light left after 1 km. 200 dB/km: 1e-20 after 1 km, 1 percent after 100 m.
- 20 dB/km over a 20 cm sample: transmission 0.99908.
- V for d = 4 um, n1 = 1.51 and 1 percent step [index A], 632.8 nm: 4.21, above 2.405; so the actual index step of the yellow fibre must have been smaller than 1 percent, or the "single-mode under 4 um" refers to a smaller step. Do not combine these numbers in the display.

## 9. Myths and traps
- They did not make a low-loss fibre. They showed it was not forbidden.
- Glass light-guides existed before; the new points were single-mode cladded design and the impurity argument.
- 20 dB/km was a target for usefulness, not a physical limit. The paper puts the best glass of the day at about 200 dB/km; do not show 1000 as its figure.
- Total internal reflection sketches with bouncing rays do not describe a single-mode core one wavelength wide.

## 10. Sources
- Primary: K. C. Kao, G. A. Hockham, "Dielectric-fibre surface waveguides for optical frequencies", Proc. IEE 113 (7), 1151-1158 (1966), doi:10.1049/piee.1966.0189. Read at http://www.coseti.org/pdf/iee-66-kao.pdf
- C. K. Kao, "Sand from centuries past: send future voices fast", Nobel lecture 2009: https://www.nobelprize.org/uploads/2018/06/kao_lecture.pdf

## 11. Used in the page
- Paper opened again on 2026-12-24: 0.05 percent per cm is given for 1 um, about 200 dB/km; plastic 0.2 percent per cm, about 600 dB/km at 0.7 um; address Harlow, Essex.
- Losses put in: glass 217 dB/km (from 0.05 percent per cm), plastic 600, fused quartz 5. Lengths 5 to 40 cm, error of one mounting 0.004 dB, dust 0.03 to 0.06 dB in one mounting of five, indices 1.51, 1.49, 1.457 [all A].
- Iron and scattering are told in the story only; they are not simulated.
