# Rubens and Kurlbaum, 1900: heat rays that broke Wien's law

Tags: [R] reported in the paper; [C] calculated here; [A] assumed.

## 1. Question
At very long wavelengths, does the radiation of a black body level off with temperature (Wien) or keep rising in proportion to it (Rayleigh, Planck)?

## 2. Apparatus [R]
- Water-cooled diaphragm at 20 C, opening 1 cm; a second diaphragm limits the cone; water-cooled shutter.
- Black bodies: liquid-air cooled (-188 C), solid carbon dioxide and ether (-80 C), steam (100 C), electrically heated ones up to about 1500 C (openings 12 and 30 mm). Temperatures by Le Chatelier thermocouple.
- Residual rays: the beam is reflected several times from polished crystal faces. Only the narrow band where the crystal reflects like a metal survives.
  - Fluorite, 4 reflections: 24.0 and 31.6 micrometres, the second enhanced by a factor 1.2^4 = 2.0 in relative reflection.
  - Rock salt, 5 then 6 reflections: mean 51.2 micrometres.
- Silvered condensing mirror, thermopile, shielded galvanometer; deflections in millimetres.

## 3. Procedure [R]
Set a crystal, bring each black body to temperature, open the shutter, read the deflection. Zero is a body at room temperature (20 C). Correct for galvanometer drift and for impurity (short-wave leakage), found by inserting a rock salt plate that stops the residual rays but passes 90 percent of the impurity.

## 4. Result [R]
Deflection E relative to 20 C, all curves scaled to 132 at 1000 C.
| t, C | T, K | Fluorite obs. | Fluorite Planck | Rock salt obs. | Rock salt Planck | Rock salt Wien | Rock salt Rayleigh |
|---|---|---|---|---|---|---|---|
| -188 | 85 | -15.5 | -15.0 | -20.6 | -21.9 | -107.5 | -19 |
| -80 | 193 | -9.4 | -9.3 | -11.8 | -12.0 | -48.0 | -11.5 |
| 20 | 293 | 0 | 0 | 0 | 0 | 0 | 0 |
| 250 | 523 | +30.3 | +28.8 | +31.0 | +30.4 | +63.5 | +28.5 |
| 500 | 773 | +64.3 | +62.5 | +64.5 | +63.8 | +96 | +62.5 |
| 750 | 1023 | +98.3 | +96.7 | +98.1 | +97.2 | +118 | +97 |
| 1000 | 1273 | +132 | +132 | +132 | +132 | +132 | +132 |
| 1250 | 1523 | +167 | +167.5 | +164.5 | +166 | +141 | +167 |
| 1500 | 1773 | +201.5 | +202 | +196.8 | +200 | +147.5 | +202 |

Signs of the sub-zero rows restored from the text (the scan drops them). Wien's curve can never pass +194 on this scale; the measurements already reach it. Verdict: Planck and Lummer-Jahnke fit within error; Planck preferred for simplicity. No single uncertainty is quoted.
Modern: c2 = hc/k = 14388 micrometre kelvin [C]; Planck's law is exact for a black body.

## 5. Equations
- Planck: E = C L^-5 / (exp(c2/(L T)) - 1). Wien: C L^-5 exp(-c2/(L T)). Rayleigh 1900 (as they used it): C L^-4 T exp(-c2/(L T)).
- Signal = a [E(L, T) - E(L, 293 K)], a fixed by the 1000 C point. For fluorite add 24.0 and 31.6 micrometres, second weighted by 2.
- Long-wave limit: E proportional to T - c2/(2L) + ...
- Impurity [R]: proportional to T^4; for rock salt with six reflections nearly 8 percent of the signal at 1474 C.
- Reflectivity filter: signal passes as R(L)^n for n reflections.

## 6. What goes wrong
- Too few crystal faces: ordinary heat leaks in and grows as T^3 relative to the signal.
- Tiny signals: a full-scale deflection of a couple of hundred millimetres; galvanometer drift.
- Room-temperature diaphragm: colder sources give negative deflections. Keep the sign.
- Water vapour absorption in the beam [A, not discussed in the pages read].

## 7. For the visitor
1. Choose rock salt; add reflecting faces until the leakage is small.
2. Take readings from liquid air to 1500 C.
3. Overlay Wien, Rayleigh, Planck, all pinned at 1000 C.
4. Fit c2 with Planck's formula; from it c2 = hc/k. Try 24 micrometres and see how the disagreement shrinks.

## 8. Numeric checks [C], c2 = 14388
- Planck, 51.2 micrometres, pinned to 132 at 1273 K, zero at 293 K: 85 K -22.5; 193 K -12.2; 523 K 30.2; 773 K 63.9; 1023 K 97.9; 1523 K 166.2; 1773 K 200.3.
- Wien, same: 63.4, 98.4, 118.7, 132, 141.3, 148.2 for 523 to 1773 K.
- Fluorite two-band Planck: 523 K 28.2; 1773 K 203.0.
Differences from the printed columns (about 1 unit) come from the slightly different constant they used; accept 2 units.

## 9. Myths to avoid
- Planck did not start from an "ultraviolet catastrophe". The trouble was in the far infrared, and the data were these.
- Rayleigh's 1900 formula carried an exponential factor; it is not the bare Rayleigh-Jeans law.
- Rubens and Kurlbaum did not measure the whole spectrum here; they fixed the wavelength and changed the temperature.
- The story of Rubens telling Planck over Sunday tea is not in this paper; N/A here, leave it out.

## 10. Sources
- Primary (authors' English version), opened and read: H. Rubens and F. Kurlbaum, "On the Heat-Radiation of Long Wave-Length Emitted by Black Bodies at Different Temperatures", Astrophysical Journal 14, 335-348 (1901), doi 10.1086/140874, from the Berlin Academy report of 1900 Oct 25. Copy: https://ifsc.usp.br/lavfis/wp-content/uploads/2025/03/On-the-Heat-Radiation-of-Long-Wave-Length-Emitted-by-Black-Bodies-at-Different-Temperatures.pdf (apparatus p. 340-343, tables p. 347-348).
- Longer German version: Annalen der Physik 4, 649-666 (1901), adds quartz residual rays at 8.85 micrometres (stated in the note to the English version); record https://zenodo.org/record/1423999
- Planck's formula is cited there as Verh. Deutsch. Phys. Ges. 2, 1900 Oct 19; that paper was not opened.
