# Optical molasses, 1985, and the 1988 surprise

Labels: [P] primary read (Lett et al., J. Opt. Soc. Am. B 1989, the full account by the 1988 group); [Ab] abstract or excerpt only; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
How cold do atoms get in six crossed laser beams, and is the Doppler limit really the floor?

## 2. Apparatus
- Bell Labs, 1985: pulsed sodium source, slowed by a frequency-chirped laser to about 30 m/s; three orthogonal pairs of beams with two laser frequencies about 1.7 GHz apart to stop optical pumping; volume about 0.2 cm^3 [Ab, and P quoting it].
- NIST (then NBS), 1988: three orthogonal retroreflected pairs at 589 nm, each pair linearly polarised at right angles to the others; Gaussian 1/e^2 radius 4 mm cut to 9 mm; total power up to 45 mW; saturation intensity 6 mW/cm^2; line width 10 MHz [P].
- Probe beam one or two molasses diameters below (or above) for time of flight [P].

## 3. Procedure and reading
- 1985, release and recapture: beams off for some milliseconds, then on. The fraction of fluorescence left gives the spread in speed.
- 1988, time of flight: release, then record fluorescence in the probe against time, ms. Fit the curve for temperature, uK.

## 4. Published result
- 1985: 240 (+200, -60) uK at a detuning "not well known", close to the Doppler limit [P, quoting it]. Decay about 0.1 s [Ab].
- 1988: 43 +/- 20 uK where 240 uK was thought the floor [Ab].
- 1989: about 25 uK, coldest at a detuning of several line widths, where Doppler theory predicts heating [P].
- Longest molasses lifetime seen: 625 ms [P]. Temperature falls roughly in line with power, and with larger detuning (Figs. 16, 20) [P].
- Cesium: Doppler limit 120 uK [P]; a NIST history page gives later sub-Doppler values of 1 to 2 uK [S].

## 5. Equations
- Force from one beam pair at low intensity, detuning d (negative = red), s = I/I0:
  F(v) = hbar k (G/2) s [1/(1 + (2(d - k v)/G)^2) - 1/(1 + (2(d + k v)/G)^2)], with G = 2 pi x line width.
- Doppler temperature: k_B T = (hbar G/4)(2|d|/G + G/(2|d|)); smallest hbar G/2 at d = -G/2.
- Below Doppler: T proportional to I/|d| at large detuning, ending near a few recoil energies.
- Recoil temperature: (hbar k)^2/(M k_B). Sodium M = 22.990 u.
- Time of flight: height z(t) = z0 + v t - g t^2/2.

## 6. What goes wrong
- Stray magnetic field: the first runs were about 50 uT from the best zero; it matters at the 3 uT level later [P]. Fig. 19: over 100 uK at 100 uT [P].
- Light left on, or slow shut-off, changes the temperature measured [P, Figs. 16 to 18].
- Finite size of cloud and probe: the 1988 systematic estimate was 20 uK [P].
- 1985: release and recapture depends on knowing the molasses size.

## 7. Visitor steps
1. Set the detuning and find the glow; block a beam and see it blow away.
2. Release and recapture at half a line width: about 240 uK. The Doppler theory seems right.
3. Put the probe above the molasses: no signal. Below: a strong pulse. The atoms are too cold to rise.
4. Fit time of flight against detuning and lay the Doppler curve on top: the points go down where the curve goes up. Then spoil it with a magnetic field.

## 8. Checks [C]
- Doppler limit for sodium: 240 uK for a 10 MHz line; 235 uK for 9.795 MHz [A].
- Recoil speed 2.95 cm/s; recoil temperature 2.40 uK.
- One-dimensional rms speed: 29.5 cm/s at 240 uK (paper: 30); 12.5 cm/s at 43 uK.
- Rise v^2/(2g) at that speed: 4.4 mm at 240 uK; 0.79 mm at 43 uK.

## 9. Myths and mistakes
- Molasses is not a trap: it slows but does not pull back to the centre. Atoms diffuse out.
- The surprise was not a better laser: atoms with several ground sublevels in changing polarisation are cooled by a further mechanism.
- The 1985 value was not wrong for its conditions; the agreement with theory was partly luck and misled people.
- Year: the discovery paper is 1988; a NIST history page prints 1989.

## 10. Sources
- S. Chu, L. Hollberg, J. E. Bjorkholm, A. Cable, A. Ashkin, Phys. Rev. Lett. 55, 48-51 (1985), doi:10.1103/PhysRevLett.55.48. Abstract only.
- P. D. Lett, R. N. Watts, C. I. Westbrook, W. D. Phillips, P. L. Gould, H. J. Metcalf, Phys. Rev. Lett. 61, 169-172 (1988). Abstract only.
- P. D. Lett et al., "Optical molasses", J. Opt. Soc. Am. B 6, 2084-2107 (1989). Opened: https://zenodo.org/records/1235652/files/article.pdf . All [P] values.
- C. N. Cohen-Tannoudji, W. D. Phillips, Physics Today 43 (10), 33 (1990). Opened: https://aip.brightspotcdn.com/PTO.v43.i10.33_1.online.pdf . The mechanism.
- NIST history: https://nvlpubs.nist.gov/nistpubs/sp958-lide/html/331-333.html . Opened.
