# Aspect, Grangier and Roger, 1982: Bell test with two-channel analysers

Chosen version: the TWO-CHANNEL experiment, Phys. Rev. Lett. 49, 91 (July 1982), static analysers. The switched-analyser experiment is a different paper (Aspect, Dalibard, Roger, Phys. Rev. Lett. 49, 1804, December 1982). Do not mix their numbers.
Labels: [P] primary paper read; [C] calculated; [A] assumed; [S] secondary.

## 1. Question
Can the polarisation correlations of photon pairs be explained by properties each photon carried from the source (|S| <= 2), or do they reach the quantum value?

## 2. Apparatus [P]
- Calcium-40 atoms, J=0 to 1 to 0 cascade, selectively excited by two-photon absorption with two single-mode lasers. Photon pairs at 551.3 nm and 422.7 nm. Typical pair emission rate 5e7 per second (exponent confirmed on the page image).
- Two polarimeters, I and II, each a polarising cube with dielectric films, transmitting the parallel and reflecting the perpendicular component, each output on its own photomultiplier. Each polarimeter rotates as a unit about the beam.
- Measured coefficients, all +/- 0.005: cube I T-par = R-perp = 0.950, T-perp = R-par = 0.007; cube II 0.930 and 0.007.
- Detection efficiency 2e-3 at 422 nm and 1e-3 at 551 nm. Singles above 1e4 per second, dark rates 1e2 per second (exponents confirmed on the page image).
- Four coincidence circuits, windows about 20 ns; intermediate-state lifetime 5 ns.
- Distance between the polarizers: 13 m, given in the paper. Correction from the fact check; an earlier note here said it was not given.

## 3. Procedure [P]
For one pair of angles (a, b), count for 100 s and record four coincidence rates R++, R--, R+-, R-+. Subtract accidentals (about 10 per second, from singles and window width). True coincidences 0 to 40 per second per channel, about 80 per second in total. Form E. Repeat for the four orientation pairs, five runs each. Angles: (a,b) = (b,a') = (a',b') = 22.5 deg, (a,b') = 67.5 deg.

## 4. Published result [P]
- S = 2.697 +/- 0.015 (one standard deviation, Poisson).
- Quantum prediction for this apparatus: 2.70 +/- 0.05. Ideal: 2 sqrt 2 = 2.828 [C].
- Statistical accuracy of a single E: about +/- 0.02.
- Modern: Hensen et al. 2015, sites 1.3 km apart, 245 trials, S = 2.42 +/- 0.20, p = 0.039 (abstract opened: https://arxiv.org/abs/1508.05949 ).

## 5. Equations
- E(a,b) = (R++ + R-- - R+- - R-+)/(R++ + R-- + R+- + R-+) [P eq. 3].
- S = E(a,b) - E(a,b') + E(a',b) + E(a',b'); local realism: -2 <= S <= 2 [P eq. 2].
- Quantum with real analysers: E(theta) = F * [(T1par - T1perp)/(T1par + T1perp)] * [(T2par - T2perp)/(T2par + T2perp)] * cos 2 theta, F = 0.984 for finite collection angles [P eq. 5, confirmed on the page image].
- Joint probabilities (ideal): P++ = P-- = cos^2(theta)/2, P+- = P-+ = sin^2(theta)/2 [C].
- Accidentals per channel: N1 N2 w, w = 20 ns.
- Local model for contrast [A]: shared angle L, outcome sign(cos 2(a - L)). It gives a triangular E(theta) and exactly S = 2 at these angles.

## 6. What goes wrong
- Accidentals (about 10 per second) dilute E if not subtracted.
- Efficiency varies by +/- 1 percent as a polarimeter turns, from beam motion on the photocathode; effect on S below 2 percent [P].
- Analyser leakage 0.007; finite solid angle.
- Most pairs are never fully detected: the fair-sampling assumption [P].

## 7. Visitor
1. Set angles, count 100 s, read the four rates, compute E.
2. Sweep relative angle 0 to 90 deg: cos 2 theta curve with amplitude about 0.955.
3. Take the four settings and form S with its error.
4. Switch the source to the "carried instructions" model and repeat: S cannot pass 2.

## 8. Checks [C, Python]
- Amplitude 0.984 x (0.943/0.957) x (0.923/0.937) = 0.9551; S = 2 sqrt 2 x 0.9551 = 2.7015 (paper: 2.70).
- (2.697 - 2)/(2.828 - 2) = 0.841 (paper: 83 percent). (2.697 - 2)/0.015 = 46 standard deviations.
- Counting error of E at 22.5 deg with 8000 pairs: 0.0082; S after five runs per setting: 0.0074 before accidentals. Paper's 0.015 is larger, as expected once accidental subtraction is included.

## 9. Myths and traps
- This experiment had no switching during flight. The authors say so and name it as an open loophole [P].
- Two loopholes left open in their words: detector efficiency and static analysers.
- It does not send signals faster than light: each side alone sees 50/50.
- S is not a probability; the violation is relative to 2, and 2.828 is the quantum ceiling.
- Use polarisation angles, not spin angles: factor 2.

## 10. Sources
- Primary: A. Aspect, P. Grangier, G. Roger, Phys. Rev. Lett. 49, 91-94 (1982). doi:10.1103/PhysRevLett.49.91. Read at https://fisherp.mit.edu/wp-content/uploads/2020/04/PhysRevLett.49.91.pdf (all [P] items).
- Switched version: Aspect, Dalibard, Roger, Phys. Rev. Lett. 49, 1804 (1982): citation only, not opened.
