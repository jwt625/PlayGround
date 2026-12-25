# Paul, Agostini, Muller and others, 2001: a train of attosecond pulses

Labels: [P] Agostini's Nobel lecture, read; [Ab] abstract of the 2001 paper; [C] calculated here; [A] assumed; [S] secondary.

Chosen: the pulse train measured with sidebands (method later called RABBITT). The other 2001 result, a single isolated pulse (Hentschel et al., Nature 414, 509-513), was not opened; its numbers are N/A here.

## 1. Question
Are the high harmonics of a laser locked in phase, so that together they make pulses shorter than a femtosecond?

## 2. Apparatus
- Ti:sapphire laser, 800 nm, optical period 2.7 fs [P].
- A mask turns the beam into a ring plus a small central spot. The ring makes harmonics in a first argon jet; a pinhole then blocks the ring; the weak central spot goes on as the dressing beam [P].
- Delay between the two: tilted glass windows, steps of 0.005 degrees, roughly 1 fs per degree [P].
- A spherical mirror focuses both into a second argon jet; a magnetic bottle time-of-flight spectrometer records electrons [P].
- Harmonics used: 11, 13, 15, 17, 19 [P].

## 3. Procedure and reading
At each delay record the electron energy spectrum (counts against eV). Peaks from odd harmonics have sidebands between them (12, 14, 16, 18). Read each sideband, divided by the total counts, against delay. Fit a cosine; the reading is its phase in radians.

## 4. Published result
- The harmonics are locked in phase and form a train of 250 as pulses [Ab], two per laser period [P].
- Error on 250 as: N/A in the opened sources.
- Later work found the small quadratic phase ("attochirp") [P]. Agostini, Krausz and L'Huillier shared the 2023 Nobel Prize.

## 5. Equations
- Electron energy: E_q = q h f - I_p, argon I_p = 15.76 eV [A, standard value].
- Sideband between q-1 and q+1: S(tau) = C + A cos(2 w tau - (phi_(q+1) - phi_(q-1)) - phi_atomic). Phase signs depend on the delay convention.
- Pulse train: I(t) = |sum over odd q of a_q exp(-i q w t + i phi_q)|^2.
- Equal steps of phase between harmonics only shift the pulse in time; a changing step makes it longer.
- Valid for a weak dressing beam (one extra infrared photon only). The atomic phase comes from theory [P].

## 6. What goes wrong
- Dressing beam too strong: more sidebands, and the cosine picks up overtones.
- Drift of the path difference: a tenth of a femtosecond is already 0.47 rad of sideband phase [C].
- Shot noise in the sideband counts; intensity jitter, cured in part by dividing by total counts.
- Averaging over the focus washes out contrast.
- The method gives the average pulse of the train, not one pulse.

## 7. Visitor steps
1. Block the dressing beam: five clean electron peaks. Unblock: sidebands appear.
2. Tilt the glass; watch the sidebands beat every 1.33 fs.
3. Fit four phases, subtract the atomic phases, and chain them into five harmonic phases.
4. Add the five waves with measured strengths: read the pulse width. Scramble the phases to see the pulse fall apart.

## 8. Checks [C], for 800 nm
- Period 2.669 fs; sideband period and pulse spacing 1.334 fs.
- Harmonics 11 to 19: 17.05, 20.15, 23.25, 26.35, 29.45 eV; electrons 1.29 to 13.69 eV.
- Five equal harmonics in phase: 241 as full width at half maximum. The paper's 250 as uses the measured strengths and phases.

## 9. Myths and mistakes
- No camera saw the pulse: its shape was rebuilt from phases and strengths.
- It is a train, two bursts per laser period, not a single flash.
- High harmonics were known years earlier. What was new was proof of their phase locking.
- Shortness needs both bandwidth and phase: the same spectrum with random phases gives no short pulse.

## 10. Sources
- P. M. Paul, E. S. Toma, P. Breger, G. Mullot, F. Auge, Ph. Balcou, H. G. Muller, P. Agostini, Science 292, 1689-1692 (2001). Abstract page opened: https://amolf.nl/publications/observation-of-a-train-of-attosecond-pulses-from-high-harmonic-generation
- P. Agostini, Nobel lecture, 2023. Opened: https://www.nobelprize.org/uploads/2026/09/agostini-lecture.pdf . Apparatus and method.
- M. Hentschel et al., Nature 414, 509-513 (2001). Citation only.
