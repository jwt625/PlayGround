# Hau, Harris, Dutton and Behroozi, 1999: light at 17 metres per second

Labels: [P] primary read; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
How slowly can a pulse of light be made to travel through a cloud of ultracold atoms?

## 2. Apparatus [P]
- Sodium atoms: 1e10 collected at 1 mK and 6e11 per cm^3, cooled to 50 uK, then held in a "4 Dee" magnetic trap (21 Hz along the probe axis z, 69 Hz across, bias 11 G) and evaporated for 38 s.
- Condensation at 435 nK, density there 5e12 per cm^3; 1 to 2 million atoms in the condensate.
- Coupling beam 2.5 mm wide, from the side (x). Probe beam 0.5 mm wide, along z. Both at 589 nm (D2) from the same dye laser; ground states 1.8 GHz apart.
- Probe pulse: 2.5 us full width at half maximum, peak 1 mW/cm^2.
- A pinhole picks the central 15 um of the cloud; a photomultiplier (3 ns) records the pulse. A second camera measures the length of the cloud.

## 3. Procedure and reading [P]
Turn the coupling beam on; 4 us later send the probe; record its arrival (us) with and without atoms; image the cloud length (um). Speed = length / delay. Each point needs a new cloud.

## 4. Published result [P]
- Shown pulse: delay 7.05 +/- 0.05 us, cloud 229 +/- 3 um, speed 32.5 +/- 0.5 m/s, at 450 nK (15 nK above condensation), coupling 12 mW/cm^2, 3.8 million atoms, peak density 3.3e12 per cm^3.
- Slowest: 17 m/s at 50 nK in a nearly pure condensate, same coupling. With 52 mW/cm^2 the light is faster.
- Without coupling light the cloud would transmit e^-63.
- Nonlinear index n2 = 0.18 cm^2/W.
- Paper's phrase: twenty million times slower than light in vacuum.
- Later: stored and released light, 2001: not opened here, N/A.

## 5. Equations
- Group speed, for a slow medium: v_g = hbar c eps0 |Omega_c|^2 / (2 omega_p |mu13|^2 N) [P].
- So v_g is proportional to coupling intensity and inversely proportional to density N.
- Rabi frequencies: 0.56 A at 12 mW/cm^2, 1.2 A at 52 mW/cm^2, with A = 6.3e7 per s [P].
- Pulse length inside: v_g times duration. Valid while the pulse spectrum fits in the transparency window.

## 6. What goes wrong
- Window too narrow for the pulse: it is absorbed and distorted.
- Loss of coherence between the ground states: dephasing time 9 us [P].
- Coupling light to a fourth level, 60 MHz away, shifts the window: 1.3e6 rad/s at 40 mW/cm^2 [P].
- Cloud length and density change from shot to shot; the pinhole keeps only the dense middle.

## 7. Visitor steps
1. Send the probe with the coupling off: nothing arrives.
2. Turn the coupling on and see a narrow transparent window; send a reference pulse without atoms, then one with atoms.
3. Read the delay on the scope and the length on the camera; divide.
4. Cool further and lower the coupling: find the slowest pulse that still arrives. Plot speed against temperature for 12 and 52 mW/cm^2.

## 8. Checks [C]
- 229 um / 7.05 us = 32.48 m/s, error 0.48 m/s from the two errors in quadrature.
- c / 17 m/s = 1.76e7, the "twenty million" in round figures.
- 2.5 us at 17 m/s = 42.5 um (paper: 43 um); the same pulse is 749 m long in vacuum.
- Scaling: 17 m/s at 12 mW/cm^2 would become 17 x (1.2/0.56)^2 = 78 m/s at 52 mW/cm^2 for the same cloud. This is a model value, not a reported one.
- The formula with the full strength of the line gives 36 m/s for the shown pulse. The builder should fit one constant to the 32.5 m/s point.

## 9. Myths and mistakes
- The refractive index is about 1 at line centre. The steep change of index with frequency makes the pulse slow, not a huge index.
- Light was not stopped in this paper.
- The shown record of the scope trace is 32.5 m/s; the famous 17 m/s is another cloud.
- Condensation is not required: the 32.5 m/s cloud was above it. Condensation gives higher density.
- The pulse gets short because its front enters and slows first; most of its energy sits in the coupling beam and the atoms, not in the slow probe [standard theory, not checked in a source].

## 10. Sources
- L. V. Hau, S. E. Harris, Z. Dutton, C. H. Behroozi, Nature 397, 594-598 (1999). Opened in full: https://groups.seas.harvard.edu/haulab/publications/pdf/Slow_Light_1999.pdf . All reported values.
