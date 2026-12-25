# Sagnac, 1913: light in a spinning loop

Tags: [R] reported in Sagnac's two notes (read in English translation); [C] calculated here; [A] assumed.

## 1. Question
If a light source, a loop of mirrors and a camera all turn together, do beams sent both ways round the loop still arrive in step?

## 2. Apparatus [R]
- Horizontal turntable 50 cm in diameter, belt-driven by an electric motor, one to two turns per second.
- Everything rides on it: small electric lamp with a horizontal metal filament, microscope objective, Nicol prism, horizontal slit, collimator, air-gap beam splitter, four mirrors at the rim, telescope lens, fine-grained photographic plate.
- Enclosed area S = 860 cm^2 (863 and 866 in the measured runs).
- Light: near the indigo of the mercury arc; he compared it with the 436 nm line. Exact value N/A; the printed predictions imply about 420 to 430 nm [C].
- Fringe spacing on the plate 0.5 to 1 mm.

## 3. Procedure [R]
Tilt the beam splitter slightly to get a central fringe. Spin the table clockwise, switch on the lamp by a sliding contact at the axis, expose; spin it the other way, expose next to the first picture. Measure under low magnification the offset between the two central fringes, in units of the fringe spacing.

## 4. Result [R]
Offset z between the two directions of rotation:
| S, cm^2 | Turns per s | z, central fringe | z, side fringes | z computed |
|---|---|---|---|---|
| 863 | 0.86 | -0.026 | | -0.029 |
| 863 | 1.88 | +0.070 | | +0.065 |
| 866 | 2.2 | -0.072 | -0.078 | -0.075 |
| 866 | 2.35 | -0.077 | -0.080 | -0.079 |

The sign follows the tilt direction of the beam splitter. Uncertainty not stated. Sagnac read this as proof of the ether. Modern view: special and general relativity predict the same shift; it measures rotation, and is the basis of ring-laser and fibre gyroscopes.

## 5. Equations
- Time difference between beams: dt = 4 S W / c^2, W = 2 pi N (rad/s).
- Shift against rest, in fringes: 4 S W / (lambda c) = 8 pi N S / (lambda c).
- Sagnac's z compares clockwise with counter-clockwise, so twice that: z = 16 pi N S / (lambda c).
- Independent of the loop's shape and of the axis position; to first order in v/c. Rim speed here is a few m/s.
- Fringes: I = I0 [1 + cos(2 pi (x/p + shift))], p = 0.5 to 1 mm; white-light envelope with a clear centre [A].

## 6. What goes wrong
- Centrifugal strain bends mounts; because both beams share one path, the effect largely cancels. Test: reversing the tilt of the beam splitter reverses the true effect but not a strain effect [R].
- Moving air: a fan above the table made no difference [R].
- Speed not steady during the exposure.
- Fringes set too narrow: the shift, a fixed fraction of the spacing, becomes too small to see [R].

## 7. For the visitor
1. Adjust the splitter for wide fringes.
2. Spin one way, expose; spin the other way, expose beside it.
3. Measure the offset over the spacing. Repeat at three speeds.
4. Plot z against N: straight line, slope 16 pi S / (lambda c). Turn it round: from z, find the speed of the table without looking outside.

## 8. Numeric checks [C]
- N = 2, S = 0.0860 m^2, lambda = 436 nm: z = 0.0661 (Sagnac rounds his to 0.07).
- N = 2.35, S = 0.0866 m^2, 436 nm: z = 0.0783 (printed 0.079).
- dt = 4.81e-17 s, or 14.4 nm of path, at N = 2, S = 0.0860.

## 9. Myths to avoid
- Not a disproof of relativity, and not a proof of the ether, whatever the title says.
- The 0.07 is the difference between the two senses of rotation, not the shift from rest (0.033).
- The camera and lamp turned with the table; nobody watched live fringes from the floor.
- He tested the Earth's rotation only as a hope in this note, not as a result.

## 10. Sources
- Primary, opened in translation: G. Sagnac, Comptes rendus 157, 708-710 (1913), https://en.wikisource.org/wiki/Translation:The_Demonstration_of_the_Luminiferous_Aether ; and Comptes rendus 157, 1410-1413 (1913), https://en.wikisource.org/wiki/Translation:On_the_Proof_of_the_Reality_of_the_Luminiferous_Aether (table on p. 1412).
- The modern reading in sections 4 and 9 is standard physics, not taken from these notes.
