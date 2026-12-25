# Ives and Stilwell, 1938: the moving atom as a slow clock

Labels: [T] = data of the original Tables I and III as reproduced in a later arXiv paper; [S] secondary; [C] calculated; [A] assumed. The original was not obtained.

## 1. Question
Does an atom moving at speed v emit at a lower rate by the factor sqrt(1 - v^2/c^2), beyond the ordinary Doppler shift?

## 2. Apparatus
- Hydrogen canal-ray tube: H2+ and H3+ ions accelerated through perforated plates at 6,788 to 18,350 V; they break up and the moving hydrogen atoms emit H-beta, 4861 angstrom [S; T].
- Small concave mirror in the tube, line of sight 7 degrees from the beam, so that one plate records light emitted forward and, by reflection, backward [S].
- Grating spectrograph, first order, collimating and camera lenses of 5 ft focal length; constant-temperature room, 0.1 C [S].
- Pressure, exposure times, plate scale: N/A.

## 3. Procedure
Photograph three lines at once: undisplaced (slow atoms), blue-shifted (direct), red-shifted (mirror). Measure positions in angstrom. Half the separation gives the first-order shift, hence speed; the average of the two shifted lines, minus the undisplaced one, gives the second-order shift.

## 4. Published result [T] (angstrom)

| plate | volts | ion | first order from volts | first order observed (/cos 7) | second order from volts | second order observed |
|---|---|---|---|---|---|---|
| 169 | 6,788 | H3 | 10.62 | 10.35 | 0.0116 | 0.011 |
| 160 | 7,780 | H2 | 14.04 | 14.02 | 0.0203 | 0.0185 |
| 163 | 9,187 | H2 | 15.30 | 15.40 | 0.0238 | 0.0225 |
| 170 | 10,574 | H2 | 16.34 | 16.49 | 0.0275 | 0.027 |
| 165 | 11,566 | H3 | 13.88 | 14.07 | 0.0198 | 0.0205 |
| 172 | 13,560 | H2 | 18.50 | 18.67 | 0.0352 | 0.0345 |
| 172 | 13,560 | H3 | 15.05 | 15.14 | 0.0233 | 0.0215 |
| 177 | 18,350 | H2 | 21.55 | 21.37 | 0.0478 | 0.047 |

- Agreement: second order between -8.9 and +3.6 percent of prediction. The authors gave no formal error here; a later analysis (Mandelberg and Witten) judged the real uncertainty larger than the apparent 2 to 3 percent [S].
- Voltages in the table come from a search excerpt of the same arXiv paper; H2 for plate 160 follows the paper's own table (the excerpt said H3).
- Modern: storage-ring versions reach far smaller limits; number not opened, N/A.

## 5. Equations
- Speed: beta = sqrt(2 e V/(M c^2)), M = mass of the ion (2 or 3 hydrogen masses).
- Direct and mirrored lines: lambda = lambda0 (1 -/+ beta cos theta)/sqrt(1 - beta^2), theta = 7 degrees.
- First order: (lr - lb)/2 = gamma beta lambda0 cos theta.
- Second order: (lr + lb)/2 - lambda0 = (gamma - 1) lambda0, about lambda0 beta^2/2.
- Classical alternative (no time dilation): mean shift 0.
- Constants: e V in eV; hydrogen mass 938.8 MeV/c^2; lambda0 = 4861 angstrom. Validity: beta below 0.005, next order negligible.

## 6. What goes wrong
- Second-order shift is 1/500 to 1/900 of the first-order shift and of order 0.01 to 0.05 angstrom: far below line width.
- Alignment: forward and mirrored views must have the same angle. An error of d(theta) in one view shifts the mean by lambda0 beta sin(theta) d(theta)/2.
- Voltage drift, spread of ion speeds, H2 and H3 lines overlapping, plate grain, asymmetric line profiles.
- Exactly sideways viewing fails: a small angle error gives a first-order shift as large as the effect [S, quoting the paper].

## 7. Visitor
1. Set the voltage, expose, identify the three lines for each ion.
2. Measure the outer lines with a travelling microscope: half the difference gives beta.
3. Average them and subtract the centre: second-order shift.
4. Repeat at several voltages, plot second against first-order shift: a parabola with coefficient 1/(2 lambda0). A flat line at zero would mean no time dilation.

## 8. Checks [C, Python]
- 6,788 V, H3: beta 0.002196, first order 10.67, second 0.0117 (table 10.62, 0.0116).
- 13,560 V, H2: beta 0.003801, 18.47, 0.0351 (table 18.50, 0.0352).
- 18,350 V, H2: beta 0.004421, 21.49, 0.0475 (table 21.55, 0.0478).
- Parabola coefficient 1/(2 x 4861) = 1.0286e-4 per angstrom.

## 9. Myths and traps
- It was not a sideways observation: "transverse Doppler" was obtained from two nearly head-on views.
- Ives did it as an opponent of relativity and read the result as support for an ether theory [S].
- The emitters are neutral atoms, not the ions; speed is that of the parent ion.
- The arXiv source of the table (2212.13107) argues that the data contradict Einstein. Use its transcription, not its conclusion: it applies single-line accuracy that the method was designed to avoid.

## 10. Sources
- Original, citation only: H. E. Ives, G. R. Stilwell, J. Opt. Soc. Am. 28, 215-226 (1938), doi:10.1364/JOSA.28.000215.
- Data: https://arxiv.org/abs/2212.13107, Tables I and II.
- G. Giuliani, "Experiment and theory: the case of the Doppler effect for photons", https://arxiv.org/abs/1502.05736 (method, history, later critique).
- https://en.wikipedia.org/wiki/Ives%E2%80%93Stilwell_experiment (apparatus captions only).
