# Light pressure: P. Lebedew 1901; E. F. Nichols and G. F. Hull 1901 and 1903

Tags: [NH1], [NH2], [L] reported in the respective paper; [C] calculated here; [A] assumed.

## 1. Question
Does a beam of light push on what it strikes, and with the force Maxwell predicted?

## 2. Apparatus
- Nichols and Hull [NH1]: torsion balance with two round silvered cover glasses, 12.8 mm diameter, 0.17 mm thick, about 51 mg each, on a quartz fibre 3 cm long; brass counterweight 452 mg; period about 24 s.
- Bell jar 25 cm high, 11 cm diameter, pumped to a chosen gas pressure. Carbon arc lamp; round diaphragm imaged on one vane as a spot 11.25 mm in diameter; shutter; monitor detector in a split-off beam.
- Fibre constant 0.363e-5 dyne cm per 1 mm on a scale 105 cm away [NH2].
- Energy meter: 1901, blackened platinum disc bolometer; 1903, blackened silver disc 4.80 g, 13.3 mm diameter, 3.58 mm thick, with thermocouples inside.
- Lebedew [L]: discs 5 mm in diameter of thin platinum, aluminium, nickel or mica, bright or blackened, arms about 1 cm, in a glass bulb pumped as far as possible; fibre constant 0.00494 dyne cm.

## 3. Procedure
- Throw the light on one vane for 6 s, a quarter of the period, and read the first swing in mm. Short exposure, because heating of the gas builds up slowly (2.5 to 3 minutes to settle) while light pressure acts at once [NH1].
- Repeat on the other vane, and with glass faces and silver faces turned to the light by reversing the balance; average so that gas forces cancel [NH1].
- Measure beam energy with the calorimeter; compute (1 + reflection) x power / c.

## 4. Result
- 1901 [NH1]: gas pressures from 0.06 to 96 mm of mercury. Steady-deflection equivalents, pressure/deflection in mm: 96.3/19.7, 67.7/21.0, 37.9/21.6, 36.5/22.1, 1.2/20.9, 0.13/26.8, 0.06/23.2; average 22.5 (one further row, 33.4 mm, is unreadable in the scan). Force 1.05e-4 dyne against 1.34e-4 computed, ratio 78 to 100.
- 1903 [NH2]: the 1901 bolometer resistance was wrong. The corrected 1901 prediction is also 1.05e-4, which the authors call an "accidental agreement"; with all corrections the difference would be about 3 percent.
- 1903 final, at 16 mm of mercury, units 1e-5 dyne:

| Beam through | Observed | Computed | Difference |
|---|---|---|---|
| air | 7.01 +/- 0.02 | 7.05 +/- 0.03 | -0.6 % |
| red glass | 6.94 +/- 0.02 | 6.86 +/- 0.03 | +1.1 % |
| water cell | 6.52 +/- 0.03 | 6.48 +/- 0.04 | +0.6 % |

- Lebedew example: 3.08e-5 +/- 0.17e-5 dyne against 2.58e-5 computed; overall error put at about 20 percent.
- Modern: exact relation, force = (1 + R) P / c.

## 5. Equations
- F = (1 + R) P / c at normal incidence, c = 2.998e10 cm/s. Reflection used in 1901: 0.92.
- Balance: J x'' + b x' + k x = torque. Exposure of a quarter period: throw = sqrt 2 x steady deflection if undamped [NH1]; with successive swings in the ratio 0.783 it is 1.357 [NH2].
- Gas (radiometer) force [A]: grows as 1 - exp(-t / tau), tau near 1 minute, sign and size dependent on pressure. In the static tests it ranged from a tenth of the light pressure to 6 or 7 times it [NH1]. Use an illustrative curve and say so.

## 6. What goes wrong
- Gas heated by the vane pushes harder than light. At some pressures it reverses and hides the effect [NH2].
- The arc flickers, hence the monitor [NH1].
- Bolometer error of 1901; losses at windows; stray heating [NH2].
- Leaving the shutter open turns the experiment into a radiometer.

## 7. For the visitor
1. Set the gas pressure; open the shutter for a long time and watch the slow gas drift swamp the reading.
2. Use 6 s exposures, both vanes, both faces; record throws.
3. Convert throws to force with the fibre constant and 1.357.
4. Heat the silver disc with the same beam, get the power, and compare.

## 8. Numeric checks [C]
- 1901 energy: 0.865^2 A^2 x 0.278 ohm = 0.208 W; x 1.92 / c = 1.33e-4 dyne. With 0.221 ohm and 0.75 A^2: 1.06e-4 dyne (paper 1.05e-4).
- 1903 differences: -0.57, +1.17, +0.62 percent.
- Undamped quarter-period exposure: ratio 1.414.
- Sunlight 1361 W/m^2 on a perfect mirror: 9.08e-5 dyne per cm^2.

## 9. Myths to avoid
- A Crookes radiometer (light mill) does not turn by light pressure; it turns the wrong way for that.
- The 1901 American result was not within 1 percent; that belongs to 1903.
- Lebedew was not alone: his full paper and the American preliminary paper both appeared in November 1901, and his errors were the larger by his own estimate.
- Neither team worked in what would now be called high vacuum; Nichols and Hull chose 16 mm of mercury on purpose.

## 10. Sources
- [NH1] opened and read: E. F. Nichols and G. F. Hull, "A Preliminary Communication on the Pressure of Heat and Light Radiation", Physical Review 13, 307-320 (1901), https://archive.org/details/sim_physical-review_1901-11_13_5
- [NH2] opened and read in the parts used: the same authors, "The Pressure Due to Radiation", Physical Review 17, 26-50 and 91-104 (1903), https://archive.org/details/sim_physical-review_1903-07_17_1 and https://archive.org/details/sim_physical-review_1903-08_17_2 (comparison table p. 101)
- [L] opened, results and error pages read: P. Lebedew, "Untersuchungen ueber die Druckkraefte des Lichtes", Annalen der Physik 311 (4th series, 6), 433-458 (1901), doi 10.1002/andp.19013111102, https://zenodo.org/records/1424005
- Radiometer sense of rotation: general knowledge, no source opened here.
