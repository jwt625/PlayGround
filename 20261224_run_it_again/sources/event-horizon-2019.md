# Event Horizon Telescope, 2019: the shadow in M87

Labels: [P] primary read (Paper I in full, Paper VI abstract and conclusions); [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
Does the bright core of the galaxy M87 show the dark centre and ring that light bent by a black hole should make, and how heavy is the hole?

## 2. Apparatus [P]
- Eight radio stations at six places: ALMA and APEX (Chile), LMT (Mexico), IRAM 30 m (Spain), SMT (Arizona), JCMT and SMA (Hawaii), SPT (South Pole). The South Pole cannot see M87, which lies in the northern sky [C].
- Wavelength 1.3 mm (bands centred on 227.1 and 229.1 GHz). Baselines on M87 160 m to 10,700 km.
- Hydrogen maser clocks; 32 Gbit/s recorded per station; disks brought to two correlators (MIT Haystack, MPIfR Bonn).
- Observed on four days in April 2017 (the lead image is 11 April).

## 3. Procedure and reading [P]
Record the wave at each station; correlate pairs; integrate about 10 s. Each pair gives one complex visibility: amplitude (Jy) and phase at one point of the (u, v) plane. Earth's rotation sweeps the points along arcs. Then rebuild the image and measure the ring in microarcseconds (uas).

## 4. Published result [P]
- Ring diameter 42 +/- 3 uas; brighter in the south; dark centre more than ten times fainter than the ring; axis ratio under 4:3.
- Angular gravitational radius GM/(D c^2) = 3.8 +/- 0.4 uas.
- Mass 6.5 +/- 0.7 x 1e9 solar masses at 16.8 +/- 0.8 Mpc. Paper VI splits the error: 0.2 statistical, 0.7 systematic.
- Earlier values quoted in Paper I: 6.2 (+1.1, -0.6) x 1e9 from stars, 3.5 (+0.9, -0.3) x 1e9 from gas. They predict shadows of 37.6 (+6.2, -3.5) and 21.3 (+5, -1.7) uas: the image decides between them.
- Nominal resolution about 25 uas.

## 5. Equations
- Resolution: wavelength / longest baseline.
- Visibility: V(u,v) = integral of I(x,y) exp(-2 pi i (u x + v y)) dx dy.
- Thin ring of diameter d: |V| = V0 |J0(pi d u)|; first zero at u = 2.405/(pi d).
- Shadow diameter without spin: 2 sqrt(27) GM/(D c^2); spin and tilt change it by a few percent.
- Measured ring: d = alpha GM/(D c^2), alpha = 11.0 (+0.5, -0.3), calibrated on simulations. So M = d D c^2/(alpha G).
- Closure phase (sum over a triangle) is free of station phase errors.

## 6. What goes wrong
- The air scrambles phase within seconds: hence short integrations and closure phases.
- Few baselines: many images fit the same data. Remedy: four blind teams, three imaging codes, tests on false data (ring, crescent, disk, double) [P].
- Station gain errors, worst at LMT in this campaign [S, not checked].
- The source changes over days; the ring is blurred by the finite resolution.

## 7. Visitor steps
1. Pick stations, turn the Earth, and see the (u, v) plane fill.
2. Read amplitude against baseline: it falls to a minimum near 3.4 Glambda. From this alone get a ring size.
3. Rebuild the image; swap in the disk, double and ring test data to see what the array can tell apart.
4. Measure the ring, divide by alpha, enter the distance: read off the mass.

## 8. Checks [C]
- 1.3 mm / 10,700 km = 25.06 uas; longest baseline 8.23 Glambda.
- GM/(D c^2) for 6.5e9 solar masses at 16.8 Mpc = 3.82 uas; times 11 = 42.0 uas; times 2 sqrt(27) = 39.7 uas.
- First zero: 3.43 Glambda for a thin ring of 46 uas (paper: 46 uas, 3.4 Glambda); 3.76 Glambda for 42 uas. The blurred, thick ring of 42 uas and the thin one of 46 uas are fits by different models.

## 9. Myths and mistakes
- The dark centre is the shadow, not the horizon; the horizon is smaller, by about 2.6 times without spin (sqrt(27)/2).
- The orange is false colour: brightness at 1.3 mm.
- It is not a snapshot: it is rebuilt from sparse samples, and several images were averaged.
- This is M87*. The Milky Way's own black hole, Sgr A*, was shown in 2022.
- No one person or code made the image: the collaboration used three independent pipelines.

## 10. Sources
- Event Horizon Telescope Collaboration, Paper I, Astrophys. J. Lett. 875, L1 (2019), doi:10.3847/2041-8213/ab0ec7. Opened: https://arxiv.org/abs/1906.11238 . Array, ring, mass.
- Event Horizon Telescope Collaboration, Paper VI, Astrophys. J. Lett. 875, L6 (2019). Opened: https://arxiv.org/abs/1906.11243 . Mass error split.
