# Maiman, 1960: the ruby laser

Labels: [P] = Nature letter, read in a full French translation; [PT] = Physics Today history by the Bell Labs participants; [S] other secondary; [C] calculated; [A] assumed.

## 1. Question
Can a flash of ordinary light put more atoms in an excited state than in the ground state, so that a crystal amplifies light instead of absorbing it?

## 2. Apparatus
- Ruby: chromium in aluminium oxide, 1 cm long, two parallel faces coated with silver [P]. Another account says a 1 x 2 cm piece [S, UCLA]; Wikipedia says 1 x 1.5 cm. Use 1 cm, the only primary number.
- High-power flash lamp [P]; small helical xenon photographic lamp around the ruby, inside a reflecting aluminium housing; output through a hole in the centre of one silver coating [S, UCLA].
- Lamp model, stored energy, voltage: N/A from the sources opened. (The General Electric FT524 and 400 uF at up to 4 kV belong to the Bell Labs repeat, not to Maiman [PT].)

## 3. Procedure
Pump near 550 nm into a broad band; ions drop quickly without radiation to the metastable 2E level, which decays slowly in two lines, 694.3 nm (R1) and 692.9 nm (R2) at 300 K [P]. Record the emission spectrum at low and at high pump power. Also record the decay of the red light after the flash.

## 4. Published result
- At high pump the spectrum collapses into R1 [P, Fig. 2]. The letter interprets this as negative temperature with regenerative amplification; it expects a much larger line narrowing (order 1e8) with mode selection.
- Fluorescence lifetime shortened from 3.8 to 0.6 ms, and R1:R2 intensity ratio went from 2:1 to 50:1 [PT, quoting the official Bell Labs history].
- No uncertainties given. Date of first operation 16 May 1960 [S].
- The later 1961 paper by Maiman and co-workers says of the first crystals: "no clear-cut evidence of a threshold excitation" [PT quoting]. A sharp threshold, spiking and a pencil beam were reported by Collins, Nelson, Schawlow, Bond, Garrett and Kaiser at Bell Labs later in 1960 [PT].

## 5. Equations
Three-level rate equations, N = N1 + N2 (pump band empties instantly):
- dN2/dt = W(t) N1 - N2/tau - s c' phi (N2 - N1)
- dphi/dt = c' s (N2 - N1) phi - phi/tc + b N2/tau; c' = c/n, cavity filled by the crystal.
- Gain per cm: g = s (N2 - N1). Threshold: R1m R2m exp(2 g L) = 1; g_th = -ln(R1m R2m)/(2L).
- tc = L/(c' (-ln sqrt(R1m R2m))).
Constants: s = 2.5e-20 cm^2, n = 1.76 [S, Ohio State problem set]; tau = 3.0 ms at 300 K, line width 11 cm^-1, pump bands 404 and 554 nm, doping 0.05 percent by weight [S, HoloWiki]; ion density 1.58e19 cm^-3 [A: usual figure for 0.05 percent, source not opened].
Validity: ignores the thermal split of the 2E level (R1/R2) and spatial hole burning. For R1:R2, let the two lines share N2 thermally and give R1 the higher gain; fit to 2:1 at low pump.

## 6. What goes wrong
Pump below half inversion: nothing but fluorescence. Silver mirrors lossy. Lamp light leaking into the detector. Crystal inhomogeneity. Heating shifts and broadens the line. Multimode spiking makes each shot different.

## 7. Visitor
1. Fire at low energy: red glow decaying over about 3 to 4 ms; two lines, 2:1.
2. Raise lamp energy in steps; plot peak red output against energy.
3. Find the knee: decay shortens, R2 disappears.
4. Read N2/N1 at the knee; it is just above 1. Switch the crystal to a longer rod with better mirrors to see spikes and a beam (label: Bell Labs, same year).

## 8. Checks [C, Python]
- Photon energy at 694.3 nm: 2.861e-19 J. Energy stored at half inversion with 1.58e19 ions per cm^3: 2.26 J per cm^3. This is the minimum absorbed per cm^3 (in 694 nm quanta).
- Small-signal absorption, unpumped: s N = 0.395 per cm; fully inverted single pass over 1 cm: gain 1.48.
- R1-R2 splitting: 6929 to 6943 angstrom is 29.1 cm^-1 (letter's level diagram: 29 cm^-1).
- Longitudinal mode spacing, 1 cm, n = 1.76: 0.0137 nm.

## 9. Myths and traps
- The famous press photograph shows a different, larger lamp and rod than the one used in the papers [PT].
- Do not show a crisp red beam and a sharp threshold as "what Maiman published".
- Ruby is three-level: more than half the ions must be lifted. Not true of most later lasers.
- Output is pulsed, not continuous.

## 10. Sources
- Primary: T. H. Maiman, "Stimulated optical radiation in ruby", Nature 187, 493-494 (1960), doi:10.1038/187493a0 (paywalled). Read as French translation: https://reliam.ensam.eu/bitstreams/9e06785f-e1c9-4921-9944-50269b0fd629/download
- D. F. Nelson, R. J. Collins, W. Kaiser, "Bell Labs and the ruby laser", Physics Today 63 (1), 40 (2010): https://physicstoday.aip.org/features/bell-labs-and-the-ruby-laser (interested party: the authors were the competitors).
- Secondary: https://demoweb.physics.ucla.edu/sites/default/files/demomanual/outreach/Obamathon/Wuerker-long.pdf ; constants https://www.asc.ohio-state.edu/schumacher.60/class/780.il/notes/lect10_recap_hw1.5.pdf and https://holowiki.org/wiki/Ruby
