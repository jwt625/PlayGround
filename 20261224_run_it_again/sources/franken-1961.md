# Franken, Hill, Peters and Weinreich, 1961: ultraviolet from red

Labels: [X] = wording of the original seen only through a search index excerpt of the journal page; [S] secondary, opened; [C] calculated; [A] assumed. The full letter was not obtained.

## 1. Question
If light is strong enough, does matter respond non-linearly and return light at exactly twice the frequency?

## 2. Apparatus
- Commercial ruby laser, about 3 joules of 6943 angstrom light in a pulse of about 1 millisecond [X].
- Focused inside a crystalline quartz sample [X; S].
- Quartz prism spectrometer, photographic plate [X].
- Focal spot, crystal size, orientation: N/A. The field strength in the letter is illegible in the excerpt: N/A.

## 3. Procedure
Fire one pulse through the crystal into the spectrometer; develop the plate; look for a mark at 3472 angstrom beside the hugely overexposed 6943 mark. Controls: remove the quartz, or replace it by glass: the 3472 mark disappears [X].

## 4. Published result
- Second harmonic at 3472 angstrom, from 6943 [X; S].
- Photons generated per pulse: a power of ten is given, but the exponent is garbled in the excerpt. A machine summary on Scribd says 10^6; another reading suggests 10^11. Unresolved: do not display a number.
- No uncertainty quoted. Modern: with phase-matched crystals conversion of several percent was already reached with pulsed lasers in the early years [S, Physics Today 1969], and much more since (N/A).

## 5. Equations
- P(2w) = e0 chi2 E(w)^2; intensity of the harmonic I2 = K I1^2 L^2 [sin(D)/D]^2, D = dk L/2, dk = (4 pi/lambda1)(n2 - n1).
- Coherence length (first maximum) Lc = lambda1/(4 (n2 - n1)). Output oscillates with crystal length, period 2 Lc.
- Symmetry: chi2 = 0 in glass or any centro-symmetric material: no signal at any power.
- Quartz indices (Ghosh 1999, wavelength in um): n^2 = 1 + 0.28604141 + 1.07044083 L2/(L2 - 0.0100585997) + 1.10202242 L2/(L2 - 100) for the ordinary ray, L2 = wavelength squared; extraordinary: 0.28851804, 1.09509924, 0.0102101864, 1.15662475, 100.
- Validity: no depletion of the red beam; weak focusing. Tight focusing needs the Gaussian-beam form.
- Plate response: density against log exposure with a threshold [A].

## 6. What goes wrong
Lamp light and stray red reaching the plate; spectrometer flare; no phase matching, so extra crystal length does not help; pulse-to-pulse energy changes (signal goes as the square); a faint spot mistaken for a flaw.

## 7. Visitor
1. Fire through quartz: find the faint mark and read its wavelength from the calibration scale: half of 694.3.
2. Swap quartz for glass, then nothing: mark gone.
3. Halve the laser energy: mark four times weaker.
4. Open the printed journal page: the arrow points at nothing. Restore the spot.

## 8. Checks [C, Python]
- 694.3 / 2 = 347.15 nm; photon energy 3.571 eV.
- 3 J at 694.3 nm = 1.05e19 photons.
- Quartz: n_o = 1.54076 at 694.3 nm and 1.56609 at 347.15 nm; n_e = 1.54975 and 1.57594. Lc = 6.85 um (all ordinary), 6.63 um (all extraordinary); full period about 13.3 to 13.7 um.

## 9. The erased spot
- Told widely: the journal's production staff took the tiny second-harmonic spot for a speck of dirt and removed it, so the printed figure has an arrow pointing at blank paper. Wikipedia states it, citing Boyd's textbook [S].
- Roberto Merlin, University of Michigan: "The whole paper was about the dot, and the dot wasn't there" [seen in a search excerpt of the Michigan Today article; page not openable].
- Who removed it is not established by anything opened here. Write "in production", not a named person. No published erratum was found: N/A.

Other traps: the effect is not fluorescence (it is exactly half the wavelength, directed, and vanishes in glass); the crystal was quartz, not KDP; the laser was not Q-switched.

## 10. Sources
- Primary, not opened in full: P. A. Franken, A. E. Hill, C. W. Peters, G. Weinreich, "Generation of optical harmonics", Phys. Rev. Lett. 7, 118-119 (1961), doi:10.1103/PhysRevLett.7.118 (publisher refuses automated access). A builder with access should confirm the photon number, field and energy.
- https://en.wikipedia.org/wiki/Second-harmonic_generation (experiment, spot story).
- E. V. Shpolskii, "New results on the radiation properties of optical masers", Sov. Phys. Uspekhi 5 (4), 1963 (Russian original July 1962), confirming ruby laser, focus inside quartz, spectrograph, 3472 angstrom: https://ufn.ru/ufn63/ufn63_4/ufn634c.pdf
- Physics Today 22 (1), 38 (1969): https://aip.brightspotcdn.com/PTO.v22.i1.38_1.online.pdf
- Quartz indices: G. Ghosh, Opt. Commun. 163, 95 (1999), via the refractiveindex.info database file main/SiO2/nk/Ghosh-o.yml and Ghosh-e.yml.
