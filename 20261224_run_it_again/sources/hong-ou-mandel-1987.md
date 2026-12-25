# Hong, Ou and Mandel, 1987: two photons at a beam splitter

Labels: [P] = primary paper read in full; [C] = calculated here; [A] = assumption for the simulation; [S] = secondary source.

## 1. Question
How long is the wave packet of a single down-converted photon, i.e. how close in time are the two photons of a pair, when no detector can resolve better than about 100 ps?

## 2. Apparatus [P]
- Argon-ion laser, 351.1 nm line, on an 8 cm long potassium dihydrogen phosphate (KDP) crystal. Pump photon splits into signal and idler, w0 = w1 + w2. Degenerate wavelength 702.2 nm [C: 2 x 351.1].
- UV filter after the crystal, mirrors M1 and M2, one beam splitter BS where the two beams cross, pinholes, interference filters IF1 and IF2, photomultipliers D1 and D2.
- Filter pass band of order 5e12 Hz, i.e. coherence time of order 100 fs.
- Beam splitter: measured R/T about 0.95, so 2RT/(R^2+T^2) about 0.999.
- Beam splitter on a translator with calibrated micrometer (piezo available for finer steps).
- Time-to-digital converter, PDP 11/23+ computer. Pairs within 7.5 ns count as coincident. Pairs 35 to 80 ns apart are accidentals, scaled by 7.5/45.
- Pump power, crystal cut angle, pinhole size, detector efficiency, singles rates: N/A in the paper.

## 3. Procedure [P]
Move the beam splitter in micrometre steps, count coincidences for 10 minutes per position, subtract accidentals, plot counts against position (micrometres). Scan shown: about 260 to 360 um.

## 4. Published result
- Coincidences fall from about 850 per 10 min in the wings to "a few percent" according to the text [P]. The plotted minimum is nearer 100 counts, roughly 10 percent (read by eye from Fig. 2).
- Dip centre: 302.5 um on their micrometer. Width: about 16 um at half height, "corresponding to a time of about 50 fs, which should really be doubled to allow for the greater movement of the mirror image" [P]. Abstract: about 100 fs.
- No formal uncertainty quoted on the width. Stated potential resolution: better than 1 um or 1 fs [P].
- Modern: attosecond-level delay resolution with HOM interferometry is reported by Lyons et al., Science Advances 4, eaap9416 (2018); known here only through its listing in the Bouchard et al. review [S].

## 5. Equations
- Output state, monochromatic: (R-T)|1,1> + i sqrt(2RT)|2,0> + i sqrt(2RT)|0,2> [P eq. 2]. Coincidence amplitude vanishes at R = T.
- Gaussian filters: Nc = C (T^2+R^2) [1 - V * 2RT/(R^2+T^2) * exp(-(dw*dt)^2)] [P eq. 11, V added in their dashed curve, V = 0.9].
- c*dt = beam splitter displacement (x - 302.5 um); dw = 3e13 rad/s [P]. Optical path difference between the arms = 2*c*dt.
- Full width at half depth in x: 2 c sqrt(ln 2)/dw [C].
- Fluctuations: Poisson on Nc plus accidentals [A]. Accidental rate = S1*S2*7.5 ns, S1 and S2 the singles rates (choose and label as assumed).
- Validity: low pair rate (no double pairs), coincidence window much longer than the packet, identical polarisation, symmetric Gaussian spectrum. At high intensity visibility cannot exceed 50 percent [P].

## 6. What goes wrong
- Beams not overlapped at the splitter: V drops (they used 0.9). Polarisation mismatch by angle p: V multiplies by cos^2 p [C, standard overlap].
- R not equal to T: floor (R-T)^2.
- Accidentals from the 7.5 ns window; Poisson scatter (at 850 counts, about 29).
- Micrometer position error: horizontal error bars exist in Fig. 2.
- Scanning too coarsely: dip is only 16 um wide in a scan of about 100 um.

## 7. Visitor
1. Search for the dip: step the splitter, 10 min (accelerated) per point.
2. Fine scan through it, read the full width at half depth in um.
3. Divide by c and double it: wave packet duration in fs. Compare with about 100 fs.
4. Swap filter width or rotate one polarisation: width follows 1/bandwidth, depth follows overlap; singles do not change.

## 8. Checks [C, Python]
- Width: dw = 3e13 rad/s gives 16.64 um in splitter position (paper: about 16 um); 55.5 fs, doubled 111 fs.
- R/T = 0.95: 2RT/(R^2+T^2) = 0.99869. Minimum/wing = 0.00131 with V = 1, 0.1012 with V = 0.9.
- At 7.5 um off centre with wing 850 and V = 0.9: 415 counts.

## 9. Myths and traps
- It is not two photons "colliding"; two indistinguishable two-photon amplitudes cancel (both reflected, both transmitted).
- The singles rate shows no dip and no fringes. Signal and idler have no mutual phase [P].
- The dip width is set by the filters, not by the laser linewidth.
- Do not forget the factor 2 between splitter motion and path difference.
- Not a "dip to zero" in 1987; residual about 10 percent.

## 10. Sources
- Primary: C. K. Hong, Z. Y. Ou, L. Mandel, Phys. Rev. Lett. 59, 2044-2046 (1987). doi:10.1103/PhysRevLett.59.2044. Read as the reprint on PDF pages 19-21 of the TU Darmstadt lab manual: https://www.iap.tu-darmstadt.de/media/iap/f_praktikum_downloads_iap/Anleitung_Zweiphotoneninterferenz_v1.5.pdf (sections 2 to 6).
- Same manual, p. 28 on: P. G. Kwiat, A. M. Steinberg, R. Y. Chiao, Phys. Rev. A 45, 7729 (1992): later version with 10 cm KDP, 10 nm filters at 702.2 nm, dip about 40 um FWHM in path length.
- Review [S]: F. Bouchard et al., "Two-photon interference: the Hong-Ou-Mandel effect", https://arxiv.org/abs/2006.09335
