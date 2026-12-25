# Udem, Reichert, Holzwarth and Hansch, 1999: counting light with a comb

Labels: [P] primary read; [Ab] abstract or quoted by a later paper; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
Can a pulsed laser serve as a ruler with evenly spaced marks, so that an optical frequency can be counted against a radio clock?

## 2. Apparatus
- Ruler test (Opt. Lett.): Ti:sapphire laser (Coherent Mira 900), 73 fs pulses; laser diodes at 822.8 nm and 870.9 nm locked to comb lines more than 20 THz apart, a third diode at the middle line; radio local oscillators at 20 MHz [P].
- Repetition rate 76 MHz, locked to a commercial cesium clock (HP 5071A) in the related work of the same group [P, von Zanthier et al.].
- Cesium measurement (PRL): cesium D1 line at 895 nm, 335 THz, against the fourth harmonic of a methane-stabilised helium-neon laser at 3.39 um; gap 18.4 THz, about 244,000 comb lines [Ab].

## 3. Procedure and reading
Beat each laser with its nearest comb line on a photodiode; count the beat in Hz with gate times of 1, 10 or 100 s; count the repetition rate; find the whole number of lines between the two lasers. Result in Hz.

## 4. Published result
- Lines evenly spaced to 3.0 parts in 1e17; spacing equals the repetition rate to 6.0 parts in 1e16 [P].
- Cesium D1, 1999: f33 + f43 = 670 231 933 044 (81) kHz; upper-state splitting 1 167 688 (81) kHz [quoted in Gerginov 2006].
- Modern (NIST 2006): f33 + f43 = 670 231 932 889.9 (4.8) kHz; line centre 335 116 048 748.1 (2.4) kHz; splitting 1 167 723.6 (4.8) kHz [P].
- He-Ne reference (2000 calibration): 88 376 182 599 976 (10) Hz [P, von Zanthier et al.].

## 5. Equations
- Comb line n: f_n = n f_r + f_0, with f_r the pulse rate and f_0 the offset, 0 <= f_0 < f_r.
- Difference of two lasers: f_a - f_b = (n_a - n_b) f_r + beat_a - beat_b (signs by which side of the line). f_0 drops out.
- With an octave-wide comb: 2 f_n - f_2n = f_0, so one clock is enough.
- Whole number: need a prior estimate good to better than f_r/2, or two values of f_r.
- Pulse-to-pulse carrier phase slip: 2 pi f_0/f_r.

## 6. What goes wrong
- Weak beats: about 30 dB above noise in 1 MHz was available [P]. Lower gives cycle slips; the paper dropped readings off by more than 0.5 Hz [P].
- Wrong whole number: error of a full f_r, 76 MHz.
- Wrong sign of a beat: error of twice the beat.
- Clock error multiplied by n. Doppler and recoil shifts of the atom line (recoil 1.9 kHz [P, 2006]).

## 7. Visitor steps
1. Look at the pulse train and its spectrum; change the repetition rate and see the lines breathe.
2. Park two lasers on the comb and read the two beats; nudge f_r to settle the signs and the whole number.
3. Bridge from the reference to the cesium line; add up the frequency.
4. Compare with 1999 and with 2006. Extra: widen to an octave and read f_0.

## 8. Checks [C]
- 4 x He-Ne = 353 504 730 399.904 kHz; minus 335 116 048 748.1 kHz = 18.3887 THz.
- 18.3887 THz / 76 MHz = 241,956 lines; at 75.4 MHz it is 243,880, near the paper's 244,000.
- 1999 minus 2006 sum: 154.1 kHz, or 1.9 times the 1999 error of 81 kHz.

## 9. Myths and mistakes
- The 1999 comb did not span an octave and did not measure f_0. It measured a gap. The octave comb with one laser came in 2000 (Diddams et al., 1064 to 532 nm).
- The number 335 THz was not counted directly by electronics; only radio beats were.
- Comb lines are not exact multiples of the repetition rate: the offset matters.
- The often repeated "1e-15 accuracy" is evenness of the ruler, not accuracy of the 1999 cesium value.

## 10. Sources
- Th. Udem, J. Reichert, R. Holzwarth, T. W. Hansch, Opt. Lett. 24, 881-883 (1999). Opened: https://people.math.osu.edu/gerlach.1/laser/literature/UdemHaensch_Acc_Meas_OpticsLett24_1999.pdf . Ruler tests.
- Th. Udem, J. Reichert, R. Holzwarth, T. W. Hansch, Phys. Rev. Lett. 82, 3568-3571 (1999), doi:10.1103/PhysRevLett.82.3568. Abstract only.
- V. Gerginov et al., Phys. Rev. A 73, 032504 (2006). Opened: https://tf.nist.gov/general/pdf/2088.pdf . 1999 and 2006 cesium values.
- J. von Zanthier et al. (2000). Opened: https://arxiv.org/abs/quant-ph/0010019 . Repetition rate, clock, He-Ne value.
- S. A. Diddams et al., Phys. Rev. Lett. (2000). Opened: https://jila.colorado.edu/~junye/yelabsOLD/pubs/scienceArticles/2000/sArticle_2000_05_300THzComb.pdf
- T. W. Hansch, Nobel lecture, 2005. Opened: https://www.nobelprize.org/uploads/2018/06/hansch-lecture.pdf
