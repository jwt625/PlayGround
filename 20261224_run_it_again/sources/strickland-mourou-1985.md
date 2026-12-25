# Strickland and Mourou, 1985: chirped pulse amplification

Labels: [P] Strickland's own Nobel lecture, read; [Ex] search excerpt of the 1985 paper only; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
Can a short pulse be amplified to high energy without its peak power wrecking the pulse and the amplifier?

## 2. Apparatus
- Nd:YAG laser, 1.06 um, 2 W beam into 1.4 km of single-mode fibre with a 9 um core [P].
- In the fibre the spectrum grew to 4 nm (full width at half maximum) and the pulse stretched to 300 ps [P].
- Nd:glass regenerative amplifier [P].
- Compressor: parallel grating pair with a roof prism for a double pass [P]. Incidence 65 degrees, gratings 25 cm apart [Ex]. Groove density: N/A; 1700 per mm [A] fits, see section 8.
- Streak camera, resolution limit 2 ps [P].

## 3. Procedure and reading
Stretch, amplify, compress, then read pulse width on the streak camera (ps) and energy on a meter (mJ). Move one grating to find the shortest pulse. Peak power = energy / width.

## 4. Published result
- Without amplification: compressed to 1.5 ps [P].
- Amplified: 2 ps, the camera limit, 2 mJ, about 1 GW, at 10 Hz [P].
- Error bars: N/A.
- Modern scale: petawatt class lasers use the same scheme; a specific record is N/A here.
- An LLE review excerpt gives 1.3 km and 3.5 nm [S]; the lecture values are used.

## 5. Equations
- Grating equation, first order: sin(theta_d) = wavelength/d - sin(theta_i).
- Grating pair, double pass, separation L normal to the gratings: |dt/dlambda| = 2 L lambda / (d^2 c cos^3(theta_d)). Red takes longer: opposite sign to fibre.
- Fibre: normal dispersion at 1.06 um, red leads. Self-phase modulation adds bandwidth: delta omega = -d(phi_NL)/dt.
- Nonlinear phase: B = (2 pi/lambda) times the integral of n2 I dz. Keep B under a few radians [A, rule of thumb].
- Shortest pulse: width x bandwidth = 0.441 (Gaussian) or 0.315 (sech squared).

## 6. What goes wrong
- Too little stretch: B grows, the beam focuses itself, glass is damaged.
- Gratings at the wrong distance: chirp is left over.
- The fibre chirp is not linear at the edges, so wings remain [P: residual nonlinear chirp].
- Gain narrowing in the amplifier trims the spectrum.
- The streak camera cannot show less than 2 ps: the reading is an upper limit.

## 7. Visitor steps
1. Amplify the short pulse directly: raise the energy until the glass breaks.
2. Send it through the fibre; watch spectrum and duration grow together.
3. Amplify the stretched pulse to 2 mJ safely.
4. Slide the grating until the streak trace is shortest; divide energy by width.

## 8. Checks [C]
- 2 mJ / 300 ps = 6.7 MW in the amplifier; 2 mJ / 2 ps = 1.0 GW out. Ratio 150.
- Shortest pulse for 4 nm at 1064 nm: 0.42 ps (Gaussian), 0.30 ps (sech squared). So the experiment was 4 to 5 times longer than ideal.
- Compressor at 65 degrees, 25 cm: 1700 lines per mm gives 64.2 ps/nm, or 257 ps over 4 nm, close to the 300 ps to be removed; 1200 lines per mm gives only 3.2 ps/nm.

## 9. Myths and mistakes
- Stretching saves the amplifier from peak power, not from energy.
- The first system was picosecond, millijoule and gigawatt, not petawatt.
- The stretcher was a fibre. Grating stretchers came later.
- Grating pairs for compression were known since Treacy, 1969 [P]. Related chirp methods existed in radar [S, common account, not checked].

## 10. Sources
- D. Strickland, Nobel lecture, 2018. Opened: https://www.nobelprize.org/uploads/2018/10/strickland-lecture.pdf . All [P] values.
- D. Strickland, G. Mourou, Opt. Commun. 56, 219-221 (1985), doi:10.1016/0030-4018(85)90120-8. Not opened; excerpt only.
