# Fizeau 1851: light in moving water

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Does moving water carry light along with it: not at all, fully, or in part?

## 2. Apparatus
- Two parallel tubes side by side, inner diameter 5.3 mm, length 1.487 m (1.4875 m in the calculation), closed at each end by one common glass plate [R].
- Sunlight; two slits, each 3 mm by 1.5 mm in front of a tube, 9 mm apart; a converging lens behind them; a thick inclined glass that brings the slit images closer and widens the fringes [R].
- A telescope with a mirror at its focus at the far end: each beam goes out through one tube and back through the other, so both cover the same path in opposite senses [R].
- Water pushed by compressed air (about 2 atmospheres, 15 litre reservoir) between four flasks of about 2 litres; two taps set the direction; the water flows opposite ways in the two tubes [R].
- Tubes and flasks mechanically separate from the optics [R].

## 3. Procedure and reading
- Read the fringe position on an eyepiece micrometer with water flowing one way, then the other.
- Example: one fringe spans five divisions; shift 1.2 divisions right, then 1.2 left, at 7.059 m/s [R].
- Speed = volume per second / tube section, so it is an average over the bore [R]. Runs at 7.059, 5.515 and 3.7 m/s, all reduced to 7.059 [R].

## 4. Result
- 19 values, in fringes [R]: 0.200 0.220 0.240 0.167 0.171 0.225 0.247 0.225 0.214 0.230 0.224 0.247 0.224 0.307 0.307 0.256 0.240 0.240 0.189. Mean 0.23016; reversal doubles it to 0.46.
- Scatter 0.036, standard error 0.008 [C]; none given by him.
- Full carrying predicts 0.4597; Fresnel's partial carrying predicts 0.2022 [R]. With a centre-line speed 1.1, 1.15 or 1.2 times the mean he gets 0.22, 0.23, 0.24 [R].
- Air at up to 25 m/s in 1.495 m tubes of 1 cm bore: no shift; he would have seen 1/14 fringe [R]. (That run used an earlier single-pass layout.)
- Modern: relativistic velocity addition gives the same first-order result as Fresnel.

## 5. Equations
- Light speed in water moving at u: w = c/n + u (1 - 1/n^2), to first order; exact (c/n + u) / (1 + u/(n c)).
- Each beam crosses water length 2L. Path difference: full carrying 4 L u n^2 / c; Fresnel 4 L u (n^2 - 1) / c; divide by lambda for fringes.
- His inputs: L = 1.4875 m, u = 7.059 m/s, lambda = 526 nm (line E, chosen because water absorbs the rest) [R].
- With real dispersion: carrying factor 1 - 1/n^2 - (lambda/n) dn/dlambda (Lorentz), a few percent larger. Optional [S, not opened].
- Fringe pattern: I = 1 + V cos(2 pi (x / fringe width + shift)).
- Validity: u much smaller than c; laminar or turbulent profile matters only through u on the axis.

## 6. What goes wrong
- Speed on the axis exceeds the average: he names this as the reason 0.23 exceeds 0.20 [R].
- The largest shift lasts only a short time as the flask empties, so the reading must be quick [R].
- Expecting an answer: he varied fringe width, speed and micrometer to avoid prejudging it [R].
- Different temperature or pressure in the two tubes: cancelled by the double pass [R]. Offer a switch to remove the mirror and see the drift.

## 7. What the visitor does
1. Open one tap: read the shift. Open the other: read it the other way.
2. Repeat at three speeds; plot shift against speed.
3. Compare the slope with three lines: 0 (no carrying), 0.46 (full), 0.20 (Fresnel) at 7.059 m/s.
4. Raise the axis-to-mean speed factor and see how the point moves to 0.23.

## 8. Numeric checks
- Mean of the 19 values = 0.23016 (sum 4.373).
- 4 x 1.4875 x 7.059 x (n^2 - 1) / (c lambda) with n = 1.3368, 526 nm, c = 299 792 458: 0.2096; full carrying 0.476. His 0.2022 and 0.4597 came from the light speed then in use (308 000 km/s with the same n gives 0.204 and 0.463).
- Ratio Fresnel / full = 1 - 1/n^2 = 0.440 for n = 1.3368 (his numbers: 0.2022 / 0.4597 = 0.4399).
- Path difference in his text: 0.00010634 mm; / 0.000526 mm = 0.2022.

## 9. Myths and mistakes
- 0.23 is the shift for one direction from rest; 0.46 is on reversal. Do not mix it with the full-carrying prediction, which is also 0.46 but from rest.
- The index 1.3368 is inferred here from his two results; the text prints only the symbol m [C].
- The date: read 1851, full account printed 1859.
- He did not measure the speed of light in water; only a difference between the two directions.

## 10. Sources
- Primary: H. Fizeau, "Sur les hypotheses relatives a l'ether lumineux, et sur une experience qui parait demontrer que le mouvement des corps change la vitesse avec laquelle la lumiere se propage dans leur interieur", Annales de chimie et de physique, 3rd series, 57 (1859) 385-404. Read in the 1971 NASA translation, https://en.wikisource.org/wiki/Hypotheses_on_luminous_ether . All [R] items. First notice: Comptes rendus 33 (1851), not opened.
