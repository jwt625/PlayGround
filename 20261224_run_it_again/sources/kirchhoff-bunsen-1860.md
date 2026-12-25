# Kirchhoff and Bunsen 1860: chemistry by spectrum

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Does each metal have its own bright lines, whatever the flame or the salt, and can the Sun's dark lines be read the same way?

## 2. Apparatus
- Box blackened inside, trapezium-shaped, two inclined sides at about 58 degrees carrying two small telescopes [R].
- First telescope: eyepiece replaced by a slit of two brass cheeks at the focus of the lens [R].
- Hollow glass prism of 60 degrees filled with carbon disulphide, on a brass plate that turns; below it a mirror; a third small telescope reads a horizontal scale in that mirror [R].
- Gas lamp with a non-luminous flame; platinum wire hook with a bead of the dried chloride, just below the axis in the flame's mantle [R].
- Salts purified repeatedly: potassium chlorate recrystallised six to eight times, lithium salt precipitated fourteen times [R].

## 3. Procedure and reading
- Turn the prism until a line sits on the thread of the second telescope; read the scale division. Every division belongs to one place in the spectrum [R].
- Compare chlorides with bromides, iodides, hydroxides, sulphates and carbonates in seven flames [R].
- Reversal: put a brighter source with a continuous spectrum behind the coloured flame.

## 4. Result
- Neither the compound nor the flame, nor its temperature, moves the lines [R]. Flame temperatures calculated by them, Celsius: sulphur 1820, carbon disulphide 2195, coal gas 2350, carbonic oxide 3042, hydrogen in air 3259, oxyhydrogen 8061 [R]; modern values are much lower for the hottest [not sourced].
- Sodium: one yellow line at Fraunhofer's D; two if the spectrum is purer [R]. Lithium: a bright red line and a very weak yellow one [R].
- Sensitivity: 3 mg of sodium chlorate burnt in a room of about 60 cubic metres; the flame showed the line within minutes, gone after ten more. Air held less than 1/20 000 000 of sodium smoke; 50 cubic cm (0.0647 g) of air pass the flame per second; hence "less than 1/3 000 000 of a milligram" [R].
- That last figure does not follow from the others: 0.0647 g / 20 000 000 = 3.2e-6 mg, about 1/309 000 mg [C]. The printed English text has a factor of ten too many; the German original was not checked.
- Reversal [R]: sunlight through a lithium flame gives a black line at the red place; sunlight through a sodium flame darkens D; limelight through a salted alcohol flame gives dark D; a platinum wire near melting shows dark D through a salted alcohol flame or through sodium amalgam vapour in a test tube.
- Conclusion: the Sun's dark lines are the reversal of the spectrum its atmosphere would show [R]. They announce a fourth alkali metal with two blue lines [R].
- Modern [S]: Na 588.995 and 589.592 nm. Li 670.8, K 766.5 and 769.9 nm: usual values, not sourced here [A].

## 5. Equations
- Prism: Snell at both faces; for carbon disulphide n about 1.63 at D [A]; deviation 48.9 degrees at equal angles for n = 1.6276 [C].
- Line emission: I(lambda) = sum of A_k x profile(lambda - lambda_k), A_k rising with amount and volatility.
- Reversal: I = I_back exp(-tau) + B(lambda, T_flame) (1 - exp(-tau)). Line dark if the background is brighter than B(T_flame), bright if weaker, gone if equal.
- Convolve with slit width.
- Fade after a burst of salt: exponential with a time of a few minutes [A].
- Validity: one flame temperature; real flames have a cool edge that reverses strong lines.

## 6. What goes wrong
- Sodium everywhere: dust, hands, a clapped book gives the yellow line [R]. A clean platinum wire picks it up again within hours [R].
- Wide slit merges neighbours.
- Volatile salts flash first; less volatile ones appear later [R].
- Weak lamp behind the flame: no reversal.
- Damp salt spatters and brightens the flame during reversal [R].

## 7. What the visitor does
1. Calibrate the scale with known salts: sodium, lithium, potassium, strontium, calcium.
2. Test an unknown bead: name the metals.
3. Put sunlight behind a sodium flame: the bright pair turns dark at the same division. Dim the background: it turns bright again.
4. Point the slit at the Sun and match dark lines with the calibration.

## 8. Numeric checks
- 0.0647 g / 2e7 = 3.235e-9 g = 1 / 309 000 mg.
- 3 mg in 60 cubic metres of air at 1.294 g per litre (their 0.0647 g per 50 cc): 1 part in 25 900 000, consistent with their 20 000 000.
- Reversal: background 5800 K, flame 2000 K, tau = 3 at 589 nm: line depth 1 - exp(-3) = 0.950 (flame term below 0.001).

## 9. Myths and mistakes
- The paper is by both; the reversal theory is Kirchhoff's, from an earlier memoir [R].
- Foucault had seen D reversed in the arc in 1849; they credit it in a note [R].
- The prism was a liquid prism, not a glass block.
- No wavelengths are given: scale divisions only.
- Dark lines are not missing light in the Sun's core; they are weaker, not zero.

## 10. Sources
- Primary in translation: G. Kirchhoff and R. Bunsen, "Chemical Analysis by Spectral Observations", Annalen der Physik (Poggendorff) 110 (1860) 161, in D. B. Brace (ed.), The Laws of Radiation and Absorption (New York 1901), pp. 99-125. Read at https://archive.org/details/lawsofradiationa00bracrich ; p. 108 fractions checked on the page image of https://archive.org/details/lawsradiationan00bunsgoog . All [R] items. First page of the Annalen article and translated title from standard citations.
- Wavelengths of the sodium pair: https://en.wikipedia.org/wiki/Fraunhofer_lines
- Line positions used in the instrument: J. E. Sansonetti and W. C. Martin, Handbook of Basic Atomic Spectroscopic Data, NIST, https://physics.nist.gov/PhysRefData/Handbook/ (caesium 455.53 and 459.32 nm).
- Refractive index of carbon disulphide used for the prism: M. Chemnitz and others, Nature Communications 8, 42 (2017), https://doi.org/10.1038/s41467-017-00033-5 .
