# Faraday 1845: magnetism turns polarised light

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only. Numbers in brackets are Faraday's paragraphs.

## 1. Question
Can a magnetic force act on light?

## 2. Apparatus
- Argand lamp; light polarised in a horizontal plane by reflection from glass; a Nicol eyepiece turning on a horizontal axis [R, 2150].
- Electromagnet poles about 2 inches apart along the ray [R, 2150]; each would lift 28 to 56 pounds or more; five pairs of Grove cells [R, 2153].
- "Heavy glass", silicated borate of lead: piece 2 inches square, 0.5 inch thick, ray through its length [R, 2151-2152].
- Coils: long helix 65 inches, bore 0.4 inch, 1240 feet of wire; medium helix 19 inches, bore 1.87; Woolwich helix 26.5 inches, bore 2.5, 501 feet of 0.17 inch wire in four layers; ten pairs of Grove plates [R, 2190-2193].
- Water in tubes inside the coils [R, 2201-2203].

## 3. Procedure and reading
- Turn the eyepiece until the lamp image is dark. Switch the current on: the image reappears at once. Off: it goes [R, 2152].
- Turn the eyepiece until dark again: that angle is the reading.
- Reverse the current: the same angle the other way [R, 2155].

## 4. Result
- Rotation is proportional to the length of glass in the ray (2163), to the length of water inside the coil (2201), and to the strength of the magnetic force (2164), all as far as he could judge [R].
- Sense: with a marked (north-seeking) pole nearest the observer, clockwise [R, 2155]. It is set by the magnetic direction alone, not by the substance [R, 2175, 2160].
- Relative rotation for equal length, "without any pretence of offering correct numbers" (2215) [R]: water 1.0; rock salt 2.2; flint glass 2.8; heavy glass 6.0; natural turpentine 11.8 for comparison; alcohol less than water; ether less than alcohol. Poles 2 1/2 inches apart.
- Air and gases: nothing seen, in 4 inch bottles [R, 2186].
- Absolute angle: N/A in the paragraphs read. No field values exist: N/A.
- Modern: theta = V B L. Terbium gallium garnet: V = -134 rad per tesla metre at 632.8 nm [S].

## 5. Equations
- theta = V B L, V depends on wavelength (roughly 1/lambda^2).
- Behind the analyser: I = I0 sin^2(theta - psi) when the eyepiece is set psi from the dark position.
- Coil: B = mu0 N I / length inside a long coil.
- Double pass with a mirror: the angle doubles; for turpentine it cancels. (His later work, not in this paper; mark as an extra.)
- Water V about 13 rad per tesla metre at 589 nm: usual textbook value, not sourced here [A]; heavy glass = 6 x water from his table.
- Validity: small, linear; transparent, unstrained glass.

## 6. What goes wrong
- Badly annealed glass lights up by itself and hides the effect [R, 2176].
- Weak magnet: nothing to see for a first-time observer [R, 2153].
- Lamp flame flickers; darkness is judged by eye to about a degree [A].
- White light: colours do not go dark together, so the minimum is tinted.
- Coil heating bends the light in the water by warming it [A].
- Field across the ray, not along it: no action [R, 2160].

## 7. What the visitor does
1. Cross the polarisers; put in heavy glass; still dark.
2. Close the switch: light. Turn the eyepiece to dark; read the angle.
3. Reverse the current; double the glass; swap for flint and water. Tabulate.
4. Compute rotation per length relative to water and compare with 6.0, 2.8, 1.

## 8. Numeric checks
- Ratios heavy glass : flint : rock salt : water = 6.0 : 2.8 : 2.2 : 1.0 must come out of the simulated readings.
- V = 13.1, B = 0.3 T, L = 63.5 mm (2 1/2 inches): 14.3 degrees for water; both B and V assumed, use only to test the code.
- Reversal changes the sign exactly; two pieces of length L equal one of 2L.

## 9. Myths and mistakes
- Not an action of electricity on light: static electric lines did nothing in his trials [R, 2217].
- The magnet does not act on light in empty space; matter is needed [R].
- The rotation does not depend on which way the light travels relative to the field in the way sugar does: for sugar the sense is fixed to the ray, here to the magnet.
- He first saw it in heavy glass, not in water or air.

## 10. Sources
- Primary: M. Faraday, "Experimental Researches in Electricity. Nineteenth Series. On the magnetization of light and the illumination of magnetic lines of force", Phil. Trans. 136 (1846) 1-20 (experiments of 1845). Read at https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-108303/ . All [R] items.
- Secondary: https://en.wikipedia.org/wiki/Verdet_constant and https://en.wikipedia.org/wiki/Faraday_effect
