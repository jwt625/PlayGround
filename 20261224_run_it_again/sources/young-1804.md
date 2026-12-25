# Young 1804: the slip of card

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.
Read to the Royal Society 24 November 1803, printed 1804.

## 1. Question
Are the coloured fringes in and around a shadow made by two portions of light acting together?

## 2. Apparatus
- Sunlight from a small looking glass outside the window, sent nearly horizontally through a needle hole in thick paper covering a hole in the shutter [R]. Needle hole size: N/A.
- A slip of card about 1/30 inch wide (0.85 mm) held in the beam; shadow viewed on the wall or on other cards at different distances [R].
- A little screen, placed a few inches from the card, to block the light passing one edge [R].
- Measured objects [R], inches: Exper. 3: object 0.434 wide, 125 from the aperture, wall at 250. Exper. 4: wire 0.083 wide, 32 from the aperture, wall at 250.

## 3. Procedure and reading
- Exper. 1: inside the shadow, fine parallel fringes whose number depends on distance; the middle always white [R].
- Block one side only: all the fringes inside the shadow vanish, although light still comes round the other edge [R]. Dimming to 1/10 or 1/20 does not remove them, so it is not lack of light [R].
- Exper. 3 and 4: distance between matching dark lines on either side of the shadow, in inches [R]:
  - Exper. 3, second pair: 1.167.
  - Exper. 4, shadow 0.823 (mean); first pair 1.165; second 1.399; third 1.586 (means of three readings each).

## 4. Result
- "Interval of disappearance" (path difference for the first darkness, half a wavelength in modern terms), inches [R]: Exper. 3 0.0000149; Exper. 4 0.0000194, 0.0000137, 0.0000128. From Newton's knives mostly 0.0000166 to 0.0000182.
- Mean of the three least disturbed: 0.0000127 inch, against 0.0000112 from Newton's thin plates, "about one-eighth less" [R]. Uncertainty: N/A beyond that comparison.
- As full wavelengths: 645 nm and 569 nm [C]. Modern brightest daylight colour: about 555 nm (standard value, not sourced here).

## 5. Equations
- Inside the shadow (two edges as sources): bright where the path difference is m lambda; spacing on the screen s = lambda L / b, with b the card width, L card to screen.
- Card at L = 1, 2, 3 m, 550 nm: s = 0.65, 1.30, 1.95 mm [C].
- Young's rule outside the shadow: path via the edge minus direct path, divided by 1, 3, 5 for dark lines 1, 2, 3.
- With a = aperture to object, D = aperture to wall, d = D - a, b = width, X = pair separation: edge path = sqrt(a^2 + (b/2)^2) + sqrt(d^2 + (X/2 - b/2)^2); direct path = sqrt(D^2 + (X/2)^2).
- Full theory (use this in the simulation): Fresnel integrals for a strip, E(x0) proportional to [F(v1) + (1+i)/2] + [(1+i)/2 - F(v2)], v = (edge - x0) sqrt(2 D / (lambda a d)), x0 = x a / D, F = C + iS.
- Straight-edge minima at v = 1.8725, 2.7390, 3.3913 [C]. The dark-line path difference is v^2 lambda / 4 = 0.877, 1.876, 2.875 wavelengths, not 1/2, 3/2, 5/2.
- Validity: scalar, paraxial, object long compared with its width.

## 6. What goes wrong
- The Sun is half a degree wide: a large needle hole blurs the fringes. Source size x L / a must stay below about s/2.
- White light: only a few fringes, coloured edges, white centre.
- Young's rule puts darkness at half a wavelength for an edge. That is why his intervals fall steadily from 0.0000194 to 0.0000128; he calls it an "unknown deviation" and offers two guesses [R].

## 7. What the visitor does
1. Hold the card in the beam, find the fringes inside the shadow, move the screen and see the count change.
2. Slide the little screen across one edge: the inner fringes go out.
3. Swap in the 0.083 inch wire and measure the three pairs of outer dark lines.
4. Convert with Young's rule (three different answers), then with the full edge theory (one answer).

## 8. Numeric checks
- Young's rule on Exper. 4 gives path differences 1.958e-5, 4.135e-5, 6.451e-5 inch; divided by 1, 3, 5: 1.96e-5, 1.38e-5, 1.29e-5 (he prints 1.94, 1.37, 1.28). Exper. 3: 4.470e-5 / 3 = 1.49e-5, exactly his figure [C].
- Full edge theory on his four measurements, lambda = ((X - bD/a) / (2v))^2 x 2a / (D d): 567, 560, 570 nm for the wire and 605 nm for Exper. 3 [C].
- So his 1803 readings, reduced correctly, agree with one another to about 2 percent. The unknown deviation was in the rule, not in the measurements. This reanalysis is ours; no published source for it was looked for.
- Shadow spacing: 550e-9 x 2 / (0.0254/30) = 1.299 mm.

## 9. Myths and mistakes
- This paper has no double slit. The experiment is one card with light passing both sides.
- Two openings appear in his Course of Lectures (1807), Lecture 39; historians doubt which of those he performed [S].
- Fringes stop when one side is blocked at the card, near the object; further away the screen has to go deeper into the shadow [R].
- He quotes intervals of half a wavelength, not wavelengths.

## 10. Sources
- Primary: T. Young, "The Bakerian Lecture. Experiments and Calculations relative to physical Optics", Phil. Trans. 94 (1804) 1-16. Full text read at https://jimclifford.ca/philosophical-transactions-ocr-1665-1869/articles/jstor-107135/ (stable link https://www.jstor.org/stable/107135). All [R] items.
- Secondary: https://en.wikipedia.org/wiki/Young%27s_interference_experiment (1807 lectures, doubt about performance).
- Table OCR was checked by recomputing his intervals from his own lengths (section 8).
