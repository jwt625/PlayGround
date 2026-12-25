# Malus 1808-1810: polarisation by reflection

Tags: [R] reported in the primary, [C] calculated for this dossier, [A] assumed for the simulation, [S] secondary source only.

## 1. Question
Can ordinary reflection give light the same one-sided character that a doubling crystal gives it?

## 2. Apparatus
- Unsilvered polished glass plates; a water surface; a doubling crystal (Iceland spar) as analyser; a metal mirror for comparison [R].
- Special angle for glass: 54 deg 35 min from the normal, that is 35 deg 25 min from the surface [R].
- Special angle for water: 52 deg 45 min from the normal [R; the last digits are damaged in the scan, but Brewster's table of 1815 quotes the same 52 deg 45 min].
- Glass index and plate sizes: N/A.

## 3. Procedure and reading
- Light strikes the first glass at 54 deg 35 min. The reflected beam falls on a second glass at the same angle.
- Turn the second glass about the reflected beam, keeping its angle to the beam fixed at 35 deg 25 min. Watch the brightness: it falls to nothing twice per turn [R].
- Water with a crystal: of the two beams from the crystal (main section vertical), the ordinary one is partly reflected at 52 deg 45 min; the extraordinary one enters the water entirely, not one "molecule" escapes refraction [R].

## 4. Result
- The brightness reflected by the second glass is proportional to the square of the cosine of the angle between two lines, one parallel to each glass, both at right angles to the beam: maximum when they are parallel, zero when perpendicular [R].
- The two plates then make an angle of about 70 deg 22 1/2 min with one another [R, seconds damaged].
- Metal mirrors do not do this in the same way [R].
- No photometric data given for the cosine-square law: it is stated, not tabulated, in the pages read. Uncertainty: N/A.
- Modern: the law holds for ideal polarisers. For glass of index 1.5 the best angle is 56.3 degrees [C]; 54 deg 35 min corresponds to index 1.406, low for glass [C].

## 5. Equations
- Fresnel reflection (later theory, 1820s): Rs = (sin(i - r) / sin(i + r))^2, Rp = (tan(i - r) / tan(i + r))^2, sin i = n sin r.
- Light polarised across the plane of incidence after mirror 1. After mirror 2 turned by angle phi about the beam: I = I0 / 2 x [ Rs1 (Rs2 cos^2 phi + Rp2 sin^2 phi) + Rp1 (Rs2 sin^2 phi + Rp2 cos^2 phi) ].
- At the polarising angle Rp = 0 for both, so I = (I0 / 2) Rs^2 cos^2 phi.
- Angle between the plates when dark: cos(Theta) = cos^2(theta), theta = 54 deg 35 min.
- Both faces of each plate reflect; the back face is at its own polarising angle at the same time, so extinction survives.
- Validity: clean dielectric surfaces, one wavelength at a time.

## 6. What goes wrong
- Angle off by a few degrees: the minimum is dim, not black. The visitor should see a floor that rises away from the special angle.
- Finite cone of light: average over a few degrees.
- Coated or tarnished glass shifts the angle (Brewster's later finding, see that dossier).
- Stray light from the room or from objects behind the clear plate: back the plates with black [A].

## 7. What the visitor does
1. Set the first plate at 35 deg 25 min to the beam and the second parallel to it: bright.
2. Turn the second about the beam in 15 degree steps; read the brightness.
3. Plot against cos^2 of the turning angle: a straight line through zero.
4. Change the incidence to 45 degrees and repeat: the line no longer reaches zero.

## 8. Numeric checks
- arccos(cos^2(54 deg 35 min)) = 70.376 degrees = 70 deg 22.6 min, his printed angle.
- cos^2 law at 60 degrees: 0.250 of maximum; at 45: 0.500.
- tan(52 deg 45 min) = 1.315, against 1.333 for water.

## 9. Myths and mistakes
- He explained it with light particles having poles or axes, not with waves.
- He did not find the rule linking the angle to the index; Brewster did in 1815.
- The angle here is from the normal in one phrase and from the surface in the next. 54 deg 35 min and 35 deg 25 min are the same setting.
- The Luxembourg palace window story is told in secondary accounts [S]; it is not in the pages read.
- He used reflecting plates and crystals, not sheet polarisers.

## 10. Sources
- Primary: E. L. Malus, Theorie de la double refraction, memoir crowned in the public sitting of 2 January 1810 (scan catalogued 1811), pp. 435-443. Read at https://archive.org/details/bub_gb_uAOPx0R5YrAC . All [R] items. The crowning date is from standard citations; the title page as scanned only says "crowned in the public sitting". Poor OCR: check digits on the scan before engraving them.
- The first short announcement ("Sur une propriete de la lumiere reflechie", 1809) was not found or opened: N/A.
- Water angle cross-check: D. Brewster, Phil. Trans. 105 (1815) 125, table; see brewster-1815.md.
- Secondary: https://en.wikipedia.org/wiki/Etienne-Louis_Malus
