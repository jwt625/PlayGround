# Gabor, 1948: the first hologram

Labels: [N] = Gabor's Nobel lecture, 1971, read; [C] calculated; [A] assumed. The 1948 Nature letter itself was not obtained.

## 1. Question
Can a photograph store the phase as well as the brightness of a wave, so that the wave, and the image, can be rebuilt later without a lens?

## 2. Apparatus [N]
- High-pressure mercury lamp, one spectral line; coherence length only 0.1 mm, "enough for about 200 fringes".
- Pinhole 3 um in diameter for spatial coherence.
- Object: microphotographs about 1 mm in diameter (transparent, small dark lettering).
- Hologram about 1 cm in diameter, "exposures of a few minutes, on the most sensitive emulsions then available".
- Everything on one axis ("in line"), forced by the short coherence length.
- Assistant: Ivor Williams. Laboratory: British Thomson-Houston Company, Rugby, England, 1947 [N].
- Which mercury line, and the pinhole-object-plate distances: N/A. [A] for the simulation: 435.8 nm or 546.1 nm; distances chosen so that 1 mm object gives 1 cm hologram, magnification 10.

## 3. Procedure
Expose the plate to the light that passed the object undisturbed plus the light the object scattered. Develop. Put the plate back in the same diverging beam, remove the object, look through the plate: the object appears where it was. Read-off is an image, not a number; for a number, use point-object fringes (radius in mm).

## 4. Published result
- First reconstruction 1948; better series published in Proc. Roy. Soc. A 197, 454 (1949) [N, figure captions]. "It was far from perfect": disturbed by schlieren and by a systematic defect, the second image [N].
- No numerical result with uncertainty. N/A.
- Later: Leith and Upatnieks, laser, tilted reference beam, shown as 1963 reconstructions [N], which separates the two images.

## 5. Equations
- Plate exposure: I = |R + O|^2 = |R|^2 + |O|^2 + R* O + R O*.
- Amplitude transmission after a positive print: t = t0 + b I (linear range).
- Re-illuminate with R: b|R|^2 O (true image) + b R^2 O* (conjugate, the twin) + background.
- Point object at distance z from the plate, plane reference: fringe radii r_n = sqrt(2 n lambda z) for the maxima relative to centre; zone lens focal lengths +z and -z.
- Diverging source: distance source-object z1, object-plate z2: magnification M = (z1+z2)/z1, effective distance z = z1 z2/(z1+z2).
- Resolution: about lambda/(2 NA), also limited by source size, coherence length and grain.
- Coherence limit: path difference r^2/(2z) must stay below 0.1 mm.
- Propagation: angular spectrum or Fresnel transform; sample finer than lambda/(2 NA).

## 6. What goes wrong
Twin image on the same axis; source too large (washes out outer rings); coherence too short; plate movement beyond a quarter wave; non-linear emulsion; object that blocks too much light, leaving no reference; dust and glass schlieren.

## 7. Visitor
1. Set pinhole size and exposure: trade light against fringe contrast.
2. Expose; inspect the plate: rings, no picture.
3. Re-illuminate and focus through depth: the lettering appears, veiled by the twin at the mirror position.
4. Measure ring radii of a dust speck, plot r^2 against n: slope 2 lambda z gives its distance. Then switch to a laser and a tilted reference: twin gone.

## 8. Checks [C, Python or by hand]
- 0.1 mm / 435.8 nm = 229 fringes; / 546.1 nm = 183 (lecture: about 200).
- 3 um pinhole: first dark ring at 1.22 lambda/d = 0.177 rad at 435.8 nm, 0.222 rad at 546.1 nm.
- Ring formula: lambda = 546.1 nm, z = 50 mm: r_1 = sqrt(2 x 546.1e-9 x 0.05) = 0.2337 mm; r_4 = 0.4674 mm (exactly double).
- Unit test: propagate a point object forward z, record, back-propagate -z: peak at the original position; second focus at +z on the other side.

## 9. Myths and traps
- Gabor did not have a laser and was not trying to make three-dimensional pictures: he wanted to improve the electron microscope [N].
- The 1948 hologram has no separate reference beam.
- Rainbow stickers and stage "holograms" are other techniques.
- "Each fragment holds the whole picture" is true only with loss of resolution.

## 10. Sources
- D. Gabor, "Holography, 1948-1971", Nobel lecture, 11 December 1971: https://www.nobelprize.org/uploads/2018/06/gabor-lecture.pdf (all [N]).
- Original, citation only: D. Gabor, "A new microscopic principle", Nature 161, 777-778 (1948), doi:10.1038/161777a0. Not opened (paywalled).
