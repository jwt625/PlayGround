# Zernike, 1934: phase contrast

Labels: [P] primary read (Zernike's Nobel lecture); [C] calculated here; [A] assumed; [S] secondary. The 1934 paper was not opened.

## 1. Question
Can a perfectly transparent object, which only delays light, be made visible in focus?

## 2. Apparatus
- Origin, about 1930: a large concave diffraction grating in a Runge-Paschen mount, viewed from 6 m with a small telescope. Stripes seen on the grating vanished when the telescope was exactly focused on its surface [P].
- Phase strip: glass plate with a straight groove, a millimetre or less wide, of uniform depth of about half a wavelength, etched with very dilute hydrofluoric acid [P]. In glass of index about 1.5 [A] that depth gives a quarter wave of path [C].
- Microscope: a linear source (slit) in the condenser; the strip sits above a low-power objective exactly where the direct image of the slit falls [P]. Later: annular source and ring-shaped strip [P].
- Absorbing strip: commonly 75 percent absorption, 25 percent transmission, half the amplitude. Zernike went down to 4 percent transmission, limited by stray light [P].

## 3. Procedure and reading
Focus on the object in bright field; insert the strip; align it with the image of the slit; compare the brightness of the detail with that of the background. Reading: intensity ratio I/I0, dimensionless.

## 4. Published result
- With the direct light shifted by 90 degrees, phase differences appear as brightness differences; light and dark can be swapped by advancing or retarding the direct light [P].
- 25 percent transmission doubles the contrast; 4 percent gives five times [P].
- Lyot, with amplitude one thirtieth, showed polishing ripples of one thousandth of a wavelength [P].
- Zeiss sold phase-contrast objectives in 1941 [P]. Nobel Prize 1953.
- A single measured number with an error bar: N/A, this was a demonstration of a method.

## 5. Equations
- Thin phase object: field exp(i phi) = 1 + (exp(i phi) - 1). The first term is the direct light, the second the diffracted light, which for small phi is i phi: 90 degrees out of step.
- Bright field: I = |exp(i phi)|^2 = 1, whatever phi.
- Phase strip of amplitude transmission t and shift +90 or -90 degrees: I/I0 = |(exp(i phi) - 1) + s i t|^2 / t^2, with s = +1 or -1.
- Small phi: I/I0 = 1 + 2 s phi/t. Holds for phi much smaller than t.
- phi = 2 pi (n_object - n_medium) d / wavelength.

## 6. What goes wrong
- Halo: diffracted light from large details also passes through the strip and is shifted too, leaving a bright or dark border [P].
- Strip not lined up with the slit image: contrast fades or reverses across the field.
- Stray light limits how dark the strip may be [P].
- Large phi: the linear rule fails and contrast folds back.
- Defocusing also makes phase visible, but spoils the outline.

## 7. Visitor steps
1. Look at a transparent cell in focus: nothing. Defocus: fringes, no true shape.
2. Open the back focal plane: a bright slit (or ring) image and faint diffracted light around it.
3. Slide the strip onto the direct image, choose its phase (0, 90, 180, 270 degrees) and transmission.
4. Measure I/I0 for a step of known thickness and convert to phi; then find the thickness of an unknown.

## 8. Checks [C]
- phi = 0.1 rad: bright field 1.000; t = 1: 1.210 (s = +1) and 0.810 (s = -1).
- phi = 0.3 rad, t = 1: 1.680 and 0.498; small-angle rule would give 1.6 and 0.4.
- t = 0.5: phi = 0.1 gives 1.439; phi = 0.3 gives 2.539.
- All from the exact formula in section 5.

## 9. Myths and mistakes
- It does not magnify or raise resolution; it turns phase into brightness.
- The strip must act on the direct light only. A plate covering everything does nothing.
- The groove depth is about half a wavelength, but the phase shift is a quarter wave: do not mix them.
- The refusal at Zeiss in Jena, 1932: Zernike quotes the reply as "If this had any practical value, we would ourselves have invented it long ago" [P, his own recollection].
- Rowland ghosts of gratings gave him the clue: they differ by 90 degrees from the main line [P]. It did not start in biology.

## 10. Sources
- F. Zernike, "How I discovered phase contrast", Nobel lecture, 1953. Opened: https://www.nobelprize.org/uploads/2018/06/zernike-lecture.pdf . All [P] statements.
- F. Zernike, Mon. Not. R. Astron. Soc. 94, 377-384 (1934), doi:10.1093/mnras/94.5.377. Citation only.
- F. Zernike, Physica 9, 686 (1942). Citation only.
