# Michelson and Pease, 1920: the diameter of Betelgeuse

Tags: [R] reported in the 1921 paper; [C] calculated here; [A] assumed; [S] secondary.

## 1. Question
How wide is a star, when every telescope shows it only as a blurred point?

## 2. Apparatus [R]
- 100-inch Hooker reflector, Mount Wilson, used at the Cassegrain focus: equivalent focal length 134 feet (40.84 m).
- 20-foot steel beam (two 10-inch channels) across the top of the tube. Four 6-inch (152 mm) flat mirrors at 45 degrees: the outer pair M1, M4 slides along the beam, the inner pair M2, M3 is fixed 45 inches (114.2 cm) apart.
- Inner spacing fixes the fringe spacing at 0.02 mm, viewed at magnification 1600. Outer spacing fixes the contrast.
- Path equaliser: a movable glass wedge (10 degree angle, 25 mm travel each way); one turn of the rod moves it 0.5 mm, changing the air path by about 0.045 mm. Fringes last about one third of a turn: 0.015 mm, about 26 waves.
- A tilting plane-parallel plate, 15 mm thick, brings the two star images together. A direct-vision prism helps to find fringes.
- Two extra 6-inch openings give a second, reference star image with "zero fringes" as a check.

## 3. Procedure [R]
Set the outer mirrors symmetrically, overlap the two images, turn the wedge until fringes cross the star image, judge their visibility by eye. Move the outer mirrors apart and repeat until fringes vanish. Check on another star at the same setting.
1920 December 13: fringes on beta Persei at 81 inches; on beta Persei and gamma Orionis at 121 inches. Betelgeuse at 121 inches: none, with very good seeing and the zero fringes visible at will. Then alpha Canis Minoris: fringes at once. Earlier, Merrill saw Betelgeuse's fringes weakened at 100 inches, in all position angles, so not a double star.

## 4. Result
- Vanishing at 121 inches (3.07 m), effective wavelength 5750 angstrom: angular diameter 0.047 arcsec, uncertainty about 10 percent, for a uniform disk [R].
- With parallax 0.018 arcsec: 240 million miles, "slightly less than that of the orbit of Mars" [R]. With limb darkening the value rises by about 17 percent [R].
- Modern: near-infrared uniform disk 42.05 +/- 0.05 mas, limb-darkened 42.49 +/- 0.06 mas (2011) [S]. Published values run from 42 to 56 mas depending on wavelength [S]. Parallax is much smaller than 0.018 (Hipparcos 7.63 +/- 1.64 mas [S]), so the star is far larger than their figure.

## 5. Equations
- Fringe visibility for a uniform disk: V = |2 J1(x)/x|, x = pi a B / lambda (a in radians, B outer mirror spacing). First zero x = 3.8317, so a = 1.22 lambda / B.
- Limb-darkened: I proportional to (R^2 - r^2)^n; first zero moves out by 257/220 = 1.17 for n = 0.5 [R].
- Fringe spacing at the focus = lambda f / d, d = 45 inches (inner spacing).
- Fringe pattern: I = I0 x (Airy pattern of a 6-inch opening) x (1 + V cos(2 pi x/spacing + phase)). Phase jitters with the air; V is unchanged for slow jitter.
- Finite bandwidth [A]: contrast envelope about 26 waves wide.

## 6. What goes wrong
- Unequal paths: no fringes for an instrumental reason. This is why the check star and zero fringes matter.
- Vibration of a thousandth of a millimetre blurs fringes; flexure of the beam [R].
- Seeing: fringes move but stay sharp unless the motion is too fast for the eye. On December 14 and after, seeing was too poor to look for the second maximum [R].
- A visual zero is a range, not a point: the eye loses fringes at a few percent contrast [A].
- No continuous drive for the mirrors in 1920: only separate settings [R].

## 7. For the visitor
1. On a check star, overlap the images and turn the wedge until fringes appear.
2. Move to Betelgeuse; step the outer mirrors 81, 100, 121 inches; estimate visibility.
3. When fringes vanish, return to the check star at the same setting to prove the instrument is right.
4. a = 1.22 lambda / B. Multiply by distance for the true size.

## 8. Numeric checks [C]
- 1.22 x 575 nm / (121 x 0.0254 m) = 0.04708 arcsec.
- Visibility for 0.047 arcsec at 575 nm: 0.376 at 81 inches, 0.175 at 100, 0.001 at 121, 0.130 at 156 (13 feet).
- Fringe spacing 575 nm x 40.84 m / 1.143 m = 0.02055 mm (paper: 0.02 mm).
- 0.047 / 0.018 = 2.61 astronomical units = 243 million miles (paper: 240).

## 9. Myths to avoid
- Only one null setting was made on one night; there was no measured curve of visibility against spacing for Betelgeuse.
- The 20-foot beam was not needed at full length for this star.
- Betelgeuse was the first star other than the Sun measured this way, but the disk was never seen: the diameter is inferred from fringe contrast.
- 1920 is the date of the observation; the paper is from 1921.

## 10. Sources
- Primary, opened and read: A. A. Michelson and F. G. Pease, "Measurement of the Diameter of alpha Orionis with the Interferometer", Astrophysical Journal 53, 249-259 (1921), doi 10.1086/142603. Copy: https://galileo-unbound.blog/wp-content/uploads/2023/11/michelson1921.pdf (instrument p. 250-254, theory p. 254-257, observations and result p. 258-259).
- Secondary, opened: Wikipedia "Betelgeuse", https://en.wikipedia.org/wiki/Betelgeuse, quoting Ohnaka et al., A&A 529, A163 (2011) and the Hipparcos parallax.
