# G. Lippmann, 1891: colour photography by standing waves

Tags: [B] reported by Berget 1891, a contemporary book on the method; [C] calculated here; [A] assumed. Lippmann's own note could not be opened.

## 1. Question
Can a photographic plate without any dye record the wavelength of light, and give the same colour back?

## 2. Apparatus [B]
- Glass plate with a transparent, grainless sensitive layer: albumen, collodion or gelatine, sensitised in a silver bath.
- The plate closes a cell; mercury is poured in behind it so that it touches the sensitive layer and forms the mirror. The glass side faces the light.
- A spectrum is projected on the plate; the stained glass subjects were lit from behind by electric light.
- Coloured liquid cells: red helianthine passes red and yellow; potassium bichromate passes green and red and stops blue.
- Layer thickness: N/A in the pages read.

## 3. Procedure [B]
- Expose. Red needed half an hour to two hours; green minutes; blue and violet seconds. So expose red first through helianthine, then green through bichromate, then blue with no filter. Recent plates had cut the red to five minutes.
- Develop, fix in hypo, dry.
- View by reflected light. Colours are absent while wet and appear as the layer dries and shrinks back.

## 4. Result [B]
- The spectrum appears in its own colours, each in its place; two stained glasses, one blue and one green, with broad mixed colours, were also reproduced.
- Silver planes stand half a wavelength apart, on average about one four-thousandth of a millimetre.
- Ordinary gelatine-bromide plates fail: their grains are large compared with half a wavelength, and they are opaque.
- Numerical colour accuracy: N/A.
- Modern: a layer recorded this way is a reflection grating (Bragg grating); colour sharpness is set by the number of planes.

## 5. Equations
- Standing wave in the layer, z from the mirror: exposure proportional to sin^2(2 pi n z / lambda), dark plane at the mirror for a metal mirror [A: ideal reflection; real mercury shifts the phase].
- Spacing d = lambda / (2 n). In air (n = 1) this is lambda / 2, as Berget states it; inside a layer with n near 1.5 [A] it is a third shorter.
- Several wavelengths: add the exposures. That is why mixed colours work (Berget cites Fourier).
- Replay: amplitude(lambda') = sum over depth of density(z) exp(4 pi i n z / lambda'), with loss for absorption.
- Peak: lambda' = 2 n d s cos(theta), theta inside the layer, s = swelling factor (1 when dry).
- Relative width about lambda / (number of planes).

## 6. What goes wrong
- Coarse grain washes out the planes [B].
- Plate not equally sensitive to colours: red under-exposed, blue solarised [B].
- Moisture swells the layer, shifting colours to red or removing them [B for absence when wet; C for direction].
- Over-intensifying clogs the layer and spoils the reflection [B].
- White surface glare hides the colour unless the viewing angle is right [A].

## 7. For the visitor
1. Choose fine or coarse plate, pour in the mercury, project a spectrum.
2. Expose red, green and blue for separate times with the right filter.
3. Develop and dry; view by reflection. Zoom in on the silver planes and measure their spacing.
4. From the spacing and n, predict the colour; then tilt or breathe on the plate and see it move.

## 8. Numeric checks [C, with n = 1.5 assumed]
- Spacing for 450, 550, 620 nm: 150, 183.3, 206.7 nm.
- Plate made at 550 nm tilted so that light arrives at 30 degrees in air: peak at 518.5 nm.
- Layer 10 micron thick: 54.5 planes at 550 nm, width about 10 nm.
- Swelling of 10 percent: 550 becomes 605 nm (if n is unchanged).

## 9. Myths to avoid
- No pigments, no three-colour separation: this is not Maxwell's method.
- Colours are not visible by transmission in the proper sense; look at reflected light, from the right angle.
- It never became ordinary photography: long exposures, no paper copies [general knowledge].
- One four-thousandth of a millimetre is the figure for half a wavelength in air near 500 nm, not the spacing inside gelatine.

## 10. Sources
- Contemporary, opened and read (chapter VI, p. 37-51): A. Berget, "Photographie des couleurs par la methode interferentielle de M. Lippmann", Paris: Gauthier-Villars (1891), https://archive.org/details/photographiedes00berggoog
- Primary, record only: G. Lippmann, "La photographie des couleurs", Comptes rendus 112, 274-275 (2 February 1891).
- Primary, not readable from here (site refused): Lippmann's Nobel lecture, https://www.nobelprize.org/prizes/physics/1908/lippmann/lecture/
- Section 5 is standard thin-layer optics, not taken from either.
