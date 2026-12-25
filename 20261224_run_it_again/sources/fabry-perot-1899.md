# A. Perot and C. Fabry, 1899: fringes between silvered plates

Tags: [R] reported in the 1899 paper (1901 paper where stated); [C] calculated here; [A] assumed for the simulation.

## 1. Question
If light is made to bounce many times between two lightly silvered glass plates, how sharp do the fringes become, and what can be told from them about a spectral line?

## 2. Apparatus [R]
- Two plane glass plates with lightly silvered faces turned toward each other, an air layer of thickness e between them.
- One plate on an old theodolite stand, its iron stirrup bent by a rubber bag filled with water: a movement of a few microns, very smooth.
- The other plate on a steel strip bent by two more water bags, carried on a carriage sliding on glass ways; one turn of the fine screw moves it 3 or 4 microns.
- The whole on a thick plank hung from rubber rings against vibration.
- Position of the carriage read on a scale with a fixed microscope.
- Light: metal vapours (mercury, cadmium, thallium) in an induction discharge; sodium and lithium flames.
- Rings viewed with a telescope focused for parallel light.
- Plate diameter: N/A in the pages read.

## 3. Procedure [R]
Set the plates parallel, view the rings, then separate the plates steadily. With two close wavelengths there are two ring systems; note the separations at which they coincide and at which one set sits midway in the gaps of the other. Read order numbers and thickness.

## 4. Result [R]
- Bright rings very narrow compared with the dark gaps. Reflecting power 0.8 gives a sharpness factor of 80; compact silver approaches about 0.90.
- Two ring systems are clearly separate when shifted by one fifth of the ring spacing.
- At e = 5 cm and wavelength 0.5 micron the order is 200,000 and two lines differing by one part in a million separate, about 1/1000 of the distance between the sodium D lines.
- At e = 5 mm (order 20,000) the instrument already matches the best prism and grating spectroscopes.
- Usable up to a thickness of about 4 or 5 cm.
- The sodium pair comes back into coincidence about every 1000 fringes. The red cadmium line showed itself single.
- Measured finesse with uncertainty: N/A (the term is later).

## 5. Equations
- Transmission: I = I0 / (1 + F sin^2(pi D / lambda)), F = 4 f / (1 - f)^2, f = reflecting power of each silver face [R].
- Path difference D = 2 e cos i, close to 2 e - e i^2 for small angles [R]. Bright ring: D = p lambda, p whole; order highest at the centre.
- Finesse = pi sqrt(f) / (1 - f) [C, modern]. Free spectral range = lambda^2 / (2 e).
- Two lines: coincidence repeats when e changes by lambda1 lambda2 / (2 (lambda2 - lambda1)); first discordance at half that.
- Absorption A in the silver: peak = (T / (1 - f))^2 with T + f + A = 1 [A, modern].
- Valid for flat parallel plates, an extended source and a telescope at infinity.

## 6. What goes wrong
- Plates not parallel: rings change size as the eye moves across; wedge blurs them [R: parallelism adjusted by the ring appearance; blur law A].
- Thicker silver gives sharper rings but absorbs light, so the plates go dark [R].
- Vibration, screw backlash (hence water bags) [R].
- Line width of the source: contrast dies at large e.
- Overlapping orders: a shift of a whole ring looks like no shift.

## 7. For the visitor
1. Silver the plates: raise reflecting power from bare glass (0.04) to 0.9 and watch broad bands become thin rings.
2. Level the plates until the rings stop breathing when the eye moves.
3. With a sodium flame, open the gap and record each separation where the two ring sets coincide.
4. Mean spacing between coincidences gives the D-line splitting: lambda2 - lambda1 = lambda^2 / (2 x spacing).

## 8. Numeric checks [C]
- F(0.8) = 80.0; F(0.9) = 360; finesse 14.05 and 29.80; bare glass f = 0.04 gives F = 0.174.
- D lines 5889.95 and 5895.92 angstrom [A, standard values]: coincidences every 0.2908 mm of gap, 987 fringes; first discordance at 0.1454 mm.
- Green mercury 546.1 nm, e = 5 mm, a bright spot exactly at the centre: next three rings at 0.599, 0.847, 1.037 degrees; free spectral range 0.298 angstrom.
- e = 5 cm, 0.5 micron: order 200,000; one fifth of an order is 1 part in 1,000,000.

## 9. Myths to avoid
- The authors did not use the words finesse or etalon mode here. Do not put them in their mouths.
- Rings are formed at infinity, not on the plates.
- The paper is signed Perot and Fabry; the usual order of names is reversed.
- It was a tool for lengths and spectral lines, not a laser cavity.

## 10. Sources
- Primary, opened and read: A. Perot and C. Fabry, "On the Application of Interference Phenomena to the Solution of Various Problems of Spectroscopy and Metrology", Astrophysical Journal 9, 87-115 (1899), doi 10.1086/140557, https://archive.org/details/sim_astrophysical-journal_1899-02_9_2
- Primary, opened in part: Ch. Fabry and A. Perot, "On a New Form of Interferometer", Astrophysical Journal 13, 265 (1901), https://archive.org/details/sim_astrophysical-journal_1901-05_13_4
- Primary, record only: French memoir, Annales de chimie et de physique (7) 16, 115 (1899).
- Several fractions in the scanned text are damaged; one fifth, 1/1000 and 1/100 were recovered from the printed worked examples, which agree.
