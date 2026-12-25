# Run It Again

65 landmark experiments with light, from Ptolemy's bent sight to the ring around a black hole, rebuilt as working instruments in the browser. You set up the apparatus, take the readings and get a number. Only then does the page show what was published at the time and what is accepted now.

![The first experiments in the index](outputs/index.png)

Everything runs on simulated apparatus, except the 2015 gravitational-wave signal, which uses the detectors' real recording. Some pages build their pictures from tables printed in the original papers, and say so. The page computes what the instrument would show, with noise and error where the real one had them, and your number comes from the marks you set. A simulation can only give back the physics put into it: you learn how the measurement works, not whether nature agrees. Each page says what it leaves out or assumes.

## Run

```
uv run python -m http.server 48650 -d web
```

Open `http://localhost:48650`. There is nothing to build, and no outside library.

| Page | What it shows |
|---|---|
| Experiments (`index.html`) | All experiments in order of year |
| One experiment (`experiment.html?x=young-1804`) | The instrument, the steps, your result, the published result, the story and the sources |
| Results (`results.html`) | Published values and your own, in percent from what is accepted now |

Your results stay in your browser.

## Experiments

<!-- table -->
| Year | Experiment | Who | What you measure | Published | Accepted now, or computed |
|---|---|---|---|---|---|
| about 150 | A table of bent sight | Claudius Ptolemy | Ratio of the sines, air to water | 1.31, fitted here to his table | 1.333 |
| 1637 | The rainbow in a flask | René Descartes | Angle of the red edge | 42 degrees | 42.4 degrees |
| 1672 | One colour through a second prism | Isaac Newton | Refractive index, violet minus red | 0.02 | N/A |
| 1676 | Timing the eclipses of Io | Ole Rømer | Time for light to cross the Earth's orbit | 22 minutes | 16.63 minutes |
| 1690 | Two images in Iceland spar | Christiaan Huygens, after Rasmus Bartholin | Angle between the two rays | 6.667 degrees | 6.24 degrees |
| 1704 | Rings between two glasses | Isaac Newton | Air at the first dark ring | 285.4 nm | 277.5 nm |
| 1728 | A star that wanders with the seasons | James Bradley | Time light takes from the Sun to the Earth | 493 ± 10 s | 499 s |
| 1800 | A thermometer in the spectrum | William Herschel | Place of the greatest heat, from the end of the visible red | probably not less than half an inch | 0.22 inch |
| 1804 | A slip of card in a sunbeam | Thomas Young | Wavelength of daylight | 645 nm | 555 nm |
| 1809 | Light reflected by two glass plates | Étienne-Louis Malus | Power of the cosine in the brightness law | 2 | 2 |
| 1814 | A telescope on the spectrum of the Sun | Joseph Fraunhofer | Lamp light minus place D in sunlight | the same place | 0 seconds of arc |
| 1815 | The setting that puts out a reflection | David Brewster | Angle between reflected and refracted ray at the darkest setting | 90 degrees | 90 degrees |
| 1819 | The middle of a round shadow | Augustin Fresnel and François Arago | Wavelength of red light | 638 nm | N/A |
| 1821 | Sunlight through a frame of wires | Joseph Fraunhofer | Length that belongs to line D | 588.8 nm | 589.3 nm |
| 1836 | Looking just behind a grating | Henry Fox Talbot | Distance over line spacing squared per wavelength | No number given | 2 p²/λ |
| 1845 | Light between the poles of a magnet | Michael Faraday | Turning in heavy glass against water, equal lengths | 6 times | N/A |
| 1849 | A toothed wheel times light | Hippolyte Fizeau | Speed of light | 315324 km/s | 299792.458 km/s |
| 1851 | Does flowing water carry light along? | Hippolyte Fizeau | Share of the water's speed | 0.5 of the water's speed | 0.44 of the water's speed |
| 1860 | A metal nobody had seen | Gustav Kirchhoff and Robert Bunsen | Wavelength of the new blue line | Two blue lines of a fourth alkali metal | 455.53 nm |
| 1861 | Colour from three grey pictures | James Clerk Maxwell | Exposure through red against blue, for a neutral white | not as fully photographed as the blue | N/A |
| 1861 | Heat through a tube of gas | John Tyndall | Heat cut off by a full tube of olefiant gas | 81 % | No single value |
| 1862 | A turning mirror and seven lines | Léon Foucault | Speed of light | 298000 ± 500 km/s | 299792.458 km/s |
| 1871 | The sky against the sun, colour by colour | John William Strutt, later Lord Rayleigh | Power of the wavelength | −4.27, fitted here to his values | -4 |
| 1873 | How a microscope makes an image | Ernst Abbe | Finest detail with the widest possible lens | half a wavelength | 0.5 wavelengths |
| 1875 | High voltage across glass | John Kerr | Power of the voltage | No number in 1875 | 2 |
| 1885 | The lines of hydrogen | Johann Jakob Balmer | Common length behind the lines | 3645.6 x 10⁻⁷ mm | 3646.01 x 10⁻⁷ mm |
| 1887 | Looking for the ether wind | Albert A. Michelson and Edward W. Morley | Largest fringe shift allowed | less than 0.02 fringe | none found; below 1 part in 10¹⁷ of the speed of light |
| 1888 | Electric waves in a dark room | Heinrich Hertz | Wavelength | 9.6 m | 8.39 m |
| 1891 | Colour without dye | Gabriel Lippmann | Half a wavelength in air, average over the plate | 250 nm | 275 nm |
| 1896 | A salt flame in a strong magnet | Pieter Zeeman | Charge over mass | of the order of 10⁷ emu/g | 1.7588 x 10⁷ emu/g |
| 1899 | Light caught between two mirrors | Alfred Perot and Charles Fabry | Fringes from one coincidence to the next | 1000 fringes | 987 fringes |
| 1900 | Heat rays of very long wavelength | Heinrich Rubens and Ferdinand Kurlbaum | The constant hc/k in the law of heat radiation | 13000 ± 800 µm K | 14387.8 µm K |
| 1901 | The push of light | E. F. Nichols and G. F. Hull | Measured force / expected force | 0.78 | 1 |
| 1909 | Three months of almost no light | Geoffrey Ingram Taylor | Sharpness of the fringes, weakest light against direct light | No loss of sharpness in any case | 1 |
| 1912 | Changing stars in one small cloud | Henrietta Leavitt and Edward Pickering | Logarithm of the period, for one magnitude | 0.48 | 0.463 |
| 1913 | X-rays mirrored by rock salt | William Henry and William Lawrence Bragg | Wavelength of the strong palladium rays | 0.576 angstrom | 0.5869 angstrom |
| 1913 | Light in a spinning loop | Georges Sagnac | Fringe offset per turn per second | 0.0337 fringes per turn/s | 0.0333 fringes per turn/s |
| 1916 | A machine shop in a vacuum | Robert A. Millikan | Planck's constant | 6.57 ± 0.033 x 10⁻³⁴ J s | 6.62607015 x 10⁻³⁴ J s |
| 1919 | Seven stars beside a dark Sun | Frank Dyson, Arthur Eddington and Charles Davidson | Bending at the Sun's edge | 1.98 arcsec | 1.751 arcsec |
| 1920 | Measuring a star that looks like a point | Albert Michelson and Francis Pease | Angular diameter of Betelgeuse | 0.047 ± 0.0047 arcsec | 0.04205 arcsec |
| 1923 | X-rays scattered by graphite | Arthur H. Compton | Wavelength shift at 90 degrees | 0.022 Å | 0.0242631 Å |
| 1928 | Light scattered by a clear liquid | C. V. Raman and K. S. Krishnan | Shift of benzene's strongest new line | no number in the Nobel lecture | 992 cm⁻¹ |
| 1929 | Distance and velocity of the nebulae | Edwin Hubble | Velocity per million parsecs | 500 km/s per Mpc | 70 km/s per Mpc |
| 1934 to 1937 | The blue glow of clean liquids | Pavel Cherenkov | Speed of the electrons | 0.847 of the speed of light | N/A |
| 1934 | Seeing what is perfectly clear | Frits Zernike | Gain in contrast from a strip that lets 25 % through | 2 times | 2 times |
| 1938 | A moving atom as a clock | Herbert Ives and G. R. Stilwell | Share of the slowing that relativity predicts | 0.97 ± 0.013 | 1 |
| 1948 | A picture without a lens | Dennis Gabor | Distance of the speck from the plate | no number, an image | 6.8 mm |
| 1956 | Two searchlight mirrors size up Sirius | Robert Hanbury Brown and Richard Twiss | Angular diameter of Sirius | 6.8 ± 0.5 milliarcseconds | 5.936 ± 0.016 milliarcseconds |
| 1960 | A flash around a ruby | Theodore Maiman | Wavelength of the red light under a strong flash | 694.3 nm | 694.3 nm |
| 1960 | Weighing light in a tower | Robert Pound and Glen Rebka | Shift, up minus down | 5.13 ± 0.51 parts in 10¹⁵ | 4.92 parts in 10¹⁵ |
| 1961 | A laser pulse through quartz | Peter Franken, Alan Hill, Wilbur Peters and Gabriel Weinreich | Wavelength of the new light | 347.2 nm | 347.15 nm |
| 1965 | A horn antenna against liquid helium | Arno Penzias and Robert Wilson | Horn noise less air, losses and ground | 3.5 ± 1 K | 2.725 K |
| 1969 | A laser pulse to the Moon and back | James Faller, Joseph Wampler and others | Echo later than predicted | 1.75 ± 0.25 µs | N/A |
| 1982 | Two photons, four angles | Alain Aspect, Philippe Grangier and Gérard Roger | S | 2.697 ± 0.015 | 2.8284 |
| 1985 | Atoms in thick light | Steven Chu and co-workers | Temperature of the sodium atoms | 240 (+200, -60) µK | 240 µK |
| 1985 | Stretch, amplify, squeeze | Donna Strickland and Gérard Mourou | Highest peak power | 1 GW | Petawatts, by the same scheme |
| 1986 | Held by a single beam | Arthur Ashkin, J. M. Dziedzic, J. E. Bjorkholm and Steven Chu | Smallest bead held | 25 nm | Depends on power |
| 1986 | Very weak light at a beam splitter | Philippe Grangier, Gérard Roger and Alain Aspect | Coincidences compared with chance | 0.18 ± 0.06 | 0.205 |
| 1987 | Two photons at a beam splitter | C. K. Hong, Z. Y. Ou and Leonard Mandel | Length of a photon in time | about 100 fs | 111 fs from their filter bandwidth |
| 1995 | The velocity of a star, night by night | Michel Mayor and Didier Queloz | Least mass of the companion | 0.47 ± 0.02 Jupiter masses | 0.464 Jupiter masses |
| 1999 | Counting the waves of light | Thomas Udem, Jörg Reichert, Ronald Holzwarth and Theodor Hänsch | Middle of the two caesium lines, above 335 115 000 MHz | 966.522 ± 0.041 MHz | 966.445 MHz |
| 1999 | Light slowed to a crawl | Lene Hau, Stephen Harris, Zachary Dutton and Cyrus Behroozi | Slowest speed of the pulse | 17 m/s | N/A |
| 2001 | Pulses built from locked colours | P. M. Paul, H. G. Muller, Pierre Agostini and others | Length of one burst, full width at half height | 250 as | 241 as |
| 2015 | Two black holes in the noise | LIGO and Virgo Collaborations | Chirp mass | 30 solar masses | 30.6 solar masses |
| 2019 | A telescope as wide as the Earth | Event Horizon Telescope Collaboration | Diameter of the ring | 42 ± 3 µas | N/A |
<!-- /table -->

The published values come from the papers or from the source named on the page. Where a paper gives readings and no final number, the note beside the value says how the number was worked out from them.

## Limits

- Scripts, not people, have taken the test measurements. They operated the real controls, but they place a mark more steadily than a hand does.
- Checked in headless Chromium at desktop and phone width. Touch was only imitated there, and not on every page to the end. Not tried on a real phone, or in Safari or Firefox.
- Dimensions missing from the papers are assumed, and each page lists them.
- In several models the accepted or the published value is an input, as in the size of Betelgeuse, the speed in the slow-light cloud and Faraday's ratios. Agreement there says nothing about the original result; the pages say so.
- Not every original paper could be opened. Each file in `sources/` says what was read directly and what comes from a later account.
- The gravitational-wave page uses one simple formula on the first half of the signal, and gives a mass above the collaboration's own.

## Files

| Path | Content |
|---|---|
| `web/x/<name>.js`, `.physics.js`, `.json`, `.png` | One experiment: instrument, physics, facts and texts, index picture |
| `web/js/`, `web/css/` | Shared page, controls, results |
| `sources/` | Notes on the sources of each experiment, including some not built |
| `tests/` | Physics tests: `node --test tests/*.test.mjs` |
| `scripts/` | `build_index.mjs` checks every experiment and writes the index, `readme_table.mjs` writes the table above, `ligo_data.py` prepares the detector data from files fetched separately, `shot.mjs`, `thumb.mjs` and `input_check.mjs` need Playwright and a Chromium of your own |
| `held/` | Three finished experiments that are not listed, and why |
| `DevLog/` | Plan, limits, builder notes, independent reviews, run log |

## Data licence

`web/x/ligo-2015-data/` holds a shortened copy of the GW150914 strain data from the [Gravitational Wave Open Science Center](https://gwosc.org), a service of the LIGO Laboratory, the LIGO Scientific Collaboration and the Virgo Collaboration, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The coastlines on the 2019 page come from [Natural Earth](https://www.naturalearthdata.com), public domain.

Numbers taken from printed tables are credited on the page that uses them. No scan or figure from a paper is included.
