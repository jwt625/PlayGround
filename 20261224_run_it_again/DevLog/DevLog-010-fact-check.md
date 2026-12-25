# DevLog-010: Fact check of all pages

| | |
|---|---|
| Date | 2026-12-24, finished 23:16 PST; jsons as they stood at 23:14 |
| Reviewer | an agent that built none of the pages |
| Scope | 56 experiments: every json against its file in `sources/`, then the main numbers and quotations against the source where it could be opened; README |
| Method | Plain fetches, one at a time, about 2 s apart; text search in HTML, PDF and OCR; own recalculation of derived values. No page was run |

No published value was found wrong. Two false statements about what a paper leaves out were found and fixed. "Record only" means that the DOI resolves to the right title, authors and pages, but the paper was not read.

## Fixed

| Experiment | Was | Source says |
|---|---|---|
| rayleigh-sky-1871 | "The paper does not describe the instrument" | Appendix, Phil. Mag. 41, April 1871, pp. 278-279: two slits in a shutter, prisms, two fields side by side; for the sky the slits stayed and he moved along the spectrum |
| aspect-1982 | "the paper gives no distances" | Polarizers separated by 13 m |

## Open, most important first

- `sources/rayleigh-sky-1871.md` (section 2) and `sources/aspect-1982.md` still carry the two wrong statements.
- rayleigh-sky-1871: the page's method (change an opening at a fixed line) is one Strutt describes, but not the one he used for the sky.
- herschel-infrared-1800: the modern 0.22 inch has no counterpart in the dossier (0.19 and 0.23).
- README and `web/x/index.json` are behind the jsons: maiman-1960 and rayleigh-sky-1871 were missing from the index at 23:10, and four more jsons appeared after that. Run `build_index.mjs`, then `readme_table.mjs`, as the last step.
- README column "Accepted now" also holds values that are computed for the page's own set-up (Gabor 6.8 mm, Herschel 0.22 inch).
- Titles that state the outcome before the measurement: ligo-2015, franken-1961, fresnel-arago-spot-1819, compton-1923, raman-1928. No title or question gives a number.
- gabor-hologram-1948: "in the glass" is an interpretation of "schlieren".
- `scripts/ligo_data.py` reads `tmp/ligo/`, which has to be fetched first if `tmp/` is not published.
- No personal names of the project, private paths, e-mail address or emoji were found in `web/`, `README.md`, `scripts/` and `tests/` (scan of about 23:00; the eight newest experiments were read by eye, json only).

## All experiments

| Experiment | Checked | Wrong, and fixed | Open |
|---|---|---|---|
| abbe-1873 | Source text (Gesammelte Abhandlungen I, 1904): half a blue wavelength for oblique light | Nothing found | The 1873 original itself was not opened; the reprint was |
| ashkin-tweezers-1986 | Later paper by Ashkin: 250 angstrom, 8 nm, 3.4 angstrom | Nothing found | 1986 paper not opened (record only); the page says so |
| aspect-1982 | Whole paper read: 2.697 +/- 0.015 (one standard deviation), quantum 2.70 +/- 0.05 | FIXED: the page said the paper gives no distances. It says the polarizers are 13 m apart | sources/aspect-1982.md still says "not given" |
| attosecond-2001 | Nobel lecture: 250 as, argon, harmonics 11 to 19, two bursts per cycle | Nothing found | Science 2001 not opened |
| bradley-1728 | Printed letter: 8'12", 8'13", 10210, 5" to 10", 12 1/2 ft | Nothing found | None |
| bragg-1913 | Book of 1915: 0.576, 5.9 / 11.85 / 18.15 degrees, 2.81. The 1913 paper opens: platinum rays, 11.55 degrees | Nothing found | None |
| cherenkov-1934 | Lecture: 0.847, 0.869. History paper: autumn 1933. Blog: 1936, 72 hours | Nothing found | The years 1936 and the 72 hours rest on a blog. No link for the 1937 paper. Place empty |
| compton-1923 | Paper (OCR): 0.708, 0.730, 0.022, 0.024 | Nothing found | Title gives the direction of the effect |
| descartes-rainbow-1637 | Cousin edition: flask, about 42 and 52 degrees, table of rays (8600: 41 deg 30), 41 deg 30 and 51 deg 54, 17 minutes, Maurolycus 45 and 56 | Nothing found | None |
| eddington-eclipse-1919 | Report of 1920: 1.98 with probable error about 0.12; 1.61 +/- 0.30. Physics Today: 0.93, later re-measurement 1.90 +/- 0.11 | Nothing found | None |
| event-horizon-2019 | Paper I: 42 +/- 3 microarcseconds, eight stations at six locations | Nothing found | None |
| fabry-perot-1899 | About 1000 fringes, rubber rings, water bags | Old title gave away the 1000; changed by another agent | None |
| faraday-1845 | Paper: 6.0 / 2.8 / 2.2 / 1.0, 2 inches square, half an inch thick, his own caution | Nothing found | A step says "the lamp comes back" |
| fizeau-1849 | Note of 1849: 70948 leagues of 25 to the degree, 28 observations, 8633 m, 720 teeth, 12.6 turns per second | Nothing found | None. 315324 km/s is a conversion |
| fizeau-water-1851 | Paper: 0.23 observed, 0.2022 and 0.46 computed | Nothing found | None |
| foucault-1862 | 298000 km/s, 500 km/s, five mirrors, 20 m, 8.57 to 8.86 | Nothing found | None |
| franken-1961 | Later review: 3472 angstrom, quartz | Nothing found | 1961 letter not opened. Title gives the outcome |
| fraunhofer-1814 | 574 lines; double line of lamps at D | Nothing found | "24 feet": the linked scan reads 34 in its OCR; the dossier says two of three scans read 24 |
| frequency-comb-1999 | Halves recomputed: 966.522, 966.445, 0.041; 2006 values read | Nothing found | 1999 letter not opened |
| fresnel-arago-spot-1819 | Works I: 0.000638 mm, agreement within 1 percent; Arago's report on the spot | Nothing found | 987 mm, ink spot and wax were found in the volume but the OCR is too poor to tie them to this experiment. Title gives the outcome |
| gabor-hologram-1948 | Nobel lecture: Ivor Williams, Rugby 1947, 3 micron pinhole | Nothing found | "Streaks in the glass": the lecture says only schlieren. 1948 note not opened |
| hanbury-brown-twiss-1956 | Paper: 0.0068 +/- 0.0005 probable error, 18 h, 156 cm mirrors. Modern: 5.936 (Kervella) | Nothing found | None |
| hau-slow-light-1999 | Paper: 32.5 +/- 0.5 m/s, 229 um, 7.05 us | Nothing found | The 17 m/s sentence could not be found by text search (font). Place empty |
| herschel-infrared-1800 | Paper: "probably not less than half an inch", violet 2, green 3 1/4 | Nothing found | Modern 0.22 inch is computed for an assumed prism; the dossier has 0.19 and 0.23. The BK7 link opens another data set (Lane) than the text names |
| hertz-1888 | Electric Waves: 1.72, 4.12, 4.8 m; 8.39 m recomputed | Nothing found | None |
| hong-ou-mandel-1987 | Paper (OCR): about 100 fs, 16 um, 50 fs, "which should really be doubled" | Nothing found | Place empty |
| ives-stilwell-1938 | Slope and error recomputed: 0.97, 0.013 | Nothing found | 1938 paper not opened. Place only "United States" |
| kirchhoff-bunsen-1860 | English text: fourth alkali metal, two blue lines, 3 mg, 60 cubic metres | Nothing found | None |
| ligo-2015 | GWOSC: 09:50:45 UTC; LIGO basics: 30 solar masses | Nothing found | Title gives the outcome |
| lippmann-1891 | Berget: one four-thousandth of a millimetre on average | Nothing found | No link for the Comptes rendus note. Title of the jcgt link not confirmed |
| malus-1809 | Memoir: square of the cosine, 54 degrees 35' | Nothing found | Brewster 1815 has no link; the dossier has one |
| michelson-betelgeuse-1920 | Paper: 0.047 arcsec, 10 percent, 240 million miles. Ohnaka: 42.05 +/- 0.05 | Nothing found | None |
| michelson-morley-1887 | Paper (OCR): all quotations, 11 m, 1.5 m, six minutes | Nothing found | None |
| millikan-photoelectric-1916 | Paper: 6.57, 0.5 percent, "bold, not to say the reckless" | Nothing found | None |
| newton-prism-1672 | Letter: 20 to 31, five times, 12 feet | Nothing found | Title of the jcgt link not confirmed |
| newton-rings-1704 | Opticks: 1/89000, 1/88952, 1/89063; 285.4 nm recomputed | Nothing found | Title of the jcgt link not confirmed |
| nichols-hull-1901 | 1901 values; 1903: 7.01, "about three per cent" for 1901, "accidental agreement", 0.363 | Nothing found | None |
| pound-rebka-1960 | Letter: 5.13 +/- 0.51 statistical, 1.05 +/- 0.10 | Nothing found | None |
| ptolemy-refraction | Slope recomputed from the table: 1.31 | Nothing found | Text of the Optics could not be read |
| raman-1928 | Lecture: Krishnan, complementary filters; benzene 992 (NIST) | Nothing found | 1928 note not opened. Title gives the outcome |
| romer-1676 | Report: 22, eight years, 9 November 5h35'45", forty revolutions | Nothing found | None |
| rubens-planck-1900 | Paper: table, 194, 8 percent. My rougher fit 13060 +/- 1000 against 13000 +/- 800 | Nothing found | "16 readings" includes rows that are zero or fixed; 14 are free |
| sagnac-1913 | Table in the English translation: 0.026, 0.070, 0.072, 0.077 at 0.86, 1.88, 2.2, 2.35 turns per second; 0.0337 and 0.0333 recomputed | Nothing found | None |
| strickland-mourou-1985 | Paper: 1.4 km, 300 ps, 2 mJ, 2 ps, 1 GW, 10 Hz | Nothing found | A step says to go to about 2 mJ |
| taylor-feeble-light-1909 | Paper (OCR): quotation exact, 2000 hours, a candle beyond a mile, five photographs | Nothing found | Linked copy sits on a host with temporary addresses |
| young-1804 | Lecture: 0.0000127, 0.0000112 inch, 1/30 inch; 645 and 569 nm recomputed | Nothing found | JSTOR link not checked; the second link is the paper |
| zeeman-1896 | Paper: 1/40, order 10^7, "first approximation" | Nothing found | None |
| zernike-phase-contrast-1934 | Lecture: contrast doubled at 25 percent, five times at 4 percent | A paraphrase stood in quotation marks; another agent reworded it | 1934 paper not opened |
| maxwell-colour-photo-1861 | Lecture: both quotations exact, solutions, ribbon, 17 May 1861. Klein and Elter: record and abstract | Nothing found | Evans 1961 has no link and was not seen |
| optical-molasses-1985 | 1989 paper: 240, detuning "not well known", 10 MHz, 30 m/s | Nothing found | 43 +/- 20 uK, 0.2 cubic cm and 0.1 s not confirmed: both letters are records only. 1988 letter has no link |
| maiman-1960 | French translation: 6943 angstrom, 1 cm, silver on two faces. Physics Today: 2:1, 50:1, 3.8 and 0.6 ms, "no clear-cut evidence" | Nothing found | Authors of the Physics Today article were competitors; the page says so |
| rayleigh-sky-1871 | Paper: 25/40/63/80 and 25/41/71/90, about thirty comparisons; fit recomputed: -4.27 | FIXED: the page said the instrument is not described. Strutt described it in April 1871, same volume, pp. 278-279 | Dossier section 2 still says N/A. For the sky he moved along the spectrum and left the slits alone; the page changes the opening. Place missing |
| fraunhofer-grating-1821 | Translation of 1898: 260 wires, 0.001952, 38' 19.3", 0.00002175, gratings from 0.00002173 to 0.00002178, at least six readings | Nothing found | None |
| sted-2000 | Paper: 490 to 97 nm, 48 nm bead, 2.8 and 0.75 GW/cm2, less than 10 percent, forward and backward scan. Review of 2003: 28 nm sideways | Nothing found | None. The page says itself that the model comes out about twice as wide |
| kerr-1875 | Both papers: about 2 s, up to 30 s, glass as if compressed, carbon disulphide as if extended, paraffin flame | Nothing found | Square law of 1879 to 1880 rests on a review of 1932 (record only). Place missing |
| talbot-1836 | Paper: grating by Fraunhofer in gold leaf, ten or twenty feet, red and green, blue and yellow, one or two feet | Nothing found | Rayleigh 1881 rests on Wikipedia, as the page says. Place missing |

## Links

118 addresses of the first 48 experiments were fetched once each. All answered, and every DOI resolved to the right record. The links of the eight newest experiments were fetched too, except their DOI links, which were checked by record.

Not checked, or only in part:

| Link | Why |
|---|---|
| https://www.jstor.org/stable/107135 (young-1804) | Bot check, not passed |
| https://jcgt.org/published/0002/02/01/ (lippmann-1891, newton-prism-1672, newton-rings-1704, young-1804, talbot-1836) | Opens, but the page is built by a script; title not confirmed |
| https://refractiveindex.info/?shelf=glass&book=BK7&page=SCHOTT (herschel-infrared-1800) | Opens the data set "BK7-Schott, Lane", not the one named |
| DOI pages in general | Record checked, publisher page not read |
| No link given | Cherenkov 1937, Lippmann 1891, Brewster 1815, Evans 1961, Lett 1988 |
