# DevLog-002: Results and run log

| | |
|---|---|
| Started | 2026-12-24 22:20 PST |
| Status | finished 2026-12-24 23:43 PST |

## Decisions
- [x] The published value and the story stay hidden until the visitor has a value, or asks for them. Reviews B and C found that the story gave results away; fixed in the shared page at 22:59.
- [x] The error is kept with the value in the browser, and the value is shown to the same place as its error.
- [x] A page of speeds of light alone had two usable points and was replaced by a results page for all experiments, in percent from the accepted value.
- [x] An experiment is listed only after an agent that did not build it gives the verdict "list".
- [x] Real data only where the licence allows it: the GW150914 strain (CC BY 4.0) and coastlines (public domain).

## Reviews
| File | Scope |
|---|---|
| DevLog-003 | Rømer, Young, Newton's rings, Hong-Ou-Mandel, Hanbury Brown and Twiss, Pound and Rebka |
| DevLog-004 | both Fizeau, Rubens, Sagnac, Ives, Franken, LIGO, Taylor |
| DevLog-005 | Fresnel and Arago, Bradley, Foucault, Aspect, eclipse, Betelgeuse, Michelson and Morley, Kirchhoff and Bunsen |
| DevLog-006 to 009, 012, 014 | the rest of the first 55 |
| DevLog-010 | facts and links on the first 55 pages |
| DevLog-011 | mouse, touch and keyboard |
| DevLog-013 | every drawing looked at |
| DevLog-016 | ten more experiments, reviewed by swapping |
| DevLog-017 | publication audit |

Errors worth remembering:
- Bradley: the parallax curve had the wrong sign, and the unit test asserted the same wrong sign. A test written by the author of a sign error does not catch it.
- Fizeau 1849: a step asked for a speed the slider could not reach. Follow the written steps literally when checking.
- Michelson and Morley: the drawn arrow of the Earth's motion contradicted the curve.
- Sagnac: the published slope did not follow from the runs it cited.
- Several stories told the outcome before the measurement.

## Run log
- 22:20 started. Dossiers first, then builders in groups of three experiments, then reviewers.
- 22:49 to 22:58 reviews A, B, C done: 22 experiments, all "list" after fixes.
- 22:57 all tests run together: 347 of 351 pass; the four failures are in experiments still being built.
- 23:00 README written, table generated from the data files. 48 experiments in the index.
- 23:05 review D and E done: 15 more, all "list" after fixes. Newton's prism had a sign error in the image shape.
- 23:09 review G done: Faraday, Lippmann, Nichols and Hull, Strickland and Mourou.
- 23:10 Maiman and Rayleigh built. 23:11 last builders started: Talbot, STED, Fraunhofer's grating, Kerr. Listed only if reviewed by 23:35.
- 23:09 review F done: Bragg, Zernike, Ashkin, Cherenkov, slow light, Fabry and Perot, attosecond pulses, all "list" after fixes.
- 23:14 fact check done (DevLog-010): no published value wrong; two false statements about what a paper does not say were fixed on the pages and in the dossiers. Herschel's computed 0.22 inch recomputed: 0.216 with a round ball.
- Running: input check, visual check, two reviewers, three builders.
- 23:15 STED built but held out (`held/README.md`): 210 nm against 97 nm published; the dye constant is not in the paper and was not fitted to the result.
- 23:16 all builders done, 405 tests pass.
- 23:17 to 23:19 last two reviews done (DevLog-012, DevLog-014). All 55 listed experiments have the verdict "list".
- 23:23 first commit: 55 experiments. 23:20 to 23:31 nine more built (DevLog-015), from Huygens's Iceland spar to 51 Pegasi, reviewed by swapping (DevLog-016).
- Input check (DevLog-011): on a phone, scrolling over a drawing or a slider changed the setting under the finger. Fixed in the shared controls.
- Visual check (DevLog-013): several drawings had light on paths it could not take (crystal faces in Rubens, the toothed wheel, prisms bending light once in the middle). Fixed. Numbers and unit tests had not shown any of this.
- 23:34 short last wave: Leavitt 1912, Kao and Hockham 1966, Ritter 1801. Built by 23:42 and reviewed by 23:47, or left out. Commit by 23:52 as planned.
- 23:38 Ritter 1801 held out: one later account as its only source, and no physics beyond its two numbers (`held/README.md`).
- 23:39 Leavitt 1912 listed; Kao and Hockham 1966 held out after review (`held/README.md`): the paper did not make that measurement.
- 23:39 smoke pass: every page opens without errors at 1280 px. 65 experiments listed, three held out.

## Known limits
- Nobody has taken a measurement by hand; scripts did, through the real controls.
- Headless Chromium only. No Safari, Firefox or real phone.
- Several models have the published or accepted value as an input. Their pages say so, and their agreement is no test.
- Some originals could not be opened; `sources/` and DevLog-010 say which.
- The later pages were not covered by the fact check in DevLog-010, only by their reviewers.

## Next
- [ ] Try ten pages on a real phone, and all in Safari and Firefox.
- [ ] Let a person who does not know the results run a few experiments.
- [ ] Licence for code and texts.
- [ ] The three held-out experiments.
