# DevLog-003: Review A

| | |
|---|---|
| Date | 2026-12-24, 22:39 to 22:49 PST |
| Reviewer | an agent that built none of these |
| Scope | romer-1676, young-1804, newton-rings-1704, hong-ou-mandel-1987, hanbury-brown-twiss-1956, pound-rebka-1960 |
| Method | Equations derived again and values computed; key claims compared with the source; each measurement done once in the page at 1280 wide by a script that sets the real sliders and buttons; full-page screenshots at 1280 (during or after the measurement) and 390 (on load only) |
| Tests | all six files pass after the changes (48 tests) |

No sign or unit error in the physics. No result is pushed towards the known answer. No page is wider than the screen and there were no console errors.

| Experiment | My result in the page | Published | Modern | Verdict |
|---|---|---|---|---|
| romer-1676 | 17.1 +/- 0.62 min | 22 | 16.63 | list |
| young-1804 | 548 +/- 6.6 nm | 645 | 555 | list |
| newton-rings-1704 | 279 +/- 0.98 nm | 285.4 | 277.5 | list |
| hong-ou-mandel-1987 | 117 +/- 6.5 fs | about 100 | 111 | list |
| hanbury-brown-twiss-1956 | 5.6 +/- 0.65 mas | 6.8 +/- 0.5 (probable error) | 5.936 | list |
| pound-rebka-1960 | 5.30 +/- 0.66 in 10^15 | 5.13 +/- 0.51 | 4.92 | list |

For young and newton the script put the marks at line positions I had computed, so the small errors there show that the page works, not how well an eye does.

## romer-1676
| Finding | Action |
|---|---|
| If the first note was made late in the year, a July night began after Io had already come out, so it could not be timed | Fixed: watching now always starts at least 60 s of clock time before Io appears |
| In autumn the wait is about 17 to 23 s with nothing to see | Said in step 3 |
| The report prints only "22", without a unit, in the French page image (p. 235) and in the English version. The page said "22 minutes" as if printed | Said in the note, the source line and the dossier |
| The note tied the 22 to eight years of data. The report gives it from many revolutions taken together; the eight years support the effect in general | Reworded |
| Time, date, 10 minutes, September, eight years, forty revolutions | Agree with the report |
| Side on which Io appears, inverted view, shadow and direction of motion in the plan | Correct |

## young-1804
| Finding | Action |
|---|---|
| The story gave 567, 560 and 570 nm before the visitor had measured | Moved to the note of the published value, which stays hidden until then |
| Card about 1/30 inch, white middle, lines vanish with one side shut, 0.0000127 and 0.0000112 inch, "unknown deviation" | Agree with the text of the lecture |
| His three wire pairs, set in the page, give 996, 698, 656 nm by his rule and 568, 558, 571 nm by the edge theory | Agrees with the dossier within the setting of the marks |
| At 0.4 m the first pair is close together and dim; a visitor may take the second pair. The page then says there is no such line | Open, acceptable |

## newton-rings-1704
| Finding | Action |
|---|---|
| In daylight the "dark" rings are violet, then purple and dull pink; a lay visitor cannot know which to measure | Said in step 2 and in the tip of the ring slider |
| "Fits of easy reflexion and transmission" was not explained; "he found the air there" was unclear | Reworded |
| Sphere 182 inches, 1/5 inch, 80 to 79, 1/88952, 1/89063, 1/89000 | Agree with the 1730 text |
| Shape of the pressed glasses (elastic ball on a flat), tilt and slope formula | Derived again, correct |
| The error is the scatter about the line only. It does not include a steady bias in judging where a ring is darkest | Open |

## hong-ou-mandel-1987
| Finding | Action |
|---|---|
| Width 16.64 um, 111 fs, half-depth slope, chance pairs 40.5 per run, factor 1.41 between dip and packet | Derived again, correct |
| 16 um, 50 fs "which should really be doubled", 302.5 um, 0.95, 3 x 10^13 rad/s, 7.5 ns, 35 to 80 ns | Agree with p. 2046 of the paper |
| Light paths: both mirrors, splitter lying along the axis, both outputs | Possible as drawn |
| No place is given | Open: the dossier has none |

## hanbury-brown-twiss-1956
| Finding | Action |
|---|---|
| "Flickers millions of times a second" is wrong for starlight; the flicker is far faster, and 5 to 45 MHz is only the part that was amplified | Reworded |
| After a change to the lamps or of the spacing, the traces showed the old flicker for some seconds, so unrelated lamps seemed to flicker together | Fixed: traces are renewed at once |
| In 1956 the correlation at zero spacing was fitted together with the diameter; here it is taken as known | Added to what is left out |
| 0.0068 +/- 0.0005 as probable error, 18 h, five months, 15.5 to 20 degrees, 156 cm, four spacings | Agree with the paper |
| 5.936 +/- 0.016 and 6.039 +/- 0.019 mas | Agree with the 2003 abstract |
| "Looked like a point in every telescope of the time" has no source in the dossier. By calculation a 5 m mirror resolves about 20 mas in blue light, so it holds | Open, kept |
| The result line shows a probable error beside standard errors | Open: explained only in the note |

## pound-rebka-1960
| Finding | Action |
|---|---|
| Step 3 promised that the readings "settle onto two lines"; the correction moves them only a little | Reworded |
| Signs of gravity, temperature and slow speed; balance at 6.01 (up) and 4.54 um/s (down); 4.92 for both ways | Derived again, correct |
| -(5.13 +/- 0.51), 1.05 +/- 0.10, about 10 days, 74 feet, four times, 1 degree | Agree with the paper |
| "A few parts in 100 000" for the 2018 satellites | Holds for the cited paper: (4.5 +/- 3.1) x 10^-5 for the redshift alone. The dossier gave it (0.19 +/- 2.48) x 10^-5, which is from the other 2018 paper, Delva et al.; dossier corrected, page unchanged |
| The notebook can show "-0.00" degrees | Open, cosmetic |

## Shared files
Nothing needs changing for these six. `ui.answer` has no way to mark a probable error; only hanbury-brown-twiss-1956 would use it.

## Not checked
- Thumbnails were not made again; the main views look the same.
- The 390 wide pages were looked at on load, not worked through.
- Publisher pages behind the DOI links were not opened; the papers were read as open copies.
- The 1807 lectures (young-1804) rest on Wikipedia, as the page says.
