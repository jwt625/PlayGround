# XY stage options for tile-and-stitch

All prices seen 2026-12-30, USD unless marked. Nothing bought, no seller contacted.

How each price was seen:
- **P** = on the seller's own page. **L** = on a search-results page of the seller's site; item page not opened. **S** = only in a web search snippet, which may be stale; listing may have ended.
- "Claim" = vendor specification. No independent measurement was found for any stage in the table.
- eBay and Amazon refused automated access (403, 503). AliExpress served two result pages, then a bot check; its item pages need a sign-in. None was pursued further. So every eBay price is S and every AliExpress price is L.

## Requirement
- Load under 0.5 kg, center of mass 50-80 mm above the stage top. 50 mm per axis preferred, 25 mm acceptable. Repeatability 10-20 um is enough. Budget about $500 all in.
- Frame 2.1 x 1.4 mm; at 20 % overlap the step is about 1.7 x 1.1 mm.
- Wobble (calculated): 25 arc-seconds of pitch moves a point 80 mm above the stage by about 10 um sideways. 60 arc-seconds gives about 23 um. Overlap alignment absorbs this between tiles. Play or settling *during* a focus stack is the thing to avoid.
- **Stand limits:** base 270 x 170 mm, pillar 420 mm high (P, [WeMacro](https://www.wemacro.com/?product=vertical-stand)). Distance from pillar to lens axis: N/A, must be measured. For travel centered on the lens axis it must be at least half the stage top plus half the travel used (calculated):

| Stage top | Travel used | Needed pillar-to-axis distance |
|---|---|---|
| 90 mm | 25 mm | 58 mm |
| 101.6 mm (4 in) | 50 mm | 76 mm |
| 152.4 mm (6 in) | 50 mm | 101 mm |
| 152.4 mm (6 in) | 100 mm | 126 mm |

## Stage comparison
| Item | Travel, mm | Screw lead | Bearing | Accuracy, straightness (claims) | Height | Top and holes | Motor | Load | Price | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| **Used Danaher XY, 6x6 in plate** | 100 x 100 (listing: 4 in) | N/A; family standard 0.1 in | N/A | See family data below | N/A; family 89 mm | 6 x 6 in | Stepper, 5 V 1.0 A | N/A | $355 (S; listing last updated 2025-08) | [eBay 205404954789](https://www.ebay.com/itm/205404954789) |
| Used NEAT XY, 6x6 | N/A | N/A | N/A | N/A | N/A | 6 x 6 in | API Gettys 23D-6102BN | N/A | $289 or offer (S) | [eBay 256434845149](https://www.ebay.com/itm/256434845149) |
| Used Danaher XY, 6 in table | N/A | N/A | N/A | N/A | N/A | 6 in | "With motors" | N/A | $299.95; also $599.95 in another snippet (S) | [eBay 267223972458](https://www.ebay.com/itm/267223972458) |
| Used Danaher NEAT XY, NEMA 17 | N/A | N/A | N/A | N/A | N/A | N/A | NEMA 17 | N/A | $449.99 + $45 shipping (S) | [eBay category](https://www.ebay.com/b/XY-Rotary-Positioning-Stages/181746/bn_16566707) |
| **Manual XY 90x90, 25 mm** (MAXY-90R-25) | 25 x 25 | N/A | Crossed roller | 20 um parallelism (S) | N/A; similar T90XY-25L 36 mm | 90 x 90 | None | 9.5 kgf (S) | $172 (S; $166.84 discounted) | [Optics Focus](https://optics-focus.com/xy-table-p-759.html?language=en) |
| Manual XY 90x90 (T90XY-25L) | 25 x 25 | 0.5 mm | Crossed roller | Moving flatness 20 um over 25 mm | 36 mm | 90 x 90, holes N/A | None | 9.5 kgf | N/A | [MPositioning](https://www.mpositioning.com/products/Manual-XY-Translation-Stage-T90XY-25L) |
| Manual XY 90x90 (XY90) | N/A | N/A | "Cross rail" | N/A | N/A | 90 x 90 | None | N/A | $102.49 (L) | [AliExpress](https://www.aliexpress.com/w/wholesale-electric-xy-displacement-platform.html) |
| **Electric XY, 80 mm table** | 40 | N/A | N/A | "Micron-scale" (title only) | N/A | 80 mm | N/A | N/A | $331.69 (L) | [AliExpress 3256812073371481](https://www.aliexpress.us/item/3256812073371481.html) |
| Electric XY, "ultra thin" 120 mm | N/A | N/A | N/A | N/A | N/A | 120 mm | N/A | N/A | $599.29 (L) | [AliExpress 3256813454636347](https://www.aliexpress.us/item/3256813454636347.html) |
| Ball screw XY table with steppers | N/A | N/A | N/A | N/A | N/A | N/A | Stepper | N/A | $530.89 (L) | [AliExpress 3256813536375726](https://www.aliexpress.us/item/3256813536375726.html) |
| **New MOXY-02-50-50** (over budget) | 50 x 50 | 1 mm ground lead screw | Crossed roller | Repeatability <5 um one way, backlash <20 um; single axis: pitch 25 arc-sec, yaw 60 arc-sec | N/A | 90 x 110, M4 and M6 | NEMA 17, 1.7 A, DB9 | 8.5 kg | $792, in stock (P) | [Optics Focus](https://optics-focus.com/product/motorized-xy-stage/) |
| New MOXY-02-30-30 (over budget) | 30 x 30 | 1 mm | Crossed roller | Same; pitch 20, yaw 15 arc-sec | N/A | 90 x 90, M4 and M6 | NEMA 17, 1.7 A | 8.7 kg | $696, in stock (P) | same page |
| Two MOX-02 single axes, 30 or 50 mm | 30 or 50 | 1 mm | Crossed roller | As above | N/A | 90 x 90 or 110 x 90 | NEMA 17 | 10 kg | $348 or $396 each (P) | [Optics Focus](https://optics-focus.com/product/miniature-motorized-linear-stage/) |
| Two FUYU FSK40J, 50 mm | 50 | G1610 (10 mm by naming, not stated) | Linear guide | +/-20 um | 47 mm each, plus joining plate | M5 holes | NEMA 23, 2.0 A | 20 kg | $123 each (P) | [Oyostepper](https://www.oyostepper.com/goods-1399-FSK40J-Linear-Guide-Linear-Module-Ball-Screw-for-CNC-Linear-Stage-with-Nema-23-Stepper-Motor.html) |
| FUYU FSK40 XY, 50 mm | 50 x 50 | N/A | Linear guide | N/A | N/A | N/A | N/A | N/A | GBP 409.88 (S) | [Amazon UK](https://www.amazon.co.uk/FUYU-Mult-Axis-Machine-Robotic-Stepper/dp/B085BD5SNF) |
| Used THK KR20 or KR15 rails | 30 to 200 | 1 mm on some | Recirculating ball | N/A | N/A | Small carriage | Usually none | N/A | About $92 to $200 each (S) | [eBay KR1501B](https://www.ebay.com/itm/315351643283), [KR20 search](https://www.ebay.com/sch/i.html?_frs=1&_nkw=thk+kr20&_sop=3) |
| Used Ludl LEP microscope XY | N/A | N/A | N/A | N/A | N/A | Microscope insert | Stepper, "untested" | N/A | $499.99 (S) | [eBay 225631338138](https://www.ebay.com/itm/225631338138) |
| Used Prior ES125100 XY | N/A | N/A | N/A | N/A | N/A | Microscope insert | N/A | N/A | $399.99 (S) | [eBay search](https://www.ebay.com/shop/motorized-microscope-stage?_nkw=motorized+microscope+stage) |
| Used Zaber T-LSM050A, one axis | 50 | N/A | N/A | N/A | N/A | N/A | Controller built in | N/A | $699.99 (S) | [eBay listing category](https://www.ebay.com/b/Motorized-Linear-Stage/bn_7006310055) |
| Used Thorlabs MTS50-Z8, one axis | 50 | N/A | N/A | N/A | N/A | N/A | DC servo, needs its own controller | N/A | About $390 to $472 (S) | [eBay search](https://www.ebay.com/shop/thorlabs-stage?_nkw=thorlabs+stage) |
| OpenFlexure block stage | 2 x 2 x 2 | Flexure | Printed flexure | Sub-100 nm steps | N/A | N/A | Small steppers | N/A | N/A | [OpenFlexure](https://openflexure.org/projects/blockstage/) |
| openUC2 motorized XY table | N/A | N/A | Microscope slide stage | "Approaches the micrometer" | N/A | Slide holder | 2x NEMA 17 pancake | N/A | About EUR 200 to build (P) | [GitHub](https://github.com/openUC2/UC2-Motorized-XY-Table) |

Other new lab stages are far over budget: OptoSigma 50 mm XY $4,039 to $4,573 (S), Zaber ASR from $5,647 (S).

WeMacro: no motorized XY found. It sells manual ones: Fine X-Y adjustment platform 2.0 at $69, and XYR stage with specimen holder at $139 (P).

### Dover/NEAT family data (the used Danaher and NEAT stages)
NEAT became Danaher Precision Systems, now Dover Motion. From the Dover [XYR page](https://dovermotion.com/products/linear-stages/xy-stages/xy-positioning-stage-xyr) and [2015 datasheet](https://dovermotion.com/d/?h=dc4e047):

| | XYR-4040 | XYR-6060 |
|---|---|---|
| Travel | 50 x 50 mm | 100 x 100 mm |
| Top | 4 x 4 in | 6 x 6 in |
| Flatness and straightness | 5 um | 6 um |
| Repeatability, commercial grade | +/-6 um | +/-6 um |
| Load | 75 kg | 95 kg |
| Mass | 3.9 kg | 7.3 kg |

- Both: 3.5 in (89 mm) high; standard lead 0.1 in; 200 steps/rev; limit switches built in; four #10-32 threaded holes in the top.
- The XYR has crossed rollers. The XY series has the same dimensions but other ways, so the datasheet flatness does not apply to it. A used "6x6" listing could be either.
- Wiring is published. Motor DE-9: pins 1, 2 = coil A; 4, 5 = coil B; 6, 9 = center taps (leave open). Limits DE-9: 1 = +5 V, 2 = + limit, 3 = - limit, 5 = ground. So no original controller is needed. Older units may differ: check with a meter first.
- Matching a used listing to XYR-6060 is an inference from the 6 x 6 in top and 4 in travel.
- **XYR-4040 is the ideal size here. No used one was found.** Worth a saved eBay search.

## Controllers
| Board | Price | Drive | From Python on the Mac | Notes |
|---|---|---|---|---|
| **Pololu Tic T500, one per axis** | $34.95 soldered, $32.95 not (P, [Pololu](https://www.pololu.com/product/3134)) | 1.5 A continuous, up to 1/8 step, 4.5-35 V | [ticlib](https://github.com/jphalip/ticlib) over USB, or Pololu's `ticcmd` | Limit switch inputs with [homing](https://www.pololu.com/docs/0J71/5.6). Position readback. macOS software exists |
| Pololu Tic T249, one per axis | $54.95 soldered (P) | 1.8 A, up to 1/32 step | same | One macro builder avoids its driver chip for uneven current near zero |
| FluidNC 6x controller | $49, in stock (P, [Elecrow](https://www.elecrow.com/6x-cnc-controller-for-fluidnc.html)) | None: needs external drivers | G-code over USB serial (pyserial) | 8 switch inputs |
| FluidNC 4x with TMC2209 | $49, **out of stock** (P, [Elecrow](https://www.elecrow.com/store/BartDring)) | On board | same | Would be the neatest single board |
| FluidNC 2-axis TMC2209 | $40, **out of stock** (P) | On board | same | |
| Optics Focus MOC-01-2-110 | $589 (P) | 2 axes | N/A | Not worth it; the stages use standard NEMA 17 motors |

Recommendation: two Tic T500. A macro builder ran a Mitutoyo 10x stack-and-stitch rig with them on a WeMacro vertical stand ([thread](https://www.photomacrography.net/forum/viewtopic.php?t=39396)).

Power: Mean Well GST60A24-P1J, 24 V 60 W, $19.40 (P, [Bravo Electro](https://www.bravoelectro.com/gst60a24-p1j.html)). AC cord sold separately. 2.1 mm plug.

## Best 3 configurations
Totals exclude shipping, tax, duty, AC cord, USB cables, connectors and screws. Prices for those were not looked up.

### 1. Used Danaher/NEAT 6x6 in XY plus two Tic T500
| Part | Price |
|---|---|
| Danaher XY, 4 in travel | $355.00 (S) |
| 2x Tic T500, soldered | $69.90 |
| 24 V supply | $19.40 |
| **Total** | **$444.30** |

- With the $289 NEAT listing instead: $378.30, but its travel is not stated.
- 0.1 in lead at 1/8 step = 1.6 um per microstep (calculated; assumes the standard lead).
- Also needed: 2 male and 2 female DE-9 breakouts or cables, and a printed or metal adapter plate.
- Leaves about $56 for shipping and small parts. A similar stage showed $45 shipping.

### 2. Manual 90x90 crossed-roller XY, motorized
| Part | Price |
|---|---|
| MAXY-90R-25, 25 x 25 mm | $172.00 (S) |
| 2x NEMA 11 motor, 11HS20-0674S | $21.52 (S, [StepperOnline](https://omc-stepperonline.com/nema-11-bipolar-1-8deg-12ncm-17oz-in-0-67a-6-2v-28x28x51mm-4-wires.html)) |
| 2x Tic T500, soldered | $69.90 |
| 24 V supply | $19.40 |
| **Total** | **$282.82** |

- Lowest height, about 36 mm if it matches the T90XY-25L. New parts. Only 25 mm travel.
- The micrometer thimble moves up to 25 mm along its axis as it turns, so a rigid coupling will not work. Use a gear on the thimble with a long pinion, or a motor on a slide.
- Also needed: printed motor brackets and gears, 2 to 4 limit switches.
- 0.5 mm lead at 1/8 step = 0.3 um per microstep before gearing (calculated; assumes 0.5 mm, as on the T90XY).

### 3. AliExpress electric XY, 40 mm travel, 80 mm table
| Part | Price |
|---|---|
| Stage 3256812073371481 | $331.69 (L) |
| 2x Tic T500, soldered | $69.90 |
| 24 V supply | $19.40 |
| **Total** | **$420.99** |

- New and already motorized, right size for the stand. Everything except price, travel and table size is unknown. The price may be for the cheapest variant, even a single axis.

### If the budget can stretch
MOXY-02-50-50 + two Tic T500 + supply = **$881.30** before shipping. Best fit on paper: new, 50 mm, 90 x 110 mm top, hand wheels, limit switches. The MOXY-02-30-30 version is $785.30.

## Known problems
- **Fit of option 1.** The XYR-6060 is 89 mm high and 7.3 kg. Its motors stick out about 4.2 in on two sides and move with the lower axis. The listing gives 11 x 11 in overall. It may not clear the pillar.
- **Height budget.** 89 mm of stage plus a tilted holder uses much of the 420 mm pillar. Check against the lens and rail height before buying.
- **Used stages** may have worn ways, dried grease, wrong motors or failed limit sensors.
- **Two FSK40J** were dropped: each is 277 mm long (50 mm + 227 mm), longer than the stand base. Stacked height is over 94 mm, no limit switches are listed, and no pitch or yaw is given.
- **Cheap mini stepper slides** (T-type, $30 to $190): a forum user reports they overheat quickly on macro controllers and carry little more than themselves ([thread](https://www.photomacrography.net/forum/viewtopic.php?f=25&t=38091)).
- **Resonance.** The builder above heard resonances during speed changes, and each motor needed its own tuning. Wait after each move before exposing.
- **Motor heat.** Steppers draw current at rest. Lower the holding current between moves and check for drift; do not switch it off mid-stack.
- **Backlash.** Always approach each tile from the same side.

## Not verified
1. Whether any eBay listing is still live, its condition, shipping cost, and exact model.
2. Pillar-to-lens-axis distance and free height on the WeMacro stand.
3. Specifications, variants, shipping and duty for all AliExpress items.
4. Height of the MOXY stages. Ask the seller for a drawing.
5. Lead and coil current of the Gettys 23D-6102BN motor; no datasheet found. The $355 listing says 5 V, 1.0 A, within the Tic T500 rating.
6. Settling time and vibration at 1/8 s for any option. No measurements found; test on the rig.
7. ticlib on this Mac.

## Check by the coordinating session, 2026-12-30
The Optics Focus link p-759 returns 404. The live page is https://optics-focus.com/product/xy-table/ : MAXY-90C-25, center micrometer, $172.00, 90 x 90 mm, +/-12.5 mm, parallelism 0.02 mm, 9.5 kgf, 0.94 kg, drawing and STEP offered. "MAXY-90R-25" was not confirmed.
