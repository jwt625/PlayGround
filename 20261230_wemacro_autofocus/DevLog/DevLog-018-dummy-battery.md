# DevLog-018: printed dummy battery for the 80D

2026-12-31. Asked for by Wentao after the battery (date code 2016.02) ran empty twice in one day: a printed block in place of the LP-E6N, improvised metal contacts, 22 AWG wire, bench supply.

## Design
`scripts/cad_dummy_battery.py` draws, checks and slices it into `cad/dummy_battery/`. Body (stands on its wire end), lid (lies on its outer side), and a 9 mm slice of the contact end to try the fit.
- Size and slots from a public CAD model of the LP-E6 (GitHub, LesKaribous/Karibous-2026-PAMI-Ninja, IGES, 38.5 x 57 x 20.5). Only dimensions used. Agrees with photos of his battery within reading error. 0.3 mm smaller all around (Wentao asked for more margin), 56.8 long as before so that the latch and the contacts still reach.
- Seen from the label side with the contacts up: - 1.25 mm left of the middle, + 1.25 mm right, then the open pads T and C, which stay empty.
- Each slot 1.7 wide, 0.8 wall between them. Each contact is one strip, 2 mm wide, 15.9 long, 0.15 to 0.2 thick (0.25 at most): a 0.8 mm bow in the slot as the spring, along the outer wall, through the 5 mm end wall, then a 90 degree foot 6 mm outward behind that wall. It drops in from the label side. A rib under the lid traps the foot.
- The wire is soldered to the outer half of the foot before the strip goes in. Wires leave through two holes in the far end. Only two M3 x 8 screws and two inserts, both for the lid. Replaces a first version with clamp screws (Wentao: "i can also solder if needed. No need to design fancy fixture").
- Assembly page: `web/dummy/`, built with `node web/dummy/build.mjs` into `outputs/dummy-battery-assembly.html`; the part shapes come from `web/dummy/parts.json`, written by the CAD script. Run the CAD script first.
- The two long grooves on the label side and the room for the T and C springs are from the photo; their depth is an estimate.

- Latch pocket 4.75 square, 3 deep, 1.3 from the far end, as on the battery. The middle of the end face stays full length; whether the 80D's latch uses the pocket or the end edge is not known. Two wire holes, each wide enough for both wires.

## Not verified
- Fit and latch in the camera. Thickness and height of the camera's contact blades not measured.
- Whether the 80D needs T, C or both. The tape test below suggests it needs at least one; it does not say which. The printed block has no contact for either.
- Supply: 7.8 V, never above 8.4 V. Peak current 1 to 3 A is an estimate.

## Print, 2026-12-31
- Started about 18:53. Stopped at 19:01 on layer 1 with error 12FF8010 (related codes mean spool or filament stuck). Wentao fixed the printer and it ran again.
- The printer reports it finished, 284 of 284 layers, no error (read at 21:30). The bed was empty then, so it has been taken off. The part has not been inspected or tried in the camera.

## Tape test, and the camera does not start
- Suggested by Claude: T and C of the real battery covered with tape. Result from Wentao: the 80D did not turn on, and it still does not turn on without the tape.
- He can see and feel that the T contact is missing inside the camera. Whether it broke off now, earlier, or was never fitted is not known. A loose piece could short + to -: no battery in until the compartment is checked.
- The battery had run empty at 18:20, before the test. Its voltage has not been measured, so an empty battery is not ruled out as the cause.

Is a missing T normal on an 80D? No source found that settles it.

| Points to | Source | Limit |
|---|---|---|
| never fitted | Photography Forum thread saved by Wentao: Canon Rebel T3 with two contacts, a gap, one contact, said to be built that way; the camera came back by itself after 3 days | other model, cause unknown, page 1 of 2 |
| never fitted | dpreview thread 498595: T is usually the temperature sensor for the charger; some cameras have a contact for it, some not | general, not the 80D |
| fitted | Canon Community 190128, "One of the 4 springs in battery compartment fell off" | not readable from here, model unknown; search summary says replies called three normal |
| fitted | dpreview 4287908: Canon's DR-E6 coupler is reported to have "D" where the battery has "T" | forum report |

No documented 80D case with a broken T or C contact was found.

Next checks, in this order:
1. Look for a loose piece. Compare T with C: a slot with metal or a broken edge means it broke off; smooth plastic means it was never there.
2. Battery voltage across + and -: 8.4 V full, well under 7 V empty.
3. Clean C on camera and battery with isopropyl alcohol (tape glue). Both doors shut, SD card out, switch on.
4. Still dead: repair shop. Opening it exposes the flash capacitor. eBay lists an 80D "battery contact flex cable" for about $26 (266610100608, contents not confirmed); DC/DC boards about $58 to 90.

If the camera starts again, a decoded dummy battery (one with the battery's own electronics) is the safer choice. Do not power the camera from the printed block before T and C are understood.

## To do
- [x] Full print, 64 min, 22 g; the separate fit piece was skipped on his word
- [x] Tape test: no start with T and C covered, and none since
- [ ] The four checks above
- [ ] Decide: contacts for C (and T) in the block, a decoded dummy battery, or repair first
- [ ] Fit and latch in the camera without metal, then strips, polarity and voltage measured at the slots before it goes in
- [ ] First start, then 30 min of Wi-Fi and copying without pictures

Paused by Wentao on 2026-12-31 at about 21:30, to go on the next day.

Update 2026-12-31, 22:30: the camera works again (battery reading 50 %; which battery is not recorded), took 50 pictures and copied 2.3 GB. What brought it back is not recorded, and whether the T contact was ever fitted is still open.
