# Rig and lens facts: WeMacro rail and stand, Raynox tube, MP-E 65, EOS 80D, software

Collected 2026-12-30. For the XY stage mount (DevLog-001) and the pluggable stand (DevLog-002).

Basis tags:
- **V** vendor or maker statement, page or manual opened
- **3P** third party, page opened
- **S** seen only in a search extract; the page itself refused to open
- **C** calculated here from V numbers
- **P** estimate here from a vendor photo or drawing (pixel scaling). Good to a few mm at best. Measure before cutting metal.
- **N/A** not found

## 1. What decides the design

1. **At 55 degrees tilt and 4x to 5x, the rim of the MP-E front barrel reaches the plane of the board.** Barrel about 62 mm across (P), working distance 44 mm at 4x and 41 mm at 5x (V). The low point of the rim is 51 to 54 mm to the side of the target. Nothing may be there at board height: no bench, stage top, fixture or long board. See section 5.
2. The front barrel is a **straight cylinder, no taper** (P, vendor side photo at about 5x).
3. The plane of focus moves 75 mm relative to the camera between 2x and 5x (C), out of 100 mm rail travel. The stand needs coarse height adjustment, or the rail is re-clamped on the column.
4. The optical axis falls about 50 mm behind the front edge of the base plate, near the front group of 1/4 inch holes (P).
5. The rail takes 4 kg vertical (V). 80D plus MP-E 65 is 1.44 kg (C from V).

## 2. WeMacro rail (PRO 100)

| Item | Value | Basis | Source |
|---|---|---|---|
| Travel | 100 mm | V | [1] |
| Load | 4 kg vertical, 5 kg horizontal | V | [1] |
| Minimum step | 1 um, single direction | V | [1] |
| Backlash | 220 um recommended software setting; the phone app page says about 180 um for a new rail; about 26 um inferred on his rig in one run | V, V, own (DevLog-000) | [1][2] |
| Screw lead | N/A as a statement. 6400 pulses per mm (third-party app) fits a 1 mm lead with 200 steps and 32 microsteps: inference only | - | DevLog-000 |
| Size | 250 x 80 x 81 mm | V | [1] |
| Weight | about 1.3 kg | V | [1] |
| Supply | 12 V 2 A; about 0.3 A in micron mode, about 0.8 A in mm mode | V | [1] |
| Base | Arca-compatible foot, slides into an Arca clamp; can also be screwed on | 3P, V | [3][4] |
| Front end plate | two 1/4 inch and two 3/8-16 threaded holes; two M5 holes for lens support | V | [5] |
| Carriage | quick release clamp supplied; carriage plate hole pattern N/A | V | [1] |
| Control | USB (Windows, macOS), Bluetooth 4.0 (iOS, Android, macOS); 3.5 mm shutter output (2.5 mm before 2021-03-17) | V | [1][2] |

Vendor advice: with a 1/4 inch screw in the rail foot the rail cannot slide out of the clamp when vertical [4].

## 3. Vertical stand 2.0 with horizontal kit

| Item | Value | Basis | Source |
|---|---|---|---|
| Base plate | 270 x 170 mm | V | [4] |
| Plate thickness | about 8 mm | P | [6] |
| Plate material | aluminum, per an owner; vendor N/A | 3P | [3] |
| Feet | 4 rubber, screwed on; plate underside about 22 mm above the table | V, P | [4][6] |
| Column height | 420 mm | V | [4] |
| Column section | 2 inch square, per an owner; slotted profile | 3P | [3] |
| Column fixing | three brackets, M8 screws | V | [7] |
| Weight | 2.6 kg on the product image, 3.5 kg in the shop table (possibly the shipping weight). Disagreement | V | [4] |
| Load rating | N/A | - | - |
| Clamps | two quick release clamps on the column, sliding and re-clampable | V | [4] |
| Sample slider | 4-way slider, convertible to 2-way. Vendor: 4-way may be too high once the fine XY platform is added. Height N/A | V | [4] |
| Horizontal kit | 200 mm quick plate, L corner, 1/4 inch screw, 1/4 inch to M8 adapter, nut. Lays the column flat on the same base; the sample sits on an upright plate at the end | V | [4] |
| Tilted mounting (between vertical and horizontal) | not shown or described | N/A | - |
| Threaded holes | text says six 1/4 inch; the drawing and an owner say eight (1/4-20) | V, 3P disagree | [3][4][7] |

An alternative column (460 mm, triangular webs, $169) exists for more stiffness [8]. Not needed to start.

### Hole map of the base plate (P)
Scaled from the vendor's unscaled assembly drawing [7]: plate 270 mm = 335 px. Error about +/-2 mm.

| Hole | From front edge, mm | From centerline, mm | Probable use |
|---|---|---|---|
| Front group | 14.5 / 30 / 45 | 0 | 1/4 inch, sample slider |
| Center row | 95 / 135 | 0 | N/A |
| Side rows | 40 / 81 / 120 | +/-75 | 1/4 inch threaded, accessories |
| Front pair | 10.5 | +/-45 | 1/4 inch threaded, accessories |
| Column brackets | 170 (center), 229 (sides) | 0, +/-61 | M8 |
| Two slots | 30 to 181 | +/-30 to +/-60 | open slots, 30 mm wide |

Column center then sits about 229 mm from the front edge and its front face about 204 mm.

### Throat and height (P)
Scale from the vendor's photo of an MP-E 65 on this rail and stand [6]: 250 mm rail = 410 px. Check: focus ring comes out at 81 mm, which is Canon's maximum diameter, and the lens length at 229 mm, which is Canon's 5x value.

| Item | Estimate |
|---|---|
| Column face to optical axis, MP-E on its own collar, screwed straight to the carriage | about 154 mm (rail plus clamp 88, collar foot to axis 66) |
| Same with the Raynox tube on its two clamps | N/A, different clamps |
| Mitutoyo tip above base plate, vendor photo [9], carriage mid travel | about 160 mm, +/-20 |
| MP-E focus plane above base plate, same rail position | 2x 200 mm, 3x 185, 4x 155, 5x 125; +/-30 |

The rail can be slid down, and perhaps somewhat up, from that position, and moves 100 mm on its own.

### XY stages seen on this stand
- WeMacro Fine X-Y platform 2.0: manual, 13 mm per axis, 52 mm high without nut and clip, 1/4 inch hole on both sides, $69, 0.5 kg (V) [10].
- XYR stage: the same plus 360 degree rotation, $139 (V) [11].
- Owner M. Wyatt used this rail and stand with an XY positioner and a Mitutoyo 5x on a 200 mm tube lens, and reported plenty of vertical room. Light: 3 strobes at 120 degrees through a foam cup around the lens. His stitched chip image was done before the stand was in use (3P) [3].
- Motorized XY on this stand: none found.
- Vendor assembly video, 2025 hardware: https://www.youtube.com/embed/DANxk9cys2A (listed, not watched).

## 4. Raynox DCR-150 tube assembly

| Item | Value | Basis | Source |
|---|---|---|---|
| Focal length | 208 mm, +4.8 diopter | 3P, quoting the Raynox rating | [12] |
| Magnification with 10x / 200 mm objective | 10.4x | C | - |
| Field on the 80D at 10.4x | 2.14 x 1.43 mm, 0.36 um per pixel | C | - |
| Orientation | reversed; vendor found this better on full frame. A forum expert recommends normal orientation as simpler and says both work | V, 3P disagree | [13][14] |
| Coverage | no vignetting up to 24 x 36 mm (3P). Objective rated for a 30 mm image circle; APS-C diagonal is 26.8 mm | 3P, C | [14][15] |
| Parts | three 50 mm and one 10 mm M42 tubes, two 46C clamps, two quick release clamps, 200 mm plate, adapters | V | [13] |
| Length to camera flange | N/A. Tubes alone 160 mm (C); adapters and Raynox not stated | - | - |
| Weight | 0.8 kg (shop table, may be shipping weight) | V | [13] |

## 5. Canon MP-E 65mm f/2.8 1-5x

Canon manual CT1-8506-004 [16] unless noted.

| Magnification | 1x | 2x | 3x | 4x | 5x | Basis |
|---|---|---|---|---|---|---|
| Working distance, front of lens to subject, mm | 101 | 63 | 51 | 44 | 41 | V, read from Canon's chart, +/-1; 101 and 41 confirmed in text [17] |
| Focal plane to subject, mm | 243 | 238 | 253 | 285 | 313 | V |
| Lens length from mount, mm | 98 | 131 | 158 | 197 | 228 | C: row above minus 44 minus working distance. Canon states 98; a shop lists 229 maximum (S) |
| Effective f-number at f/2.8 | 5.6 | 8.4 | 11.2 | 14 | 16.8 | V |
| Field on the 80D, mm | 22.3 x 14.9 | 11.2 x 7.5 | 7.4 x 5.0 | 5.6 x 3.7 | 4.5 x 3.0 | C |
| Subject size per pixel, um | 3.7 | 1.9 | 1.2 | 0.93 | 0.74 | C |
| NA at f/2.8 | 0.09 | 0.12 | 0.13 | 0.14 | 0.15 | C, pupil ratio 1 |

Canon depth of field table, total depth in mm:

| | f/2.8 | f/4 | f/5.6 | f/8 | f/11 | f/16 |
|---|---|---|---|---|---|---|
| 1x | 0.396 | 0.560 | 0.792 | 1.120 | 1.584 | 2.240 |
| 2x | 0.148 | 0.210 | 0.297 | 0.420 | 0.594 | 0.840 |
| 3x | 0.088 | 0.124 | 0.176 | 0.249 | 0.352 | 0.498 |
| 4x | 0.062 | 0.088 | 0.124 | 0.175 | 0.247 | 0.350 |
| 5x | 0.048 | 0.067 | 0.095 | 0.134 | 0.190 | 0.269 |

- Circle of confusion: the manual does not state it. The table fits 2 N c (m+1) / m^2 with **c = 0.035 mm** (C). That is a full-frame print criterion, about 9 pixels on the 80D: **too loose for step size**. Wave-optics depth, wavelength / NA^2 at 0.55 um, f/2.8: 39 um at 2x, 31 at 3x, 27 at 4x, 25 at 5x (C).
- Range is 1x to 5x only; it cannot focus to infinity (3P) [18]. Manual focus; turning the ring sets magnification, focus is by moving the camera.
- Effective f-number = f-number x (magnification + 1). Range f/2.8 to f/16.
- Aperture is electronic, set from the camera (V: electromagnetic diaphragm) [19].
- 710 g, 81 mm maximum diameter, 58 mm filter thread. Filter and macro flash cannot be used together.
- Tripod collar rotates and comes off with the lens removed. Foot thread size N/A in the manual.
- No extenders, EF12/EF25 tubes or 250D/500D close-up lenses, per Canon.
- **Entrance pupil position: N/A.** Three lens groups move, so it changes with magnification. The lens follows the simple effective-aperture formula well, so pupil ratio is near 1 (3P) [20].

### Front barrel
| Item | Value | Basis |
|---|---|---|
| Outer diameter at the front | about 62 mm, +/-2 | P [6]. A review says 58 mm [21]; that equals the filter thread, and the barrel must be larger than its own thread |
| Shape | straight cylinder for the last 74 mm at 5x, then steps to the 81 mm ring | P |
| Front glass | about 20 mm across | 3P [21] |

Because the glass is much smaller than the barrel, no part of the rim is needed optically, but it cannot be removed.

### Clearance with the lens 55 degrees from the board normal (C)
Radius 31 mm. Height is measured from the plane of the target, on the side the lens leans to. The same applies if the sample is tilted instead of the lens.

| | 2x | 3x | 4x | 5x |
|---|---|---|---|---|
| Lowest point of rim above target plane, mm | +11 | +4 | 0 | -2 |
| Same with radius 30 / 32 mm | 11.6 / 9.9 | 4.7 / 3.0 | 0.7 / -1.0 | -1.1 / -2.7 |
| Its sideways distance from target, mm | 69 | 60 | 54 | 51 |
| Steepest tilt before the rim touches the plane | 64 deg | 59 deg | 55 deg | 53 deg |
| Nearest part of the front face, sideways, mm | 34 | 24 | 18 | 16 |
| Height of front face 20 mm sideways, mm | above 80 | 60 | 48 | 43 |
| Height of front face 40 mm sideways, mm | 53 | 32 | 20 | 14 |

Reading it:
- Lean the lens **across the narrow width** of a module, with the module raised on a post narrower than about 45 mm on the lens side. The side wall is then far below the barrel: it blocks the view, not the lens.
- Lean along the length and the rest of the module lies under the barrel. At 4x to 5x a target more than about 40 mm from the module end on the lens side is at risk.
- **View over a wall.** The lowest rays at f/2.8 rise at 28 degrees (2x) to 26 degrees (5x). A wall needs this distance from the target:

| Wall or neighbor height above target | 1 mm | 2 mm | 3 mm | 5 mm | 8.5 mm |
|---|---|---|---|---|---|
| Clear distance needed | 2 mm | 4 mm | 6 mm | 10 mm | 17 mm |

- If that fails: less tilt, turn the module so the open side faces the lens, or 2x to 3x and crop.

### Lighting in the gap
| Option | Facts | Fit at 4x to 5x and 55 degrees |
|---|---|---|
| Canon ring flash MR-14EX / II | Canon supports it on this lens 1x to 5x (V) [16]. Unit 129.6 x 112.1 x 25.3 mm (S, Canon Europe). Reviewer: adds about 1 inch in front and overshoots the subject above 4:1 (3P) [21] | Poor. Leaves about 16 mm of 41 (C) and widens the front, so it meets the board plane sooner |
| Canon twin flash MT-24EX / MT-26EX-RT | Canon supports MT-24EX and recommends the MP-E65 hood with it (V) [16]. MT-26 heads 62.3 x 55.8 x 49.1 mm, mount ring 136.6 x 91.1 x 29.9 mm (S) | Heads can aim inward, but ring and heads are bulky on the low side. Better off the lens |
| Small LEDs on arms, continuous | Base plate has 1/4 inch holes for arms (V) [4]. The rig's live view focusing needs continuous light anyway | Best fit. Light from the high side and the two flanks; the low side has no room |
| Diffuser | Foam cup around the lens used on this same stand (3P) [3]. WeMacro sells 80 and 120 mm half domes (V) [22]. An MP-E user reports softer light the closer the diffuser is (3P) [23] | Thin sheet or cut cup following the light cone. A full dome does not fit under the low rim |

Flash also disables the silent shutter mode (section 6). No source gave a measured diffuser gap for this lens at 5x.

## 6. Canon EOS 80D

| Item | Value | Basis | Source |
|---|---|---|---|
| Sensor | 22.3 x 14.9 mm. Some reviews say 22.5 x 15.0; Canon's figure used | V | [24] |
| Pixels | 6000 x 4000 | V | [25] |
| Pixel pitch | 3.72 um | C | - |
| Weight | 650 g body only, 730 g ready to shoot (CIPA) | V | [24] |
| Size | 139.0 x 105.2 x 78.5 mm | V | [24] |
| Flange to sensor | 44.0 mm | 3P | [26] |
| Tripod socket to optical axis | N/A | - | - |
| Wired release | RS-60E3 type socket; WeMacro cable 1C | V | [25][5] |

**Electronic first curtain.** Canon's manual (p272) offers Silent LV shooting Mode 1, Mode 2, Disable, and never says "electronic first curtain" for it. A microscopist showed that this mode is an electronic first curtain on earlier EOS bodies and gives sharper images at high magnification (3P) [27]. Applying that to the 80D is an inference. Canon's limits: any flash forces Disable; non-Canon flash needs Disable; set Disable with extension tubes, or exposure may be wrong. The Raynox tube has no electronics, so check exposure there. Mode 2 waits for the button to return halfway.

### Taking a picture remotely (libgphoto2 source, master, read 2026-12-30) [28]
Nothing here has been sent to his camera.

| Step | Code | Arguments |
|---|---|---|
| Remote mode, event mode | 0x9114, 0x9115 | mode |
| Press shutter, RemoteReleaseOn | 0x9128 | first: 1 half, 2 full, 3 both; second: 0 with autofocus, 1 without |
| Release, RemoteReleaseOff | 0x9129 | 1 half, 2 full, 3 both |
| Older one-shot release | 0x910F | - |
| Bulb start, end | 0x9125, 0x9126 | - |
| Poll events (new file) | 0x9116 | - |
| Destination property, CaptureDestination | 0xD11C | 4 = host; card = the other value the camera lists |
| Tell camera the host has space | 0x911A | 0x0fffffff, 0x1000, 1 |
| Fetch file, acknowledge | 0x9104 or 0x9107, then 0x9117 | object handle |

- For this rig: 0x9128 (3, 1), then 0x9129 (3), destination card first.
- libgphoto2 marks the 80D "do not close session", in line with the failure in DevLog-000.
- Canon's own protocol documents: N/A, not public as far as found.
- Alternative without PTP: the rail controller's shutter cable.

## 7. Software

### Focus stacking
| Tool | Command line on macOS | Turn off scale correction | Price | Source |
|---|---|---|---|---|
| Helicon Focus | Yes. Manual documents `-silent`, `-i` list, `-save`, `-mp`, `-rp`, `-sp`; examples are Windows | `-ma` magnification, `-ra` rotation, `-va` and `-ha` shift are maximum allowed changes. 0 as "off" is implied, not stated: test | Lite $30 per year or $115; Pro $55 or $200; Premium $65 or $240 | V [29][30] |
| Zerene Stacker | Yes, XML batch scripts; macOS launch line in `~/Library/Preferences/ZereneStacker` | Yes, shift, rotation, scale, brightness are separate settings; vendor advises switching off unneeded ones | Personal $89, Prosumer $189, Professional $289. Which edition is needed for batch scripts: N/A | V [31][32][33] |
| focus-stack (P. Aimonen) 1.5 | Yes, macOS build | All or nothing: `--no-transform` or `--no-align`. No scale-only switch | Free, open source | V [34] |
| enfuse with align_image_stack (Hugin) | Yes | align_image_stack corrects field of view only with `-m`; enfuse does not align | Free, open source | V [35]; enfuse from general knowledge, page not opened |

Moving the whole camera on a rail changes perspective slightly between frames, so MP-E stacks need scale correction on. For Mitutoyo tiles, scale correction off keeps all tiles at the same scale.

### Tile stitching
| Tool | Input | Known positions | Source |
|---|---|---|---|
| Fiji Grid/Collection Stitching | image files; scriptable | Yes, positions from file or metadata, used as start or as final (overlap computing can be switched off) | V [36] |
| ASHLAR | vendor formats, or plain TIFFs with a filename pattern | Real stage positions from metadata only. Plain TIFFs: regular grid from overlap fraction, row or column order, snake or raster, and pixel size. Default maximum correction 15 um | V [37] |
| MIST (NIST) | regular grid, sequential or row-column names | Overlap and stage repeatability in pixels as hints; can assemble from a positions file of an earlier run. Command line needs a build from source | V [38] |
| Hugin | any photos, project file | Rough positions in the project file, then `cpfind --prealigned`. Panorama tool, not made for flat grids | V [39] |

First choice for this rig: Fiji with a position file written by the stage script.

## 8. Measure by hand
1. Outer diameter of the MP-E front barrel, with cap off (62 mm assumed). Each mm of radius changes the 5x clearance by 0.8 mm.
2. Column face to optical axis, for the MP-E and for the Raynox tube.
3. Base plate to lens front, with the rail at both ends of travel: MP-E at 2x and 5x, Mitutoyo.
4. Highest and lowest usable clamp position of the rail on the column.
5. Base plate thickness, hole positions, and which holes are threaded.
6. Height of the 4-way slider and its top hole or slot.
7. MP-E collar: foot thread and foot to axis distance.
8. 80D tripod socket to optical axis, only if the body is ever clamped directly.
9. Whether the rail drifts when vertical with power off.
10. MP-E entrance pupil, if needed: rotate about a point until near and far edges stop shifting. Repeat per magnification.

## Sources
1. https://www.wemacro.com/?p=337
2. https://www.wemacro.com/?p=564
3. https://www.photomacrography.net/forum/viewtopic.php?p=215623
4. https://www.wemacro.com/?product=vertical-stand
5. https://www.wemacro.com/?product=wemacro-rail
6. https://www.wemacro.com/wp-content/uploads/2017/06/65with-vtoh.jpg (MP-E 65 on the rail, horizontal)
7. https://www.wemacro.com/wp-content/uploads/2017/06/vertical-manual.jpg and vs420mm.jpg in the same folder
8. https://www.wemacro.com/?product=advanced-vertical-stand-pillarupgrade-kit
9. https://www.wemacro.com/wp-content/uploads/2018/12/IMG_4956_ss.jpg
10. https://www.wemacro.com/?product=fine-x-y-adjustment-platform
11. https://www.wemacro.com/?product=xyr-stage-with-specimen-holder
12. https://closeuphotography.com/raynox
13. https://www.wemacro.com/?product=raynox-dcr-150-tube-lens-pro
14. https://photomacrography.net/forum/viewtopic.php?p=237033
15. https://closeuphotography.com/mitutoyo-10x-m-plan-apo
16. Canon MP-E 65 manual, archive copy: https://archive.org/details/manualsonline-id-e23f1552-629e-4078-b5e2-5107a30ba4dd
17. https://www.waynesthisandthat.com/macro.html
18. https://en.wikipedia.org/wiki/Canon_MP-E_65mm_f/2.8_1%E2%80%935x_Macro
19. https://global.canon/en/c-museum/product/ef353.html
20. https://www.photomacrography.net/forum/viewtopic.php?t=44327
21. https://www.popphoto.com/gear/2008/12/field-test-canon-mp-e-65mm-f28-1-5x-macro/
22. https://www.wemacro.com/?product=dome-softbox
23. http://orionmystery.blogspot.com/2009/07/full-flash-macro-photography-3-things.html
24. https://id.canon/en/support/6200320100
25. Canon 80D manual, 526 pages: https://www.lensrentals.com/product-assets/50f5017f-7e41-48c9-8b09-010a0ac7856c/eos80d-im3-en.pdf
26. https://en.wikipedia.org/wiki/Canon_EF_lens_mount
27. http://www.krebsmicro.com/Canon_EFSC/
28. https://github.com/gphoto/libgphoto2/tree/master/camlibs/ptp2 (ptp.h, config.c, library.c)
29. https://www.heliconsoft.com/focus/help9/english/HeliconFocus.pdf
30. https://www.heliconsoft.com/?p=7748
31. https://www.zerenesystems.com/cms/stacker/docs/batchapi
32. https://zerenesystems.com/cms/stacker/docs/faqlist
33. https://www.zerenesystems.com/cms/stacker/docs/purchasing
34. https://github.com/PetteriAimonen/focus-stack
35. https://wiki.panotools.org/Align_image_stack
36. https://imagej.net/imagej-wiki-static/Grid/Collection_Stitching_Plugin
37. https://github.com/labsyspharm/ashlar
38. https://github.com/usnistgov/MIST/wiki/User-Guide
39. https://wiki.panotools.org/Cpfind

Refused to open: Canon Europe, B&H, DPReview, The Digital Picture. The S values come from search extracts of Canon Europe (flash sizes) and B&H (229 mm).
