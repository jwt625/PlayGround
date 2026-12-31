# DevLog-016: own controller board, checks before the order

2026-12-31. Wentao: "go ahead with the remaining tasks that can be done now. Delegate to subagents and take notes as you progress." Follows DevLog-013 section 7. Nothing is ordered or uploaded.
Backup before any change: `outputs/backup/before_board_review_20261231.zip`.

## TODO
- [x] A. Second reading of circuit and layout by a fresh reviewer
- [x] B. Firmware built for the RP2040
- [ ] C. (partly) Part turns, stock, prices, open vias in the pads, duty
- [x] D. 1:1 print sheet
- [x] E. Calculations: heat, 24 V switch-on, sense line, USB pair
- [x] Fixes merged, KiCad checks and production files run again
- [x] DevLog-010 and 013 brought up to date

Needs hardware or Wentao, not in this round: motor plug order on an SKR Pico, the print laid under real parts, JLCPCB's own preview and quote (upload), bench test.

## Progress
- 2026-12-31 09:40: started A to E.
- 2026-12-31: D done. `electronics/print_sheet.py`, `electronics/out/board_1to1.pdf` (ignored by git). Scale measured from pixels: outline 85.01 x 56.01, holes within 0.01. Not printed on paper yet.
  - **Finding:** the 5 V converter can overlap C2 and C3 by 0.20 and 0.15 with all parts at their largest (0.4 free at nominal). Proposed: U1 +0.6 in y, D6 +0.4 in y; gives 0.40 at the largest bodies. Collected for the one fixing pass.
  - No washers under the two screws beside the motor plugs (0.1 to 0.2 room for a 6.0 washer; head and washer sizes not looked up).
- 2026-12-31: C stopped partway. easyeda.com answered 403 "Request blocked." at 09:40:05; not retried. A follow-up fetch from a GitHub copy and jlcsearch was refused by the permission check; not worked around. 13 of 35 parts have today's footprint, stock and price.
  - Part turns: 13 placements probably need a correction: flash, 4 electrolytics, 4 motor drivers, 3 protection arrays, 3.3 V regulator. None proven for the exact part (public tables, partly disagreeing). **Production placement file left unchanged**; the preview decides.
  - Turn unclear: USB socket, crystal, ten XH plugs, two buttons. 24 V terminal: keep 90, look at the wire side in the preview.
  - The 13 checked footprints agree in pin count and pitch. The 13 are in stock.
  - Open vias in die pads: JLCPCB recommends filled and capped for thermal pads, charged on 4 layers, default from 6 layers. Price only in the quote. https://jlcpcb.com/blog/five-via-finishes
  - Duty from 2026-12-31: 37.50 % on board and assembly, 77.90 % on the stencil, prepaid. https://jlcpcb.com/help/article/us-tariff-policy-faq
  - Missing in the DevLog-010 cost table: X-ray of QFN parts, 1.64 USD each, up to 16.40 for two boards. Shipping: no price found.
- 2026-12-31: A done: 1 must fix, 1 should fix, 3 optional. KiCad check, 469 connections, chip pins, 24 V path and production files confirmed independently.
  - **Must fix: motor plug pin order.** Ours: coils on pins 1+4 and 2+3. SKR Pico: A2 A1 B1 B2, coils on 1+2 and 3+4. The printed "2B 1B 1A 2A" means B2 B1 A1 A2; DevLog-009 read the digit as the coil. Confirmed by the orchestrator in `pin_table.csv` and https://github.com/bigtreetech/SKR-Pico/issues/6. A cable made for one board would not run a motor on the other. Still measure the pairs on a real SKR Pico.
  - Should fix: ground of the driver's 5 V capacitor merges with the ground area, against TMC2209 data sheet page 81 and against DevLog-013 section 3.
  - Optional: real layer stack in the board file, stray 0.2 mm track stubs, part numbers printed on the board.
- 2026-12-31: fixing pass started: plug order, capacitor ground, converter and diode moved, the three optional points.
- 2026-12-31: B done, first real build for the RP2040. Arm GNU toolchain 14.2.Rel1 in `~/toolchains`, pico-sdk 2.1.1 in `~/pico-sdk`, 1.03 GB, no sudo. Orchestrator rebuilt it in a clean folder: byte-identical. 112 tests pass (DevLog-011 says 85: out of date).
  ```
  export PICO_SDK_PATH=~/pico-sdk
  export PICO_TOOLCHAIN_PATH=~/toolchains/arm-gnu-toolchain-14.2.rel1-darwin-arm64-arm-none-eabi/bin
  cmake -S firmware -B firmware/build -DPICO_BOARD=pico && cmake --build firmware/build -j4
  ```
  - One change: all code runs from RAM (`firmware/CMakeLists.txt`). Step interrupt then at most about 1700 of 3125 cycles (estimate from the disassembly), 1105 highest in an emulator. From flash with a cold cache it could have missed ticks.
  - Emulator, simulated drivers: start with motors off, USB, driver setup, 4000 steps on four axes, silence stop, refusal of a wrong board name. Not shown: watchdog restart, real flash start, real drivers. Never run on a board.
  - Open: SKR Pico enable level at start is 2.36 to 2.64 V against 2.31 V needed (calculated): load firmware with 24 V off, measure in bench part 2. On the SKR Pico 24 V loss switches the motors off after 41 to 49 ms, not 11 (`motors.c:133`); harmless, the motors have no supply then. RP2040 B0/B1 chips may not connect on a busy USB hub: plug in directly.
- 2026-12-31: E done, calculated, not measured.
  - **Must fix: 24 V sense.** The reverse polarity diode D4 leaks from a 9.1 kohm node: false "24 V missing" from about 70 to 75 C with a typical part, 56 to 66 C expected in the box. R1 100k to 10k, R2 10k to 1k, C1 100 nF to 1 uF: same ratio, filter and footprints. Sent to the fixing pass.
  - Heat, motors as set: hottest driver 76 C in the box at 25 C room, 120 C in the worst corner at 35 C; limit 125.
  - All four motors at full rating: not in the closed box (117 to 179 C), and the 2 A fuse may trip (it holds 1.32 A at 60 C; 1.6 A needed). The firmware allows almost that current (0.64, 0.39 A).
  - Switch-on peak 24.7 to 27.1 V, braking up to 28.1 V; limit 33 V. Inrush 41 to 184 A for microseconds: above the 40 A in the fuse's sheet, no damage expected but not covered; hand switch inrush rating not looked up.
  - USB pair 86.6 ohm, uncritical at 12 Mbit/s.
- 2026-12-31: Wentao committed and pushed the project at 09:07 (cc7e5cb7), before these changes: that is the state with the old plug order.
- 2026-12-31: fixing pass done and checked by the orchestrator: KiCad 0 errors, 0 unconnected, 54 known silkscreen warnings; netlist 469 of 469; plug and hole positions unchanged; production files (10:02) equal a fresh export from the board. All motor tracks now on top, capacitor grounds separate at all four drivers, 22 part numbers printed.
  - `electronics/out/parts_list.csv` still lists the old divider values (prices of 2026-12-30); `bom_jlcpcb.csv` and `out/fab/` are right.
  - DevLog-009, 010, 011 and 013 corrected.
- 2026-12-31: Wentao: "lower the current limits and render the populated board". Limits in `firmware/board.h` now 450 mA RMS, turn 250 (before 640, 390); the rig uses 448 and 243. Firmware rebuilt. More current now needs a new build on purpose. Render with an agent.
- 2026-12-31: limits tested, 112 pass (test helper now asks 245 mA of the turn motor; new test at 250 and 251).
- 2026-12-31: populated board rendered. `uv run electronics/render_3d.py`; 20 KiCad models in `references/vendor/kicad_3dmodels` (not in git), 6 models built from makers' sizes (converter, 24 V terminal, USB, TMC2209, buttons, fuse; sizes of the buttons and the 48 V fuse are not from an exact drawing).
  - No bodies intersect. Highest 10.4 (converter), lowest 2.5 below the board (its pins). The printed box still fits, checked against its STEP file, without cable plugs and wires.
  - Labels easy to misread: "F1" stands beside D1, "D4" near the 3V3 light. Not changed.
  - The pictures are ignored by git (`*.png` in the repository's .gitignore): `git add -f`.
- 2026-12-31: board fixes committed and pushed (d781c4a3). Then the assembly page got a "Controller board" view (`#controller-board`): renders, bare board, copper layers with zoom, part marks, block diagram, facts, points before ordering. Source `web/src/board.js`, pictures by `scripts/board_images.py` into `web/board/`. After a board change: `layout.py`, `render_3d.py`, `board_images.py`, `web/build.mjs`; the facts in `board.js` are typed by hand.
  - `out/fab/wemacro_controller_gerbers.zip` is ignored by git (`*.zip`): upload the local file.

## Open, needs hardware or Wentao
1. Coil pairs on a real SKR Pico, with a meter, before making motor cables.
2. Print `electronics/out/board_1to1.pdf` at 100 % and lay the real parts on it.
3. JLCPCB upload: turn of the parts in the preview, quote, price for filled vias.
