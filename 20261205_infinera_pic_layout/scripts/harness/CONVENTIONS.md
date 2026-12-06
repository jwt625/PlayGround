# Conventions (Infinera PIC reproduction)

Python: `../20251129_gdsfactory/.venv/bin/python` (gdsfactory 9.23.0, klayout, gdstk, numpy, PIL). No pip, no new venv.
Run everything from the project root. `PY=../20251129_gdsfactory/.venv/bin/python` below.

## Units and frame
- Image px: full-resolution display-orientation px of the micrograph (19091 x 20000, `config/scale.yaml` `image_px`), x right, y down. Same frame as `references/pic_map_data.js` and `scripts/harness/crop.py`. All measurements are taken and stored in image px.
- GDS um: origin at the image bottom-left corner, x right, y up: `x_um = x_px * s`, `y_um = (20000 - y_px) * s`, `s = um_per_px` from `config/scale.yaml` (no fallback: geom.py raises if it is missing). Convert only through `scripts/harness/geom.py` (`px_to_um`, `pts_px_to_um`, `bbox_px_to_um`, `len_px_to_um`, inverse functions). Never hard-code `s`.
- Rotation: degrees CCW as seen on screen (GDS CCW; the y flip keeps the sense). Port orientation: GDS convention, 0 = east, 90 = north on screen, 270 = south (towards the facet edge).
- Die: `config/scale.yaml` `die_px` = `geom.DIE_BBOX_PX`, px (938, 1772)-(18223, 19051) [measured] (single source; the registry `misc_die_outline` box is approximate, do not use). Optical facet = bottom edge.
- The build needs no micrograph tiles (`references/tiles/` is gitignored): image size and die box come from `config/scale.yaml`. Only render / crop / fitting diagnostics read tiles.

## Layers
- `config/layers.yaml` is the layer map. Generic gdsfactory layers keep their generic number and name (WG 1/0, HEATER 47/0, M1 41/0, M2 45/0, M3 49/0, VIAC/VIA1/VIA2, PADOPEN 46/0, TEXT 66/0, DIE = FLOORPLAN 64/0). Custom: IIIV 80/0, PD_ABS 81/0, ISO_TRENCH 82/0, DUMMY_FILL 83/0, FILL_EXCL 84/0, SSC 86/0, NET_LABEL 90/0.
- In code: `from geom import layer; layer("IIIV") -> (80, 0)`. Generic names may also be used directly with gdsfactory (`layer="WG"`).
- Waveguides: gdsfactory `strip` cross-section by default (0.5 um, radius 10 um) [assumed] unless a measured width/radius is recorded in config.
- Adding a layer: append to `config/layers.yaml` and add a class to `config/render.yaml`; tell the orchestrator (shared files).

## Ports
- gdsfactory names: optical `o1, o2, ...`, electrical `e1, e2, ...` (`port_type="electrical"`), numbered CCW from the west/input side as gdsfactory does for stock cells.
- Per family, document the port map in the cell docstring (e.g. MMI 1x2: o1 input, o2/o3 outputs; heater: e1/e2 contacts; PD: o1 optical in, e1 anode, e2 cathode; pad: e1). Subsystem ports are prefixed by role (`o_in`, `o_out`, `o_mon1`, `e_rf_i1p`, ...) and listed in the subsystem docstring; these names are the seams between agents.

## Names
- Unit cells: `<family>_<variant>` lower snake case (e.g. `mmi1x2_tx`, `hybrid90_rx`, `dbr_heater`), built with `@gf.cell`.
- Subsystem cells: prefix `ss_` (e.g. `ss_tx_iq_mod`). Top cell: `infinera_pic`. The checks treat `infinera_pic` and `ss_*` cells as containers (their direct children are checked against each other); all other cells are atomic devices.
- Instance names reuse the map-registry id where one exists (`tx1_te_mmi1`), so the GDS cross-references the blog map: `ref = c.add_ref(cell, name="tx1_te_mmi1")`.

## Measurements and config
- `config/*.yaml` holds assumptions only, no logic. Values in image px, converted with `um_per_px` in code. Every value carries a tag: `[measured: how/where]`, `[assumed]` (chosen, not seen, e.g. gdsfactory default), or `[estimate: range]`.
- Ownership of config files follows the module: one yaml (or one top-level section) per agent. `config/scale.yaml` and `config/catalog.yaml` are owned by their Wave 1 agents; `layers.yaml` and `render.yaml` by the harness.

## File ownership
- One agent per module: `scripts/pic/cells/<family>.py`, `scripts/pic/subsystems/<name>.py`, `scripts/pic/chip.py`. Do not edit another agent's module; request changes through the orchestrator.
- `scripts/harness/` is shared and frozen after Wave 1 (bug fixes via the orchestrator).
- Scratch output: `.scratch/<agent-name>/` (gitignored). Only canonical outputs in `outputs/` (`outputs/layout.gds`, region figures). Remove your own temporary files when done.

## How to compare
```python
import sys; sys.path.insert(0, "scripts/harness")
import gdsfactory as gf
from gdsfactory.generic_tech import get_generic_pdk; get_generic_pdk().activate()
from geom import registry_bbox_px, registry_center_px
from render import compare, compare_cell, render
# one cell at a measured anchor (px), reference = port o1 / 'center' / None (origin)
compare_cell(gf.components.mmi1x2(), (3300, 4025), rotation=90, ref="center",
             bbox_px=registry_bbox_px("tx1_te_mmi1"), scale=2.0, out=".scratch/me/mmi.png")
# any component or GDS over any window and scale
compare("outputs/layout.gds", (942, 1763, 18222, 19040), 1 / 8, ".scratch/me/die.png")
```
- Panels: micrograph | layout | overlay (alpha blend + cyan outlines of WG cores, devices and metals).
- `grow=True` (default) renders waveguides with micrograph-like trench bands (render-only growth, `config/render.yaml`); `grow=False` shows true geometry. Judge alignment on the outlines.
- CLI: `$PY scripts/harness/render.py outputs/layout.gds --id tx1_te_mmi1 --pad 50 --scale 2 --compare --out .scratch/me/x.png` (or `--bbox x0 y0 x1 y1`, `--die`).
- (2026-12-05) Full-die figure `outputs/compare/die_compare_1_8.png`: generated by `$PY scripts/build_pic.py --compare` (canonical build) or `$PY scripts/harness/render.py outputs/layout.gds --die-compare --out outputs/compare/die_compare_1_8.png` (fixed window `render.DIE_FIGURE_BBOX_PX`, 1:8, plain-word header). Regenerate it after layout changes; never edit it by hand.
- Shareable region figure (true geometry rendered at the target zoom, never an upscaled native render): `$PY scripts/harness/roi_figure.py --id rxsig_te1_bpd_o --pad 100 --scale 2 --out outputs/roi_rx_pd.png`.
- Crop the micrograph only through `crop.py` or `render.micrograph` (tile based). Never load the full JPEG.

## Build and checks
- `$PY scripts/build_pic.py [--ports] [--check] [--compare] [--out PATH]` builds `infinera_pic` from `scripts/pic/chip.py:build_chip()` and writes `outputs/layout.gds` with gdsfactory metadata (ports and cell info survive). Every module must build: a failure raises (no placeholder top, no empty slot, no placeholder modulator). The canonical build (default `--out`) also writes `outputs/chip_ports.yaml` (generated port table; rewritten only when its content changes); `--out` elsewhere is a scratch build and leaves it alone. `--check` exits with the checker's code. `--compare` writes the full-die figure (canonical build: `outputs/compare/die_compare_1_8.png`; scratch build: `<out stem>_die_compare_1_8.png` next to the GDS).
- `$PY scripts/harness/checks.py outputs/layout.gds [--only wg,optical,metal,ports,bends]`; settings and allowlists in `config/checks.yaml`. Exit code 1 on any issue (WG overlap, optical port without WG / broken route WG, metal short (labelled, unlabelled, across device) / split / OPEN / FLOATING / SPACING / HEATER contact / unplaced label, unmated optical port not allowlisted, electrical port without metal, bend below the project minimum without an exception); warnings do not fail. Every exception / allowlist entry reports its use count in the info output; an entry used 0 times gives a WARNING (stale or over-specific).
  - wg: WG polygon overlap between sibling instances in containers (run after every topology change);
  - (2026-12-05) optical: every optical port of a container child has WG just inside its face (mated ports are probed from both sides); a passive two-port child (no electrical ports: straight, bend, route) carries both ports on one connected WG polygon.
  - metal: islands = connected conductors (`config/layers.yaml` `connectivity`: M3, M2, M1; VIA1, VIA2; HEATER is a resistor, not a conductor: the two ends of a heater are two nets and need two different label names).
    - Explicit names: `checks.net_label(component, "net_name", (x_um, y_um))` on its metal. Names are qualified by the instance path of the cell holding the label, relative to the checked top: `tx1/mod_te/te_rf_s1` (instance name where set, else `<cell>#<k>` = k-th unnamed instance of that cell in its parent; labels placed in the top keep the bare name). A cell reused N times gives N distinct nets. `--flat-names` restores bare names.
    - (2026-12-05) Stacked metal: a label binds to the topmost conductor under it. To name a buried trace (M2 under an M3 field) use `net_label(c, "name", xy, layer_name="M2")`, which writes the text `name@M2`; the checker binds it to M2 only (and reports it as unplaced if no M2 is there).
    - (2026-12-05) Auto names: every electrical port (`port_type` electrical / pad on M1/M2/M3) of every instance at any depth is a terminal `<instance path>.<port>` (e.g. `tx1/mod_te/amp_I1.e1`). A port re-exported unchanged by a parent (same position) is an alias of the deepest one; the terminal's owner is the shallowest alias (the level that promised the connection). Two terminals of unrelated instances at one position with opposite orientations are mated (implied join). Auto names may be used in `net_joins`.
    - Declared net joins: a top-level `net_joins:` list in any `config/*.yaml`, entries `[name_a, name_b, reason]` (explicit or auto names exactly as printed). Joined and mated names form one net group.
    - SHORT = one island carries names of 2+ groups that each hold an explicit label. split = one group on 2+ islands (declared join not drawn, mated ports whose metal does not connect). OPEN terminal = the terminal's island holds only metal of its owner and no bond opening (PADOPEN over the island's M3): e.g. a device M2 tab ending under a pad's M3 without VIA2. Unplaced = label not on (its) conductor. Join names matching nothing are warnings (expected when checking a subsystem alone). `--no-joins` ignores declared joins.
    - (2026-12-05) SHORT (unlabelled nets): labels and terminals are net seeds. Two seeds on one island are one net if they share a group (join, mate), belong to one device instance, or are connected inside a cell (the checked top included) that holds them in different children, at least one of them a device / wiring cell or the cell's own metal (the lowest common ancestor drew the connection; a subsystem checked alone gives the same result as inside the chip). A label belongs to the deepest cell whose metal is under it; a terminal whose port window is touched by another instance's metal (`attached`) is joined to that landing metal. Anything else is a short: a strap in the top across two pads of one subsystem, or a connection between two subsystems (container children only) with no join / mate / label / port landing. So cross-module connections are declared (net_joins), mated, or land on a port. Limit: a short drawn inside one cell between two of its own unlabelled children counts as intended by that cell.
    - (2026-12-05) FLOATING = a terminal island (merged through device_joins) that reaches no bond opening (PADOPEN on its top metal), no export, no label whose net continues (the label's group holds another name or lies on another island, which is then a split), and terminals of fewer than 2 devices (a device = a cell with 2+ separate conductors among its ports; pads, via stacks and leads are wiring). Catches a lead whose pad via is missing and dead-end ground fields. OPEN and `electrical_open_allow` terminals are not reported again.
    - (2026-12-05) SPACING = two different islands on one conductor layer closer than `metal.min_spacing_um` (1.0 um [assumed]; islands merged by device_joins count as one; M2 under M3 is not a spacing case).
    - (2026-12-05) HEATER contact = a HEATER polygon overlapping M2 without VIA1 to M2 at 2+ places (both ends); HEATER is not a conductor, so a missing heater contact splits nothing.
    - (2026-12-05) Exceptions carry both filters where the config schema allows (`cell` and `path` for bends, device_joins, device_same_net); keep regexes as narrow as the reason.
  - ports: optical / edge_coupler ports of container children must mate (position within tol, opposite orientation) or be exported; allowlist `ports.optical_open_allow`. Electrical terminals are classified geometrically: attached (another instance's or a parent's metal touches the port), island (another port of the same pad / via stack is used), wirebond (bond opening, nothing else attaches), exported (by the checked top), open (reported by metal), no_metal (issue: no conductor of the port's layer at the port).
  - bends: project minimum radius = `config/cells_passives.yaml` `xsection.radius_px` (381 px = 110.5 um [measured]) via `checks.yaml` `bends.min_radius_from` (`--min-radius` overrides). Radius from cell info (`radius` / `min_bend_radius`) where present, else estimated from the cell's own WG polygons (minimum curvature radius). Exceptions (device-internal arcs, non-guiding terminations) are listed in `checks.yaml` `bends.exceptions`, each with a reason and a floor radius.
- `$PY scripts/harness/checks.py --selftest` validates the checkers on known-bad and known-good layouts (43 cases, 2026-12-05: stacked labels, an unlabelled H1-class open, device_joins, device_same_net, electrical / optical allowlists, floating nets, unlabelled shorts (top strap, strap inside the parent, the parent checked alone, declared join, across subsystems), spacing, heater contacts, WG continuity, no-info tight bend, bend exception filters, CLI exit codes). It writes only to a temporary directory.
