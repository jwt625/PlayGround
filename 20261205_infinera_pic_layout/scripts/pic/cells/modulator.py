"""W2-B modulator and thermal unit cells (owner: W2-B). Parameters: config/cells_modulator.yaml (image px, tagged).

Cells (local frame: waveguides along +x, gdsfactory convention; vertical arms are placed with rotation 90, which
maps local +x to screen north and local +y to screen west):
  tw_mzm_4lane          fast traveling-wave section, 4 doped lanes (pn cross-section on the shared core) with a
      segmented T-electrode per lane (contacts every segment pitch, stubs to an M1 rail north of the lane), the
      dark field drawn as SLAB90, and thin M2 feeds from the pad row down to the driven lane end.
      Ports: o1..o4 west lane ends (lane 4, 3, 2, 1 = south to north), o5..o8 east lane ends (lane 1..4);
      e_s1..e_s4 feed tops (M2, facing north, meet the RF S pads); e_t1..e_t4 far rail ends (M1, termination side).
  amp_tuner             short doped (PIN-style) attenuator section: core + SLAB90 field + N strip (orange line) on
      one side and P strip under an M2 contact rail on the other, an M2 tab to the adjacent pad and an M2 stub
      to the opposite side. Ports: o1 (south), o2 (north), e1 pad tab (local -y = screen east), e2 opposite stub.
  heater_contact_array  thermal tuner, straight_heater_metal_undercut style: HEATER strip on the core between
      HEATER/M2 via stacks at both ends (where the leads land), two columns of square thermal-isolation openings
      and tall end openings (IQ and DBR variants) on DEEP_ETCH. Variants iq_phase / dbr / laser_phase (row count,
      pitch, end openings, lead sides); per-instance n_rows in config. Ports: o1, o2, e1 (o1 end), e2 (o2 end).
      The DBR grating is not drawn.

CLI (run from scripts/):  python -m pic.cells.modulator [--compare] [--no-gallery]
  writes outputs/cells/modulator.gds and outputs/cells/modulator_gallery.png; --compare also writes
  micrograph | layout | overlay checks for every reference and check placement to .scratch/W2-B/.
"""

from __future__ import annotations

import argparse
import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import yaml

from pic.cells.xsections import trench_wg

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, ROOT, layer, len_px_to_um  # noqa: E402

SIDE_ORIENT = {"+y": 90, "-y": 270}


@cache
def cfg() -> dict:
    """config/cells_modulator.yaml as a dict (cached)."""
    return yaml.safe_load((CONFIG / "cells_modulator.yaml").read_text())


def _u(px: float) -> float:
    """image px -> um (rounded to 1 nm)."""
    return round(len_px_to_um(px), 3)


def _rect(c: gf.Component, lay: str, x0: float, x1: float, y0: float, y1: float) -> None:
    """Axis-aligned rectangle in um on layer name `lay`."""
    c.add_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], layer=layer(lay))


def _square(c: gf.Component, lay: str, x: float, y: float, w: float, h: float | None = None) -> None:
    h = w if h is None else h
    _rect(c, lay, x - w / 2, x + w / 2, y - h / 2, y + h / 2)


def _eport(c: gf.Component, name: str, x: float, y: float, orientation: float, width: float, lay: str) -> None:
    c.add_port(name=name, center=(x, y), width=width, orientation=orientation, layer=layer(lay),
               port_type="electrical")


def _doped_xs(doped: list[tuple[str, float, float]], slab: tuple[float, float] | None) -> gf.CrossSection:
    """Shared bare core (pic.cells.xsections.trench_wg without trench) plus pn-style sections, all in um:
    doped = [(layer, width, y)], slab = (y_low, y_high) of the SLAB90 field, y = local +y of a straight along +x.
    gdsfactory 9.23 extrudes a positive Section offset to -y for a +x path, hence the sign flip below."""
    secs = [gf.Section(width=w, offset=-o, layer=layer(lay), name=f"{lay.lower()}_{i}") for i, (lay, w, o)
            in enumerate(doped)]
    if slab is not None:
        lo, hi = slab
        secs.append(gf.Section(width=hi - lo, offset=-(hi + lo) / 2, layer=layer("SLAB90"), name="slab"))
    return trench_wg(trench=False).append_sections(secs)


# --- tw_mzm_4lane --------------------------------------------------------------------------------------------
@gf.cell
def tw_mzm_4lane(lane_pitch_px: float | None = None, lane_x_px: tuple[tuple[float, float], ...] | None = None,
                 segment_pitch_px: float | None = None, with_feeds: bool = True) -> gf.Component:
    """4-lane traveling-wave section. Local frame: lanes along +x, lane 1 (screen north) at y = 0, lane n at
    y = -(n-1) * pitch; origin x = west end of lane 3. lane_x_px: per-lane (x_start, x_end) relative to the origin.
    Ports: o1..o4 west ends of lanes 4..1, o5..o8 east ends of lanes 1..4 (optical, shared core width);
    e_s1..e_s4 feed tops on M2 facing +y; e_t1..e_t4 far ends of the M1 rails (termination side)."""
    q = cfg()["tw_mzm_4lane"]
    pitch = _u(lane_pitch_px if lane_pitch_px is not None else q["lane_pitch_px"])
    lanes = [(_u(a), _u(b)) for a, b in (lane_x_px or q["lane_x_px"])]
    n = len(lanes)
    seg = _u(segment_pitch_px if segment_pitch_px is not None else q["segment_pitch_px"])
    phases = [_u(v) for v in q["segment_phase_px"]]
    dw = _u(q["doped_width_px"])
    core_off = _u(q["core_offset_px"])
    out_n, out_s = (_u(v) for v in q["slab_outer_px"])
    stub_l, stub_w = _u(q["stub_length_px"]), float(q["stub_width_um"])
    rail_w, cw, via = float(q["rail_width_um"]), float(q["contact_um"]), float(q["via_um"])

    c = gf.Component()
    west, east = [], []
    for i, (x0, x1) in enumerate(lanes):
        y = -i * pitch
        north = out_n if i == 0 else pitch / 2
        south = out_s if i == n - 1 else pitch / 2
        xs = _doped_xs([("N", dw / 2, core_off + dw / 4), ("P", dw / 2, core_off - dw / 4)], (-south, north))
        s = c << gf.components.straight(length=round(x1 - x0, 3), cross_section=xs)
        s.dmove((x0, y - core_off))
        west.append(s.ports["o1"])
        east.append(s.ports["o2"])
        # segmented T-electrode: contact on the lane, stub north to the M1 rail
        yr = y + stub_l
        _rect(c, "M1", x0, x1, yr - rail_w / 2, yr + rail_w / 2)
        x = phases[i] + seg * max(0, -(-(x0 - phases[i]) // seg))
        while x <= x1 - cw:
            _square(c, "VIAC", x, y, cw)
            _rect(c, "M1", x - stub_w / 2, x + stub_w / 2, y - cw / 2, yr)
            x += seg
    for k, p in enumerate(reversed(west)):
        c.add_port(name=f"o{k + 1}", port=p)
    for k, p in enumerate(east):
        c.add_port(name=f"o{n + k + 1}", port=p)

    if with_feeds:
        f = q["feed"]
        fw, ytop = _u(f["width_px"]), -_u(f["top_y_px"])
        for d in f["lanes"]:
            i = int(d["lane"]) - 1
            y = -i * pitch
            x0, x1 = lanes[i]
            xf = _u(d["x_px"])
            xe = x1 if d["end"] == "east" else x0
            xt = x0 if d["end"] == "east" else x1
            _rect(c, "M2", xf - fw / 2, xf + fw / 2, y - fw / 2, ytop)
            if abs(xf - xe) > fw / 2:
                _rect(c, "M2", min(xf, xe), max(xf, xe), y - fw / 2, y + fw / 2)
            # feed -> rail: M1 stub at the driven lane end and a VIA1 under the M2 feed
            _rect(c, "M1", xe - stub_w / 2, xe + stub_w / 2, y - via / 2, y + stub_l)
            _square(c, "M1", xe, y, via)
            _square(c, "VIA1", xe, y, via * 0.6)
            _eport(c, f"e_s{i + 1}", xf, ytop, 90, fw, "M2")
            _eport(c, f"e_t{i + 1}", xt, y + stub_l, 180 if d["end"] == "east" else 0, rail_w, "M1")
    c.info["lane_pitch_um"] = pitch
    c.info["segment_pitch_um"] = seg
    return c


# --- amp_tuner -----------------------------------------------------------------------------------------------
@gf.cell
def amp_tuner(length_px: float | None = None, tab_x_px: float | None = None, tab_west: bool | None = None
              ) -> gf.Component:
    """Doped attenuator section. Local frame: core along +x from x = 0 (o1, south at rotation 90) to the length
    (o2); local +y = screen west at rotation 90. The M2 contact rail runs on the core axis. e1: pad tab end (local
    -y, screen east for unmirrored TE blocks); e2: second terminal: with tab_west (None = config default) the end of
    the bar on the opposite side (local +y, facing +y), without it the south end of the rail (facing -x, where the
    rail continues to its bus in the metal routing)."""
    q = cfg()["amp_tuner"]
    L = _u(length_px if length_px is not None else q["length_px"])
    xt = _u(tab_x_px if tab_x_px is not None else q["tab_x_px"])
    west = bool(q["tab_west"] if tab_west is None else tab_west)
    s0, s1 = (_u(v) for v in q["slab_y_px"])
    dof, dw = _u(q["doped_offset_px"]), _u(q["doped_width_px"])
    rof, rw = _u(q["rail_offset_px"]), _u(q["rail_width_px"])
    tw = _u(q["tab_width_px"])

    c = gf.Component()
    xs = _doped_xs([("N", dw, dof), ("P", dw, rof)], (s0, s1))
    s = c << gf.components.straight(length=L, cross_section=xs)
    c.add_ports(s.ports)
    r0, r1 = (_u(v) for v in q["rail_x_px"])
    r1 = min(r1, L)
    x_rail0 = min(r0, xt - tw / 2)
    _rect(c, "M2", x_rail0, r1, rof - rw / 2, rof + rw / 2)
    e0, e1 = (_u(v) for v in q["tab_east_px"])
    w0, w1 = (_u(v) for v in q["tab_west_px"])
    _rect(c, "M2", xt - tw / 2, xt + tw / 2, e1, e0)
    if west:
        _rect(c, "M2", xt - tw / 2, xt + tw / 2, w0, w1)
    _square(c, "VIAC", xt, dof, min(dw, tw) * 0.5)
    _square(c, "VIAC", xt, rof, min(rw, tw) * 0.5)
    _eport(c, "e1", xt, e1, 270, tw, "M2")
    if west:
        _eport(c, "e2", xt, w1, 90, tw, "M2")
    else:
        _eport(c, "e2", x_rail0, rof, 180, rw, "M2")
    c.info["length_um"] = L
    c.info["tab_west"] = west
    return c


# --- heater_contact_array ------------------------------------------------------------------------------------
@gf.cell
def heater_contact_array(variant: str = "iq_phase", n_rows: int | None = None, pitch_px: float | None = None,
                         e1_side: str | None = None, e2_side: str | None = None) -> gf.Component:
    """Thermal tuner (variants iq_phase / dbr / laser_phase), straight_heater_metal_undercut style: HEATER strip on
    the core between HEATER/M2 via stacks at both ends, two columns of square thermal-isolation openings (DEEP_ETCH)
    and tall end openings (IQ, DBR). Local frame: core along +x, origin at the centre of the opening pattern; o1 at
    -x (south at rotation 90), o2 at +x. e1 / e2: M2 ports of the via stacks at the o1 / o2 ends, facing local +y or
    -y (e*_side). n_rows sets the length (rows x pitch + end openings + via offset). The DBR grating is not drawn."""
    q = cfg()["heater_contact_array"]
    v = q["variants"][variant]
    n = int(n_rows if n_rows is not None else v["n_rows"])
    p = _u(pitch_px if pitch_px is not None else v["pitch_px"])
    co, op = _u(q["column_offset_px"]), _u(q["opening_px"])
    hw, vs = _u(q["heater_width_px"]), _u(q["via_px"])
    span = (n - 1) * p
    xv = span / 2 + _u(v["via_offset_px"])

    c = gf.Component()
    s = c << gf.components.straight(length=round(2 * xv, 3), cross_section=trench_wg(trench=False))
    s.dmove((-xv, 0))
    c.add_ports(s.ports)
    _rect(c, "HEATER", -xv, xv, -hw / 2, hw / 2)
    for k in range(n):
        x = -span / 2 + k * p
        for y in (-co, co):
            _square(c, "DEEP_ETCH", x, y, op)
    if v.get("end_window_height_px"):
        ring = 2 * _u(q["end_window_ring_px"])
        eh = _u(v["end_window_height_px"]) + ring
        ew = _u(q["end_window_width_px"]) + ring
        eo = _u(v["end_window_offset_px"])
        for x in (-span / 2 - eo, span / 2 + eo):
            for y in (-co, co):
                _square(c, "DEEP_ETCH", x, y, eh, ew)
    vstack = gf.components.via_stack_heater_m2(size=(vs, vs))
    sides = (e1_side or v["e1_side"], e2_side or v["e2_side"])
    for name, x, side in (("e1", -xv, sides[0]), ("e2", xv, sides[1])):
        r = c << vstack
        r.dmove((x, 0))
        port = next(pp for pp in r.ports if round(pp.orientation) == SIDE_ORIENT[side])
        c.add_port(name=name, port=port)
    c.info["length_um"] = round(2 * xv, 3)
    c.info["variant"] = variant
    return c


# --- build, verify, gallery ----------------------------------------------------------------------------------
def placements() -> list[dict]:
    """Reference and check placements: dict(label, role, id, cell, anchor_px, rotation, mirror, bbox_px, scale)."""
    q = cfg()
    out = []
    tw = q["tw_mzm_4lane"]["placements"]
    for role, pl in tw.items():
        out.append(dict(label="tw_mzm_4lane", role=role, cell=tw_mzm_4lane(), scale=0.9, pad=(60, 160, 60, 60), **pl))
    out.append(dict(label="tw_mzm_4lane zoom", role="reference", cell=tw_mzm_4lane(), scale=3.0,
                    window_px=(6680, 2255, 6920, 2530), **tw["reference"]))
    am = q["amp_tuner"]["placements"]
    for role, pl in am.items():
        out.append(dict(label="amp_tuner", role=role, cell=amp_tuner(), scale=1.4, pad=(80, 40, 80, 40), **pl))
    hc = q["heater_contact_array"]["placements"]
    scales = {"iq_phase": 0.55, "dbr": 0.3, "laser_phase": 0.8}
    for var, d in hc.items():
        for role, pl in d.items():
            pl = dict(pl)
            cell = heater_contact_array(var, n_rows=pl.pop("n_rows", None))
            out.append(dict(label=f"heater_contact_array {var}", role=role, cell=cell,
                            scale=scales[var], pad=(160, 60, 160, 60), **pl))
    ref_ph = hc["iq_phase"]["reference"]
    out.append(dict(label="heater_contact_array iq_phase end zoom", role="reference",
                    cell=heater_contact_array("iq_phase"), scale=2.0, window_px=(6050, 5850, 6275, 6140), **ref_ph))
    ref_dbr = hc["dbr"]["reference"]
    out.append(dict(label="heater_contact_array dbr end zoom", role="reference", cell=heater_contact_array("dbr"),
                    scale=1.5, window_px=(7790, 5760, 8045, 6140), **ref_dbr))
    return out


def _placed(pl: dict):
    from render import place

    return place(pl["cell"], tuple(pl["anchor_px"]), rotation=pl["rotation"], mirror=pl["mirror"])


def _bbox_px(comp, pad) -> tuple[float, float, float, float]:
    from geom import um_to_px

    b = comp.dbbox()
    x0, y0 = um_to_px(b.left, b.top)
    x1, y1 = um_to_px(b.right, b.bottom)
    px0, py0, px1, py1 = pad
    return (round(x0 - px0), round(y0 - py0), round(x1 + px1), round(y1 + py1))


def _window(pl: dict, comp) -> tuple[float, float, float, float]:
    return pl["window_px"] if "window_px" in pl else _bbox_px(comp, pl["pad"])


def compare_all(out_dir: Path) -> None:
    from render import compare, ports_px

    out_dir.mkdir(parents=True, exist_ok=True)
    for pl in placements():
        comp = _placed(pl)
        name = f"{pl['label'].replace(' ', '_')}__{pl['role']}_{pl['id']}.png"
        print(pl["label"], pl["role"], pl["id"], {k: v[:2] for k, v in ports_px(comp).items() if k.startswith("e")})
        compare(comp, _window(pl, comp), pl["scale"] * 1.5, out_dir / name, grow=False)


PLAIN_TITLES = {  # figure headers in plain words (cell / variant names stay in code)
    "tw_mzm_4lane": "traveling-wave modulator section",
    "tw_mzm_4lane zoom": "traveling-wave section, lane ends",
    "amp_tuner": "amplitude tuner",
    "heater_contact_array iq_phase": "IQ phase heater",
    "heater_contact_array dbr": "DBR mirror heater",
    "heater_contact_array laser_phase": "laser phase heater",
    "heater_contact_array iq_phase end zoom": "IQ phase heater, end",
    "heater_contact_array dbr end zoom": "DBR mirror heater, end",
}
PLAIN_PLACES = {
    "tx2_te_tw": "TX2 TE modulator",
    "tx2_te_amp_i1": "TX2 TE arm I1",
    "tx2_te_ph_i1": "TX2 TE arm I1",
    "tx2_dbr_top": "TX2 laser north mirror",
    "rxlo_l1_phase": "LO1 laser",
}


def gallery(out_png: Path) -> Path:
    """One PNG: per reference placement a micrograph | layout pair (true geometry, no render-only growth)."""
    from PIL import Image
    from render import micrograph, panels, render

    rows = []
    for pl in placements():
        if pl["role"] != "reference":
            continue
        comp = _placed(pl)
        box = _window(pl, comp)
        s = pl["scale"]
        lay = render(comp, box, s, grow=False)
        mic = micrograph(box, s)
        title = PLAIN_TITLES[pl["label"]]
        rows.append(panels([mic, lay], [f"Micrograph, {PLAIN_PLACES[pl['id']]}", f"gdsfactory layout, {title}"]))
    max_h = 2100
    cols, col, h = [], [], 0
    for r in rows:
        if col and h + r.height > max_h:
            cols.append(col)
            col, h = [], 0
        col.append(r)
        h += r.height
    cols.append(col)
    gap = 12
    W = sum(max(r.width for r in c) for c in cols) + gap * (len(cols) + 1)
    H = max(sum(r.height for r in c) + gap * (len(c) + 1) for c in cols)
    fig = Image.new("RGB", (W, H), (24, 26, 30))
    x = gap
    for c in cols:
        y = gap
        for r in c:
            fig.paste(r, (x, y))
            y += r.height + gap
        x += max(r.width for r in c) + gap
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out_png)
    print(f"gallery -> {out_png} ({fig.width}x{fig.height})")
    return out_png


def build_all() -> gf.Component:
    """All cells and variants side by side in one top cell `modulator_cells`."""
    top = gf.Component("modulator_cells")
    cells = [tw_mzm_4lane(), amp_tuner(), heater_contact_array("iq_phase"), heater_contact_array("dbr"),
             heater_contact_array("laser_phase")]
    y = 0.0
    for cell in cells:
        r = top << cell
        b = r.dbbox()
        r.dmove((-b.left, y - b.top))
        y -= b.height() + 50
    return top


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true", help="write overlay checks to .scratch/W2-B/")
    ap.add_argument("--no-gallery", action="store_true")
    a = ap.parse_args()
    out = ROOT / "outputs" / "cells"
    out.mkdir(parents=True, exist_ok=True)
    top = build_all()
    top.write_gds(out / "modulator.gds", with_metadata=True)
    print(f"gds -> {out / 'modulator.gds'}")
    if a.compare:
        compare_all(ROOT / ".scratch" / "W2-B" / "compare")
    if not a.no_gallery:
        gallery(out / "modulator_gallery.png")


if __name__ == "__main__":
    main()
