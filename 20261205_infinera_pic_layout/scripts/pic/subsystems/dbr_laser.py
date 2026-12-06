"""W3-B subsystem: tunable DBR laser (TX and LO variants), one parametric cell `ss_dbr_laser`.

Parameters: config/dbr_laser.yaml (image px, tagged [measured]/[estimate]/[assumed]).

Composition (all direct children of the ss_ cell):
    dbr_n   heater_contact_array('dbr')          north DBR mirror heater (rotation 90, o2 = north end)
    link_*  straight (bare shared core)          core pieces between the sections; link_top: bare core north of DBR N
    gain    gain_section_comb(comb_side)         gain coupon + comb electrode (rotation -90, o1 = north end)
    phase   heater_contact_array('laser_phase')  intra-cavity phase section (e2 lead side overridden, see config)
    dbr_s   heater_contact_array('dbr')          south DBR mirror heater
    pad_*   pads.pad_rect                        laser pads (variant pad frame: 'tx' or 'lo')
    field_* M3 fields                            gold fields around the pads (no pad opening); gain bus-to-pad link
    lead_*  M3 leads                             heater via -> pad, VIA2 + M3 patch on each heater M2 via stack
    labels  die_features.label                   pad labels (read normally also on mirrored instances)
    trench frame  ISO_TRENCH ring around the laser (gaps where the feed waveguides and the laser metal cross it)
                  + FILL_EXCL inside (no dummy fill in the frame); merged with the outer pad rings (config pad_ring)

Cell frame: as seen on screen for an unmirrored copy (x east, y north, um). Origin = laser axis at the gain coupon
north end. Mirrored copies (rx_lo1) = this cell placed with DCplxTrans(1, 180, True, x, y) (horizontal flip), built
with mirrored_text=True so the labels still read normally.

Signature:
    ss_dbr_laser(variant='tx'|'lo', comb_side=None, dbr_n_rows=None, dbr_s_rows=None, phase_rows=None,
                 phase_e1_side=None, phase_e2_side=None, mirrored_text=False, labels=True,
                 override=None) -> Component
Ports (GDS orientation, 0 = east, 90 = north, for the unmirrored cell):
    o_n        optical, north end of the bare core above the north DBR (core.north_bare_px; orientation 90)
    o_s        optical, south end of the south DBR core (orientation 270)
    e_mira, e_mirag, e_gain_ret, e_gain_comb, e_ph (PHA / PHASE pad), e_phg, e_mirb
               electrical (M3), one per laser pad, on the pad's outer edge (west pads face 180, east pads 0).
               The pads are wirebond pads: no on-chip metal leaves the laser; these ports are the hand-off points.

CLI (from scripts/):  python -m pic.subsystems.dbr_laser [--no-figures]
    writes outputs/subsystems/dbr_laser.gds (all 4 instances placed in a test top) and one region figure per
    instance outputs/subsystems/dbr_laser_<TX1|TX2|LO1|LO2>.png, and runs the harness checks.
"""

from __future__ import annotations

import argparse
import sys
from functools import cache
from math import cos, radians, sin
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, ROOT, layer, len_px_to_um, px_to_um  # noqa: E402

from pic.cells.active import gain_section_comb  # noqa: E402
from pic.cells.modulator import heater_contact_array  # noqa: E402
from pic.cells.pads import pad_rect  # noqa: E402
from pic.cells.xsections import KEEPOUT_WIDTH_UM, trench_wg  # noqa: E402

PORT_ORIENT = {"W": 180, "N": 90, "E": 0, "S": 270}
PAD_PORTS = ("mira", "mirag", "gain_ret", "gain_comb", "ph", "phg", "mirb")


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "dbr_laser.yaml").read_text())


def _u(px: float) -> float:
    return round(len_px_to_um(px), 3)


def _rel(pt_px, origin_px) -> tuple[float, float]:
    """Absolute image px on the variant's reference instance -> cell um (y up)."""
    return _u(pt_px[0] - origin_px[0]), -_u(pt_px[1] - origin_px[1])


def _frame(variant: str, override: str | None) -> dict:
    """Variant pad frame with an optional per-instance override merged in. Override coordinates (absolute px of the
    overridden instance) are mapped into the variant's reference frame first, so the rest of the code sees one frame."""
    import copy

    v = copy.deepcopy(cfg()["variants"][variant])
    if not override:
        return v
    o = v["overrides"][override]
    inst = cfg()["instances"][o["instance"]]
    (ax, ay), m, (rx, ry) = inst["anchor_px"], bool(inst["mirror"]), v["ref_origin_px"]

    def to_ref(pt):
        dx = pt[0] - ax
        return [rx + (-dx if m else dx), ry + (pt[1] - ay)]

    for name, p in o.get("pads", {}).items():
        a, b = to_ref(p["open_px"][:2]), to_ref(p["open_px"][2:])
        v["pads"][name]["open_px"] = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
    for i, ld in o.get("leads", {}).items():
        v["leads"][int(i)]["points_px"] = [to_ref(pt) for pt in ld["points_px"]]
    for i, lb in o.get("labels", {}).items():
        v["labels"][int(i)]["center_px"] = to_ref(lb["center_px"])
    return v


# --- small local primitives (parametric, no traced shapes) ------------------------------------------------------
@gf.cell
def metal_field(w_um: float, h_um: float, slant_um: tuple[float, float] | None = None,
                mate: tuple[float, float, float, float] | None = None) -> gf.Component:
    """M3 field, origin = top-left corner (y down into negative). slant_um = (x_top, y_knee_down): the right edge
    runs from (x_top, 0) diagonally to (w, -y_knee_down) and straight below that (field bordering a diagonal WG).
    mate = (x, y, orientation, width) in the field frame: electrical port 'e1' facing a device port the field
    overlaps (so the port check sees the connection)."""
    c = gf.Component()
    _mate_port(c, mate, "M3")
    if slant_um is None:
        pts = [(0, 0), (w_um, 0), (w_um, -h_um), (0, -h_um)]
    else:
        xt, yk = slant_um
        pts = [(0, 0), (xt, 0), (w_um, -yk), (w_um, -h_um), (0, -h_um)]
    c.add_polygon(pts, layer=layer("M3"))
    return c


@gf.cell
def lead(points_um: tuple[tuple[float, float], ...], width_um: float, via_um: float,
         mate: tuple[float, float, float, float] | None = None,
         stub_width_um: float | None = None) -> gf.Component:
    """M3 lead along a polyline (klayout path, square ends), with a VIA2 + M3 patch (via_um square) at the first
    point, which sits on the heater's M2 via stack. Port 'e1' (mate) faces the heater's via-stack port; no port at
    the pad end (it lies inside the pad metal). stub_width_um: width of the first segment (via -> first corner) when
    it is narrower than the rest (a thin stub on the laser axis feeding a wide bar); the wide part then starts flush
    at the first corner (no square-end extension there)."""
    c = gf.Component()
    _mate_port(c, mate, "M2")
    pts = [kdb.DPoint(*p) for p in points_um]
    if stub_width_um is None or len(pts) < 3:
        c.add_polygon(kdb.DPolygon(kdb.DPath(pts, width_um, width_um / 2, width_um / 2).polygon()), layer=layer("M3"))
    else:
        dbu = c.kcl.dbu
        reg = kdb.Region(kdb.DPath(pts[:2], stub_width_um, stub_width_um / 2, stub_width_um / 2).polygon()
                         .to_itype(dbu))
        reg += kdb.Region(kdb.DPath(pts[1:], width_um, 0.0, width_um / 2).polygon().to_itype(dbu))
        c.add_polygon(reg.merged(), layer=layer("M3"))
    x, y = points_um[0]
    h = via_um / 2
    box = [(x - h, y - h), (x + h, y - h), (x + h, y + h), (x - h, y + h)]
    c.add_polygon(box, layer=layer("VIA2"))
    c.add_polygon(box, layer=layer("M3"))
    return c


def _mate_port(c: gf.Component, mate, lay: str) -> None:
    if mate is not None:
        x, y, o, w = mate
        c.add_port("e1", center=(x, y), width=w, orientation=o, layer=layer(lay), port_type="electrical")


def _mate_of(port, dx: float = 0.0, dy: float = 0.0) -> tuple[float, float, float, float]:
    """Mate tuple for `port` (opposite orientation), shifted into a child frame by (-dx, -dy)."""
    return (round(port.center[0] - dx, 3), round(port.center[1] - dy, 3), (port.orientation + 180) % 360,
            port.width)


def _snap_first(start: tuple[float, float], pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Make the first segment axis-parallel (measured points carry +-3 px)."""
    if not pts:
        return pts
    x, y = pts[0]
    if abs(x - start[0]) < abs(y - start[1]):
        pts[0] = (start[0], y)
    else:
        pts[0] = (x, start[1])
    return pts


# --- the subsystem cell --------------------------------------------------------------------------------------------
@gf.cell
def ss_dbr_laser(variant: str = "tx", comb_side: str | None = None, dbr_n_rows: int | None = None,
                 dbr_s_rows: int | None = None, phase_rows: int | None = None, phase_e1_side: str | None = None,
                 phase_e2_side: str | None = None, mirrored_text: bool = False, labels: bool = True,
                 override: str | None = None) -> gf.Component:
    """DBR laser: north DBR - gain (comb) - phase - south DBR on one straight core, plus the variant's pad frame
    ('tx' or 'lo'). override: name of a per-instance pad-frame override set (config variants.<v>.overrides), given
    in that instance's absolute px. See the module docstring for ports and frame."""
    q = cfg()
    core, v = q["core"], _frame(variant, override)
    c = gf.Component()
    bare = trench_wg(trench=False) if not core.get("link_trench") else trench_wg()

    def heater(name: str, var: str, n: int, dy_px: float, e1: str | None = None, e2: str | None = None):
        r = c.add_ref(heater_contact_array(var, n_rows=n, e1_side=e1, e2_side=e2), name=name)
        r.drotate(90)
        r.dmove((0.0, -_u(dy_px)))
        return r

    ph = core["phase"]
    dbr_n = heater("dbr_n", "dbr", int(dbr_n_rows or core["dbr_n"]["n_rows"]), core["dbr_n"]["center_dy_px"])
    gain = c.add_ref(gain_section_comb(comb_side or core["gain"]["comb_side"]), name="gain")
    gain.drotate(-90)
    phase = heater("phase", "laser_phase", int(phase_rows or ph["n_rows"]), ph["center_dy_px"],
                   phase_e1_side or ph.get("e1_side"), phase_e2_side or ph.get("e2_side"))
    dbr_s = heater("dbr_s", "dbr", int(dbr_s_rows or core["dbr_s"]["n_rows"]), core["dbr_s"]["center_dy_px"])

    # core links (north -> south): each straight starts on the upper section's south port
    for name, pa, pb in (("link_n", dbr_n.ports["o1"], gain.ports["o1"]),
                         ("link_ph", gain.ports["o2"], phase.ports["o2"]),
                         ("link_s", phase.ports["o1"], dbr_s.ports["o2"])):
        length = round(abs(pa.center[1] - pb.center[1]), 3)
        if length <= 0:
            raise ValueError(f"{name}: sections overlap ({length} um)")
        s = c.add_ref(gf.components.straight(length=length, cross_section=bare), name=name)
        s.connect("o1", pa)
    o_n = dbr_n.ports["o2"]
    if core.get("north_bare_px"):  # bare core north of the DBR N end, under the pale end rectangle (no trench)
        nb = c.add_ref(gf.components.straight(length=_u(core["north_bare_px"]),
                                              cross_section=trench_wg(trench=False)), name="link_top")
        nb.connect("o1", o_n)
        o_n = nb.ports["o2"]
    c.add_port("o_n", port=o_n)
    c.add_port("o_s", port=dbr_s.ports["o1"])

    # pad frame
    org = v["ref_origin_px"]
    for name, f in v.get("fields", {}).items():
        x0, y0, x1, y1 = f["box_px"]
        sl = f.get("slant")
        slant = (_u(sl[0] - x0), _u(sl[1] - y0)) if sl else None
        fx, fy = _rel((x0, y0), org)
        mate = None
        if f.get("mate"):
            sec, pn = f["mate"].split(".")
            mate = _mate_of({"gain": gain}[sec].ports[pn], fx, fy)
        r = c.add_ref(metal_field(_u(x1 - x0), _u(y1 - y0), slant, mate), name=f"field_{name}")
        r.dmove((fx, fy))
        if f.get("net"):  # own net name for a field that touches no pad (checker: unlabelled islands, shorts)
            from checks import net_label

            net_label(c, f["net"], _rel(f.get("label_px", ((x0 + x1) / 2, (y0 + y1) / 2)), org), layer_name="M3")
    for name, p in v["pads"].items():
        x0, y0, x1, y1 = p["open_px"]
        o = PORT_ORIENT[p["port"]]
        r = c.add_ref(pad_rect(size_px=(x1 - x0, y1 - y0), port_orientations=(o,)), name=f"pad_{name}")
        r.dmove(_rel(((x0 + x1) / 2, (y0 + y1) / 2), org))
        c.add_port(f"e_{name}", port=next(iter(r.ports)))
    sections = {"dbr_n": dbr_n, "phase": phase, "dbr_s": dbr_s}
    via = _u(q["via_patch_px"])
    for i, ld in enumerate(v["leads"]):
        sec, ep = ld["from"].split(".")
        start = (0.0, round(sections[sec].ports[ep].center[1], 3))
        pts = _snap_first(start, [_rel(p, org) for p in ld["points_px"]])
        pts = tuple((round(x, 3), round(y, 3)) for x, y in [start, *pts])
        stub = _u(ld["stub_width_px"]) if ld.get("stub_width_px") else None
        c.add_ref(lead(pts, _u(ld["width_px"]), via, _mate_of(sections[sec].ports[ep]), stub),
                  name=f"lead{i}_{sec}_{ep}")

    if labels:
        try:
            from pic.cells.die_features import add_label
        except ImportError:  # text API not available: labels stay in config for the chip-level text pass
            add_label = None
        if add_label is not None:
            for lb in v.get("labels", []):
                kw = {k: lb[k] for k in ("width_px", "pitch_px", "stroke_px") if k in lb}
                add_label(c, lb["text"], _rel(lb["center_px"], org), height_px=lb["height_px"],
                          rotation=lb.get("rotation", 0), parent_mirror=mirrored_text, name=f"label_{lb['text']}", **kw)
    _trench_frame(c, variant, v)
    c.info["variant"] = variant
    return c


def _pad_rings(v: dict, dbu: float) -> kdb.Region:
    """Outer double-outline ring of the laser pads (config pad_ring), unclipped, cell um: opening box grown by the
    outer offset minus the box grown by the inner offset, the ring construction of pads.pad_rect(ring_px=...)."""
    pr = cfg()["pad_ring"]
    ri, ro = (_u(x) for x in pr["ring_px"])
    org = v["ref_origin_px"]
    reg = kdb.Region()
    for name in pr["pads"]:
        x0, y0, x1, y1 = v["pads"][name]["open_px"]
        (a, b), (e, f) = _rel((x0, y0), org), _rel((x1, y1), org)
        box = kdb.DBox(min(a, e), min(b, f), max(a, e), max(b, f))
        reg += kdb.Region(box.enlarged(ro, ro).to_itype(dbu)) - kdb.Region(box.enlarged(ri, ri).to_itype(dbu))
    return reg.merged()


def _trench_frame(c: gf.Component, variant: str, frame: dict) -> None:
    """ISO_TRENCH ring around the laser (config trench_frame) plus the outer pad rings (config pad_ring, parts inside
    the frame outline dropped: the frame wall is that ring side), minus the laser's own clip-layer shapes and the feed
    waveguide keep-out on the axis (pad-ring pieces thinner than pad_ring.min_remnant_px after the clip dropped);
    FILL_EXCL over the area inside the frame ring (no dummy fill inside the frame)."""
    t = cfg()["trench_frame"]
    dbu = c.kcl.dbu
    hw, ring = _u(t["half_width_px"]), _u(t["ring_px"])
    y0, y1 = -_u(t[variant]["bottom_dy_px"]), -_u(t[variant]["top_dy_px"])
    v = t[variant]
    if "east_step_dy_px" in v:  # narrower east side near the top (LO frames)
        xe, ys = _u(v["east_top_half_width_px"]), -_u(v["east_step_dy_px"])
        pts = [(-hw, y1), (xe, y1), (xe, ys), (hw, ys), (hw, y0), (-hw, y0)]
    else:
        pts = [(-hw, y1), (hw, y1), (hw, y0), (-hw, y0)]
    outer = kdb.Region(kdb.DPolygon([kdb.DPoint(x, y) for x, y in pts]).to_itype(dbu))
    inner = outer.sized(-round(ring / dbu))
    clip = kdb.Region()
    for name in t["clip_layers"]:
        clip += kdb.Region(c.kdb_cell.begin_shapes_rec(c.kcl.layer(*layer(name))))
    k = KEEPOUT_WIDTH_UM / 2
    clip += kdb.Region(kdb.DBox(-k, y0 - 1.0, k, y1 + 1.0).to_itype(dbu))
    for dx0, dy0, dx1, dy1 in v.get("cut_px", []):  # measured wall ends (px from the origin, dy positive = south)
        clip += kdb.Region(kdb.DBox(_u(dx0), -_u(dy1), _u(dx1), -_u(dy0)).to_itype(dbu))
    clip.merge()
    rings = (_pad_rings(frame, dbu) - outer - clip).merged()
    d = round(_u(cfg()["pad_ring"]["min_remnant_px"]) / 2 / dbu)
    rings = (rings.sized(-d).sized(d) & rings).merged()
    c.shapes(c.kcl.layer(*layer("ISO_TRENCH"))).insert((outer - inner - clip + rings).merged())
    c.shapes(c.kcl.layer(*layer("FILL_EXCL"))).insert(inner)


# --- instances, test top, verification ------------------------------------------------------------------------------
def instance_trans(anchor_px, mirror: bool) -> kdb.DCplxTrans:
    x, y = px_to_um(*anchor_px)
    return kdb.DCplxTrans(1.0, 180.0 if mirror else 0.0, bool(mirror), x, y)


def instance_cell(iid: str) -> gf.Component:
    d = cfg()["instances"][iid]
    kw = {k: d[k] for k in ("comb_side", "dbr_n_rows", "dbr_s_rows", "phase_rows", "phase_e1_side", "phase_e2_side",
                            "override") if k in d}
    return ss_dbr_laser(d["variant"], mirrored_text=bool(d["mirror"]), **kw)


def label_nets(top: gf.Component, ports, variant: str, prefix: str, port_prefix: str = "e_") -> None:
    """NET_LABEL texts (checks.py metal check) just inside each laser pad, named <prefix>_<net>. `ports` = the
    placed instance's ports (laser pad ports named <port_prefix><pad>)."""
    from checks import net_label

    for pn in PAD_PORTS:
        p = ports[f"{port_prefix}{pn}"]
        net = cfg()["variants"][variant]["pads"][pn]["net"]
        a = radians(p.orientation)
        net_label(top, f"{prefix}_{net}", (p.center[0] - 3 * cos(a), p.center[1] - 3 * sin(a)))


def test_top(ids=None) -> gf.Component:
    top = gf.Component("dbr_laser_test")
    for iid in ids or cfg()["instances"]:
        d = cfg()["instances"][iid]
        r = top.add_ref(instance_cell(iid), name=iid)
        r.dcplx_trans = instance_trans(d["anchor_px"], d["mirror"])
        label_nets(top, r.ports, d["variant"], iid)
        for pn in ("o_n", "o_s"):
            top.add_port(f"{iid}_{pn}", port=r.ports[pn])
    return top


def instance_bbox_px(iid: str, pad: float = 150) -> tuple[float, float, float, float]:
    from geom import bbox_um_to_px

    c = instance_cell(iid)
    d = cfg()["instances"][iid]
    b = c.dbbox().transformed(instance_trans(d["anchor_px"], d["mirror"]))
    x0, y0, x1, y1 = bbox_um_to_px((b.left, b.bottom, b.right, b.top))
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


FIGURE_NAMES = {"tx1_laser": "TX1", "tx2_laser": "TX2", "rx_lo1": "LO1", "rx_lo2": "LO2"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--scale", type=float, default=0.16)
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = test_top()
    gds = out / "dbr_laser.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"wrote {gds}")
    for iid in cfg()["instances"]:
        r = [i for i in top.insts if i.name == iid][0]
        print(iid, {p.name: tuple(round(v, 1) for v in __import__("geom").um_to_px(*p.center)) for p in r.ports})
    import checks

    checks.run(checks.load(gds))
    if not a.no_figures:
        from roi_figure import roi_figure

        for iid in cfg()["instances"]:
            roi_figure(gds, instance_bbox_px(iid), a.scale, out / f"dbr_laser_{FIGURE_NAMES[iid]}.png")


if __name__ == "__main__":
    main()
