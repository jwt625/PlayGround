"""W3-E subsystem: die frame, one parametric cell `ss_die_frame` in the chip GDS frame (origin = image bottom-left).

Parameters: config/die_frame.yaml (image px, tagged [measured]/[estimate]/[assumed]/[cell]). Unit cells and their
anchors come from W2-E (die_features.placements), W2-D (pads.placements), W2-C (inp_coupon_section) and W2-A
(ssc_facet_port, curl_terminator). The cell is placed in the chip at the identity transform.

Composition (all direct children of ss_die_frame; instance names = registry ids where one exists):
    misc_die_outline           die_features.die_outline              DIE (FLOORPLAN 64/0) at the measured die edges
    top_bar_group_<k>          top_bar_group()                       9 top-margin bar groups (ISO_TRENCH)
    trench_<tx>_relay_frame    relay_frame()                         TX relay-pad frames (ISO_TRENCH + FILL_EXCL)
    <W2-E ids>                 die_features.placements()             fiducials, small disks, corner marks, IC1/RES1,
                                                                     mark columns, die id 126, die name TR6A_301,
                                                                     jump-array trench ring, test structures
    misc_trench_left_pad_ring  die_features.iso_trench_ring          re-measured box (replaces the W2-E registry box)
    window_margin              die_margin()                          WINDOW: die rectangle minus the field outline
    window_<id>                window_box()                          WINDOW / TEST_WINDOW: fiducial windows, die id
                                                                     box, test windows
    facet_band                 facet_band()                          SSC: chip-wide band at the bottom facet
    <port registry ids>        passives.ssc_facet_port (rot. 270)    9 facet ports (TE1..TM4, WLL), same tilt
    label_facet_<name>         die_features.label (add_label)        port labels along the port axis
    <pad registry ids>         pads.placements() (selected groups)   pads not inside any subsystem
    misc_pad_top_center_ring   ground_pad_ring()                     ground-pad ISO ring minus pads.ring_yield boxes
    <pad id>_ring              pad_ring_outline()                    measured ISO rings of pads.pad_rings (mid stack,
                                                                     mid relay pad)
    misc_test_coupon_wg_device active.inp_coupon_section('test')     test coupon device + curl + M3 strap

Signature:
    ss_die_frame(facets=True, pads=True, windows=True, band=True, labels=True) -> Component
Ports (GDS orientation, 0 = east, 90 = north):
    o_facet_te1, o_facet_tm1, o_facet_te2, o_facet_tm2, o_facet_te3, o_facet_tm3, o_facet_te4, o_facet_tm4,
    o_facet_wll    optical, chip-side start (o1) of each facet port's straight tilted section (y 18255), orientation
                   90 + tilt = 83.02 (along the tilted axis; routes arrive from the north and curve into it).
                   TE3/TM3/TE4/TM4 = RX signal inputs of rxsig_te1/tm1/te2/tm2; WLL = rxlo_wll_port.
    o_edge_te1 .. o_edge_wll   edge_coupler, facet end (o2) of each facet port at the die edge (chip optical I/O)
    e_top_center_1..4      ground plane pad e1 W, e2 N (left shoulder), e3 E, e4 S
    e_jump_array_1..12     12-pad relay array, W edges, top to bottom
    e_tx_relay_src_top_1..3, e_tx_relay_src_bot_1..3   TX relay source columns, W edges
    e_mid_stack4_1..4, e_mid_relay_1                     middle stacks, W edges
    e_left_upper_1..4 (1 = tall pad), e_left_lower_1..2  left-edge columns, E edges
    e_coupon_top_1 (S edge), e_coupon_bot_1 (N edge)     coupon test pads
    e_tx_pad_column_1..8 (1 = top), W edges               pad column x ~5675 between TX1 TM and TX2 TE
    e_left_lower_3, E edge                                third lower-left pad (above left_lower_1)
    e_relay_center_1, W edge                              stand-alone relay pad between RX TM1 and TE2
    Each pad net carries a NET_LABEL named after its port (without 'e_') for the metal short check.

CLI (from scripts/):  python -m pic.subsystems.die_frame [--no-figures] [--figures NAME ...]
    writes outputs/subsystems/die_frame.gds, region figures outputs/subsystems/die_frame_<region>.png
    (micrograph | layout, true geometry) and runs the harness checks.
"""

from __future__ import annotations

import argparse
import math
import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, DIE_BBOX_PX, ROOT, layer, len_px_to_um, px_to_um  # noqa: E402

from pic.cells import die_features as dfe  # noqa: E402
from pic.cells import pads as pdc  # noqa: E402
from pic.cells.active import cfg as acfg  # noqa: E402
from pic.cells.active import inp_coupon_section  # noqa: E402
from pic.cells.passives import curl_terminator, ssc_facet_port  # noqa: E402

DBU = 0.001


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "die_frame.yaml").read_text())


def _u(px: float) -> float:
    return len_px_to_um(px)


def _dbox_px(x0: float, y0: float, x1: float, y1: float) -> kdb.DBox:
    """Image px box -> um DBox (chip frame)."""
    (a, b), (c, d) = px_to_um(x0, y0), px_to_um(x1, y1)
    return kdb.DBox(min(a, c), min(b, d), max(a, c), max(b, d))


def _region_px(x0: float, y0: float, x1: float, y1: float) -> kdb.Region:
    return kdb.Region(_dbox_px(x0, y0, x1, y1).to_itype(DBU))


def _put(c: gf.Component, cell: gf.Component, xy_um: tuple[float, float], name: str,
         lin: kdb.DCplxTrans | None = None):
    r = c.add_ref(cell, name=name)
    r.dcplx_trans = kdb.DCplxTrans(1.0, 0.0, False, xy_um[0], xy_um[1]) * (lin or kdb.DCplxTrans())
    return r


def _place_port(c: gf.Component, cell: gf.Component, anchor_px, rotation: float, port: str, name: str):
    """Instance of `cell` rotated by `rotation` (deg CCW) with its port `port` on image px anchor_px."""
    p = cell.ports[port]
    q = kdb.DCplxTrans(1.0, rotation, False, 0, 0) * kdb.DPoint(*p.center)
    ax, ay = px_to_um(*anchor_px)
    r = c.add_ref(cell, name=name)
    r.dcplx_trans = kdb.DCplxTrans(1.0, rotation, False, ax - q.x, ay - q.y)
    return r


# --- local primitive cells ----------------------------------------------------------------------------------------
@gf.cell
def window_box(w_px: float, h_px: float, corner_radius_px: float = 0.0, layer_name: str = "WINDOW") -> gf.Component:
    """Window rectangle w x h (image px) on layer_name (WINDOW or TEST_WINDOW), optional rounded corners. Origin =
    centre. No ports."""
    c = gf.Component()
    w, h = _u(w_px), _u(h_px)
    reg = kdb.Region(kdb.DBox(-w / 2, -h / 2, w / 2, h / 2).to_itype(DBU))
    if corner_radius_px > 0:
        r = _u(corner_radius_px) / DBU
        reg = kdb.Region([p.round_corners(r, r, 16) for p in reg.each()])
    c.add_polygon(reg, layer=layer(layer_name))
    return c


@gf.cell
def die_margin() -> gf.Component:
    """WINDOW margin between the die edge and the field outline (stepped at the two top corners). Absolute chip
    frame (origin = image bottom-left). No ports."""
    f = cfg()["field"]
    x0, y0, x1, y1 = DIE_BBOX_PX
    die = _region_px(x0, y0, x1, y1)
    field = _region_px(f["left_px"], f["notch_tl_px"][1], f["right_px"], f["bottom_px"])
    field += _region_px(f["notch_tl_px"][0], f["top_px"], f["notch_tr_px"][0], f["notch_tr_px"][1])
    c = gf.Component()
    c.add_polygon((die - field).merged(), layer=layer("WINDOW"))
    return c


@gf.cell
def facet_band() -> gf.Component:
    """Chip-wide SSC band at the bottom facet: one rectangle on SSC; the die features inside it (windows, outlines,
    labels, pads) lie on top of it (render order config/render.yaml). Absolute chip frame. No ports."""
    b = cfg()["facet_band"]
    band = kdb.Region(_dbox_px(b["x_px"][0], b["top_px"], b["x_px"][1], b["bottom_px"]).to_itype(DBU))
    c = gf.Component()
    c.add_polygon(band, layer=layer(b["layer"]))
    return c


def _shear_region(reg: kdb.Region, k: float, y0_um: float) -> kdb.Region:
    """Shear x by k * (image y - image y0), i.e. x += -k * (gds y - y0) (image y runs down, GDS y up)."""
    out = kdb.Region()
    for poly in reg.each():
        pts = [kdb.Point(round(q.x - k * (q.y - y0_um / DBU)), q.y) for q in poly.each_point_hull()]
        out.insert(kdb.Polygon(pts))
    return out


@gf.cell
def top_bar_group() -> gf.Component:
    """One top-margin bar group (config top_bars): U outline open at the die edge plus four interior dark lines, line
    width line_px, sheared along the bar tilt. Origin = left wall centre line at image y ref_y_px. No ports."""
    t = cfg()["top_bars"]
    lw, yr = _u(t["line_px"]), t["ref_y_px"]
    top, bot, end = (_u(yr - t["top_y_px"]), -_u(t["bottom_wall_y_px"] - yr), -_u(t["line_end_y_px"] - yr))
    x0, x1 = (_u(v) for v in t["wall_dx_px"])
    r = _u(t["corner_radius_px"])
    ext = top + _u(50)  # outline box extends above the die edge, clipped there (keeps only the bottom corners round)

    def rbox(a: float, b: float, cc: float, d: float, rad: float) -> kdb.Region:
        poly = kdb.DPolygon(kdb.DBox(a, b, cc, d)).round_corners(0, max(rad, 0.0), 32)
        return kdb.Region(poly.to_itype(DBU))

    outer = rbox(x0 - lw / 2, bot - lw / 2, x1 + lw / 2, ext, r + lw / 2)
    inner = rbox(x0 + lw / 2, bot + lw / 2, x1 - lw / 2, ext + 1, r - lw / 2)
    reg = (outer - inner) & kdb.Region(kdb.DBox(x0 - 10 * lw, bot - 10 * lw, x1 + 10 * lw, top).to_itype(DBU))
    for dx in t["line_dx_px"]:
        reg += kdb.Region(kdb.DBox(_u(dx) - lw / 2, end, _u(dx) + lw / 2, top).to_itype(DBU))
    c = gf.Component()
    c.add_polygon(_shear_region(reg.merged(), t["shear_dx_per_dy"], 0.0), layer=layer(t["layer"]))
    return c


@gf.cell
def relay_frame(points_px: tuple[tuple[float, float], ...], ring_px: float, excl_grow_px: float) -> gf.Component:
    """TX relay-pad trench frame: ISO_TRENCH line ring_px wide centred on the closed centre-line polygon points_px
    (image px), plus a FILL_EXCL ring = the line grown by excl_grow_px on both sides. Absolute chip frame. No ports."""
    poly = kdb.Region(kdb.DPolygon([kdb.DPoint(*px_to_um(x, y)) for x, y in points_px]).to_itype(DBU))
    w = round(_u(ring_px) / DBU)
    ring = poly.sized(w // 2) - poly.sized(-(w - w // 2))
    c = gf.Component()
    c.add_polygon(ring, layer=layer("ISO_TRENCH"))
    c.add_polygon(ring.sized(round(_u(excl_grow_px) / DBU)), layer=layer("FILL_EXCL"))
    return c


@gf.cell
def m3_strap(points_um: tuple[tuple[float, float], ...], width_um: float) -> gf.Component:
    """M3 strap along a polyline (gf.path.extrude), absolute chip frame. No ports: the strap ties a pad to a device
    tab inside a test structure, not a routing seam."""
    # the extruded component is the cell itself (no anonymous child cell in the GDS); section without port names
    xs = gf.CrossSection(sections=(gf.Section(width=width_um, layer=layer("M3"), port_names=(None, None)),))
    return gf.path.extrude(gf.Path(list(points_um)), cross_section=xs)


# --- builders -----------------------------------------------------------------------------------------------------
def _die_features(c: gf.Component) -> None:
    _put(c, dfe.die_outline(), (0.0, 0.0), "misc_die_outline")
    skip = set(cfg()["die_features"]["replace"])
    for name, cell, anchor, lin in dfe.placements():
        if name in skip:
            continue
        _put(c, cell, px_to_um(*anchor), name, lin)
    t = cfg()["top_bars"]
    for k in t["slots"]:
        _put(c, top_bar_group(), px_to_um(t["x0_px"] + k * t["pitch_px"], t["ref_y_px"]), f"top_bar_group_{k}")
    rf = cfg()["relay_frames"]
    for k, fr in rf["frames"].items():
        pts = tuple(tuple(float(v) for v in q) for q in fr["points_px"])
        _put(c, relay_frame(pts, float(rf["ring_px"]), float(fr["fill_clear_px"] - rf["fill_excl_clearance_px"])),
             (0.0, 0.0), f"trench_{k}_relay_frame")
    lp = cfg()["left_pad_ring"]
    x0, y0, x1, y1 = lp["box_px"]
    ring = dfe.iso_trench_ring(x1 - x0, y1 - y0, lp["ring_px"], lp["corner_radius_px"])
    _put(c, ring, px_to_um((x0 + x1) / 2, (y0 + y1) / 2), lp["ref"])


def _windows(c: gf.Component) -> None:
    w = cfg()["window"]
    _put(c, die_margin(), (0.0, 0.0), "window_margin")
    fd = dfe.cfg()["fiducial"]
    for k in w["fiducials"]:
        ax, ay = fd["instances"][k]["anchor_px"]
        lx, ty, rx, by = fd["instances"][k]["window_px"]
        _put(c, window_box(rx - lx, by - ty, fd["corner_radius_px"]), px_to_um(ax + (lx + rx) / 2, ay + (ty + by) / 2),
             f"window_{k}")
    x0, y0, x1, y1 = dfe.cfg()["die_id"]["box_px"]
    i = w["die_id_inset_px"]
    _put(c, window_box(x1 - x0 - 2 * i, y1 - y0 - 2 * i), px_to_um((x0 + x1) / 2, (y0 + y1) / 2),
         "window_misc_mark_die_id_126")
    tw = dfe.cfg()["tests"]["windows"]
    i = tw["ring_px"]
    for k, lay in w["test_windows"].items():
        x0, y0, x1, y1 = tw["instances"][k]["outer"]
        _put(c, window_box(x1 - x0 - 2 * i, y1 - y0 - 2 * i, layer_name=lay), px_to_um((x0 + x1) / 2, (y0 + y1) / 2),
             f"window_{k}")


def _facet_ports(c: gf.Component, labels: bool) -> None:
    fp = cfg()["facet_ports"]
    y_ref, y0 = fp["y_ref_px"], fp["section_start_y_px"]
    tilt = fp["tilt_deg"]
    t = math.radians(abs(tilt))
    length_px = (fp["bottom_y_px"] - y0) / math.cos(t)
    # straight tilted section only (no input bend): o1 at the measured start of the straight section, facing along
    # the tilted axis (GDS orientation 90 + tilt); the facet routes curve into it (micrograph: curvature ends there)
    cell = ssc_facet_port(tilt_deg=tilt, length_px=round(length_px, 1), input_bend=False)
    lab = fp["labels"]
    for name, (rid, x_ref, _tilt_meas) in fp["ports"].items():
        xs = x_ref + math.tan(t) * (y_ref - y0)  # core x at the section start (core moves west going south)
        r = _place_port(c, cell, (xs, y0), 270.0 + tilt, "o1", rid)
        c.add_port(f"o_facet_{name}", port=r.ports["o1"])
        c.add_port(f"o_edge_{name}", port=r.ports["o2"])  # facet end (edge coupler), chip optical I/O
        if labels:
            dx = lab["dx_overrides"].get(name, lab["dx_from_port_px"])
            xc = x_ref + math.tan(t) * (y_ref - lab["y_px"]) + dx
            dfe.add_label(c, lab["text"][name], px_to_um(xc, lab["y_px"]), height_px=lab["height_px"],
                          rotation=90.0 + tilt, width_px=lab["width_px"], pitch_px=lab["pitch_px"],
                          stroke_px=lab["stroke_px"], name=f"label_facet_{name}")


@gf.cell
def ground_pad_ring(yield_boxes_px: tuple[tuple[float, float, float, float], ...] = (),
                    yield_top_bars: bool = False) -> gf.Component:
    """ISO_TRENCH ring of pads.ground_plane_pad (taken from the frame_ring=True cell, same local frame: origin = opening
    centre) minus the yield boxes (absolute image px, config pads.ring_yield): ring parts that a neighbouring
    subsystem's frame draws; with yield_top_bars also minus the top-margin bar groups (top_bar_group at their
    placements), whose U bottoms sit on the ring's top wall. No ports."""
    lay = layer("ISO_TRENCH")
    full = pdc.ground_plane_pad(frame_ring=True)
    ring = kdb.Region(full.begin_shapes_rec(full.kcl.layer(*lay))).merged()
    ax, ay = px_to_um(*pdc.cfg()["ground_plane_pad"]["anchor_px"])
    for b in yield_boxes_px:
        ring -= kdb.Region(_dbox_px(*b).moved(-ax, -ay).to_itype(DBU))
    if yield_top_bars:
        t = cfg()["top_bars"]
        tb = top_bar_group()
        bars = kdb.Region(tb.begin_shapes_rec(tb.kcl.layer(*lay))).merged()
        o = kdb.Trans(-round(ax / DBU), -round(ay / DBU))
        for k in t["slots"]:
            x, y = px_to_um(t["x0_px"] + k * t["pitch_px"], t["ref_y_px"])
            ring -= bars.transformed(o * kdb.Trans(round(x / DBU), round(y / DBU)))
    c = gf.Component()
    c.add_polygon(ring.merged(), layer=lay)
    return c


@gf.cell
def pad_ring_outline(outer_px: tuple[float, float, float, float],
                     holes_px: tuple[tuple[float, float, float, float], ...]) -> gf.Component:
    """ISO_TRENCH pad-group ring (config pads.pad_rings): outer box minus the hole boxes, absolute image px, chip
    frame. No ports."""
    ring = _region_px(*outer_px)
    for h in holes_px:
        ring -= _region_px(*h)
    c = gf.Component()
    c.add_polygon(ring.merged(), layer=layer("ISO_TRENCH"))
    return c


def _pads(c: gf.Component) -> None:
    for name, rg in (cfg()["pads"].get("pad_rings") or {}).items():
        holes = tuple(tuple(float(v) for v in h) for h in rg["holes_px"])
        _put(c, pad_ring_outline(tuple(float(v) for v in rg["outer_px"]), holes), (0.0, 0.0), f"{name}_ring")
    placed = cfg()["pads"]["placed"]
    ring_yield = cfg()["pads"].get("ring_yield") or {}
    ground_ref = pdc.cfg()["ground_plane_pad"]["ref"]
    for name, cell, anchor, mirror in pdc.placements():
        if name not in placed:
            continue
        x, y = px_to_um(*anchor)
        if name == ground_ref and name in ring_yield:  # pad without its ring + the ring minus the yielded parts
            cell = pdc.ground_plane_pad(frame_ring=False)
            boxes = tuple(tuple(float(v) for v in b) for b in ring_yield[name])
            rr = c.add_ref(ground_pad_ring(boxes, bool(cfg()["pads"].get("ring_yield_top_bars"))), name=f"{name}_ring")
            rr.dcplx_trans = kdb.DCplxTrans(1.0, 0.0, False, x, y)
        r = c.add_ref(cell, name=name)
        r.dcplx_trans = kdb.DCplxTrans(1.0, 180.0 if mirror else 0.0, mirror, x, y)
        g = placed[name]["group"]
        names = sorted((p.name for p in r.ports), key=lambda s: int(s[1:]))
        for pn in names:
            pname = f"e_{g}_{pn[1:]}"
            c.add_port(pname, port=r.ports[pn])
        if g == "top_center":
            pdc.net_label_port(c, r.ports["e4"], "top_center")
        else:
            for pn in names:
                pdc.net_label_port(c, r.ports[pn], f"{g}_{pn[1:]}")


def _extra_pads(c: gf.Component) -> None:
    """Pads formerly drawn by the metal modules (config extra_pads): jump_pad column (n > 1) or one pad_rect."""
    side = {"W": "e1", "N": "e2", "E": "e3", "S": "e4"}
    for g, d in cfg()["extra_pads"].items():
        size, n, k0 = tuple(d["size_px"]), d["n"], d["first_index"]
        ring = tuple(d["ring_px"]) if d.get("ring_px") else None
        if n > 1:
            cell = pdc.jump_pad(size_px=size, n=n, pitch_px=d["pitch_px"], axis="y",
                                frame_inset_px=d.get("frame_inset_px"), port_side=d["port_side"])
            pnames = [f"e{i + 1}" for i in range(n)]
        else:
            cell = pdc.pad_rect(size_px=size, frame_inset_px=d.get("frame_inset_px"), ring_px=ring)
            pnames = [side[d["port_side"]]]
        r = _put(c, cell, px_to_um(*d["anchor_px"]), f"pad_{g}" if n > 1 else f"pad_{g}_{k0}")
        for i, pn in enumerate(pnames):
            c.add_port(f"e_{g}_{k0 + i}", port=r.ports[pn])
            pdc.net_label_port(c, r.ports[pn], f"{g}_{k0 + i}")


def _coupon(c: gf.Component) -> None:

    inst = acfg()["inp_coupon_section"]["instances"]["misc_test_coupon_wg_device"]
    tabs = tuple(tuple(sorted(t.items())) for t in inst.get("tabs", ()))
    cell = inp_coupon_section(variant=inst["variant"], tabs=tabs)
    dev = _place_port(c, cell, tuple(inst["o1_px"]), -90.0, "o1", "misc_test_coupon_wg_device")
    k = cfg()["coupon_device"]
    cu = k["curl"]
    curl = curl_terminator(variant="hook", straight_length_px=cu["straight_length_px"],
                           radii_px=tuple(cu["radii_px"]), angles_deg=tuple(cu["angles_deg"]), turn=cu["turn"],
                           trench_width_px=cu.get("trench_width_px"))
    cr = c.add_ref(curl, name="misc_test_coupon_wg_device_curl")
    cr.connect("o1", dev.ports["o1"])
    tr = k["trace"]
    tab = dev.ports["e1"]
    pts = [px_to_um(*p) for p in tr["points_px"]] + [tuple(tab.center)]
    strap = m3_strap(tuple(tuple(round(v, 3) for v in p) for p in pts), round(_u(tr["width_px"]) / (2 * DBU)) * 2 * DBU)
    c.add_ref(strap, name="misc_test_coupon_strap")


@gf.cell(check_instances=False)  # facet labels follow the 6.98 deg port tilt (off-grid rotation)
def ss_die_frame(facets: bool = True, pads: bool = True, windows: bool = True, band: bool = True,
                 labels: bool = True) -> gf.Component:
    """Die frame subsystem in the chip frame (see module docstring for contents and ports)."""
    c = gf.Component()
    _die_features(c)
    if windows:
        _windows(c)
    if band:
        _put(c, facet_band(), (0.0, 0.0), "facet_band")
    if facets:
        _facet_ports(c, labels)
    if pads:
        _pads(c)
        _extra_pads(c)
        _coupon(c)
    return c


# --- outputs ------------------------------------------------------------------------------------------------------
REGIONS = {  # file suffix: (figure header in plain words, bbox px, scale) for micrograph | layout figures
    "die": ("Die frame, whole die", (900, 1700, 18300, 19100), 1 / 8),
    "bottom_left": ("Bottom left: die id, fiducial, test structures", (900, 16900, 4500, 19100), 0.3),
    "bottom_right": ("Bottom right: fiducial, corner marks, test window", (14700, 16900, 18300, 19100), 0.3),
    "facet_te1": ("Facet port TE1", (2300, 18100, 2800, 19080), 1.0),
    "facet_wll": ("Facet port WLL", (15830, 18100, 16330, 19080), 1.0),
    "top_corner_left": ("Top left corner marks", (900, 1700, 2000, 2800), 0.6),
    "top_bars": ("Top margin bar groups, first two", (2300, 1740, 4100, 2000), 0.6),
    "center_pads": ("Ground-plane pad and centre test structures", (9850, 1850, 11650, 7000), 0.2),
    "jump_array": ("Jump-pad array", (9900, 13300, 10750, 17000), 0.25),
    "left_pads": ("Left edge pad column", (1100, 3500, 1650, 5150), 0.6),
    "left_marks": ("Left edge marks, y 8300-11450", (940, 8300, 1240, 11450), 0.5),
    "right_marks": ("Right edge marks, y 3150-6150", (17780, 3150, 18040, 6150), 0.5),
    "coupon": ("Test coupon", (11550, 11900, 12050, 14350), 0.4),
    "tx_pad_column": ("Pad column between TX1 TM and TX2 TE", (5400, 3950, 5950, 6750), 0.3),
    "left_lower": ("Lower left pads and TX1 relay frame", (1150, 15650, 1750, 16700), 0.5),
    "tx2_relay": ("TX2 relay pads and frame", (5700, 14200, 6500, 16200), 0.3),
    "bottom_tests": ("Bottom test row, x 2900-5100", (2900, 17700, 5100, 18900), 0.3),
    "relay_center": ("Relay pad between RX TM1 and TE2", (14400, 4700, 14950, 5650), 0.5),
    "test_ladders": ("N and P test ladders with their boxed labels", (10700, 5450, 11450, 9800), 0.25),
    "bottom_test_windows": ("Bottom test row, x 10300-14200", (10300, 17900, 14200, 18900), 0.3),
}


def figures(gds: Path, out: Path, names=None) -> None:
    from render import micrograph, panels, render

    for name, (header, box, scale) in REGIONS.items():
        if names and name not in names:
            continue
        fig = panels([micrograph(box, scale), render(str(gds), box, scale, grow=False)],
                     ["Micrograph", "gdsfactory layout"], header=header)
        fig.save(out / f"die_frame_{name}.png")
        print(f"figure -> {out / f'die_frame_{name}.png'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--figures", nargs="*", help="only these region figures (REGIONS keys)")
    a = ap.parse_args()
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    c = ss_die_frame()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    gds = out / "die_frame.gds"
    c.write_gds(gds, with_metadata=True)
    print(f"wrote {gds} ({len(c.insts)} instances, {len(c.ports)} ports)")
    import checks

    top = checks.load(gds)
    checks.run(top)
    if not a.no_figures:
        figures(gds, out, a.figures)


if __name__ == "__main__":
    main()
