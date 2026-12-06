"""W3-C RX coherent receiver subsystem `ss_rx_receiver` (owner: W3-C). Parameters: config/rx_receiver.yaml.

One parametric cell for the four receivers (TE1, TM1 = TE1 + (1503, 0) px, TE2 / TM2 = mirrors about x ~14656). All
geometry is measured on TE1 and given in TE1 image px; per-instance differences (anchor, mirror, pad-row offset, label
text and position, readable pad labels, net names) come from the config `instances` table.

Local frame: um, x east, y north (GDS), origin = hybrid anchor (main-body centre x, south face y; TE1 px (12694, 6585)).
Place a copy with DCplxTrans(1, 180 if mirror else 0, mirror, *px_to_um(anchor_px)) (see `instance_trans`).

Children (all direct children, so the harness checks see them):
  hyb            passives.hybrid_90_two_section(in_used=(1, 5)), rotation 90
  in_sig, in_lo  trench_wg straights from the two used input fingers down to the boundary y (6800 px)
  out_o1/out_o2  trench_wg routes from the step fingers (o4 / o5) to the outer PD pair (o2 with the ~95 px jog)
  out_v1/out_v2  trench_wg routes from the north fingers (o7 / o8) to the V PD pair
  cap_*          pd_input_cap: last 40 px of each route, core only, trench band + keep-out ending in a rounded cap
  stripes_*, feedhead_*, (polygons)   contacted PD feed stretch (y 3036-3778): VIAC stripes along both band edges
                 (cross-section variant on the route path), gold T contacts near the PD and a gold foot at the south end
  dummy1..3      thin dummy cores (narrow trench band + keep-out) from o6 / o9 / o3, ending in
                 passives.curl_terminator (curl*)
  bpd_o, bpd_v   active.rx_pd_balanced_pair (rotation 90; W2-C defaults)
  pads           pads.pad_row_rx_rf at the W2-D measured anchor of the copy (S S | S S, G G G, DC rail)
  frame          die_features.iso_trench_outline: the RX channel trench frame (ISO_TRENCH), minus the part under
                 the neighbouring LO laser frame (config frame_yield_to: that wall is drawn once, by the laser)
  label, plabel* die_features labels (block label and readable pad labels; read normally on mirrored copies)
Metal inside the subsystem: PD straps end on the pad-row strap stubs (same y, x within 1-8 px: overlap); the PD bias
bars run into the G pad frames on both sides (G1 / G2 / G3 + both bars + nodes = one net); DC rail = W2-D pad row.

Ports (local; px positions per instance in the module __main__ printout):
  o_sig   signal input (east input finger on unmirrored copies), facing south at the boundary y
  o_lo    LO input (west input finger on unmirrored copies), facing south
  e_rail_w, e_rail_e   DC rail ends (M2), e_r1..e_r3 rail pad south edges (M3): left for Wave 4
  (S and G pads are wirebond pads: no routed exits.)
Net labels (NET_LABEL): <net_prefix>_pd_o_a / _pd_o_b / _pd_v_a / _pd_v_b (straps + round S pads), <net_prefix>_bias
(G pads, bias bars, nodes), <net_prefix>_rail.

CLI (from scripts/): python -m pic.subsystems.rx_receiver [--no-figures] [--checks]
  writes outputs/subsystems/rx_receiver.gds (test top with the four copies) and one region figure per copy
  outputs/subsystems/receiver_<block label>.png (TE1 / TM1 / TE2 / TM2; micrograph | layout, true geometry).
"""

from __future__ import annotations

import argparse
import math
import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, ROOT, layer, len_px_to_um, px_to_um, um_to_px  # noqa: E402

from pic.cells import active, die_features, pads, passives  # noqa: E402
from pic.cells.xsections import (  # noqa: E402
    CORE_WIDTH_UM,
    KEEPOUT_WIDTH_UM,
    RADIUS_UM,
    TRENCH_WIDTH_UM,
    core_wg,
    trench_wg,
)

DBU = 0.001


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "rx_receiver.yaml").read_text())


def _u(px: float) -> float:
    return round(len_px_to_um(px), 4)


def _loc(pt_px) -> tuple[float, float]:
    """TE1 image px -> local um (origin = TE1 hybrid anchor, y up)."""
    ax, ay = cfg()["ref_anchor_px"]
    return (_u(pt_px[0] - ax), _u(-(pt_px[1] - ay)))


def instance_trans(anchor_px, mirror: bool) -> kdb.DCplxTrans:
    """Placement of a copy: horizontal flip on screen when mirrored, origin at the copy's hybrid anchor."""
    x, y = px_to_um(*anchor_px)
    return kdb.DCplxTrans(1.0, 180.0 if mirror else 0.0, bool(mirror), x, y)


def _abs_to_local(pt_px, inst: dict) -> tuple[float, float]:
    """Absolute image px of a copy -> that copy's local um (inverse instance transform)."""
    p = instance_trans(inst["anchor_px"], inst["mirror"]).inverted() * kdb.DPoint(*px_to_um(*pt_px))
    return (round(p.x, 4), round(p.y, 4))


# --- route geometry -----------------------------------------------------------------------------------------------
def _smooth_points(pts, radii) -> np.ndarray:
    """Polyline with a circular arc of radii[i] at every inner corner i+1 (all um). Raises if arcs do not fit."""
    P = [np.asarray(p, float) for p in pts]
    if len(radii) != len(P) - 2:
        raise ValueError(f"need {len(P) - 2} radii, got {len(radii)}")
    ts, ths = [0.0], []
    for i in range(1, len(P) - 1):
        u1 = (P[i] - P[i - 1]) / np.linalg.norm(P[i] - P[i - 1])
        u2 = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i])
        th = math.atan2(u1[0] * u2[1] - u1[1] * u2[0], float(u1 @ u2))
        ths.append(th)
        ts.append(radii[i - 1] * math.tan(abs(th) / 2))
    ts.append(0.0)
    for i in range(len(P) - 1):
        seg = float(np.linalg.norm(P[i + 1] - P[i]))
        if ts[i] + ts[i + 1] > seg + 1e-6:
            raise ValueError(f"arcs do not fit on segment {i} ({seg:.2f} um < {ts[i] + ts[i + 1]:.2f} um)")
    out = [P[0]]
    for i in range(1, len(P) - 1):
        th, R, t = ths[i - 1], radii[i - 1], ts[i]
        if abs(th) < 1e-9:
            out.append(P[i])
            continue
        u1 = (P[i] - P[i - 1]) / np.linalg.norm(P[i] - P[i - 1])
        a = P[i] - t * u1
        n = np.array([-u1[1], u1[0]]) * math.copysign(1.0, th)
        ctr = a + R * n
        phi0 = math.atan2(a[1] - ctr[1], a[0] - ctr[0])
        k = max(8, int(abs(math.degrees(th)) * 2))
        out += [ctr + R * np.array([math.cos(phi0 + th * j / k), math.sin(phi0 + th * j / k)]) for j in range(k + 1)]
    out.append(P[-1])
    return np.array(out)


@cache
def _dummy_xs() -> gf.CrossSection:
    """Thin dummy core: WG core + narrow DEEP_ETCH band (config dummy_trench_width_px, measured; much narrower than
    the 50 px route band) + FILL_EXCL keep-out."""
    return gf.cross_section.strip(width=CORE_WIDTH_UM, radius=RADIUS_UM, radius_min=1.0, sections=(
        gf.Section(width=_u(cfg()["dummy_trench_width_px"]), layer=layer("DEEP_ETCH"), name="trench", simplify=0.05),
        gf.Section(width=KEEPOUT_WIDTH_UM, layer=layer("FILL_EXCL"), name="keepout", simplify=0.05),))


@gf.cell
def rx_route(points_um: tuple, radii_um: tuple, dummy: bool = False) -> gf.Component:
    """Route along a polyline (um) with circular arcs at the corners, extruded with trench_wg (or the thin dummy
    cross-section). Ports o1 (start) / o2 (end)."""
    pts = _smooth_points(points_um, radii_um)
    c = gf.path.extrude(gf.Path(pts), cross_section=_dummy_xs() if dummy else trench_wg())
    c.info["min_bend_radius"] = float(min(radii_um)) if radii_um else None
    return c


@gf.cell
def pd_input_cap(length_px: float | None = None, corner_radius_px: float | None = None,
                 trench_width_px: float | None = None) -> gf.Component:
    """End of an arriving route at a PD: bare core straight (o1 route side, o2 PD side) under the trench band
    (DEEP_ETCH, trench_width_px wide; default = the trench_wg band) and keep-out (FILL_EXCL), both ending at o2 with
    rounded corners (rectangles + circles)."""
    q = cfg()["pd_cap"]
    L = _u(length_px if length_px is not None else q["length_px"])
    rc = _u(corner_radius_px if corner_radius_px is not None else q["corner_radius_px"])
    tw = TRENCH_WIDTH_UM if trench_width_px is None else _u(trench_width_px)
    c = gf.Component()
    s = c.add_ref(gf.components.straight(length=L, cross_section=core_wg()), name="core")
    c.add_ports(s.ports)
    for lname, w in (("DEEP_ETCH", tw), ("FILL_EXCL", KEEPOUT_WIDTH_UM)):
        r = round(min(rc, w / 2 - 0.01), 3)
        ln = lname.lower()
        a = c.add_ref(gf.components.rectangle(size=(round(L - r, 3), w), layer=layer(lname)), name=f"{ln}_band")
        a.dmove((0, -w / 2))
        b = c.add_ref(gf.components.rectangle(size=(r, round(w - 2 * r, 3)), layer=layer(lname)), name=f"{ln}_end")
        b.dmove((L - r, -w / 2 + r))
        for sy in (1, -1):
            ci = c.add_ref(gf.components.circle(radius=r, layer=layer(lname)),
                           name=f"{ln}_corner_{'p' if sy > 0 else 'n'}")
            ci.dmove((L - r, sy * (w / 2 - r)))
    return c


@gf.cell
def feed_stripes(points_um: tuple, offset_um: float, width_um: float) -> gf.Component:
    """Two contact stripes (VIAC) along a feed polyline (um) at +-offset_um from the core, width_um wide: the
    cross-section variant of the PD feed stretch (no WG: the core is the route's). No ports."""
    xs = gf.CrossSection(sections=(
        gf.Section(width=width_um, offset=offset_um, layer=layer("VIAC"), name="stripe_p"),
        gf.Section(width=width_um, offset=-offset_um, layer=layer("VIAC"), name="stripe_n")))
    c = gf.path.extrude(gf.Path(np.asarray(points_um)), cross_section=xs)
    c.ports.clear()
    return c


@gf.cell
def feed_trench(points_um: tuple, width_um: float) -> gf.Component:
    """Wide trench band (DEEP_ETCH) along a feed polyline (um), width_um wide, over the route's own band. No ports."""
    xs = gf.CrossSection(sections=(gf.Section(width=width_um, layer=layer("DEEP_ETCH"), name="trench"),))
    c = gf.path.extrude(gf.Path(np.asarray(points_um)), cross_section=xs)
    c.ports.clear()
    return c


@gf.cell
def pd_feed_head(offset_um: float, stripe_w_um: float, stripe_y_um: tuple, t_y_um: tuple, arm_y_um: tuple,
                 t_w_um: float, reach_um: float) -> gf.Component:
    """North end of a contacted PD feed (local: origin = feed axis at the PD input port line, +y = south along the
    feed): the two stripes over stripe_y_um (inside the band end cap, where the route's stripes do not reach) and the
    gold T contacts on both stripes reaching +-reach_um (the
    'bow-tie' seen at y ~3060-3095). No ports."""
    c = gf.Component()
    for sg in (-1, 1):
        x = sg * offset_um
        a, b = stripe_y_um
        c.add_polygon([(x - stripe_w_um / 2, a), (x + stripe_w_um / 2, a), (x + stripe_w_um / 2, b),
                       (x - stripe_w_um / 2, b)], layer=layer("VIAC"))
        r = kdb.Region(kdb.DBox(x - t_w_um / 2, t_y_um[0], x + t_w_um / 2, t_y_um[1]).to_itype(DBU))
        r += kdb.Region(kdb.DBox(min(x, sg * reach_um), arm_y_um[0], max(x, sg * reach_um), arm_y_um[1])
                        .to_itype(DBU))
        c.add_polygon(r.merged(), layer=layer("M3"))
    return c


def _cut_y(P: np.ndarray, y_lo: float, y_hi: float) -> np.ndarray:
    """Part of a polyline (um) with y in [y_lo, y_hi] (the feed runs monotonically in y there)."""
    out = []
    for a, b in zip(P[:-1], P[1:], strict=True):
        for q in (a, b):
            if y_lo - 1e-9 <= q[1] <= y_hi + 1e-9:
                out.append(q)
        for yc in (y_lo, y_hi):
            if (a[1] - yc) * (b[1] - yc) < 0:
                t = (yc - a[1]) / (b[1] - a[1])
                out.append(a + t * (b - a))
    if not out:
        return np.zeros((0, 2))
    Q = np.array(out)
    Q = Q[np.argsort(-Q[:, 1])] if P[0][1] > P[-1][1] else Q[np.argsort(Q[:, 1])]
    keep = np.concatenate([[True], np.hypot(*np.diff(Q, axis=0).T) > 1e-4])
    return np.round(Q[keep], 4)


def _laser_frame_local(laser_id: str, instance: str) -> kdb.Region:
    """ISO_TRENCH of LO laser `laser_id` (W3-B dbr_laser instance, placed as W3-B places it) in the local frame of
    receiver copy `instance` (integer region, dbu 1 nm)."""
    from pic.subsystems import dbr_laser

    d = dbr_laser.cfg()["instances"][laser_id]
    cell = dbr_laser.instance_cell(laser_id)
    reg = kdb.Region(cell.begin_shapes_rec(cell.kcl.layer(*layer("ISO_TRENCH"))))
    q = cfg()["instances"][instance]
    t = instance_trans(q["anchor_px"], q["mirror"]).inverted() * dbr_laser.instance_trans(d["anchor_px"], d["mirror"])
    return reg.transformed(t.to_itrans(DBU)).merged()


@gf.cell
def rx_channel_frame(points_um: tuple, ring_um: float, instance: str | None = None) -> gf.Component:
    """RX channel trench frame: W2-E iso_trench_outline along a closed outer polygon (um), ring inside it. With
    `instance` whose config entry names frame_yield_to (an LO laser), the parts of the ring under that laser's
    frame are left to the laser (each wall drawn once), and remnant slivers thinner than frame.min_remnant_px that
    touch the laser frame are dropped."""
    f = die_features.iso_trench_outline(points_um, ring_um, inward=True)
    lid = cfg()["instances"][instance].get("frame_yield_to") if instance else None
    if not lid:
        return f
    lay = layer("ISO_TRENCH")
    ring = kdb.Region(f.begin_shapes_rec(f.kcl.layer(*lay))).merged()
    lz = _laser_frame_local(lid, instance)
    rem = (ring - lz).merged()
    d = round(_u(cfg()["frame"]["min_remnant_px"]) / 2 / DBU)
    thin = (rem - rem.sized(-d).sized(d)).merged()
    c = gf.Component()
    c.add_polygon((rem - thin.interacting(lz.sized(2))).merged(), layer=lay)
    return c


def _frame_outer_um() -> tuple[tuple[float, float], ...]:
    """Outer polygon of the frame ring = measured centre line grown by half the ring width."""
    f = cfg()["frame"]
    poly = kdb.DPolygon([kdb.DPoint(*_loc(p)) for p in f["centerline_px"]])
    reg = kdb.Region(poly.to_itype(DBU)).sized(round(_u(f["ring_px"]) / 2 / DBU))
    hull = next(iter(reg.each())).each_point_hull()
    return tuple((round(p.x * DBU, 3), round(p.y * DBU, 3)) for p in hull)


def _feed_contacts(c: gf.Component, name: str, P: np.ndarray, pd_port) -> None:
    """Contacted PD feed (audit 1A M6): stripes along the route between the cap and the measured south end, the T
    contacts near the PD and the gold foot at the south end (one stripe per feed, direction from config
    pd_feed.bottom_contact.foot_dir: outer pair outward on the outer stripes, V pair inward on the inner stripes)."""
    f = cfg()["pd_feed"]
    off, w = _u(f["stripe_offset_px"]), _u(f["stripe_w_px"])
    y_n, y_s = f["y_px"]
    y_hi = P[-1][1]  # cap start (route end), local um
    y_lo = _loc((0, y_s))[1]
    seg = _cut_y(P, y_lo, y_hi)
    c.add_ref(feed_trench(tuple(map(tuple, seg.tolist())), _u(f["trench_w_px"])), name=f"feedtrench_{name[4:]}")
    c.add_ref(feed_stripes(tuple(map(tuple, seg.tolist())), off, w), name=f"stripes_{name[4:]}")
    py = pd_port.dcenter[1]  # PD input port line (cap end), local um
    tc = f["top_contact"]
    along = [(py - _loc((0, v))[1]) for v in tc["y_px"]]  # +: south of the input line
    arm = [(py - _loc((0, v))[1]) for v in tc["arm_y_px"]]
    sy = (round(py - _loc((0, y_n))[1], 4), round(py - y_hi, 4))
    head = pd_feed_head(off, w, sy, tuple(round(v, 4) for v in along),
                        tuple(round(v, 4) for v in arm), _u(tc["w_px"]), _u(tc["reach_px"]))
    h = c.add_ref(head, name=f"feedhead_{name[4:]}")
    h.dcplx_trans = kdb.DCplxTrans(1.0, 0.0, True, pd_port.dcenter[0], py)  # mirror: +y local -> screen south
    bc = f["bottom_contact"]
    y0, y1 = (_loc((0, v))[1] for v in bc["y_px"])
    ym = (y0 + y1) / 2
    k = int(np.argmin(np.abs(P[:, 1] - ym)))
    xm = float(P[k][0])
    sg = int(bc["foot_dir"][name])  # screen direction of the foot (config): outer pair outward, V pair inward
    xs_, xr = xm + sg * off, xm + sg * _u(bc["reach_px"])
    c.add_polygon(kdb.DPolygon(kdb.DBox(min(xs_, xr), min(y0, y1), max(xs_, xr), max(y0, y1))), layer=layer("M3"))


# --- the subsystem ------------------------------------------------------------------------------------------------
@gf.cell(check_instances=False)  # the dummy3 curl hangs off a diagonal route end (non-Manhattan instance)
def ss_rx_receiver(instance: str = "rxsig_te1", net_prefix: str | None = None, with_text: bool = True,
                   with_frame: bool = True) -> gf.Component:
    """Coherent receiver (hybrid + 2 balanced PD pairs + RF pad row + dummies + frame + labels) for one copy.
    instance: key of config `instances` (per-copy pad-row anchor, label text / position, mirror flag for text).
    net_prefix: NET_LABEL prefix (default = instance). Ports: see module docstring."""
    q = cfg()
    inst = q["instances"][instance]
    net = net_prefix or instance
    c = gf.Component()

    # hybrid
    hyb = c.add_ref(passives.hybrid_90_two_section(in_used=tuple(q["hybrid"]["in_used"])), name="hyb")
    hyb.dcplx_trans = kdb.DCplxTrans(1.0, 90.0, False, 0.0, 0.0)

    # input stubs -> boundary ports
    yb = _loc((0, q["inputs"]["boundary_y_px"]))[1]
    for pname, nm in (("o1", "sig"), ("o2", "lo")):
        hp = hyb.ports[pname]
        L = round(hp.dcenter[1] - yb, 3)
        dx = 0.0
        if nm == "sig" and inst.get("sig_x_px") is not None:  # measured guide x at the boundary: S-bend stub
            dx = round(_abs_to_local((inst["sig_x_px"], q["inputs"]["boundary_y_px"]), inst)[0] - hp.dcenter[0], 3)
        if abs(dx) < 0.001:
            s = c.add_ref(gf.components.straight(length=L, cross_section=trench_wg()), name=f"in_{nm}")
            s.connect("o1", hp)
        else:  # bend_s offset is to the left of travel; the stub travels south (local -y), so left = local +x
            s = c.add_ref(gf.components.bend_s(size=(L, dx), cross_section=trench_wg()), name=f"in_{nm}")
            s.connect("o1", hp)
            if abs(s.ports["o2"].dcenter[0] - (hp.dcenter[0] + dx)) > 0.002:
                raise ValueError(f"in_{nm} S-bend lands at x {s.ports['o2'].dcenter[0]:.3f}, expected "
                                 f"{hp.dcenter[0] + dx:.3f}")
        c.add_port(f"o_{nm}", port=s.ports["o2"])

    # PD pairs
    pd_cell = active.rx_pd_balanced_pair()  # W2-C defaults (strap_top 417, hbar_half_len 150 since the cleanup pass)
    bpd = {}
    for k in ("o", "v"):
        r = c.add_ref(pd_cell, name=f"bpd_{k}")
        r.dcplx_trans = kdb.DCplxTrans(1.0, 90.0, False, 0.0, 0.0)
        tx, ty = _loc(q["pd_pairs"][k]["o1_px"])
        px_, py_ = r.ports["o1"].dcenter
        r.dmove((tx - px_, ty - py_))
        bpd[k] = r
        # ring dot on the central bar axis above the pair (config pd_dot; identity assumed = fill-dot construction)
        dot = c.add_ref(die_features.fill_dot(), name=f"pd_dot_{k}")
        dot.dmove(((r.ports["o1"].dcenter[0] + r.ports["o2"].dcenter[0]) / 2, _loc((0, q["pd_dot"]["y_px"]))[1]))

    # caps at the PD inputs and output routes
    targets = {"out_o1": bpd["o"].ports["o1"], "out_o2": bpd["o"].ports["o2"],
               "out_v1": bpd["v"].ports["o1"], "out_v2": bpd["v"].ports["o2"]}
    for name, d in q["routes"].items():
        cap = c.add_ref(pd_input_cap(trench_width_px=q["pd_feed"]["trench_w_px"]), name=f"cap_{name[4:]}")
        cap.connect("o2", targets[name])
        start = hyb.ports[d["port"]].dcenter
        corners = [_loc(p) for p in d["points_px"][1:]]
        end = cap.ports["o1"].dcenter
        corners[-1] = (round(end[0], 4), corners[-1][1])  # last corner on the PD axis
        pts = (tuple(start), *corners, tuple(end))
        pts = tuple((round(x, 4), round(y, 4)) for x, y in pts)
        radii = tuple(_u(r) for r in d["radii_px"])
        c.add_ref(rx_route(pts, radii), name=name)
        _feed_contacts(c, name, _smooth_points(pts, radii), targets[name])

    # dummies: thin cores + curls
    for name, d in q["dummies"].items():
        start = hyb.ports[d["port"]].dcenter
        pts = (tuple(round(v, 4) for v in start), *[_loc(p) for p in d["points_px"][1:]])
        rt = c.add_ref(rx_route(pts, tuple(_u(r) for r in d["radii_px"]), dummy=True), name=name)
        cu = d["curl"]
        term = c.add_ref(passives.curl_terminator("long_curl", straight_length_px=0.0,
                                                  radii_px=tuple(cu["radii_px"]), angles_deg=tuple(cu["angles_deg"]),
                                                  turn=int(cu["turn"]), trench=True,
                                                  trench_width_px=q["dummy_trench_width_px"]), name=f"curl{name[-1]}")
        term.connect("o1", rt.ports["o2"])

    # pad row at the W2-D measured anchor of this copy
    pi = pads.cfg()["pad_row_rx_rf"]["instances"][instance]
    pr = c.add_ref(pads.pad_row_rx_rf(), name="pads")
    pr.dcplx_trans = (instance_trans(inst["anchor_px"], inst["mirror"]).inverted()
                      * instance_trans(pi["anchor_px"], pi["mirror"]))
    for p in ("e_rail_w", "e_rail_e", "e_r1", "e_r2", "e_r3"):
        c.add_port(p, port=pr.ports[p])

    # net labels (metal short check)
    pads.net_label_ports(c, pr.ports, {"e_s1": f"{net}_pd_o_a", "e_s2": f"{net}_pd_o_b", "e_s3": f"{net}_pd_v_a",
                                       "e_s4": f"{net}_pd_v_b", "e_g1": f"{net}_bias", "e_g3": f"{net}_bias",
                                       "e_rail_w": f"{net}_rail"})
    for k in ("o", "v"):
        pads.net_label_ports(c, bpd[k].ports, {"e_bias1": f"{net}_bias"})

    # channel trench frame
    if with_frame:
        c.add_ref(rx_channel_frame(_frame_outer_um(), _u(q["frame"]["ring_px"]), instance), name="frame")

    # text: reads normally after the copy's mirror (die_features.add_label convention)
    if with_text:
        bl, pl = q["block_label"], q["pad_label"]
        die_features.add_label(c, inst["label"], _abs_to_local(inst["label_px"], inst), height_px=bl["height_px"],
                               parent_mirror=bool(inst["mirror"]), name="label", width_px=bl["width_px"],
                               pitch_px=bl["pitch_px"], stroke_px=bl["stroke_px"])
        for i, (txt, x, y) in enumerate(inst.get("pad_labels") or []):
            die_features.add_label(c, txt, _abs_to_local((x, y), inst), height_px=pl["height_px"],
                                   parent_mirror=bool(inst["mirror"]), name=f"plabel{i + 1}",
                                   width_px=pl["width_px"], pitch_px=pl["pitch_px"], stroke_px=pl["stroke_px"])
    c.info["instance"] = instance
    return c


# --- test top, figures, checks -------------------------------------------------------------------------------------
def placed_top(names=None) -> gf.Component:
    """Test top `rx_receiver_test`: every copy (or `names`) at its measured transform, instance name = copy id."""
    q = cfg()
    top = gf.Component("rx_receiver_test")
    for name, inst in q["instances"].items():
        if names and name not in names:
            continue
        r = top.add_ref(ss_rx_receiver(name), name=name)
        r.dcplx_trans = instance_trans(inst["anchor_px"], inst["mirror"])
        for p in r.ports:
            top.add_port(f"{name}_{p.name}", port=p)
    return top


def instance_bbox_px(name: str, pad: float = 60) -> tuple[int, int, int, int]:
    """Image px window of one placed copy (its bbox + pad)."""
    q = cfg()
    inst = q["instances"][name]
    b = ss_rx_receiver(name).dbbox().transformed(instance_trans(inst["anchor_px"], inst["mirror"]))
    x0, y0 = um_to_px(b.left, b.top)
    x1, y1 = um_to_px(b.right, b.bottom)
    return (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad))


def port_table(top: gf.Component) -> list[str]:
    rows = []
    for p in top.ports:
        x, y = um_to_px(*p.center)
        rows.append(f"{p.name:22s} px ({x:8.1f}, {y:8.1f}) orient {p.orientation:5.0f}")
    return rows


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--checks", action="store_true", help="run harness checks on the written GDS")
    ap.add_argument("--scale", type=float, default=0.35, help="region figure scale (output px per image px)")
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = placed_top()
    gds = out / "rx_receiver.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"gds -> {gds}")
    for row in port_table(top):
        print("  ", row)
    if not a.no_figures:
        from roi_figure import roi_figure

        for name in cfg()["instances"]:
            label = cfg()["instances"][name]["label"]
            roi_figure(top, instance_bbox_px(name), a.scale, out / f"receiver_{label}.png")
    if a.checks:
        import checks

        checks.run(checks.load(gds))


if __name__ == "__main__":
    main()
