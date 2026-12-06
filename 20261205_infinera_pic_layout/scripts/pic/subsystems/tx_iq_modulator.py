"""W3-A TX nested IQ modulator subsystem `ss_tx_iq_modulator` (owner: W3-A). Parameters: config/tx_iq_modulator.yaml.

One parametric cell serves the four TX IQ modulators: tx1_te / tx2_te (translations) and tx1_tm / tx2_tm (the same
cell built with variant="tm" and placed mirrored about the laser axis). Cell origin = laser axis x of the TE block and
the RF pad-row y (G2 opening centre). Config positions are image px on the reference instance tx2_te.

Chain (TE, light flow): o_in -> mmi2x2_tapered_split (J dummy) -> 2 x y_junction adiabatic_split -> 4 arms up the east
side of the U -> tw_mzm_4lane (lanes I1 I2 Q2 Q1 north -> south) under pad_row_gssgssg -> 4 arms down the west side
-> amp_tuner (+ pad_rect amp_tuner pads) -> heater_contact_array iq_phase -> y_junction merge (I, Q) -> y_junction tap
(I, Q; branches to mpd_waveguide IM / QM + curl_terminator hooks) -> y_junction merge (IQ) -> y_junction tap (CPD
branch to mpd_waveguide + hook) -> inp_coupon_section soa -> o_out.
Routes: trench_wg fillet paths (straight segments + circular arcs of the configured radius) between device ports.
Metal inside the cell: RF joints pad row <-> TW feeds (VIA2 stacks), U-bundle ground field (M3 + PADOPEN window, WG
keep-out cut out) bridged to the pad-row field, heater leads (M2) to their pads and the common heater pad, monitor-PD
and SOA leads (M3) to their pads.

Ports (cell frame; per-instance px positions printed by `python -m pic.subsystems.tx_iq_modulator`):
  o_in   MMI feed input (from the laser north end on TE / the south loop on TM), facing south
  o_out  SOA output, facing south (facet route = chip level)
  e_t1..e_t4        TW electrode termination ends (lanes I1, I2, Q2, Q1 on TE), M1
  e_amp_<arm>_w     amplitude-tuner west contact stubs (lead to the west field / buses), M2
  e_bus_<arm>       (none drawn; the west buses at y ~4385 / 4450 / 4510 come from die-edge pads: Wave 4)
TM: arm names swap I <-> Q on screen order (TE W->E I1 I2 Q2 Q1, TM I2 I1 Q1 Q2) because the instance is mirrored.

CLI (run from scripts/):  python -m pic.subsystems.tx_iq_modulator [--no-figures] [--no-checks]
  writes outputs/subsystems/tx_iq_modulator.gds (test top with all four instances) and one region figure per
  instance outputs/subsystems/iq_modulator_<TE1|TM1|TE2|TM2>.png (micrograph | layout, true geometry).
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

from pic.cells import active, die_features, modulator, pads, passives
from pic.cells.xsections import trench_wg

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from checks import net_label  # noqa: E402
from geom import CONFIG, ROOT, layer, len_px_to_um, px_to_um, um_to_px  # noqa: E402

ARMS = ("I1", "I2", "Q2", "Q1")
TW_WEST = {"I1": "o4", "I2": "o3", "Q2": "o2", "Q1": "o1"}  # tw_mzm_4lane west lane ends (lane 1..4 = I1..Q1)


@cache
def cfg() -> dict:
    """config/tx_iq_modulator.yaml as a dict (cached)."""
    return yaml.safe_load((CONFIG / "tx_iq_modulator.yaml").read_text())


def _u(px: float) -> float:
    return round(len_px_to_um(px), 4)


def _loc(p) -> tuple[float, float]:
    """Reference-instance image px -> cell-frame um (origin = frame.ref_origin_px, y up)."""
    ox, oy = cfg()["frame"]["ref_origin_px"]
    return _u(p[0] - ox), _u(oy - p[1])


def _place(c: gf.Component, cell: gf.Component, name: str, anchor_px, rotation: float = 0.0,
           mirror: bool = False):
    """Instance of `cell` with its origin on anchor_px (rotation / mirror as harness render.place)."""
    r = c.add_ref(cell, name=name)
    x, y = _loc(anchor_px)
    r.dcplx_trans = kdb.DCplxTrans(1.0, rotation, mirror, x, y)
    return r


# --- fillet routes -------------------------------------------------------------------------------------------
def _fillet(pts: np.ndarray, radii: list[float], step_deg: float = 0.5) -> tuple[np.ndarray, float, float]:
    """Polyline with circular arcs of radius radii[i] at every interior corner. Returns sampled points (um) and the
    start / end angles (deg). Raises if two arcs do not fit on a segment."""
    d = np.diff(pts, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    u = d / seg[:, None]
    ang = np.arctan2(u[:, 1], u[:, 0])
    turns = [(ang[i] - ang[i - 1] + math.pi) % (2 * math.pi) - math.pi for i in range(1, len(pts) - 1)]
    tang = [r * math.tan(abs(t) / 2) for r, t in zip(radii, turns, strict=True)]
    for i in range(len(seg)):
        need = (tang[i - 1] if i > 0 else 0.0) + (tang[i] if i < len(tang) else 0.0)
        if seg[i] + 1e-6 < need:
            raise ValueError(f"fillet: segment {i} length {seg[i]:.2f} um < arcs {need:.2f} um (points {pts.tolist()})")
    out = [pts[0]]
    for i, (r, t, tl) in enumerate(zip(radii, turns, tang, strict=True), start=1):
        if abs(t) < 1e-9:
            continue
        a = pts[i] - u[i - 1] * tl
        nrm = np.array([-u[i - 1][1], u[i - 1][0]]) * math.copysign(1.0, t)
        cen = a + nrm * r
        a0 = math.atan2(*(a - cen)[::-1])
        n = max(2, math.ceil(abs(math.degrees(t)) / step_deg))
        for k in range(n + 1):
            th = a0 + t * k / n
            out.append(cen + r * np.array([math.cos(th), math.sin(th)]))
    out.append(pts[-1])
    keep = [out[0]]
    for p in out[1:]:
        if np.hypot(*(p - keep[-1])) > 1e-4:
            keep.append(p)
    return np.array(keep), math.degrees(ang[0]), math.degrees(ang[-1])


def _rounded_outline(pts: list[tuple[float, float]], radii: list[float]) -> np.ndarray:
    """Closed polygon (um) with a circular fillet of radii[i] at vertex i (0 = sharp corner); uses _fillet on the
    loop opened at a sharp vertex."""
    k = next(i for i, r in enumerate(radii) if r == 0)
    loop = pts[k:] + pts[:k] + [pts[k]]
    rad = radii[k + 1:] + radii[:k]
    out, _, _ = _fillet(np.asarray(loop, float), rad)
    return out[:-1]


@gf.cell
def wg_route(points: tuple[tuple[float, float], ...], radii: tuple[float, ...] = (), trench: bool = True
             ) -> gf.Component:
    """Waveguide route along `points` (um) with circular arcs of `radii` (um, one per interior corner), extruded with
    the shared trench_wg cross-section. Ports o1 (start), o2 (end)."""
    p, a0, a1 = _fillet(np.asarray(points, float), list(radii))
    path = gf.Path(p)
    path.start_angle, path.end_angle = a0, a1
    c = gf.path.extrude(path, cross_section=trench_wg(trench=trench))  # geometry in this named cell, no child
    if radii:
        c.info["radius"] = round(min(radii), 3)
        c.info["min_bend_radius"] = round(min(radii), 3)
    return c


def _axis(port) -> tuple[np.ndarray, np.ndarray]:
    a = math.radians(port.orientation)
    return np.array(port.center, float), np.array([math.cos(a), math.sin(a)])


def _intersect(p, d, q, e) -> np.ndarray:
    m = np.array([d, -e]).T
    t, _ = np.linalg.solve(m, q - p)
    return p + t * d


def _route(c: gf.Component, name: str, p1, p2, corners_px, radius_px) -> None:
    """trench_wg fillet route from port p1 to port p2 through corners (ref px or 'auto')."""
    s, ds = _axis(p1)
    e, de = _axis(p2)
    cs = [_intersect(s, ds, e, de) if k == "auto" else np.array(_loc(k)) for k in corners_px]
    if cs:
        cs[0] = s + ds * float(np.dot(cs[0] - s, ds))
        cs[-1] = e + de * float(np.dot(cs[-1] - e, de))
    pts = [s, *cs, e]
    rad = radius_px if isinstance(radius_px, list) else [radius_px] * len(cs)
    pts_t = tuple((round(float(x), 4), round(float(y), 4)) for x, y in pts)
    try:
        cell = wg_route(pts_t, tuple(_u(r) for r in rad[:len(cs)]))
    except ValueError as err:
        raise ValueError(f"route {name}: {err}") from None
    c.add_ref(cell, name=name)


# --- metal helpers -------------------------------------------------------------------------------------------
@gf.cell
def via_joint(w_um: float, h_um: float, lower: str = "M2", upper: str = "M3", via: str = "VIA2",
              via_um: float | None = None, pitch_um: float | None = None) -> gf.Component:
    """Rectangular lower + upper metal block with a via array (joins an M2 line to an M3 line). Origin = centre.
    via_um / pitch_um default to config via_joint (via cut size and pitch)."""
    vc = cfg()["via_joint"]
    via_um = vc["via_um"] if via_um is None else via_um
    pitch_um = vc["pitch_um"] if pitch_um is None else pitch_um
    c = gf.Component()
    for lay in (lower, upper):
        c.add_polygon([(-w_um / 2, -h_um / 2), (w_um / 2, -h_um / 2), (w_um / 2, h_um / 2), (-w_um / 2, h_um / 2)],
                      layer=layer(lay))
    nx, ny = max(1, int((w_um - via_um) // pitch_um)), max(1, int((h_um - via_um) // pitch_um))
    for i in range(nx):
        for j in range(ny):
            x, y = (i - (nx - 1) / 2) * pitch_um, (j - (ny - 1) / 2) * pitch_um
            c.add_polygon([(x - via_um / 2, y - via_um / 2), (x + via_um / 2, y - via_um / 2),
                           (x + via_um / 2, y + via_um / 2), (x - via_um / 2, y + via_um / 2)], layer=layer(via))
    return c


@gf.cell
def metal_lead(points: tuple[tuple[float, float], ...], width_um: float, lay: str = "M2") -> gf.Component:
    """Metal polyline (um) of constant width on `lay`; ports e1 (start), e2 (end)."""
    xs = gf.cross_section.cross_section(width=width_um, layer=layer(lay), port_names=("e1", "e2"),
                                        port_types=("electrical", "electrical"))
    return gf.path.extrude(gf.Path(np.asarray(points, float)), cross_section=xs)  # geometry in this named cell


# --- the subsystem -------------------------------------------------------------------------------------------
def _pad_cfg(variant: str) -> dict:
    q = cfg()
    p = {k: dict(v) for k, v in q["pads"].items()}
    if variant == "tm":
        p.update({k: dict(v) for k, v in q["tm_overrides"]["pads"].items()})
    return p


def _tabs(tabs: list[dict]) -> tuple:
    return tuple(tuple(sorted(t.items())) for t in tabs)


@gf.cell(check_instances=False)
def ss_tx_iq_modulator(variant: str = "te", net_prefix: str = "") -> gf.Component:
    """TX nested IQ modulator (see module docstring). variant: 'te' or 'tm' (TM pad-stack offsets and SOA tab; the
    TM instance is placed mirrored). net_prefix: prepended to every NET_LABEL (e.g. 'tx1_te_') so the labels stay
    unique per instance for the metal check."""
    q = cfg()
    dv = q["devices"]
    c = gf.Component()
    R: dict[str, object] = {}

    # optical devices
    ring_open = q["tm_overrides"]["pad_rf"]["ring_east_open_px"] if variant == "tm" else None
    R["pad_rf"] = _place(c, pads.pad_row_gssgssg(ring_east_open_px=ring_open), "pad_rf", dv["pad_rf"]["anchor_px"])
    R["tw"] = _place(c, modulator.tw_mzm_4lane(), "tw", dv["tw"]["anchor_px"], dv["tw"]["rotation"])
    R["mmi"] = _place(c, passives.mmi2x2_tapered_split(), "mmi", dv["mmi"]["anchor_px"], dv["mmi"]["rotation"])
    for k in ("spl_q", "spl_i"):
        R[k] = _place(c, passives.y_junction("adiabatic_split"), k, dv[k]["anchor_px"], dv[k]["rotation"])
    for i, arm in enumerate(ARMS):
        amp = modulator.amp_tuner(tab_west=dv.get("amp_tab_west", {}).get(arm))
        R[f"amp_{arm}"] = _place(c, amp, f"amp_{arm}", (dv["amp_x_px"][i], dv["amp_y_px"]), 90)
        R[f"pad_{arm.lower()}a"] = _place(c, pads.pad_rect_preset("amp_tuner"), f"pad_{arm.lower()}a",
                                          (dv["amp_pad_x_px"][i], dv["amp_pad_y_px"]))
        side = dv.get("heater_e1_side", {}).get(arm)
        R[f"ph_{arm}"] = _place(c, modulator.heater_contact_array("iq_phase", e1_side=side), f"ph_{arm}",
                                (dv["heater_x_px"][i], dv["heater_y_px"]), 90)
    merge = passives.y_junction("merge", arm_angle_deg=dv["comb_arm_angle_deg"])
    for k in ("comb_i", "comb_q"):
        R[k] = _place(c, merge, k, dv[k]["anchor_px"], dv[k]["rotation"])
    R["comb_iq"] = _place(c, passives.y_junction("merge"), "comb_iq", dv["comb_iq"]["anchor_px"], 90)
    R["tap_i"] = _place(c, passives.y_junction("tap"), "tap_i", dv["tap_i"]["anchor_px"], 270, dv["tap_i"]["mirror"])
    tq = dv["tap_q"]
    R["tap_q"] = _place(c, passives.y_junction("tap", arm_angle_deg=tq["branch_angle_deg"],
                                               through_angle_deg=tq["through_angle_deg"]), "tap_q",
                        tq["anchor_px"], tq["rotation"], tq["mirror"])
    tc = dv["tap_c"]
    R["tap_c"] = _place(c, passives.y_junction("tap", through_radius_px=tc["through_len_px"], through_angle_deg=0,
                                               arm_radius_px=tc.get("branch_radius_px"),
                                               arm_angle_deg=tc.get("branch_angle_deg")), "tap_c",
                        tc["anchor_px"], 270, tc["mirror"])
    for k in ("mpd_im", "mpd_qm", "mpd_cpd"):
        d = dv[k]
        R[k] = _place(c, active.mpd_waveguide(gnd_sides=tuple(d["gnd_sides"]), tabs=_tabs(d["tabs"])), k,
                      d["o1_px"], -90)
        h = c.add_ref(passives.curl_terminator("hook", turn=int(d["hook_turn"]),
                                               straight_length_px=d.get("hook_straight_px"),
                                               trench_width_px=d.get("hook_trench_px")), name=f"hook_{k[4:]}")
        h.connect("o1", R[k].ports["o2"])
    tab = q["tm_overrides"]["soa_tab"] if variant == "tm" else dv["soa"]["tab"]
    R["soa"] = _place(c, active.inp_coupon_section("soa", tabs=_tabs([tab])), "soa", dv["soa"]["o1_px"], -90)

    # pads
    pc = _pad_cfg(variant)
    for k, p in pc.items():
        R[f"pad_{k}"] = _place(c, pads.pad_rect(size_px=tuple(p["size_px"])), f"pad_{k}", p["centre_px"])

    # optical routes
    def port(spec: str):
        dev, pn = spec.split(".")
        return R[dev].ports[pn]

    for name, r in q["routes"].items():
        _route(c, name, port(r["from"]), port(r["to"]), r["corners_px"], r.get("radius_px", 0))

    # RF joints: VIA2 square at each TW feed top (M2, measured kink), where the pad-row S tail (M3) arrives
    vj = _u(q["rf"]["via_px"])
    for sp, tp in q["rf"]["pairs"]:
        j = c.add_ref(via_joint(vj, vj), name=f"rf_joint_{sp}")
        j.dmove(tuple(R["tw"].ports[tp].center))

    _leads(c, R, variant)
    _fields(c, variant, net_prefix)

    # exported ports
    c.add_port("o_in", port=R["mmi"].ports["o1"])
    c.add_port("o_out", port=R["soa"].ports["o2"])
    for i in range(1, 5):
        c.add_port(f"e_t{i}", port=R["tw"].ports[f"e_t{i}"])
    for arm in ARMS:
        c.add_port(f"e_amp_{arm}_w", port=R[f"amp_{arm}"].ports["e2"])
    _net_labels(c, R, net_prefix)
    _amp_tab_joints(c, R, net_prefix)
    _text_labels(c, variant)
    c.info["variant"] = variant
    return c


def _region(c: gf.Component, name: str, insts=None) -> kdb.Region:
    """Merged region (dbu, cell frame) of layer `name` over the given instances (default: all) of `c`."""
    li = c.kcl.layer(*layer(name))
    r = kdb.Region()
    for inst in insts if insts is not None else c.insts:
        r += kdb.Region(inst.cell.kdb_cell.begin_shapes_rec(li)).transformed(inst.dcplx_trans.to_itrans(c.kcl.dbu))
    return r.merged()


def _keepouts(c: gf.Component) -> kdb.Region:
    """Measured field openings without a device (config field_keepouts_px: rects [x0, y0, x1, y1] and paths
    {points_px, width_px}, ref px, both variants). Returned at the measured size (field cut); also drawn on FILL_EXCL
    shrunk by the field clearance, so the fill pass keeps out and the clearance growth is not applied twice."""
    q = cfg()
    dbu = c.kcl.dbu
    reg = kdb.Region()
    for k in q.get("field_keepouts_px", {}).values():
        if "rect" in k:
            x0, y0, x1, y1 = k["rect"]
            reg.insert(kdb.DBox(*_loc((x0, y1)), *_loc((x1, y0))).to_itype(dbu))
        else:
            pts = [kdb.DPoint(*_loc(p)) for p in k["points_px"]]
            w = _u(k["width_px"])
            reg.insert(kdb.DPath(pts, w, w / 2, w / 2).polygon().to_itype(dbu))
    reg.merge()
    cl = round(_u(q["field_clearance_px"]) / dbu)
    c.shapes(c.kcl.layer(*layer("FILL_EXCL"))).insert(reg.sized(-cl))
    return reg


def _fields(c: gf.Component, variant: str = "te", prefix: str = "") -> None:
    """Gold fields (config `fields`, keys replaced per field by `tm_overrides.fields` on the tm variant): outline minus
    the WG keep-out (grown by the field clearance) and the leads (grown by the lead clearance) minus the measured field
    keep-outs minus the framed pads' M3 grown by the measured pad gap (square, like the frame) minus the other openings
    (electrodes, RF row) grown by the frame cut (pads in `keep` stay joined: matched by instance name), without islands
    narrower than field_min_width_px, plus the optional bridge strip; the pale window goes on PADOPEN. A field with
    `net` and `label_px` gets a NET_LABEL <prefix><net> bound to M3 there (same name as the pad label: a missing join =
    split)."""
    q = cfg()
    fields = {k: dict(v) for k, v in q["fields"].items()}
    if variant == "tm":
        for k, v in q["tm_overrides"].get("fields", {}).items():
            fields[k].update(v)
    dbu = c.kcl.dbu
    cl, fc = round(_u(q["field_clearance_px"]) / dbu), round(_u(q["field_frame_cut_px"]) / dbu)
    lc = round(_u(q["lead_clearance_px"]) / dbu)
    leads = [i for i in c.insts if i.name.startswith("lead_")]
    tonly = set(q.get("field_cut_trench_only", []))  # instances cut by their trench band, not their keep-out
    base_cut = (_region(c, "FILL_EXCL", [i for i in c.insts if i.name not in tonly]).sized(cl)
                + _region(c, "DEEP_ETCH", [i for i in c.insts if i.name in tonly]).sized(cl)
                + _region(c, "M3", leads).sized(lc) + _region(c, "M2", leads).sized(lc))
    base_cut += _keepouts(c)
    gaps = q["field_pad_gap_px"]
    framed = {f"pad_{k}" for k in _pad_cfg(variant)} | {f"pad_{a.lower()}a" for a in ARMS}

    def poly(pts_px) -> kdb.Region:
        return kdb.Region(kdb.DPolygon([kdb.DPoint(*_loc(p)) for p in pts_px]).to_itype(dbu))

    def pad_cut(inst) -> kdb.Region:
        g = gaps["amp_tuner"] if inst.name.endswith("a") and inst.name[4:-1] in {a.lower() for a in ARMS} \
            else gaps["default"]
        return _region(c, "M3", [inst]).sized(round(_u(g) / dbu))

    for f in fields.values():
        keep = {f"pad_{k}" for k in f.get("keep", [])}  # by name: instance wrappers do not compare equal
        opened = [i for i in c.insts if i.name not in keep and not i.name.startswith("lead_")]
        cut = base_cut + _region(c, "PADOPEN", [i for i in opened if i.name not in framed]).sized(fc)
        for i in opened:
            if i.name in framed:
                cut += pad_cut(i)
        field = (poly(f["outline_px"]) - cut).merged()
        mw = round(_u(q.get("field_min_width_px", 0)) / dbu)
        field = kdb.Region([pg for pg in field.each() if min(pg.bbox().width(), pg.bbox().height()) >= mw])
        if "bridge_px" in f:
            (x0, y0), (x1, y1) = f["bridge_px"]
            field += kdb.Region(kdb.DBox(*_loc((x0, y1)), *_loc((x1, y0))).to_itype(dbu))
        c.shapes(c.kcl.layer(*layer("M3"))).insert(field.merged())
        if "net" in f and "label_px" in f:
            net_label(c, f"{prefix}{f['net']}", _loc(f["label_px"]), layer_name="M3")
        if "window" in f:
            w = f["window"]
            pts = _rounded_outline([_loc(p) for p in w["outline_px"]], [_u(r) for r in w["corner_radius_px"]])
            win = kdb.Region(kdb.DPolygon([kdb.DPoint(float(x), float(y)) for x, y in pts]).to_itype(dbu))
            c.shapes(c.kcl.layer(*layer("PADOPEN"))).insert((win - cut).merged())
    for name, isl in q.get("field_islands", {}).items():  # enclosed field pieces: own NET_LABEL (identity, no join)
        if variant in isl.get("variants", ("te", "tm")):
            net_label(c, f"{prefix}{name}", _loc(isl["label_px"]), layer_name="M3")


def _leads(c: gf.Component, R: dict, variant: str) -> None:
    """DC leads between this subsystem's devices and its own pads (config leads; M2 heater leads get a VIA2 joint at
    the pad)."""
    q = cfg()
    pc = _pad_cfg(variant)

    def pad_edge(pad: str, side: str, at_px: float) -> tuple[float, float]:
        cx, cy = pc[pad]["centre_px"]
        w, h = pc[pad]["size_px"]
        fi = pads.cfg()["common"]["frame_inset_px"]
        if side == "N":
            return _loc((at_px, cy - h / 2 - fi))
        if side == "S":
            return _loc((at_px, cy + h / 2 + fi))
        if side == "W":
            return _loc((cx - w / 2 - fi, at_px))
        return _loc((cx + w / 2 + fi, at_px))

    for name, ld in q.get("leads", {}).items():
        if variant not in ld.get("variants", ("te", "tm")):
            continue
        dev, pn = ld["from"].split(".")
        port = R[dev].ports[pn]
        start = port.center
        pad, side, at = ld["to_pad"], ld["side"], ld["at_px"]
        end = pad_edge(pad, side, at)
        pts = [tuple(start), *(_loc(p) for p in ld.get("corners_px", [])), tuple(end)]
        if ld.get("stub"):  # half-width stub along the port direction, so e1 faces the port before a diagonal
            a = np.deg2rad(port.orientation)
            h = _u(ld["width_px"] / 2)
            pts.insert(1, (start[0] + h * math.cos(a), start[1] + h * math.sin(a)))
        pts_t = tuple((round(float(x), 4), round(float(y), 4)) for x, y in pts)
        c.add_ref(metal_lead(pts_t, _u(ld["width_px"]), ld["layer"]), name=name)
        wide = ld.get("wide")  # wider last part: from wide.from_px (a point on the lead before every corner) to the pad
        if wide:  # plain polygon (no ports): it overlaps the lead, which carries the port bookkeeping
            pts = [_loc(wide["from_px"]), *(_loc(p) for p in ld.get("corners_px", [])), tuple(end)]
            dp = kdb.DPath([kdb.DPoint(float(x), float(y)) for x, y in pts], _u(wide["width_px"]))
            c.kdb_cell.shapes(c.kcl.layout.layer(*layer(ld["layer"]))).insert(dp.polygon())
        if ld["layer"] == "M2":
            w = _u(wide["width_px"] if wide else ld["width_px"]) * 2
            j = c.add_ref(via_joint(round(w, 3), round(w, 3)), name=f"{name}_via")
            j.dmove(end)


def _amp_tab_joints(c: gf.Component, R: dict, prefix: str = "") -> None:
    """VIA2 joint where each amplitude-tuner N-contact tab (M2, port e1) runs under its pad frame (M3): centred on the
    tab / frame overlap, as wide as the tab (config amp_tab_via). The tab carries the pad's NET_LABEL name, so a missing
    joint shows as a split in the metal check."""
    q = cfg()["amp_tab_via"]
    dbu = c.kcl.dbu
    for arm in ARMS:
        amp, pad = R[f"amp_{arm}"], R[f"pad_{arm.lower()}a"]
        ov = _region(c, "M2", [amp]) & _region(c, "M3", [pad])
        if ov.is_empty():
            raise ValueError(f"amp_{arm}: tab e1 does not reach the pad frame (no M2 / M3 overlap)")
        b = ov.bbox()
        w = min(b.width() * dbu, b.height() * dbu, _u(q["size_px"]))
        j = c.add_ref(via_joint(round(w, 3), round(w, 3)), name=f"amp_{arm}_tab_via")
        j.dmove((b.center().x * dbu, b.center().y * dbu))
        e1 = amp.ports["e1"]
        a = math.radians(e1.orientation)
        d = _u(q["label_inset_px"])
        xy = (e1.center[0] - d * math.cos(a), e1.center[1] - d * math.sin(a))
        c.add_label(f"{prefix}amp_{arm}", position=xy, layer=layer("NET_LABEL"))


def _text_labels(c: gf.Component, variant: str) -> None:
    """Die text (TEXT layer) from config labels, reading unmirrored on the chip (TM instances are mirrored; tm_text /
    tm_centre_px replace text / centre on the TM variant; optional glyph width / pitch / stroke in px). The block
    name (TE1 / TM1 / TE2 / TM2, entries with tx1_text) differs between TX1 and TX2, which share this cell (and
    ss_tx_unit), so it is not drawn here."""
    for lb in cfg()["labels"]:
        if "tx1_text" in lb:
            continue
        tm = variant == "tm"
        text = lb.get("tm_text", lb["text"]) if tm else lb["text"]
        centre = lb.get("tm_centre_px", lb["centre_px"]) if tm else lb["centre_px"]
        kw = {k: lb[k] for k in ("width_px", "pitch_px", "stroke_px") if k in lb}
        die_features.add_label(c, text, _loc(centre), height_px=lb["height_px"], rotation=float(lb["rotation"]),
                               parent_mirror=tm, name=f"text_{text}", **kw)


def _net_labels(c: gf.Component, R: dict, prefix: str = "") -> None:
    """NET_LABEL texts for the metal short check (pad-row S pads, heater pads, monitor / SOA pads, ground)."""
    for s in ("s1", "s2", "s3", "s4"):
        pads.net_label_port(c, R["pad_rf"].ports[f"e_{s}"], f"{prefix}rf_{s}")
    pads.net_label_port(c, R["pad_rf"].ports["e_g2"], f"{prefix}rf_gnd")
    for k, net in (("pad_i1p", "ph_I1"), ("pad_i2p", "ph_I2"), ("pad_q2p", "ph_Q2"), ("pad_q1p", "ph_Q1"),
                   ("pad_x1", "ph_common"), ("pad_im", "mpd_im"), ("pad_qm", "mpd_qm"), ("pad_cpd", "mpd_cpd"),
                   ("pad_soa", "soa"), ("pad_picg", "picg")):
        pads.net_label_port(c, R[k].ports["e2"], f"{prefix}{net}")
    for arm in ARMS:
        pads.net_label_port(c, R[f"pad_{arm.lower()}a"].ports["e2"], f"{prefix}amp_{arm}")


# --- instances, test top, figures, checks -------------------------------------------------------------------
def instance_trans(name: str) -> kdb.DCplxTrans:
    d = cfg()["instances"][name]
    x, y = px_to_um(*d["origin_px"])
    return kdb.DCplxTrans(1.0, 180.0 if d["mirror"] else 0.0, bool(d["mirror"]), x, y)


def build_top() -> gf.Component:
    """Test top with all four instances at their measured transforms (instance names = config instance keys)."""
    top = gf.Component("tx_iq_modulator_test")
    for name, d in cfg()["instances"].items():
        r = top.add_ref(ss_tx_iq_modulator(d["variant"], net_prefix=f"{name}_"), name=name)
        r.dcplx_trans = instance_trans(name)
        for p in r.ports:
            top.add_port(f"{name}_{p.name}", port=p)
    return top


def instance_bbox_px(top: gf.Component, name: str, pad: float = 60) -> tuple[int, int, int, int]:
    inst = next(i for i in top.insts if i.name == name)
    b = inst.dbbox()
    (x0, y0), (x1, y1) = um_to_px(b.left, b.top), um_to_px(b.right, b.bottom)
    return int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad)


def ports_report(top: gf.Component) -> list[str]:
    out = []
    for p in top.ports:
        if p.name.split("_", 2)[-1].startswith(("o_", "e_")) or "_o_" in p.name or "_e_" in p.name:
            x, y = um_to_px(*p.center)
            out.append(f"{p.name:28s} px=({x:8.1f}, {y:8.1f}) orient {p.orientation:5.0f}")
    return out


FIGURE_NAMES = {"tx1_te": "TE1", "tx1_tm": "TM1", "tx2_te": "TE2", "tx2_tm": "TM2"}  # die block labels


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-checks", action="store_true")
    ap.add_argument("--scale", type=float, default=0.16, help="region figure scale (output px per image px)")
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = build_top()
    gds = out / "tx_iq_modulator.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"gds -> {gds}")
    for line in ports_report(top):
        print("  ", line)
    if not a.no_figures:
        from roi_figure import roi_figure

        for name in cfg()["instances"]:
            roi_figure(gds, instance_bbox_px(top, name), a.scale, out / f"iq_modulator_{FIGURE_NAMES[name]}.png",
                       cell=top.name)
    if not a.no_checks:
        import checks

        checks.run(checks.load(gds))


if __name__ == "__main__":
    main()
