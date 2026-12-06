"""W3-B subsystem: TX unit `ss_tx_unit` = one DBR laser (tx) + TE and TM nested IQ modulators + the two feed routes.

Parameters: config/tx_unit.yaml (feed geometry), config/dbr_laser.yaml (laser), config/tx_iq_modulator.yaml (W3-A,
modulator instance origins; read only).

Composition (direct children of ss_tx_unit):
    laser    ss_dbr_laser('tx')                   unit origin = laser origin (axis at the gain coupon north end)
    mod_te   ss_tx_iq_modulator('te')  (W3-A)     placed at its tx1_te origin relative to the TX1 laser
    mod_tm   ss_tx_iq_modulator('tm')  (W3-A)     mirrored about its origin x (horizontal flip), tx1_tm origin
    feed_te  wg path (trench_wg)                  laser o_n -> straight north -> S-bend west (two arcs) -> mod_te o_in
    feed_tm  wg path (trench_wg)                  laser o_s -> south -> loop (CCW arc R + reverse arc r) -> straight
                                                  north -> S-bend west (arc, diagonal, arc) -> mod_tm o_in
    ISO_TRENCH strip on the channel centre (config centre_trench): RF pad gap -> laser trench frame top
`modulator='auto'` (default) and 'w3a' use W3-A's cell and raise if it does not build (no silent fallback); the
port-only placeholder (same o_in / o_out names at the measured positions) is used only when asked for explicitly
with `modulator='placeholder'` (CLI --modulator placeholder), never by the chip build.

Signature:  ss_tx_unit(modulator='auto') -> Component
Ports: o_te_out, o_tm_out (modulator SOA outputs, facing south), e_laser_<pad> (laser pads), e_te_<..>, e_tm_<..>
(every e_* port of the two modulators, passed through).
Instances: config/tx_unit.yaml `instances` (tx1, tx2 = tx1 + (4472, 0) px).

CLI (from scripts/):  python -m pic.subsystems.tx_unit [--no-figures] [--modulator auto|w3a|placeholder]
    writes outputs/subsystems/tx_unit.gds (tx1 and tx2 in a test top), outputs/subsystems/transmitter_<TX1|TX2>.png and
    runs the harness checks.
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
from geom import CONFIG, ROOT, layer, len_px_to_um, len_um_to_px, px_to_um, um_to_px  # noqa: E402

from pic.cells.xsections import CORE_WIDTH_UM, trench_wg  # noqa: E402
from pic.subsystems import dbr_laser  # noqa: E402


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "tx_unit.yaml").read_text())


@cache
def mod_cfg() -> dict:
    return yaml.safe_load((CONFIG / "tx_iq_modulator.yaml").read_text())


def _u(px: float) -> float:
    return len_px_to_um(px)


# --- waveguide path from straight / arc segments -----------------------------------------------------------------
@gf.cell
def wg_path(segments: tuple[tuple, ...], trench: bool = True) -> gf.Component:
    """Waveguide along a turtle path starting at (0, 0) heading +x: segments ('s', length_um) and
    ('a', radius_um, angle_deg) (angle > 0 = left / CCW turn). Extruded with the shared trench_wg cross-section.
    Ports o1 (start) and o2 (end); info radius = smallest arc radius (for the bend check)."""
    p = gf.Path()
    radii = []
    for sg in segments:
        if sg[0] == "s":
            if sg[1] < 0:
                raise ValueError(f"negative straight {sg}")
            if sg[1] > 0:
                p.append(gf.path.straight(length=sg[1], npoints=2))
        else:
            r, a = sg[1], sg[2]
            radii.append(r)
            p.append(gf.path.arc(radius=r, angle=a, npoints=max(8, int(abs(a) / 0.25) + 2)))
    rmin = min(radii) if radii else None
    xs = trench_wg(radius=round(rmin, 3), trench=trench) if rmin else trench_wg(trench=trench)
    c = gf.path.extrude(p, cross_section=xs)
    if rmin:
        c.info["radius"] = round(rmin, 3)
        c.info["min_bend_radius"] = round(rmin, 3)
    c.info["length_um"] = round(p.length(), 3)
    return c


def _attach(c: gf.Component, name: str, segs: list[tuple], start, end, tol_um: float = 0.002):
    """Place wg_path(segs) with o1 on port `start`; check that o2 lands on port `end` (position and facing)."""
    r = c.add_ref(wg_path(tuple(segs)), name=name)
    r.connect("o1", start, allow_width_mismatch=True)
    d = math.hypot(r.ports["o2"].center[0] - end.center[0], r.ports["o2"].center[1] - end.center[1])
    facing = abs((r.ports["o2"].orientation - end.orientation) % 360 - 180) < 0.01
    if d > tol_um or not facing:
        raise ValueError(f"{name}: end misses the target port by {d:.4f} um (facing ok: {facing})")
    return r


# --- modulator (W3-A) or placeholder -------------------------------------------------------------------------------
@gf.cell
def tx_iq_modulator_placeholder(variant: str = "te") -> gf.Component:
    """Port-only stand-in for W3-A's ss_tx_iq_modulator (same frame: origin = laser axis x, RF row y)."""
    c = gf.Component()
    ph = cfg()["modulator"]["placeholder"]
    for name in ("o_in", "o_out"):
        dx, dy = ph[f"{name}_px"]
        c.add_port(name, center=(round(_u(dx), 3), round(-_u(dy), 3)), width=CORE_WIDTH_UM, orientation=270,
                   layer=layer("WG"), port_type="optical")
    c.info["variant"] = variant
    return c


def modulator_cell(variant: str, which: str = "auto") -> gf.Component:
    """W3-A's ss_tx_iq_modulator ('auto' / 'w3a'; errors propagate) or, only when asked explicitly, the placeholder."""
    if which == "placeholder":
        return tx_iq_modulator_placeholder(variant)
    if which not in ("auto", "w3a"):
        raise ValueError(f"modulator must be auto, w3a or placeholder, got {which!r}")
    from pic.subsystems.tx_iq_modulator import ss_tx_iq_modulator

    return ss_tx_iq_modulator(variant, net_prefix=f"{variant}_")  # unique NET_LABELs within one TX unit


def _mod_trans(inst: str, laser_anchor_px) -> kdb.DCplxTrans:
    """W3-A instance transform expressed relative to the TX1 laser origin (unit frame)."""
    d = mod_cfg()["instances"][inst]
    ox, oy = d["origin_px"]
    dx, dy = _u(ox - laser_anchor_px[0]), -_u(oy - laser_anchor_px[1])
    return kdb.DCplxTrans(1.0, 180.0 if d["mirror"] else 0.0, bool(d["mirror"]), dx, dy)


# --- the subsystem cell --------------------------------------------------------------------------------------------
@gf.cell
def ss_tx_unit(modulator: str = "auto") -> gf.Component:
    q = cfg()
    lid = q["laser_instance"]
    anchor = dbr_laser.cfg()["instances"][lid]["anchor_px"]
    c = gf.Component()
    las = c.add_ref(dbr_laser.instance_cell(lid), name="laser")
    te = c.add_ref(modulator_cell("te", modulator), name="mod_te")
    te.dcplx_trans = _mod_trans(q["modulator"]["te_instance"], anchor)
    tm = c.add_ref(modulator_cell("tm", modulator), name="mod_tm")
    tm.dcplx_trans = _mod_trans(q["modulator"]["tm_instance"], anchor)

    def ypx(port) -> float:  # absolute TX1 screen y of a port in the unit frame
        return anchor[1] - len_um_to_px(port.center[1])

    def xpx(port) -> float:
        return anchor[0] + len_um_to_px(port.center[0])

    # TE feed: straight north, S-bend west (two equal arcs), straight north
    f = q["te_feed"]
    on, te_in = las.ports["o_n"], te.ports["o_in"]
    R = _u(f["sbend_radius_px"])
    lat = _u(xpx(on) - xpx(te_in))  # > 0: target lies west
    ph = math.degrees(math.acos(1 - abs(lat) / (2 * R)))
    sgn = 1 if lat > 0 else -1
    s1 = _u(ypx(on) - f["sbend_start_y_px"])
    s2 = _u(f["sbend_start_y_px"] - ypx(te_in)) - 2 * R * math.sin(math.radians(ph))
    _attach(c, "feed_te", [("s", s1), ("a", R, sgn * ph), ("a", R, -sgn * ph), ("s", s2)], on, te_in)

    # channel-centre isolation trench between the TE and TM halves (config centre_trench), clipped by DEEP_ETCH
    ct = q.get("centre_trench")
    if ct:
        dbu = c.kcl.dbu
        pts = [kdb.DPoint(_u(x - anchor[0]), -_u(y - anchor[1])) for x, y in ct["points_px"]]
        strip = kdb.Region(kdb.DPath(pts, _u(ct["width_px"])).to_itype(dbu).polygon())
        etch = kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer("DEEP_ETCH"))))
        c.shapes(c.kcl.layer(*layer("ISO_TRENCH"))).insert((strip - etch).merged())

    # TM feed: south, loop (CCW R + reverse r), north, S-bend west (arc, diagonal, arc), north
    g = q["tm_feed"]
    os_, tm_in = las.ports["o_s"], tm.ports["o_in"]
    R1, r1 = _u(g["loop_radius_px"]), _u(g["reverse_radius_px"])
    up_dx = _u(g["up_x_px"] - xpx(os_))
    th = math.degrees(math.acos((up_dx - R1 + r1) / (R1 + r1)))
    y_up = g["loop_start_y_px"] - len_um_to_px((R1 + r1) * math.sin(math.radians(th)))
    R2, ph2 = _u(g["sbend_radius_px"]), g["sbend_angle_deg"]
    lat2 = _u(g["up_x_px"] - xpx(tm_in))
    diag = (lat2 - 2 * R2 * (1 - math.cos(math.radians(ph2)))) / math.sin(math.radians(ph2))
    if diag < 0:
        raise ValueError(f"tm S-bend: lateral {lat2:.1f} um too small for R {R2:.1f} um at {ph2} deg")
    v2 = 2 * R2 * math.sin(math.radians(ph2)) + diag * math.cos(math.radians(ph2))
    segs = [("s", _u(g["loop_start_y_px"] - ypx(os_))),
            ("a", R1, 180 + th), ("a", r1, -th),
            ("s", _u(y_up - g["sbend_start_y_px"])),
            ("a", R2, ph2), ("s", diag), ("a", R2, -ph2),
            ("s", _u(g["sbend_start_y_px"] - ypx(tm_in)) - v2)]
    _attach(c, "feed_tm", segs, os_, tm_in)

    c.add_port("o_te_out", port=te.ports["o_out"])
    c.add_port("o_tm_out", port=tm.ports["o_out"])
    for p in las.ports:
        if p.name.startswith("e_"):
            c.add_port(f"e_laser_{p.name[2:]}", port=p)
    for pre, ref in (("te", te), ("tm", tm)):
        for p in ref.ports:
            if p.name.startswith("e_"):
                c.add_port(f"e_{pre}_{p.name[2:]}", port=p)
    c.info["modulator"] = "placeholder" if "placeholder" in te.cell.name else "w3a"
    c.info["tm_loop_angle_deg"] = round(180 + th, 2)
    return c


# --- instances, test top, verification ------------------------------------------------------------------------------
def instance_trans(iid: str) -> kdb.DCplxTrans:
    x, y = px_to_um(*cfg()["instances"][iid]["anchor_px"])
    return kdb.DCplxTrans(1.0, 0.0, False, x, y)


def test_top(modulator: str = "auto") -> gf.Component:
    top = gf.Component("tx_unit_test")
    for iid in cfg()["instances"]:
        r = top.add_ref(ss_tx_unit(modulator), name=iid)
        r.dcplx_trans = instance_trans(iid)
        dbr_laser.label_nets(top, r.ports, "tx", f"{iid}_laser", port_prefix="e_laser_")
        for p in r.ports:
            top.add_port(f"{iid}_{p.name}", port=p)
    return top


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--modulator", default="auto", choices=("auto", "w3a", "placeholder"))
    ap.add_argument("--scale", type=float, default=0.12)
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = test_top(a.modulator)
    gds = out / "tx_unit.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"wrote {gds}  (modulator: {top.insts[0].cell.info['modulator']})")
    for p in top.ports:
        if p.name.split("_", 1)[1].startswith("o_"):
            x, y = um_to_px(*p.center)
            print(f"  {p.name:16s} px=({x:8.1f}, {y:8.1f}) orient {p.orientation:.0f}")
    import checks

    checks.run(checks.load(gds))
    if not a.no_figures:
        from geom import bbox_um_to_px
        from roi_figure import roi_figure

        for iid in cfg()["instances"]:
            inst = next(i for i in top.insts if i.name == iid)
            b = inst.dbbox()
            x0, y0, x1, y1 = bbox_um_to_px((b.left, b.bottom, b.right, b.top))
            roi_figure(gds, (x0 - 100, y0 - 100, x1 + 100, y1 + 100), a.scale, out / f"transmitter_{iid.upper()}.png")


if __name__ == "__main__":
    main()
