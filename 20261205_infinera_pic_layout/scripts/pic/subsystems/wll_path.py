"""W3-D WLL path subsystem `ss_wll_path` (owner: W3-D). Parameters: config/wll_path.yaml.

Absolute chip frame (placed at the identity, like die_frame): one instance. Two LO branches, each through its own InP
section, merge in a Y and run to the WLL facet port. Direction of light is not readable from the layout (injection
into the LO lasers or an LO tap to an off-chip locker); the Y is W2-A's merge and the SH cells are W2-C's 'sh' coupon.

Children (all direct):
  br_lo1         route from rx_lo_block lo1 o_wll: top edge -> right edge (outer guide) -> S to the SH1 axis
  br_lo2         route from rx_lo_block lo2 o_wll: kiss with the outer guide -> S west to the SH2 axis
  cap_*          rx_receiver.pd_input_cap: rounded trench-band end at the SH taper boxes (in / out)
  sh_right       active.inp_coupon_section('sh') at W2-C rxlo_sh_right (tab to the SH1 trace), registry SH1 arm
  sh_left        active.inp_coupon_section('sh') at W2-C rxlo_sh_left (no tab), registry SH2 arm
  arm_right/left routes from the SH outputs to the combiner arms
  comb           passives.y_junction('merge'), apex pointing south
  to_facet       route: combiner stem -> right edge -> S-curve -> die_frame o_facet_wll (W3-E places the SSC port)
  pad_sh1/shg/sh2  pads.pad_rect (wirebond pads); pad_sh1_ring die_features.iso_trench_ring (outer frame, east open)
  sh1_trace      M3 path SH1 pad -> SH right tab;  sh2_strip, shg_field: M3 rectangles (SH2 feed, common field)
  (polygons)     upper gold field (measured outline from y 8510 minus the guide windows, the SH coupon clearance and
                 the SH1 feed clearance): across both SH input tapers and the SH1 feed; lower gold field (measured
                 outline minus the guide windows): encloses both SH outputs, the SHG pad and the combiner. The guide
                 windows cut both fields full height (as on the die): the strip east of the SH1 guide carries the SH1
                 east ground strip (e_gnd1) and reaches the SHG net through the SH1 section (its west ground strip
                 e_gnd2, below the feed tab, lies under the SHG field); the strip west of the SH2 guide belongs to
                 the SH2 strip. The piece between the SH1 feed and the SH1 input guide is enclosed by them (no net).
  label_*        die_features labels SH1, SHG, SH2
Ports:
  o_lo1, o_lo2   optical, mate rx_lo_block lo1 / lo2 o_wll
  o_facet        optical, mates die_frame o_facet_wll (tilted SSC start, orientation 83.02; read from die_frame)
  e_sh1, e_shg, e_sh2   pad ports (wirebond pads)
  e_sh2_electrode       SH2 section electrode edge port: no visible feed on the die (left open on purpose, see config)
Net labels: wll_sh1, wll_shg (pad and the strip east of the SH1 guide), wll_sh2.

CLI (from scripts/): python -m pic.subsystems.wll_path [--no-figures] [--checks]
  writes outputs/subsystems/wll_path.gds (test top: wll_path + both LO blocks) and the region figure
  outputs/subsystems/wavelength_locker_path.png.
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
from checks import net_label  # noqa: E402
from geom import CONFIG, ROOT, layer, len_px_to_um, px_to_um, um_to_px  # noqa: E402

from pic.cells import active, die_features, pads, passives  # noqa: E402
from pic.subsystems import rx_lo_block, rx_receiver  # noqa: E402
from pic.subsystems.rx_lo_block import _heading, _on_ray, add_route  # noqa: E402


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "wll_path.yaml").read_text())


def _u(px: float) -> float:
    return round(len_px_to_um(px), 4)


def _p(pt_px) -> tuple[float, float]:
    x, y = px_to_um(*pt_px)
    return (round(x, 4), round(y, 4))


def lo_wll_port(instance: str):
    """rx_lo_block <instance> o_wll in the absolute frame: (center um, orientation deg, width)."""
    p = rx_lo_block.ss_rx_lo_block(instance).ports["o_wll"]
    t = rx_lo_block.block_trans(instance)
    c = t * kdb.DPoint(*p.center)
    o = (t * kdb.DCplxTrans(1.0, p.orientation, False, 0, 0)).angle % 360
    return (round(c.x, 4), round(c.y, 4)), o, p.width


@gf.cell
def m3_path(points_um: tuple, width_um: float) -> gf.Component:
    """M3 trace along a polyline (klayout path, square ends). No ports."""
    c = gf.Component()
    path = kdb.DPath([kdb.DPoint(*p) for p in points_um], width_um, width_um / 2, width_um / 2)
    c.add_polygon(kdb.DPolygon(path.polygon()), layer=layer("M3"))
    return c


@gf.cell
def m3_boxes(boxes_um: tuple) -> gf.Component:
    """Merged M3 rectangles (x0, y0, x1, y1 um). No ports."""
    c = gf.Component()
    r = kdb.Region()
    for b in boxes_um:
        r.insert(kdb.DBox(*b).to_itype(0.001))
    c.add_polygon(r.merged(), layer=layer("M3"))
    return c


def _box_um(b_px) -> tuple[float, float, float, float]:
    x0, y0 = px_to_um(b_px[0], b_px[3])
    x1, y1 = px_to_um(b_px[2], b_px[1])
    return (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))


def _sh(c: gf.Component, name: str, iid: str, gnd_sides, gnd_after_tab=()) -> gf.ComponentReference:
    d = active.cfg()["inp_coupon_section"]["instances"][iid]
    tabs = tuple(tuple(sorted(t.items())) for t in (d.get("tabs") or ()))
    r = c.add_ref(active.inp_coupon_section(variant=d["variant"], tabs=tabs, gnd_sides=tuple(gnd_sides),
                                            gnd_after_tab=tuple(gnd_after_tab)), name=name)
    r.drotate(-90)
    x, y = _p(d["o1_px"])
    r.dmove((x - r.ports["o1"].center[0], y - r.ports["o1"].center[1]))
    return r


def _cap(c: gf.Component, name: str, port) -> gf.ComponentReference:
    cap = c.add_ref(rx_receiver.pd_input_cap(), name=name)
    cap.connect("o2", port)
    return cap


def _facet_port():
    """die_frame o_facet_wll (chip frame = this cell's frame): the WLL route ends on it."""
    from pic.subsystems.die_frame import ss_die_frame

    return ss_die_frame(pads=False, windows=False, band=False, labels=False).ports["o_facet_wll"]


def _shg_field_lower(c: gf.Component) -> None:
    """One gold (M3) field below the SH sections enclosing both SH output guides, the SHG pad and the combiner Y
    (config shg_field_lower: a few-vertex measured outline), with the waveguide windows cut out: the block's
    DEEP_ETCH bands grown by window_margin_px (the field opens ~74 px around each 50 px band). Drawn after the
    routes so the windows follow them."""
    f = cfg()["shg_field_lower"]
    dbu = c.kcl.dbu
    poly = kdb.Region(kdb.DPolygon([kdb.DPoint(*_p(pt)) for pt in f["points_px"]]).to_itype(dbu))
    win = kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer("DEEP_ETCH")))).merged()
    win = win.sized(round(_u(f["window_margin_px"]) / dbu))
    c.add_polygon((poly - win).merged(), layer=layer("M3"))


def _sh1_island(c: gf.Component, trace: gf.ComponentReference) -> kdb.Region:
    """M3 already in the block that is connected to the SH1 trace (trace, pad, SH1 feed tab and electrode)."""
    li = c.kcl.layer(*layer("M3"))
    m3 = kdb.Region(c.begin_shapes_rec(li)).merged()
    tr = kdb.Region(trace.cell.begin_shapes_rec(li)).transformed(trace.trans)
    return m3.interacting(tr)


def _shg_field_upper(c: gf.Component, sh1: kdb.Region) -> None:
    """Gold (M3) field at the north end of the SH sections (config shg_field_upper: few-vertex measured outline with
    the straight top edge at y 8510), minus: the block's DEEP_ETCH bands grown by window_margin_px (guide windows),
    the IIIV coupons grown by the W2-C coupon-to-field gap (the SH sections), and the SH1 feed (trace, tab,
    electrode) grown by sh1_gap_px. Drawn after the routes and the SH1 trace so the cut-outs follow them."""
    f = cfg()["shg_field_upper"]
    dbu = c.kcl.dbu
    poly = kdb.Region(kdb.DPolygon([kdb.DPoint(*_p(pt)) for pt in f["points_px"]]).to_itype(dbu))
    win = kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer("DEEP_ETCH")))).merged()
    win = win.sized(round(_u(f["window_margin_px"]) / dbu))
    gap = active.cfg()["inp_coupon_section"]["gnd_gap_px"]
    cpn = kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer("IIIV")))).merged().sized(round(_u(gap) / dbu))
    cut = win + cpn + sh1.sized(round(_u(f["sh1_gap_px"]) / dbu))
    c.add_polygon((poly - cut.merged()).merged(), layer=layer("M3"))


# --- the subsystem ----------------------------------------------------------------------------------------------
@gf.cell(check_instances=False)  # branch starts and the facet route are off-grid angles
def ss_wll_path(with_text: bool = True) -> gf.Component:
    """WLL path in the absolute chip frame. See the module docstring for children and ports."""
    q = cfg()
    c = gf.Component()

    # SH sections + caps
    s = q["sh"]
    shr = _sh(c, "sh_right", "rxlo_sh_right", s["right_gnd_sides"], s.get("right_gnd_after_tab", ()))
    shl = _sh(c, "sh_left", "rxlo_sh_left", s["left_gnd_sides"])
    cri, cli = _cap(c, "cap_sh_r_in", shr.ports["o1"]), _cap(c, "cap_sh_l_in", shl.ports["o1"])
    cro, clo = _cap(c, "cap_sh_r_out", shr.ports["o2"]), _cap(c, "cap_sh_l_out", shl.ports["o2"])

    # LO1 branch: top edge -> right edge -> S to SH1
    b1 = q["lo1_branch"]
    (sx, sy), so, _ = lo_wll_port("lo1")
    h = (math.cos(math.radians(so)), math.sin(math.radians(so)))
    ytop = _p((0, b1["top_y_px"]))[1]
    xe = _p((b1["edge_x_px"], 0))[0]
    r1 = add_route(c, "br_lo1", (sx, sy), [_on_ray((sx, sy), h, y=ytop), (xe, ytop), _p(b1["s_upper"]),
                                           _p(b1["s_lower"])], cri.ports["o1"],
                   [b1["first_corner_r_px"], b1["edge_corner_r_px"], b1["s_r_px"], b1["s_r_px"]])
    c.add_port("o_lo1", port=r1.ports["o1"])

    # LO2 branch: kiss with the outer guide, S west to SH2
    b2 = q["lo2_branch"]
    (sx, sy), so, _ = lo_wll_port("lo2")
    h = (math.cos(math.radians(so)), math.sin(math.radians(so)))
    r2 = add_route(c, "br_lo2", (sx, sy), [_on_ray((sx, sy), h, y=_p((0, b2["kiss_y_px"]))[1]),
                                           _p(b2["lower_corner"])], cli.ports["o1"],
                   [b2["kiss_r_px"], b2["lower_r_px"]])
    c.add_port("o_lo2", port=r2.ports["o1"])

    # combiner (apex south: rotation 90 puts the arms north; o2 = east arm, o3 = west arm)
    cb = q["combiner"]
    comb = c.add_ref(passives.y_junction("merge", arm_radius_px=cb["arm_radius_px"],
                                         arm_angle_deg=cb["arm_angle_deg"]), name="comb")
    comb.dcplx_trans = kdb.DCplxTrans(1.0, 90.0, False, *_p(cb["junction_px"]))
    for name, cap, arm, rr in (("arm_right", cro, comb.ports["o2"], cb["right_corner_r_px"]),
                               ("arm_left", clo, comb.ports["o3"], cb["left_corner_r_px"])):
        corner = _on_ray(arm.center, _heading(arm), x=cap.ports["o1"].center[0])
        add_route(c, name, cap.ports["o1"], [corner], arm, [rr])

    # combiner -> facet port (die_frame o_facet_wll: start of the tilted SSC straight; the last corner sits on its axis)
    fr = q["facet_route"]
    fp = _facet_port()
    last = _on_ray(fp.center, _heading(fp), y=_p((0, fr["last_corner_y_px"]))[1])
    fe = add_route(c, "to_facet", comb.ports["o1"], [_p(p) for p in fr["corners_px"]] + [last], fp, fr["radii_px"])
    c.add_port("o_facet", port=fe.ports["o2"])

    # pads, trace, strip, field
    pr = {}
    for name, d in q["pads"].items():
        x0, y0, x1, y1 = d["open_px"]
        r = c.add_ref(pads.pad_rect(size_px=(x1 - x0, y1 - y0), port_orientations=(0,)), name=f"pad_{name}")
        r.dmove(_p(((x0 + x1) / 2, (y0 + y1) / 2)))
        pr[name] = r
        c.add_port(f"e_{name}", port=next(iter(r.ports)))
        pads.net_label_port(c, c.ports[f"e_{name}"], f"wll_{d['net']}", inset_um=3.0)
        if d.get("frame_ring"):
            fr = d["frame_ring"]
            bx0, by0, bx1, by1 = fr["box_px"]
            rg = c.add_ref(die_features.iso_trench_ring(bx1 - bx0, by1 - by0, fr["ring_px"], open_side=fr["open_side"]),
                           name=f"pad_{name}_ring")
            rg.dmove(_p(((bx0 + bx1) / 2, (by0 + by1) / 2)))
    t = q["sh1_trace"]
    trace = c.add_ref(m3_path(tuple(_p(p) for p in t["points_px"]), _u(t["width_px"])), name="sh1_trace")
    c.add_ref(m3_boxes(tuple(_box_um(b) for b in q["sh2_strip"])), name="sh2_strip")
    sh1 = _sh1_island(c, trace)
    c.add_ref(m3_boxes(tuple(_box_um(b) for b in q["shg_field"])), name="shg_field")
    _shg_field_upper(c, sh1)
    _shg_field_lower(c)
    pads.net_label_port(c, shr.ports["e1"], "wll_sh1", inset_um=2.0)
    for lb in q["field_labels"]:
        net_label(c, lb["net"], _p(lb["at_px"]), layer_name="M3")
    c.add_port("e_sh2_electrode", port=shl.ports["e1"])

    if with_text:
        lb = q["labels"]
        for it in lb["items"]:
            die_features.add_label(c, it["text"], _p(it["center_px"]), height_px=lb["height_px"],
                                   width_px=lb["width_px"], pitch_px=lb["pitch_px"], name=f"label_{it['text']}")
    return c


# --- test top, figures, checks ----------------------------------------------------------------------------------
def placed_top() -> gf.Component:
    top = gf.Component("wll_path_test")
    top.add_ref(ss_wll_path(), name="wll")
    for name in rx_lo_block.cfg()["instances"]:
        r = top.add_ref(rx_lo_block.ss_rx_lo_block(name), name=name)
        r.dcplx_trans = rx_lo_block.block_trans(name)
    return top


def bbox_px(pad: float = 120) -> tuple[int, int, int, int]:
    b = ss_wll_path().dbbox()
    x0, y0 = um_to_px(b.left, b.top)
    x1, y1 = um_to_px(b.right, b.bottom)
    return (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad))


DETAIL = {"edge_split": (17450, 6550, 17950, 7650), "sh_top": (17250, 8450, 18000, 9100),
          "combiner": (17350, 11900, 18000, 12950), "facet": (15850, 17700, 16450, 18300),
          "lo1_start": (13100, 2050, 13700, 2600), "corner": (17200, 2050, 17950, 2900)}


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--details", action="store_true", help="also write detail figures to .scratch/W3-D/")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--scale", type=float, default=0.2)
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = placed_top()
    gds = out / "wll_path.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"gds -> {gds}")
    for p in ss_wll_path().ports:
        x, y = um_to_px(*p.center)
        print(f"   wll.{p.name:16s} px ({x:8.1f}, {y:8.1f}) orient {p.orientation:6.1f}")
    try:  # seam check against W3-E die_frame
        from pic.subsystems.die_frame import ss_die_frame

        f = ss_die_frame(pads=False, windows=False, band=False, labels=False).ports["o_facet_wll"]
        o = ss_wll_path().ports["o_facet"]
        d = math.hypot(f.center[0] - o.center[0], f.center[1] - o.center[1])
        print(f"   o_facet vs die_frame o_facet_wll: distance {d * 1000:.1f} nm, orientations {o.orientation:.1f} / "
              f"{f.orientation:.1f}")
    except Exception as e:  # die_frame is another package's module: report, do not fail the build
        print(f"   die_frame seam check skipped: {e}")
    if not a.no_figures:
        from roi_figure import roi_figure

        roi_figure(top, bbox_px(), a.scale, out / "wavelength_locker_path.png")
    if a.details:
        from roi_figure import roi_figure

        for k, bb in DETAIL.items():
            roi_figure(top, bb, 1.0 if k != "corner" else 0.6, ROOT / ".scratch" / "W3-D" / f"detail_wll_{k}.png")
    if a.checks:
        import checks

        checks.run(checks.load(gds))


if __name__ == "__main__":
    main()
