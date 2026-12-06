"""Active unit cells (W2-C): III-V coupon devices and photodetectors.

Cells (parameters in config/cells_active.yaml, image px with [measured]/[estimate]/[assumed] tags):
    gain_section_comb(comb_side="east", **overrides)      DBR-laser gain section with comb electrode
    inp_coupon_section(variant="soa" | "sh" | "test", ...)  electroded InP coupon (SOA, WLL SH sections, test device)
    mpd_waveguide(**overrides)                              monitor PD (same coupon construction), o2 -> terminator
    rx_pd_balanced_pair(**overrides)                        two waveguide PDs with a shared bias node

Cell frame: gdsfactory convention, light along +x from o1 at x = 0, cell y = "across". Placement on the chip:
rotation -90 for devices whose o1 is at the north end (gain, SOA, SH, test, MPD; light runs south on screen and
cell +y is screen east); rotation +90 for the RX PD pair (inputs at the south; cell +y is screen west).

Layers: IIIV (80/0) coupons, PD_ABS (81/0) PD absorbers, WG (1/0) bare Si core (shared trench_wg, trench=False),
M1 device electrodes (comb fingers, p-strip, PD contacts), M3 top metal (buses, straps, electrodes) with PADOPEN
(46/0) over the pale pad-opened interiors; M1-M3 links are gdsfactory via_stack cells. Electrical ports are on M3.

Port maps:
    gain_section_comb:   o1 (x = 0, north DBR side), o2 (south / phase side); e_comb (bus outer edge, mid-length),
                         e_return (return strip outer edge, mid-length).
    inp_coupon_section:  o1 input, o2 output; e1.. one per electrode tab (tab end) or, without tabs, e1 on the
                         electrode +y edge; e_gnd1 (+y) / e_gnd2 (-y) ground-field edge strips where present
                         (longest piece of a tab-cut strip; the other pieces e_gnd1b / e_gnd2b, ... in +x order).
    mpd_waveguide:       o1 input (tap branch), o2 output to the curled terminator (W2-A); e1.. tabs; e_gnd1/2.
    rx_pd_balanced_pair: o1 / o2 inputs of PD 1 (+y, screen west) / PD 2 (-y), at the trench-band end cap;
                         e_a / e_b strap ends (towards the round RF pads); e_bias1 (+y) / e_bias2 (-y) bias-bar ends.

CLI: python -m pic.cells.active [--verify]  (from scripts/) writes outputs/cells/active.gds and
outputs/cells/active_gallery.png; --verify also writes compare_cell figures to .scratch/W2-C/.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

import gdsfactory as gf
import yaml

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import CONFIG, ROOT, layer, len_px_to_um  # noqa: E402

from pic.cells.xsections import CORE_WIDTH_UM, trench_wg  # noqa: E402

CFG_FILE = CONFIG / "cells_active.yaml"
SIDE_SIGN = {"+y": 1, "-y": -1}


@cache
def cfg() -> dict:
    return yaml.safe_load(CFG_FILE.read_text())


def _p(section: str, **kw) -> dict:
    """Config section merged with the non-None keyword overrides (both in px unless the key ends in _um)."""
    base = {k: v for k, v in cfg()[section].items() if k not in ("instances", "variants")}
    return {**base, **{k: v for k, v in kw.items() if v is not None}}


def um(px: float) -> float:
    return round(len_px_to_um(px), 3)


def _rect(c: gf.Component, lay: str, x0: float, x1: float, y0: float, y1: float) -> None:
    """Axis-aligned rectangle (um) on a named layer from config/layers.yaml."""
    xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    c.add_polygon([(xa, ya), (xb, ya), (xb, yb), (xa, yb)], layer=layer(lay))


def _uname(c: gf.Component, base: str) -> str:
    """Instance name `base`, or `base_2`, `base_3` ... if already used in `c` (readable terminal paths)."""
    used = {i.name for i in c.insts}
    if base not in used:
        return base
    k = 2
    while f"{base}_{k}" in used:
        k += 1
    return f"{base}_{k}"


def _via_stack(c: gf.Component, x0: float, x1: float, y0: float, y1: float, name: str = "via_stack") -> None:
    """gdsfactory via_stack (M1 / M2 / M3 with vias) filling a rectangle (um); instance `name` (made unique)."""
    vs = c.add_ref(gf.components.via_stack(size=(round(abs(x1 - x0), 3), round(abs(y1 - y0), 3))),
                   name=_uname(c, name))
    vs.dmove((-vs.dxmin + min(x0, x1), -vs.dymin + min(y0, y1)))


def _taper(c: gf.Component, lay: str, length: float, w1: float, w2: float, x0: float, y0: float = 0.0,
           rotation: float = 0.0) -> None:
    """gdsfactory taper on `lay`, its o1 (width w1) at (x0, y0), pointing along `rotation`."""
    t = c.add_ref(gf.components.taper(length=round(length, 3), width1=round(w1, 3), width2=round(w2, 3),
                                      layer=layer(lay), with_bbox=False), name=_uname(c, f"taper_{lay.lower()}"))
    t.drotate(rotation)
    t.dmove((x0 - t.ports["o1"].dcenter[0], y0 - t.ports["o1"].dcenter[1]))


def _stadium(c: gf.Component, lay: str, x0: float, x1: float, y0: float, y1: float) -> None:
    """Rounded-end bar along x (um): rectangle + two gdsfactory circles of radius = half the width."""
    r = abs(y1 - y0) / 2
    yc = (y0 + y1) / 2
    _rect(c, lay, x0 + r, x1 - r, y0, y1)
    for xc in (x0 + r, x1 - r):
        ci = c.add_ref(gf.components.circle(radius=round(r, 3), layer=layer(lay)), name=_uname(c, f"end_{lay.lower()}"))
        ci.dmove((xc, yc))


def _wg(c: gf.Component, x0: float, x1: float, y: float = 0.0) -> gf.ComponentReference:
    """Bare Si core (shared trench_wg without its trench band): inside the coupon devices and along the RX PD
    leads the micrograph shows no trench band; the routes' bands end at the device ports."""
    s = c.add_ref(gf.components.straight(length=round(x1 - x0, 3), cross_section=trench_wg(trench=False)),
                  name=_uname(c, "core"))
    s.dmove((x0, y))
    return s


def _eport(c: gf.Component, name: str, x: float, y: float, width: float, orientation: float) -> None:
    c.add_port(name=name, center=(x, y), width=round(width, 3), orientation=orientation, layer=layer("M3"),
               port_type="electrical")


def _oport(c: gf.Component, name: str, x: float, y: float, orientation: float) -> None:
    c.add_port(name=name, center=(x, y), width=CORE_WIDTH_UM, orientation=orientation,
               layer=layer("WG"), port_type="optical")


# --------------------------------------------------------------------------------------------------------------
@gf.cell
def gain_section_comb(comb_side: str = "east", coupon_len_px: float | None = None, n_fingers: int | None = None,
                      finger_pitch_px: float | None = None, first_finger_px: float | None = None) -> gf.Component:
    """DBR-laser gain section: InP coupon (IIIV) on the Si laser waveguide, M1 p-strip on the axis,
    `n_fingers` M1 comb fingers (thin, flared, wide bar) bridging the coupon to a stadium-shaped M3 bus (pad-opened),
    M1-M3 via stack under the bus, and an M3 return strip along the far coupon edge. The Si-InP mode-transfer
    tapers (converging lines ~75 px inside both coupon ends) lie inside the coupon outline on the same layer and are
    not drawn separately [assumed].

    comb_side: 'east' (TX1, TX2, LO2) or 'west' (LO1), on screen for the standard placement (rotation -90, o1 north);
    'east' puts the comb on cell +y. Ports: o1, o2, e_comb, e_return (see module docstring)."""
    p = _p("gain_section_comb", coupon_len_px=coupon_len_px, n_fingers=n_fingers, finger_pitch_px=finger_pitch_px,
           first_finger_px=first_finger_px)
    if comb_side not in ("east", "west"):
        raise ValueError(f"comb_side must be 'east' or 'west', got {comb_side!r}")
    s = 1 if comb_side == "east" else -1
    c = gf.Component()
    L, hw = um(p["coupon_len_px"]), um(p["coupon_half_w_px"])
    pin = cfg()["common"]["padopen_inset_px"]

    # III-V coupon (its visible outline is rectangular) and the Si waveguide underneath
    _rect(c, "IIIV", 0.0, L, -hw, hw)
    _wg(c, 0.0, L)

    # p-strip on the mesa (M1)
    mw = um(p["mesa_w_px"])
    _rect(c, "M1", um(p["p_strip_start_px"]), L - um(p["p_strip_end_px"]), -mw / 2, mw / 2)

    # comb fingers: thin finger -> flare (M1 taper) -> wide bar running under the bus
    fw, bw = um(p["finger_w_px"]), um(p["bar_w_px"])
    thin, flare_end = um(p["finger_thin_len_px"]), um(p["finger_flare_end_px"])
    bus_in, bus_out = um(p["bus_inner_px"]), um(p["bus_outer_px"])
    for i in range(int(p["n_fingers"])):
        xf = um(p["first_finger_px"] + i * p["finger_pitch_px"])
        _rect(c, "M1", xf - fw / 2, xf + fw / 2, 0.0, s * thin)
        _taper(c, "M1", flare_end - thin, fw, bw, xf, s * thin, rotation=90 * s)
        _rect(c, "M1", xf - bw / 2, xf + bw / 2, s * flare_end, s * (bus_out - um(pin)))

    # stadium bus: M3 with a pad-opened interior, via stack to the M1 bars under its straight part
    bx0, bx1 = um(p["bus_start_px"]), L - um(p["bus_end_px"])
    _stadium(c, "M3", bx0, bx1, s * bus_in, s * bus_out)
    _stadium(c, "PADOPEN", bx0 + um(pin), bx1 - um(pin), s * (bus_in + um(pin)), s * (bus_out - um(pin)))
    r = (bus_out - bus_in) / 2
    _via_stack(c, bx0 + r, bx1 - r, s * (bus_in + um(pin)), s * (bus_out - um(pin)), name="bus_contact")

    # return contact strip along the far coupon edge (M1-M3 stack)
    r_in, r_out = um(p["return_inner_px"]), um(p["return_outer_px"])
    _via_stack(c, 0.0, L, -s * r_in, -s * r_out, name="return_contact")

    _oport(c, "o1", 0.0, 0.0, 180)
    _oport(c, "o2", L, 0.0, 0)
    _eport(c, "e_comb", L / 2, s * bus_out, bw, 90 if s > 0 else 270)
    _eport(c, "e_return", L / 2, -s * r_out, bw, 270 if s > 0 else 90)
    c.info["comb_side"] = comb_side
    return c


# --------------------------------------------------------------------------------------------------------------
def _coupon_body(c: gf.Component, p: dict, tabs: tuple, gnd_sides: tuple,
                 gnd_after_tab: tuple = ()) -> tuple[float, float]:
    """Taper box | electroded body | taper box, along x from 0. Returns (x_end_of_box_out, body_x0).
    gnd_after_tab: sides whose ground-edge strip starts only after the last tab on that side (none before it)."""
    bi, bl, bo = um(p["box_in_px"]), um(p["body_len_px"]), um(p["box_out_px"])
    total = bi + bl + bo
    cw, ew, ow = um(p["coupon_w_px"]), um(p["elec_w_px"]), um(p["open_w_px"])
    wo, wi = um(p["box_w_outer_px"]), um(p["box_w_inner_px"])
    # III-V coupon: taper boxes (gdsfactory tapers, narrow outer end) + body
    _taper(c, "IIIV", bi, wo, wi, 0.0)
    _rect(c, "IIIV", bi, bi + bl, -cw / 2, cw / 2)
    _taper(c, "IIIV", bo, wi, wo, bi + bl)
    _wg(c, 0.0, total)
    # electrode: M1-M3 via stack over the body, pad-opened interior
    _via_stack(c, bi, bi + bl, -ew / 2, ew / 2, name="electrode")
    ins = (ew - ow) / 2
    _rect(c, "PADOPEN", bi + ins, bi + bl - ins, -ow / 2, ow / 2)
    # electrode tabs to pads (M3 + opening)
    for i, t in enumerate(tabs):
        sg = SIDE_SIGN[t["side"]]
        xc, w, ln = bi + um(t["along_px"]), um(t["w_px"]), um(t["len_px"])
        _rect(c, "M3", xc - w / 2, xc + w / 2, sg * (ew / 2 - ins), sg * (ew / 2 + ln))
        _rect(c, "PADOPEN", xc - w / 2 + ins, xc + w / 2 - ins, sg * (ow / 2), sg * (ew / 2 + ln - ins))
        _eport(c, f"e{i + 1}", xc, sg * (ew / 2 + ln), w, 90 if sg > 0 else 270)
    if not tabs:
        _eport(c, "e1", bi + bl / 2, ew / 2, ew, 90)
    # edge of the surrounding ground field (return path) where the micrograph shows field metal
    gg, gw = um(p["gnd_gap_px"]), um(p["gnd_w_px"])
    for side in gnd_sides:
        sg = SIDE_SIGN[side]
        # the field is cut where a tab on this side passes (clearance gnd_gap on both sides of the tab)
        cuts = sorted((bi + um(t["along_px"]) - um(t["w_px"]) / 2 - gg, bi + um(t["along_px"]) + um(t["w_px"]) / 2 + gg)
                      for t in tabs if SIDE_SIGN[t["side"]] == sg)
        segs, x0 = [], 0.0
        for a, b in cuts:
            if a > x0:
                segs.append((x0, a))
            x0 = max(x0, b)
        if x0 < total:
            segs.append((x0, total))
        if side in gnd_after_tab and cuts:
            segs = segs[-1:]
        for a, b in segs:
            _rect(c, "M3", a, b, sg * (cw / 2 + gg), sg * (cw / 2 + gg + gw))
        # longest segment: e_gnd1 / e_gnd2 (unchanged); the other segments of a tab-cut strip: e_gnd1b, e_gnd1c, ...
        # in +x order, so each strip piece is a terminal (it joins the device ground only through the n-InP layer)
        main = max(segs, key=lambda s: s[1] - s[0])
        base = "e_gnd1" if sg > 0 else "e_gnd2"
        extra = iter("bcdefgh")
        for a, b in segs:
            name = base if (a, b) == main else f"{base}{next(extra)}"
            _eport(c, name, (a + b) / 2, sg * (cw / 2 + gg + gw), gw, 90 if sg > 0 else 270)
    return total, bi


def _tabs_tuple(tabs) -> tuple:
    return tuple(tuple(sorted(t.items())) for t in (tabs or ()))


@gf.cell
def inp_coupon_section(variant: str = "soa", body_len_px: float | None = None, box_in_px: float | None = None,
                       box_out_px: float | None = None, gnd_sides: tuple[str, ...] | None = None,
                       tabs: tuple = (), gnd_after_tab: tuple[str, ...] = ()) -> gf.Component:
    """Straight electroded InP coupon section: IIIV taper box (trapezoid) | IIIV body under an M1-M3 electrode with a
    pad-opened interior | IIIV taper box, on a straight Si waveguide. Si-InP mode-transfer tapers lie inside the
    boxes and are below resolution: not drawn separately [assumed].

    variant: 'soa' (TX output SOAs), 'sh' (WLL SH1/SH2 sections), 'test' (test coupon device); length and ground
    sides per variant from config, overridable. tabs: tuple of (('along_px', v), ('len_px', v), ('side', '+y'|'-y'),
    ('w_px', v)) items (see config). gnd_after_tab: sides ('+y' / '-y') whose ground-edge strip is drawn only
    beyond the last tab on that side (a feed trace runs along the edge before it; default none: full strips).
    Ports: o1, o2, e1.., e_gnd1/e_gnd2 (+ e_gnd1b / e_gnd2b, ... for the shorter pieces of a tab-cut strip)."""
    v = cfg()["inp_coupon_section"]["variants"][variant]
    over = dict(body_len_px=body_len_px, box_in_px=box_in_px, box_out_px=box_out_px)
    p = _p("inp_coupon_section", **{**v, **{k: x for k, x in over.items() if x is not None}})
    gs = tuple(v["gnd_sides"]) if gnd_sides is None else tuple(gnd_sides)
    c = gf.Component()
    total, _ = _coupon_body(c, p, tuple(dict(t) for t in tabs), gs, tuple(gnd_after_tab))
    _oport(c, "o1", 0.0, 0.0, 180)
    _oport(c, "o2", total, 0.0, 0)
    c.info["variant"] = variant
    return c


@gf.cell
def mpd_waveguide(body_len_px: float | None = None, box_in_px: float | None = None, box_out_px: float | None = None,
                  out_len_px: float | None = None, gnd_sides: tuple[str, ...] = (), tabs: tuple = ()) -> gf.Component:
    """Monitor PD on a tap branch: the InP-coupon construction of inp_coupon_section with MPD dimensions (electroded
    body between two taper boxes) plus a short output waveguide whose end o2 meets the curled terminator (W2-A).
    The photodetector absorber is the narrow mesa strip on the waveguide axis under the electrode (outlined by two
    dark edge lines inside the pale opening on every monitor PD): PD_ABS, abs_w_px wide, inset abs_inset_px from both
    body ends (measured). The IIIV coupon stays (same material stack as the SOA). In renders the strip is under the
    opaque pad opening, as in the micrograph where its interior is as pale as the rest of the opening.
    Ports: o1 input, o2 output, e1.. tabs (or e1 on the electrode edge), e_gnd1/e_gnd2."""
    p = _p("mpd_waveguide", body_len_px=body_len_px, box_in_px=box_in_px, box_out_px=box_out_px,
           out_len_px=out_len_px)
    c = gf.Component()
    total, bi = _coupon_body(c, p, tuple(dict(t) for t in tabs), tuple(gnd_sides))
    aw, ai = um(p["abs_w_px"]), um(p["abs_inset_px"])
    _rect(c, "PD_ABS", bi + ai, bi + um(p["body_len_px"]) - ai, -aw / 2, aw / 2)
    xo = total + um(p["out_len_px"])
    _wg(c, total, xo)
    _oport(c, "o1", 0.0, 0.0, 180)
    _oport(c, "o2", xo, 0.0, 0)
    return c


# --------------------------------------------------------------------------------------------------------------
@gf.cell
def rx_pd_balanced_pair(pd_sep_px: float | None = None, hbar_half_len_px: float | None = None,
                        strap_top_px: float | None = None) -> gf.Component:
    """Balanced waveguide-PD pair of a coherent receiver. Per PD: straight input lead (from the trench-band end cap)
    -> WG taper into a PD_ABS absorber mesa with two M1 contact rails, top contact via stack to an M3 strap (towards
    the round RF pad), bottom contact = M1 box under the PD joined to an M3 central bar between the PDs. The bar
    lands on a circular node (M3 + opening) on a horizontal pad-opened M3 bias bar.
    Contact polarity (anode vs cathode) is not resolvable [assumed: straps = individual outputs, node = common bias].

    The 'box with orange H edges' on each input (catalog open question) is the rounded end cap of the waveguide's
    isolation-trench band: the trench-isolated route ends there and only the bare core continues to the PD (the same
    cap ends the routes at the SOA and SH taper boxes). o1/o2 sit at that cap. Ports: see module docstring."""
    p = _p("rx_pd_balanced_pair", pd_sep_px=pd_sep_px, hbar_half_len_px=hbar_half_len_px, strap_top_px=strap_top_px)
    c = gf.Component()
    pin = cfg()["common"]["padopen_inset_px"]
    lead, plen, pw = um(p["lead_len_px"]), um(p["pd_len_px"]), um(p["pd_w_px"])
    ins = um(p["abs_inset_px"])
    rw, ro = um(p["rail_w_px"]), um(p["rail_offset_px"])
    sw, s_top = um(p["strap_w_px"]), um(p["strap_top_px"])
    cb0 = min(um(p["cbar_from_px"]), um(p["node_along_px"] + p["node_r_px"]))
    cb1, cbw = um(p["cbar_to_px"]), um(p["cbar_w_px"])
    lo0, lo1, li, lout = (um(p[k]) for k in ("lower_from_px", "lower_to_px", "lower_inner_px", "lower_outer_px"))
    for name, port, sg in (("a", "o1", 1), ("b", "o2", -1)):
        yc = sg * um(p["pd_sep_px"]) / 2
        _wg(c, 0.0, lead, yc)
        _taper(c, "WG", um(p["wg_taper_len_px"]), CORE_WIDTH_UM, um(p["wg_taper_w_px"]), lead, yc)
        _rect(c, "PD_ABS", lead + ins, lead + plen - ins, yc - pw / 2 + ins, yc + pw / 2 - ins)
        for off in (-ro, ro):
            _rect(c, "M1", lead + ins, cb1, yc + off - rw / 2, yc + off + rw / 2)
        _via_stack(c, cb1 - um(12), lead + plen, yc - ro - rw / 2, yc + ro + rw / 2, name=f"top_contact_{name}")
        _rect(c, "M3", cb1, s_top, yc - sw / 2, yc + sw / 2)
        _eport(c, f"e_{name}", s_top, yc, sw, 0)
        _rect(c, "M1", lo0, lo1, sg * li, sg * lout)
        _oport(c, port, 0.0, yc, 180)
    # central bar, its via stack onto the lower M1 boxes, node and bias bar
    _rect(c, "M3", cb0, cb1, -cbw / 2, cbw / 2)
    _via_stack(c, max(cb0, lo0), lo1, -cbw / 2, cbw / 2, name="bottom_contact")
    hb0, hb1, hl = um(p["hbar_from_px"]), um(p["hbar_to_px"]), um(p["hbar_half_len_px"])
    _rect(c, "M3", hb0, hb1, -hl, hl)
    _rect(c, "PADOPEN", hb0 + um(pin), hb1 - um(pin), -hl + um(pin), hl - um(pin))
    xn = um(p["node_along_px"])
    for lay, rr in (("M3", p["node_r_px"]), ("PADOPEN", p["node_open_r_px"])):
        ci = c.add_ref(gf.components.circle(radius=um(rr), layer=layer(lay)), name=f"node_{lay.lower()}")
        ci.dmove((xn, 0.0))
    _eport(c, "e_bias1", (hb0 + hb1) / 2, hl, hb1 - hb0, 90)
    _eport(c, "e_bias2", (hb0 + hb1) / 2, -hl, hb1 - hb0, 270)
    return c


# --------------------------------------------------------------------------------------------------------------
def instance_cell(family: str, iid: str) -> tuple[gf.Component, tuple[float, float], float]:
    """(cell, o1 anchor px, rotation) for an instance listed in config/cells_active.yaml."""
    d = cfg()[family]["instances"][iid]
    if family == "gain_section_comb":
        return gain_section_comb(comb_side=d["comb_side"]), tuple(d["o1_px"]), -90.0
    if family == "inp_coupon_section":
        return (inp_coupon_section(variant=d["variant"], tabs=_tabs_tuple(d.get("tabs"))), tuple(d["o1_px"]),
                -90.0)
    if family == "mpd_waveguide":
        kw = {k: d[k] for k in ("body_len_px", "box_in_px", "box_out_px", "out_len_px") if k in d}
        return (mpd_waveguide(gnd_sides=tuple(d.get("gnd_sides", ())), tabs=_tabs_tuple(d.get("tabs")), **kw),
                tuple(d["o1_px"]), -90.0)
    if family == "rx_pd_balanced_pair":
        return rx_pd_balanced_pair(), tuple(d["o1_px"]), 90.0
    raise KeyError(family)


# Gallery / verification windows: (family, instance, bbox px, scale, label)
GALLERY = [
    ("gain_section_comb", "tx2_gain", (7740, 9080, 8280, 9640), 1.0,
     "Laser gain section, comb east (transmitter 2), north end"),
    ("gain_section_comb", "rxlo_l1_gain", (12830, 9900, 13370, 10560), 1.0,
     "Laser gain section, comb west (local oscillator laser 1), south end"),
    ("inp_coupon_section", "tx2_tm_soa", (9040, 10060, 9440, 10520), 1.0,
     "Semiconductor optical amplifier (transmitter 2, TM), input end"),
    ("inp_coupon_section", "rxlo_sh_left", (17300, 10480, 17700, 10920), 1.0,
     "Section labelled SH2 on the chip, output end"),
    ("inp_coupon_section", "misc_test_coupon_wg_device", (11540, 12560, 12040, 13700), 0.5, "Test coupon device"),
    ("mpd_waveguide", "tx2_te_pd_im", (5790, 8200, 6290, 9340), 0.5,
     "Monitor photodiode TEIM (transmitter 2)"),
    ("rx_pd_balanced_pair", "rxsig_te1_bpd_o", (11930, 2560, 12270, 3060), 1.5,
     "Balanced photodiode pair (receiver TE1)"),
]


def build_all() -> gf.Component:
    """All reference-instance cells side by side in one top cell (for outputs/cells/active.gds)."""
    top = gf.Component("active_cells")
    x = 0.0
    seen = set()
    for fam, iid, *_ in GALLERY + [("gain_section_comb", "tx1_gain", None, None, None),
                                   ("inp_coupon_section", "rxlo_sh_right", None, None, None),
                                   ("mpd_waveguide", "rxlo_l2_mpd", None, None, None),
                                   ("rx_pd_balanced_pair", "rxsig_te1_bpd_v", None, None, None)]:
        cell, _, _ = instance_cell(fam, iid)
        if cell.name in seen:
            continue
        seen.add(cell.name)
        ref = top.add_ref(cell, name=iid)
        ref.drotate(-90)
        ref.dmove((x - ref.dxmin, -ref.dymax))
        x = ref.dxmax + 100.0
    return top


def gallery(out: Path) -> Path:
    from PIL import Image
    from render import micrograph, panels, place, render

    rows = []
    for fam, iid, bbox, scale, label in GALLERY:
        cell, anchor, rot = instance_cell(fam, iid)
        comp = place(cell, anchor, rotation=rot, ref="o1")
        rows.append(panels([micrograph(bbox, scale), render(comp, bbox, scale, grow=False)],
                           ["Micrograph", "gdsfactory layout"], header=label))
    w = max(r.width for r in rows)
    fig = Image.new("RGB", (w, sum(r.height for r in rows) + 10 * (len(rows) - 1)), (24, 26, 30))
    y = 0
    for r in rows:
        fig.paste(r, (0, y))
        y += r.height + 10
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.save(out)
    print(f"gallery -> {out} ({fig.width}x{fig.height})")
    return out


def verify(outdir: Path) -> None:
    """compare_cell figures (micrograph | layout | overlay, render growth on) for every configured instance."""
    from render import compare_cell, place, ports_px

    for fam in ("gain_section_comb", "inp_coupon_section", "mpd_waveguide", "rx_pd_balanced_pair"):
        for iid in cfg()[fam]["instances"]:
            cell, anchor, rot = instance_cell(fam, iid)
            win = next((g for g in GALLERY if g[1] == iid), None)
            print(f"{fam} {iid}")
            if win:
                compare_cell(cell, anchor, rotation=rot, ref="o1", bbox_px=win[2], scale=win[3],
                             out=outdir / f"cmp_{iid}.png")
            else:
                comp = place(cell, anchor, rotation=rot, ref="o1")
                print("   ports", ports_px(comp))
                compare_cell(cell, anchor, rotation=rot, ref="o1", scale=0.25, pad_px=60,
                             out=outdir / f"cmp_{iid}.png")


def main() -> None:
    import argparse

    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="write compare figures to .scratch/W2-C/")
    a = ap.parse_args()
    outdir = ROOT / "outputs" / "cells"
    outdir.mkdir(parents=True, exist_ok=True)
    top = build_all()
    gds = top.write_gds(outdir / "active.gds", with_metadata=True)
    print(f"gds -> {gds}")
    gallery(outdir / "active_gallery.png")
    if a.verify:
        verify(ROOT / ".scratch" / "W2-C")


if __name__ == "__main__":
    main()
