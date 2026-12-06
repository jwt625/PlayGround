"""W2-A passive unit cells (owner: W2-A). Parameters: config/cells_passives.yaml (image px, tagged).

Cells (local frame: light enters at the west / -x side and propagates +x; place with rotation 90 for north):
  mmi2x2_tapered_split  TX first splitter, tapered (V) 2x2 MMI body [identity assumed], dummy input -> long curl.
      o1 feed input (-y), o2 dummy input (+y, only when with_dummy=False), o3 output +y, o4 output -y.
  y_junction            variants adiabatic_split / merge / tap. o1 stem, o2 arm -y (tap: through), o3 arm +y
      (tap: branch). Split ratio of the tap is not resolvable (N/A); geometry only.
  curl_terminator       variants hook / long_curl: straight + inward spiral of arcs, width tapering to a tip. o1.
  ssc_facet_port        bend to the tilt angle, tilted inverse taper with two explicit trench walls to the facet.
      o1 chip side, o2 facet (port_type edge_coupler, not routed).
  hybrid_90_two_section main MMI + narrower secondary MMI, tapered finger ports. o1/o2 inputs (-y first);
      east side from +y to -y: o3 step-side dummy (outer), o4/o5 step-side outputs, o6 north dummy (+y),
      o7/o8 north outputs, o9 north dummy (-y). Unused input fingers end in tips (no port).
All routed cores use pic.cells.xsections.core_wg and get the trench band + keep-out via add_trench().

CLI (run from scripts/):  python -m pic.cells.passives [--compare] [--no-gallery]
  writes outputs/cells/passives.gds and outputs/cells/passives_gallery.png; --compare also writes
  micrograph | layout | overlay checks for each reference and check instance to .scratch/w2a/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb

from pic.cells.xsections import CORE_WIDTH_UM, RADIUS_UM, add_trench, cfg, core_wg, trench_wg

_HARNESS = Path(__file__).resolve().parents[2] / "harness"
if str(_HARNESS) not in sys.path:
    sys.path.insert(0, str(_HARNESS))
from geom import ROOT, layer, len_px_to_um  # noqa: E402

WG = layer("WG")


def _u(px: float) -> float:
    """image px -> um (rounded to 1 nm)."""
    return round(len_px_to_um(px), 3)


def _p(section: str, key: str, override=None, sub: str | None = None):
    if override is not None:
        return override
    d = cfg()[section]
    return (d[sub] if sub else d)[key]


@gf.cell
def _arc(radius: float, angle: float, xs) -> gf.Component:
    """Circular arc (any angle, CCW for angle > 0) extruded with `xs` (gf.path.arc); ports o1 at the origin.
    A named cell (stable GDS name instead of an anonymous extrusion)."""
    return gf.path.extrude(gf.path.arc(radius=radius, angle=angle, npoints=max(32, int(abs(angle) * 4))),
                           cross_section=xs)


@gf.cell
def spiral_taper(radii_um: tuple[float, ...], angles_deg: tuple[float, ...], turn: int, width_um: float,
                 tip_um: float) -> gf.Component:
    """Chain of circular arcs (radii_um / angles_deg, turning sense `turn`) with the core width tapering linearly
    from width_um to tip_um over the whole chain (gdsfactory linear Transition between two core_wg widths, so the
    cross-section ids are stable between runs). o1 at the origin heading -x (enters along +x), o2 at the tip."""
    path = gf.Path()
    for r, a in zip(radii_um, angles_deg, strict=True):
        path.append(gf.path.arc(radius=r, angle=turn * a, npoints=max(16, int(abs(a) * 2))))
    tr = gf.path.transition(cross_section1=core_wg(width=width_um), cross_section2=core_wg(width=tip_um),
                            width_type="linear")
    return gf.path.extrude_transition(path, tr)


# --- curl terminator --------------------------------------------------------------------------------
@gf.cell
def curl_terminator(variant: str = "hook", straight_length_px: float | None = None,
                    radii_px: tuple[float, ...] | None = None, angles_deg: tuple[float, ...] | None = None,
                    turn: int = 1, width_tip_um: float | None = None, trench: bool | None = None,
                    width_um: float = CORE_WIDTH_UM, trench_width_px: float | None = None) -> gf.Component:
    """Straight run, then an inward spiral of circular arcs (radii decreasing) with the width tapering linearly
    over the arcs to a tip. turn: +1 curls toward local +y (CCW), -1 toward -y. Port o1 at the start (west).
    trench: True adds a DEEP_ETCH band of trench_width_px (per-variant config default, measured; the hooks show a
    narrower band than routed guides) following the core and the spiral; the FILL_EXCL keep-out is always added."""
    L = _u(_p("curl_terminator", "straight_length_px", straight_length_px, variant))
    radii = tuple(_u(r) for r in _p("curl_terminator", "radii_px", radii_px, variant))
    angles = tuple(float(a) for a in _p("curl_terminator", "angles_deg", angles_deg, variant))
    tip = float(_p("curl_terminator", "width_tip_um", width_tip_um))
    trench = bool(_p("curl_terminator", "trench", trench, variant))
    tw = _u(_p("curl_terminator", "trench_width_px", trench_width_px, variant)) if trench else 0.0

    c = gf.Component()
    arc = c.add_ref(spiral_taper(radii, angles, int(turn), float(width_um), tip), name="spiral")
    if L > 0:
        s = c.add_ref(gf.components.straight(length=L, cross_section=core_wg(width=width_um)), name="lead")
        arc.dmove((L, 0))
        c.add_port("o1", port=s.ports["o1"])
    else:
        c.add_port("o1", center=(0, 0), width=width_um, orientation=180, layer=WG)
    add_trench(c, trench_width_um=tw)
    c.info["trench_width_um"] = tw
    return c


# --- y junction -------------------------------------------------------------------------------------
@gf.cell
def y_junction(variant: str = "adiabatic_split", arm_sep_px: float | None = None, length_px: float | None = None,
               arm_radius_px: float | None = None, arm_angle_deg: float | None = None,
               through_radius_px: float | None = None, through_angle_deg: float | None = None,
               stem_length_px: float | None = None, trench: bool = True,
               width_um: float = CORE_WIDTH_UM) -> gf.Component:
    """1x2 Y-branch from stock bends, junction at the origin, stem to -x.
    adiabatic_split: two bend_s arms to +-arm_sep/2 over length (arms end parallel).
    merge: two circular arcs of arm_radius turning +-arm_angle (arms end angled; same Y used as combiner).
    tap: through arm = arc (through_radius, through_angle) toward -y (0 deg = straight), branch = arc
    (arm_radius = branch radius, arm_angle = branch angle) toward +y; the branch gets only the keep-out when
    config branch_trench is false. Split ratio N/A (not resolvable)."""
    xs = core_wg(width=width_um)
    c = gf.Component()
    stem = _u(_p("y_junction", "stem_length_px", stem_length_px))
    if variant == "adiabatic_split":
        sep = _u(_p("y_junction", "arm_sep_px", arm_sep_px, variant))
        L = _u(_p("y_junction", "length_px", length_px, variant))
        a = c.add_ref(gf.components.bend_s(size=(L, sep / 2), cross_section=xs, allow_min_radius_violation=True),
                      name="arm_hi")
        b = c.add_ref(gf.components.bend_s(size=(L, sep / 2), cross_section=xs, allow_min_radius_violation=True),
                      name="arm_lo")
        b.dmirror_y()
        arm_lo, arm_hi = b.ports["o2"], a.ports["o2"]
    elif variant == "merge":
        R = _u(_p("y_junction", "arm_radius_px", arm_radius_px, variant))
        ang = float(_p("y_junction", "arm_angle_deg", arm_angle_deg, variant))
        a = c.add_ref(_arc(R, ang, xs), name="arm_hi")
        b = c.add_ref(_arc(R, ang, xs), name="arm_lo")
        b.dmirror_y()
        arm_lo, arm_hi = b.ports["o2"], a.ports["o2"]
    elif variant == "tap":
        Rt = _u(_p("y_junction", "through_radius_px", through_radius_px, variant))
        at = float(_p("y_junction", "through_angle_deg", through_angle_deg, variant))
        # through_angle 0 -> straight guide of length through_radius
        b = c.add_ref(_arc(Rt, -at, xs) if at else gf.components.straight(length=Rt, cross_section=xs), name="through")
        arm_lo = b.ports["o2"]
        if trench and not cfg()["y_junction"]["tap"]["branch_trench"]:
            add_trench(c, keepout_width_um=0.0)  # trench band on stem + through arm only
        R = _u(_p("y_junction", "branch_radius_px", arm_radius_px, variant))
        ang = float(_p("y_junction", "branch_angle_deg", arm_angle_deg, variant))
        a = c.add_ref(_arc(R, ang, xs), name="branch")
        arm_hi = a.ports["o2"]
    else:
        raise ValueError(f"unknown y_junction variant {variant!r}")
    if stem > 0:
        s = c.add_ref(gf.components.straight(length=stem, cross_section=xs), name="stem")
        s.dmove((-stem, 0))
        c.add_port("o1", port=s.ports["o1"])
    else:
        c.add_port("o1", center=(0, 0), width=width_um, orientation=180, layer=WG)
    c.add_port("o2", port=arm_lo)
    c.add_port("o3", port=arm_hi)
    if trench and variant == "tap" and not cfg()["y_junction"]["tap"]["branch_trench"]:
        add_trench(c, trench_width_um=0.0)  # keep-out around everything
    elif trench:
        add_trench(c)
    c.info["variant"] = variant
    c.info["split_ratio"] = "N/A (not resolvable at 10x)" if variant == "tap" else "50/50 [assumed, symmetric]"
    return c


# --- TX first splitter ------------------------------------------------------------------------------
@gf.cell
def mmi2x2_tapered_split(with_dummy: bool = True, dummy_run_px: float | None = None, trench: bool = True,
                         width_um: float = CORE_WIDTH_UM, **overrides) -> gf.Component:
    """TX first splitter as a tapered 2x2 MMI [identity assumed]: two close inputs fan into the narrow end of a
    V-shaped (linearly tapered) body; two output tapers at the wide end, then S-bends to the output pitch.
    Origin = centre of the body's narrow end. with_dummy: the +y input runs dummy_run_px parallel to the feed and
    ends in curl_terminator('long_curl') curling away from the feed; the feed (o1) is extended by feed_ext_px. The
    J curl gets its own narrow band (long_curl trench_width_px); with the dummy, the input run gets the
    measured band polygon input_band_px (config) on top of the per-core bands.
    overrides: any key of config mmi2x2_tapered_split (px)."""
    def g(k: str) -> float:
        return float(overrides.get(k, cfg()["mmi2x2_tapered_split"][k]))

    xs = core_wg(width=width_um)
    c = gf.Component()
    Lb, w_in, w_out = _u(g("body_length_px")), _u(g("body_width_in_px")), _u(g("body_width_out_px"))
    c.add_ref(gf.components.taper(length=Lb, width1=w_in, width2=w_out, cross_section=core_wg, with_bbox=False),
              name="body")
    # inputs: fan from input_sep to input_sep_body
    s_in, s_body, Lf = _u(g("input_sep_px")), _u(g("input_sep_body_px")), _u(g("input_fan_length_px"))
    ins = []
    for sgn in (-1, 1):
        b = c.add_ref(gf.components.bend_s(size=(Lf, (s_body - s_in) / 2), cross_section=xs,
                                           allow_min_radius_violation=True),
                      name=f"bend_s_in_{'n' if sgn < 0 else 'p'}")
        if sgn < 0:
            b.dmirror_y()
        b.dmove((-Lf, sgn * s_in / 2))
        ins.append(b.ports["o1"])
    # outputs: tapers at the wide end, then S-bends to the output pitch
    so_b, so, wt = _u(g("output_sep_body_px")), _u(g("output_sep_px")), _u(g("output_taper_width_px"))
    Lt, Ls = _u(g("output_taper_length_px")), _u(g("output_sbend_length_px"))
    outs = []
    for sgn in (1, -1):
        sd = "n" if sgn < 0 else "p"
        t = c.add_ref(gf.components.taper(length=Lt, width1=wt, width2=width_um, cross_section=core_wg,
                                          with_bbox=False), name=f"out_taper_{sd}")
        t.dmove((Lb, sgn * so_b / 2))
        b = c.add_ref(gf.components.bend_s(size=(Ls, (so - so_b) / 2), cross_section=xs,
                                           allow_min_radius_violation=True), name=f"bend_s_out_{sd}")
        if sgn < 0:
            b.dmirror_y()
        b.dmove((Lb + Lt, sgn * so_b / 2))
        outs.append(b.ports["o2"])
    feed, dummy = ins
    if with_dummy:
        run_px = float(dummy_run_px if dummy_run_px is not None else g("dummy_run_px"))
        ext = c.add_ref(gf.components.straight(length=_u(g("feed_ext_px")), cross_section=xs), name="feed_ext")
        ext.connect("o2", feed)
        c.add_port("o1", port=ext.ports["o1"])
    else:
        c.add_port("o1", port=feed)
        c.add_port("o2", port=dummy)
    c.add_port("o3", port=outs[0])
    c.add_port("o4", port=outs[1])
    band = cfg()["mmi2x2_tapered_split"].get("input_band_px")
    if trench and not (with_dummy and band):
        add_trench(c)
    elif trench:
        # measured band over the input run (config input_band_px: [d below the V tip, west, east] px, + = local +y):
        # from the body band edges at the V tip through the measured rows, then narrowing to the feed band at o1. The
        # per-core DEEP_ETCH bands are kept on the body and outputs only (x >= 0); the keep-out covers everything.
        add_trench(c, trench_width_um=0.0)
        add_trench(c, keepout_width_um=0.0, clip=kdb.DBox(0.0, -1.0e4, 1.0e4, 1.0e4))
        half_t = (len_px_to_um(float(cfg()["xsection"]["trench_width_px"])) - width_um) / 2
        tip = w_in / 2 + half_t
        fy = float(feed.center[1])
        fx1 = min(float(ext.ports["o1"].center[0]), -_u(g("input_band_end_px")))  # band may run past o1 (over the route)
        west = [(0.0, tip)] + [(-_u(d), _u(w)) for d, w, _ in band] + [(fx1, fy + width_um / 2 + half_t)]
        east = [(0.0, -tip)] + [(-_u(d), _u(e)) for d, _, e in band] + [(fx1, fy - width_um / 2 - half_t)]
        c.add_polygon(west + east[::-1], layer=layer("DEEP_ETCH"))
    if with_dummy:
        term = c.add_ref(curl_terminator("long_curl", straight_length_px=run_px, turn=-1, trench=True,
                                         width_um=width_um), name="dummy_curl")
        term.connect("o1", dummy)
    c.info["identity"] = "tapered 2x2 MMI [assumed]; teardrop at the output notch omitted [open]"
    return c


# --- SSC facet port ---------------------------------------------------------------------------------
@gf.cell(check_instances=False)
def ssc_facet_port(tilt_deg: float | None = None, length_px: float | None = None,
                   trench_offset_px: float | None = None, trench_line_width_px: float | None = None,
                   tip_width_um: float | None = None, width_um: float = CORE_WIDTH_UM,
                   input_bend: bool = True) -> gf.Component:
    """Facet port: circular bend (xsection radius) from the route direction to tilt_deg (signed, CCW +), then a
    tilted straight section of length_px with an inverse core taper (gf edge_coupler_silicon) and two explicit
    DEEP_ETCH trench walls at +-trench_offset (the 'double line'), plus the FILL_EXCL keep-out, to the facet, and the
    two bright wedges at the facet end (ssc_wedges, layer SSC; config ssc_facet_port.wedges).
    input_bend=False: no bend; the cell is the straight section only (o1 at its start, facing 180 in the local
    frame), to be placed rotated by the tilt so that the route itself curves into the tilted axis (the die frame
    does this: the micrograph bands keep curving down to the wall onset, cleanup pass 2026-12-05).
    o1 chip side (west), o2 facet end (port_type edge_coupler: optical edge coupler, not routed)."""
    q = cfg()["ssc_facet_port"]
    tilt = float(tilt_deg if tilt_deg is not None else q["tilt_deg"])
    L = _u(length_px if length_px is not None else q["length_px"])
    off = _u(trench_offset_px if trench_offset_px is not None else q["trench_offset_px"])
    tw = _u(trench_line_width_px if trench_line_width_px is not None else q["trench_line_width_px"])
    tip = float(tip_width_um if tip_width_um is not None else q["tip_width_um"])
    c = gf.Component()
    taper = c.add_ref(gf.components.edge_coupler_silicon(length=L, width1=width_um, width2=tip,
                                                         cross_section=core_wg), name="ssc_taper")
    if input_bend:
        bend = c.add_ref(_arc(RADIUS_UM, tilt, trench_wg(width=width_um)), name="input_bend")
        taper.connect("o1", bend.ports["o2"])
        start, o1 = bend.ports["o2"], bend.ports["o1"]
    else:
        o1 = taper.ports["o1"]
    xs_walls = gf.cross_section.cross_section(
        width=_u(cfg()["xsection"]["keepout_width_px"]), layer=layer("FILL_EXCL"), radius=None,
        sections=(gf.Section(width=tw, offset=off, layer=layer("DEEP_ETCH"), name="wall_p"),
                  gf.Section(width=tw, offset=-off, layer=layer("DEEP_ETCH"), name="wall_n")))
    walls = c.add_ref(gf.components.straight(length=L, cross_section=xs_walls), name="walls")  # o1 at origin, +x
    if input_bend:
        walls.connect("o1", start, allow_width_mismatch=True, allow_layer_mismatch=True)
    w = q["wedges"]
    wedges = c.add_ref(ssc_wedges(L, _u(w["length_px"]), _u(w["offset_px"]), _u(w["tip_len_px"]), _u(w["tip_w_px"]),
                                  _u(w["mid_w_px"]), _u(w["end_w_px"])), name="wedges")
    wedges.dcplx_trans = walls.dcplx_trans
    c.add_port("o1", port=o1)
    c.add_port("o2", port=taper.ports["o2"])
    c.info["teal_band"] = "chip-wide drawn region on SSC, owned by the die frame, not drawn here"
    return c


@gf.cell
def ssc_wedges(section_um: float, length_um: float, offset_um: float, tip_len_um: float, tip_w_um: float,
               mid_w_um: float, end_w_um: float) -> gf.Component:
    """The bright double-line wedges at the facet end of the SSC section (seen only in the pale die margin, from
    ~170 px before the facet): two gdsfactory tapers per side at +-offset_um from the core, a short pointed tip
    (tip_w -> mid_w over tip_len) then a slow widening to end_w at the facet. Same local frame as the section walls
    (start of the straight section at the origin, along +x, facet at x = section_um). Layer SSC. No ports."""
    c = gf.Component()
    x0 = section_um - length_um
    for sg in (-1, 1):
        for part, xa, la, w1, w2 in (("tip", x0, tip_len_um, tip_w_um, mid_w_um),
                                     ("body", x0 + tip_len_um, length_um - tip_len_um, mid_w_um, end_w_um)):
            t = c.add_ref(gf.components.taper(length=round(la, 3), width1=round(w1, 3), width2=round(w2, 3),
                                              layer=layer("SSC"), with_bbox=False),
                          name=f"wedge_{'n' if sg < 0 else 'p'}_{part}")
            t.dmove((round(xa, 3), round(sg * offset_um, 3)))
    return c


# --- 90-degree hybrid -------------------------------------------------------------------------------
def _hybrid_envelope(c: gf.Component, env: dict, Lm: float, Wm: float, Ls: float, Ws: float, y_sec0: float) -> None:
    """Measured trench envelope of the hybrid (config hybrid_90_two_section.trench_envelope, px margins outside the
    body edges, [west = local +y, east = local -y]): one straight-sided DEEP_ETCH outline (main-width part from the
    south taper to main_north_ext past the step, a straight step_taper to the secondary width, secondary-width part
    to the north taper) merged with the cell's
    add_trench band, and a FILL_EXCL box merged with the keep-out band."""
    hw, ys0, ys1 = Wm / 2, y_sec0, y_sec0 + Ws
    mw, me = (_u(v) for v in env["main_margin_px"])
    sw, se = (_u(v) for v in env["sec_margin_px"])
    xj = Lm + _u(env["main_north_ext_px"])
    st = [(-_u(d), hw + _u(a), -hw - _u(b)) for d, a, b in reversed(env["south_taper_px"])]
    st += [(xj, hw + mw, -hw - me), (xj + _u(env.get("step_taper_px", 0)), ys1 + sw, ys0 - se)]
    st += [(Lm + Ls + _u(d), ys1 + _u(a), ys0 - _u(b)) for d, a, b in env["north_taper_px"]]
    pts = [(x, yw) for x, yw, _ in st] + [(x, ye) for x, _, ye in reversed(st)]
    dbu = c.kcl.dbu
    kw, kx = [_u(v) for v in env["keepout_margin_px"]], [_u(v) for v in env["keepout_y_px"]]
    adds = {"DEEP_ETCH": kdb.Region(kdb.DPolygon([kdb.DPoint(x, y) for x, y in pts]).to_itype(dbu)),
            "FILL_EXCL": kdb.Region(kdb.DBox(-kx[0], -hw - kw[1], Lm + Ls + kx[1], hw + kw[0]).to_itype(dbu))}
    for name, reg in adds.items():
        li = c.kcl.layer(*layer(name))
        merged = (kdb.Region(c.shapes(li)) + reg).merged()
        c.shapes(li).clear()
        c.shapes(li).insert(merged)


@gf.cell
def hybrid_90_two_section(in_used: tuple[int, int] | None = None, trench: bool = True,
                          width_um: float = CORE_WIDTH_UM, envelope: bool = True, **overrides) -> gf.Component:
    """Two stacked MMI bodies (rectangles on WG): main (main_length x main_width, west face at x = 0, centred on
    y = 0) and a narrower secondary on its east face, flush with the -y side minus sec_inset. Finger ports are
    gf tapers: 7 input fingers on the west face (2 used, the rest end in tips), 3 step-side fingers on the main
    east face beside the secondary, 4 fingers on the secondary east face. See module docstring for port names.
    trench: add_trench band; envelope (with trench): the measured wider trench envelope and keep-out box around
    the bodies (config trench_envelope)."""
    def g(k: str) -> float:
        return float(overrides.get(k, cfg()["hybrid_90_two_section"][k]))

    used = tuple(in_used if in_used is not None else cfg()["hybrid_90_two_section"]["in_used"])
    tip = float(g("finger_tip_width_um"))
    Lm, Wm, Ls, Ws, ins = _u(g("main_length_px")), _u(g("main_width_px")), _u(g("sec_length_px")), \
        _u(g("sec_width_px")), _u(g("sec_inset_px"))
    c = gf.Component()
    m = c.add_ref(gf.components.rectangle(size=(Lm, Wm), layer=WG), name="main_body")
    m.dmove((0, -Wm / 2))
    y_sec0 = -Wm / 2 + ins
    s = c.add_ref(gf.components.rectangle(size=(Ls, Ws), layer=WG), name="secondary_body")
    s.dmove((Lm, y_sec0))

    def finger(x: float, y: float, w: float, L: float, narrow: float, east: bool, name: str):
        t = c.add_ref(gf.components.taper(length=L, width1=w, width2=narrow, cross_section=core_wg, with_bbox=False),
                      name=name)
        if east:
            t.dmove((x, y))
        else:
            t.drotate(180)
            t.dmove((x, y))
        return t.ports["o2"]

    ports: list = []
    n, pitch = int(g("in_fingers")), _u(g("in_finger_pitch_px"))
    for i in range(n):
        y = (i - (n - 1) / 2) * pitch
        p = finger(0, y, _u(g("in_finger_width_px")), _u(g("in_finger_length_px")),
                   width_um if i in used else tip, east=False, name=f"in_finger_{i}")
        if i in used:
            ports.append(p)
    east: list = []
    for i in range(int(g("step_fingers")))[::-1]:
        y = y_sec0 + Ws + _u(g("step_finger_offset_px")) + i * _u(g("step_finger_pitch_px"))
        east.append(finger(Lm, y, _u(g("step_finger_width_px")), _u(g("step_finger_length_px")), width_um, True,
                           f"step_finger_{i}"))
    n4, p4 = int(g("out_fingers")), _u(g("out_finger_pitch_px"))
    for i in range(n4)[::-1]:
        y = y_sec0 + Ws / 2 + (i - (n4 - 1) / 2) * p4
        east.append(finger(Lm + Ls, y, _u(g("out_finger_width_px")), _u(g("out_finger_length_px")), width_um, True,
                           f"out_finger_{i}"))
    for k, p in enumerate(ports + east, start=1):
        c.add_port(f"o{k}", port=p)
    if trench:
        add_trench(c)
        env = cfg()["hybrid_90_two_section"].get("trench_envelope")
        if envelope and env:
            _hybrid_envelope(c, env, Lm, Wm, Ls, Ws, y_sec0)
    c.info["port_roles"] = {"o1": "input (assumed finger)", "o2": "input (assumed finger)", "o3": "step dummy",
                            "o4": "step out", "o5": "step out", "o6": "north dummy", "o7": "north out",
                            "o8": "north out", "o9": "north dummy"}
    return c


# --- build, verify, gallery -------------------------------------------------------------------------
def placements() -> list[dict]:
    """(label, cell, reference/check placement) for verification and the gallery."""
    q = cfg()
    yj = q["y_junction"]
    out = [
        ("mmi2x2_tapered_split", mmi2x2_tapered_split(), q["mmi2x2_tapered_split"], 1.0, 60),
        ("y_junction adiabatic_split", y_junction("adiabatic_split"), yj["adiabatic_split"], 1.0, 60),
        ("y_junction merge", y_junction("merge"), yj["merge"], 1.0, 60),
        ("y_junction tap", y_junction("tap"), yj["tap"], 1.0, 60),
        ("curl_terminator hook", curl_terminator("hook"), q["curl_terminator"]["hook"], 2.0, 40),
        ("ssc_facet_port", ssc_facet_port(), q["ssc_facet_port"], 1.0, 60),
        ("hybrid_90_two_section", hybrid_90_two_section(), q["hybrid_90_two_section"], 0.35, 80),
    ]
    res = []
    for label, cell, d, scale, pad in out:
        for role in ("reference", "check"):
            pl = d.get(role)
            if pl and "anchor_px" in pl:
                res.append(dict(label=label, role=role, cell=cell, scale=scale, pad=pad, **pl))
    return res


def _placed(pl: dict):
    from render import place

    return place(pl["cell"], tuple(pl["anchor_px"]), rotation=pl["rotation"], mirror=pl["mirror"])


def _bbox_px(comp, pad: float):
    from geom import pad_bbox, um_to_px

    b = comp.dbbox()
    x0, y0 = um_to_px(b.left, b.top)
    x1, y1 = um_to_px(b.right, b.bottom)
    return pad_bbox((x0, y0, x1, y1), pad)


def compare_all(out_dir: Path) -> None:
    from render import compare

    out_dir.mkdir(parents=True, exist_ok=True)
    for pl in placements():
        comp = _placed(pl)
        name = f"{pl['label'].replace(' ', '_')}__{pl['role']}_{pl['id']}.png"
        compare(comp, _bbox_px(comp, pl["pad"]), pl["scale"] * 1.5, out_dir / name)


# Plain-word gallery row titles per placement label.
GALLERY_TITLES = {
    "mmi2x2_tapered_split": "Tapered 2x2 multimode interference splitter",
    "y_junction adiabatic_split": "Y junction, adiabatic splitter",
    "y_junction merge": "Y junction, combiner",
    "y_junction tap": "Y junction, tap",
    "curl_terminator hook": "Curl terminator, hook",
    "ssc_facet_port": "Facet spot-size converter",
    "hybrid_90_two_section": "90 degree hybrid",
}


def gallery(out_png: Path) -> Path:
    """One PNG: per reference instance a row micrograph | layout (true geometry, no render-only growth)."""
    from PIL import Image
    from render import micrograph, panels, render

    rows = []
    for pl in placements():
        if pl["role"] != "reference":
            continue
        comp = _placed(pl)
        bbox = _bbox_px(comp, pl["pad"])
        s = pl["scale"]
        if pl["label"].startswith("curl"):
            s = 2.0
        lay = render(comp, bbox, s, grow=False)
        mic = micrograph(bbox, s)
        rows.append(panels([mic, lay], ["Micrograph", "gdsfactory layout"], header=GALLERY_TITLES[pl["label"]]))
    # pack rows into columns of limited height
    max_h = 1500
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
    """All cells and variants side by side in one top cell `passives_cells`."""
    top = gf.Component("passives_cells")
    cells = [mmi2x2_tapered_split(), mmi2x2_tapered_split(with_dummy=False), y_junction("adiabatic_split"),
             y_junction("merge"), y_junction("tap"), curl_terminator("hook"), curl_terminator("long_curl"),
             ssc_facet_port(), hybrid_90_two_section(), gf.components.straight(length=100, cross_section=trench_wg())]
    x = 0.0
    for cell in cells:
        r = top << cell
        b = r.dbbox()
        r.dmove((x - b.left, -b.center().y))
        x += b.width() + 50
    return top


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare", action="store_true", help="write overlay checks to .scratch/w2a/")
    ap.add_argument("--no-gallery", action="store_true")
    a = ap.parse_args()
    out = ROOT / "outputs" / "cells"
    out.mkdir(parents=True, exist_ok=True)
    top = build_all()
    top.write_gds(out / "passives.gds", with_metadata=True)
    print(f"gds -> {out / 'passives.gds'}")
    if a.compare:
        compare_all(ROOT / ".scratch" / "w2a")
    if not a.no_gallery:
        gallery(out / "passives_gallery.png")


if __name__ == "__main__":
    main()
