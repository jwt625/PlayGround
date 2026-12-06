"""W3-D RX LO block subsystem `ss_rx_lo_block` (owner: W3-D). Parameters: config/rx_lo_block.yaml.

One parametric cell for both LO copies. Cell frame = W3-B's LO laser frame: as seen on screen for the unmirrored copy
(rx_lo2), origin = laser anchor. lo1 is the same cell placed mirrored (DCplxTrans(1, 180, True, ...)) at the rx_lo1
anchor, so the laser child sits at the identity and ends up exactly where W3-B placed it. The one per-copy topology
difference is `top_split`: 'laser' (lo1: Y right above the laser, one arm to the receiver, one to the WLL branch) or
'edge' (lo2: no split near the laser; the Y sits on the outer edge leg where the receiver U-turn starts).

Children (all direct):
  laser          ss_dbr_laser('lo') via dbr_laser.instance_cell (W3-B; mirrored text / lo1_north override inside)
  channel_top    trench_channel_s: wide DEEP_ETCH channel around the top output guide, wider above a raised-cosine
                 jog of its screen-west wall (lo2; screen east on the mirrored lo1)
  channel_bot    trench_channel: DEEP_ETCH rectangle around the bottom output guide
  (polygons)     bottom channel side walls: ISO_TRENCH bands + FILL_EXCL over the walled area (config bottom_walls)
  (polygon)      ISO_TRENCH frame line across the block below the DBR end (config frame_line)
  (polygons)     lower frame: thin ISO_TRENCH ring around the MPD pad pair (per instance, clipped by the block's
                 shapes) + its FILL_EXCL keep-out ring (per-frame fill clearance); moved here from config/fill.yaml
  top_feed, top_strip, top_sbend, top_section   laser o_n -> strip section -> S-bend -> contact section (top channel)
  feed_top       route o_n -> top Y stem (laser) or o_n -> arch -> edge leg -> edge Y stem (edge)
  split_top      passives.y_junction('merge') (arms R / angle per split type)
  rx_top         route: Y arm -> arch over the pad row -> edge leg -> U-turn -> receiver o_lo (laser) or
                 Y west arm -> U-turn -> receiver o_lo (edge)
  feed_bot       straight o_s -> bottom Y stem
  split_bot      passives.y_junction('merge')
  rx_bot         route: west arm -> U-turn -> leg up -> small jog -> other receiver o_lo
  mpd_feed       route: east arm -> S back to the MPD axis
  mpd            active.mpd_waveguide (W2-C rxlo_l2_mpd dimensions; tab measured to reach the right MPD pad)
  mpd_term       passives.curl_terminator (hook)
  (polygon)      DEEP_ETCH over the short MPD output guide between the output box and the curl
  mpd_pads       pads.jump_pad_array(misc_pad_rx_jumper_1 / _2) at the W2-D anchor of the copy
Routes are polylines with a circular arc at every corner (rx_receiver._smooth_points) extruded with trench_wg.

Ports (cell frame; px per instance printed by __main__):
  o_wll       optical, end of the Y arm that feeds the WLL branch (meets wll_path o_lo1 / o_lo2)
  o_rx_top    optical, end of the top-end receiver route (= W3-C o_lo of rx_top, facing north into it)
  o_rx_bot    optical, end of the bottom-end receiver route (= W3-C o_lo of rx_bot)
  e_mira, e_mirag, e_gain_ret, e_gain_comb, e_ph, e_phg, e_mirb   laser wirebond pads (from W3-B)
  e_mpd_pad_l, e_mpd_pad_r   MPD side pads (screen left / right; S edge), wirebond / jumper pads
Net labels: <instance>_<laser net> (W3-B nets), <instance>_mpd (MPD tab + right pad on lo2, left pad on lo1),
<instance>_mpd_jump (the other MPD pad: metal-isolated, joined only by the jumper wirebond, not drawn).

CLI (from scripts/): python -m pic.subsystems.rx_lo_block [--no-figures] [--checks]
  writes outputs/subsystems/rx_lo_block.gds (test top: both blocks + the four W3-C receivers) and the region figures
  outputs/subsystems/local_oscillator_LO1.png / _LO2.png (micrograph | layout, true geometry).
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
from geom import CONFIG, ROOT, layer, len_px_to_um, px_to_um, um_to_px  # noqa: E402

from pic.cells import active, pads, passives  # noqa: E402
from pic.cells.xsections import trench_wg  # noqa: E402
from pic.subsystems import dbr_laser, rx_receiver  # noqa: E402
from pic.subsystems.rx_receiver import _smooth_points  # noqa: E402

EPS_UM = 0.002  # radius shrink so tangent arcs that meet exactly still pass the fit test


@cache
def cfg() -> dict:
    return yaml.safe_load((CONFIG / "rx_lo_block.yaml").read_text())


def _u(px: float) -> float:
    return round(len_px_to_um(px), 4)


def _ref_origin() -> tuple[float, float]:
    return tuple(dbr_laser.cfg()["instances"]["rx_lo2"]["anchor_px"])


def _loc(pt_px) -> tuple[float, float]:
    """Reference (rx_lo2) absolute px -> cell um (origin = laser anchor, y up)."""
    ox, oy = _ref_origin()
    return (_u(pt_px[0] - ox), _u(-(pt_px[1] - oy)))


def block_trans(instance: str) -> kdb.DCplxTrans:
    """Placement of a copy = W3-B's placement of its laser."""
    d = dbr_laser.cfg()["instances"][cfg()["instances"][instance]["laser"]]
    return dbr_laser.instance_trans(d["anchor_px"], bool(d["mirror"]))


def own_x_to_ref(x_px: float, instance: str) -> float:
    """x in the instance's own absolute px -> reference px (mirror about the laser axis for mirrored copies)."""
    d = dbr_laser.cfg()["instances"][cfg()["instances"][instance]["laser"]]
    ax, rx = d["anchor_px"][0], _ref_origin()[0]
    return rx - (x_px - ax) if d["mirror"] else rx + (x_px - ax)


def receiver_port_local(rx_inst: str, port: str, instance: str) -> tuple[float, float]:
    """W3-C receiver port (absolute placement of copy rx_inst) in this block's cell frame (um)."""
    q = rx_receiver.cfg()["instances"][rx_inst]
    p = rx_receiver.ss_rx_receiver(rx_inst).ports[port]
    a = rx_receiver.instance_trans(q["anchor_px"], q["mirror"]) * kdb.DPoint(*p.center)
    b = block_trans(instance).inverted() * a
    return (round(b.x, 4), round(b.y, 4))


# --- routes -----------------------------------------------------------------------------------------------------
@gf.cell
def rxlo_route(points_um: tuple, radii_um: tuple) -> gf.Component:
    """Polyline (um) with a circular arc of radii_um[i] at inner corner i, extruded with trench_wg. o1 start, o2 end."""
    pts = _smooth_points(points_um, radii_um)
    c = gf.path.extrude(gf.Path(pts), cross_section=trench_wg())
    c.info["min_bend_radius"] = float(min(radii_um)) if radii_um else None
    return c


def _heading(port) -> tuple[float, float]:
    a = math.radians(port.orientation)
    return (math.cos(a), math.sin(a))


def _on_ray(p0, h, y=None, x=None) -> tuple[float, float]:
    """Point on the ray p0 + t h at the given y (or x)."""
    t = (y - p0[1]) / h[1] if y is not None else (x - p0[0]) / h[0]
    return (round(p0[0] + t * h[0], 4), round(p0[1] + t * h[1], 4))


def add_route(c: gf.Component, name: str, start, corners, end, radii_px) -> gf.ComponentReference:
    """Route from `start` (port or (x, y) um) through corner points (um) to `end` (port or (x, y) um)."""
    s = tuple(round(v, 4) for v in (start.center if hasattr(start, "center") else start))
    e = tuple(round(v, 4) for v in (end.center if hasattr(end, "center") else end))
    pts = (s, *[tuple(round(v, 4) for v in p) for p in corners], e)
    radii = tuple(round(_u(r) - EPS_UM, 4) for r in radii_px)
    return c.add_ref(rxlo_route(pts, radii), name=name)


def _ysplit(c: gf.Component, name: str, xy_um, rotation: float, radius_px: float, angle_deg: float):
    """W2-A y_junction('merge') with its junction (o1) at xy_um; rotation 90 = arms point north, -90 = south."""
    y = c.add_ref(passives.y_junction("merge", arm_radius_px=radius_px, arm_angle_deg=angle_deg), name=name)
    y.dcplx_trans = kdb.DCplxTrans(1.0, rotation, False, xy_um[0], xy_um[1])
    return y


@gf.cell
def trench_channel(width_um: float, length_um: float) -> gf.Component:
    """Wide trench channel (DEEP_ETCH rectangle, no ports) around a laser output guide; origin = bottom centre."""
    c = gf.Component()
    c.add_polygon([(-width_um / 2, 0), (width_um / 2, 0), (width_um / 2, length_um), (-width_um / 2, length_um)],
                  layer=layer("DEEP_ETCH"))
    return c


@gf.cell
def trench_channel_s(x_east_um: float, x_west_top_um: float, x_west_bot_um: float, y_top_um: float,
                     y_s_top_um: float, y_s_bot_um: float, y_bot_um: float, n_s: int = 16) -> gf.Component:
    """Wide trench channel (DEEP_ETCH polygon, no ports) with a straight +x wall and a -x wall that jogs from
    x_west_top_um (y above y_s_top_um) to x_west_bot_um (y below y_s_bot_um) along a raised cosine of n_s segments.
    Coordinates are in the parent frame (um, y up); y_top_um > y_s_top_um > y_s_bot_um > y_bot_um."""
    c = gf.Component()
    s = [(x_west_top_um + (x_west_bot_um - x_west_top_um) * (1 - math.cos(math.pi * k / n_s)) / 2,
          y_s_top_um + (y_s_bot_um - y_s_top_um) * k / n_s) for k in range(n_s + 1)]
    pts = [(x_east_um, y_bot_um), (x_east_um, y_top_um), (x_west_top_um, y_top_um), *s, (x_west_bot_um, y_bot_um)]
    c.add_polygon([(round(x, 4), round(y, 4)) for x, y in pts], layer=layer("DEEP_ETCH"))
    return c


def _channel_top(c: gf.Component, name: str, y0_px: float, y1_px: float) -> None:
    """Top output channel from y0_px (north end) to y1_px (DBR end), walls from config channel.top_walls_px."""
    w = cfg()["channel"]["top_walls_px"]
    ys_top, ys_bot = w["jog_y_px"]
    c.add_ref(trench_channel_s(_u(w["east_px"]), _u(w["west_top_px"]), _u(w["west_bot_px"]), _loc((0, y0_px))[1],
                               _loc((0, ys_top))[1], _loc((0, ys_bot))[1], _loc((0, y1_px))[1]), name=name)


def _channel(c: gf.Component, name: str, y0_px: float, y1_px: float) -> None:
    hw = _u(cfg()["channel"]["half_width_px"])
    _, ya = _loc((0, y0_px))
    _, yb = _loc((0, y1_px))
    r = c.add_ref(trench_channel(round(2 * hw, 4), round(abs(ya - yb), 4)), name=name)
    r.dmove((0.0, min(ya, yb)))


@gf.cell
def lo_contact_section(length_px: float, stripe_pitch_px: float, stripe_w_px: float, t_y_px: tuple,
                       t_arm_y_px: tuple, t_w_px: float, arm_reach_px: float, lead_offset_px: float,
                       lead_w_px: float, lead_y_px: tuple, lead_joint_px: tuple) -> gf.Component:
    """Contacted waveguide section in the LO top output channel. Identity [assumed]: carrier-injection (PIN-type)
    section, e.g. an attenuator / phase section; seen: three bright parallel stripes (centre on the guide, two at
    +-stripe_pitch), gold T contacts at the south end of both outer stripes reaching the channel walls, and one gold
    lead from the north end of the +y stripe running north along the channel side. Stripes on VIAC (contact
    stripes), contacts on M3; the core (trench_wg) runs through. Local frame: o1 (south end) at the origin, light
    along +x (place rotated 90: local +y = screen west on the unmirrored copy). Along-values (t_y_px, lead_y_px,
    ...) are px measured from the south end (o1) going north. Ports o1, o2."""
    c = gf.Component()
    L = _u(length_px)
    core = c.add_ref(gf.components.straight(length=L, cross_section=trench_wg()), name="core")
    c.add_ports(core.ports)
    hw = _u(stripe_w_px) / 2
    for k in (-1, 0, 1):
        y = k * _u(stripe_pitch_px)
        c.add_polygon([(0, y - hw), (L, y - hw), (L, y + hw), (0, y + hw)], layer=layer("VIAC"))
    m3 = kdb.Region()
    tw = _u(t_w_px) / 2
    for k in (-1, 1):
        y = k * _u(stripe_pitch_px)
        m3.insert(kdb.DBox(_u(t_y_px[0]), y - tw, _u(t_y_px[1]), y + tw).to_itype(0.001))
        y1 = k * _u(arm_reach_px)
        m3.insert(kdb.DBox(_u(t_arm_y_px[0]), min(y, y1), _u(t_arm_y_px[1]), max(y, y1)).to_itype(0.001))
    lo, lw = _u(lead_offset_px), _u(lead_w_px) / 2
    m3.insert(kdb.DBox(_u(lead_y_px[0]), lo - lw, _u(lead_y_px[1]), lo + lw).to_itype(0.001))
    m3.insert(kdb.DBox(_u(lead_joint_px[0]), _u(stripe_pitch_px) - tw, _u(lead_joint_px[1]), lo + lw)
              .to_itype(0.001))
    c.add_polygon(m3.merged(), layer=layer("M3"))
    c.info["identity"] = "contacted waveguide section [assumed: PIN-type attenuator / phase section]"
    return c


@gf.cell
def lo_strip_section(length_px: float, strip_w_px: float) -> gf.Component:
    """Thin strip over the guide in the LO top output channel. Identity [assumed]: thin-film strip (drawn on
    HEATER) centred on the guide; no leads resolvable at 10x. Seen: a ~16 px wide strip outlined by two dark edge
    lines. The core (trench_wg) runs through. o1 (south end) at the origin, light along +x. Ports o1, o2."""
    c = gf.Component()
    L = _u(length_px)
    core = c.add_ref(gf.components.straight(length=L, cross_section=trench_wg()), name="core")
    c.add_ports(core.ports)
    hw = _u(strip_w_px) / 2
    c.add_polygon([(0, -hw), (L, -hw), (L, hw), (0, hw)], layer=layer("HEATER"))
    c.info["identity"] = "thin strip over the guide [assumed: heater-like film, no visible leads]"
    return c


def _top_devices(c: gf.Component, o_n, instance: str):
    """Chain from the laser o_n northward: straight -> strip section -> S-bend (jog to the contact-section axis) ->
    contact section. Returns the north port of the contact section (screen north, on the device axis)."""
    d = cfg()["top_devices"]
    st, cs = d["strip"], d["contact_section"]
    y_strip_s, y_strip_n = st["y_px"]
    y_cs_s, y_cs_n = cs["y_px"]
    dev_x = _loc((own_x_to_ref(cfg()["instances"][instance]["top_device_x_px"], instance), 0))[0]
    feed = c.add_ref(gf.components.straight(length=round(_loc((0, y_strip_s))[1] - o_n.center[1], 4),
                                            cross_section=trench_wg()), name="top_feed")
    feed.connect("o1", o_n)
    strip = c.add_ref(lo_strip_section(y_strip_s - y_strip_n, st["w_px"]), name="top_strip")
    strip.connect("o1", feed.ports["o2"])
    dy = round(dev_x - strip.ports["o2"].center[0], 4)  # screen-east jog (um)
    L = round(_loc((0, y_cs_s))[1] - strip.ports["o2"].center[1], 4)
    sb = c.add_ref(gf.components.bend_s(size=(L, -dy), cross_section=trench_wg()), name="top_sbend")
    sb.connect("o1", strip.ports["o2"])
    sec = c.add_ref(lo_contact_section(y_cs_s - y_cs_n, cs["stripe_pitch_px"], cs["stripe_w_px"],
                                       tuple(y_cs_s - v for v in cs["t_y_px"][::-1]),
                                       tuple(y_cs_s - v for v in cs["t_arm_y_px"][::-1]), cs["t_w_px"],
                                       cs["arm_reach_px"], cs["lead_offset_px"], cs["lead_w_px"],
                                       tuple(y_cs_s - v for v in cs["lead_y_px"][::-1]),
                                       tuple(y_cs_s - v for v in cs["lead_joint_y_px"][::-1])), name="top_section")
    sec.connect("o1", sb.ports["o2"])
    if abs(sec.ports["o2"].center[0] - dev_x) > 0.01:
        raise ValueError(f"contact section off its axis: {sec.ports['o2'].center[0]} vs {dev_x}")
    return sec.ports["o2"]


def _frame_line(c: gf.Component) -> None:
    """ISO_TRENCH strip below the DBR end (config frame_line, ref px), from the LO channel to the route band."""
    f = cfg()["frame_line"]
    (xa, ya), (xb, yb) = _loc((f["x_px"][0], f["y_px"][0])), _loc((f["x_px"][1], f["y_px"][1]))
    c.add_polygon([(xa, ya), (xb, ya), (xb, yb), (xa, yb)], layer=layer("ISO_TRENCH"))


def _bottom_walls(c: gf.Component, instance: str) -> None:
    """Side walls of the bottom channel (config bottom_walls, x per instance in own px): two ISO_TRENCH bands from the
    laser frame bottom ring to the split, plus FILL_EXCL over the walled area (no fill between wall and band)."""
    w = cfg()["bottom_walls"]
    hw = _u(w["ring_px"]) / 2
    ya, yb = (_loc((0, y))[1] for y in w["y_px"])
    xs = sorted(_loc((own_x_to_ref(x, instance), 0))[0] for x in cfg()["instances"][instance]["bottom_wall_x_px"])
    for x in xs:
        c.add_polygon([(x - hw, yb), (x + hw, yb), (x + hw, ya), (x - hw, ya)], layer=layer("ISO_TRENCH"))
    c.add_polygon([(xs[0] - hw, yb), (xs[1] + hw, yb), (xs[1] + hw, ya), (xs[0] - hw, ya)], layer=layer("FILL_EXCL"))


FRAME_CLIP_LAYERS = ("WG", "FILL_EXCL", "DEEP_ETCH", "IIIV", "PD_ABS", "HEATER", "N", "P", "M1", "M2", "M3",
                     "PADOPEN", "ISO_TRENCH", "TEXT", "WINDOW")  # same clip set as the die-level trench pass


def _lower_frame(c: gf.Component, instance: str) -> None:
    """Thin ISO_TRENCH frame around the MPD pad pair below the frame line (per instance: the two copies differ by up to
    ~20 px from a mirror), a ring of ring_px centred on the measured centre line, clipped by every shape already in
    the block (so it shows only in the open field), plus a FILL_EXCL ring = the unclipped ring grown by
    fill_clear_px - fill FILL_EXCL clearance, so the die fill keeps the measured per-frame distance."""
    f = cfg()["instances"][instance]["lower_frame"]
    dbu = c.kcl.dbu
    pts = [kdb.DPoint(*_loc((own_x_to_ref(x, instance), y))) for x, y in f["points_px"]]
    poly = kdb.Region(kdb.DPolygon(pts).to_itype(dbu))
    w = round(_u(f["ring_px"]) / dbu)
    ring = poly.sized(w // 2) - poly.sized(-(w - w // 2))
    clip = kdb.Region()
    for nm in FRAME_CLIP_LAYERS:
        clip += kdb.Region(c.begin_shapes_rec(c.kcl.layer(*layer(nm))))
    c.add_polygon((ring - clip.merged()).merged(), layer=layer("ISO_TRENCH"))
    grow = round(_u(f["fill_clear_px"] - cfg()["lower_frame_fill_excl_clearance_px"]) / dbu)
    c.add_polygon(ring.sized(grow).merged(), layer=layer("FILL_EXCL"))


# --- the subsystem ----------------------------------------------------------------------------------------------
@gf.cell(check_instances=False)  # Y arms and route ends are off-grid angles
def ss_rx_lo_block(instance: str = "lo2") -> gf.Component:
    """LO laser + top-end split / receiver route + bottom-end split / U-turn / monitor PD for one copy. instance: key
    of config `instances`. See the module docstring for ports."""
    q = cfg()
    ins = q["instances"][instance]
    c = gf.Component()

    laser = c.add_ref(dbr_laser.instance_cell(ins["laser"]), name="laser")
    for pn in dbr_laser.PAD_PORTS:
        c.add_port(f"e_{pn}", port=laser.ports[f"e_{pn}"])
    dbr_laser.label_nets(c, laser.ports, "lo", instance)

    rt = q["rx_top"]
    y_top = _loc((0, rt["top_y_px"]))[1]
    leg_x = _loc((rt["leg_x_px"], 0))[0]
    u_bot = _loc((0, rt["u_bottom_y_px"]))[1]
    u_c2x = _loc((rt["u_corner2_x_px"], 0))[0]
    app_y = _loc((0, rt["approach_y_px"]))[1]
    lo_top = receiver_port_local(ins["rx_top"], "o_lo", instance)
    lo_top_end = (lo_top[0], app_y)

    # top channel
    y0, y1 = ins["top_channel_y_px"]
    _channel_top(c, "channel_top", y0, y1)

    o_n = _top_devices(c, laser.ports["o_n"], instance)  # strip, S-bend, contact section (audit 1A H1)
    if ins["top_split"] == "laser":
        s = q["top_split_at_laser"]
        yj = _loc((0, s["junction_y_px"]))[1]
        feed = c.add_ref(gf.components.straight(length=round(yj - o_n.center[1], 4), cross_section=trench_wg()),
                         name="feed_top")
        feed.connect("o1", o_n)
        sp = _ysplit(c, "split_top", feed.ports["o2"].center, 90.0, s["arm_radius_px"], s["arm_angle_deg"])
        arm_rx, arm_wll = (sp.ports["o2"], sp.ports["o3"]) if s["wll_arm"] == "west" else (sp.ports["o3"],
                                                                                           sp.ports["o2"])
        c1 = _on_ray(arm_rx.center, _heading(arm_rx), y=y_top)
        rtop = add_route(c, "rx_top", arm_rx, [c1, (leg_x, y_top), (leg_x, u_bot), (u_c2x, u_bot), lo_top_end], lo_top,
                  [s["arch_corner_r_px"], rt["far_corner_r_px"], rt["u_r1_px"], rt["u_r2_px"], rt["approach_r_px"]])
    else:
        s = q["top_split_at_edge"]
        yj = _loc((0, s["junction_y_px"]))[1]
        feed = add_route(c, "feed_top", o_n, [(o_n.center[0], y_top), (leg_x, y_top)], (leg_x, yj),
                         [s["arch_corner_r_px"], rt["far_corner_r_px"]])
        sp = _ysplit(c, "split_top", (leg_x, yj), -90.0, s["arm_radius_px"], s["arm_angle_deg"])
        # rotation -90: o2 = west arm, o3 = east arm
        arm_rx, arm_wll = (sp.ports["o2"], sp.ports["o3"]) if s["wll_arm"] == "east" else (sp.ports["o3"],
                                                                                           sp.ports["o2"])
        c1 = _on_ray(arm_rx.center, _heading(arm_rx), y=u_bot)
        rtop = add_route(c, "rx_top", arm_rx, [c1, (u_c2x, u_bot), lo_top_end], lo_top,
                  [rt["u_r1_px"], rt["u_r2_px"], rt["approach_r_px"]])
    c.add_port("o_wll", port=arm_wll)
    c.add_port("o_rx_top", port=rtop.ports["o2"])

    # bottom end
    b = q["bottom"]
    yb0, yb1 = q["bottom_channel_y_px"]
    _channel(c, "channel_bot", yb0, yb1)
    _bottom_walls(c, instance)
    _frame_line(c)
    o_s = laser.ports["o_s"]
    yjb = _loc((0, b["junction_y_px"]))[1]
    fb = c.add_ref(gf.components.straight(length=round(o_s.center[1] - yjb, 4), cross_section=trench_wg()),
                   name="feed_bot")
    fb.connect("o1", o_s)
    spb = _ysplit(c, "split_bot", fb.ports["o2"].center, -90.0, b["arm_radius_px"], b["arm_angle_deg"])
    arm_u, arm_m = spb.ports["o2"], spb.ports["o3"]  # west -> U-turn, east -> MPD

    # U-turn: semicircle continuing the west arm (radius from the measured leg x), then up the leg
    leg_b = _loc((own_x_to_ref(ins["bottom_leg_x_px"], instance), 0))[0]
    th = math.radians(b["arm_angle_deg"])
    ax, ay = arm_u.center
    r_u = (ax - leg_b) / (1 + math.cos(th))
    y_ub = ay - r_u * (1 - math.sin(th))
    cu1 = _on_ray(arm_u.center, _heading(arm_u), y=y_ub)
    lo_bot = receiver_port_local(ins["rx_bot"], "o_lo", instance)
    yu = _loc((0, b["approach_upper_y_px"]))[1]
    yl = _loc((0, b["approach_lower_y_px"]))[1]
    r_u_px = r_u / len_px_to_um(1.0)
    rbot = add_route(c, "rx_bot", arm_u, [cu1, (leg_b, y_ub), (leg_b, yu), (lo_bot[0], yl)], lo_bot,
              [r_u_px, r_u_px, b["approach_r_px"], b["approach_r_px"]])
    c.add_port("o_rx_bot", port=rbot.ports["o2"])

    # monitor PD on the east arm
    m = q["mpd"]
    md = active.cfg()["mpd_waveguide"]["instances"][m["w2c_instance"]]  # dimensions + tab: W2-C instance (no override)
    tabs = tuple(tuple(sorted(t.items())) for t in md["tabs"])
    mpd = c.add_ref(active.mpd_waveguide(body_len_px=md["body_len_px"], box_in_px=md["box_in_px"],
                                         box_out_px=md["box_out_px"], out_len_px=md["out_len_px"],
                                         gnd_sides=tuple(md["gnd_sides"]), tabs=tabs), name="mpd")
    mpd.drotate(-90)
    mx, my = _loc(md["o1_px"])
    mpd.dmove((mx - mpd.ports["o1"].center[0], my - mpd.ports["o1"].center[1]))
    cm1 = _on_ray(arm_m.center, _heading(arm_m), x=mx)
    add_route(c, "mpd_feed", arm_m, [cm1], mpd.ports["o1"], [b["mpd_corner_r_px"]])
    cu = m["curl"]
    term = c.add_ref(passives.curl_terminator("hook", straight_length_px=cu["straight_length_px"],
                                              radii_px=tuple(cu["radii_px"]), angles_deg=tuple(cu["angles_deg"]),
                                              turn=int(cu["turn"]), trench=True,
                                              trench_width_px=cu["trench_width_px"]), name="mpd_term")
    term.connect("o1", mpd.ports["o2"])
    # trench band over the short bare output guide between the MPD output box and the curl (the micrograph trench
    # runs on from the box into the hook; L-FIX 2026-12-06): curl trench width, from the box end (o2 - out_len) to o2
    (ox, oy), tw, ol = mpd.ports["o2"].center, _u(cu["trench_width_px"]), _u(md["out_len_px"])
    a = math.radians(mpd.ports["o2"].orientation)
    ux, uy = -math.cos(a), -math.sin(a)  # from o2 back into the MPD (port orientation points out of the device)
    nx, ny = -uy * tw / 2, ux * tw / 2
    c.add_polygon([(ox + nx, oy + ny), (ox - nx, oy - ny), (ox - nx + ux * ol, oy - ny + uy * ol),
                   (ox + nx + ux * ol, oy + ny + uy * ol)], layer=layer("DEEP_ETCH"))

    # MPD side pads at the W2-D anchor of this copy (placed unmirrored in absolute coordinates)
    jid = ins["jump_pads"]
    ja = pads.cfg()["jump_pad"]["arrays"][jid]
    jp = c.add_ref(pads.jump_pad_array(jid), name="mpd_pads")
    jp.dcplx_trans = block_trans(instance).inverted() * kdb.DCplxTrans(1.0, 0.0, False, *px_to_um(*ja["anchor_px"]))
    c.add_port("e_mpd_pad_l", port=jp.ports["e1"])
    c.add_port("e_mpd_pad_r", port=jp.ports["e2"])
    # the MPD tab (cell +y = screen east on the unmirrored copy) lands on the east pad of the frame
    tab_pad, other = ("e_mpd_pad_r", "e_mpd_pad_l") if not dbr_laser.cfg()["instances"][ins["laser"]]["mirror"] \
        else ("e_mpd_pad_l", "e_mpd_pad_r")
    pads.net_label_port(c, c.ports[tab_pad], f"{instance}_mpd")
    pads.net_label_port(c, mpd.ports["e1"], f"{instance}_mpd", inset_um=3.0)
    pads.net_label_port(c, c.ports[other], f"{instance}_mpd_jump")
    _lower_frame(c, instance)  # last: clipped by everything above
    c.info["instance"] = instance
    c.info["bottom_u_radius_px"] = round(r_u_px, 1)
    return c


# --- test top, figures, checks ----------------------------------------------------------------------------------
def placed_top(with_receivers: bool = True) -> gf.Component:
    top = gf.Component("rx_lo_block_test")
    for name in cfg()["instances"]:
        r = top.add_ref(ss_rx_lo_block(name), name=name)
        r.dcplx_trans = block_trans(name)
    if with_receivers:
        for name, q in rx_receiver.cfg()["instances"].items():
            r = top.add_ref(rx_receiver.ss_rx_receiver(name), name=name)
            r.dcplx_trans = rx_receiver.instance_trans(q["anchor_px"], q["mirror"])
    return top


def instance_bbox_px(name: str, pad: float = 80) -> tuple[int, int, int, int]:
    b = ss_rx_lo_block(name).dbbox().transformed(block_trans(name))
    x0, y0 = um_to_px(b.left, b.top)
    x1, y1 = um_to_px(b.right, b.bottom)
    return (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad))


def port_table(name: str) -> list[str]:
    t = block_trans(name)
    rows = []
    for p in ss_rx_lo_block(name).ports:
        a = t * kdb.DPoint(*p.center)
        x, y = um_to_px(a.x, a.y)
        o = (t * kdb.DCplxTrans(1.0, p.orientation, False, 0, 0)).angle % 360
        rows.append(f"{name}.{p.name:14s} px ({x:8.1f}, {y:8.1f}) orient {o:5.1f}")
    return rows


# 1:1 / 1:2 verification windows (image px) per instance: junctions, curls, receiver entries
DETAIL = {
    "lo1": {"top_split": (12950, 2150, 13450, 2850), "te1_entry": (12350, 6650, 12850, 7250),
            "bot_split": (12900, 14600, 13400, 15750), "mpd_curl": (12950, 16350, 13300, 16750),
            "tm1_entry": (13950, 6650, 14400, 7100)},
    "lo2": {"edge_split": (17450, 6550, 17950, 7450), "tm2_entry": (16450, 6650, 16950, 7250),
            "bot_split": (15950, 14600, 16450, 15750), "mpd_curl": (16100, 16350, 16450, 16750),
            "te2_entry": (14900, 6650, 15350, 7100)},
}


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--details", action="store_true", help="also write 1:1 detail figures to .scratch/W3-D/")
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--scale", type=float, default=0.25)
    a = ap.parse_args()
    out = ROOT / "outputs" / "subsystems"
    out.mkdir(parents=True, exist_ok=True)
    top = placed_top()
    gds = out / "rx_lo_block.gds"
    top.write_gds(gds, with_metadata=True)
    print(f"gds -> {gds}")
    for name in cfg()["instances"]:
        print(f"  {name}: bottom U radius {ss_rx_lo_block(name).info['bottom_u_radius_px']} px")
        for row in port_table(name):
            print("   ", row)
    if not a.no_figures:
        from roi_figure import roi_figure

        for name in cfg()["instances"]:
            roi_figure(top, instance_bbox_px(name), a.scale, out / f"local_oscillator_{name.upper()}.png")
    if a.details:
        from roi_figure import roi_figure

        sd = ROOT / ".scratch" / "W3-D"
        for name, wins in DETAIL.items():
            for k, bb in wins.items():
                roi_figure(top, bb, 1.0, sd / f"detail_{name}_{k}.png")
    if a.checks:
        import checks

        checks.run(checks.load(gds))


if __name__ == "__main__":
    main()
