"""Metal routing: chip-edge entries -> heater via ports, with gdsfactory routing calls.

The nets are data (NETS below); geometry comes only from gf.routing.route_bundle_electrical /
gf.routing.route_single on the generic-PDK 'metal_routing' cross-section (M3 49/0) with sharp
wire corners. Edge-entry positions and widths live in config/components.yaml (electrical:);
corner and landing points (image px, x right, y down) were read off the pixel-traced bars of
scripts/layout/metal.py and references/target_micrograph.png.

Terminology
- entry:   chip-edge port (left edge x = edge_left_x_px, or bottom edge y = edge_bottom_y_px).
- corners: Manhattan corner points of the trace centreline, in order from the edge.
- land:    measured end point of the trace on the heater contact. The terminal port is the
           heater's via-face port <port>_<face> (face = the via side the trace enters through:
           e1 from the west, e3 from the east, e4 from below), moved to `land`. Its offset from
           the via-face centre is reported; the trace overlaps the via stack (checked).
- branch:  contact block wider than the via stack: a route_single from the via-face port itself
           to the measured block end (width electrical.branch_width_px).
- group:   route_bundle group. A bundle leg runs edge -> first junction (left_l: one L-turn,
           bottom groups: straight). Corners beyond that form a tail routed with route_single
           from the junction; the two legs overlap by a full corner square at the junction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gdsfactory as gf
from gdsfactory.component import Component

from .chip import Frame

Pt = tuple[float, float]

# image-frame unit vectors -> GDS orientation of a port facing that way
_ORIENT = {(1, 0): 0, (-1, 0): 180, (0, -1): 90, (0, 1): 270}
_FACE_ORIENT = {"e1": 180, "e2": 90, "e3": 0, "e4": 270}


@dataclass(frozen=True)
class Net:
    entry: str                  # config electrical.left / .bottom key
    port: str                   # heater via, e.g. "ps1_l" (ports <port>_e1..e4 on the chip)
    face: str                   # via face the trace enters through
    land: Pt                    # px, trace end on the contact
    corners: tuple[Pt, ...] = ()
    group: str | None = None    # route_bundle group, None = route_single
    also: tuple[str, ...] = ()  # other vias on the same node
    branch: tuple[str, str, Pt] | None = None  # (via, face, end px): contact extension routed from that via port
    note: str = ""


# Left edge, top to bottom. Bottom edge, left to right.
NETS: list[Net] = [
    Net("L01", "ps1_l", "e1", (190.5, 106.75), note="straight run onto the left contact of ps1"),
    Net("L02", "ps2_l", "e1", (440.0, 145.5), also=("ps1_r",), branch=("ps1_r", "e4", (400.9, 145.0)),
        note="straight run under ps1/ps2 to ps2_l; ps1_r contact block bridges down into it; same node as L07"),
    Net("L03", "vh1_top", "e1", (156.0, 182.75), corners=((110.5, 220.6), (110.5, 182.75)),
        note="staircase jog up 38 px"),
    Net("L04", "vh1_bot", "e1", (150.0, 426.6), note="straight"),
    Net("L05", "vh2_top", "e1", (258.0, 182.75), corners=((212.5, 506.6), (212.5, 182.75)), group="left_l"),
    Net("L06", "vh2_bot", "e4", (250.0, 410.0), corners=((250.0, 550.4),), group="left_l"),
    Net("L07", "ps2_l", "e4", (426.5, 140.0), corners=((286.4, 596.4), (286.4, 190.0), (426.5, 190.0)),
        group="left_l", note="loop up x 286 and back east to ps2_l; same node as L02"),
    Net("L08", "mzi1_bot_l", "e4", (328.4, 403.0), corners=((328.4, 641.0),), group="left_l"),
    Net("L09", "mzi1_bot_r", "e4", (534.1, 403.0), corners=((534.1, 681.35),), group="left_l"),
    Net("L10", "ps2_r", "e4", (643.5, 148.0), corners=((570.9, 724.35), (570.9, 171.5), (643.5, 171.5)),
        group="left_l", note="narrow 15 px tail between ps2_r and vh3_top"),
    Net("L11", "vh3_top", "e1", (648.0, 201.0), corners=((613.0, 770.6), (613.0, 201.0)), group="left_l"),
    Net("L12", "vh3_bot", "e4", (652.2, 411.0), corners=((652.2, 816.6),), group="left_l"),
    Net("L13", "ps3_l", "e4", (692.1, 160.0), corners=((692.1, 861.0),), group="left_l"),
    Net("L14", "mzi2_bot_l", "e4", (725.15, 417.0), corners=((725.15, 903.0),), group="left_l"),
    Net("B01", "mzi2_bot_r", "e4", (922.25, 418.0), group="bottom"),
    Net("B02", "ps3_r", "e3", (893.0, 169.5), corners=((958.9, 169.5),), group="bottom"),
    Net("B03", "vh4_top", "e1", (1050.0, 182.0), corners=((993.8, 290.0), (1020.25, 290.0), (1020.25, 182.0)),
        group="bottom", note="staircase jog right 26 px"),
    Net("B04", "vh4_bot", "e4", (1034.1, 405.0), group="bottom"),
    Net("B05", "ps4_l", "e4", (1078.0, 172.0), group="bottom"),
    Net("B06", "mzi3_bot_l", "e4", (1112.3, 403.0), group="bottom"),
    Net("B07", "mzi3_bot_r", "e4", (1341.6, 414.0), group="bottom_right", branch=("mzi3_bot_r", "e2", (1327.3, 395.0)),
        note="contact block x 1317.5-1342, y 395-440 above the via"),
    Net("B08", "ps4_r", "e4", (1299.9, 172.0), corners=((1385.5, 299.25), (1299.9, 299.25)),
        group="bottom_right", note="staircase jog left 86 px"),
]

# corners inside the bundle leg (rest is the tail)
BUNDLE_CORNERS = {"left_l": 1, "bottom": 0, "bottom_right": 0}


def _unit(a: Pt, b: Pt) -> tuple[int, int]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if abs(dx) > 1e-9 and abs(dy) > 1e-9:
        raise ValueError(f"non-Manhattan segment {a} -> {b}")
    return (int(dx > 0) - int(dx < 0), int(dy > 0) - int(dy < 0))


@dataclass
class _Ctx:
    c: Component
    f: Frame
    layer: Any
    xs: str
    routes: dict[str, list[Any]] = field(default_factory=dict)  # net entry -> ManhattanRoutes

    def port(self, name: str, xy_px: Pt, orient: float, w_px: float) -> gf.Port:
        x, y = self.f.p(*xy_px)
        return gf.Port(name, center=(round(x, 3), round(y, 3)), width=self.f.w(w_px), orientation=orient,
                       layer=self.layer, port_type="electrical")

    def single(self, net: str, p1: gf.Port, p2: gf.Port, w_px: float, waypoints_px: list[Pt]) -> None:
        r = gf.routing.route_single(
            self.c, p1, p2, cross_section=gf.get_cross_section(self.xs, width=self.f.w(w_px)),
            bend="wire_corner", port_type="electrical", allow_width_mismatch=True, auto_taper=False,
            waypoints=[self.f.p(*p) for p in waypoints_px] or None,
        )
        self.routes.setdefault(net, []).append(r)


def _path(net: Net, start: Pt) -> list[Pt]:
    return [start, *net.corners, net.land]


def add_metal(c: Component, cfg: dict[str, Any]) -> dict[str, Any]:
    """Add edge ports and all metal routes to the chip; returns {'routes', 'nets', 'frame'}."""
    el = cfg["electrical"]
    f = Frame(float(cfg["scale"]["um_per_px"]), float(cfg["image"]["height_px"]))
    ctx = _Ctx(c=c, f=f, layer=gf.get_layer(gf.get_cross_section(el["cross_section"]).layer), xs=el["cross_section"])
    x_edge, y_edge = float(el["edge_left_x_px"]), float(el["edge_bottom_y_px"])

    def entry(net: Net) -> tuple[Pt, float, gf.Port]:
        if net.entry in el["left"]:
            y, w = el["left"][net.entry]
            xy: Pt = (x_edge, float(y))
            p = ctx.port(f"edge_{net.entry}", xy, 0, w)
        else:
            x, w = el["bottom"][net.entry]
            xy = (float(x), y_edge)
            p = ctx.port(f"edge_{net.entry}", xy, 90, w)
        c.add_port(p.name, port=p)
        return xy, float(w), p

    def landing(net: Net, w_px: float) -> gf.Port:
        _ = c.ports[f"{net.port}_{net.face}"]  # the via face must exist
        return ctx.port(f"land_{net.entry}", net.land, _FACE_ORIENT[net.face], w_px)

    starts = {n.entry: entry(n) for n in NETS}

    # ---------------------------------------------------------------- bundles + tails
    groups: dict[str, list[Net]] = {}
    for n in NETS:
        if n.group:
            groups.setdefault(n.group, []).append(n)
    for gname, nets in groups.items():
        k = BUNDLE_CORNERS[gname]
        wb = float(el["bundle_width_px"][gname])
        p1s, p2s, tails = [], [], []
        for n in nets:
            xy0, _, p1 = starts[n.entry]
            path = _path(n, xy0)
            if len(path) - 2 <= k:  # no tail: bundle leg ends on the contact
                p2s.append(landing(n, wb))
                tails.append(None)
            else:
                j = path[k + 1]                     # junction = first corner after the bundle leg
                d_in, d_out = _unit(path[k], j), _unit(j, path[k + 2])
                wt = float(el["tail_width_px"][n.entry])
                end = (j[0] + d_in[0] * wt / 2, j[1] + d_in[1] * wt / 2)
                p2s.append(ctx.port(f"j_{n.entry}", end, _ORIENT[(-d_in[0], -d_in[1])], wb))
                tails.append((n, j, d_out, wt))
            p1s.append(p1)
        routes = gf.routing.route_bundle_electrical(
            c, p1s, p2s, cross_section=gf.get_cross_section(ctx.xs, width=f.w(wb)),
            separation=f.L(1.0), auto_taper=False, raise_on_error=True,
        )
        for n, p1, r in zip(nets, p1s, routes, strict=True):
            b0 = r.backbone[0]
            if abs(b0.x * c.kcl.dbu - p1.center[0]) > 0.01 or abs(b0.y * c.kcl.dbu - p1.center[1]) > 0.01:
                raise RuntimeError(f"route_bundle returned routes out of port order at {n.entry}")
            ctx.routes.setdefault(n.entry, []).append(r)
        for t in tails:
            if t is None:
                continue
            n, j, d_out, wt = t
            start = (j[0] - d_out[0] * wb / 2, j[1] - d_out[1] * wb / 2)
            p1 = ctx.port(f"t_{n.entry}", start, _ORIENT[d_out], wt)
            path = _path(n, starts[n.entry][0])
            ctx.single(n.entry, p1, landing(n, wt), wt, list(path[k + 2:-1]))

    # ---------------------------------------------------------------- single routes
    for n in NETS:
        if n.group:
            continue
        xy0, w, p1 = starts[n.entry]
        ctx.single(n.entry, p1, landing(n, w), w, list(n.corners))

    # ---------------------------------------------------------------- contact extensions
    for n in NETS:
        if n.branch is None:
            continue
        via, face, end = n.branch
        p0 = c.ports[f"{via}_{face}"]
        wb = float(el["branch_width_px"][n.entry])
        ctx.single(n.entry, p0, ctx.port(f"b_{n.entry}", end, (_FACE_ORIENT[face] + 180) % 360, wb), wb, [])

    return {"routes": ctx.routes, "nets": NETS, "frame": f}


def check_metal(c: Component, metal: dict[str, Any], optical_metal: Any, min_space_px: float = 3.0) -> list[str]:
    """Boolean checks on layer M3.

    optical_metal: kdb.Region of all M3 in the chip before routing (the heater via stacks).
    Reports: overlaps between routes of different nodes, which via islands each net touches,
    and the landing offset from the via-face centre.
    """
    kdb = gf.kdb
    f: Frame = metal["frame"]
    li = gf.get_layer("M3")
    lines: list[str] = []

    def region_of(routes: list[Any]) -> Any:
        reg = kdb.Region()
        for r in routes:
            for inst in r.instances:
                reg.insert(kdb.Region(inst.cell.begin_shapes_rec(li)).transformed(inst.cplx_trans))
        return reg.merged()

    regs = {e: region_of(rs) for e, rs in metal["routes"].items()}
    vias = list(optical_metal.merged().each())
    via_name: dict[int, str] = {}
    for p in c.ports:
        if p.name.endswith("_e1") and p.port_type == "electrical" and not p.name.startswith(("edge_",)):
            pt = kdb.Point(*[int(round(v / c.kcl.dbu)) for v in p.center])
            for i, poly in enumerate(vias):
                if poly.bbox().enlarged(2).contains(pt):
                    via_name[i] = p.name[:-3]

    nets: list[Net] = metal["nets"]
    node = {n.entry: n.port for n in nets}
    for n in nets:  # nets sharing a via form one node
        for other in n.also:
            for m in nets:
                if m.port == other:
                    node[m.entry] = n.port
    lines.append("net  edge -> via          touches vias                 overlap um^2   land offset px (dx,dy)")
    for n in nets:
        touched = []
        for i, poly in enumerate(vias):
            a = (regs[n.entry] & kdb.Region(poly)).area() * c.kcl.dbu ** 2
            if a > 0:
                touched.append(f"{via_name.get(i, '?')}({a:.0f})")
        via = c.ports[f"{n.port}_{n.face}"]
        vx, vy = f.to_px(via.center)
        lines.append(f"{n.entry}  -> {n.port:11s} {' '.join(touched):40s} "
                     f"({n.land[0] - vx:+.1f},{n.land[1] - vy:+.1f})")
    lines.append("overlaps between different nodes (um^2):")
    ents = list(regs)
    bad = 0
    for i, a in enumerate(ents):
        for b in ents[i + 1:]:
            if node[a] == node[b]:
                continue
            ov = (regs[a] & regs[b]).area() * c.kcl.dbu ** 2
            if ov > 0:
                bad += 1
                lines.append(f"  {a} x {b}: {ov:.1f}")
            sep = regs[a].separation_check(regs[b], int(round(f.L(min_space_px) / c.kcl.dbu)))
            if not sep.is_empty():
                lines.append(f"  {a} x {b}: spacing < {min_space_px:g} px ({sep.size()} edge pairs)")
    lines.append(f"  {bad} overlapping pairs")
    return lines
