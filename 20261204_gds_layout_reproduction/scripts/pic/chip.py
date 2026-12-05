"""Top-level chip: real gdsfactory cells placed at measured image anchors and routed.

Signal path (as traced in the micrograph):
  gc3 -> mzi3 -> Y merge3 -> {drop vh4 -> ps4 -> track D,  spiral s3 -> mzi2}
  mzi2 -> Y merge2 -> {drop vh3 -> ps3 -> track C,  spiral s2 -> mzi1}
  mzi1 -> Y merge1 -> {drop vh2 -> ps2 -> track B,  spiral s1 -> drop vh1 -> ps1 -> track A}
  tracks A-D -> 4->1 combiner (wedge + bar) -> Y-branch -> gc1, gc2
  gc4 -> U-loop -> chip top edge;  gc5 <-> gc6 C-loop
Coordinates: config anchors are image px (x right, y down); GDS origin = image bottom-left.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import gdsfactory as gf
from gdsfactory.component import Component, ComponentReference

from .cells import combiner_fpr_bar, mzi_sbend, spiral_double_asym, y_branch

ROOT = Path(__file__).resolve().parents[2]
ORIENT_SUFFIX = {180: "e1", 90: "e2", 0: "e3", 270: "e4"}  # electrical port facing W/N/E/S


@dataclass(frozen=True)
class Frame:
    s: float  # um per px
    h: float  # image height px

    def p(self, x: float, y: float) -> tuple[float, float]:
        return (x * self.s, (self.h - y) * self.s)

    def L(self, px: float) -> float:
        return px * self.s

    def w(self, px: float) -> float:
        """Width in um snapped to the 2 nm port-width grid."""
        return round(px * self.s / 0.002) * 0.002

    def to_px(self, xy: tuple[float, float]) -> tuple[float, float]:
        return (xy[0] / self.s, self.h - xy[1] / self.s)


def load_cfg(path: Path | None = None) -> dict[str, Any]:
    return yaml.safe_load((path or ROOT / "config" / "components.yaml").read_text())


def _move_port_to(ref: ComponentReference, port: str, xy: tuple[float, float]) -> None:
    cx, cy = ref.ports[port].center
    ref.dmove((xy[0] - cx, xy[1] - cy))


def _export_electrical(c: Component, ref: ComponentReference, prefix: str, rename: dict[str, str]) -> None:
    """Expose via-stack ports as <prefix>_<side>_<eN>, eN by orientation in the top frame."""
    for p in ref.ports:
        if p.port_type != "electrical":
            continue
        side = p.name.rsplit("_", 1)[0]
        side = rename.get(side, side)
        o = int(round(p.orientation)) % 360
        c.add_port(f"{prefix}_{side}_{ORIENT_SUFFIX[o]}", port=p)


def _c_lead(c: Component, pa: gf.Port, pm: gf.Port, xs: Any, radius: float) -> None:
    """C-shaped lead from a spiral exit (heading ~west at the ring top) to a west-facing merge port.

    Right-hand arc from the exit tangent to north, vertical straight, right-hand 90 deg arc to east,
    then a straight east into the port (the micrograph's C shape). Arc radius = measured C radius;
    the vertical straight absorbs the remaining height. Falls back to one arc if there is no room.
    """
    th0 = float(pa.orientation) % 360.0
    (xa, ya), (xm, ym) = pa.center, pm.center
    rise_arcs = radius * (1.0 - np.cos(np.deg2rad(th0)))  # height gained by the two arcs
    path = gf.Path()
    if ym - ya >= rise_arcs:
        path.append(gf.path.arc(radius=radius, angle=-(th0 - 90.0)))
        if ym - ya - rise_arcs > 1e-3:
            path.append(gf.path.straight(length=ym - ya - rise_arcs))
        path.append(gf.path.arc(radius=radius, angle=-90.0))
    else:
        radius = (ym - ya) / (1.0 - np.cos(np.deg2rad(th0)))
        path.append(gf.path.arc(radius=radius, angle=-th0))
    x_end = xa + radius * np.sin(np.deg2rad(th0))
    if xm - x_end > 1e-3:
        path.append(gf.path.straight(length=xm - x_end))
    path.rotate(th0)
    path.move((0.0, 0.0), (xa, ya))
    c << path.extrude(cross_section=xs)

def build_chip(cfg: dict[str, Any] | None = None) -> Component:
    cfg = cfg or load_cfg()
    comp, plc = cfg["components"], cfg["placement"]
    f = Frame(float(cfg["scale"]["um_per_px"]), float(cfg["image"]["height_px"]))
    XS = comp["waveguide"]["cross_section"]  # gdsfactory default 'strip', used as-is everywhere
    wg_width = gf.get_cross_section(XS).width
    c = gf.Component("pic_top")

    # ---------------------------------------------------------------- cells
    yb = comp["y_branch"]
    ybranch = y_branch(
        length_taper=yb["length_taper_um"], width_junction=yb["width_junction_um"],
        arm_dx=yb["arm_dx_um"], arm_dy=yb["arm_dy_um"], cross_section=XS,
    )
    yb_len = yb["length_taper_um"] + yb["arm_dx_um"]

    def heater(length: float, width: float, via: list[float]) -> Component:
        return gf.components.straight_heater_metal(
            length=length,
            cross_section=XS,
            cross_section_heater=gf.cross_section.heater_metal(width=width),
            cross_section_waveguide_heater=gf.cross_section.strip_heater_metal(heater_width=width),
            via_stack=partial(gf.components.via_stack_heater_mtop, size=tuple(via)),
            heater_taper_length=0,
        )

    # ---------------------------------------------------------------- grating couplers
    gcc = comp["grating_coupler"]
    gc_cell = gf.components.grating_coupler_elliptical(  # focusing TE grating coupler
        taper_length=f.L(gcc["length_taper_px"]), taper_angle=gcc["taper_angle_deg"],
        n_periods=gcc["n_periods"], cross_section=XS,
    )
    gcs: list[ComponentReference] = []
    for i, y in enumerate(plc["gc_y"], start=1):
        r = c.add_ref(gc_cell, name=f"gc{i}")
        _move_port_to(r, "o1", f.p(plc["gc_tip_x"], y))
        gcs.append(r)
        c.add_port(f"gc{i}", port=r.ports["o2"])

    # ---------------------------------------------------------------- MZIs + Y merges
    mz = comp["mzi"]
    sep = f.L(mz["arm_separation_px"])
    mzis: dict[str, ComponentReference] = {}
    merges: dict[str, ComponentReference] = {}
    for name, a in plc["mzis"].items():
        (xi, yi), xo = a["in"], a["out_x"]
        arm = f.L(xo - xi) - 2 * yb_len - 2 * mz["sbend_dx_um"]
        cell = mzi_sbend(
            arm_length=arm, arm_separation=sep, sbend_dx=mz["sbend_dx_um"], splitter=ybranch,
            arm_bot=partial(heater, width=f.w(mz["heater_width_px"]), via=mz["via_um"]), cross_section=XS,
        )
        r = c.add_ref(cell, name=name)
        _move_port_to(r, "o1", f.p(xi, yi))
        mzis[name] = r
        _export_electrical(c, r, name, {})
        m = c.add_ref(ybranch, name=f"merge{name[-1]}")
        m.drotate(180)
        _move_port_to(m, "o1", f.p(xi - plc["merge_gap_px"], yi))
        gf.routing.route_single(c, m.ports["o1"], r.ports["o1"], cross_section=XS)
        merges[name] = m

    # ---------------------------------------------------------------- top-bus phase shifters
    ps = comp["ps"]
    ps_len = f.L(ps["length_px"])
    ps_cell = heater(ps_len, f.w(ps["heater_width_px"]), ps["via_um"])
    pss: dict[str, ComponentReference] = {}
    for name, (xc, y) in plc["ps"].items():
        r = c.add_ref(ps_cell, name=name)
        _move_port_to(r, "o1", f.p(xc - ps["length_px"] / 2, y))
        pss[name] = r
        _export_electrical(c, r, name, {})

    # ---------------------------------------------------------------- vertical drop heaters
    vh = comp["vheater"]
    via_len_px = vh["via_um"][0] / f.s
    vhs: dict[str, ComponentReference] = {}
    for name, (x, y_top, y_bot) in plc["vheaters"].items():
        top_o, bot_o = y_top + via_len_px / 2, y_bot - via_len_px / 2
        cell = heater(f.L(bot_o - top_o), f.w(vh["heater_width_px"]), vh["via_um"])
        r = c.add_ref(cell, name=name)
        r.drotate(90)  # o1 at the bottom, o2 at the top
        _move_port_to(r, "o1", f.p(x, bot_o))
        vhs[name] = r
        _export_electrical(c, r, name, {"l": "bot", "r": "top"})

    # drop -> phase shifter feeds (Manhattan L-routes)
    for k in range(1, 5):
        gf.routing.route_single(c, vhs[f"vh{k}"].ports["o2"], pss[f"ps{k}"].ports["o1"], cross_section=XS)
    # drops vh2..vh4 -> upper arm of merges 1..3 (merge rotated 180: o3 is the upper port)
    for k, mname in ((2, "mzi1"), (3, "mzi2"), (4, "mzi3")):
        gf.routing.route_single(c, vhs[f"vh{k}"].ports["o1"], merges[mname].ports["o3"], cross_section=XS)

    # ---------------------------------------------------------------- spirals
    sp = comp["spiral"]
    spirals: dict[str, ComponentReference] = {}
    for name, (x, y) in plc["spirals"].items():
        cell = spiral_double_asym(
            min_bend_radius=f.L(sp["r_in_px"][name]), separation=f.L(sp["ring_spacing_px"]),
            loops_a=sp["loops_a"][name], loops_b=sp["loops_b"][name], start_angle=sp["start_angle_deg"],
            ccw_outward=sp["ccw_outward"], cross_section=XS,
        )
        r = c.add_ref(cell, name=name)
        r.dmove(f.p(x, y))
        spirals[name] = r
    # ports swapped (user, 2026-12-04): arm B -> previous stage output / drop vh1; arm A (outer ring) -> lower merge arm, so leads do not cross spiral turns
    gf.routing.route_dubins(c, spirals["s1"].ports["o2"], vhs["vh1"].ports["o1"], cross_section=XS)
    gf.routing.route_dubins(c, spirals["s2"].ports["o2"], mzis["mzi1"].ports["o2"], cross_section=XS)
    gf.routing.route_dubins(c, spirals["s3"].ports["o2"], mzis["mzi2"].ports["o2"], cross_section=XS)
    for sname, mname in (("s1", "mzi1"), ("s2", "mzi2"), ("s3", "mzi3")):
        _c_lead(c, spirals[sname].ports["o1"], merges[mname].ports["o2"], XS, f.L(sp["c_lead_radius_px"]))

    # ---------------------------------------------------------------- combiner, Y-branch, output GCs
    cb = comp["combiner"]
    comb = c.add_ref(combiner_fpr_bar(
        inputs=4, width_in=f.w(cb["width_in_px"]), width_out=f.w(cb["width_out_px"]), length=f.L(cb["length_px"]),
        bar_length=f.L(cb["bar_length_px"]), bar_height=f.w(cb["bar_height_px"]), cross_section=XS,
    ), name="combiner")
    x0, y0 = f.p(*plc["combiner_in"])
    comb.dmove((x0 - comb.ports["W0"].center[0], y0))
    sb_dx = f.L(cb["input_sbend_dx_px"])
    # W0 is the bottom input: tracks D, C, B, A from bottom to top
    for wname, psname in (("W0", "ps4"), ("W1", "ps3"), ("W2", "ps2"), ("W3", "ps1")):
        w = comb.ports[wname]
        dy = pss[psname].ports["o2"].center[1] - w.center[1]
        # bend_s is flipped by connect (o1 faces east onto the west-facing input), so negate dy
        sb = c << gf.components.bend_s(size=(sb_dx, -dy), cross_section=XS)
        sb.connect("o1", w)
        gf.routing.route_single(c, pss[psname].ports["o2"], sb.ports["o2"], cross_section=XS)

    ysp = c.add_ref(ybranch, name="y_out")
    _move_port_to(ysp, "o1", f.p(*plc["y_branch_stem"]))
    gf.routing.route_single(c, comb.ports["o1"], ysp.ports["o1"], cross_section=XS)
    for port, gc in (("o2", gcs[0]), ("o3", gcs[1])):
        gf.routing.route_single(c, ysp.ports[port], gc.ports["o1"], cross_section=XS,
                                steps=[{"x": f.L(plc["y_arm_x"])}, {"y": gc.ports["o1"].center[1]}])

    # ---------------------------------------------------------------- input GC -> mzi3
    gf.routing.route_dubins(c, mzis["mzi3"].ports["o2"], gcs[2].ports["o1"], cross_section=XS)

    # ---------------------------------------------------------------- loopbacks
    u = plc["u_loop"]
    edge = gf.Port("edge_top", center=tuple(round(v, 3) for v in f.p(u["x_right"], u["y_edge"])), width=wg_width,
                   orientation=270, layer=gf.get_layer("WG"))
    gf.routing.route_single(
        c, gcs[3].ports["o1"], edge, cross_section=XS,
        steps=[{"x": f.L(u["x_left"])}, {"y": f.p(0, u["y_bottom"])[1]}, {"x": f.L(u["x_right"])}],
    )
    c.add_port("edge_top", port=edge)
    cl = plc["c_loop"]
    gf.routing.route_single(c, gcs[4].ports["o1"], gcs[5].ports["o1"], cross_section=XS,
                            steps=[{"x": f.L(cl["x"])}, {"y": gcs[5].ports["o1"].center[1]}])
    return c
