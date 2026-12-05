"""Parametrized cells that the generic gdsfactory library does not provide directly.

- y_branch: 1x2 Y-branch (stem taper + two bend_s arms). The generic PDK has no y-branch;
  the output splitter at (iv) is visibly Y-shaped, so all 1x2 junctions use this cell.
- mzi_sbend: balanced MZI (Y-branch splitter/combiner, bend_s arm offsets, heater on the
  lower arm). gf.components.mzi offsets the arms with 90-degree bends; with the default
  'strip' radius (10 um) its minimum arm separation is ~43 um = 51 px, the image shows 37 px.
- spiral_double_asym: gf.components.spiral_double built from the same primitives
  (Archimedean arms + S-centre of two r_in/2 semicircles) but with a separate loop count
  per arm. spiral_double forces equal loops, which puts the two outer ends 180 deg apart;
  in the micrograph both ends leave near the top (arm A 5.0 turns, arm B ~4.55 turns).
- combiner_fpr_bar: 4->1 free_propagation_region (the converging "arrow") followed by the
  short wide section seen as a bar; output port centred on the bar.
"""

from __future__ import annotations

import numpy as np

import gdsfactory as gf
from gdsfactory.typings import ComponentSpec, CrossSectionSpec


@gf.cell
def y_branch(
    length_taper: float = 2.0,
    width_junction: float = 1.2,
    arm_dx: float = 8.0,
    arm_dy: float = 1.0,
    cross_section: CrossSectionSpec = "strip",
) -> gf.Component:
    """1x2 Y-branch: o1 stem (west), o2 upper arm, o3 lower arm (east)."""
    c = gf.Component()
    xs = gf.get_cross_section(cross_section)
    w = xs.width
    t = c << gf.components.taper(length=length_taper, width1=w, width2=width_junction, cross_section=cross_section)
    y0 = width_junction / 2 - w / 2
    for name, sign in (("o2", 1), ("o3", -1)):
        s = c << gf.components.bend_s(size=(arm_dx, sign * arm_dy), cross_section=cross_section)
        s.dmove((length_taper, sign * y0))
        c.add_port(name, port=s.ports["o2"])
    c.add_port("o1", port=t.ports["o1"])
    return c


def _u(deg: np.ndarray | float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


@gf.cell
def spiral_double_asym(
    min_bend_radius: float = 46.0,
    separation: float = 5.6,
    loops_a: float = 5.0,
    loops_b: float = 4.55,
    start_angle: float = 74.0,
    ccw_outward: bool = True,
    cross_section: CrossSectionSpec = "strip",
    step: float = 1.0,
) -> gf.Component:
    """Double Archimedean spiral centred on the origin.

    r = min_bend_radius + separation / pi * theta per arm, so neighbouring rings of the two
    interleaved arms are `separation` apart. Arm A starts at `start_angle` (GDS deg), arm B at
    start_angle + 180. o1 = outer end of arm A, o2 = outer end of arm B.
    """
    sgn = 1.0 if ccw_outward else -1.0
    r0 = min_bend_radius

    def arm(a0: float, loops: float) -> np.ndarray:
        r_mean = r0 + separation * loops
        n = max(int(2 * np.pi * r_mean * loops / step), 16)
        th = np.linspace(0.0, 2 * np.pi * loops, n)
        r = r0 + separation / np.pi * th
        return r[:, None] * _u(a0 + sgn * np.rad2deg(th))

    def arc(center: np.ndarray, a0: float, direction: float) -> np.ndarray:
        n = max(int(np.pi * r0 / 2 / step), 16)
        phi = a0 + direction * np.linspace(0.0, 180.0, n)
        return center + (r0 / 2) * _u(phi)

    ua = _u(start_angle)
    arm_a = arm(start_angle, loops_a)
    arm_b = arm(start_angle + 180.0, loops_b)
    s1 = arc(+r0 / 2 * ua, start_angle, -sgn)  # inner end of A -> origin
    s2 = arc(-r0 / 2 * ua, start_angle, +sgn)  # origin -> inner end of B
    pts = np.vstack([arm_a[::-1], s1[1:], s2[1:], arm_b[1:]])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-3])
    path = gf.Path(pts[keep])
    c = gf.Component()
    ref = c << path.extrude(cross_section=cross_section)
    # path runs A-outer -> B-outer; o1 faces back along arm A
    c.add_port("o1", port=ref.ports["o1"])
    c.add_port("o2", port=ref.ports["o2"])
    c.info["length"] = float(path.length())
    return c


@gf.cell
def combiner_fpr_bar(
    inputs: int = 4,
    width_in: float = 29.0,
    width_out: float = 11.7,
    length: float = 13.3,
    bar_length: float = 4.2,
    bar_height: float = 23.75,
    cross_section: CrossSectionSpec = "strip",
) -> gf.Component:
    """N->1 combiner: trapezoidal free propagation region + bar; inputs W0 (bottom).. , output o1."""
    xs = gf.get_cross_section(cross_section)
    c = gf.Component()
    fpr = c << gf.components.free_propagation_region(
        inputs=inputs, outputs=1, width1=width_in, width2=width_out, length=length,
        wg_width=xs.width, cross_section=cross_section,
    )
    bar = c << gf.components.straight(length=bar_length, cross_section=gf.cross_section.cross_section(
        width=bar_height, layer=xs.layer, radius=None))
    bar.dmove((length, 0))
    for p in fpr.ports:
        if p.orientation == 180:
            c.add_port(p.name, port=p)
    c.add_port("o1", center=(length + bar_length, 0.0), width=xs.width, orientation=0, layer=xs.layer)
    return c


@gf.cell
def mzi_sbend(
    arm_length: float = 160.0,
    arm_separation: float = 30.8,
    sbend_dx: float = 16.0,
    splitter: ComponentSpec = y_branch,
    arm_bot: ComponentSpec = "straight_heater_metal",
    cross_section: CrossSectionSpec = "strip",
) -> gf.Component:
    """Balanced MZI: o1 -> splitter -> bend_s up/down -> arms -> bend_s -> combiner -> o2.

    The bottom arm is `arm_bot(length=arm_length)`; its electrical ports get the prefix bot_.
    """
    c = gf.Component()
    sp = c << gf.get_component(splitter)
    cb = c << gf.get_component(splitter)
    y_top = sp.ports["o2"].center[1]
    dy = arm_separation / 2 - y_top
    top = gf.components.straight(length=arm_length, cross_section=cross_section)
    bot = gf.get_component(arm_bot, length=arm_length)
    last: dict[str, gf.Port] = {}
    for port, sign, arm in (("o2", 1, top), ("o3", -1, bot)):
        s_in = c << gf.components.bend_s(size=(sbend_dx, sign * dy), cross_section=cross_section)
        s_in.connect("o1", sp.ports[port])
        a = c << arm
        a.connect("o1", s_in.ports["o2"])
        s_out = c << gf.components.bend_s(size=(sbend_dx, -sign * dy), cross_section=cross_section)
        s_out.connect("o1", a.ports["o2"])
        last[port] = s_out.ports["o2"]
        if arm is bot:
            c.add_ports([p for p in a.ports if p.port_type == "electrical"], prefix="bot_")
    # combiner = splitter turned around: its lower arm port lands on the upper arm after rotation
    cb.connect("o3", last["o2"])
    c.add_port("o1", port=sp.ports["o1"])
    c.add_port("o2", port=cb.ports["o1"])
    return c
