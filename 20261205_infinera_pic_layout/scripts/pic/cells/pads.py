"""Pad cells (W2-D): framed rectangular pads, round RF pads, the TX G S S G S S G RF row, the RX RF row, jump / relay
pad arrays and the notched top-centre ground plane pad.

All dimensions come from config/cells_pads.yaml in image px and are converted with geom.len_px_to_um (um_per_px from
config/scale.yaml). Cell origins and port maps are listed per cell. Electrical ports are on M3 (port_type electrical)
unless stated; use `net_label_port` / `net_label_ports` to name the nets for the metal short check.

Layer reading of a framed pad: PADOPEN = pale opening (rounded corners), M3 = opening grown by the frame inset (dark
line outside the opening), optional ISO_TRENCH ring = the outer double outline [assumed layer].

Build all cells:   python -m pic.cells.pads            (from scripts/) -> outputs/cells/pads.gds
Gallery:           python -m pic.cells.pads --gallery  -> outputs/cells/pads_gallery.png (micrograph | layout)
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable
from functools import cache, partial
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))
from geom import layer, len_px_to_um  # noqa: E402

DBU = 0.001  # um per database unit (gdsfactory default)


# --- config and helpers --------------------------------------------------------------------------------------------
@cache
def cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "cells_pads.yaml").read_text())


def _um(px: float) -> float:
    return len_px_to_um(px)


def _xy(dx_px: float, dy_px: float) -> tuple[float, float]:
    """Image px offset (y down) -> um offset (y up)."""
    return _um(dx_px), -_um(dy_px)


def _w2(v_um: float) -> float:
    """Snap a width / size to an even number of dbu (gdsfactory port-width rule)."""
    return round(v_um / (2 * DBU)) * 2 * DBU


def _L(name: str) -> tuple[int, int]:
    return layer(name)


def _ibox(cx: float, cy: float, w: float, h: float) -> kdb.Box:
    """Integer box (dbu) from a centre and size in um."""
    return kdb.DBox(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2).to_itype(DBU)


def _idisk(cx: float, cy: float, d: float) -> kdb.Polygon:
    n = int(cfg()["common"]["round_segments"])
    return kdb.Polygon.ellipse(_ibox(cx, cy, d, d), n)


def _rounded(region: kdb.Region, r_um: float) -> kdb.Region:
    n = int(cfg()["common"]["round_segments"]) // 4
    r = r_um / DBU
    out = kdb.Region()
    for p in region.each_merged():
        out.insert(p.round_corners(r, r, n))
    return out


def _add(c: gf.Component, region: kdb.Region, name: str) -> None:
    if not region.is_empty():
        c.add_polygon(region, layer=_L(name))


def net_label_port(component: gf.Component, port, net: str, inset_um: float = 0.5) -> None:
    """Name the metal net at `port` (a port of `component` or of one of its instances) with a NET_LABEL text placed
    `inset_um` inside the metal, opposite to the port orientation (checks.py metal short check)."""
    a = math.radians(port.orientation)
    x, y = port.center
    component.add_label(net, position=(x - inset_um * math.cos(a), y - inset_um * math.sin(a)),
                        layer=_L("NET_LABEL"))


def net_label_ports(component: gf.Component, ports, mapping: dict[str, str]) -> None:
    """net_label_port for several ports: mapping port name -> net name; `ports` = instance.ports or component.ports."""
    for pname, net in mapping.items():
        net_label_port(component, ports[pname], net)


# --- framed rectangular pad ------------------------------------------------------------------------------------------
def _preset(name: str) -> dict:
    d = dict(cfg()["pad_rect"]["presets"][name])
    return {"size_px": tuple(d["size_px"]), "frame_inset_px": d.get("frame_inset_px")}


@gf.cell
def pad_rect(
    size_px: tuple[float, float] = (170.0, 400.0),  # = config pad_rect.presets.amp_tuner.size_px [measured there]
    frame_inset_px: float | None = None,
    corner_radius_px: float | None = None,
    ring_px: tuple[float, float] | None = None,
    port_orientation: float | None = None,
    port_orientations: tuple[int, ...] | None = (180, 90, 0, -90),
    layer: object = None,
) -> gf.Component:
    """Framed rectangular bond / probe pad, origin = opening centre.

    Built on gf.components.pad (M3, size = opening + 2 x frame inset) plus a rounded PADOPEN opening and an optional
    ISO_TRENCH ring between ring_px = (inner, outer) offsets from the opening edge.
    Ports: e1 W, e2 N, e3 E, e4 S on the M3 edges (gdsfactory compass); `pad` = centre port when port_orientation is
    set. Signature is gf.components.pad_array compatible (`layer` is accepted and ignored: always M3).
    """
    del layer
    com = cfg()["common"]
    fi = _um(com["frame_inset_px"] if frame_inset_px is None else frame_inset_px)
    cr = _um(com["open_corner_radius_px"] if corner_radius_px is None else corner_radius_px)
    w, h = _um(size_px[0]), _um(size_px[1])
    c = gf.Component()
    m3 = c << gf.components.pad(size=(_w2(w + 2 * fi), _w2(h + 2 * fi)), layer=_L("M3"),
                                port_orientation=port_orientation, port_orientations=port_orientations)
    c.add_ports(m3.ports)
    _add(c, _rounded(kdb.Region(_ibox(0, 0, w, h)), cr), "PADOPEN")
    if ring_px is not None:
        ri, ro = _um(ring_px[0]), _um(ring_px[1])
        _add(c, kdb.Region(_ibox(0, 0, w + 2 * ro, h + 2 * ro)) - kdb.Region(_ibox(0, 0, w + 2 * ri, h + 2 * ri)),
             "ISO_TRENCH")
    c.info["size"] = (_w2(w + 2 * fi), _w2(h + 2 * fi))
    c.info["open_size_um"] = (w, h)
    return c


def pad_rect_preset(name: str, **kwargs) -> gf.Component:
    """pad_rect with a named preset from config (amp_tuner, side_dc, side_dc_tall, probe, rx_rail, relay, lo_mpd)."""
    return pad_rect(**{**_preset(name), **kwargs})


# --- round RF pad -----------------------------------------------------------------------------------------------------
@gf.cell
def pad_round(open_diam_px: float | None = None, metal_diam_px: float | None = None,
              clear_diam_px: float | None = 0.0) -> gf.Component:
    """Round RF signal pad, origin = centre: M3 disk + PADOPEN disk; optional ISO_TRENCH clearance annulus out to
    clear_diam_px (None = config value, 0 = none; the rows draw a merged clearance themselves).
    Ports: e1 W, e2 N, e3 E, e4 S on the M3 disk."""
    rp = cfg()["round_pad"]
    do = _um(rp["open_diam_px"] if open_diam_px is None else open_diam_px)
    dm = _um(rp["metal_diam_px"] if metal_diam_px is None else metal_diam_px)
    dc = _um(rp["clear_diam_px"] if clear_diam_px is None else clear_diam_px)
    c = gf.Component()
    _add(c, kdb.Region(_idisk(0, 0, dm)), "M3")
    _add(c, kdb.Region(_idisk(0, 0, do)), "PADOPEN")
    if dc > dm:
        _add(c, kdb.Region(_idisk(0, 0, dc)) - kdb.Region(_idisk(0, 0, dm)), "ISO_TRENCH")
    for i, a in enumerate((180, 90, 0, 270)):
        r = dm / 2
        c.add_port(f"e{i + 1}", center=(r * math.cos(math.radians(a)), r * math.sin(math.radians(a))),
                   width=_w2(dm / 4), orientation=a, layer=_L("M3"), port_type="electrical")
    c.info["metal_diam_um"] = dm
    return c


def _rename(ref_ports, mapping: dict[str, str], c: gf.Component) -> None:
    for old, new in mapping.items():
        c.add_port(new, port=ref_ports[old])


# --- TX RF row --------------------------------------------------------------------------------------------------------
@gf.cell
def pad_row_gssgssg(ground_field: bool = True, frame_ring: bool = True,
                    ring_east_open_px: float | None = None) -> gf.Component:
    """TX RF pad row G S S G S S G (one per IQ modulator), TE orientation; TM rows are the horizontal mirror.

    ring_east_open_px: None (default) = full frame ring (west wall, top bar, east wall). A number = no east (cell +x)
    wall, and the top bar ends that many px short of the field's east edge: the row leaves that wall to a neighbour
    that draws it (the TM row of a TX unit yields its centre wall to the TE row, config tx_iq_modulator.yaml).

    Origin = centre of the middle G opening. G pads = framed pad_rect in a gold M3 ground field; S pads = pad_round in
    a merged clearance (union of circles, ISO_TRENCH annulus) with a slot under each S pair for the vertical feeds.
    Each S pad has its measured tail (M3): one diagonal from inside the pad to the TW feed top (feed_x_px, feed_dy_px).
    Ports (M3, electrical): e_s1..e_s4 at the tail ends (= feed tops), orientation 270 (south, to the TW electrode);
    e_g1..e_g3 on the south edge of each G pad frame.
    """
    p = cfg()["pad_row_gssgssg"]
    rp = cfg()["round_pad"]
    ax, ay = p["anchor_px"]
    c = gf.Component()
    gs = {g["name"]: g for g in p["g_pads"]}
    for g in p["g_pads"]:
        r = c << pad_rect(size_px=tuple(g["size_px"]), frame_inset_px=p["g_frame_inset_px"])
        r.move(_xy(*g["offset_px"]))
        c.add_port(f"e_{g['name']}", port=r.ports["e4"])

    rm, rc = rp["metal_diam_px"] / 2, rp["clear_diam_px"] / 2
    t = p["tail"]
    s_list = p["s_pads"]
    clear = kdb.Region()
    trench_inner = kdb.Region()
    tails = kdb.Region()
    pair_cx = []
    for k in range(0, len(s_list), 2):
        a, b = s_list[k], s_list[k + 1]
        pcx = (a["offset_px"][0] + b["offset_px"][0]) / 2
        pair_cx.append((pcx, a["offset_px"][1]))
        for s in (a, b):
            sx, sy = s["offset_px"]
            r = c << pad_round()
            r.move(_xy(sx, sy))
            clear.insert(_idisk(*_xy(sx, sy), _um(2 * rc)))
            trench_inner.insert(_idisk(*_xy(sx, sy), _um(2 * rm)))
            sg = 1.0 if pcx > sx else -1.0
            r0 = t["start_r_frac"] * rm / math.sqrt(2)
            fx = s.get("feed_x_px", pcx - sg * t["feed_dx_px"])
            pts = [(sx + sg * r0, sy + r0), (fx, sy + t["feed_dy_px"])]
            tails.insert(kdb.DPath([kdb.DPoint(*_xy(*q)) for q in pts], _um(t["width_px"])).polygon().to_itype(DBU))
            c.add_port(f"e_{s['name']}", center=_xy(*pts[-1]), width=_w2(_um(t["width_px"])), orientation=270,
                       layer=_L("M3"), port_type="electrical")
    _add(c, tails, "M3")
    _add(c, clear - trench_inner, "ISO_TRENCH")

    if ground_field:
        f = p["field"]
        g1, g3 = gs["g1"], gs["g3"]
        left = f["left_px"] - ax
        g1_left = g1["offset_px"][0] - g1["size_px"][0] / 2
        g3_right = g3["offset_px"][0] + g3["size_px"][0] / 2
        right = g3_right + (g1_left - left) if f["symmetric"] else g3_right
        top, bottom = f["top_px"] - ay, f["bottom_px"] - ay
        (x0, y1), (x1, y0) = _xy(left, top), _xy(right, bottom)
        field = kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(DBU))
        hw = f["slot_half_width_px"]
        for pcx, sy in pair_cx:
            (sx0, sy1), (sx1, sy0) = _xy(pcx - hw, sy), _xy(pcx + hw, bottom + 1)
            field -= kdb.Region(kdb.DBox(sx0, sy0, sx1, sy1).to_itype(DBU))
        field -= clear
        _add(c, field, "M3")
        if frame_ring:
            o = _um(p["frame_ring"]["out_px"])
            xe = x1 + o if ring_east_open_px is None else x1 - _um(ring_east_open_px)
            outer = kdb.Region(kdb.DBox(x0 - o, y0, xe, y1 + o).to_itype(DBU))
            _add(c, outer - kdb.Region(kdb.DBox(x0, y0, x1, y1).to_itype(DBU)), "ISO_TRENCH")
    return c


# --- RX RF row --------------------------------------------------------------------------------------------------------
@gf.cell
def pad_row_rx_rf(rail: bool = True) -> gf.Component:
    """RX RF pad row for one receiver unit: S S | S S round pads on top (merged ISO_TRENCH clearance per pair, strap
    stubs towards the PDs), three framed G pads in a lower staggered row, DC bias rail (M2) with three square pads.

    Origin = centre of the middle G opening. Ports (M3 unless noted, electrical):
      e_s1..e_s4    strap stub ends, orientation 270 (towards the PD pair);
      e_g1 (E side), e_g2w / e_g2e, e_g3 (W side) on the G pad frames at the PD bias bar height;
      e_r1..e_r3    south edge of the rail pads;  e_rail_w / e_rail_e on M2 at the rail ends.
    """
    p = cfg()["pad_row_rx_rf"]
    rp = cfg()["round_pad"]
    c = gf.Component()
    for g in p["g_pads"]:
        r = c << pad_rect(size_px=tuple(g["size_px"]), frame_inset_px=p["g_frame_inset_px"])
        r.move(_xy(*g["offset_px"]))
        n = g["name"]
        if n == "g1":
            c.add_port("e_g1", port=r.ports["e3"])
        elif n == "g3":
            c.add_port("e_g3", port=r.ports["e1"])
        else:
            c.add_port(f"e_{n}w", port=r.ports["e1"])
            c.add_port(f"e_{n}e", port=r.ports["e3"])

    rm, rc = rp["metal_diam_px"] / 2, rp["clear_diam_px"] / 2
    st = p["strap"]
    clear = kdb.Region()
    inner = kdb.Region()
    stubs = kdb.Region()
    s_list = p["s_pads"]
    for k in range(0, len(s_list), 2):
        a, b = s_list[k], s_list[k + 1]
        pcx = (a["offset_px"][0] + b["offset_px"][0]) / 2
        for s in (a, b):
            sx, sy = s["offset_px"]
            r = c << pad_round()
            r.move(_xy(sx, sy))
            clear.insert(_idisk(*_xy(sx, sy), _um(2 * rc)))
            inner.insert(_idisk(*_xy(sx, sy), _um(2 * rm)))
            x = sx + s.get("strap_dx_px", st["dx_px"] if pcx > sx else -st["dx_px"])  # per-pad measured offset
            (bx0, by1), (bx1, by0) = (_xy(x - st["width_px"] / 2, sy + st["top_dy_px"]),
                                      _xy(x + st["width_px"] / 2, sy + st["bottom_dy_px"]))
            stubs.insert(kdb.DBox(bx0, by0, bx1, by1).to_itype(DBU))
            c.add_port(f"e_{s['name']}", center=_xy(x, sy + st["bottom_dy_px"]), width=_w2(_um(st["width_px"])),
                       orientation=270, layer=_L("M3"), port_type="electrical")
    _add(c, stubs, "M3")
    _add(c, clear - inner, "ISO_TRENCH")

    if rail:
        rl = p["rail"]
        pre = _preset(rl["pad_preset"])
        offs = rl["pad_offsets_px"]
        for i, (dx, dy) in enumerate(offs):
            r = c << pad_rect(**pre)
            r.move(_xy(dx, dy))
            c.add_port(f"e_r{i + 1}", port=r.ports["e4"])
        y, w = rl["y_dy_px"], rl["width_px"]
        xa, xb = offs[0][0], offs[-1][0]
        (rx0, ry1), (rx1, ry0) = _xy(xa, y - w / 2), _xy(xb, y + w / 2)
        _add(c, kdb.Region(kdb.DBox(rx0, ry0, rx1, ry1).to_itype(DBU)), rl["layer"])
        vi = rl["via_inset_px"]
        vias = kdb.Region()
        for dx, dy in offs:
            pw, ph = pre["size_px"]
            vx0, vx1 = max(dx - pw / 2, xa), min(dx + pw / 2, xb)
            vy0, vy1 = max(dy - ph / 2, y - w / 2), min(dy + ph / 2, y + w / 2)
            if vx1 - vx0 > 2 * vi and vy1 - vy0 > 2 * vi:
                (qx0, qy1), (qx1, qy0) = _xy(vx0 + vi, vy0 + vi), _xy(vx1 - vi, vy1 - vi)
                vias.insert(kdb.DBox(qx0, qy0, qx1, qy1).to_itype(DBU))
        _add(c, vias, "VIA2")
        for nm, xx, o in (("e_rail_w", xa, 180), ("e_rail_e", xb, 0)):
            c.add_port(nm, center=_xy(xx, y), width=_w2(_um(w)), orientation=o, layer=_L(rl["layer"]),
                       port_type="electrical")
    return c


# --- jump / relay pad arrays ------------------------------------------------------------------------------------------
_SIDE = {"W": 180, "N": 90, "E": 0, "S": 270}


@gf.cell
def jump_pad(size_px: tuple[float, float] = (576.0, 206.0), n: int = 12, pitch_px: float = 285.6, axis: str = "y",
             frame_inset_px: float | None = None, port_side: str = "W") -> gf.Component:
    """Column (axis y, down the screen) or row (axis x, to the right) of identical framed pads, built with
    gf.components.pad_array of pad_rect. Origin = centre of the first pad (top-most / left-most).
    Ports: e1..en (first to last) on the `port_side` edge (W/N/E/S) of each pad's M3 frame."""
    pad = partial(pad_rect, size_px=tuple(size_px), frame_inset_px=frame_inset_px)
    pitch = _um(pitch_px)
    arr = gf.components.pad_array(pad=pad, columns=n if axis == "x" else 1, rows=n if axis == "y" else 1,
                                  column_pitch=pitch if axis == "x" else 1.0,
                                  row_pitch=-pitch if axis == "y" else 1.0,
                                  port_orientation=_SIDE[port_side], layer=None)
    c = gf.Component()
    r = c << arr
    for i in range(n):
        old = f"e{i + 1}1" if axis == "y" else f"e1{i + 1}"
        c.add_port(f"e{i + 1}", port=r.ports[old])
    return c


def jump_pad_array(name: str) -> gf.Component:
    """jump_pad for a named array in config (registry id, e.g. misc_pad_jump_array). An `extra_first` pad (another
    preset at an offset from the first pad) becomes e1 and shifts the column ports to e2..; origin unchanged."""
    a = cfg()["jump_pad"]["arrays"][name]
    return jump_pad_with_extra(name) if "extra_first" in a else _jump_column(a)


def _jump_column(a: dict) -> gf.Component:
    geo = _preset(a["preset"]) if "preset" in a else {"size_px": tuple(a["size_px"]),
                                                       "frame_inset_px": a.get("frame_inset_px")}
    return jump_pad(size_px=geo["size_px"], n=a["n"], pitch_px=a["pitch_px"] or 1.0, axis=a["axis"],
                    frame_inset_px=geo["frame_inset_px"], port_side=a["port_side"])


@gf.cell
def jump_pad_with_extra(name: str) -> gf.Component:
    """Named jump array whose first pad is a different preset (misc_pad_left_upper: tall pad above 3 standard)."""
    a = cfg()["jump_pad"]["arrays"][name]
    col = _jump_column(a)
    ex = a["extra_first"]
    c = gf.Component()
    rc = c << col
    re = c << pad_rect_preset(ex["preset"])
    re.move(_xy(*ex["offset_px"]))
    side = {"W": "e1", "N": "e2", "E": "e3", "S": "e4"}[a["port_side"]]
    c.add_port("e1", port=re.ports[side])
    for i in range(a["n"]):
        c.add_port(f"e{i + 2}", port=rc.ports[f"e{i + 1}"])
    return c


# --- ground plane pad -------------------------------------------------------------------------------------------------
@gf.cell
def ground_plane_pad(frame_ring: bool = True) -> gf.Component:
    """Large plain gold pad with a rectangular notch open to its top edge (top-centre fiducial sits in the notch;
    fiducial = W2-E). Origin = opening bbox centre. M3 = opening grown by the frame inset (the notch shrinks by it);
    PADOPEN = notched opening with rounded corners; ISO_TRENCH ring on the outer rectangle, open across the notch,
    offsets (inner, outer) from the opening: ring_in_px / ring_out_px (west, default), per side ring_top_px,
    ring_east_px, ring_bottom_px (screen sides).
    Ports: e1 W, e2 N (centre of the left shoulder), e3 E, e4 S on the M3 edges."""
    p = cfg()["ground_plane_pad"]
    ax, ay = p["anchor_px"]
    ox0, oy0, ox1, oy1 = p["open_px"]
    nx0, ny0, nx1, ny1 = p["notch_px"]
    fi, cr = p["frame_inset_px"], cfg()["common"]["open_corner_radius_px"]

    def box(x0, y0, x1, y1, grow=0.0):
        (a, d), (b, e) = _xy(x0 - grow - ax, y0 - grow - ay), _xy(x1 + grow - ax, y1 + grow - ay)
        return kdb.Region(kdb.DBox(min(a, b), min(d, e), max(a, b), max(d, e)).to_itype(DBU))

    notch_open = box(nx0, ny0 - 200, nx1, ny1)  # extended past the top edge
    notch_m3 = box(nx0 + fi, ny0 - 200, nx1 - fi, ny1 - fi)
    c = gf.Component()
    m3 = box(ox0, oy0, ox1, oy1, fi) - notch_m3
    _add(c, m3, "M3")
    _add(c, _rounded(box(ox0, oy0, ox1, oy1) - notch_open, _um(cr)), "PADOPEN")
    if frame_ring:
        dflt = (p["ring_in_px"], p["ring_out_px"])
        # (inner, outer) offsets per screen side W, N, E, S; west = ring_in_px / ring_out_px
        sides = [dflt] + [tuple(p.get(k, dflt)) for k in ("ring_top_px", "ring_east_px", "ring_bottom_px")]

        def framed(k: int) -> kdb.Region:  # opening grown by the k-th (0 inner, 1 outer) offset of each side
            gw, gn, ge, gs = (s[k] for s in sides)
            (a, d), (b, e) = _xy(ox0 - gw - ax, oy0 - gn - ay), _xy(ox1 + ge - ax, oy1 + gs - ay)
            return kdb.Region(kdb.DBox(min(a, b), min(d, e), max(a, b), max(d, e)).to_itype(DBU))

        ring = framed(1) - framed(0)
        ring -= box(nx0 - p["ring_in_px"], oy0 - max(s[1] for s in sides) - 10, nx1 + p["ring_in_px"], ny1)
        _add(c, ring, "ISO_TRENCH")
    b = m3.bbox().to_dtype(DBU)
    m = _L("M3")
    ek = {"layer": m, "port_type": "electrical"}
    c.add_port("e1", center=(b.left, b.center().y), width=_w2(b.height()), orientation=180, **ek)
    sx = (b.left + _xy(nx0 + fi - ax, 0)[0]) / 2
    c.add_port("e2", center=(sx, b.top), width=_w2(_um(nx0 - ox0)), orientation=90, **ek)
    c.add_port("e3", center=(b.right, b.center().y), width=_w2(b.height()), orientation=0, **ek)
    c.add_port("e4", center=(b.center().x, b.bottom), width=_w2(b.width()), orientation=270, **ek)
    return c


# --- catalog of cells and reference placements ------------------------------------------------------------------------
def all_cells() -> dict[str, gf.Component]:
    out = {
        "pad_row_gssgssg": pad_row_gssgssg(),
        "pad_row_rx_rf": pad_row_rx_rf(),
        "ground_plane_pad": ground_plane_pad(),
        "pad_round": pad_round(clear_diam_px=None),
    }
    for k in cfg()["pad_rect"]["presets"]:
        out[f"pad_rect_{k}"] = pad_rect_preset(k)
    for k in cfg()["jump_pad"]["arrays"]:
        out[f"jump_{k}"] = jump_pad_array(k)
    return out


def placements() -> list[tuple[str, gf.Component, tuple[float, float], bool]]:
    """(name, cell, anchor_px, mirror) for every measured instance in config (for comparisons and Wave 3)."""
    cf = cfg()
    out = []
    for k, v in cf["pad_row_gssgssg"]["instances"].items():
        out.append((k, pad_row_gssgssg(), tuple(v["anchor_px"]), bool(v["mirror"])))
    for k, v in cf["pad_row_rx_rf"]["instances"].items():
        out.append((k, pad_row_rx_rf(), tuple(v["anchor_px"]), bool(v["mirror"])))
    a = cf["pad_rect"]["presets"]["amp_tuner"]
    out.append((a["ref"], pad_rect_preset("amp_tuner"), tuple(a["anchor_px"]), False))
    for k, v in cf["jump_pad"]["arrays"].items():
        out.append((k, jump_pad_array(k), tuple(v["anchor_px"]), False))
    g = cf["ground_plane_pad"]
    out.append((g["ref"], ground_plane_pad(), tuple(g["anchor_px"]), False))
    return out


def placed_top(items: Iterable[tuple[str, gf.Component, tuple[float, float], bool]]) -> gf.Component:
    """One component with every cell placed at its image px anchor (mirror = horizontal flip on screen)."""
    from geom import px_to_um

    top = gf.Component()
    for name, cell, anchor, mirror in items:
        x, y = px_to_um(*anchor)
        r = top.add_ref(cell, name=name)
        r.dcplx_trans = kdb.DCplxTrans(1.0, 180.0 if mirror else 0.0, mirror, x, y)
    return top


GALLERY = [  # (figure header in plain words, window px x0 y0 x1 y1, scale)
    ("RF pad row, TX2 TE (reference)", (5860, 1940, 7960, 2460), 0.42),
    ("RF pad row, TX1 TM (mirrored)", (3420, 1940, 5520, 2460), 0.42),
    ("RX RF pad row, RX TE1 (reference)", (11680, 2300, 13080, 3280), 0.5),
    ("RX RF pad row, RX TM2 (mirrored)", (16190, 2300, 17590, 3280), 0.5),
    ("Amplitude tuner pad, TX2 TE I1A", (6170, 3870, 6490, 4400), 0.9),
    ("Jump-pad array, 12 relay pads", (9960, 13400, 10700, 16900), 0.15),
    ("Left edge pad column", (1150, 3560, 1530, 5060), 0.35),
    ("TX2 relay source pads, upper and lower columns", (5840, 14320, 6340, 16060), 0.3),
    ("Middle pad stack and tall relay pad", (10000, 4420, 10740, 6020), 0.33),
    ("LO2 monitor photodiode side pads", (15360, 15940, 17060, 16540), 0.3),
    ("Lower left pad pair", (1260, 16050, 1640, 16660), 0.5),
    ("Test coupon pads, top and bottom", (11640, 11920, 11960, 14310), 0.2),
    ("Ground-plane pad with notch, top centre", (9860, 1880, 11620, 4140), 0.2),
]


def gallery(out_png: Path) -> Path:
    from PIL import Image
    from render import micrograph, panels, render

    top = placed_top(placements())
    figs = []
    for title, box, s in GALLERY:
        mic = micrograph(box, s)
        lay = render(top, box, s, grow=False)
        figs.append(panels([mic, lay], ["micrograph", "layout (true geometry)"], header=title))
    width = 1800
    rows, cur, cw = [], [], 0
    for f in figs:
        if cur and cw + f.width > width:
            rows.append(cur)
            cur, cw = [], 0
        cur.append(f)
        cw += f.width + 12
    rows.append(cur)
    H = sum(max(f.height for f in r) + 12 for r in rows)
    W = max(sum(f.width + 12 for f in r) for r in rows)
    canvas = Image.new("RGB", (W, H), (24, 26, 30))
    y = 0
    for r in rows:
        x = 0
        for f in r:
            canvas.paste(f, (x, y))
            x += f.width + 12
        y += max(f.height for f in r) + 12
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"gallery -> {out_png} ({W}x{H})")
    return out_png


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description="Build the W2-D pad cells")
    ap.add_argument("--gallery", action="store_true", help="also write outputs/cells/pads_gallery.png")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "cells" / "pads.gds"))
    a = ap.parse_args()
    lib = gf.Component("pads_library")
    x = 0.0
    for name, cell in all_cells().items():
        r = lib.add_ref(cell, name=name)
        b = r.dbbox()
        r.dmove((x - b.left, -b.bottom))
        x += b.width() + 50.0
        print(f"{name:40s} {b.width():8.1f} x {b.height():7.1f} um  ports: {', '.join(p.name for p in cell.ports)}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(out, with_metadata=True)
    print(f"gds -> {out}")
    if a.gallery:
        gallery(ROOT / "outputs" / "cells" / "pads_gallery.png")


if __name__ == "__main__":
    main()
