"""Die-level feature cells (W2-E): die text font, marks, die id, trench rings, test structures, dummy fill.

All dimensions come from config/cells_die_features.yaml in image px and are converted with harness geom
(um_per_px from config/scale.yaml). Built from klayout / gdsfactory primitives (boxes, disks, crosses, std_font glyphs,
region booleans); no traced polygons. Every cell origin is its main feature centre unless stated.

Text API (Wave 3+)
------------------
    label(text, height_px=None, *, height_um=None, width_px=None, pitch_px=None, stroke_px=None, layer="TEXT",
          justify="center") -> Component
        Die font = klayout std_font (the font of gf.components.text_klayout) squeezed in x and re-biased to the
        measured stroke. Defaults (ratios to the cap height) are the TX "TE1" label; pass width/pitch/stroke px to
        match a specific label. Origin: bbox centre (justify="center") or bbox bottom-left (justify="left").
        Upper case, digits, '_', '-' (std_font set).
    add_label(parent, text, xy_um, height_px=None, rotation=0, parent_mirror=False, parent_trans=None, name=None, **kw)
        Mirror convention: text must always read normally on the die. A subsystem cell that will be instanced
        mirrored places its labels with add_label(..., parent_mirror=True) (horizontal flip on screen, i.e. the
        harness place(mirror=True, rotation=180) convention) or parent_trans=<the DCplxTrans the parent instance will
        get> (only its rotation / mirror part is used). The label instance gets the inverse flip about its own
        centre, so after the parent transform it reads left-to-right (rotation 0) or bottom-to-top (rotation 90),
        while its position follows the mirrored geometry. Alternative: place labels at the chip level after
        mirroring (add_label on the top cell, no flags). Labels are centred on xy_um, so a mirrored copy stays
        centred on the mirrored anchor.

Marks / die id / trenches / tests
---------------------------------
    fiducial_disk_frame(name), small_disk(), corner_edge_marks(name), cross_mark(name) (IC1, RES1),
    layer_mark(variant), mark_column(name), die_id_box(), die_name(), die_outline(),
    iso_trench_ring(w_px, h_px, ring_px, corner_radius_px, open_side=None) (origin = centre, ring inside the box),
    iso_trench_outline(points_um, ring_um, inward=True) (ring along any closed polygon, e.g. stepped RX frames),
    test_tlm_ladder(name), test_resistor_strip(), test_mesa(tri), test_mesa_array(name),
    test_via_chain_uct(), test_window(name), test_implant_resistor(name).
    placements() -> [(registry id, cell, anchor_px, DCplxTrans linear part)], placed_top(placements()).

Dummy fill API (Wave 4)
-----------------------
    dummy_fill(region, keepouts=(), wg=(), devices=(), clearance_um=None, wg_clearance_um=None,
               device_clearance_um=None, origin_px=None, write_excl=True) -> Component
        region / keepouts: kdb.Region (dbu 1 nm), kdb.DPolygon / DBox, or point lists in um. Dot centres are placed
        on the measured rhombic lattice (config fill.u_px / v_px, phase origin_px; fill_origin_px(x, y) gives the
        nearest measured patch origin) where the whole dot lies inside region and at least the clearance away from
        every keep-out. Dots are emitted as 1D cell arrays along u (one AREF per lattice row run), so 1e5+ dots stay
        fast. FILL_EXCL = keep-outs grown by their clearance, clipped to the region.
    keepout_region(component, layers) -> kdb.Region: merged flat shapes of `layers` (names) of a component.

Build all cells:   python -m pic.cells.die_features            (from scripts/) -> outputs/cells/die_features.gds
Gallery:           python -m pic.cells.die_features --gallery  -> outputs/cells/die_features_gallery.png
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "harness"))
from geom import layer, len_px_to_um, px_to_um  # noqa: E402

DBU = 0.001  # um per database unit (gdsfactory default)


# --- config and helpers --------------------------------------------------------------------------------------------
@cache
def cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "cells_die_features.yaml").read_text())


def _um(px: float) -> float:
    return len_px_to_um(px)


def _d(px: float) -> int:
    """Image px length -> dbu."""
    return round(_um(px) / DBU)


def _L(name: str) -> tuple[int, int]:
    return layer(name)


def _box(x0: float, y0: float, x1: float, y1: float) -> kdb.Region:
    """Region from a box given in um (any corner order)."""
    return kdb.Region(kdb.DBox(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)).to_itype(DBU))


def _cbox(cx: float, cy: float, w: float, h: float) -> kdb.Region:
    return _box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _rel_box_px(bbox_px: Sequence[float], anchor_px: Sequence[float]) -> kdb.Region:
    """Image px box (x0, y0, x1, y1) relative to an image px anchor -> region in um (y up)."""
    x0, y0, x1, y1 = bbox_px
    ax, ay = anchor_px
    return _box(_um(x0 - ax), -_um(y0 - ay), _um(x1 - ax), -_um(y1 - ay))


def _rel_pt_px(pt_px: Sequence[float], anchor_px: Sequence[float]) -> tuple[float, float]:
    return _um(pt_px[0] - anchor_px[0]), -_um(pt_px[1] - anchor_px[1])


def _disk(cx: float, cy: float, d: float) -> kdb.Region:
    n = int(cfg()["common"]["round_segments"])
    return kdb.Region(kdb.Polygon.ellipse(kdb.DBox(cx - d / 2, cy - d / 2, cx + d / 2, cy + d / 2).to_itype(DBU), n))


def _rounded(region: kdb.Region, r_um: float) -> kdb.Region:
    if r_um <= 0:
        return region
    n = int(cfg()["common"]["round_segments"]) // 4
    r = r_um / DBU
    out = kdb.Region()
    for p in region.each_merged():
        out.insert(p.round_corners(r, r, n))
    return out


def _ring(region: kdb.Region, width_um: float, outward: bool = False) -> kdb.Region:
    """Band of width_um along the region boundary, inside (default) or outside."""
    w = round(width_um / DBU)
    return (region.sized(w) - region) if outward else (region - region.sized(-w))


def _stadium(cx: float, cy: float, length: float, width: float, horizontal: bool) -> kdb.Region:
    w, h = (length, width) if horizontal else (width, length)
    return _rounded(_cbox(cx, cy, w, h), width / 2 - 2 * DBU)


def _add(c: gf.Component, region: kdb.Region, name: str) -> None:
    if not region.is_empty():
        c.add_polygon(region.merged(), layer=_L(name))


def _add_layers(c: gf.Component, region: kdb.Region, names: str | Sequence[str]) -> None:
    for n in [names] if isinstance(names, str) else names:
        _add(c, region, n)


# --- text -----------------------------------------------------------------------------------------------------------
@cache
def _font() -> tuple[kdb.TextGenerator, float, float, float]:
    """std_font generator and its glyph metrics in um at mag 1 and dbu 1 nm: cap height, glyph width, stroke."""
    gen = kdb.TextGenerator.generator_by_name(cfg()["text"]["font"])
    b = gen.text("E", DBU, 1.0).bbox()
    stroke = gen.line_width() * gen.dbu()  # design units -> um (std_font: 100 x 0.001)
    return gen, b.height() * DBU, b.width() * DBU, stroke


def _text_region(text: str, H: float, W: float, pitch: float, t: float) -> kdb.Region:
    """Glyph region (dbu) for cap height H, glyph width W, char pitch and stroke t (all um); first glyph at x = 0."""
    gen, cap, wid, s = _font()
    s0, w0 = s / cap, wid / cap  # stroke and width ratios of the font
    dy = (t - s0 * H) / (2 * (1 - s0))  # bias in y that keeps the final cap height H
    H0 = H - 2 * dy
    sx = (W - t) / ((w0 - s0) * H0)
    dx = (t - s0 * H0 * sx) / 2
    mag = H0 / cap
    out = kdb.Region()
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        g = gen.text(ch, DBU, mag)
        g.transform(kdb.IMatrix2d(sx, 0, 0, 1))
        g = g.sized(round(dx / DBU), round(dy / DBU), 2)
        g.move(round((i * pitch + dx) / DBU), round(dy / DBU))
        out += g
    return out.merged()


@gf.cell
def label(text: str, height_px: float | None = None, height_um: float | None = None, width_px: float | None = None,
          pitch_px: float | None = None, stroke_px: float | None = None, layer: str = "TEXT",
          justify: str = "center") -> gf.Component:
    """Die-font text on `layer` (default TEXT 66/0). Size by cap height (height_px image px or height_um); glyph
    width, char pitch and stroke default to the measured TE1 ratios (config text.default). Origin = bbox centre
    (justify='center') or bbox bottom-left (justify='left'). No ports."""
    d = cfg()["text"]["default"]
    if height_um is None:
        height_um = _um(height_px if height_px is not None else cfg()["text"]["samples"]["TE1_tx"]["H"])
    H = height_um
    W = _um(width_px) if width_px is not None else d["width_ratio"] * H
    P = _um(pitch_px) if pitch_px is not None else d["pitch_ratio"] * H
    T = _um(stroke_px) if stroke_px is not None else d["stroke_ratio"] * H
    r = _text_region(text, H, W, P, T)
    b = r.bbox()
    if justify == "center":
        r.move(-b.center().x, -b.center().y)
    elif justify == "left":
        r.move(-b.left, -b.bottom)
    else:
        raise ValueError(f"justify must be 'center' or 'left', got {justify!r}")
    c = gf.Component()
    _add(c, r, layer)
    return c


def add_label(parent: gf.Component, text: str, xy_um: tuple[float, float], height_px: float | None = None,
              rotation: float = 0.0, parent_mirror: bool = False, parent_trans: kdb.DCplxTrans | None = None,
              name: str | None = None, **kw):
    """Place label(text, ...) centred at xy_um in `parent`, reading normally after the parent's own transform.
    rotation: 0 = left-to-right, 90 = bottom-to-top (as seen on the die). parent_mirror=True: the parent will be
    flipped horizontally on screen (DCplxTrans(1, 180, True, ...)); parent_trans: any parent transform (rotation and
    mirror part used). Returns the instance."""
    lin = kdb.DCplxTrans(1.0, rotation, False, 0.0, 0.0)
    if parent_trans is None and parent_mirror:
        parent_trans = kdb.DCplxTrans(1.0, 180.0, True, 0.0, 0.0)
    if parent_trans is not None:
        p = kdb.DCplxTrans(1.0, parent_trans.angle, parent_trans.is_mirror(), 0.0, 0.0)
        lin = p.inverted() * lin
    ref = parent.add_ref(label(text, height_px=height_px, justify="center", **kw), name=name)
    ref.dcplx_trans = kdb.DCplxTrans(1.0, 0.0, False, xy_um[0], xy_um[1]) * lin
    return ref


def _label_region(text: str, cx: float, cy: float, H: float, W: float | None = None, P: float | None = None,
                  T: float | None = None, rotation: float = 0.0) -> kdb.Region:
    """Text region (um inputs) centred at (cx, cy), rotation 0 or 90 (reads bottom-to-top)."""
    d = cfg()["text"]["default"]
    r = _text_region(text, H, W or d["width_ratio"] * H, P or d["pitch_ratio"] * H, T or d["stroke_ratio"] * H)
    b = r.bbox()
    r.move(-b.center().x, -b.center().y)
    if rotation:
        r.transform(kdb.ICplxTrans(1.0, rotation, False, 0, 0))
    r.move(round(cx / DBU), round(cy / DBU))
    return r


def _label_px(spec_text: str, center_px, anchor_px, h_px: float, **kw) -> kdb.Region:
    cx, cy = _rel_pt_px(center_px, anchor_px)
    return _label_region(spec_text, cx, cy, _um(h_px), **kw)


# --- fiducials and disks ----------------------------------------------------------------------------------------------
@gf.cell
def fiducial_disk_frame(name: str = "misc_mark_fid_bl") -> gf.Component:
    """Gold disk (M3 + PADOPEN) in a square clear window (FILL_EXCL) bounded by a dark ring (ISO_TRENCH) and a thin
    outer line. Origin = disk centre. open_top (top-centre fiducial in the ground-pad notch): U-shaped ring open
    to the top, window continues up to the notch top."""
    f = cfg()["fiducial"]
    inst = f["instances"][name]
    lx, ty, rx, by = inst["window_px"]
    win = _box(_um(lx), -_um(ty), _um(rx), -_um(by))
    c = gf.Component()
    ring_w = _um(f["ring_px"])
    cr = _um(f["corner_radius_px"])
    outer = _rounded(win.sized(round(ring_w / DBU)), cr)
    ring = outer - _rounded(win, max(cr - ring_w, 0))
    line_in = outer.sized(_d(f["outer_line_gap_px"]))
    line = line_in.sized(_d(f["outer_line_px"])) - line_in
    excl = win.dup()  # FILL_EXCL = clear window only; the ring and the outer line keep the fill off as ISO_TRENCH
    if inst.get("open_top"):
        b = win.bbox()
        cut = kdb.Region(kdb.Box(b.left - 10**6, b.top, b.right + 10**6, b.top + 10**6))
        ring -= cut
        line -= cut
        excl -= cut
    _add(c, ring, f["layers"]["ring"])
    _add(c, line, f["layers"]["ring"])
    _add(c, excl, f["layers"]["window"])
    _add_layers(c, _disk(0, 0, _um(f["disk_d_px"])), f["layers"]["disk"])
    return c


@gf.cell
def small_disk() -> gf.Component:
    """Gold disk (M3 + PADOPEN) in the bare top corners. Origin = centre."""
    s = cfg()["small_disk"]
    c = gf.Component()
    _add_layers(c, _disk(0, 0, _um(s["d_px"])), s["layers"])
    return c


@gf.cell
def corner_edge_marks(name: str = "misc_mark_corner_tl") -> gf.Component:
    """Two pairs of rectangle outlines (one pair along each die edge) at one die corner. Origin = centre of the first
    rectangle of the first pair (horizontal pair); all positions from config (image px)."""
    m = cfg()["corner_marks"]
    pairs = m["instances"][name]["pairs"]
    a0 = pairs[0]["c_px"]
    lw = _um(m["line_px"])
    c = gf.Component()
    reg = kdb.Region()
    for p in pairs:
        for k in range(2):
            cx, cy = p["c_px"]
            if p["axis"] == "x":
                cx += k * m["pitch_px"]
                w, h = m["long_px"], m["short_px"]
            else:
                cy += k * m["pitch_px"]
                w, h = m["short_px"], m["long_px"]
            x, y = _rel_pt_px((cx, cy), a0)
            reg += _cbox(x, y, _um(w) + lw, _um(h) + lw) - _cbox(x, y, _um(w) - lw, _um(h) - lw)
    _add(c, reg, m["layer"])
    return c


# --- cross marks (IC1 / RES1) -----------------------------------------------------------------------------------------
def _pinwheel(size: float, bar: float, slot: float, tab: float) -> tuple[kdb.Region, kdb.Region]:
    """(pattern, slots): square minus a cross cut-out of width bar + 2 slot, plus a centre cross bar, plus 4 tabs
    closing one side of each arm (clockwise on screen: up-arm west side, east-arm north, down-arm east, west-arm
    south). Built from gf.components.cross-like boxes; returns the drawn pattern and the cut slots."""
    sq = _cbox(0, 0, size, size)
    cw = bar + 2 * slot
    cut = _cbox(0, 0, cw, size + 1) + _cbox(0, 0, size + 1, cw)
    centre = _cbox(0, 0, bar, size) + _cbox(0, 0, size, bar)
    tab0 = _box(-bar / 2 - slot, size / 2 - tab, -bar / 2, size / 2)  # up-arm, west side
    tabs = kdb.Region()
    for k in range(4):
        tabs += tab0.transformed(kdb.ICplxTrans(1.0, -90.0 * k, False, 0, 0))
    pattern = (sq - cut) + centre + tabs
    return pattern.merged(), (sq - pattern).merged()


@gf.cell
def cross_mark(name: str = "ic1") -> gf.Component:
    """Pinwheel alignment cross with its boxed label (IC1 gold, RES1 pale in a rounded frame). Origin = cross
    centre. Layers from config (pattern layer, optional slot layer, frame ring ISO_TRENCH, label TEXT)."""
    m = cfg()["cross_marks"][name]
    a = m["anchor_px"]
    pattern, slots = _pinwheel(_um(m["size_px"]), _um(m["bar_px"]), _um(m["slot_px"]), _um(m["tab_px"]))
    c = gf.Component()
    _add(c, pattern, m["layer"])
    if m.get("slot_layer"):
        _add(c, slots, m["slot_layer"])
    lw = _um(cfg()["common"]["dark_line_px"])
    lab = m["label"]
    lbox = _rel_box_px(lab["box_px"], a)
    if m.get("frame"):
        fr = m["frame"]
        fbox = _rounded(_rel_box_px(fr["box_px"], a), _um(fr["corner_radius_px"]))
        outline = (fbox + lbox).merged()
        _add(c, _ring(outline, _um(fr["ring_px"])), "ISO_TRENCH")
        _add(c, outline, "FILL_EXCL")
    else:
        _add(c, _ring(lbox, lw), "ISO_TRENCH")
        _add(c, lbox + _cbox(0, 0, _um(m["size_px"]), _um(m["size_px"])), "FILL_EXCL")
    if lab.get("window"):
        _add(c, lbox, "WINDOW")
    _add(c, _label_px(lab["text"], lab["center_px"], a, lab["height_px"]), "TEXT")
    return c


# --- layer-mark columns -----------------------------------------------------------------------------------------------
@gf.cell
def layer_mark(variant: str = "box_bars4") -> gf.Component:
    """One per-layer alignment mark of the edge columns. variant tokens: 'box' (rounded frame), 'bars4' (4 thin bars
    inside the frame), 'o4' (4 stadiums; small inside a box), 'sq' (centre square outline), 'plus' (cross).
    Origin = centre."""
    m = cfg()["layer_marks"]
    toks = set(variant.split("_"))
    L = m["layers"]
    c = gf.Component()
    boxed = "box" in toks
    if boxed:
        s = _um(m["box_px"])
        outer = _rounded(_cbox(0, 0, s, s), _um(m["frame_corner_radius_px"]))
        _add(c, _ring(outer, _um(m["frame_px"])), L["frame"])
        _add(c, outer, "FILL_EXCL")
    if "bars4" in toks:
        bl, bw, off = _um(m["bar_len_px"]), _um(m["bar_w_px"]), _um(m["bar_off_px"])
        bars = _cbox(0, off, bl, bw) + _cbox(0, -off, bl, bw) + _cbox(off, 0, bw, bl) + _cbox(-off, 0, bw, bl)
        _add(c, bars, L["bars"])
    if "o4" in toks:
        k = m["stadium_small_scale"] if boxed else 1.0
        sl, sw, off = _um(m["stadium_len_px"]) * k, _um(m["stadium_w_px"]) * k, _um(m["stadium_off_px"]) * k
        st = (_stadium(0, off, sl, sw, True) + _stadium(0, -off, sl, sw, True)
              + _stadium(off, 0, sl, sw, False) + _stadium(-off, 0, sl, sw, False))
        _add(c, _ring(st, _um(cfg()["common"]["dark_line_px"]) * 0.6), L["stadium"])
    if "sq" in toks:
        q = _um(m["square_px"])
        _add(c, _ring(_cbox(0, 0, q, q), _um(cfg()["common"]["dark_line_px"]) * 0.6), L["square"])
    if "plus" in toks:
        pl, pw = _um(m["plus_len_px"]), _um(m["plus_w_px"])
        _add(c, _cbox(0, 0, pl, pw) + _cbox(0, 0, pw, pl), L["plus"])
    return c


def _lw() -> float:
    """Outline width (um) of stadiums, plaques and comb fingers."""
    return _um(cfg()["layer_marks"]["line_px"])


@gf.cell
def mark_plaque(w_px: float = 130.0, h_px: float = 42.0, text: str | None = None) -> gf.Component:
    """Text plaque under an edge-column mark: rounded outline (ISO_TRENCH) and FILL_EXCL box; the text is drawn only
    where it is legible on the die (TEXT, metrics config layer_marks.plaque.text_res1). Origin = centre."""
    m = cfg()["layer_marks"]["plaque"]
    box = _rounded(_cbox(0, 0, _um(w_px), _um(h_px)), _um(m["corner_radius_px"]))
    c = gf.Component()
    _add(c, _ring(box, _lw()), cfg()["layer_marks"]["layers"]["stadium"])
    _add(c, box, "FILL_EXCL")
    if text:
        t = m["text_res1"]
        _add(c, _label_region(text, 0, 0, _um(t["H"]), _um(t["W"]), _um(t["pitch"]), _um(t["stroke"])), "TEXT")
    return c


@gf.cell
def mark_comb() -> gf.Component:
    """Comb (vernier) mark of the left edge column: finger outlines from config layer_marks.comb. Origin = finger 2 x,
    middle bar y."""
    m = cfg()["layer_marks"]["comb"]
    w = _um(m["width_px"])
    reg = kdb.Region()
    y0, y1 = m["fingers_y_px"]
    for dx in m["fingers_dx_px"]:
        reg += _stadium(_um(dx), -_um((y0 + y1) / 2), _um(y1 - y0), w, False)
    for dy, (x0, x1) in zip(m["bars_dy_px"], m["bars_x_px"]):
        reg += _stadium(_um((x0 + x1) / 2), -_um(dy), _um(x1 - x0), w, True)
    a, b, e, f = m["left_box_px"]
    left = _rounded(_box(_um(a), -_um(b), _um(e), -_um(f)), _um(min(e - a, f - b)) / 2 - 2 * DBU)
    c = gf.Component()
    lay = cfg()["layer_marks"]["layers"]["stadium"]
    _add(c, _ring(reg, _lw()) + _ring(left, _lw()), lay)
    _add(c, (reg + left).merged().sized(_d(2)), "FILL_EXCL")
    return c


def _frame_mark(spec: dict, x0: float, y0: float) -> tuple[kdb.Region, kdb.Region]:
    """(frame ring + inner lines / stadium, frame box) regions in um relative to the column origin (x0, y0) image px."""
    m = cfg()["layer_marks"]
    rel = (x0, y0)
    box = _rounded(_rel_box_px(spec["box_px"], rel), _um(m["frame_corner_radius_px"]))
    reg = _ring(box, _um(m["frame_px"]))
    for xa, ya, xb, yb in spec.get("lines_px", []):
        (ax, ay), (bx, by) = _rel_pt_px((xa, ya), rel), _rel_pt_px((xb, yb), rel)
        reg += kdb.Region(kdb.DPath([kdb.DPoint(ax, ay), kdb.DPoint(bx, by)], _lw()).to_itype(DBU).polygon())
    if spec.get("stadium_px"):
        a, b, e, f = spec["stadium_px"]
        st = _rounded(_rel_box_px((a, b, e, f), rel), _um(min(e - a, f - b)) / 2 - 2 * DBU)
        reg += _ring(st, _lw())
    return reg, box


@gf.cell
def mark_column(name: str = "misc_mark_left_column") -> gf.Component:
    """Column of layer marks at the measured sites, plus (config, when present) text plaques, comb / framed marks
    between the sites, pale WINDOW squares around marks and the coloured band behind the column (band minus the
    windows; the mark outlines, plaques and text lie on top of it, render order config/render.yaml). Origin =
    (column x, first site y)."""
    col = cfg()["layer_marks"]["columns"][name]
    lm = cfg()["layer_marks"]
    x0 = col["x_px"]
    y0 = col["sites"][0][0]
    c = gf.Component()
    for y, v in col["sites"]:
        r = c.add_ref(layer_mark(v))
        r.dmove(_rel_pt_px((x0, y), (x0, y0)))
    pw, ph = col.get("plaque_size_px", lm["plaque"]["size_px"])
    for it in col.get("plaques", []):
        w, h = (it[1], it[2]) if len(it) > 2 else (pw, ph)
        text = it[3] if len(it) > 3 else None
        r = c.add_ref(mark_plaque(w, h, text))
        r.dmove(_rel_pt_px((x0, it[0]), (x0, y0)))
    frames, excl = kdb.Region(), kdb.Region()
    for ex in col.get("extras", []):
        if ex["kind"] == "comb":
            r = c.add_ref(mark_comb())
            r.dmove(_rel_pt_px((ex["x_px"], ex["y_px"]), (x0, y0)))
        elif ex["kind"] == "frame":
            reg, box = _frame_mark(ex, x0, y0)
            frames += reg
            excl += box
        else:
            raise ValueError(f"unknown extra mark kind {ex['kind']!r}")
    _add(c, frames, lm["layers"]["frame"])
    _add(c, excl, "FILL_EXCL")
    win = kdb.Region()
    if col.get("windows"):
        wn = col["windows"]
        ww, wh = _um(wn["window_px"][0]), _um(wn["window_px"][1])
        for y in wn["y_px"]:
            cx, cy = _rel_pt_px((x0, y), (x0, y0))
            win += _rounded(_cbox(cx, cy, ww, wh), _um(wn["corner_radius_px"]))
        _add(c, win, "WINDOW")
    if col.get("band"):
        band = kdb.Region()
        for bx in col["band"]["boxes_px"]:
            band += _rel_box_px(bx, (x0, y0))
        _add(c, band - win, col["band"]["layer"])
    return c


# --- die id / name / outline ------------------------------------------------------------------------------------------
@gf.cell
def die_id_box() -> gf.Component:
    """Framed die number '126': ISO_TRENCH frame ring, FILL_EXCL box, TEXT digits. Origin = box centre."""
    d = cfg()["die_id"]
    x0, y0, x1, y1 = d["box_px"]
    a = ((x0 + x1) / 2, (y0 + y1) / 2)
    box = _rel_box_px(d["box_px"], a)
    t = d["text"]
    c = gf.Component()
    _add(c, _ring(box, _um(d["ring_px"])), "ISO_TRENCH")
    _add(c, box, "FILL_EXCL")
    _add(c, _label_px(t["text"], t["center_px"], a, t["H"], W=_um(t["W"]), P=_um(t["pitch"]), T=_um(t["stroke"])),
         "TEXT")
    return c


@gf.cell
def die_name() -> gf.Component:
    """Vertical die name 'TR6A_301' (reads bottom to top). Origin = text centre."""
    t = cfg()["die_name"]["text"]
    c = gf.Component()
    _add(c, _label_region(t["text"], 0, 0, _um(t["H"]), _um(t["W"]), _um(t["pitch"]), _um(t["stroke"]),
                          rotation=t["rotation"]), "TEXT")
    return c


@gf.cell
def die_outline() -> gf.Component:
    """Die area rectangle on DIE (FLOORPLAN 64/0). Origin = image px (0, IMG_H) = GDS (0, 0), i.e. absolute."""
    x0, y0, x1, y1 = cfg()["die_outline"]["box_px"]
    (a, b), (e, f) = px_to_um(x0, y0), px_to_um(x1, y1)
    c = gf.Component()
    _add(c, _box(a, b, e, f), "DIE")
    return c


# --- trench rings -----------------------------------------------------------------------------------------------------
@gf.cell
def iso_trench_ring(w_px: float | None = None, h_px: float | None = None, ring_px: float | None = None,
                    corner_radius_px: float = 0.0, open_side: str | None = None) -> gf.Component:
    """Rectangular ISO_TRENCH ring: outer box w x h (image px; default config trench.default_box_px), ring band
    ring_px wide inside it (default trench.default_ring_px), optional rounded outer corners, optional open side
    ('top', 'bottom', 'left', 'right'; as seen on screen). Origin = centre."""
    t = cfg()["trench"]
    w_px = t["default_box_px"][0] if w_px is None else w_px
    h_px = t["default_box_px"][1] if h_px is None else h_px
    rw = _um(ring_px if ring_px is not None else t["default_ring_px"])
    outer = _rounded(_cbox(0, 0, _um(w_px), _um(h_px)), _um(corner_radius_px))
    ring = _ring(outer, rw)
    if open_side:
        w, h = _um(w_px), _um(h_px)
        cut = {"top": _box(-w / 2 + rw, 0, w / 2 - rw, h), "bottom": _box(-w / 2 + rw, -h, w / 2 - rw, 0),
               "left": _box(-w, -h / 2 + rw, 0, h / 2 - rw), "right": _box(0, -h / 2 + rw, w, h / 2 - rw)}[open_side]
        ring -= cut
    c = gf.Component()
    _add(c, ring, t["layer"])
    return c


def iso_trench_outline(points_um: Sequence[Sequence[float]], ring_um: float, inward: bool = True,
                       name: str | None = None) -> gf.Component:
    """ISO_TRENCH ring of width ring_um along a closed polygon (um, e.g. a stepped RX channel frame), inside
    (default) or outside the polygon. Origin = the polygon's own coordinates."""
    poly = kdb.Region(kdb.DPolygon([kdb.DPoint(float(x), float(y)) for x, y in points_um]).to_itype(DBU))
    c = gf.Component(name) if name else gf.Component()
    _add(c, _ring(poly, ring_um, outward=not inward), cfg()["trench"]["layer"])
    return c


# --- test structures --------------------------------------------------------------------------------------------------
def _probe_pad(cx: float, cy: float, w: float, h: float, open_inset_px: float | None = None
               ) -> tuple[kdb.Region, kdb.Region]:
    """(metal, opening) of a framed probe pad in um (opening inset: config tests.pad, or open_inset_px)."""
    p = cfg()["tests"]["pad"]
    ins = _um(p["open_inset_px"] if open_inset_px is None else open_inset_px)
    metal = _rounded(_cbox(cx, cy, w, h), _um(p["corner_radius_px"]))
    op = _rounded(_cbox(cx, cy, w - 2 * ins, h - 2 * ins), _um(p["corner_radius_px"]) * 0.7)
    return metal, op


def _frame_around(region: kdb.Region, gap_px: float | None = None, ring_px: float | None = None
                  ) -> tuple[kdb.Region, kdb.Region]:
    """(ring, excl): ISO_TRENCH frame ring at frame_gap outside `region` (union), plus its FILL_EXCL area (gap and
    ring width: config tests.pad, or the arguments)."""
    p = cfg()["tests"]["pad"]
    inner = region.merged().sized(_d(p["frame_gap_px"] if gap_px is None else gap_px))
    outer = inner.sized(_d(p["frame_ring_px"] if ring_px is None else ring_px))
    return outer - inner, outer


@gf.cell
def test_tlm_ladder(name: str = "misc_test_n_ladder") -> gf.Component:
    """Six probe pads in a vertical ladder joined by link strips (TLM). Origin = ladder centre. Pads: pad_layers,
    links: link_layer, frame ring ISO_TRENCH around the union, letter label below: in a box (ISO_TRENCH ring around
    the box interior on box_layer) when the instance has label_box, else plain. Per-instance pad_px / pitch_px /
    open_inset_px / frame_gap_px / frame_ring_px override the common values. Ports e1..e6 (pad tops down)."""
    t = cfg()["tests"]["tlm"]
    inst = t["instances"][name]
    n = t["n_pads"]
    pw, ph = inst.get("pad_px", t["pad_px"])
    pitch = inst.get("pitch_px", t["pitch_px"])
    c = gf.Component()
    metal, op, links = kdb.Region(), kdb.Region(), kdb.Region()
    for k in range(n):
        y = _um((n - 1) / 2 * pitch - k * pitch)
        m, o = _probe_pad(0, y, _um(pw), _um(ph), inst.get("open_inset_px"))
        metal += m
        op += o
        c.add_port(f"e{k + 1}", center=(0, y), width=round(_um(ph) / 0.002) * 0.002, orientation=180,
                   layer=_L(inst["pad_layers"][0]), port_type="electrical")  # port on the pad metal actually drawn
        if k < n - 1:
            links += _box(-_um(t["link_w_px"]) / 2, y - _um(pitch) + _um(ph) / 2, _um(t["link_w_px"]) / 2,
                          y - _um(ph) / 2)
    _add_layers(c, metal, inst["pad_layers"][0])
    _add(c, op, inst["pad_layers"][1])
    _add(c, links, inst["link_layer"])
    ring, excl = _frame_around(metal + links, inst.get("frame_gap_px"), inst.get("frame_ring_px"))
    _add(c, ring, "ISO_TRENCH")
    _add(c, excl, "FILL_EXCL")
    lb = inst.get("label_box")
    if lb is None:
        ybot = -_um((n - 1) / 2 * pitch + ph / 2) - _um(t["label_h_px"])
        _add(c, _label_region(inst["label"], 0, ybot, _um(t["label_h_px"])), "TEXT")
        return c
    a = inst["anchor_px"]
    box = _rel_box_px(lb["box_px"], a)
    _add(c, box, lb["box_layer"])
    _add(c, box.sized(_d(lb["ring_px"])) - box, "ISO_TRENCH")
    _add(c, box.sized(_d(lb["ring_px"])), "FILL_EXCL")
    g = lb["glyph"]
    cx, cy = _rel_pt_px(g["center_px"], a)
    _add(c, _label_region(inst["label"], cx, cy, _um(g["H"]), _um(g["W"]), _um(g["W"]), _um(g["stroke"]),
                          rotation=g["rotation"]), "TEXT")
    return c


@gf.cell
def test_resistor_strip() -> gf.Component:
    """Long uniform strip (strip_layer) between two contact boxes (M1 ring + VIAC) fed from two probe pads (M3 +
    PADOPEN), framed (ISO_TRENCH). Origin = strip centre. Ports e1 (top pad), e2 (bottom pad)."""
    s = cfg()["tests"]["resistor_strip"]
    pw, ph = _um(s["pad_px"][0]), _um(s["pad_px"][1])
    gap = _um(s["pad_gap_px"])
    cw, ch = _um(s["contact_px"][0]), _um(s["contact_px"][1])
    yc = gap / 2 - _um(s["contact_from_pad_px"]) - ch / 2  # contact box centre (top), mirrored at the bottom
    c = gf.Component()
    metal, op = kdb.Region(), kdb.Region()
    for sgn in (1, -1):
        m, o = _probe_pad(0, sgn * (gap / 2 + ph / 2), pw, ph)
        metal += m
        op += o
        metal += _box(-_um(s["feed_w_px"]) / 2, sgn * gap / 2, _um(s["feed_w_px"]) / 2, sgn * (yc + ch / 2))
        cbox = _cbox(0, sgn * yc, cw, ch)
        _add(c, _ring(cbox, _um(s["contact_inset_px"])), "M1")
        _add(c, cbox.sized(-_d(s["contact_inset_px"])), "VIAC")
    _add(c, metal, "M3")
    _add(c, op, "PADOPEN")
    strip = _box(-_um(s["strip_w_px"]) / 2, -yc - ch / 2, _um(s["strip_w_px"]) / 2, yc + ch / 2)
    _add(c, strip, s["strip_layer"])
    ring, excl = _frame_around(metal + strip + _cbox(0, 0, cw, 2 * yc + ch))
    _add(c, ring, "ISO_TRENCH")
    _add(c, excl, "FILL_EXCL")
    for k, sgn in ((1, 1), (2, -1)):
        c.add_port(f"e{k}", center=(0, sgn * (gap / 2 + ph)), width=round(pw / 0.002) * 0.002,
                   orientation=90 if sgn > 0 else 270, layer=_L("M3"), port_type="electrical")
    return c


@gf.cell
def test_mesa(tri: bool = False) -> gf.Component:
    """Small mesa test device: IIIV mesa, M1 contact ring, VIAC window (tri=True: triangular interior window).
    Origin = centre."""
    m = cfg()["tests"]["mesa"]
    w, h = _um(m["size_px"][0]), _um(m["size_px"][1])
    ins = _um(m["contact_inset_px"])
    c = gf.Component()
    body = _cbox(0, 0, w, h)
    _add(c, body, m["layers"]["mesa"])
    _add(c, _ring(body, ins), m["layers"]["contact"])
    if tri:
        a = w / 2 - 2 * ins
        tri_p = kdb.DPolygon([kdb.DPoint(-a, h / 4), kdb.DPoint(a, h / 4), kdb.DPoint(0, -h / 4)])
        _add(c, kdb.Region(tri_p.to_itype(DBU)), m["layers"]["via"])
    else:
        _add(c, _cbox(0, 0, w - 4 * ins, h - 4 * ins), m["layers"]["via"])
    return c


@gf.cell
def test_mesa_array(name: str = "misc_test_mesa_array_a") -> gf.Component:
    """Comb bus (finger electrodes) feeding 4 mesas, each fanned out to its own probe pad; pad 1 on the bus.
    Built in the A frame; B = A mirrored on screen (flip inside the cell). Origin = pad-column centre x, pad 1 centre y
    of the A copy (image px pad_x_px, pad1_y_px); placements() puts B at its mirrored anchor."""
    a = cfg()["tests"]["mesa_array"]
    o = (a["pad_x_px"], a["pad1_y_px"])
    tw = _um(a["trace_w_px"])
    c = gf.Component()
    metal, op = kdb.Region(), kdb.Region()
    for k in range(5):
        m, p = _probe_pad(*_rel_pt_px((a["pad_x_px"], a["pad1_y_px"] + k * a["pad_pitch_px"]), o), _um(a["pad_px"][0]),
                          _um(a["pad_px"][1]))
        metal += m
        op += p
    bus = _rel_box_px(a["bus_px"], o)
    for fx in a["finger_x_px"]:
        bus += _rel_box_px((fx - a["finger_w_px"] / 2, a["bus_px"][1], fx + a["finger_w_px"] / 2,
                            a["finger_bottom_px"]), o)
    for pts in a["traces"]:
        path = kdb.DPath([kdb.DPoint(*_rel_pt_px(p, o)) for p in pts], tw)
        metal += kdb.Region(path.to_itype(DBU).polygon())
        sx = pts[0][0]
        metal += _rel_box_px((sx - a["trace_w_px"] / 2, pts[1][1], sx + a["trace_w_px"] / 2, a["stub_bottom_px"]), o)
    # b4 is the mirror image of a1, so the triangular mesa is mesa 1 of the A frame in both copies
    tri = ("misc_test_mesa_a1" if name.endswith("_a") else "misc_test_mesa_b4") in a["tri_mesas"]
    for k, mx in enumerate(a["mesa_x_px"]):
        r = c.add_ref(test_mesa(tri=bool(tri and k == 0)), name=f"mesa{k + 1}")
        r.dmove(_rel_pt_px((mx, a["mesa_y_px"]), o))
    _add(c, metal + bus, a["metal_layer"])
    _add(c, op, a["pad_layers"][1])
    ring, excl = _frame_around(metal + bus)
    _add(c, ring, "ISO_TRENCH")
    _add(c, excl, "FILL_EXCL")
    return c


@gf.cell
def test_via_chain_uct() -> gf.Component:
    """UCT contact column: frame (ISO_TRENCH ring), frame interior (interior_layer, when configured), capsule (M1
    outline), 8 contact squares (VIAC) with a gap, label UCT. Origin = frame centre."""
    u = cfg()["tests"]["via_chain_uct"]
    a = u["anchor_px"]
    lw = _um(cfg()["common"]["dark_line_px"])
    c = gf.Component()
    frame = _cbox(0, 0, _um(u["frame_px"][0]), _um(u["frame_px"][1]))
    _add(c, _ring(frame, lw), u["layers"]["frame"])
    _add(c, frame, "FILL_EXCL")
    if u.get("interior_layer"):
        _add(c, frame.sized(-_d(cfg()["common"]["dark_line_px"])), u["interior_layer"])
    cap = _rounded(_cbox(0, -_um(u["capsule_center_dy_px"]), _um(u["capsule_px"][0]), _um(u["capsule_px"][1])),
                   _um(u["capsule_px"][0]) / 2 - 0.01)
    _add(c, _ring(cap, lw), u["layers"]["capsule"])
    vias = kdb.Region()
    for y in u["via_y_px"]:
        vias += _cbox(*_rel_pt_px((a[0], y), a), _um(u["via_px"]), _um(u["via_px"]))
    _add(c, _ring(vias, lw * 0.6), u["layers"]["via"])
    lab = u["label"]
    _add(c, _label_px(lab["text"], lab["center_px"], a, lab["height_px"]), "TEXT")
    return c


@gf.cell
def test_window(name: str = "misc_test_mze_ing") -> gf.Component:
    """Facet-row process-monitor window: optional outer frame outline (ISO_TRENCH), optional oval (stadium) outline,
    inner shape (rect or rounded bar on the inner layer, or rect / rounded outline), optional label box and side ticks,
    labels (TEXT). Origin = bbox centre of the outer (else inner) box."""
    w = cfg()["tests"]["windows"]
    inst = w["instances"][name]
    ref_box = inst["outer"] or inst["inner"]
    a = ((ref_box[0] + ref_box[2]) / 2, (ref_box[1] + ref_box[3]) / 2)
    lw = _um(w["ring_px"])
    c = gf.Component()
    excl = kdb.Region()
    if inst["outer"]:
        ob = _rel_box_px(inst["outer"], a)
        _add(c, _ring(ob, lw), w["layers"]["outer"])
        excl += ob
    if inst.get("oval"):
        ov = _rel_box_px(inst["oval"], a)
        b = ov.bbox()
        ov = _rounded(ov, min(b.width(), b.height()) * DBU / 2 - 0.01)
        _add(c, _ring(ov, lw), w["layers"]["outer"])
        excl += ov
    inner_layer = inst.get("inner_layer", w["layers"]["inner"])
    if inst["inner"]:
        ib = _rel_box_px(inst["inner"], a)
        shape = inst["inner_shape"]
        b = ib.bbox()
        if shape == "rounded":
            _add(c, _rounded(ib, min(b.width(), b.height()) * DBU / 2 - 0.01), inner_layer)
        elif shape == "rounded_outline":
            _add(c, _ring(_rounded(ib, min(b.width(), b.height()) * DBU / 2 - 0.01), lw), w["layers"]["outer"])
        elif shape == "rect_outline":
            _add(c, _ring(ib, lw), w["layers"]["outer"])
        elif shape == "rect":
            _add(c, ib, inner_layer)
        excl += ib
    for tk in inst.get("ticks", []):
        _add(c, _rel_box_px(tk, a), w["layers"]["outer"])
    for key in ("label_box", "label_box_inner"):  # outlined label box, optionally a second (inner) outline
        if inst.get(key):
            _add(c, _ring(_rel_box_px(inst[key], a), lw), w["layers"]["outer"])
    for text, x, y, h in inst["labels"]:
        _add(c, _label_px(text, (x, y), a, h), "TEXT")
    _add(c, excl, "FILL_EXCL")
    return c


@gf.cell
def test_implant_resistor(name: str = "misc_test_p_imp") -> gf.Component:
    """Two large probe pads joined by a short link (P-IMP) or beside a thin line (N-IMP); link on link_layer,
    frame rings per pad, label below. Origin = bbox centre of the two pads."""
    t = cfg()["tests"]["implant_resistor"]
    inst = t["instances"][name]
    p0, p1 = inst["pads"]
    a = ((p0[0] + p1[2]) / 2, (p0[1] + p1[3]) / 2)
    c = gf.Component()
    metal, op = kdb.Region(), kdb.Region()
    for pb in inst["pads"]:
        b = _rel_box_px(pb, a).bbox().to_dtype(DBU)
        m, o = _probe_pad(b.center().x, b.center().y, b.width(), b.height())
        metal += m
        op += o
        ring, excl = _frame_around(m)
        _add(c, ring, "ISO_TRENCH")
        _add(c, excl, "FILL_EXCL")
    _add(c, metal, t["pad_layers"][0])
    _add(c, op, t["pad_layers"][1])
    _add(c, _rel_box_px(inst["link"], a), inst["link_layer"])
    text, x, y, h = inst["label"]
    _add(c, _label_px(text, (x, y), a, h), "TEXT")
    return c


# --- dummy fill -------------------------------------------------------------------------------------------------------
@gf.cell
def fill_dot() -> gf.Component:
    """One dummy-fill dot: ring (annulus) on DUMMY_FILL, outer / inner diameter from config fill.dot_ring.
    Origin = centre."""
    r = cfg()["fill"]["dot_ring"]
    n = int(r["segments"])

    def disk(d_px: float) -> kdb.Region:
        d = _um(d_px)
        return kdb.Region(kdb.Polygon.ellipse(kdb.DBox(-d / 2, -d / 2, d / 2, d / 2).to_itype(DBU), n))

    c = gf.Component()
    _add(c, disk(r["outer_d_px"]) - disk(r["inner_d_px"]), "DUMMY_FILL")
    return c


def fill_dot_radius_px() -> float:
    """Outer radius of the drawn fill dot (image px)."""
    return cfg()["fill"]["dot_ring"]["outer_d_px"] / 2


def fill_origin_px(x_px: float, y_px: float) -> tuple[float, float]:
    """Measured lattice origin (image px) of the fill patch nearest to (x_px, y_px) (config fill.patches)."""
    best, bd = tuple(cfg()["fill"]["origin_px"]), float("inf")
    for p in cfg()["fill"]["patches"]:
        x0, y0, x1, y1 = p["win"]
        d = math.hypot((x0 + x1) / 2 - x_px, (y0 + y1) / 2 - y_px)
        if d < bd:
            best, bd = tuple(p["origin"]), d
    return best


def _as_region(obj) -> kdb.Region:
    """kdb.Region (dbu) / DPolygon / DBox / Polygon / list of um points / list of those -> merged kdb.Region."""
    if obj is None:
        return kdb.Region()
    if isinstance(obj, kdb.Region):
        return obj.dup()
    if isinstance(obj, (kdb.DPolygon, kdb.DBox, kdb.DSimplePolygon)):
        return kdb.Region(obj.to_itype(DBU))
    if isinstance(obj, (kdb.Polygon, kdb.Box)):
        return kdb.Region(obj)
    seq = list(obj)
    if not seq:
        return kdb.Region()
    if isinstance(seq[0], (int, float, np.floating)) or (len(seq[0]) == 2 and isinstance(seq[0][0], (int, float,
                                                                                                         np.floating))):
        return kdb.Region(kdb.DPolygon([kdb.DPoint(float(x), float(y)) for x, y in seq]).to_itype(DBU))
    out = kdb.Region()
    for s in seq:
        out += _as_region(s)
    return out.merged()


def keepout_region(component: gf.Component, layers: Iterable[str]) -> kdb.Region:
    """Merged flat region (dbu) of the given layer names of `component` (hierarchy flattened by klayout)."""
    out = kdb.Region()
    ly = component.kcl.layout if hasattr(component.kcl, "layout") else component.kcl
    for n in layers:
        li = ly.find_layer(*_L(n))
        if li is None:
            continue
        out += kdb.Region(component.kdb_cell.begin_shapes_rec(li))
    return out.merged()


def dummy_fill(region, keepouts=(), wg=(), devices=(), clearance_um: float | None = None,
               wg_clearance_um: float | None = None, device_clearance_um: float | None = None,
               origin_px: tuple[float, float] | None = None, write_excl: bool = True,
               name: str | None = None) -> gf.Component:
    """Dummy fill on the measured rhombic lattice inside `region` minus keep-outs.
    keepouts (metal, pads, frames, text) grow by clearance_um (default fill.clearance_metal_px), wg (waveguide cores)
    by wg_clearance_um (default fill.clearance_wg_px), devices (MMIs, hybrids, PDs) by device_clearance_um (default
    fill.clearance_device_px); clearances are edge to dot edge. origin_px: lattice phase (a dot centre, image px;
    default config fill.origin_px; see fill_origin_px). Returns a component holding fill_dot cell arrays (one AREF per
    run along u) and FILL_EXCL shapes. Coordinates: GDS um of the chip frame."""
    f = cfg()["fill"]
    dot = _um(f["dot_px"])
    half = round(dot / 2 / DBU)
    reg = _as_region(region).merged()
    groups = [(keepouts, clearance_um if clearance_um is not None else _um(f["clearance_metal_px"])),
              (wg, wg_clearance_um if wg_clearance_um is not None else _um(f["clearance_wg_px"])),
              (devices, device_clearance_um if device_clearance_um is not None else _um(f["clearance_device_px"]))]
    excl = kdb.Region()
    for objs, cl in groups:
        r = _as_region(objs)
        if not r.is_empty():
            excl += r.sized(round(cl / DBU))
    excl.merge()
    allowed = reg.sized(-half) - excl.sized(half)
    c = gf.Component(name) if name else gf.Component()
    if write_excl and not excl.is_empty():
        _add(c, excl & reg, "FILL_EXCL")
    if allowed.is_empty():
        return c
    s = len_px_to_um(1.0)
    u = np.array([f["u_px"][0] * s, -f["u_px"][1] * s])  # um, y up
    v = np.array([f["v_px"][0] * s, -f["v_px"][1] * s])
    o = np.array(px_to_um(*(origin_px or f["origin_px"])))
    b = allowed.bbox().to_dtype(DBU)
    M = np.column_stack([u, v])
    corners = np.array([[b.left, b.bottom], [b.left, b.top], [b.right, b.bottom], [b.right, b.top]]) - o
    ij = np.linalg.solve(M, corners.T).T
    i0, j0 = np.floor(ij.min(0)).astype(int) - 1
    i1, j1 = np.ceil(ij.max(0)).astype(int) + 1
    gi, gj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="xy")
    P = o + gi.reshape(-1, 1) * u + gj.reshape(-1, 1) * v
    inb = (P[:, 0] >= b.left) & (P[:, 0] <= b.right) & (P[:, 1] >= b.bottom) & (P[:, 1] <= b.top)
    Iv, Jv, Pv = gi.reshape(-1)[inb], gj.reshape(-1)[inb], P[inb]
    pts = kdb.Region()
    pts.insert([kdb.Box(round(x / DBU) - 1, round(y / DBU) - 1, round(x / DBU) + 1, round(y / DBU) + 1)
                for x, y in Pv])
    keep = pts.inside(allowed)
    centers = set()
    for p in keep.each():
        bc = p.bbox().center()
        centers.add((bc.x, bc.y))
    sel = np.array([(round(x / DBU), round(y / DBU)) in centers for x, y in Pv], dtype=bool)
    Iv, Jv = Iv[sel], Jv[sel]
    dcell = fill_dot()
    av = kdb.DVector(*u)
    bv = kdb.DVector(*v)
    order = np.lexsort((Iv, Jv))
    Iv, Jv = Iv[order], Jv[order]
    k = 0
    n = len(Iv)
    while k < n:
        m = k
        while m + 1 < n and Jv[m + 1] == Jv[k] and Iv[m + 1] == Iv[m] + 1:
            m += 1
        x, y = o + Iv[k] * u + Jv[k] * v
        c.create_inst(dcell, kdb.DCplxTrans(1.0, 0.0, False, float(x), float(y)), a=av, b=bv, na=m - k + 1, nb=1)
        k = m + 1
    c.info["n_dots"] = int(n)
    return c


# --- catalog of placements, gallery, build ----------------------------------------------------------------------------
def placements() -> list[tuple[str, gf.Component, tuple[float, float], kdb.DCplxTrans]]:
    """(registry id, cell, anchor_px, linear transform) for every die feature measured in config."""
    cf = cfg()
    I0 = kdb.DCplxTrans()
    out: list[tuple[str, gf.Component, tuple[float, float], kdb.DCplxTrans]] = []
    for k, v in cf["fiducial"]["instances"].items():
        out.append((k, fiducial_disk_frame(k), tuple(v["anchor_px"]), I0))
    for k, v in cf["small_disk"]["instances"].items():
        out.append((k, small_disk(), tuple(v["anchor_px"]), I0))
    for k, v in cf["corner_marks"]["instances"].items():
        out.append((k, corner_edge_marks(k), tuple(v["pairs"][0]["c_px"]), I0))
    for k, v in cf["cross_marks"].items():
        out.append((v["ref"], cross_mark(k), tuple(v["anchor_px"]), I0))
    for k, v in cf["layer_marks"]["columns"].items():
        out.append((k, mark_column(k), (v["x_px"], v["sites"][0][0]), I0))
    x0, y0, x1, y1 = cf["die_id"]["box_px"]
    out.append((cf["die_id"]["ref"], die_id_box(), ((x0 + x1) / 2, (y0 + y1) / 2), I0))
    out.append((cf["die_name"]["ref"], die_name(), tuple(cf["die_name"]["text"]["center_px"]), I0))
    for k, v in cf["trench"]["instances"].items():
        bx = v["box_px"]
        out.append((k, iso_trench_ring(bx[2] - bx[0], bx[3] - bx[1], v["ring_px"], v["corner_radius_px"]),
                    ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), I0))
    t = cf["tests"]
    for k, v in t["tlm"]["instances"].items():
        out.append((k, test_tlm_ladder(k), tuple(v["anchor_px"]), I0))
    out.append((t["resistor_strip"]["ref"], test_resistor_strip(), tuple(t["resistor_strip"]["anchor_px"]), I0))
    ma = t["mesa_array"]
    for k, v in ma["instances"].items():
        x, y = ma["pad_x_px"], ma["pad1_y_px"] + v["dy_px"]
        if v["mirror"]:
            x = 2 * v["axis_x_px"] - x
            out.append((k, test_mesa_array(k), (x, y), kdb.DCplxTrans(1.0, 180.0, True, 0, 0)))
        else:
            out.append((k, test_mesa_array(k), (x, y), I0))
    out.append((t["via_chain_uct"]["ref"], test_via_chain_uct(), tuple(t["via_chain_uct"]["anchor_px"]), I0))
    for k, v in t["windows"]["instances"].items():
        bx = v["outer"] or v["inner"]
        out.append((k, test_window(k), ((bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2), I0))
    for k, v in t["implant_resistor"]["instances"].items():
        p0, p1 = v["pads"]
        out.append((k, test_implant_resistor(k), ((p0[0] + p1[2]) / 2, (p0[1] + p1[3]) / 2), I0))
    return out


def placed_top(items=None, with_outline: bool = False) -> gf.Component:
    """One component with every die feature at its measured image px anchor (chip GDS frame)."""
    top = gf.Component()
    for name, cell, anchor, lin in items if items is not None else placements():
        x, y = px_to_um(*anchor)
        r = top.add_ref(cell, name=name)
        r.dcplx_trans = kdb.DCplxTrans(1.0, 0.0, False, x, y) * lin
    if with_outline:
        top.add_ref(die_outline(), name="misc_die_outline")
    return top


def _fill_demo(box_px, wg_lines_px=(), keepout_ids=(), wg_ids=(), origin_px=None) -> gf.Component:
    """Fill over an image px box for the gallery. Keep-outs: registry rects of keepout_ids, registry WG polylines of
    wg_ids and extra WG polylines (image px), all drawn as 0.5 um WG cores / boxes (approximate: the registry
    polylines are coarse)."""
    from geom import load_registry

    x0, y0, x1, y1 = box_px
    (a, b), (e, f) = px_to_um(x0, y0), px_to_um(x1, y1)
    reg = load_registry()
    lines = [list(line) for line in wg_lines_px]
    ko = kdb.Region()
    for cid in wg_ids:
        lines += [sh["d"] for sh in reg[cid]["shapes"] if sh["t"] == "l"]
    for cid in keepout_ids:
        for sh in reg[cid]["shapes"]:
            if sh["t"] == "r":
                (p0, q0), (p1, q1) = px_to_um(*sh["d"][:2]), px_to_um(*sh["d"][2:])
                ko += _box(p0, q0, p1, q1)
    wg = kdb.Region()
    for line in lines:
        pts = [kdb.DPoint(*px_to_um(*pt)) for pt in line]
        wg += kdb.Region(kdb.DPath(pts, 0.5).to_itype(DBU).polygon())
    top = gf.Component()
    top.add_ref(dummy_fill(_box(a, b, e, f), keepouts=ko, wg=wg,
                           origin_px=origin_px or fill_origin_px((x0 + x1) / 2, (y0 + y1) / 2)))
    if not wg.is_empty():
        top.add_polygon(wg, layer=_L("WG"))
    return top


GALLERY = [  # (figure header in plain words, window px x0 y0 x1 y1, scale)
    ("Fiducial, bottom left", (1200, 17230, 2010, 18030), 0.35),
    ("Fiducial, top centre (in the ground-pad notch)", (10240, 1900, 11140, 2600), 0.35),
    ("Fiducial, bottom right", (17220, 17240, 18010, 18040), 0.35),
    ("Small round mark, top left", (1150, 2040, 1370, 2260), 1.0),
    ("Corner edge marks, top left", (960, 1780, 1950, 2920), 0.25),
    ("Corner edge marks, bottom right", (17260, 18080, 18230, 19050), 0.25),
    ("Cross mark IC1", (6030, 17970, 6630, 18820), 0.33),
    ("Cross mark RES1", (14950, 17940, 15720, 18870), 0.3),
    ("Left edge marks, y 8300-11450", (960, 8300, 1220, 11450), 0.25),
    ("Left edge marks, y 14800-17700", (990, 14800, 1200, 17700), 0.25),
    ("Right edge marks, y 3150-6150", (17800, 3150, 18030, 6150), 0.25),
    ("Right edge marks, y 13100-16050", (17800, 13100, 18030, 16050), 0.25),
    ("Die id box 126 and die name TR6A_301", (1180, 17480, 2420, 18900), 0.3),
    ("Facet label TE1 (TX), cap height 117 px", (2820, 3440, 3110, 3610), 1.0),
    ("Isolation trench ring corner, jump-pad array", (9940, 13360, 10300, 13700), 0.6),
    ("Contact-resistance ladder, N", (10760, 5480, 11420, 7620), 0.15),
    ("Long resistor strip", (10250, 6200, 10660, 11260), 0.07),
    ("Mesa array, upper", (10860, 10040, 11920, 11480), 0.25),
    ("Mesa array, lower (mirrored)", (10170, 11660, 11230, 13100), 0.25),
    ("Via chain UCT", (2780, 17310, 3050, 18180), 0.3),
    ("Test windows MZE-ING, MZE, ING and unlabelled bar", (2940, 17690, 3830, 18780), 0.25),
    ("Test window GRM-SSC", (4440, 17900, 5110, 18780), 0.3),
    ("Implant resistors P-IMP and N-IMP", (7500, 18010, 8860, 18790), 0.2),
    ("Test windows MZ_WVG and WVG_ISO_KOW_CVR", (9120, 18110, 11230, 18790), 0.12),
    ("Test windows DIT-TRN, PDE, RES1 and oval bar", (11810, 18200, 14110, 18800), 0.12),
    ("Test window FLM", (17400, 18300, 17960, 18800), 0.4),
]


def gallery(out_png: Path) -> Path:
    from PIL import Image
    from render import micrograph, panels, render

    top = placed_top()
    lab = gf.Component()
    add_label(lab, "TE1", px_to_um(2966.5, 3525), height_px=117, width_px=67, pitch_px=92, stroke_px=16)
    top.add_ref(lab)
    figs = []
    items = list(GALLERY)
    fill_rois = [("Dummy fill demo, open field with a waveguide and the relay pads as keep-outs",
                  (9500, 16800, 10500, 17800), 0.3, {"wg_ids": ["rxsig_te1_sig_wg"],
                                                     "keepout_ids": ["misc_pad_jump_array"]}),
                 ("Dummy fill demo, beside the TE1 output waveguide (x 2574)", (2300, 16900, 2850, 17500), 0.6,
                  {"wg_lines_px": [[(2574, 16900), (2574, 17500)]]})]
    for title, box, s in items:
        mic = micrograph(box, s)
        lay = render(top, box, s, grow=False)
        figs.append(panels([mic, lay], ["micrograph", "layout (true geometry)"], header=title))
    for title, box, s, kw in fill_rois:
        demo = _fill_demo(box, **kw)
        mic = micrograph(box, s)
        lay = render(demo, box, s, grow=False)
        figs.append(panels([mic, lay], ["micrograph", "layout (true geometry)"], header=title))
    width = 2000
    rows, cur, cw = [], [], 0
    for fg in figs:
        if cur and cw + fg.width > width:
            rows.append(cur)
            cur, cw = [], 0
        cur.append(fg)
        cw += fg.width + 12
    rows.append(cur)
    H = sum(max(fg.height for fg in r) + 12 for r in rows)
    W = max(sum(fg.width + 12 for fg in r) for r in rows)
    canvas = Image.new("RGB", (W, H), (24, 26, 30))
    y = 0
    for r in rows:
        x = 0
        for fg in r:
            canvas.paste(fg, (x, y))
            x += fg.width + 12
        y += max(fg.height for fg in r) + 12
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"gallery -> {out_png} ({W}x{H})")
    return out_png


def all_cells() -> dict[str, gf.Component]:
    out: dict[str, gf.Component] = {"label_TE1": label("TE1", height_px=117), "small_disk": small_disk(),
                                    "die_id_box": die_id_box(), "die_name": die_name(), "fill_dot": fill_dot(),
                                    "iso_trench_ring_default": iso_trench_ring()}
    for name, cell, _a, _t in placements():
        out[name] = cell
    for v in ("box", "box_bars4", "box_bars4_o4", "box_bars4_sq", "box_o4", "box_sq", "o4", "o4_sq", "plus"):
        out[f"layer_mark_{v}"] = layer_mark(v)
    return out


def main() -> None:
    from gdsfactory.generic_tech import get_generic_pdk

    get_generic_pdk().activate()
    ap = argparse.ArgumentParser(description="Build the W2-E die feature cells")
    ap.add_argument("--gallery", action="store_true", help="also write outputs/cells/die_features_gallery.png")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "cells" / "die_features.gds"))
    a = ap.parse_args()
    lib = gf.Component("die_features_library")
    x = 0.0
    for name, cell in all_cells().items():
        r = lib.add_ref(cell, name=name)
        b = r.dbbox()
        r.dmove((x - b.left, -b.bottom))
        x += b.width() + 50.0
        print(f"{name:36s} {b.width():8.1f} x {b.height():8.1f} um")
    placed = lib.add_ref(placed_top(with_outline=True), name="die_features_placed")
    placed.dmove((0, -6000.0))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lib.write_gds(out, with_metadata=True)
    print(f"wrote {out}")
    if a.gallery:
        gallery(ROOT / "outputs" / "cells" / "die_features_gallery.png")


if __name__ == "__main__":
    main()
